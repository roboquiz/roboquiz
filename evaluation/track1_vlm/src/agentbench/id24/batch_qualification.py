"""Resumable serial ID24 reset/hold evidence collection; no model clients.

Completed means the sealed reset, bounded hold and VQA compilation were checked.
It never issues physical/policy admission. Attempts and audits are immutable;
only campaign.json is a replaceable progress index.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, is_dataclass
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess

from ..datapaths import contract
from ..compat import project_root
from ..config import load_machine
from ..process_evidence import verify_process_evidence
from ..storage import encoded, file_sha, fingerprint, read_json, seal_directory, utc, verify_directory, write_new, case_digest
from .manifest import load_manifest, release_of, resolve_cases, slot_label
from .oracle import ID24SnapshotOracle
from .qualification import capture_reset
from .runtime_qualification import hold_probe, verify_probe

SCHEMA = "agentbench.id24.zero-model-batch.v1"
SUCCESS = {"completed", "pending_vqa"}


def _implementation(machine):
    root = project_root()
    paths = list((root / "src/agentbench").rglob("*.py")) + list((root / "src/agentbench/data").rglob("*.json"))
    paths += list((root / "vendor").rglob("*.py")) + list((root / "scripts").glob("*.sh"))
    refs = {str(p.relative_to(root)): file_sha(p) for p in sorted(paths)}
    values = asdict(machine) if is_dataclass(machine) else vars(machine)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in values.items()}
    commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    return dict(source_commit=commit, implementation_sha256=fingerprint(refs), machine_sha256=fingerprint(settings))


def _identity(case, implementation, gpu, steps):
    record = case.id24_record
    body = dict(case_id=record["case_id"], case_contract_sha256=case_digest(record), gpu=gpu, steps=steps,
                implementation_sha256=implementation["implementation_sha256"], machine_sha256=implementation["machine_sha256"])
    return {**body, "source_commit": implementation["source_commit"], "qualification_fingerprint": fingerprint(body)}


def _paths(output, case, attempt):
    task = case.id24_record["task_name"]
    if not re.fullmatch(r"[A-Za-z0-9_]+", task):
        raise ValueError("unsafe_case_task_name")
    slot = slot_label(release_of(case.id24_record), case.id24_record["layout_id"])
    relative = Path(task) / slot / f"attempt-{attempt:04d}"
    return output / "captures" / relative, output / "audits" / relative


def _latest(output, case):
    capture, audit = _paths(output, case, 1)
    numbers = []
    for parent in (capture.parent, audit.parent):
        if parent.exists():
            for child in parent.iterdir():
                if not child.is_dir() or child.is_symlink() or not re.fullmatch(r"attempt-[0-9]{4,}", child.name):
                    raise ValueError("unexpected_case_attempt_entry:" + str(child))
                numbers.append(int(child.name.split("-")[-1]))
    return max(numbers, default=0)


def _prior(output, case, identity):
    attempt = _latest(output, case)
    if not attempt:
        return dict(case_id=identity["case_id"], status="not_started", attempt=0)
    capture, audit = _paths(output, case, attempt)
    row = dict(case_id=identity["case_id"], status="incomplete", attempt=attempt, capture=str(capture), audit=str(audit))
    if not (audit / "EVIDENCE_MANIFEST.json").is_file():
        return row | {"reason": "unsealed_attempt_requires_explicit_retry"}
    try:
        verify_directory(audit)
        result = read_json(audit / "result.json")
        if result["identity"]["case_id"] != identity["case_id"]:
            raise ValueError("attempt_case_mismatch")
        if result["status"] in SUCCESS:
            verify_directory(capture)
            if file_sha(capture / "EVIDENCE_MANIFEST.json") != result["verification"]["capture_manifest_sha256"]:
                raise ValueError("capture_manifest_changed")
        row.update(status=result["status"], source_commit=result["identity"]["source_commit"],
                   implementation_sha256=result["identity"]["implementation_sha256"])
        if result["identity"]["qualification_fingerprint"] != identity["qualification_fingerprint"]:
            row.update(status="stale", previous_status=result["status"], reason="implementation_or_case_binding_changed")
    except (OSError, ValueError, KeyError, TypeError) as error:
        row.update(status="invalid_evidence", reason=str(error))
    return row


def _verify_capture(capture):
    verify_directory(capture)
    seal = file_sha(capture / "EVIDENCE_MANIFEST.json")
    process = verify_process_evidence(capture, write_receipt=False)
    if process.get("verified") is not True:
        raise ValueError("process_evidence_not_verified")
    probe = verify_probe(capture)
    verify_directory(capture)
    if file_sha(capture / "EVIDENCE_MANIFEST.json") != seal:
        raise ValueError("capture_modified_during_readonly_verification")
    return dict(capture_manifest_sha256=seal, process_evidence=process,
                probe_sha256=fingerprint(probe), acknowledged_steps=probe["acknowledged_steps"])


def _publish(output, rows, status, implementation):
    value = dict(schema=SCHEMA, updated_utc=utc(), status=status, model_calls=0, runtime_admitted=False,
                 implementation=implementation, counts=dict(Counter(r["status"] for r in rows)), cases=rows)
    target = output / "campaign.json"
    temporary = output / f".campaign.{os.getpid()}.pending"
    with temporary.open("wb") as stream:
        stream.write(encoded(value)); stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, target)
    return value


def run_batch(manifest, machine, output, *, operator, gpu=3, steps=2, case_ids=None, retry_failed=False,
              continue_on_failure=False, allow_shared_gpu=False):
    """Run one bounded attempt per case, retaining pending and failed evidence."""
    if not isinstance(operator, str) or not operator.strip() or type(gpu) is not int or gpu < 0:
        raise ValueError("operator_and_nonnegative_gpu_required")
    probe = hold_probe(steps=steps, operator=operator)  # Validate before any capture.
    cases = resolve_cases(manifest)
    selected = set(case_ids) if case_ids else {c.id24_record["case_id"] for c in cases}
    if len(selected) != len(case_ids or selected) or not selected <= {c.id24_record["case_id"] for c in cases}:
        raise ValueError("unknown_or_duplicate_case_selection")
    cases = sorted((c for c in cases if c.id24_record["case_id"] in selected),
                   key=lambda c: (c.id24_record["layout_id"], c.id24_record["task_name"]))
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".campaign.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("campaign_already_running") from error
        implementation = _implementation(machine)
        identities = [_identity(c, implementation, gpu, steps) for c in cases]
        rows = [_prior(output, c, identity) for c, identity in zip(cases, identities)]
        _publish(output, rows, "running", implementation)
        # Keep ID1 across tasks first. After a fix, test the still-uncovered
        # task families before repeating successful captures invalidated only
        # by the implementation fingerprint. Every stale success must still
        # get a new current-version attempt before the campaign can complete.
        order = sorted(range(len(cases)), key=lambda i: (
            cases[i].id24_record["layout_id"],
            rows[i]["status"] == "stale" and rows[i].get("previous_status") in SUCCESS,
            cases[i].id24_record["task_name"],
        ))
        for index in order:
            case, identity = cases[index], identities[index]
            if (output / "PAUSE").exists():
                return _publish(output, rows, "paused", implementation)
            if _implementation(machine) != implementation:
                return _publish(output, rows, "implementation_changed", implementation)
            previous = rows[index]
            if previous["status"] in SUCCESS:
                continue
            if previous["attempt"] and not retry_failed:
                if continue_on_failure:
                    continue
                return _publish(output, rows, "blocked", implementation)
            attempt = previous["attempt"] + 1
            capture, audit = _paths(output, case, attempt)
            audit.mkdir(parents=True, exist_ok=False)
            write_new(audit / "request.json", dict(schema=SCHEMA, identity=identity, operator=operator, started_utc=utc(), model_calls=0,
                                                   **({"allow_shared_gpu": True} if allow_shared_gpu else {})))
            rows[index] = dict(case_id=identity["case_id"], status="running", attempt=attempt, capture=str(capture), audit=str(audit))
            _publish(output, rows, "running", implementation)
            result = dict(schema=SCHEMA, identity=identity, model_calls=0, runtime_admitted=False, status="failed")
            try:
                summary = capture_reset(case, machine, capture, gpu=gpu, oracle_factory=lambda: ID24SnapshotOracle(
                    manifest, machine.asset_geometry,
                    qualification_root=machine.id24_visual_qualification_root,
                    wait_seconds=0), probe_callback=probe, **({"allow_shared_gpu": True} if allow_shared_gpu else {}))
                result["capture_result"] = summary
                if summary.get("status") != "initialization_captured":
                    raise ValueError("capture_failed:" + str(summary.get("reason", summary.get("close_error", "unknown"))))
                result["verification"] = _verify_capture(capture)
                truth = read_json(capture / "private/initial_dynamic_truth.json")
                ready = summary.get("vqa_dispatch_ready") is True and truth.get("dispatch_ready") is True
                result.update(status="completed" if ready else "pending_vqa", vqa_dispatch_ready=ready)
                if _implementation(machine) != implementation:
                    result.update(status="stale", reason="implementation_changed_during_attempt")
            except Exception as error:
                result.update(status="failed", error_type=type(error).__name__, reason=str(error))
            write_new(audit / "result.json", result)
            seal_directory(audit)
            rows[index] = _prior(output, case, identity)
            print(json.dumps(rows[index], ensure_ascii=False), flush=True)
            _publish(output, rows, "running", implementation)
            if rows[index]["status"] not in SUCCESS and not continue_on_failure:
                return _publish(output, rows, "blocked", implementation)
        status = "pending_vqa" if any(r["status"] == "pending_vqa" for r in rows) else "completed"
        return _publish(output, rows, status, implementation)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--machine", default="configs/machine.json")
    parser.add_argument("--gpu", type=int, default=3)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--operator", required=True)
    parser.add_argument("--case", action="append", dest="case_ids")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--manifest", type=Path, default=contract("scenes/unibench-id24-v1.json"))
    parser.add_argument("--continue-on-failure", action="store_true",
                        help="record a failed/pending case and continue with the next one (OOD survey mode)")
    parser.add_argument("--allow-shared-gpu", action="store_true",
                        help="start even if other processes hold a context on the GPU (recorded in gpu.json)")
    args = parser.parse_args(argv)
    root = project_root()
    machine_path = Path(args.machine)
    if machine_path.suffix != ".json" and not machine_path.is_absolute():
        machine_path = root / "configs/machine" / (args.machine + ".json")
    try:
        result = run_batch(load_manifest(args.manifest), load_machine(machine_path, root),
                           args.output, operator=args.operator, gpu=args.gpu, steps=args.steps,
                           case_ids=args.case_ids, retry_failed=args.retry_failed,
                           continue_on_failure=args.continue_on_failure,
                           allow_shared_gpu=args.allow_shared_gpu)
        print(json.dumps({k: v for k, v in result.items() if k != "cases"}, ensure_ascii=False), flush=True)
        return {"completed": 0, "paused": 130, "pending_vqa": 3}.get(result["status"], 2)
    except (ValueError, OSError, KeyError, TypeError) as error:
        print(json.dumps(dict(status="blocked", reason=str(error), model_calls=0)), flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
