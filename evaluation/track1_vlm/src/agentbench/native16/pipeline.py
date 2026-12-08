"""Provider-neutral offline orchestration. This module has no inference path."""

from __future__ import annotations

import copy
import csv
import hashlib
import importlib
import io
import json
from pathlib import Path

from ..storage import (
    file_sha,
    fingerprint,
    read_json,
    seal_directory,
    verify_directory,
    write_new,
)
from . import PROTOCOL, Native16Invalid
from .aggregation import aggregate_scores
from .protocol import load_catalogue, planned_slots, strict_json_loads
from .operator_definitions import ACTION_CONTRACT, describe_operators
from .scoring import score_answer

BUNDLE_SCHEMA = "agentbench.native16.bundle.v1"
ANSWERS_SCHEMA = "agentbench.native16.answers.v1"


def _output(path, protected=()):
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise Native16Invalid("output_already_exists")
    resolved = path.resolve()
    for source in protected:
        source = Path(source).resolve()
        if resolved.is_relative_to(source) or source.is_relative_to(resolved):
            raise Native16Invalid("output_overlaps_source")
    path.mkdir(parents=True, mode=0o700)
    return path


def _implementation():
    modules = [
        "agentbench.native16." + name
        for name in (
            "protocol",
            "operator_definitions",
            "instruction_contract",
            "archive",
            "public",
            "rules",
            "compiler",
            "scoring",
            "aggregation",
            "pipeline",
        )
    ]
    modules += [
        "agentbench." + name
        for name in (
            "controller_context",
            "controller_context_export",
            "instructions",
            "process_semantics",
            "process_evidence",
            "process_grounding",
            "snapshot_v3.selection",
            "snapshot_v3.evidence",
            "gateway_stream",
            "storage",
            "geometry",
        )
    ]
    sources = {}
    for name in modules:
        module = importlib.import_module(name)
        get_source = getattr(getattr(module, "__loader__", None), "get_source", None)
        source = get_source(name) if get_source else None
        if not isinstance(source, str):
            raise Native16Invalid("implementation_source_unavailable:" + name)
        sources[name] = hashlib.sha256(source.encode()).hexdigest()
    semantics = importlib.import_module("agentbench.process_semantics")
    sources["data/process_tasks.v1.json"] = file_sha(
        Path(semantics.__file__).with_name("data") / "process_tasks.v1.json"
    )
    sources["data/task_instructions.v2.json"] = file_sha(
        Path(semantics.__file__).with_name("data") / "task_instructions.v2.json"
    )
    return sources


def _candidate_key(identity):
    value = copy.deepcopy(identity)
    if (
        value.get("response_alias_scope")
        == "sealed_host_response_metadata_and_request_model"
    ):
        value.pop("accepted_response_models", None)
    return fingerprint(value)


def _private(path, value):
    write_new(path, value)
    path.chmod(0o600)


def _safe(root, relative):
    if (
        not isinstance(relative, str)
        or Path(relative).is_absolute()
        or ".." in Path(relative).parts
    ):
        raise Native16Invalid("bundle_path_escape")
    path = root / relative
    if any(p.is_symlink() for p in (path, *path.parents) if p.is_relative_to(root)):
        raise Native16Invalid("bundle_symlink")
    return path


def _attempt(run, task, layout, explicit):
    key = f"{task}/{layout}"
    if explicit is not None:
        relative = explicit.get(key)
        if relative is None:
            return None
        path = _safe(run, relative)
        if not path.is_dir():
            raise Native16Invalid("explicit_attempt_missing:" + key)
        expected = run / "episodes" / task / str(layout)
        if path.parent.resolve() != expected.resolve() or not path.name.startswith(
            "attempt_"
        ):
            raise Native16Invalid("explicit_attempt_identity_mismatch")
        return path
    directory = run / "episodes" / task / str(layout)
    attempts = sorted(directory.glob("attempt_*"), reverse=True)
    for path in attempts:
        path = _safe(run, str(path.relative_to(run)))
        result_path = _safe(run, str((path / "result.json").relative_to(run)))
        if result_path.is_file():
            # Latest recorded attempt, including infrastructure failures. Never
            # choose a successful older attempt based on its performance.
            return path
    return None


def _public_question(catalogue, compilation, instruction):
    public = compilation["public"]
    # An explicit projection prevents compiler evidence from entering prompts.
    return {
        "protocol": PROTOCOL,
        "question_en": catalogue["question"]["text"],
        "task_instruction": instruction,
        "answer_template": {
            key: copy.deepcopy(catalogue["answer_template"][key])
            for key in ("completed_subtasks", "next_action")
        },
        "format_rules": (
            "Return exactly one JSON object with exactly completed_subtasks and next_action. "
            "completed_subtasks is an array of distinct known stage-ID strings; order does not matter. "
            "next_action has exactly skill, object and parameter. Use the case-sensitive public IDs. "
            "Only RELEASE_GRIPPERS, RETURN_ARMS, WAIT and STOP permit a null object. "
            "parameter must follow that skill's complete closed schema; the target field in the "
            "illustrative template is replaced by the selected skill's keys (including {} when empty). "
            "Do not add Markdown, explanation, extra keys, duplicate JSON keys or nonfinite numbers. "
            "A structural or closed-vocabulary violation gives zero for both C2 and C3."
        ),
        "answer_fields": ["completed_subtasks", "next_action"],
        "next_action_fields": ["skill", "object", "parameter"],
        "public_subtasks": copy.deepcopy(public["subtasks"]),
        "public_objects": copy.deepcopy(public["objects"]),
        "public_targets": copy.deepcopy(public.get("targets", [])),
        "public_action_contract": ACTION_CONTRACT,
        "public_operators": describe_operators(public["operators"]),
    }


def _request(historical, question):
    if not isinstance(historical, dict) or not isinstance(
        historical.get("messages"), list
    ):
        raise Native16Invalid("historical_messages_unavailable")
    body = copy.deepcopy(historical)
    body["messages"].append(
        {
            "role": "user",
            "content": json.dumps(
                question, ensure_ascii=False, allow_nan=False, sort_keys=True
            ),
        }
    )
    # This is a frozen request seed, not a dispatched request. Historical tool
    # declarations stay intact; no physical/file tool handlers exist here.
    body["tool_choice"] = "none"
    body["parallel_tool_calls"] = False
    return body


def build_run(run, output, *, catalogue=None, attempt_manifest=None):
    """Build every planned slot before looking for actual triggered events."""
    from .archive import inspect_episode, load_checkpoint_state, restore_checkpoint
    from .compiler import compile_checkpoint

    run = Path(run).resolve(strict=True)
    cat = load_catalogue(catalogue)
    implementation = _implementation()
    explicit = None
    if attempt_manifest is not None:
        value = read_json(Path(attempt_manifest))
        if not isinstance(value, dict):
            raise Native16Invalid("attempt_manifest_invalid")
        explicit = value.get("attempts", value)
        if not isinstance(explicit, dict):
            raise Native16Invalid("attempt_manifest_invalid")
        cases = {f"{s['task_name']}/{s['layout_id']}" for s in planned_slots(cat)}
        if set(explicit) - cases:
            raise Native16Invalid("attempt_manifest_outside_plan")
    output = _output(output, [run, Path(__file__).parent])
    (output / "private").mkdir(mode=0o700)
    _private(output / "private/catalogue.json", cat)
    rows = {
        s["slot_id"]: {
            "protocol": PROTOCOL,
            "slot_id": s["slot_id"],
            "stage_id": s["stage_id"],
            "task_name": s["task_name"],
            "layout_id": s["layout_id"],
            "status": "missing_episode",
            "C2_score": None,
            "C3_score": None,
            "reasons": ["episode_not_recorded"],
        }
        for s in planned_slots(cat)
    }
    episodes, questions, identities = [], [], {}
    for task in cat["tasks"]:
        name = task.get("task_name", task.get("task"))
        for layout in task["layouts"]:
            scene_rows = [rows[s["slot_id"]] for s in layout["slots"]]
            path = _attempt(run, name, layout["layout_id"], explicit)
            if path is None:
                continue
            result = read_json(path / "result.json")
            if (
                result.get("task_name") != name
                or result.get("layout_id") != layout["layout_id"]
            ):
                raise Native16Invalid("source_result_scene_mismatch")
            record = {
                "task_name": name,
                "layout_id": layout["layout_id"],
                "attempt": str(path.relative_to(run)),
                "episode_id": result.get("episode_id"),
                "outcome": result.get("status"),
            }
            episodes.append(record)
            for row in scene_rows:
                row.update(attempt=record["attempt"], episode_id=record["episode_id"])
            if result.get("status") not in {"success", "failure"}:
                for row in scene_rows:
                    row.update(
                        status="source_infra_error",
                        reasons=["source_episode_not_normal_completed"],
                    )
                continue
            try:
                selection = inspect_episode(path, task, layout)
            except (ValueError, RuntimeError, OSError, KeyError, TypeError) as error:
                for row in scene_rows:
                    row.update(
                        status="source_infra_error",
                        reasons=["source_evidence_invalid:" + str(error)],
                    )
                continue
            model = selection.get("model_identity", {})
            candidate_key = _candidate_key(model)
            if (
                candidate_key in identities
                and model.get("response_alias_scope")
                == "sealed_host_response_metadata_and_request_model"
            ):
                identities[candidate_key]["accepted_response_models"] = sorted(
                    set(identities[candidate_key].get("accepted_response_models", []))
                    | set(model.get("accepted_response_models", []))
                )
            else:
                identities[candidate_key] = copy.deepcopy(model)
            record.update(
                source_manifest_sha256=selection.get("source_manifest_sha256"),
                model_identity_sha256=candidate_key,
                diagnostic_only=selection.get(
                    "diagnostic_only", result.get("diagnostic_only", False)
                ),
            )
            if selection.get("reasons"):
                for row in scene_rows:
                    row.update(
                        status="source_infra_error", reasons=selection["reasons"]
                    )
                continue
            for row in scene_rows:
                row.update(status="not_reached", C2_score=0, C3_score=0, reasons=[])
            seen_stages = set()
            for checkpoint in selection["checkpoints"]:
                stages = checkpoint["event_stage_ids"]
                if seen_stages.intersection(stages) or set(stages) - set(
                    layout["public_stage_ids"]
                ):
                    raise Native16Invalid("checkpoint_stage_duplicate_or_outside_plan")
                seen_stages.update(stages)
                bound = [r for r in scene_rows if r["stage_id"] in stages]
                qid = (
                    "q_"
                    + fingerprint(
                        {
                            "episode": record["episode_id"],
                            "attempt": record["attempt"],
                            "snapshot": checkpoint["snapshot_id"],
                            "kind": checkpoint["snapshot_kind"],
                            "cutoff": checkpoint.get("cutoff_native_step"),
                            "events": checkpoint.get("native_event_ids", []),
                            "protocol": PROTOCOL,
                        }
                    )[:24]
                )
                qrecord = {
                    "question_id": qid,
                    "slot_ids": [r["slot_id"] for r in bound],
                    "checkpoint": checkpoint,
                    "episode": record["attempt"],
                    "model_identity_sha256": candidate_key,
                    "eligible": False,
                    "reasons": list(checkpoint.get("reasons", [])),
                }
                for row in bound:
                    row.update(
                        status="reached_reference_blocked",
                        C2_score=None,
                        C3_score=None,
                        question_id=qid,
                        reasons=qrecord["reasons"],
                    )
                if checkpoint.get("eligible") is not True:
                    questions.append(qrecord)
                    continue
                qroot = output / "questions" / qid
                (qroot / "private").mkdir(parents=True, mode=0o700)
                try:
                    view = load_checkpoint_state(path, checkpoint, selection)
                    compilation = compile_checkpoint(view, task, layout)
                    _private(qroot / "private/compilation.json", compilation)
                    qrecord["compilation_path"] = str(
                        (qroot / "private/compilation.json").relative_to(output)
                    )
                    qrecord["reasons"] = sorted(
                        {
                            r
                            for c in ("C2", "C3")
                            for r in compilation["eligibility"][c]["reasons"]
                        }
                    )
                    qualified = all(
                        compilation["eligibility"][c]["eligible"] for c in ("C2", "C3")
                    )
                    if qualified:
                        # Validate reference/schema independently of any model answer.
                        admissibility = score_answer("{}", compilation)
                        if not (
                            admissibility["C2_eligible"]
                            and admissibility["C3_eligible"]
                        ):
                            raise Native16Invalid(
                                "compiler_reference_not_fully_qualified"
                            )
                        meta = restore_checkpoint(
                            path, checkpoint, qroot / "private/context"
                        )
                        payload = read_json(
                            _safe(qroot / "private/context", meta["payload_path"])
                        )
                        question = _public_question(
                            cat, compilation, view["instruction"]
                        )
                        request = _request(payload, question)
                        write_new(qroot / "public/question.json", question)
                        _private(qroot / "private/request.json", request)
                        qrecord.update(
                            eligible=True,
                            request_path=str(
                                (qroot / "private/request.json").relative_to(output)
                            ),
                            request_sha256=file_sha(qroot / "private/request.json"),
                            public_question_path=str(
                                (qroot / "public/question.json").relative_to(output)
                            ),
                            context_metadata=meta,
                        )
                        for row in bound:
                            row.update(status="ready", reasons=[])
                except (
                    ValueError,
                    RuntimeError,
                    OSError,
                    KeyError,
                    TypeError,
                ) as error:
                    qrecord["reasons"].append(
                        "checkpoint_qualification_failed:" + str(error)
                    )
                for row in bound:
                    if row["status"] != "ready":
                        row["reasons"] = qrecord["reasons"] or [
                            "reference_not_qualified"
                        ]
                questions.append(qrecord)
            # Every consumed event must map to a retained planned slot.
            if {e["stage_id"] for e in selection["events"]} != seen_stages:
                raise Native16Invalid("selected_event_not_in_checkpoint_ledger")
    if len(identities) > 1:
        # Distinct backend versions or settings must never be merged as one model.
        raise Native16Invalid("run_contains_multiple_candidate_identities")
    model_id = next(iter(identities), None)
    bundle = {
        "schema": BUNDLE_SCHEMA,
        "protocol": PROTOCOL,
        "source_run": str(run),
        "catalogue_sha256": fingerprint(cat),
        "implementation_sources": implementation,
        "implementation_sha256": fingerprint(implementation),
        "attempt_selection": (
            "explicit_manifest"
            if explicit is not None
            else "latest_recorded_attempt_no_best_selection"
        ),
        "episodes": episodes,
        "model_identity": next(iter(identities.values()), {}),
        "model_id": model_id,
        "questions": questions,
        "slots": list(rows.values()),
        "model_calls": 0,
        "physical_control_steps_added": 0,
        "diagnostic_only": any(e.get("diagnostic_only") for e in episodes),
    }
    if _implementation() != implementation:
        raise Native16Invalid("implementation_changed_during_build")
    _private(output / "bundle.json", bundle)
    _private(
        output / "summary.json",
        aggregate_scores(cat, bundle["slots"], model_id=model_id),
    )
    _private(
        output / "answers-template.json",
        {
            "schema": ANSWERS_SCHEMA,
            "protocol": PROTOCOL,
            "bundle_sha256": file_sha(output / "bundle.json"),
            "model_id": model_id,
            "records": [],
        },
    )
    seal_directory(output)
    return validate_bundle(output)


def validate_bundle(bundle):
    root = Path(bundle).resolve(strict=True)
    verify_directory(root)
    value = read_json(root / "bundle.json")
    if (
        value.get("schema") != BUNDLE_SCHEMA
        or value.get("protocol") != PROTOCOL
        or value.get("model_calls") != 0
        or value.get("physical_control_steps_added") != 0
    ):
        raise Native16Invalid("bundle_schema_or_zero_call_contract_invalid")
    cat = load_catalogue(root / "private/catalogue.json")
    if fingerprint(cat) != value["catalogue_sha256"]:
        raise Native16Invalid("bundle_catalogue_changed")
    if value.get("implementation_sources") != _implementation() or value.get(
        "implementation_sha256"
    ) != fingerprint(value["implementation_sources"]):
        raise Native16Invalid("bundle_implementation_version_mismatch")
    summary = aggregate_scores(cat, value["slots"], model_id=value["model_id"])
    seen, bound = set(), set()
    rows = {r["slot_id"]: r for r in value["slots"]}
    for question in value["questions"]:
        qid = question["question_id"]
        if qid in seen or bound.intersection(question["slot_ids"]):
            raise Native16Invalid("bundle_duplicate_question_or_slot_binding")
        seen.add(qid)
        bound.update(question["slot_ids"])
        if not question["slot_ids"] or any(
            s not in rows or rows[s].get("question_id") != qid
            for s in question["slot_ids"]
        ):
            raise Native16Invalid("bundle_question_slot_binding_invalid")
        if question["eligible"]:
            request = _safe(root, question["request_path"])
            if file_sha(request) != question["request_sha256"]:
                raise Native16Invalid("bundle_request_changed")
            compilation = read_json(_safe(root, question["compilation_path"]))
            if not all(compilation["eligibility"][c]["eligible"] for c in ("C2", "C3")):
                raise Native16Invalid("bundle_eligible_reference_unknown")
            admissibility = score_answer("{}", compilation)
            if not (admissibility["C2_eligible"] and admissibility["C3_eligible"]):
                raise Native16Invalid("bundle_reference_not_fully_qualified")
            public = read_json(_safe(root, question["public_question_path"]))
            if read_json(request)["messages"][-1] != {
                "role": "user",
                "content": json.dumps(
                    public, ensure_ascii=False, allow_nan=False, sort_keys=True
                ),
            }:
                raise Native16Invalid("bundle_public_question_request_mismatch")
    if {
        r["slot_id"]
        for r in value["slots"]
        if r["status"] in {"ready", "reached_reference_blocked"}
    } != bound:
        raise Native16Invalid("bundle_reached_slot_without_question")
    return {
        "schema": "agentbench.native16.validation.v1",
        "protocol": PROTOCOL,
        "valid": True,
        "bundle": str(root),
        "bundle_sha256": file_sha(root / "bundle.json"),
        "model_id": value["model_id"],
        "planned_slots": len(rows),
        "reached_questions": len(seen),
        "ready_questions": sum(q["eligible"] for q in value["questions"]),
        "model_calls": 0,
        "physical_control_steps_added": 0,
        "summary": summary,
    }


def score_bundle(bundle, output, *, answers=None):
    validation = validate_bundle(bundle)
    root = Path(bundle).resolve(strict=True)
    frozen = read_json(root / "bundle.json")
    cat = load_catalogue(root / "private/catalogue.json")
    records = []
    if answers is not None:
        packet = strict_json_loads(Path(answers).read_text())
        if not isinstance(packet, dict):
            raise Native16Invalid("answers_packet_not_object")
        if (
            packet.get("schema") != ANSWERS_SCHEMA
            or packet.get("protocol") != PROTOCOL
            or packet.get("bundle_sha256") != validation["bundle_sha256"]
            or packet.get("model_id") != frozen["model_id"]
        ):
            raise Native16Invalid("answers_identity_or_bundle_mismatch")
        records = packet.get("records")
        if not isinstance(records, list):
            raise Native16Invalid("answers_records_invalid")
    known = {q["question_id"]: q for q in frozen["questions"] if q["eligible"]}
    first = {}
    for row in records:
        if not isinstance(row, dict) or row.get("question_id") not in known:
            raise Native16Invalid("answer_unknown_or_blocked_question")
        qid = row["question_id"]
        if qid in first:
            raise Native16Invalid("duplicate_answer_for_question")
        if row.get("request_sha256") != known[qid]["request_sha256"]:
            raise Native16Invalid("answer_request_mismatch")
        if row.get("response_status", "normal") not in {
            "normal",
            "infra_error",
            "pending",
        }:
            raise Native16Invalid("answer_response_status_invalid")
        first[qid] = row
    rows = copy.deepcopy(frozen["slots"])
    by_slot = {r["slot_id"]: r for r in rows}
    answers_scored = []
    for qid, q in known.items():
        response = first.get(qid)
        if response is None or response.get("response_status", "normal") != "normal":
            for sid in q["slot_ids"]:
                by_slot[sid].update(status="pending", C2_score=None, C3_score=None)
            continue
        compilation = read_json(_safe(root, q["compilation_path"]))
        scored = score_answer(response.get("answer_text"), compilation)
        answers_scored.append(
            {
                "question_id": qid,
                "request_sha256": q["request_sha256"],
                "answer_sha256": fingerprint(response),
                **scored,
            }
        )
        for sid in q["slot_ids"]:
            by_slot[sid].update(
                status="scored",
                C2_score=scored["C2_score"],
                C3_score=scored["C3_score"],
                grade=scored,
            )
    summary = aggregate_scores(cat, rows, model_id=frozen["model_id"])
    summary.update(
        bundle_sha256=validation["bundle_sha256"],
        catalogue_sha256=frozen["catalogue_sha256"],
        implementation_sha256=frozen["implementation_sha256"],
        model_identity=frozen["model_identity"],
        diagnostic_only=frozen["diagnostic_only"],
        source_run=frozen["source_run"],
        model_calls=0,
        physical_control_steps_added=0,
    )
    # This zero-call importer validates bindings but has no trusted transport
    # receipt. Hand-authored/synthetic answers can exercise the full pipeline,
    # yet may never be promoted to a real candidate's official result.
    summary["answer_provenance"] = (
        "unverified_import" if records else "no_imported_answers"
    )
    summary["answer_provenance_verified"] = not records
    summary["leaderboard_eligible"] = (
        summary["status"] == "complete"
        and not summary["diagnostic_only"]
        and summary["answer_provenance_verified"]
    )
    out = _output(output, [root, frozen["source_run"]])
    _private(out / "summary.json", summary)
    _private(out / "slots.json", {"protocol": PROTOCOL, "slots": rows})
    _private(
        out / "answers-scored.json", {"protocol": PROTOCOL, "records": answers_scored}
    )
    if answers is not None:
        _private(
            out / "imported-answers.json", strict_json_loads(Path(answers).read_text())
        )
    write_new(
        out / "provenance.json",
        {
            "protocol": PROTOCOL,
            "bundle": str(root),
            "bundle_sha256": validation["bundle_sha256"],
            "answers_sha256": file_sha(Path(answers)) if answers else None,
            "model_calls": 0,
        },
    )
    seal_directory(out)
    return summary


def write_leaderboard(score_paths, output):
    rows, models, catalogue_hashes, implementation_hashes = [], set(), set(), set()
    for path in score_paths:
        root = Path(path).resolve(strict=True)
        verify_directory(root)
        summary = read_json(root / "summary.json")
        if summary.get("protocol") != PROTOCOL or "leaderboard_eligible" not in summary:
            raise Native16Invalid("leaderboard_requires_scored_bundle")
        identity = summary["model_id"] or summary["source_run"]
        if identity in models:
            raise Native16Invalid("duplicate_leaderboard_model")
        models.add(identity)
        catalogue_hashes.add(summary["catalogue_sha256"])
        implementation_hashes.add(summary["implementation_sha256"])
        rows.append(
            {
                "model_id": identity,
                "model_identity": summary["model_identity"],
                "model": summary["model_identity"].get("model"),
                "provider": summary["model_identity"].get("provider"),
                "reasoning_effort": summary["model_identity"].get("reasoning_effort"),
                "source_run": summary["source_run"],
                "status": summary["status"],
                "leaderboard_eligible": summary["leaderboard_eligible"],
                "C2": summary["metrics"]["C2_score"],
                "C3": summary["metrics"]["C3_score"],
                "coverage": summary["coverage"],
                "C2_rank": None,
                "C3_rank": None,
            }
        )
    if len(catalogue_hashes) > 1:
        raise Native16Invalid("leaderboard_mixed_catalogue_versions")
    if len(implementation_hashes) > 1:
        raise Native16Invalid("leaderboard_mixed_implementation_versions")
    for metric in ("C2", "C3"):
        eligible = sorted(
            (r for r in rows if r["leaderboard_eligible"]),
            key=lambda r: (-r[metric], r["model_id"]),
        )
        previous, rank = None, None
        for i, row in enumerate(eligible, 1):
            if row[metric] != previous:
                rank, previous = i, row[metric]
            row[metric + "_rank"] = rank
    out = _output(output, score_paths)
    result = {
        "schema": "agentbench.native16.leaderboard.v1",
        "protocol": PROTOCOL,
        "catalogue_sha256": next(iter(catalogue_hashes), None),
        "implementation_sha256": next(iter(implementation_hashes), None),
        "rows": rows,
        "model_calls": 0,
    }
    write_new(out / "leaderboard.json", result)
    stream = io.StringIO()
    columns = [
        "model_id",
        "model",
        "provider",
        "reasoning_effort",
        "status",
        "leaderboard_eligible",
        "C2",
        "C3",
        "C2_rank",
        "C3_rank",
    ]
    writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    from ..storage import write_bytes_new

    write_bytes_new(out / "leaderboard.csv", stream.getvalue().encode())
    seal_directory(out)
    return result
