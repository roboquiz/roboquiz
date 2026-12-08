import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from agentbench.id24 import batch_qualification as batch
from agentbench.storage import read_json, seal_directory, verify_directory, write_new


@pytest.fixture
def rig(tmp_path, monkeypatch):
    manifest = {"cases": [{"case_id": f"unibench-id24-v1/{task}/ID{i + 1}", "task_name": task, "layout_id": i}
                          for task in ("z_task", "a_task") for i in range(2)]}
    machine = SimpleNamespace(asset_geometry=Path("assets.json"), id24_visual_qualification_root=None,
                              id24_visual_qualification_wait_seconds=0)
    state = dict(calls=[], mode="success", impl="impl-a", pause=False, process=True, probe=True)
    monkeypatch.setattr(batch, "resolve_cases", lambda m: [SimpleNamespace(id24_record=c) for c in m["cases"]])
    monkeypatch.setattr(batch, "_implementation", lambda m: dict(source_commit="commit", implementation_sha256=state["impl"], machine_sha256="machine"))
    monkeypatch.setattr(batch, "ID24SnapshotOracle", lambda *args, **kw: SimpleNamespace(kind="oracle"))
    monkeypatch.setattr(batch, "hold_probe", lambda **kw: (kw if 1 <= kw["steps"] <= 5 else (_ for _ in ()).throw(ValueError("bad_steps"))))

    def capture(case, machine, destination, *, gpu, oracle_factory, probe_callback):
        assert gpu == 3 and oracle_factory().kind == "oracle" and probe_callback["steps"] == 2
        state["calls"].append(case.id24_record["case_id"])
        destination.mkdir(parents=True, exist_ok=False)
        write_new(destination / "private/native.json", {"truth": "preserved"})
        if state["mode"] == "interrupt":
            raise KeyboardInterrupt()
        ready = state["mode"] != "pending"
        write_new(destination / "private/initial_dynamic_truth.json", {"dispatch_ready": ready})
        result = dict(status="failed" if state["mode"] == "failed" else "initialization_captured", vqa_dispatch_ready=ready)
        write_new(destination / "check_result.json", result)
        seal_directory(destination)
        if state["pause"]:
            (tmp_path / "campaign/PAUSE").write_text("boundary pause")
        return result

    def process(root, *, write_receipt):
        assert write_receipt is False
        verify_directory(root)
        return {"verified": state["process"]}

    def probe(root):
        verify_directory(root)
        if not state["probe"]:
            raise ValueError("probe_failed")
        return {"acknowledged_steps": 2}

    monkeypatch.setattr(batch, "capture_reset", capture)
    monkeypatch.setattr(batch, "verify_process_evidence", process)
    monkeypatch.setattr(batch, "verify_probe", probe)
    return manifest, machine, tmp_path / "campaign", state


def run(rig, **kwargs):
    manifest, machine, root, _ = rig
    return batch.run_batch(manifest, machine, root, operator="operator", **kwargs)


def test_batch_orders_id_first_and_resumes_without_recapture(rig):
    value = run(rig)
    assert value["status"] == "completed" and value["model_calls"] == 0 and not value["runtime_admitted"]
    state = rig[-1]
    assert state["calls"] == [f"unibench-id24-v1/{task}/ID{i}" for i in (1, 2) for task in ("a_task", "z_task")]
    assert run(rig)["status"] == "completed" and len(state["calls"]) == 4
    for row in value["cases"]:
        capture, audit = Path(row["capture"]), Path(row["audit"])
        verify_directory(capture); verify_directory(audit)
        assert not audit.is_relative_to(capture)
        assert set(p.name for p in capture.iterdir()) == {"private", "check_result.json", "EVIDENCE_MANIFEST.json"}


def test_failed_attempt_stops_and_retry_never_overwrites(rig):
    rig[-1]["mode"] = "failed"
    first = run(rig)
    assert first["status"] == "blocked" and len(rig[-1]["calls"]) == 1
    capture = Path(first["cases"][0]["capture"])
    frozen = {str(p.relative_to(capture)): p.read_bytes() for p in capture.rglob("*") if p.is_file()}
    assert run(rig)["status"] == "blocked" and len(rig[-1]["calls"]) == 1
    rig[-1]["mode"] = "success"
    second = run(rig, retry_failed=True)
    assert second["status"] == "completed" and second["cases"][0]["attempt"] == 2
    assert frozen == {str(p.relative_to(capture)): p.read_bytes() for p in capture.rglob("*") if p.is_file()}


def test_unsealed_interrupted_attempt_requires_explicit_new_attempt(rig):
    rig[-1]["mode"] = "interrupt"
    with pytest.raises(KeyboardInterrupt): run(rig)
    value = run(rig)
    assert value["status"] == "blocked" and value["cases"][0]["status"] == "incomplete"
    assert len(rig[-1]["calls"]) == 1
    rig[-1]["mode"] = "success"
    assert run(rig, retry_failed=True)["cases"][0]["attempt"] == 2


def test_pending_vqa_is_retained_and_never_claimed_passed(rig):
    rig[-1]["mode"] = "pending"
    first = run(rig)
    assert first["status"] == "pending_vqa" and first["counts"] == {"pending_vqa": 4}
    assert run(rig)["status"] == "pending_vqa" and len(rig[-1]["calls"]) == 4
    rig[-1]["mode"] = "success"
    retried = run(rig, retry_failed=True)
    assert retried["status"] == "pending_vqa" and len(rig[-1]["calls"]) == 4
    assert all(row["attempt"] == 1 for row in retried["cases"])


def test_zero_model_batch_never_waits_for_visual_review(rig, monkeypatch):
    rig[1].id24_visual_qualification_wait_seconds = 900
    waits = []

    def oracle(*args, **kwargs):
        waits.append(kwargs["wait_seconds"])
        return SimpleNamespace(kind="oracle")

    monkeypatch.setattr(batch, "ID24SnapshotOracle", oracle)
    rig[-1]["mode"] = "pending"
    assert run(rig)["status"] == "pending_vqa"
    assert waits == [0, 0, 0, 0]


def test_changed_implementation_marks_old_success_stale(rig):
    run(rig)
    rig[-1]["impl"] = "impl-b"
    value = run(rig)
    assert value["status"] == "blocked" and value["counts"] == {"stale": 4}
    assert len(rig[-1]["calls"]) == 4
    assert run(rig, retry_failed=True)["status"] == "completed"
    assert len(rig[-1]["calls"]) == 8


def test_changed_implementation_checks_uncovered_family_before_stale_success(rig):
    state = rig[-1]
    state["pause"] = True
    assert run(rig)["status"] == "paused"
    assert state["calls"] == ["unibench-id24-v1/a_task/ID1"]
    state.update(pause=False, impl="impl-b")
    (rig[2] / "PAUSE").unlink()
    value = run(rig, retry_failed=True)
    assert value["status"] == "completed"
    assert state["calls"][1:] == [
        "unibench-id24-v1/z_task/ID1", "unibench-id24-v1/a_task/ID1",
        "unibench-id24-v1/a_task/ID2", "unibench-id24-v1/z_task/ID2",
    ]
    assert value["cases"][0]["attempt"] == 2
    assert all(r["status"] == "completed" for r in value["cases"])


def test_stale_failure_is_retried_before_uncovered_later_tasks(rig):
    state = rig[-1]
    state["mode"] = "failed"
    assert run(rig)["status"] == "blocked"
    state.update(mode="success", impl="impl-b")
    assert run(rig, retry_failed=True)["status"] == "completed"
    assert state["calls"][:3] == [
        "unibench-id24-v1/a_task/ID1", "unibench-id24-v1/a_task/ID1",
        "unibench-id24-v1/z_task/ID1",
    ]


def test_pause_takes_effect_only_at_case_boundary(rig):
    rig[-1]["pause"] = True
    value = run(rig)
    assert value["status"] == "paused" and len(rig[-1]["calls"]) == 1
    assert value["cases"][0]["status"] == "completed"
    rig[-1]["pause"] = False
    (rig[2] / "PAUSE").unlink()
    assert run(rig)["status"] == "completed" and len(rig[-1]["calls"]) == 4


@pytest.mark.parametrize("verifier", ["process", "probe"])
def test_evidence_verification_failure_is_external_and_blocks(rig, verifier):
    rig[-1][verifier] = False
    value = run(rig)
    assert value["status"] == "blocked" and len(rig[-1]["calls"]) == 1
    verify_directory(Path(value["cases"][0]["capture"]))
    assert read_json(Path(value["cases"][0]["audit"]) / "result.json")["status"] == "failed"


def test_tampered_success_cannot_be_skipped_as_current(rig):
    value = run(rig)
    capture = Path(value["cases"][0]["capture"])
    (capture / "private/native.json").write_text("changed")
    resumed = run(rig)
    assert resumed["status"] == "blocked" and resumed["cases"][0]["status"] == "invalid_evidence"
    assert len(rig[-1]["calls"]) == 4


def test_cli_defaults_and_case_validation(rig, monkeypatch):
    manifest, machine, root, state = rig
    monkeypatch.setattr(batch, "load_manifest", lambda p: manifest)
    monkeypatch.setattr(batch, "load_machine", lambda p, r: machine)
    case = manifest["cases"][0]["case_id"]
    assert batch.main(["--output", str(root), "--operator", "operator", "--case", case]) == 0
    assert state["calls"] == [case]
    with pytest.raises(ValueError, match="unknown_or_duplicate"):
        run(rig, case_ids=["unknown"])
    with pytest.raises(ValueError, match="unknown_or_duplicate"):
        run(rig, case_ids=[case, case])
