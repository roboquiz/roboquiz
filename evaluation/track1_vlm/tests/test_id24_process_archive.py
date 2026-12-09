import copy
import json
from pathlib import Path

import pytest

from agentbench.id24 import process_archive as subject
from agentbench.id24.instructions import model_instruction
from agentbench.snapshot_v3.evidence import SnapshotEvidenceInvalid
from agentbench.storage import fingerprint, read_json, seal_directory, verify_directory, case_digest
from test_native16_archive import fixture as legacy_fixture, replace
from agentbench import datapaths

pytestmark = pytest.mark.needs_data

ROOT = Path(__file__).parents[1]


def fixture(tmp_path, monkeypatch, **kwargs):
    root, task, _ = legacy_fixture(tmp_path, monkeypatch, **kwargs)
    (root / "EVIDENCE_MANIFEST.json").unlink()  # Test-only fixture reseal.
    case = copy.deepcopy(next(c for c in json.loads((datapaths.contract("scenes/unibench-id24-v1.json")).read_text())["cases"] if c["task_name"] == "stack_bowls" and c["layout_id"] == 0))
    case["runtime"]["task_source"]["sha256"] = task["native_source"]["sha256"]
    instruction = model_instruction(case)
    result = read_json(root / "result.json")
    result.update(layout_id=0, instruction={"model_facing": instruction["text"]})
    replace(root / "result.json", result)
    replace(root / "private/initial_provenance.json", {"mode": "live_simulator", "simulator_initialized": True, "id24_case_contract_sha256": case_digest(case), "id24_case_id": case["case_id"]})
    replace(root / "private/instruction_normalization.json", instruction | {"episode_id": result["episode_id"], "first_native_step_id": 0})
    contract = read_json(root / "private/process_capture_contract.json")
    contract["native_reward_registration"]["score_meta"][0]["gradient"] = [15, 100]
    replace(root / "private/process_capture_contract.json", contract)
    for step in range(4):
        path = root / f"private/process_trace/step-{step:06d}.json"
        frame = read_json(path)
        frame["reward_state"]["score_meta"][0]["gradient"] = [15, 100]
        replace(path, frame)
    monkeypatch.setattr(subject, "AUDITED_NATIVE_SHA256", {})
    monkeypatch.setattr(subject, "ROBOQUIZ_NATIVE_SHA256", {})
    seal_directory(root)
    return root, case


def test_sealed_id24_selection_restores_own_first_return(tmp_path, monkeypatch):
    root, case = fixture(tmp_path, monkeypatch)
    selection = subject.inspect_id24_episode(root, case)
    assert selection["verified"] and selection["model_inference_calls"] == 0
    assert [e["native_event_step"] for e in selection["events"]] == [1, 2]
    assert len(selection["checkpoints"]) == 1
    point = selection["checkpoints"][0]
    assert point["cutoff_native_step"] == 3
    assert point["eligible"]
    trace = subject._trace_from_selection(case, selection)
    assert [e["native_score_value"] for e in trace["native_events"]] == [15, 100]
    view = subject.load_id24_checkpoint_state(root, point, selection, case)
    assert view["instruction"] == case["instruction"]["text"]
    assert len(view["frames"]) == len(view["truths"]) == 4
    assert view["context_sha256"] == point["historical_wire_sha256"]


def test_failed_first_response_is_not_replaced_by_later_success(tmp_path, monkeypatch):
    root, case = fixture(tmp_path, monkeypatch, ticks=(2, 3), statuses=("error", "normal"))
    selection = subject.inspect_id24_episode(root, case)
    point = selection["checkpoints"][0]
    assert point["cutoff_native_step"] == 2
    assert not point["eligible"]
    with pytest.raises(SnapshotEvidenceInvalid, match="context_unqualified"):
        subject.load_id24_checkpoint_state(root, point, selection, case)


def test_case_hash_and_score_gradient_are_not_inferred(tmp_path, monkeypatch):
    root, case = fixture(tmp_path, monkeypatch)
    wrong = copy.deepcopy(case)
    wrong["instruction"]["text"] = "Changed instruction"
    with pytest.raises(SnapshotEvidenceInvalid, match="case_or_live_reset_mismatch"):
        subject.inspect_id24_episode(root, wrong)
    (root / "EVIDENCE_MANIFEST.json").unlink()
    path = root / "private/process_capture_contract.json"
    data = read_json(path)
    data["native_reward_registration"]["score_meta"][0]["gradient"] = [0, 100]
    replace(path, data)
    seal_directory(root)
    with pytest.raises(SnapshotEvidenceInvalid, match="score_gradient_mismatch"):
        subject.inspect_id24_episode(root, case)


def test_zero_model_bundle_keeps_reached_without_grounding_blocked(tmp_path, monkeypatch):
    root, case = fixture(tmp_path / "source", monkeypatch)
    out = tmp_path / "output"
    result = subject.build_id24_episode(root, case, out)
    assert result["valid"] and result["slots"] == 2 and result["questions"] == 1
    assert result["ready"] == 0 and result["model_calls"] == 0
    bundle = read_json(out / "bundle.json")
    assert all(s["C2_score"] is None and s["C3_score"] is None for s in bundle["slots"])
    assert all(s["status"] == "reached_reference_blocked" for s in bundle["slots"])
    assert not list(out.rglob("request.json"))
    verify_directory(root)
    verify_directory(out)


def test_resealing_cannot_erase_a_real_arrival_as_unreached_zero(tmp_path, monkeypatch):
    root, case = fixture(tmp_path / "source", monkeypatch)
    out = tmp_path / "output"
    subject.build_id24_episode(root, case, out)
    bundle = read_json(out / "bundle.json")
    bundle["questions"] = []
    for slot in bundle["slots"]:
        slot.update(status="unreached", C2_score=0, C3_score=0)
    replace(out / "bundle.json", bundle)
    (out / "EVIDENCE_MANIFEST.json").unlink()
    seal_directory(out)
    with pytest.raises(SnapshotEvidenceInvalid, match="arrival_erased"):
        subject.validate_id24_bundle(out)
