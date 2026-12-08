from pyrualean_full.decision_replay import ctrl_input_validity as validity
from pyrualean_full.decision_replay.common import file_ref, write


def test_repaired_prediction_does_not_revalidate_old_bad_stage(tmp_path, monkeypatch):
    cid = "case1"
    old = tmp_path / "cases" / cid / "ctrl_world/0001"
    new = tmp_path / "cases" / cid / "ctrl_world/0002"
    for stage, native in ((old, tmp_path / "old"), (new, tmp_path / "new")):
        write(stage / "panels_adapter.json", {"arguments": ["--native", str(native)]})
    receipt = tmp_path / "receipt.json"
    write(receipt, {"result": {"path": str(tmp_path / "new/result.json")}})
    monkeypatch.setattr(validity, "revised_receipt", lambda *args: receipt)
    monkeypatch.setattr(validity, "legacy_safe", lambda *args: False)
    assert not validity.stage_safe(tmp_path, old)
    assert validity.stage_safe(tmp_path, new)


def test_old_audit_cannot_validate_changed_input(tmp_path):
    cid = "case1"
    inp = tmp_path / "ctrl_inputs" / cid / "input.json"
    write(inp, {"anchor_step": 40, "history_qualification": {}})
    ref = file_ref(inp)
    write(tmp_path / "eval500_20261112_v1/ctrl_history_gripper_audit_v2/cases/case1.json", {
        "passed": True, "input": ref,
    })
    assert validity.legacy_safe(tmp_path, cid)
    inp.write_text('{"anchor_step": 41, "history_qualification": {}}')
    assert not validity.legacy_safe(tmp_path, cid)


def test_exact_zero_anchor_does_not_require_unavailable_history(tmp_path):
    write(tmp_path / "ctrl_inputs/case1/input.json", {"anchor_step": 0})
    assert validity.legacy_safe(tmp_path, "case1")
    assert not validity.legacy_safe(tmp_path, "missing")
