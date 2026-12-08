"""Versioned scientific qualification for Ctrl observation histories."""

from pathlib import Path

from .common import file_ref, read, require, verify


def legacy_safe(run, cid):
    run = Path(run)
    original = run / "ctrl_inputs" / cid / "input.json"
    if not original.exists():
        return False
    value = read(original)
    if value.get("anchor_step") == 0 and "history_qualification" not in value:
        return True
    audit = run / "eval500_20261112_v1/ctrl_history_gripper_audit_v2/cases" / (cid + ".json")
    return audit.exists() and read(audit)["passed"] and read(audit)["input"] == file_ref(original)


def revised_receipt(run, cid):
    path = Path(run) / "eval500_20261112_v1/native_prediction_acceptance_v5/ctrl_world" / (cid + ".json")
    if not path.exists():
        return None
    row = read(path)
    require(row["passed"] and row["case_id"] == cid, "Wrong revised Ctrl receipt")
    for key in ("result", "native_input", "history_qualification", "validation", "native_parity"):
        verify(row[key])
    inputs = read(row["native_input"]["path"])
    require(inputs["history_qualification"] == row["history_qualification"], "Wrong revised history")
    proof = read(row["history_qualification"]["path"])
    require(proof["passed"] and proof["observation_state_binding"]["passed"], "Unqualified observation state")
    require(not proof["future_after_anchor_used"], "Future observation used")
    return path


def native_directory(stage):
    adapter = Path(stage) / "panels_adapter.json"
    if not adapter.exists():
        return None
    arguments = read(adapter)["arguments"]
    return Path(arguments[arguments.index("--native") + 1])


def stage_safe(run, stage):
    stage = Path(stage)
    cid = stage.parents[1].name
    directory = native_directory(stage)
    receipt = revised_receipt(run, cid)
    if receipt is not None and directory == Path(read(receipt)["result"]["path"]).parent:
        return True
    # Old invalid histories stay excluded even after a revised result is available.
    return legacy_safe(run, cid)
