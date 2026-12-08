from pathlib import Path

import pytest

from agentbench.id24 import leaderboard as lb
from agentbench.id24.cli import task_policies
from agentbench.id24.manifest import load_manifest
from agentbench import datapaths

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="module")
def manifest():
    return load_manifest(datapaths.contract("scenes/unibench-id24-v1.json"))


def slot(status, c2=None, c3=None, reasons=(), origin=None, sid="t/0/S"):
    return {"slot_id": sid, "status": status, "C2": c2, "C3": c3, "reasons": list(reasons), "score_origin": origin}


def test_slot_values_follow_the_fixed_policy(monkeypatch):
    assert lb._slot_value(slot("not_reached")) == (0.0, 0.0, "unreached_zero")
    assert lb._slot_value(slot("scored", 1, 0.5)) == (1.0, 0.5, "graded")
    blocked = slot("reached_reference_blocked", reasons=["failed_terminal_checkpoint_has_no_legal_continuation"])
    assert lb._slot_value(blocked)[2] == "policy_zero"
    for unknown in (slot("reached_reference_blocked", reasons=["original_response_not_normal"]),
                    slot("pending", reasons=["qa_first_response_infra_error"])):
        with pytest.raises(lb.Blocked):
            lb._slot_value(unknown)
        monkeypatch.setattr(lb, "POLICY_ZERO_SLOTS", {"t/0/S"})
        assert lb._slot_value(unknown) == (0.0, 0.0, "policy_zero")
        monkeypatch.setattr(lb, "POLICY_ZERO_SLOTS", set())
    with pytest.raises(lb.Blocked):  # explicit decisions never touch other states
        monkeypatch.setattr(lb, "POLICY_ZERO_SLOTS", {"t/0/S"})
        lb._slot_value(slot("ready"))


def _record(task, bank, *, score=1.0, slots=None, status="failure", progress=0.0, partial=True):
    rows = [{"question_id": q, "dimension": d, "group": g, "eligible": True, "status": "scored",
             "score": score, "score_origin": "graded"} for q, (d, g) in bank[task].items()]
    return {"source": "id24", "initial_rows": rows, "process_slots": slots,
            "outcome": {"environment_valid": True, "status": status, "native_success": status == "success",
                        "native_process_score_0_100": 100 * progress if partial else None}}


@pytest.mark.needs_data
def test_missing_process_blocks_only_c2_c3_and_formula_is_70_30(manifest):
    bank, policies = lb._bank(), task_policies(manifest)
    records = {}
    for case in manifest["cases"]:
        task = case["task_name"]
        process = [slot("not_reached", sid=f"{task}/x")] if policies[task]["process_applicable"] else None
        records[case["case_id"]] = _record(task, bank, slots=process, progress=0.5,
                                           partial=policies[task]["partial_score_available"])
    report = lb.reduce_family(manifest, records, policies, bank)
    m = report["metrics"]
    assert report["status"] == "complete" and m["A"] == m["B"] == m["C1"] == 1.0 and m["C2"] == m["C3"] == 0.0
    for task in report["tasks"]:
        t = task["metrics"]
        assert t["Overall"] == pytest.approx(.7 * t["Execution"] + .3 * t["VQA"])
    # One applicable case without process scores: C2/C3 blocked, initial and execution kept.
    case = next(c for c in manifest["cases"] if policies[c["task_name"]]["process_applicable"])
    records[case["case_id"]]["process_slots"] = None
    report = lb.reduce_family(manifest, records, policies, bank)
    assert report["status"] == "incomplete" and report["metrics"]["Overall"] is None
    assert report["metrics"]["A"] == 1.0 and report["metrics"]["Execution"] is not None
    assert any("no process checkpoints recorded" in b for b in report["blocked"])
