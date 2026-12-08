import gzip
import json

import pytest

from agentbench.e2rua import progress
from agentbench.e2rua.geometry import axis_error_deg, footprint, inside_polygon, polygon_clearance, stable_since

IDENT = [1.0, 0.0, 0.0, 0.0]
BOX = [[x, y, z] for x in (-.02, .02) for y in (-.02, .02) for z in (-.02, .02)]


def _attempt(tmp_path, initial, frames, report, success=False, status="native_completed"):
    a = tmp_path / "attempt"
    (a / "private/id24_new7").mkdir(parents=True)
    (a / "private/process_trace").mkdir(parents=True)
    (a / "sim").mkdir()
    (a / "private/id24_new7/initialization.json").write_text(json.dumps({"actual_initial_state": initial}))
    with gzip.open(a / "private/id24_new7/physics_evidence.jsonl.gz", "wt") as h:
        for f in frames:
            h.write(json.dumps(f) + "\n")
    (a / "private/process_trace/step-000001.json").write_text(json.dumps({"task_state": {"native_report": report}}))
    (a / "sim/evaluation_outcome.json").write_text(json.dumps(
        {"native_success": success if status == "native_completed" else None, "status": status}))
    return a


def _frame(t, z, held, supported="table"):
    return {"time": t, "poses": {"c0": [0, 0, z] + IDENT, "c1": [.3, 0, .8] + IDENT, "c2": [-.3, 0, .8] + IDENT},
            "derived": {"held_by": {"c0": "left" if held else None, "c1": None, "c2": None},
                        "supported": {"c0": None if held else supported, "c1": "table", "c2": "table"},
                        "released": {"c0": not held, "c1": True, "c2": True}}}


def _outlier_initial():
    obj = lambda x: {"bbox_vertices": BOX, "center_local": [0, 0, 0], "pose": [x, 0, .8] + IDENT}
    return {"target": "c0", "objects": {"c0": obj(0), "c1": obj(.3), "c2": obj(-.3)}}


def test_outlier_ladder_and_cap(tmp_path):
    frames = [_frame(round(.004 * i, 3), .8 + (.09 if i >= 100 else 0), i >= 20) for i in range(400)]
    a = _attempt(tmp_path, _outlier_initial(), frames, {"events": []})
    rec = progress.evaluate("find_category_outlier", a)
    reached = {m["id"]: m["reached_time_s"] for m in rec["milestones"]}
    assert reached["OUTLIER_GRASPED"] == pytest.approx(.28)
    assert reached["OUTLIER_LIFTED_8CM"] == pytest.approx(.4)
    assert reached["OUTLIER_HELD_HALF_SECOND"] == pytest.approx(.9)
    assert rec["subtask"] == .8 and rec["credit_source"] == progress.VERSION and not rec["native_success"]


def test_native_success_is_one_and_censored_is_failure(tmp_path):
    frames = [_frame(.004 * i, .8, False) for i in range(10)]
    ok = _attempt(tmp_path / "a", _outlier_initial(), frames, {"events": []}, success=True)
    assert progress.evaluate("find_category_outlier", ok)["subtask"] == 1.0
    stopped = _attempt(tmp_path / "b", _outlier_initial(), frames, {"events": []}, status="incomplete")
    rec = progress.evaluate("find_category_outlier", stopped)
    assert rec["native_success"] is False and rec["subtask"] == 0.0


def test_milestones_after_irreversible_failure_do_not_count(tmp_path):
    initial = {"objects": {"cup": {"bbox_vertices": BOX, "center_local": [0, 0, 0], "pose": [0, 0, .8] + IDENT}}}

    def f(t, dz, held):
        return {"time": t, "poses": {"cup": [0, 0, .8 + dz] + IDENT},
                "derived": {"held_by": {"cup": "left" if held else None}, "supported": {"cup": None if held else "table"},
                            "released": {"cup": not held}, "cup_tilt_deg": 1.0, "liquid": {"passed": True}}}
    frames = [f(.004 * i, .1 if i > 200 else 0, i > 10) for i in range(600)]
    report = {"events": [{"event": "irreversible_failure", "reason": "cup_tilt_exceeded", "time": .5}]}
    rec = progress.evaluate("hold_water_mug", _attempt(tmp_path, initial, frames, report))
    got = {m["id"] for m in rec["milestones"] if m["reached_time_s"] is not None}
    assert got == {"MUG_GRASPED"} and rec["subtask"] == .25
    assert rec["irreversible_failure"]["reason"] == "cup_tilt_exceeded"


def test_button_color_progress(tmp_path):
    initial = {"start_colors": [0, 0], "target_colors": [2, 1], "joint_press_ratio": .5, "joint_release_ratio": .9}
    ratios = []
    for button, presses in (("left_button", 1), ("right_button", 1)):
        for _ in range(presses):
            ratios += [{button: .3}, {button: 1.0}]
    frames, t = [], 0.0
    for r in [{}] + ratios:
        t += .004
        frames.append({"time": t, "poses": {}, "derived": {"button_ratios": {"left_button": 1.0, "right_button": 1.0, **r}}})
    rec = progress.evaluate("set_button_colors", _attempt(tmp_path, initial, frames, {"events": []}))
    got = {m["id"] for m in rec["milestones"] if m["reached_time_s"] is not None}
    # left needs 2 cycles (did 1), right needs 1 (done): 2 of 3 cycles -> 0.9 * 2/3
    assert got == {"ANY_BUTTON_PRESSED", "RIGHT_BUTTON_AT_TARGET_COLOR"}
    assert rec["subtask"] == pytest.approx(.6)


def test_owner_geometry_helpers():
    a = footprint(BOX, [0, 0, 0] + IDENT)
    b = footprint(BOX, [.1, 0, 0] + IDENT)
    assert polygon_clearance(a, b) == pytest.approx(.06)
    assert polygon_clearance(a, footprint(BOX, [.03, 0, 0] + IDENT)) == 0.0
    assert inside_polygon([0.01, 0.01], a) and not inside_polygon([.05, 0], a)
    assert axis_error_deg(179, 1) == pytest.approx(2)
    assert stable_since([0, .1, .2, .3], [True, True, False, True], .1) == pytest.approx(.1)
