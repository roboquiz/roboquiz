"""e²RUA subtask progress for tasks without a native partial score.

Why: 13 of the 24 tasks only report native success (0/100), so a model that
grasps the right object, lifts it and then drops it scores the same as one that
never moves. For the ten tasks the project designed itself (seven New7 tasks,
Conveyor, Pour, Pack) this module defines ordered milestones and replays them
offline from the sealed per-tick evidence of each attempt. No simulator runs,
no episode is replayed, and native success is never judged here:

* the subtask score is ``1.0`` exactly when the native outcome is success;
* otherwise it is the credit of the milestones reached, capped at ``CAP``;
* milestones count only before an irreversible native failure;
* tasks with a native partial score (Pack) keep it; milestones are only
  recorded for C2/C3.

Evidence:

* New7 tasks: ``private/id24_new7/physics_evidence.jsonl.gz`` -- every physics
  tick's poses and the owners' measured ``held_by/released/supported/...``
  signals, the exact inputs of the owners' online rule machine -- plus its
  frozen initial state and final report (events, failure).
* Conveyor / Pour: ``private/sim_trace/step-*.json`` object poses per native step.
* Pack: native process score in ``private/id24_native_events.ndjson``.

Geometric predicates reuse the owners' formulas and tolerances
(``agentbench.e2rua.geometry``) so a milestone means what the owner rule means.
"""

from __future__ import annotations

import gzip
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .geometry import (axis_error_deg, first_true, footprint, inside_polygon, object_center,
                       polygon_clearance, stable_since, tilt_deg, yaw_deg)

VERSION = "e2rua.progress.v1"
CAP = 0.9                      # best non-success credit; 1.0 is reserved for native success
NATIVE_DT = 0.04               # seconds per native control step (all ID24 runtimes)
GRASP_HOLD_S = 0.2             # held_by must persist this long to count as a grasp
HELD = ("left", "right")
NEW7_TASKS = ("find_category_outlier", "place_between_references", "mirror_pair_layout",
              "clear_keyboard_then_close_laptop", "hold_water_mug", "set_button_colors",
              "hold_button_until_cue")
TASKS = NEW7_TASKS + ("match_and_pick_from_conveyor", "pour_liquid_into_cup",
                      "pack_mixed_objects_into_box_v1")


class EvidenceMissing(RuntimeError):
    pass


@dataclass(frozen=True)
class Milestone:
    id: str
    text: str          # public wording (C2 option, verification question)
    credit: float


@dataclass
class Progress:
    task: str
    milestones: list            # [Milestone] for this case, in task order
    reached: dict               # milestone id -> first time (s)
    combine: str                # "max" ladder or "sum" of parallel parts
    failure: dict | None = None
    diagnostics: dict = field(default_factory=dict)
    native_partial: float | None = None   # 0..1 when the task has its own partial score

    def credit(self):
        """Best non-success credit: a ladder (max), parallel parts (sum), both, or color progress."""
        if self.native_partial is not None:
            return self.native_partial
        got = [m for m in self.milestones if m.id in self.reached]
        if not got:
            return 0.0
        if self.combine == "sum":
            value = sum(m.credit for m in got)
        elif self.combine == "mixed":   # per-object parts, then a ladder of whole-task stages
            parts = sum(m.credit for m in got if m.id.startswith("KEYBOARD_OBJECT_"))
            value = max(parts, max([m.credit for m in got if not m.id.startswith("KEYBOARD_OBJECT_")] or [0.0]))
        elif self.combine == "button":  # remaining color cycles, never below the first press
            value = max(.1 if "ANY_BUTTON_PRESSED" in self.reached else 0.0, .9 * self.diagnostics["color_progress"])
        else:
            value = max(m.credit for m in got)
        return min(CAP, value)


# ----------------------------------------------------------------- evidence io

def _json(path):
    return json.loads(Path(path).read_text())


def _new7(attempt):
    root = Path(attempt) / "private/id24_new7"
    try:
        metadata = _json(root / "initialization.json")
        initial = metadata["actual_initial_state"]
        with gzip.open(root / "physics_evidence.jsonl.gz", "rt") as handle:
            frames = [json.loads(line) for line in handle if line.strip()]
    except FileNotFoundError as error:
        raise EvidenceMissing(f"new7_evidence_missing:{Path(error.filename).name}") from None
    if not frames:
        raise EvidenceMissing("new7_physics_evidence_empty")
    times = [f["time"] for f in frames]
    if any(b <= a for a, b in zip(times, times[1:])):
        raise EvidenceMissing("new7_physics_clock_not_increasing")
    report = metadata.get("native_report") or _final_report(attempt)
    return initial, frames, report


def _final_report(attempt):
    steps = sorted((Path(attempt) / "private/process_trace").glob("step-*.json"))
    for path in reversed(steps):
        report = (_json(path).get("task_state") or {}).get("native_report")
        if report:
            return report
    raise EvidenceMissing("new7_final_report_missing")


def _sim_trace(attempt):
    steps = sorted((Path(attempt) / "private/sim_trace").glob("step-*.json"))
    if not steps:
        raise EvidenceMissing("sim_trace_missing")
    rows = [_json(p) for p in steps]
    ids = [r["native_step_id"] for r in rows]
    if ids != sorted(ids):
        raise EvidenceMissing("sim_trace_not_chronological")
    return rows


def native_success(attempt):
    """True only for a sealed native success.

    Episodes the policy stopped early or that ran out of a decision budget are
    sealed as ``incomplete``/``budget_censored`` with ``native_success: null``;
    the board counts them as failures, and so does this module.
    """
    outcome = _json(Path(attempt) / "sim/evaluation_outcome.json")
    value = outcome.get("native_success")
    if isinstance(value, bool):
        return value
    if value is None and outcome.get("status") in {"incomplete", "budget_censored"}:
        return False
    raise EvidenceMissing("native_success_missing")


# --------------------------------------------------------------------- helpers

def _until_failure(frames, failure):
    if not failure:
        return frames
    return [f for f in frames if f["time"] < failure["time"] - 1e-9]


def _failure(report):
    for event in report.get("events", []):
        if event.get("event") == "irreversible_failure":
            return {"reason": event.get("reason"), "time": float(event["time"])}
    return None


def _event_time(report, name):
    return next((float(e["time"]) for e in report.get("events", []) if e.get("event") == name), None)


def _put(reached, key, time):
    if time is not None:
        reached[key] = float(time)


def _held(frame, label):
    return (frame["derived"].get("held_by") or {}).get(label) in HELD


def _released_on(frame, label, support):
    d = frame["derived"]
    return (d.get("released") or {}).get(label) is True and (d.get("supported") or {}).get(label) == support


def _grasped(frames, label):
    return stable_since([f["time"] for f in frames], [_held(f, label) for f in frames], GRASP_HOLD_S)


# ----------------------------------------------------------------- New7 tasks

def _find_category_outlier(initial, frames, report):
    target = initial["target"]
    obj = initial["objects"][target]
    z0 = object_center(obj)[2]
    times = [f["time"] for f in frames]
    lifted = [_held(f, target) and object_center(obj, f["poses"][target])[2] - z0 >= .08 - 1e-9
              and (f["derived"].get("supported") or {}).get(target) is None for f in frames]
    reached = {}
    _put(reached, "OUTLIER_GRASPED", _grasped(frames, target))
    _put(reached, "OUTLIER_LIFTED_8CM", first_true(times, lifted))
    _put(reached, "OUTLIER_HELD_HALF_SECOND", stable_since(times, lifted, .5))
    wrong = sorted(k for k in initial["objects"] if k != target and _grasped(frames, k) is not None)
    milestones = [
        Milestone("OUTLIER_GRASPED", "The object of the odd category is grasped.", .3),
        Milestone("OUTLIER_LIFTED_8CM", "The odd-category object is lifted at least 8 cm, clear of the table.", .6),
        Milestone("OUTLIER_HELD_HALF_SECOND", "The lifted odd-category object has been held there for 0.5 s.", .8),
    ]
    return milestones, reached, "max", {"wrong_objects_grasped": wrong}


def _place_between_references(initial, frames, report):
    fig = "figurine"
    obj = initial["objects"][fig]
    mid = np.asarray(initial["midpoint"], float)
    radius = float(initial.get("radius", .05))
    times = [f["time"] for f in frames]
    near = [np.linalg.norm(object_center(obj, f["poses"][fig])[:2] - mid) <= radius + 1e-9 for f in frames]

    def placed(f, inside):
        if not (inside and _released_on(f, fig, "table")):
            return False
        poly = footprint(obj["bbox_vertices"], f["poses"][fig])
        return all(polygon_clearance(poly, footprint(initial["objects"][r]["bbox_vertices"], f["poses"][r])) >= .02 - 1e-9
                   for r in ("speaker", "bowl"))

    reached = {}
    _put(reached, "FIGURINE_GRASPED", _grasped(frames, fig))
    _put(reached, "FIGURINE_IN_MIDDLE_REGION", first_true(times, near))
    _put(reached, "FIGURINE_PLACED_WITH_CLEARANCE", stable_since(times, [placed(f, n) for f, n in zip(frames, near)], .5))
    milestones = [
        Milestone("FIGURINE_GRASPED", "The figurine is grasped.", .25),
        Milestone("FIGURINE_IN_MIDDLE_REGION", "The figurine center is within the middle region between the two references.", .5),
        Milestone("FIGURINE_PLACED_WITH_CLEARANCE", "The figurine stands released on the table in the middle region, clear of both references.", .8),
    ]
    return milestones, reached, "max", {}


def _mirror_pair_layout(initial, frames, report):
    times = [f["time"] for f in frames]
    reached, milestones = {}, []
    targets = initial["targets"]
    if not targets:
        raise EvidenceMissing("mirror_targets_empty")
    # Keep the original short-then-block checkpoint order and split each credit pool equally.
    grasp_credit, pose_credit = .1 / len(targets), .8 / len(targets)
    for label in sorted(targets, key=lambda k: (not k.startswith("loose_short"), k)):
        obj = initial["objects"][label]
        target = np.asarray(targets[label], float)
        kind, _, number = label.removeprefix("loose_").partition("_")
        name = {"short": "short loose object", "block": "loose block"}[kind]
        if number:
            name += " " + number
        yaw = None
        if kind == "short":
            yaw = initial.get("short_yaws", {}).get(label, initial.get("short_yaw"))
            if yaw is None:
                raise EvidenceMissing(f"mirror_target_yaw_missing:{label}")

        def placed(f, label=label, obj=obj, target=target, yaw=yaw):
            if np.linalg.norm(object_center(obj, f["poses"][label])[:2] - target) > .015 + 1e-9:
                return False
            if yaw is not None and axis_error_deg(yaw_deg(f["poses"][label]), yaw) > 15 + 1e-9:
                return False
            return _released_on(f, label, "table")

        key = label.upper()
        _put(reached, key + "_GRASPED", _grasped(frames, label))
        _put(reached, key + "_AT_MIRROR_POSE", stable_since(times, [placed(f) for f in frames], .5))
        milestones += [Milestone(key + "_GRASPED", f"The {name} is grasped.", grasp_credit),
                       Milestone(key + "_AT_MIRROR_POSE", f"The {name} rests released at its mirrored position"
                                 + (" and orientation." if yaw is not None else "."), pose_credit)]
    return milestones, reached, "sum", {}


def _clear_keyboard_then_close_laptop(initial, frames, report):
    obstacles = list(initial["obstacles"])
    times = [f["time"] for f in frames]
    mat_obj = initial["objects"]["mat"]
    reached, milestones = {}, []
    each = .45 / max(1, len(obstacles))

    def on_mat(f, label):
        if not _released_on(f, label, "mat"):
            return False
        mat = footprint(mat_obj["bbox_vertices"], f["poses"]["mat"])
        return all(inside_polygon(p, mat) for p in footprint(initial["objects"][label]["bbox_vertices"], f["poses"][label]))

    for i, label in enumerate(obstacles, 1):
        key = f"KEYBOARD_OBJECT_{i}_ON_MAT"
        _put(reached, key, stable_since(times, [on_mat(f, label) for f in frames], .5))
        milestones.append(Milestone(key, f"Keyboard object {i} rests released and fully on the mouse mat.", each))
    cleared = _event_time(report, "all_obstacles_cleared")
    if cleared is not None and frames and cleared < frames[-1]["time"] + 1e-9:
        reached["ALL_KEYBOARD_OBJECTS_CLEARED"] = cleared
    angle0 = float(initial["open_angle_deg"])
    after = [f for f in frames if cleared is not None and f["time"] >= cleared]
    half = [float(f["derived"]["laptop_angle_deg"]) <= angle0 / 2 for f in after]
    closed = [float(f["derived"]["laptop_angle_deg"]) <= 10 + 1e-9 and f["derived"].get("lid_released") is True
              and all(on_mat(f, label) for label in obstacles) for f in after]
    _put(reached, "LID_HALF_CLOSED", first_true([f["time"] for f in after], half))
    _put(reached, "LID_CLOSED_AND_RELEASED", first_true([f["time"] for f in after], closed))
    milestones += [
        Milestone("ALL_KEYBOARD_OBJECTS_CLEARED", "Every keyboard object has stayed on the mat for 0.5 s before the lid moved.", .5),
        Milestone("LID_HALF_CLOSED", "After clearing, the lid is closed to half of its initial opening angle.", .7),
        Milestone("LID_CLOSED_AND_RELEASED", "The lid is closed within 10 degrees and released, with the objects still on the mat.", .85),
    ]
    return milestones, reached, "mixed", {}


def _hold_water_mug(initial, frames, report):
    cup = "cup"
    z0 = initial["objects"][cup]["pose"][2]
    times = [f["time"] for f in frames]
    lift = [_held(f, cup) and f["poses"][cup][2] - z0 >= .01 - 1e-9 for f in frames]

    def held(f):
        d = f["derived"]
        dz = f["poses"][cup][2] - z0
        return (.08 - 1e-9 <= dz <= .12 + 1e-9 and float(d.get("cup_tilt_deg", 180)) <= 8 + 1e-9 and _held(f, cup)
                and (d.get("supported") or {}).get(cup) is None and (d.get("liquid") or {}).get("passed") is True)

    band = [held(f) for f in frames]
    reached = {}
    _put(reached, "MUG_GRASPED", _grasped(frames, cup))
    _put(reached, "MUG_LIFT_STARTED", first_true(times, lift))
    _put(reached, "MUG_IN_HOLD_BAND", first_true(times, band))
    _put(reached, "MUG_HELD_HALF_SECOND", stable_since(times, band, .5))
    milestones = [
        Milestone("MUG_GRASPED", "The water mug is grasped.", .25),
        Milestone("MUG_LIFT_STARTED", "The grasped mug has risen at least 1 cm.", .45),
        Milestone("MUG_IN_HOLD_BAND", "The mug is held 8-12 cm above its start, upright within 8 degrees, water retained.", .7),
        Milestone("MUG_HELD_HALF_SECOND", "The mug has stayed in that band for 0.5 s.", .85),
    ]
    return milestones, reached, "max", {}


def _set_button_colors(initial, frames, report):
    press = float(initial.get("joint_press_ratio", .5))
    release = float(initial.get("joint_release_ratio", .9))
    labels = ("left_button", "right_button")
    colors = {k: int(c) for k, c in zip(labels, initial["start_colors"])}
    target = dict(zip(labels, (int(c) for c in initial["target_colors"])))
    need = {k: (target[k] - colors[k]) % 3 for k in labels}
    total = sum(need.values())
    phase = {k: "released" for k in labels}
    reached, best = {}, 0.0
    for f in frames:
        ratios = f["derived"].get("button_ratios") or {}
        for k in labels:
            r = float(ratios[k])
            if r <= press and "ANY_BUTTON_PRESSED" not in reached:
                reached["ANY_BUTTON_PRESSED"] = f["time"]
            if phase[k] == "released" and r <= press:
                phase[k] = "pressed"
            elif phase[k] == "pressed" and r >= release:
                phase[k] = "released"
                colors[k] = (colors[k] + 1) % 3
                if need[k] and colors[k] == target[k]:
                    reached.setdefault(k.upper() + "_AT_TARGET_COLOR", f["time"])
        if total:
            best = max(best, 1 - sum((target[k] - colors[k]) % 3 for k in labels) / total)
    milestones = [Milestone("ANY_BUTTON_PRESSED", "A button has been pressed.", .1)]
    for k in labels:
        if need[k]:
            side = k.split("_")[0]
            milestones.append(Milestone(k.upper() + "_AT_TARGET_COLOR",
                                        f"The {side} button has reached its requested color.", round(.9 * need[k] / total, 6)))
    return milestones, reached, "button", {"color_progress": round(best, 6), "cycles_needed": need}


def _hold_button_until_cue(initial, frames, report, failure):
    times = [f["time"] for f in frames]
    head = [float((f["derived"].get("button_ratios") or {}).get("button", 1)) <= .5
            and f["derived"].get("button_contact_part") == "head" for f in frames]
    reached = {}
    _put(reached, "MALLET_GRASPED", _grasped(frames, "mallet"))
    _put(reached, "BUTTON_PRESSED_WITH_MALLET_HEAD", first_true(times, head))
    start = _event_time(report, "valid_hold_started")
    end = failure["time"] if failure else (frames[-1]["time"] if frames else 0.0)
    if start is not None and start < end:
        reached["VALID_HOLD_STARTED"] = start
        cue = start + float(initial["tau"])
        if cue <= end + 1e-9:
            reached["HELD_UNTIL_CUE"] = cue
    released = _event_time(report, "released_after_cue")
    if released is not None and released < end + 1e-9:
        reached["RELEASED_AFTER_CUE"] = released
    milestones = [
        Milestone("MALLET_GRASPED", "The mallet is grasped.", .2),
        Milestone("BUTTON_PRESSED_WITH_MALLET_HEAD", "The button is pressed down with the mallet head.", .35),
        Milestone("VALID_HOLD_STARTED", "A centered mallet-head hold on the button has started.", .5),
        Milestone("HELD_UNTIL_CUE", "The button has been held down until the cue.", .7),
        Milestone("RELEASED_AFTER_CUE", "The button was released after the cue.", .85),
    ]
    return milestones, reached, "max", {}


NEW7 = {
    "find_category_outlier": _find_category_outlier,
    "place_between_references": _place_between_references,
    "mirror_pair_layout": _mirror_pair_layout,
    "clear_keyboard_then_close_laptop": _clear_keyboard_then_close_laptop,
    "hold_water_mug": _hold_water_mug,
    "set_button_colors": _set_button_colors,
    "hold_button_until_cue": _hold_button_until_cue,
}


def _evaluate_new7(task, attempt):
    initial, frames, report = _new7(attempt)
    failure = _failure(report)
    kept = _until_failure(frames, failure)
    args = (initial, kept, report, failure) if task == "hold_button_until_cue" else (initial, kept, report)
    milestones, reached, combine, diagnostics = NEW7[task](*args)
    return Progress(task, milestones, reached, combine, failure, diagnostics)


# ------------------------------------------------------------ Conveyor / Pour

def _conveyor(attempt):
    rows = _sim_trace(attempt)
    first = rows[0]["objects"]
    if "target1" not in first:
        raise EvidenceMissing("conveyor_target1_missing")
    z0 = {k: v["pose"][2] for k, v in first.items() if v.get("exists", True)}
    times = [r["native_step_id"] * NATIVE_DT for r in rows]
    dz = [r["objects"]["target1"]["pose"][2] - z0["target1"] for r in rows]
    reached = {}
    _put(reached, "TARGET_RAISED_2CM", first_true(times, [d >= .02 for d in dz]))
    _put(reached, "TARGET_RAISED_5CM", first_true(times, [d >= .05 for d in dz]))
    wrong = sorted(k for k in z0 if k not in ("target1", "camera_stand")
                   and any(r["objects"][k]["pose"][2] - z0[k] >= .02 for r in rows if k in r["objects"]))
    milestones = [
        Milestone("TARGET_RAISED_2CM", "The matching object has been raised at least 2 cm off the conveyor.", .4),
        Milestone("TARGET_RAISED_5CM", "The matching object has been raised at least 5 cm off the conveyor.", .7),
    ]
    return Progress("match_and_pick_from_conveyor", milestones, reached, "max", None,
                    {"wrong_objects_raised": wrong, "max_target_rise_m": round(max(dz), 4)})


def _pour(attempt):
    rows = _sim_trace(attempt)
    b0, c0 = rows[0]["objects"]["bottle"]["pose"], rows[0]["objects"]["cup"]["pose"]
    from .geometry import rotation_matrix
    up_local = rotation_matrix(b0[3:]).T @ np.array([0.0, 0.0, 1.0])
    times, lifted, over, pouring = [], [], [], []
    for r in rows:
        b, c = r["objects"]["bottle"]["pose"], r["objects"]["cup"]["pose"]
        times.append(r["native_step_id"] * NATIVE_DT)
        xy = math.hypot(b[0] - c[0], b[1] - c[1])
        tilt = tilt_deg(b, up_local)
        lifted.append(b[2] - b0[2] >= .03)
        over.append(xy <= .10 and b[2] >= c[2] + .05)
        pouring.append(tilt >= 60 and xy <= .12 and b[2] - b0[2] >= .02)   # held up, not a fallen bottle
    reached = {}
    _put(reached, "BOTTLE_LIFTED", first_true(times, lifted))
    _put(reached, "BOTTLE_ABOVE_CUP", first_true(times, over))
    t_pour = first_true(times, pouring)
    _put(reached, "BOTTLE_TILTED_TO_POUR", t_pour)
    if t_pour is not None:
        up = [t >= t_pour and tilt_deg(r["objects"]["bottle"]["pose"], up_local) <= 30 for t, r in zip(times, rows)]
        _put(reached, "BOTTLE_RETURNED_UPRIGHT", first_true(times, up))
    milestones = [
        Milestone("BOTTLE_LIFTED", "The bottle has been lifted at least 3 cm.", .2),
        Milestone("BOTTLE_ABOVE_CUP", "The bottle is held above the cup.", .4),
        Milestone("BOTTLE_TILTED_TO_POUR", "The raised bottle is tilted at least 60 degrees next to the cup to pour.", .6),
        Milestone("BOTTLE_RETURNED_UPRIGHT", "After pouring, the bottle has been returned upright.", .8),
    ]
    return Progress("pour_liquid_into_cup", milestones, reached, "max", None,
                    {"proxy": "bottle_kinematics_only; fluid fraction needs the owners' affine particle readback"})


def _pack(attempt):
    path = Path(attempt) / "private/id24_native_events.ndjson"
    if not path.exists():
        raise EvidenceMissing("pack_native_events_missing")
    reached, last = {}, None
    for line in path.read_text().splitlines():
        meta = json.loads(line).get("metadata") or {}
        score = meta.get("native_process_score")
        if score is None:
            continue
        last = float(score)
        for k in range(1, 5):
            if last >= 25 * k - 1e-9:
                reached.setdefault(f"OBJECTS_PACKED_{k}", meta["native_control_step"] * NATIVE_DT)
    milestones = [Milestone(f"OBJECTS_PACKED_{k}", f"{k} of the 4 objects are packed in the box in the required order.", .25 * k)
                  for k in range(1, 5)]
    p = Progress("pack_mixed_objects_into_box_v1", milestones, reached, "max", None, {"source": "native_partial"})
    p.native_partial = None if last is None else last / 100
    return p


# ------------------------------------------------------------------- public api

def evaluate(task, attempt):
    """Return the progress record of one sealed attempt (no simulator, no model)."""
    if task in NEW7:
        progress = _evaluate_new7(task, attempt)
    elif task == "match_and_pick_from_conveyor":
        progress = _conveyor(attempt)
    elif task == "pour_liquid_into_cup":
        progress = _pour(attempt)
    elif task == "pack_mixed_objects_into_box_v1":
        progress = _pack(attempt)
    else:
        raise KeyError(f"no e2rua progress spec for {task}")
    success = native_success(attempt)
    score = 1.0 if success else progress.credit()
    return {
        "schema": "agentbench.e2rua.progress.v1", "version": VERSION, "task": task, "attempt": str(attempt),
        "native_success": success, "subtask": round(float(score), 6),
        "credit_source": "native_success" if success else ("native_partial" if progress.native_partial is not None else VERSION),
        "milestones": [{"id": m.id, "text": m.text, "credit": m.credit,
                        "reached_time_s": progress.reached.get(m.id),
                        "reached_native_step": None if m.id not in progress.reached
                        else int(round(progress.reached[m.id] / NATIVE_DT))} for m in progress.milestones],
        "irreversible_failure": progress.failure, "diagnostics": progress.diagnostics,
    }
