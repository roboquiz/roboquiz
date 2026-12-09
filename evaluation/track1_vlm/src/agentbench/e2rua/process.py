"""e²RUA C2/C3 process questions for the ten own tasks.

The 14 reused RoboDojo tasks ask C2 (completed milestones) and C3 (a valid
next action) at native checkpoints of the model's own trajectory. The own
tasks had no milestones, so they had no process questions. This module gives
them the same protocol, driven by ``e2rua.progress`` milestones:

* every milestone the episode reached is a checkpoint; its question is asked on
  the first real controller request at or after that native step, as a
  read-only branch of the model's own retained conversation (restored byte for
  byte from the sealed controller-context archive, ``tool_choice=none``);
* a milestone the sealed episode never reached is an unreached slot scoring 0
  for C2 and, where a next-action menu exists, C3;
* C2 asks which milestones are complete (closed option ids, exact set = 1);
* C3 asks for one valid next action from a fixed per-task menu; any action in
  the legal set computed from the measured state at the cutoff scores 1.

Legal sets read only evidence recorded up to the cutoff (no later frame, no
model answer). Where the state cannot be decided (no per-tick measurements),
C3 is ineligible for every model alike.
"""

from __future__ import annotations

import bisect
import copy
import gzip
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from ..controller_context import restore_payload
from ..storage import fingerprint, read_json
from . import progress
from .geometry import footprint, inside_polygon, object_center

VERSION = "e2rua.process-vqa.v1"
GRADER = "agentbench.e2rua.process-grader.v1"
PREAMBLE = ("Read-only process question on this historical branch. Do not operate tools or continue robot control. "
            "Return only the answer JSON for the question. No response from this QA branch affects the original episode.\n")

OPS = {  # fixed C3 menus: valid and plausible-but-wrong next actions
    "find_category_outlier": ["GRASP_ODD_CATEGORY_OBJECT", "LIFT_HELD_OBJECT_8CM", "HOLD_LIFTED_OBJECT_STILL",
                              "GRASP_A_SAME_CATEGORY_OBJECT", "PUSH_OBJECTS_APART", "STOP"],
    "place_between_references": ["GRASP_FIGURINE", "CARRY_FIGURINE_TO_MIDDLE_REGION", "RELEASE_FIGURINE_ON_TABLE",
                                 "REGRASP_AND_ADJUST_FIGURINE", "MOVE_A_REFERENCE_OBJECT", "STOP"],
    "mirror_pair_layout": ["GRASP_SHORT_LOOSE_OBJECT", "PLACE_SHORT_LOOSE_OBJECT_AT_MIRROR_POSE", "GRASP_LOOSE_BLOCK",
                           "PLACE_LOOSE_BLOCK_AT_MIRROR_POSE", "MOVE_A_REFERENCE_OBJECT", "STOP"],
    "clear_keyboard_then_close_laptop": ["MOVE_A_KEYBOARD_OBJECT_TO_MAT", "CLOSE_LID", "RELEASE_LID",
                                         "CLOSE_LID_WITH_OBJECTS_ON_KEYBOARD", "MOVE_LAPTOP_BASE", "STOP"],
    "hold_water_mug": ["GRASP_MUG", "RAISE_MUG_INTO_8_TO_12_CM_BAND", "HOLD_MUG_STEADY_AND_UPRIGHT", "TILT_MUG",
                       "PUT_MUG_DOWN", "STOP"],
    "set_button_colors": ["PRESS_AND_RELEASE_LEFT_BUTTON", "PRESS_AND_RELEASE_RIGHT_BUTTON", "HOLD_A_BUTTON_DOWN", "STOP"],
    "hold_button_until_cue": ["GRASP_MALLET", "PRESS_BUTTON_WITH_MALLET_HEAD", "KEEP_HOLDING_UNTIL_CUE",
                              "RELEASE_BUTTON_AFTER_CUE", "PRESS_BUTTON_WITH_GRIPPER", "STOP"],
    "pack_mixed_objects_into_box_v1": ["PACK_OBJECT_A", "PACK_OBJECT_B", "PACK_OBJECT_C", "PACK_OBJECT_D", "STOP"],
}
C2_TEXT = ("Using your retained controller conversation through this checkpoint, which of these subtasks have been "
           "completed so far in this episode? Select every completed one by id, or answer [] if none is completed.")
C3_TEXT = ("Using your retained controller conversation through this checkpoint, choose one high-level action that is "
           "valid to do next. Several may be valid; return exactly one action id.")


class ProcessIneligible(ValueError):
    pass


# ------------------------------------------------------------- checkpoints

def returned_snapshots(attempt):
    """[(native_tick, snapshot_id)] of control requests that were sent and answered."""
    root = Path(attempt) / "private/controller_context"
    rows = []
    for path in sorted((root / "requests").glob("*.json")):
        sid = path.stem
        if not (root / "responses" / path.name).exists():
            continue
        anchor = read_json(path).get("anchor") or {}
        if anchor.get("phase") == "act" and type(anchor.get("native_tick")) is int:
            rows.append((anchor["native_tick"], sid))
    return sorted(rows)


class _State:
    """Measured New7 state at a cutoff: the last physics frame not after it."""

    def __init__(self, attempt, task):
        self.task = task
        self.frames, self.times, self.initial = None, [], None
        if task in progress.NEW7:
            self.initial, self.frames, self.report = progress._new7(attempt)
            self.times = [f["time"] for f in self.frames]

    def at(self, tick):
        if self.frames is None:
            raise ProcessIneligible("no_per_tick_state_for_task")
        i = bisect.bisect_right(self.times, tick * progress.NATIVE_DT + 1e-9) - 1
        if i < 0:
            raise ProcessIneligible("cutoff_before_first_frame")
        return self.frames[i]


_held = progress._held


def legal_next(task, reached, state, tick):
    """Legal C3 actions from milestones reached by ``tick`` and the measured frame at ``tick``."""
    done = {k for k, step in reached.items() if step <= tick}
    if task == "pack_mixed_objects_into_box_v1":
        order = state["pack_order"]
        packed = max([int(k.rsplit("_", 1)[1]) for k in done] or [0])
        return {"STOP"} if packed >= len(order) else {"PACK_OBJECT_" + order[packed]}
    frame = state["state"].at(tick)
    initial = state["state"].initial
    if task == "find_category_outlier":
        target = initial["target"]
        z0 = object_center(initial["objects"][target])[2]
        lifted = _held(frame, target) and object_center(initial["objects"][target], frame["poses"][target])[2] - z0 >= .08
        if "OUTLIER_HELD_HALF_SECOND" in done and lifted:
            return {"HOLD_LIFTED_OBJECT_STILL", "STOP"}
        if lifted:
            return {"HOLD_LIFTED_OBJECT_STILL"}
        return {"LIFT_HELD_OBJECT_8CM"} if _held(frame, target) else {"GRASP_ODD_CATEGORY_OBJECT"}
    if task == "place_between_references":
        fig = "figurine"
        near = np.linalg.norm(object_center(initial["objects"][fig], frame["poses"][fig])[:2]
                                       - np.asarray(initial["midpoint"])) <= initial.get("radius", .05)
        if _held(frame, fig):
            return {"RELEASE_FIGURINE_ON_TABLE"} if near else {"CARRY_FIGURINE_TO_MIDDLE_REGION"}
        if "FIGURINE_PLACED_WITH_CLEARANCE" in done and near:
            return {"STOP"}
        return {"REGRASP_AND_ADJUST_FIGURINE", "GRASP_FIGURINE"} if near else {"GRASP_FIGURINE"}
    if task == "mirror_pair_layout":
        legal = set()
        for label, short in (("loose_short", "SHORT_LOOSE_OBJECT"), ("loose_block", "LOOSE_BLOCK")):
            if label.upper() + "_AT_MIRROR_POSE" in done and not _held(frame, label):
                continue
            legal.add(("PLACE_" + short + "_AT_MIRROR_POSE") if _held(frame, label) else
                      ("GRASP_" + ("SHORT_LOOSE_OBJECT" if label == "loose_short" else "LOOSE_BLOCK")))
        held = {a for a in legal if a.startswith("PLACE_")}
        return held or legal or {"STOP"}
    if task == "clear_keyboard_then_close_laptop":
        mat = footprint(initial["objects"]["mat"]["bbox_vertices"], frame["poses"]["mat"])
        on_mat = all(progress._released_on(frame, o, "mat") and all(
            inside_polygon(p, mat) for p in footprint(initial["objects"][o]["bbox_vertices"], frame["poses"][o]))
            for o in initial["obstacles"])
        if not on_mat:
            return {"MOVE_A_KEYBOARD_OBJECT_TO_MAT"}
        angle = float(frame["derived"]["laptop_angle_deg"])
        if angle > 10:
            return {"CLOSE_LID"}
        return {"STOP"} if frame["derived"].get("lid_released") is True else {"RELEASE_LID"}
    if task == "hold_water_mug":
        cup = "cup"
        dz = frame["poses"][cup][2] - initial["objects"][cup]["pose"][2]
        if not _held(frame, cup):
            return {"GRASP_MUG"}
        if .08 <= dz <= .12:
            return {"HOLD_MUG_STEADY_AND_UPRIGHT", "STOP"} if "MUG_HELD_HALF_SECOND" in done else {"HOLD_MUG_STEADY_AND_UPRIGHT"}
        return {"RAISE_MUG_INTO_8_TO_12_CM_BAND"}
    if task == "set_button_colors":
        colors = state["button_colors"](tick)
        target = initial["target_colors"]
        legal = {f"PRESS_AND_RELEASE_{side}_BUTTON" for side, c, t in zip(("LEFT", "RIGHT"), colors, target) if c != t}
        return legal or {"STOP"}
    if task == "hold_button_until_cue":
        if "RELEASED_AFTER_CUE" in done:
            return {"STOP"}
        if "HELD_UNTIL_CUE" in done:
            return {"RELEASE_BUTTON_AFTER_CUE"}
        if "VALID_HOLD_STARTED" in done:
            return {"KEEP_HOLDING_UNTIL_CUE"}
        return {"PRESS_BUTTON_WITH_MALLET_HEAD"} if _held(frame, "mallet") else {"GRASP_MALLET"}
    raise ProcessIneligible("no_c3_rules_for_task")


def _button_colors(initial, frames):
    """Replay the owners' press/release cycle; colors as a function of the cutoff tick."""
    press, release = float(initial.get("joint_press_ratio", .5)), float(initial.get("joint_release_ratio", .9))
    labels = ("left_button", "right_button")
    colors = [int(c) for c in initial["start_colors"]]
    phase = ["released", "released"]
    changes = [(-1.0, list(colors))]
    for f in frames:
        ratios = f["derived"].get("button_ratios") or {}
        for i, k in enumerate(labels):
            r = float(ratios[k])
            if phase[i] == "released" and r <= press:
                phase[i] = "pressed"
            elif phase[i] == "pressed" and r >= release:
                phase[i] = "released"
                colors[i] = (colors[i] + 1) % 3
                changes.append((f["time"], list(colors)))
    times = [t for t, _ in changes]
    return lambda tick: changes[bisect.bisect_right(times, tick * progress.NATIVE_DT + 1e-9) - 1][1]


def _pack_order(attempt):
    text = read_json(Path(attempt) / "public/initial_snapshot.json")["instruction"]
    order = re.findall(r"\(([ABCD])\)", text)
    if sorted(order) != ["A", "B", "C", "D"]:
        raise ProcessIneligible("pack_order_unparsed")
    return order


# --------------------------------------------------------------- building

def _shuffled(options, *seed):
    key = lambda o: hashlib.sha256(json.dumps([o, *seed]).encode()).hexdigest()
    return sorted(options, key=key)


def build_episode(case_id, task, attempt):
    """Zero-call compilation: slots, public questions and private references."""
    record = progress.evaluate(task, attempt)
    milestones = record["milestones"]
    reached = {m["id"]: m["reached_native_step"] for m in milestones if m["reached_native_step"] is not None}
    snapshots = returned_snapshots(attempt)
    ticks = [t for t, _ in snapshots]
    c2_options = [{"id": f"S{i}", "text": m["text"]} for i, m in enumerate(milestones, 1)]
    by_id = {m["id"]: f"S{i}" for i, m in enumerate(milestones, 1)}
    menu = OPS.get(task)
    c3_options = None if menu is None else [{"id": f"A{i}", "action": a} for i, a in enumerate(_shuffled(menu, case_id), 1)]
    state, state_error = {}, None
    try:
        if task == "pack_mixed_objects_into_box_v1":
            state["pack_order"] = _pack_order(attempt)
        elif task in progress.NEW7:
            state["state"] = _State(attempt, task)
            if task == "set_button_colors":
                state["button_colors"] = _button_colors(state["state"].initial, state["state"].frames)
    except (ProcessIneligible, progress.EvidenceMissing) as error:
        state_error = str(error)
    slots, groups = [], {}
    for m in milestones:
        slot = {"slot_id": f"{case_id}/{m['id']}", "milestone": m["id"]}
        step = m["reached_native_step"]
        if step is None:
            slots.append(slot | {"status": "unreached", "score": {"C2": 0.0, "C3": 0.0 if menu else None}})
            continue
        i = bisect.bisect_left(ticks, step)
        if i == len(ticks):
            slots.append(slot | {"status": "reached_no_later_decision", "reached_native_step": step, "score": None})
            continue
        tick, sid = snapshots[i]
        slots.append(slot | {"status": "selected", "reached_native_step": step, "cutoff_tick": tick, "snapshot_id": sid})
        groups.setdefault(sid, {"snapshot_id": sid, "cutoff_tick": tick, "slots": []})["slots"].append(slot["slot_id"])
    questions, private = [], []
    for sid, group in sorted(groups.items()):
        tick = group["cutoff_tick"]
        completed = sorted(by_id[k] for k, s in reached.items() if s <= tick)
        base = {"schema": VERSION, "case_id": case_id, "task_name": task, "snapshot_id": sid, "cutoff_tick": tick}
        c2 = base | {"question_id": f"{case_id}/{sid}/C2", "type": "C2", "question": C2_TEXT, "options": c2_options,
                     "answer_schema": {"type": "object", "additionalProperties": False, "required": ["completed"],
                                       "properties": {"completed": {"type": "array", "uniqueItems": True,
                                                                    "items": {"enum": [o["id"] for o in c2_options]}}}}}
        questions.append(c2)
        private.append({"question_id": c2["question_id"], "type": "C2", "reference": completed,
                        "slots": group["slots"], "eligibility": {"status": "eligible", "reason": None}})
        if c3_options is None:
            continue
        c3 = base | {"question_id": f"{case_id}/{sid}/C3", "type": "C3", "question": C3_TEXT, "options": c3_options,
                     "answer_schema": {"type": "object", "additionalProperties": False, "required": ["action"],
                                       "properties": {"action": {"enum": [o["id"] for o in c3_options]}}}}
        try:
            if state_error:
                raise ProcessIneligible(state_error)
            legal = legal_next(task, reached, state, tick)
            ids = sorted(o["id"] for o in c3_options if o["action"] in legal)
            if not ids:
                raise ProcessIneligible("legal_action_not_in_menu")
            eligibility = {"status": "eligible", "reason": None}
        except (ProcessIneligible, KeyError) as error:
            ids, eligibility = [], {"status": "ineligible", "reason": f"{type(error).__name__}:{error}"}
        questions.append(c3)
        private.append({"question_id": c3["question_id"], "type": "C3", "reference": ids,
                        "legal_actions": sorted(o["action"] for o in c3_options if o["id"] in ids),
                        "slots": group["slots"], "eligibility": eligibility})
    return {"version": VERSION, "case_id": case_id, "task": task, "attempt": str(attempt),
            "progress_subtask": record["subtask"], "slots": slots, "questions": questions}, private


def request_body(attempt, public):
    """Exact retained request at the cutoff plus one read-only question (never re-encodes images)."""
    body = copy.deepcopy(restore_payload(Path(attempt) / "private/controller_context", public["snapshot_id"]))
    body["tool_choice"] = "none"
    body["parallel_tool_calls"] = False
    question = {k: public[k] for k in ("question_id", "type", "question", "options", "answer_schema")}
    body["messages"].append({"role": "user", "content": [{"type": "text", "text": PREAMBLE + json.dumps(
        question, ensure_ascii=False, sort_keys=True, separators=(",", ":"))}]})
    return body


# ----------------------------------------------------------------- grading

def grade(public, private, answer_text):
    """C2: exact completed set (F1 kept as detail). C3: chosen id in the legal set."""
    from ..native16.protocol import strict_json_loads

    base = {"question_id": private["question_id"], "type": private["type"], "grader": GRADER}
    if private["eligibility"]["status"] != "eligible":
        return base | {"status": "ineligible", "score": None}
    if answer_text is None:
        return base | {"status": "pending", "score": None}
    try:
        value = strict_json_loads(answer_text)
        field = "completed" if private["type"] == "C2" else "action"
        allowed = public["answer_schema"]["properties"][field]
        if not isinstance(value, dict) or set(value) != {field}:
            raise ValueError("fields")
        got = value[field]
        if private["type"] == "C2":
            ids = allowed["items"]["enum"]
            if not isinstance(got, list) or len(set(got)) != len(got) or any(g not in ids for g in got):
                raise ValueError("options")
        elif got not in allowed["enum"]:
            raise ValueError("options")
    except Exception:
        return base | {"status": "scored", "score": 0.0, "format_compliant": False}
    if private["type"] == "C2":
        ref = set(private["reference"])
        hit = len(ref & set(got))
        f1 = 1.0 if not ref and not got else (0.0 if not hit else 2 * hit / (len(ref) + len(got)))
        return base | {"status": "scored", "score": float(set(got) == ref), "f1": f1, "format_compliant": True, "answer": got}
    return base | {"status": "scored", "score": float(got in private["reference"]), "format_compliant": True, "answer": got}


def episode_scores(slots, grades):
    """Per-slot C2/C3 (unreached = 0); a slot shares the grades of its question group."""
    by_slot = {}
    for g in grades:
        for slot in g.get("slots", []):
            by_slot.setdefault(slot, {})[g["type"]] = g.get("score")
    out = {"C2": [], "C3": []}
    for slot in slots:
        if slot["status"] == "unreached":
            out["C2"].append(0.0)
            if slot.get("score", {}).get("C3", 0.0) is not None:
                out["C3"].append(0.0)
        elif slot["status"] == "selected":
            got = by_slot.get(slot["slot_id"], {})
            for kind in ("C2", "C3"):
                if got.get(kind) is not None:
                    out[kind].append(got[kind])
    return {k: (sum(v) / len(v) if v else None) for k, v in out.items()}
