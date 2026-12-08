# Derived from benchmark2027 capture commit f0e56acade267f9f8aeeb6ba3f51daa0f8dca423: new_scenes/rules.py
"""Online rules on measured frames. Missing physical evidence never passes."""
from __future__ import annotations

from copy import deepcopy
from collections import deque
from itertools import combinations
import math

import numpy as np

from .six_task_geometry import (axis_error_deg, footprint, inside_polygon, polygon_clearance,
                       pose_angle_deg, rotation, stable_window)
def object_center(obj, pose=None):
    p = obj['pose'] if pose is None else pose
    return rotation(p[3:]).apply(obj['center_local']) + p[:3]

from dataclasses import dataclass

@dataclass(frozen=True)
class _TaskSpec:
    code: str
    task_id: str

_CODES = {
    'find_category_outlier': 'B01',
    'place_between_references': 'B03',
    'mirror_pair_layout': 'B04',
    'clear_keyboard_then_close_laptop': 'B06',
    'hold_water_mug': 'B08',
    'hold_button_until_cue': 'B11',
}

def get_spec(task_id):
    return _TaskSpec(_CODES[task_id], task_id)



class EvidenceUnavailable(ValueError):
    pass


def required(frame, key):
    if key not in frame or frame[key] is None:
        raise EvidenceUnavailable(f"missing measured evidence: {key}")
    return frame[key]


class ButtonCycle:
    """A color transition is emitted at release, once per complete physical cycle."""
    def __init__(self, color=0, press=.5, release=.9):
        self.color = int(color)
        self.press = press
        self.release = release
        self.phase = "released"
        self.count = 0

    def update(self, ratio):
        if not math.isfinite(float(ratio)):
            raise EvidenceUnavailable("invalid joint ratio")
        changed = False
        if self.phase == "released" and ratio <= self.press:
            self.phase = "pressed"
        elif self.phase == "pressed" and ratio >= self.release:
            self.phase = "released"
            self.count += 1
            self.color = (self.color+1) % 3
            changed = True
        return changed


class TaskMachine:
    def __init__(self, initial):
        self.initial = deepcopy(initial)
        self.spec = get_spec(initial["task_id"])
        self.objects = initial["objects"]
        self.anchors = {k: v["pose"] for k, v in self.objects.items()}
        self.history = deque()
        self.last_time = None
        self.failed = None
        self.events = []
        self.cleared_at = None
        self.lift_started = False
        self.hold_started = None
        self.cue_time = None
        self.released_at = None
        self.buttons = {}
        if self.spec.code == "B09":
            self.buttons = {label: ButtonCycle(color) for label, color in
                            zip(("left_button", "right_button"), initial["start_colors"])}

    def _fail(self, reason, time):
        if self.failed is None:
            self.failed = reason
            self.events.append({"event": "irreversible_failure", "reason": reason, "time": time})

    def center(self, label, frame):
        return object_center(self.objects[label], frame["poses"][label])

    def polygon(self, label, frame):
        return footprint(self.objects[label]["bbox_vertices"], frame["poses"][label])

    def _window(self, duration):
        if not self.history:
            return []
        end = self.history[-1]["time"]
        rows = list(self.history)
        idx = max((i for i, r in enumerate(rows) if r["time"] <= end-duration+1e-9), default=0)
        return rows[idx:]

    def _stable(self, labels, duration, predicate):
        rows = self._window(duration)
        return (stable_window(rows, labels, duration)
                and all(predicate(row) for row in rows))

    def _refs_legal(self, frame, labels, position, angle=None):
        for label in labels:
            anchor = self.anchors[label]
            if np.linalg.norm(self.center(label, frame)-object_center(self.objects[label], anchor)) > position+1e-9:
                return False
            if angle is not None and pose_angle_deg(frame["poses"][label], anchor) > angle+1e-9:
                return False
        return True

    def _released_supported(self, frame, labels, support="table"):
        released, supported = required(frame, "released"), required(frame, "supported")
        for label in labels:
            if label not in released or label not in supported:
                raise EvidenceUnavailable(f"missing release/support evidence for {label}")
        return all(released[label] is True and supported[label] == support for label in labels)

    def _on_mat(self, frame):
        mat = self.polygon("mat", frame)
        obstacles = self.initial["obstacles"]
        return (self._released_supported(frame, obstacles, "mat")
                and all(inside_polygon(p, mat) for label in obstacles for p in self.polygon(label, frame)))

    def step(self, frame):
        frame = deepcopy(frame)
        t = float(required(frame, "time"))
        if not math.isfinite(t) or t < 0 or (self.last_time is not None and t <= self.last_time):
            raise ValueError("task clock must be finite, nonnegative and strictly increasing")
        poses = required(frame, "poses")
        if set(self.objects)-set(poses):
            raise EvidenceUnavailable("task objects absent from measured frame")
        for label, pose in poses.items():
            if len(pose) != 7 or not np.all(np.isfinite(pose)):
                raise EvidenceUnavailable("invalid measured pose")
            # GeometryObject.get_world_pose carries a scale factor into the
            # quaternion for the mouse mat in behavior OOD (scale 0.7).
            # Normalize that static reference orientation before geometry tests.
            if self.spec.code == "B06" and label == "mat":
                norm = float(np.linalg.norm(pose[3:]))
                if norm <= 1e-6:
                    raise EvidenceUnavailable("invalid measured mat orientation")
                poses[label] = list(pose[:3]) + (np.asarray(pose[3:]) / norm).tolist()
            rotation(poses[label][3:])
        self.last_time = t
        self.history.append(frame)
        while len(self.history) > 1 and self.history[1]["time"] < t-2.0:
            self.history.popleft()
        code = self.spec.code
        success = False

        if code == "B01":
            target = self.initial["target"]
            others = [k for k in self.objects if k != target]

            def lifted(row):
                return (required(row, "held_by").get(target) in ("left", "right")
                        and self.center(target, row)[2]-object_center(self.objects[target])[2] >= .03-1e-9
                        and required(row, "supported").get(target) is None)
            # This task requires the lift/off-table condition to be held for
            # 0.5 s. It does not require the held object to remain within the
            # generic 5 mm / 5 degree static-pose window used by _stable().
            hold_rows = self._window(.5)
            success = (bool(hold_rows)
                       and hold_rows[-1]['time'] - hold_rows[0]['time'] >= .5 - 1e-9
                       and all(lifted(row) for row in hold_rows)
                       and self._refs_legal(frame, others, .02))
        elif code == "B03":
            if not self._refs_legal(frame, ("speaker", "bowl"), .02):
                self._fail("reference_moved", t)

            def placed(row):
                return (np.linalg.norm(self.center("figurine", row)[:2]-self.initial["midpoint"]) <= .05+1e-9
                        and self._released_supported(row, ["figurine"])
                        and all(polygon_clearance(self.polygon("figurine", row), self.polygon(r, row)) >= .02-1e-9
                                for r in ("speaker", "bowl")))
            success = self._stable(["figurine"], .5, placed)
        elif code == "B04":
            targets = self.initial["targets"]
            pairs = self.initial.get("mirror_pairs")
            if pairs is None:
                pairs = {label: label.replace("loose_", "reference_", 1) for label in targets}
            references = ["axis", *set(pairs.values())]
            if not self._refs_legal(frame, references, .01, 3):
                self._fail("mirror_reference_moved", t)

            def mirrored(row):
                for label, xy in targets.items():
                    if np.linalg.norm(self.center(label, row)[:2]-xy) > .015+1e-9:
                        return False
                    if label.startswith("loose_short"):
                        direction = rotation(row["poses"][label][3:]).apply([1, 0, 0])
                        yaw = math.degrees(math.atan2(direction[1], direction[0]))
                        expected_yaw = self.initial.get("short_yaws", {}).get(label, self.initial.get("short_yaw"))
                        if expected_yaw is None or axis_error_deg(yaw, expected_yaw) > 15+1e-9:
                            return False
                return (self._released_supported(row, list(targets))
                        and all(polygon_clearance(self.polygon(a, row), self.polygon(b, row)) > 0
                                for a, b in combinations(targets, 2)))
            success = self._stable(list(targets), .5, mirrored)
        elif code == "B06":
            angle = float(required(frame, "laptop_angle_deg"))
            if self.cleared_at is None:
                # A reduction already exceeding 10deg is never excused by the
                # clear timer reaching its threshold in the same observed tick.
                if self.initial["open_angle_deg"]-angle > 10+1e-9:
                    self._fail("lid_closed_before_clearance", t)
                if self._stable(self.initial["obstacles"], .5, self._on_mat):
                    self.cleared_at = t
                    self.events.append({"event": "all_obstacles_cleared", "time": t})

            def closed(row):
                return (float(required(row, "laptop_angle_deg")) <= 10+1e-9
                        and required(row, "lid_released") is True and self._on_mat(row))
            success = self.cleared_at is not None and self._stable(["laptop", *self.initial["obstacles"]], .5, closed)
        elif code == "B08":
            cup = frame["poses"]["cup"]
            height = cup[2]-self.anchors["cup"][2]
            if height >= .01-1e-9:
                self.lift_started = True
            tilt = float(required(frame, "cup_tilt_deg"))
            liquid = required(frame, "liquid")
            if liquid.get("total_count") != self.initial["fluid"]["expected_particle_count"]:
                raise EvidenceUnavailable("water particle identity/count changed")
            if self.lift_started and tilt > 20+1e-9:
                self._fail("cup_tilt_exceeded", t)
            if self.lift_started and liquid.get("passed") is not True:
                self._fail("major_water_loss", t)

            def held(row):
                dz = row["poses"]["cup"][2]-self.anchors["cup"][2]
                return (.05-1e-9 <= dz <= .12+1e-9
                        and required(row, "cup_tilt_deg") <= 20+1e-9
                        and required(row, "held_by").get("cup") in ("left", "right")
                        and required(row, "supported").get("cup") is None
                        and required(row, "liquid").get("passed") is True)
            success = self._stable(["cup"], 1., held)
        elif code == "B09":
            ratios = required(frame, "button_ratios")
            for label, button in self.buttons.items():
                if label not in ratios:
                    raise EvidenceUnavailable(f"missing joint for {label}")
                if button.update(ratios[label]):
                    self.events.append({"event": "button_cycle", "label": label, "color": button.color, "time": t})
            frame["computed_colors"] = [b.color for b in self.buttons.values()]
            # The stored history frame receives the post-cycle colors too.
            self.history[-1] = frame

            def correct(row):
                return (row["computed_colors"] == self.initial["target_colors"]
                        and all(required(row, "button_ratios")[k] >= .9 for k in self.buttons)
                        and all(required(row, "released").get(k) is True for k in self.buttons))
            success = self._stable(list(self.buttons), .5, correct)
        elif code == "B11":
            ratio = float(required(frame, "button_ratios")["button"])
            part = required(frame, "button_contact_part")
            center_error = required(frame, "contact_center_error") if part == "head" else None
            if part not in ("head", "none"):
                self._fail("non_head_button_contact", t)
            pressed = ratio <= .5
            if self.released_at is not None and pressed:
                self._fail("pressed_again_after_release", t)
            if self.hold_started is None:
                if pressed and part == "head" and center_error <= .015+1e-9:
                    self.hold_started = t
                    self.cue_time = t+self.initial["tau"]
                    self.events.append({"event": "valid_hold_started", "time": t})
            else:
                if t < self.cue_time-1e-9 and not pressed:
                    self._fail("released_before_cue", t)
                if pressed and (part != "head" or center_error is None or center_error > .015+1e-9):
                    self._fail("head_contact_lost_or_off_center", t)
                fully_released = ratio >= .9 and part == "none"
                if t > self.cue_time+self.initial["release_window"]+1e-9 and self.released_at is None:
                    self._fail("release_window_missed", t)
                if t >= self.cue_time and fully_released and self.released_at is None:
                    self.released_at = t
                    self.events.append({"event": "released_after_cue", "time": t})
                success = (self.released_at is not None and t-self.released_at >= .5-1e-9
                           and all(required(row, "button_ratios")["button"] >= .9
                                   and required(row, "button_contact_part") == "none"
                                   for row in self._window(.5)))
        if code in ('B03', 'B04'):
            success = success and required(frame, 'robots_home') is True
        return {"success": bool(success and self.failed is None), "irreversible_failure": self.failed,
                "task_id": self.spec.task_id, "time": t,
                "colors": [b.color for b in self.buttons.values()] if self.buttons else None,
                "cue_emitted": bool(self.cue_time is not None and t >= self.cue_time),
                "events": deepcopy(self.events)}
