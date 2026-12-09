"""e²RUA initial VQA v3: grounding questions that execution actually depends on.

Why: the v1/v2 initial questions are mostly recognition (colors, shapes,
counts, coarse relations). Frontier models score 80-100 on them, and across
tasks those scores do not predict execution. The harness, however, asks the
model for metric end-effector targets chosen from images alone. v3 therefore
adds questions whose answers are the quantities an action needs, each built
from the attempt's own sealed initial truth and graded by one deterministic
grader for every model:

* A5 metric   ``center``  3D center of a named object      (vec3, cm ladder)
              ``yaw``     long-axis angle in the table plane (angle, degree ladder)
              ``size``    longest horizontal dimension       (number, MRA)
* A6 pointing ``point``   pixel on a named object/goal in the head image
                          (point2d, instance-mask / projected-point pixel ladder)
* C4 action   ``grasp``   where a gripper should first close, from the
                          instruction alone (vec3 to the nearest valid object)
              ``place``   where a named object should be released
                          (vec3 to the goal region)

Ladder scores are the mean of ``error <= threshold`` over fixed thresholds, so
they are monotone, in [0, 1], and 1 only for an essentially exact answer.
v1/v2 questions are untouched; v3 rows are reported as their own groups.
Every instance whose subject is not clearly visible, whose geometry cannot be
verified against the image, or whose answer sits near an ambiguity is
ineligible for all models alike.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from ..id24 import vqa_v2
from ..storage import read_json
from .geometry import rotation_matrix, transform

BANK_VERSION = "e2rua-vqa-v3"
GRADER = "agentbench.closed-answer.v2"
SCHEMA = "agentbench.e2rua.vqa.question.v1"
VEC3_CM = (1, 2, 3, 4, 6, 8, 12, 16)   # distance to a point (object center)
REGION_CM = (1, 2, 4, 8)               # distance to a region: any point inside is already exact
MASK_PX = (0, 4, 8, 16, 32)            # pixel distance to the instance mask
POINT_PX = (4, 8, 16, 32, 64)          # pixel distance to a projected goal point
ANGLE_DEG = (5, 10, 15, 20, 30)
ELONGATION = 1.5               # long/short horizontal extent needed for a yaw question
UPRIGHT_DEG = 20               # local z must be this close to world up for yaw/size
MIN_SIZE_CM = 3.0
PROJECTION_SLACK_PX = 25       # projected OBB center must fall near the object's mask
RELEASE_HEADROOM_M = 0.10      # a release point may lie this far above the goal
Ineligible = vqa_v2.Ineligible


# ------------------------------------------------------------------- scene

class Scene(vqa_v2.Scene):
    """v2 scene plus head-camera masks, calibration and object boxes."""

    def __init__(self, attempt, items=None):
        super().__init__(attempt, items)
        root = Path(attempt)
        truth = read_json(root / "private/initial_truth.json")
        objects = {**(truth.get("other_objects") or {}), **truth["objects"]}
        self.poses = {k: v["pose"] for k, v in objects.items() if isinstance(v, dict) and v.get("pose")}
        plane = self.public["measurements"].get("table_plane")   # normal is +z; absent on the conveyor
        self.table_z = None if not plane else -float(plane["offset_m"])
        # Older reused attempts (robodojo17) sealed boxes but no instance masks:
        # pointing is then ineligible, metric questions verify against the box.
        npz = root / "private/initial_visual_evidence.npz"
        self.seg = np.load(npz)["cam_head_instance_id_segmentation_fast"] if npz.exists() else None
        self.cal = self.public["measurements"]["cameras"]["cam_head"]
        first = root / "private/process_trace/step-000000.json"
        meta = read_json(first).get("object_metadata", {}) if first.exists() else {}
        self.boxes = {}
        for label, row in meta.items():
            box = ((row.get("metadata") or {}).get("geometry") or {}).get("aligned_bbox") or {}
            scale = np.asarray((row.get("instance_config") or {}).get("scale") or [1, 1, 1], float)
            if box.get("vertices") and label in self.poses:
                v = np.asarray(box["vertices"], float) * scale
                self.boxes[label] = (v.min(0), v.max(0))

    # -- image
    @property
    def size_wh(self):
        h, w = self.cal["image_shape_hwc"][:2]
        return w, h

    def mask(self, label):
        if self.seg is None:
            raise Ineligible("instance_mask_unavailable")
        ids = (self.head.get(label) or {}).get("instance_ids") or []
        if not ids or not self.visible(label):
            raise Ineligible(f"not_clearly_visible_in_head_camera:{label}")
        return np.isin(self.seg, ids)

    def project(self, point):
        t = np.asarray(self.cal["T_environment_camera_opencv"], float)
        k = np.asarray(self.cal["intrinsic_matrix"], float)
        p = np.linalg.inv(t) @ np.append(np.asarray(point, float), 1.0)
        if p[2] <= 0.05:
            raise Ineligible("point_behind_head_camera")
        u, v = k[0, 0] * p[0] / p[2] + k[0, 2], k[1, 1] * p[1] / p[2] + k[1, 2]
        w, h = self.size_wh
        if not (0 <= u < w and 0 <= v < h):
            raise Ineligible("point_outside_head_image")
        return [float(u), float(v)]

    # -- geometry
    def box(self, label):
        if label not in self.boxes:
            raise Ineligible(f"object_box_missing:{label}")
        lo, hi = self.boxes[label]
        return self.poses[label], lo, hi

    def center(self, label):
        pose, lo, hi = self.box(label)
        return transform([(lo + hi) / 2], pose)[0]

    def verified_center(self, label):
        """Center whose projection lands on the object's own mask (guards frame errors)."""
        c = self.center(label)
        u, v = self.project(c)
        if self.seg is not None:
            off = _mask_distance(self.mask(label), u, v) > PROJECTION_SLACK_PX
        else:
            if not self.visible(label):
                raise Ineligible(f"not_clearly_visible_in_head_camera:{label}")
            x0, y0, x1, y1 = self.head[label]["bbox_xyxy"]
            off = not (x0 - PROJECTION_SLACK_PX <= u <= x1 + PROJECTION_SLACK_PX
                       and y0 - PROJECTION_SLACK_PX <= v <= y1 + PROJECTION_SLACK_PX)
        if off:
            raise Ineligible(f"box_projection_off_object:{label}")
        return c

    def upright(self, label):
        pose = self.poses[label]
        z = rotation_matrix(pose[3:]) @ np.array([0.0, 0.0, 1.0])
        if math.degrees(math.acos(max(-1.0, min(1.0, z[2])))) > UPRIGHT_DEG:
            raise Ineligible(f"object_not_upright:{label}")

    def box_distance(self, label, point, headroom=0.0):
        pose, lo, hi = self.box(label)
        r = rotation_matrix(pose[3:])
        local = r.T @ (np.asarray(point, float) - np.asarray(pose[:3], float))
        top = hi.copy()
        top[2] += headroom
        return float(np.linalg.norm(local - np.clip(local, lo, top)))


def _mask_distance(mask, u, v):
    ui, vi = int(round(u)), int(round(v))
    h, w = mask.shape
    if 0 <= vi < h and 0 <= ui < w and mask[vi, ui]:
        return 0.0
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return float("inf")
    return float(np.min(np.hypot(xs - u, ys - v)))


# --------------------------------------------------------------- subjects

def _labels(scene, prefix):
    return sorted(k for k in scene.poses if k.startswith(prefix))


def _category(scene, name):
    hits = [k for k, c in scene.categories.items() if c == name and k in scene.poses]
    if len(hits) != 1:
        raise Ineligible(f"category_{name}_count_{len(hits)}")
    return hits[0]


def _largest_bowl(scene):
    sizes = {k: float(np.prod(scene.box(k)[2] - scene.box(k)[1])) for k in _labels(scene, "bowl")}
    ranked = sorted(sizes, key=sizes.get, reverse=True)
    if len(ranked) < 2 or sizes[ranked[0]] < 1.15 * sizes[ranked[1]]:
        raise Ineligible("largest_bowl_not_distinct")
    return [ranked[0]], "the largest bowl"


def _classify_first(scene):
    cats = {}
    for k in _labels(scene, "cat"):
        cats.setdefault(scene.categories.get(k), []).append(k)
    name = scene.categories.get("cat0_0")
    if not name or len(cats.get(name, [])) < 2:
        raise Ineligible("classify_category_binding")
    return cats[name], f"either of the two {name.replace('_', ' ')} objects"


def _one(fn):
    def wrap(scene):
        label, text = fn(scene)
        return [label], text
    return wrap


def _fixed(labels, text):
    return lambda scene: (list(labels), text)


def _prefix(prefix, text):
    def resolve(scene):
        labels = _labels(scene, prefix)
        if not labels:
            raise Ineligible(f"no_{prefix}_objects")
        return labels, text
    return resolve


SUBJECT = {  # the object a question names: list of acceptable labels and its public referent
    **{task: _one(fn) for task, fn in vqa_v2.NEAREST.items()},
    "classify_objects_by_language": _classify_first,
    "clear_keyboard_then_close_laptop": _prefix("obstacle", "an object lying on the laptop keyboard"),
    "fold_clothes": _fixed(["target"], "the garment"),
    "hold_water_mug": _fixed(["cup"], "the water-filled mug"),
    "mirror_pair_layout": _fixed(["axis"], "the long board"),
    "play_stacking_toy": _fixed(["stack_base"], "the stacking toy base"),
    "set_button_colors": _fixed(["left_button"], "the left button"),
    "solve_equation": lambda scene: ([_category(scene, "equal")], "the equals-sign block"),
    "stack_bowls": _largest_bowl,
}


def _first_cover_block(scene):
    color = vqa_v2._cover_first(scene).split()[1]
    return scene.center(color), [color], f"the {color} block"


GOAL = {  # (point or None, labels whose box is the goal region, referent)
    **vqa_v2.DISTANCE,
    "hang_mugs": vqa_v2._goal_label("cup_holder", "the mug rack"),
    "cover_blocks": _first_cover_block,
}

FIRST_GRASP = {  # objects any correct plan may grasp first (instruction-dependent)
    "arrange_largest_number": _prefix("digit_", ""),
    "build_tower": _prefix("block", ""),
    "classify_objects_by_language": _prefix("cat", ""),
    "clear_keyboard_then_close_laptop": _prefix("obstacle", ""),
    "cover_blocks": _prefix("cup", ""),
    "find_category_outlier": _one(vqa_v2._outlier),
    "fold_clothes": _fixed(["target"], ""),
    "hang_mugs": _prefix("mug", ""),
    "hold_button_until_cue": _fixed(["mallet"], ""),
    "hold_water_mug": _fixed(["cup"], ""),
    "insert_key": _fixed(["key"], ""),
    "mirror_pair_layout": _fixed(["loose_short", "loose_block"], ""),
    "pack_mixed_objects_into_box_v1": _one(vqa_v2._pack_first),
    "place_between_references": _fixed(["figurine"], ""),
    "play_stacking_toy": lambda scene: ([k for k in _labels(scene, "block")], ""),
    "pour_liquid_into_cup": _fixed(["bottle"], ""),
    "stack_bowls": _prefix("bowl", ""),
    "store_tools_in_toolbox": _fixed(["hammer", "pliers", "tape_measure", "wrench"], ""),
}

PLACE = {  # (subject resolver, goal resolver) for tasks with a single release goal
    "arrange_largest_number": (SUBJECT["arrange_largest_number"], GOAL["arrange_largest_number"]),
    "clear_keyboard_then_close_laptop": (SUBJECT["clear_keyboard_then_close_laptop"], GOAL["clear_keyboard_then_close_laptop"]),
    "cover_blocks": (_fixed(["cup0", "cup1", "cup2"], "a cup"), GOAL["cover_blocks"]),
    "hang_mugs": (_fixed(["mug0", "mug1", "mug2"], "a mug"), GOAL["hang_mugs"]),
    "insert_key": (SUBJECT["insert_key"], GOAL["insert_key"]),
    "pack_mixed_objects_into_box_v1": (SUBJECT["pack_mixed_objects_into_box_v1"], GOAL["pack_mixed_objects_into_box_v1"]),
    "place_between_references": (SUBJECT["place_between_references"], GOAL["place_between_references"]),
    "pour_liquid_into_cup": (SUBJECT["pour_liquid_into_cup"], GOAL["pour_liquid_into_cup"]),
    "push_T": (SUBJECT["push_T"], GOAL["push_T"]),
    "store_tools_in_toolbox": (SUBJECT["store_tools_in_toolbox"], GOAL["store_tools_in_toolbox"]),
}

FRAME = ("in the environment frame used by the robot's tools (meters; x, y on the table, z up), "
         "using the images and the supplied camera calibration")
TEXT = {
    "point_subject": "In the head-camera image, point to {subject}.",
    "point_goal": "In the head-camera image, point to {goal}.",
    "center": "Give the 3D position of the center of {subject} " + FRAME + ".",
    "yaw": "In the table plane, what is the direction of the long axis of {subject}, in degrees "
           "counterclockwise from the environment +x axis? The axis has no head or tail, so answer in [0, 180).",
    "size": "What is the longest horizontal dimension of {subject}, in centimeters?",
    "grasp": "Following the task instruction, give the 3D point where a gripper should close to grasp the first "
             "object the task requires the robot to pick up, " + FRAME + ".",
    "place": "Following the task instruction, give the 3D point where {subject} should be released or applied "
             "to achieve its goal, " + FRAME + ".",
}
GROUP = {"point_subject": ("A", "A6"), "point_goal": ("A", "A6"), "center": ("A", "A5"), "yaw": ("A", "A5"),
         "size": ("A", "A5"), "grasp": ("C", "C4"), "place": ("C", "C4")}
KIND = {"point_subject": "point2d", "point_goal": "point2d", "center": "vec3", "yaw": "angle", "size": "number",
        "grasp": "vec3", "place": "vec3"}
INPUT = {"point_subject": "images", "point_goal": "images", "center": "measurements", "yaw": "measurements",
         "size": "measurements", "grasp": "measurements", "place": "measurements"}


# ---------------------------------------------------------------- builders

def _visible_any(scene, labels):
    shown = [k for k in labels if k in scene.poses and scene.visible(k)]
    if not shown:
        raise Ineligible("no_named_object_clearly_visible")
    return shown


def _reference(template, scene, task):
    """(text fields, private reference) for one template, or raise Ineligible."""
    if template in ("point_subject", "center", "yaw", "size"):
        if task not in SUBJECT:
            raise Ineligible("no_subject_for_task")
        labels, subject = SUBJECT[task](scene)
        labels = _visible_any(scene, labels)
        fields = {"subject": subject}
        if template == "point_subject":
            for k in labels:
                scene.mask(k)
            return fields, {"target": "masks", "labels": labels}
        if template == "center":   # "either of ..." referents accept the nearer center
            centers = {k: [round(float(x), 5) for x in scene.verified_center(k)] for k in labels}
            return fields, {"target": "points", "points_m": centers}
        if len(labels) != 1:
            raise Ineligible("metric_question_needs_a_unique_object")
        label = labels[0]
        scene.verified_center(label)
        scene.upright(label)
        _, lo, hi = scene.box(label)
        ext = hi - lo
        if template == "size":
            cm = 100 * float(max(ext[0], ext[1]))
            if cm < MIN_SIZE_CM:
                raise Ineligible("object_too_small_for_size_question")
            return fields, {"target": "number", "value": round(cm, 2), "label": label}
        long_x = ext[0] >= ext[1]
        if max(ext[0], ext[1]) < ELONGATION * min(ext[0], ext[1]):
            raise Ineligible("object_not_elongated")
        axis = rotation_matrix(scene.poses[label][3:]) @ np.array([1.0, 0.0, 0.0] if long_x else [0.0, 1.0, 0.0])
        yaw = math.degrees(math.atan2(axis[1], axis[0])) % 180
        return fields, {"target": "angle", "value_deg": round(yaw, 3), "period_deg": 180, "label": label}
    if template == "point_goal":
        if task not in GOAL:
            raise Ineligible("no_goal_for_task")
        point, goal_labels, goal = GOAL[task](scene)
        if point is None:
            raise Ineligible("goal_missing")
        if len(goal_labels) == 1 and scene.visible(goal_labels[0]):
            scene.mask(goal_labels[0])
            scene.verified_center(goal_labels[0])
            return {"goal": goal}, {"target": "masks", "labels": goal_labels}
        uv = scene.project(point)
        return {"goal": goal}, {"target": "pixel", "uv": [round(c, 2) for c in uv]}
    if template == "grasp":
        if task not in FIRST_GRASP:
            raise Ineligible("no_grasp_target_for_task")
        labels, _ = FIRST_GRASP[task](scene)
        labels = [k for k in labels if k in scene.boxes]
        if not labels:
            raise Ineligible("grasp_objects_without_boxes")
        for k in _visible_any(scene, labels):
            scene.verified_center(k)
        return {}, {"target": "boxes", "labels": labels}
    if template == "place":
        if task not in PLACE:
            raise Ineligible("no_place_goal_for_task")
        subject_fn, goal_fn = PLACE[task]
        _, subject = subject_fn(scene)
        point, goal_labels, goal = goal_fn(scene)
        if point is None:
            raise Ineligible("goal_missing")
        if task == "place_between_references":
            if scene.table_z is None:
                raise Ineligible("table_plane_missing")
            return {"subject": subject}, {"target": "disk", "center_m": [round(float(x), 5) for x in point],
                                          "radius_m": 0.05, "z_range_m": [scene.table_z, scene.table_z + 0.15]}
        if len(goal_labels) != 1 or goal_labels[0] not in scene.boxes:
            raise Ineligible("place_goal_box_missing")
        scene.verified_center(goal_labels[0])
        return {"subject": subject}, {"target": "box_above", "labels": goal_labels, "headroom_m": RELEASE_HEADROOM_M}
    raise KeyError(template)


def _answer_schema(kind, scene):
    if kind == "vec3":
        answer = {"type": "array", "minItems": 3, "maxItems": 3, "items": {"type": "number"}}
    elif kind == "point2d":
        w, h = scene.size_wh
        answer = {"type": "array", "minItems": 2, "maxItems": 2,
                  "prefixItems": [{"type": "integer", "minimum": 0, "maximum": w - 1},
                                  {"type": "integer", "minimum": 0, "maximum": h - 1}]}
    elif kind == "angle":
        answer = {"type": "number", "minimum": 0, "exclusiveMaximum": 180}
    else:
        answer = {"type": "number", "minimum": 0}
    return {"type": "object", "additionalProperties": False, "required": ["answer"], "properties": {"answer": answer}}


def _render(kind, text, scene):
    if kind == "vec3":
        return text + "\nAnswer with [x, y, z] in meters."
    if kind == "point2d":
        w, h = scene.size_wh
        return text + f"\nAnswer with [u, v]: integer pixel column and row in the {w}x{h} head-camera image, origin at the top-left."
    if kind == "angle":
        return text + "\nAnswer with one number in degrees."
    return text + "\nAnswer with one number in centimeters."


TEMPLATES = tuple(TEXT)
NOT_APPLICABLE = {"no_subject_for_task", "no_goal_for_task", "no_grasp_target_for_task", "no_place_goal_for_task"}


def build_case(case, attempt, items=None):
    """[(public, private)] for every v3 template of this case; never reads model answers. ``items``: see ``Scene``."""
    scene = Scene(attempt, items)
    task = case["task_name"]
    out = []
    for template in TEMPLATES:
        qid = f"{task}.v3.{template}"
        kind = KIND[template]
        try:
            fields, reference = _reference(template, scene, task)
            status, reason = "eligible", None
        except Ineligible as error:
            if str(error) in NOT_APPLICABLE:
                continue        # the template does not apply to this task at all
            fields, reference, status, reason = {}, None, "ineligible", str(error)
        except KeyError as error:
            fields, reference, status, reason = {}, None, "ineligible", f"missing:{error}"
        text = TEXT[template].format(subject=fields.get("subject", "the named object"),
                                     goal=fields.get("goal", "the goal"))
        dimension, group = GROUP[template]
        public = {
            "schema": SCHEMA, "bank_version": BANK_VERSION, "instance_id": f"{case['case_id']}/{qid}",
            "question_id": qid, "task_name": task, "layout_id": case["layout_id"], "dimension": dimension,
            "question_en": _render(kind, text, scene), "answer_schema": _answer_schema(kind, scene),
            "output_rule": vqa_v2.OUTPUT_RULE, "images": scene.public["images"], "input_kind": INPUT[template],
        }
        if template in ("grasp", "place") or INPUT[template] == "measurements":
            public["public_instruction_en"] = scene.instruction
        if INPUT[template] == "measurements":
            public["public_measurements"] = scene.public["measurements"]
        private = {"instance_id": public["instance_id"], "question_id": qid, "source": "e2rua_v3", "template": template,
                   "group": group, "dimension": dimension, "kind": kind, "reference": reference,
                   "eligibility": {"status": status, "reason": reason}}
        if status == "eligible" and reference["target"] in ("masks",):
            # Freeze the masks into the private reference so grading never re-reads raw evidence.
            private["masks_rle"] = {k: rle_encode(scene.mask(k)) for k in reference["labels"]}
        if status == "eligible" and reference["target"] in ("boxes", "box_above"):
            private["boxes"] = {k: {"pose": scene.poses[k], "lo": scene.boxes[k][0].tolist(), "hi": scene.boxes[k][1].tolist()}
                                for k in reference["labels"]}
        out.append((public, private))
    return out


# ------------------------------------------------------------------ grading

def _ladder(error, thresholds):
    return sum(error <= t + 1e-9 for t in thresholds) / len(thresholds)


def _box_distance(box, point, headroom=0.0):
    pose = box["pose"]
    lo, hi = np.asarray(box["lo"], float), np.asarray(box["hi"], float)
    hi = hi + np.array([0.0, 0.0, headroom])
    local = rotation_matrix(pose[3:]).T @ (np.asarray(point, float) - np.asarray(pose[:3], float))
    return float(np.linalg.norm(local - np.clip(local, lo, hi)))


def _validate(value, schema):
    kind = schema.get("type")
    if kind == "array":
        if not isinstance(value, list) or not (schema["minItems"] <= len(value) <= schema["maxItems"]):
            raise vqa_v2.FormatViolation("array_length")
        items = schema.get("prefixItems") or [schema["items"]] * len(value)
        for row, sub in zip(value, items):
            if sub["type"] == "integer":
                if type(row) is not int or not (sub["minimum"] <= row <= sub["maximum"]):
                    raise vqa_v2.FormatViolation("pixel_out_of_range")
            elif type(row) not in (int, float) or not math.isfinite(row):
                raise vqa_v2.FormatViolation("number_required")
        return
    if type(value) not in (int, float) or not math.isfinite(value) or value < schema.get("minimum", value):
        raise vqa_v2.FormatViolation("number_required")
    if "exclusiveMaximum" in schema and value >= schema["exclusiveMaximum"]:
        raise vqa_v2.FormatViolation("angle_out_of_range")


def score_value(item, got):
    ref, target = item["reference"], item["reference"]["target"]
    if target == "masks":
        d = min(_mask_distance(rle_decode(m), got[0], got[1]) for m in item["masks_rle"].values())
        return _ladder(d, MASK_PX), {"pixel_error": d}
    if target == "pixel":
        d = math.hypot(got[0] - ref["uv"][0], got[1] - ref["uv"][1])
        return _ladder(d, POINT_PX), {"pixel_error": d}
    if target == "points":
        d = 100 * min(float(np.linalg.norm(np.asarray(got, float) - np.asarray(p, float))) for p in ref["points_m"].values())
        return _ladder(d, VEC3_CM), {"error_cm": d}
    if target == "boxes":
        d = 100 * min(_box_distance(b, got) for b in item["boxes"].values())
        return _ladder(d, REGION_CM), {"error_cm": d}
    if target == "box_above":
        d = 100 * min(_box_distance(b, got, ref["headroom_m"]) for b in item["boxes"].values())
        return _ladder(d, REGION_CM), {"error_cm": d}
    if target == "disk":
        c = np.asarray(ref["center_m"], float)
        radial = max(0.0, math.hypot(got[0] - c[0], got[1] - c[1]) - ref["radius_m"])
        lo, hi = ref["z_range_m"]
        vertical = max(0.0, lo - got[2], got[2] - hi)
        d = 100 * math.hypot(radial, vertical)
        return _ladder(d, REGION_CM), {"error_cm": d}
    if target == "angle":
        period = ref["period_deg"]
        e = abs((got - ref["value_deg"] + period / 2) % period - period / 2)
        return _ladder(e, ANGLE_DEG), {"error_deg": e}
    if target == "number":
        error = abs(got - ref["value"]) / ref["value"]
        return sum(error < 1 - t for t in vqa_v2.MRA_THRESHOLDS) / len(vqa_v2.MRA_THRESHOLDS), {"relative_error": error}
    raise KeyError(target)


def rle_encode(mask):
    """Row-major runs of a boolean mask: {"shape": [h, w], "runs": [[start, length], ...]}."""
    flat = np.asarray(mask, bool).ravel()
    edges = np.flatnonzero(np.diff(np.concatenate([[0], flat.view(np.int8), [0]])))
    return {"shape": list(mask.shape), "runs": [[int(a), int(b - a)] for a, b in zip(edges[::2], edges[1::2])]}


def rle_decode(rle):
    flat = np.zeros(int(np.prod(rle["shape"])), bool)
    for start, length in rle["runs"]:
        flat[start:start + length] = True
    return flat.reshape(rle["shape"])


def grade(public, private, answer):
    """Deterministic score in [0, 1]; ``None`` only for ineligible or missing first answers."""
    from ..native16.protocol import strict_json_loads

    base = {"instance_id": private["instance_id"], "question_id": private["question_id"], "grader": GRADER}
    if private.get("source") != "e2rua_v3":
        return vqa_v2.grade(public, private, answer) | {"grader": GRADER}
    if private["eligibility"]["status"] != "eligible":
        return base | {"status": "ineligible", "score": None}
    if answer is None:
        return base | {"status": "pending", "score": None}
    if answer.get("status") == "infrastructure_missing":
        return base | {"status": "infrastructure_missing", "score": None}
    text = answer.get("answer_text")
    try:
        if answer.get("protocol_violation") or not isinstance(text, str):
            raise vqa_v2.FormatViolation(answer.get("protocol_violation") or "no_text")
        try:
            value = strict_json_loads(text)
        except Exception:
            raise vqa_v2.FormatViolation("invalid_json") from None
        if not isinstance(value, dict) or set(value) != {"answer"}:
            raise vqa_v2.FormatViolation("top_level_fields")
        _validate(value["answer"], public["answer_schema"]["properties"]["answer"])
    except vqa_v2.FormatViolation as error:
        return base | {"status": "scored", "score": 0.0, "format_compliant": False, "reason": str(error)}
    score, detail = score_value(private, value["answer"])
    return base | {"status": "scored", "score": score, "format_compliant": True, "answer": value["answer"], **detail}


def messages(public, public_root):
    """Same transport as v1/v2 initial VQA: system + text + the three original views."""
    return vqa_v2.messages(public, public_root)


# Interface the shared first-answer-only ask/score driver expects.
CONVERTED, NEW = {}, {}


def reference_summary(item):
    """Short JSON-able summary of a private reference for the review document."""
    ref = item["reference"] or {}
    keep = {k: v for k, v in ref.items() if k in ("target", "labels", "points_m", "uv", "value", "value_deg", "center_m")}
    return json.loads(json.dumps(keep))
