"""ID24 initial VQA v2: closed answer spaces and diagnostic questions.

Why: v3 graded free-text answers against canonical tokens, so correct answers
in other words scored 0 and every new phrasing needed another synonym. v2 gives
every non-numeric question a closed answer space in its JSON schema, so any
model is graded by exact, deterministic comparison:

* ``choice``  one option string                    -> 1 / 0
* ``multi``   a set (or multiset) of option strings -> F1
* ``ordered`` a list of options/integers            -> per-position accuracy
* ``fields``  an object, one closed value per field -> fraction of fields right
* ``integer`` one integer                           -> 1 / 0
* ``number``  a distance in centimeters             -> mean relative accuracy (MRA)

Answer spaces are fixed per question type or built from the scene inventory
plus fixed distractors; option order is shuffled reproducibly per case. They
describe what kind of answer is expected, never which object to look at.
Unchanged v1 templates (counts, 3D centers, plans, digit/letter lists,
equation tokens) keep their v1 answers and grades.

New diagnostic questions (group A4 embodied spatial, and C1 planning) are
computed from the case's sealed initial truth: object centers, end-effector
positions, visible pixel statistics and the public instruction. An object that
is not clearly visible, or a value near a decision boundary, makes that
instance ineligible for every model alike.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

from ..storage import fingerprint, read_json
from . import ood_vqa

BANK_VERSION = "unibench-id24-vqa-v2"
GRADER = "agentbench.closed-answer.v1"
SCHEMA = "agentbench.id24.vqa-v2.question.v1"
OUTPUT_RULE = ("Return exactly one JSON object that follows the answer schema, without Markdown or "
               "explanatory prose. Use only the allowed values; any other value or field scores 0.")
MIN_VISIBLE_PIXELS = 100        # head-camera pixels for an object named in a new question
GRIPPER_MARGIN_M = 0.06         # horizontal distance difference needed to name the closer gripper
MIN_DISTANCE_CM = 3.0           # relative accuracy needs a non-trivial true distance
MRA_THRESHOLDS = tuple(round(0.50 + 0.05 * i, 2) for i in range(10))  # VSI-Bench mean relative accuracy
GRIPPERS = ("left gripper", "right gripper")

PALETTE = ("red", "orange", "yellow", "green", "turquoise", "blue", "purple", "pink", "brown",
           "black", "white", "gray")
CONFUSABLE = {
    "red": {"pink", "orange", "brown"}, "orange": {"red", "yellow", "brown", "peach"},
    "yellow": {"orange", "cream"}, "green": {"turquoise"}, "turquoise": {"green", "blue"},
    "blue": {"turquoise", "purple"}, "purple": {"blue", "pink"}, "pink": {"red", "purple", "peach"},
    "brown": {"red", "orange"}, "black": {"gray"}, "white": {"gray", "cream"},
    "gray": {"black", "white"}, "cream": {"white", "yellow"}, "peach": {"pink", "orange"},
}
COLOR_ALIASES = {"blue-green": "turquoise"}


class Ineligible(ValueError):
    """This instance cannot have one unambiguous reference."""


def _rng(*parts):
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest(), 16)


def shuffled(options, *seed):
    """Reproducible per-instance order; the option set itself never changes."""
    return sorted(options, key=lambda o: _rng(o, *seed))


def palette_options(reference, *seed, count=4):
    reference = COLOR_ALIASES.get(reference, reference)
    banned = {reference} | CONFUSABLE.get(reference, set())
    banned |= {c for c, near in CONFUSABLE.items() if reference in near}
    pool = sorted((c for c in PALETTE if c not in banned), key=lambda c: _rng(c, "palette", *seed))
    return shuffled([reference, *pool[:count - 1]], *seed)


# ------------------------------------------------------------------ converted

def _v(ref):
    return ref.get("value")


def _facts(ref):
    return {(u["canonical_fact"]["slot"], u["canonical_fact"]["subject"]): u["canonical_fact"]["value"]
            for u in ref.get("required_units", [])}


def _fixed(mapping):
    return lambda ref, ctx: mapping[_v(ref)]


def _same(ref, ctx):
    return _v(ref)


YES_NO = ("yes", "no")
LR = ("left", "right")
AB = ("above", "below")
ORIENT = ("upright", "tilted", "lying on its side", "upside down")


# The case's own v1 wording (the text its v1 reference was computed for), for
# templates whose bank text names example objects that differ per case.
CASE_TEXT = "case_v1_text"


def C(options, reference=_same, text=None):
    return {"kind": "choice", "options": options, "reference": reference, "text": text}


def M(options, reference, multiset=False, text=None):
    return {"kind": "multi", "options": options, "reference": reference, "multiset": multiset, "text": text}


def O(items, reference=_same, text=None):
    return {"kind": "ordered", "items": items, "reference": reference, "text": text}


def F(fields, reference, text=None):
    return {"kind": "fields", "fields": fields, "reference": reference, "text": text}


def _palette(ref, ctx):
    return COLOR_ALIASES.get(_v(ref), _v(ref))


def _palette_choice():
    return {"kind": "choice", "options": "palette", "reference": _palette, "text": None}


def _tokens(mapping):
    return lambda ref, ctx: [mapping.get(v, v) for v in _v(ref)]


IMITATE = {"action_camera": "action camera", "toy_car": "toy car", "garage": "toy garage"}
TOOLS = {"tape_measure": "tape measure"}
SOURCE_RECEIVER = {"left_bottle": "the bottle on the left", "right_bottle": "the bottle on the right",
                   "left_handled_cup": "the cup on the left", "right_handled_cup": "the cup on the right"}
EQUATION = {"*": "×", "/": "÷", "x": "×"}

CONVERTED = {
    # ---------------------------------------------------------- single choice
    "arrange_largest_number.revised.digit_color": _palette_choice(),
    "build_tower.revised.support_block_shape": C(("triangular prism", "cube", "cylinder", "sphere", "rectangular block")),
    "build_tower.revised.board_relative_position": C(AB),
    "clear_keyboard_then_close_laptop.revised.mat_side": C(LR),
    "clear_keyboard_then_close_laptop.revised.clutter_destination": C(
        ("the mouse mat", "the closed laptop lid", "the table edge nearest the robot", "the laptop keyboard"),
        _fixed({"mouse_mat": "the mouse mat"})),
    "clear_keyboard_then_close_laptop.revised.closure_precondition": C(YES_NO),
    "find_category_outlier.revised.outlier_category": C("scene_categories"),
    "find_category_outlier.revised.outlier_target": C("scene_categories"),
    "find_category_outlier.revised.other_objects_move": C(YES_NO),
    "fold_clothes.revised.garment_type": C(("long-sleeved top", "short-sleeved T-shirt", "pants", "skirt", "towel")),
    "fold_clothes.revised.garment_color": _palette_choice(),
    "fold_clothes.revised.garment_initial_state": C(
        ("spread out flat", "folded", "crumpled in a pile", "hanging"),
        _fixed({"spread out": "spread out flat", "unfolded": "spread out flat"})),
    "hang_mugs.revised.visible_handle": C(YES_NO),
    "hang_mugs.revised.mug_relative_position": C(LR, text=CASE_TEXT),  # bank text names example mug colors
    "hang_mugs.revised.hanging_part": C(("the handle opening", "the rim", "the base", "the outer wall"),
                                        _fixed({"handle_opening": "the handle opening"})),
    "hold_button_until_cue.revised.pressing_tool": C(("mallet", "hammer", "screwdriver", "wrench", "brush")),
    "hold_button_until_cue.revised.button_color": _palette_choice(),
    "hold_button_until_cue.revised.contact_part": C(
        ("the mallet head", "the mallet handle", "the gripper fingertips", "the button housing edge"),
        _fixed({"mallet_head": "the mallet head"})),
    "hold_button_until_cue.revised.release_signal": C(
        ("the button changes color", "a sound is played", "a fixed time has elapsed", "the mallet starts to slip"),
        _fixed({"color_change": "the button changes color"})),
    "hold_water_mug.revised.carrier_type": C(("mug", "bottle", "bowl", "glass", "pitcher")),
    "hold_water_mug.revised.initial_orientation": C(ORIENT),
    "hold_water_mug.revised.hold_duration": {"kind": "integer", "reference": lambda ref, ctx: int(_v(ref)), "text": None},
    "hold_water_mug.revised.pour_allowed": C(YES_NO),
    "insert_key.revised.object_category": C(("key", "screwdriver", "pen", "nail", "coin")),
    "insert_key.revised.key_initial_state": C(
        ("on the table", "inserted in the slot", "held by a gripper", "hanging on a hook")),
    "insert_key.revised.key_relative_position": C(LR),
    "insert_key.revised.handover_constraint": C(YES_NO),
    "match_and_pick_from_conveyor.revised.collection_target": C(
        ("the object that matches the first object seen on the conveyor", "the first object that arrives",
         "the largest object on the conveyor", "any object on the conveyor"),
        _fixed({"matching_first_object": "the object that matches the first object seen on the conveyor"})),
    "mirror_pair_layout.revised.mirror_axis": C(
        ("the long wooden board", "a short wooden board", "a wooden block", "the table edge"),
        _fixed({"long_board": "the long wooden board"})),
    "mirror_pair_layout.revised.target_relation": C(
        ("mirror images across the long board", "identical copies shifted along the board",
         "the same pair rotated by 90 degrees", "stacked on top of the reference pair"),
        _fixed({"mirror_images": "mirror images across the long board"})),
    "mirror_pair_layout.revised.placement_order": C(YES_NO),
    "pack_mixed_objects_into_box_v1.revised.box_initial_state": C(("open", "closed")),
    "pack_mixed_objects_into_box_v1.revised.box_color": _palette_choice(),
    "pack_mixed_objects_into_box_v1.revised.packing_target": C(
        ("inside the box", "on the table next to the box", "on top of the closed box", "stacked on the tape roll"),
        _fixed({"box": "inside the box"})),
    "place_between_references.revised.movable_category": C(("figurine", "bottle", "cup", "toy car", "ball")),
    "place_between_references.revised.placement_region": C(
        ("the middle region between the speaker and the bowl", "inside the bowl", "on top of the speaker",
         "the table edge nearest the robot"),
        _fixed({"midpoint_between_references": "the middle region between the speaker and the bowl"})),
    "place_between_references.revised.inside_bowl": C(YES_NO),
    "play_stacking_toy.revised.piece_relative_position": C(AB),
    "play_stacking_toy.revised.peg_engagement_part": C(
        ("the central opening of the piece", "the outer edge of the piece", "the top face of the piece",
         "the bottom face of the piece"),
        _fixed({"piece_opening": "the central opening of the piece"})),
    "pour_liquid_into_cup.revised.visible_properties": C(
        ORIENT, text="Based on the provided images, which option best describes the initial pose of the bottle?"),
    "pour_liquid_into_cup.revised.relative_position": C(
        LR, text="In the head-camera image, is the bottle to the left or to the right of the cup?"),
    "press_by_number.revised.blue_button_side": C(
        ("left", "middle", "right"),
        text="In the head-camera image, which position does the blue button occupy among the three buttons?"),
    "set_button_colors.revised.press_cycle": C(YES_NO),
    "solve_equation.revised.missing_symbol": C(
        tuple("0123456789") + ("+", "-", "×", "÷"), lambda ref, ctx: EQUATION.get(_v(ref), _v(ref))),
    "stack_bowls.revised.interior_color": _palette_choice(),
    # ------------------------------------------------------ single choice (was facts)
    "build_tower.revised.board_support": C(
        ("below the board", "on top of the board", "beside the board", "no support blocks are needed"),
        lambda ref, ctx: {"below": "below the board"}[_facts(ref)[("support_relation", "support_blocks")]]),
    "fold_clothes.revised.folded_goal": C(
        ("neatly folded into a compact shape", "spread out flat", "rolled into a tube", "hung on a hook"),
        lambda ref, ctx: "neatly folded into a compact shape"),
    "hang_mugs.revised.hanging_goal": C(
        ("every mug hangs on the mug rack", "the mugs are stacked inside each other",
         "the mugs stand upright next to the rack", "one mug hangs on the rack"),
        lambda ref, ctx: "every mug hangs on the mug rack"),
    "imitate_sorting_sequence.revised.demonstration_correspondence": C(
        ("the object of the same category", "the object in the same position", "the object of the same color",
         "the object closest to it"),
        lambda ref, ctx: "the object of the same category",
        text="How does each object in the foreground execution group correspond to an object in the far "
             "demonstration group?"),
    "insert_key.revised.key_target": C(
        ("the key goes into the key slot", "the key goes onto the table beside the slot",
         "the slot is moved onto the key", "the key is handed to the other gripper and kept there"),
        lambda ref, ctx: "the key goes into the key slot"),
    "play_stacking_toy.revised.toy_target_relation": C(
        ("every movable piece onto its compatible peg", "only the circular pieces onto any peg",
         "all pieces into one stack on the table", "every piece into the box"),
        lambda ref, ctx: "every movable piece onto its compatible peg"),
    "stack_bowls.revised.stack_relation": C(
        ("all three bowls nested in one stable stack", "the bowls placed side by side", "two separate stacks",
         "the bowls turned upside down"),
        lambda ref, ctx: "all three bowls nested in one stable stack"),
    "store_tools_in_toolbox.revised.finishing_requirement": C(
        ("after all tools are correctly seated in the toolbox", "after each single tool placement",
         "before picking up the first tool", "the arm is never reset"),
        lambda ref, ctx: "after all tools are correctly seated in the toolbox"),
    # --------------------------------------------------------------- multi select
    "find_category_outlier.revised.candidate_categories": M("scene_categories", _same, multiset=True),
    "imitate_sorting_sequence.revised.execution_categories": M(
        ("watch", "action camera", "toy car", "phone", "figurine", "toy garage", "speaker", "wallet", "tape measure",
         "cup"), _tokens(IMITATE)),
    "place_between_references.revised.reference_categories": M(("bowl", "speaker", "cup", "bottle", "box", "mug"), _same),
    "play_stacking_toy.revised.piece_outer_shapes": M(
        ("circular", "rectangular", "square", "star-shaped", "triangular", "hexagonal"), _same),
    "store_tools_in_toolbox.revised.tool_inventory": M(
        ("hammer", "pliers", "tape measure", "wrench", "screwdriver", "saw"), _tokens(TOOLS)),
    "build_tower.revised.construction_targets": M(
        ("the wooden blocks", "the wooden boards", "the camera stand", "the table surface", "the robot arms"),
        lambda ref, ctx: ["the wooden blocks", "the wooden boards"]),
    # ------------------------------------------------------------- ordered lists
    "classify_objects_by_language.revised.basket_color_order": O(("white", "blue", "red", "green", "yellow", "black")),
    "cover_blocks.revised.block_color_order": O(("red", "green", "blue", "yellow", "white")),
    "cover_blocks.revised.uncover_target_order": O(("left", "middle", "right")),
    "set_button_colors.revised.initial_colors": O(("red", "green", "blue", "yellow", "white")),
    "set_button_colors.revised.target_colors": O(("red", "green", "blue", "yellow", "white")),
    "press_by_number.revised.card_values": O(
        "digit", lambda ref, ctx: [_facts(ref)[("card_value", "left_card")], _facts(ref)[("card_value", "right_card")]]),
    # --------------------------------------------------------------------- fields
    "classify_objects_by_language.revised.category_basket_targets": F(
        "categories", lambda ref, ctx: {u["canonical_fact"]["subject"].replace("_", " "):
                                        u["canonical_fact"]["value"]["basket_position"]
                                        for u in ref["required_units"]},
        text="According to the task instruction, which basket (by its left, middle or right position in the "
             "head-camera image) must receive each object category?"),
    "pour_liquid_into_cup.revised.flow_alignment": F(
        {"outflow_target": ("into the cup opening or interior", "onto the outer wall of the cup",
                            "onto the table next to the cup", "back into the bottle"),
         "if_the_stream_would_miss": ("realign the bottle outlet over the cup opening", "keep pouring unchanged",
                                      "move the cup away", "stop and reset the arm")},
        lambda ref, ctx: {"outflow_target": "into the cup opening or interior",
                          "if_the_stream_would_miss": "realign the bottle outlet over the cup opening"}),
    "pour_liquid_into_cup.revised.source_receiver_binding": F(
        {"source": tuple(SOURCE_RECEIVER.values()), "receiver": tuple(SOURCE_RECEIVER.values())},
        lambda ref, ctx: {"source": SOURCE_RECEIVER[_facts(ref)[("source", "liquid_transfer")]],
                          "receiver": SOURCE_RECEIVER[_facts(ref)[("receiver", "liquid_transfer")]]}),
    "press_by_number.revised.press_requirements": F(
        {"left_red_button_presses": "integer", "right_red_button_presses": "integer",
         "blue_button_role": ("press once to confirm after each red button's presses", "press once at the very start",
                              "press after every single red press", "it is not used")},
        lambda ref, ctx: {"left_red_button_presses": _facts(ref)[("press_count", "left_red_button")],
                          "right_red_button_presses": _facts(ref)[("press_count", "right_red_button")],
                          "blue_button_role": "press once to confirm after each red button's presses"}),
    "push_T.revised.goal_and_method": F(
        {"final_relation": ("the T block outline coincides with the gray T pad", "the T block lies next to the pad",
                            "the T block sits on the pad rotated by 90 degrees", "any part of the T block touches the pad"),
         "movement": ("push it along the table", "pick it up and place it", "rotate it in place only",
                      "slide the pad under it")},
        lambda ref, ctx: {"final_relation": "the T block outline coincides with the gray T pad",
                          "movement": "push it along the table"}),
    "push_T.revised.initial_relation": F(
        {"T_block_side_of_pad": LR, "outlines_coincide_now": YES_NO},
        lambda ref, ctx: {"T_block_side_of_pad": _facts(ref)[("relative_position", "T_block_to_pad")],
                          "outlines_coincide_now": "yes" if _facts(ref)[("outlines_coincide", "T_block_and_pad")] else "no"}),
    "store_tools_in_toolbox.revised.tool_positions": F(
        {"hammer": ("left of the toolbox", "right of the toolbox"), "pliers": ("left of the toolbox", "right of the toolbox")},
        lambda ref, ctx: {k: _facts(ref)[("relative_position", k)] + " of the toolbox" for k in ("hammer", "pliers")}),
    "store_tools_in_toolbox.revised.tool_slot_binding": F(
        {"slot_choice": ("the recess whose shape matches the tool", "any free recess", "the recess closest to the tool",
                         "recesses filled from left to right"),
         "orientation": ("the tool must lie aligned with the recess outline", "any orientation is acceptable")},
        lambda ref, ctx: {"slot_choice": "the recess whose shape matches the tool",
                          "orientation": "the tool must lie aligned with the recess outline"}),
}
CATEGORY_DISTRACTORS = ("mug", "block", "bottle", "bowl", "box", "cup", "ball", "can")


# ------------------------------------------------------------------- scene

class Scene:
    """Sealed initial state of one attempt; never reads model answers."""

    def __init__(self, attempt, items=None):
        """``items``: the initial items to use instead of the attempt's own grading manifest (e.g. a zero-model
        capture's items recompiled with the release's case calibration)."""
        self.attempt = Path(attempt)
        truth = read_json(self.attempt / "private/initial_truth.json")
        evidence = read_json(self.attempt / "private/initial_visual_evidence.json")
        self.public = read_json(self.attempt / "public/initial_snapshot.json")
        if items is None:
            items = read_json(self.attempt / "private/grading_manifest.json")["items"]
        self.items = {i["question_id"]: i for i in items}
        self.instruction = self.public["instruction"]
        self.categories = {k: v.get("category_name") for k, v in evidence["assets"].items()}
        self.head = evidence["cameras"]["cam_head"]["objects"]
        robot = truth["robot_state"]
        self.grippers = {"left gripper": robot["left_arm_ee_pose"][:3], "right gripper": robot["right_arm_ee_pose"][:3]}
        centers = {}
        for item in self.items.values():  # verified asset bbox centers where a v1 item measured them
            for row in (item.get("reference") or {}).get("objects", []) or []:
                if isinstance(row, dict) and row.get("id") and row.get("center_m"):
                    centers[row["id"]] = row["center_m"]
        objects = {**(truth.get("other_objects") or {}), **truth["objects"]}
        self.centers = {k: centers.get(k, v["pose"][:3]) for k, v in objects.items()
                        if isinstance(v, dict) and v.get("pose") and v.get("exists", True)}
        self.layout = {row["label"]: row for group in truth["layout"].values() if isinstance(group, dict)
                       for rows in group.values() if isinstance(rows, list) for row in rows
                       if isinstance(row, dict) and "label" in row}

    def v1_text(self, qid):
        """The question text this attempt's v1 run showed (its reference matches it)."""
        data = read_json(self.attempt / "public/questions.json")
        rows = data if isinstance(data, list) else data.get("items") or data.get("questions") or next(
            v for v in data.values() if isinstance(v, list))
        found = [q["question_en"] for q in rows if q["question_id"] == qid]
        if len(found) != 1:
            raise Ineligible("v1_case_text_missing")
        return found[0]

    def visible(self, label):
        stats = self.head.get(label) or {}
        return stats.get("status") == "captured" and stats.get("visible_pixel_count", 0) >= MIN_VISIBLE_PIXELS

    def require_visible(self, *labels):
        for label in labels:
            if label not in self.centers or not self.visible(label):
                raise Ineligible(f"not_clearly_visible_in_head_camera:{label}")

    def image_x(self, label):
        box = self.head[label]["bbox_xyxy"]
        return (box[0] + box[2]) / 2

    def ref(self, question_id):
        item = self.items.get(question_id)
        if item is None or item["eligibility"]["status"] != "eligible":
            raise Ineligible("v1_reference_ineligible")
        return item["reference"]


def _xy(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def nearest_gripper(scene, label):
    scene.require_visible(label)
    d = {g: _xy(p, scene.centers[label]) for g, p in scene.grippers.items()}
    if abs(d["left gripper"] - d["right gripper"]) < GRIPPER_MARGIN_M:
        raise Ineligible("grippers_nearly_equidistant")
    return min(d, key=d.get), {"horizontal_distance_m": d}


def distance_cm(scene, label, goal_point, goal_labels):
    scene.require_visible(label, *goal_labels)
    cm = 100 * _xy(scene.centers[label], goal_point)
    if cm < MIN_DISTANCE_CM:
        raise Ineligible("distance_too_small_for_relative_accuracy")
    return round(cm, 2), {"horizontal_distance_m": cm / 100}


# Each resolver returns (label, public description) for the task's key object.
def _largest_digit(scene):
    # v1 marks this ineligible unless every digit is readable in the images.
    scene.ref("arrange_largest_number.revised.visible_goal_relative_order")
    rows = scene.ref("arrange_largest_number.revised.visible_digit_positions")["objects"]
    best = max(rows, key=lambda r: r["selector"]["digit"])
    return best["id"], "the digit block showing the largest digit"


def _labels(scene, prefix):
    return sorted(k for k in scene.centers if k.startswith(prefix))


def _leftmost(scene, labels):
    visible = [k for k in labels if scene.visible(k)]
    if len(visible) != len(labels):
        raise Ineligible("goal_inventory_not_fully_visible")
    return min(visible, key=scene.image_x)


def _outlier(scene):
    cats = {k: scene.categories[k] for k in _labels(scene, "candidate")}
    unique = [k for k, c in cats.items() if list(cats.values()).count(c) == 1]
    if len(unique) != 1:
        raise Ineligible("outlier_not_unique")
    return unique[0], "the object whose category differs from the other two"


def _green_block(scene):
    labels = scene.items["build_tower.revised.support_block_shape"]["required_object_labels"]
    if len(labels) != 1:
        raise Ineligible("green_block_binding")
    return labels[0], "the green block"


def _single(prefix, text):
    def resolve(scene):
        labels = _labels(scene, prefix)
        if len(labels) != 1:
            raise Ineligible(f"{prefix}_count_{len(labels)}")
        return labels[0], text
    return resolve


def _fixed_label(label, text):
    return lambda scene: (label, text)


def _pack_first(scene):
    match = re.match(r"Place (.+?) \(A\)", scene.instruction)
    if not match:
        raise Ineligible("pack_instruction_unparsed")
    return "A", "the " + match.group(1)


def _blue_button(scene):
    """Two red buttons share one asset category; the blue button is the unique one."""
    buttons = {k: scene.layout[k].get("category_idx") for k in _labels(scene, "button") if k in scene.layout}
    unique = [k for k, c in buttons.items() if list(buttons.values()).count(c) == 1]
    if len(buttons) != 3 or len(unique) != 1:
        raise Ineligible("blue_button_binding")
    return unique[0], "the blue button"


NEAREST = {
    "arrange_largest_number": _largest_digit,
    "build_tower": _green_block,
    "cover_blocks": _fixed_label("red", "the red block"),
    "find_category_outlier": _outlier,
    "hang_mugs": _fixed_label("cup_holder", "the mug rack"),
    "hold_button_until_cue": _fixed_label("mallet", "the mallet"),
    "insert_key": _fixed_label("key", "the key"),
    "pack_mixed_objects_into_box_v1": _pack_first,
    "place_between_references": _fixed_label("figurine", "the figurine"),
    "pour_liquid_into_cup": _fixed_label("bottle", "the bottle"),
    "press_by_number": _blue_button,
    "push_T": _fixed_label("t", "the movable T block"),
    "store_tools_in_toolbox": _fixed_label("hammer", "the hammer"),
}


def _goal_label(label, text):
    return lambda scene: (scene.centers.get(label), [label], text)


def _midpoint(scene):
    a, b = scene.centers["speaker"], scene.centers["bowl"]
    return [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2], ["speaker", "bowl"], \
        "the midpoint between the speaker and the bowl"


def _leftmost_pad(scene):
    pad = _leftmost(scene, _labels(scene, "mat_"))
    return scene.centers[pad], [pad], "the leftmost pad in the head-camera image"


DISTANCE = {
    "arrange_largest_number": _leftmost_pad,
    "clear_keyboard_then_close_laptop": _goal_label("mat", "the mouse mat"),
    "hold_button_until_cue": _goal_label("button", "the button"),
    "insert_key": _goal_label("slot", "the key slot"),
    "pack_mixed_objects_into_box_v1": _goal_label("box", "the box"),
    "place_between_references": _midpoint,
    "pour_liquid_into_cup": _goal_label("cup", "the cup"),
    "push_T": _goal_label("target_t", "the gray T pad"),
    "store_tools_in_toolbox": _goal_label("toolbox", "the toolbox"),
}

CYCLE = ("red", "blue", "green")


def _presses_press_by_number(scene):
    f = _facts(scene.ref("press_by_number.revised.press_requirements"))
    return f[("press_count", "left_red_button")] + f[("press_count", "right_red_button")] + 2


def _presses_set_buttons(scene):
    start = scene.ref("set_button_colors.revised.initial_colors")["value"]
    target = scene.ref("set_button_colors.revised.target_colors")["value"]
    return sum((CYCLE.index(t) - CYCLE.index(s)) % 3 for s, t in zip(start, target))


def _count_prefix(prefix):
    def count(scene):
        labels = _labels(scene, prefix)
        if not labels:
            raise Ineligible(f"no_{prefix}_objects")
        return len(labels)
    return count


def _cover_first(scene):
    order = scene.ref("cover_blocks.revised.block_color_order")["value"]
    return f"the {order[0]} block"


NEW = {
    "press_by_number.v2.total_presses": dict(
        task="press_by_number", dimension="C", group="C1", kind="integer", input="instruction", builder=_presses_press_by_number,
        text="Following the task instruction and the number cards visible in the images, how many button presses "
             "does the whole task require in total (count every press of every button)?"),
    "set_button_colors.v2.total_presses": dict(
        task="set_button_colors", dimension="C", group="C1", kind="integer", input="instruction", builder=_presses_set_buttons,
        text="Using the current button colors in the images and the task instruction, what is the minimum total "
             "number of press-and-release cycles (both buttons together) needed to reach the requested colors?"),
    "classify_objects_by_language.v2.objects_to_move": dict(
        task="classify_objects_by_language", dimension="C", group="C1", kind="integer", input="instruction",
        builder=_count_prefix("cat"),
        text="According to the task instruction and the images, how many objects must the robot put into baskets "
             "in total?"),
    "cover_blocks.v2.first_block": dict(
        task="cover_blocks", dimension="C", group="C1", kind="choice", input="instruction", builder=_cover_first,
        options=("the red block", "the green block", "the blue block"),
        text="Following the task instruction, which block must be covered first?"),
}
DISTANCE_OBJECT = {**NEAREST, "clear_keyboard_then_close_laptop": _single("obstacle", "the object on the laptop keyboard")}
for _task, _resolve in NEAREST.items():
    NEW[f"{_task}.v2.nearest_gripper"] = dict(
        task=_task, dimension="A", group="A4", kind="choice", input="measurements", options=GRIPPERS,
        resolve=_resolve, builder="nearest",
        text="Using the images, the camera calibration and the measured end-effector positions, which gripper is "
             "horizontally closer to {target}?")
for _task, _goal in DISTANCE.items():
    NEW[f"{_task}.v2.goal_distance"] = dict(
        task=_task, dimension="A", group="A4", kind="number", input="measurements",
        resolve=DISTANCE_OBJECT[_task], goal=_goal, builder="distance",
        text="Using the images and the camera calibration, what is the horizontal distance, in centimeters, "
             "between the center of {target} and the center of {goal}?")


# ------------------------------------------------------------------ questions

def _schema(spec, options):
    kind = spec["kind"]
    if kind == "choice":
        answer = {"enum": list(options)}
    elif kind == "integer":
        answer = {"type": "integer", "minimum": 0}
    elif kind == "number":
        answer = {"type": "number", "minimum": 0}
    elif kind == "multi":
        answer = {"type": "array", "items": {"enum": list(options)}, "minItems": 1}
        if not spec.get("multiset"):
            answer["uniqueItems"] = True
    elif kind == "ordered":
        answer = {"type": "array", "minItems": 1,
                  "items": {"type": "integer", "minimum": 0, "maximum": 9} if options == "digit" else {"enum": list(options)}}
    else:
        answer = {"type": "object", "additionalProperties": False, "required": sorted(options),
                  "properties": {k: ({"type": "integer", "minimum": 0} if v == "integer" else {"enum": list(v)})
                                 for k, v in sorted(options.items())}}
    return {"type": "object", "additionalProperties": False, "required": ["answer"], "properties": {"answer": answer}}


def _render(text, spec, options):
    kind = spec["kind"]
    if kind == "choice":
        return f"{text}\nAnswer with exactly one of: " + "; ".join(options) + "."
    if kind == "multi":
        tail = " (repeat a value once per object)" if spec.get("multiset") else ""
        return f"{text}\nSelect every value that applies{tail}, from: " + "; ".join(options) + "."
    if kind == "ordered":
        allowed = "integers 0-9" if options == "digit" else "; ".join(options)
        return f"{text}\nGive the values in the requested order, using only: {allowed}."
    if kind == "fields":
        return text + "\nFill every field with one allowed value: " + "; ".join(
            f"{k} = {'an integer' if v == 'integer' else ' | '.join(v)}" for k, v in sorted(options.items())) + "."
    if kind == "number":
        return f"{text}\nAnswer with one number in centimeters."
    return f"{text}\nAnswer with one integer."


def _public(scene, case, qid, spec, text, options, input_kind, old=None):
    question = {
        "schema": SCHEMA, "bank_version": BANK_VERSION, "instance_id": f"{case['case_id']}/{qid}",
        "question_id": qid, "task_name": case["task_name"], "layout_id": case["layout_id"],
        "dimension": spec["dimension"], "question_en": _render(text, spec, options),
        "answer_schema": _schema(spec, options), "output_rule": OUTPUT_RULE,
        "images": scene.public["images"], "input_kind": input_kind,
    }
    if input_kind in {"images_and_public_instruction", "instruction", "measurements"}:
        question["public_instruction_en"] = scene.instruction
    if input_kind == "measurements":
        question["public_measurements"] = scene.public["measurements"]
    return question


def build_case(case, attempt, bank):
    """Return [(public question, private item)] for every v2-asked template of this case."""
    scene = Scene(attempt)
    task = case["task_name"]
    out = []
    v1 = {q["question_id"]: q for q in bank["tasks"][task]["questions"]}
    for qid, spec in CONVERTED.items():
        if not qid.startswith(task + "."):
            continue
        meta = v1[qid]
        seed = (case["case_id"], qid)
        item = scene.items.get(qid)
        options, reference, reason = _base_options(spec), None, None
        try:
            ref = scene.ref(qid)
            if options == "palette":
                options = palette_options(spec["reference"](ref, scene), *seed)
            elif options == "scene_categories":
                present = sorted({scene.categories[k] for k in _labels(scene, "candidate")})
                extra = [c for c in sorted(CATEGORY_DISTRACTORS, key=lambda c: _rng(c, *seed)) if c not in present]
                options = shuffled(present + extra[:4 - len(present)], *seed)
            elif options == "categories":
                reference = spec["reference"](ref, scene)
                options = {k: ("left", "middle", "right") for k in reference}
            elif spec["kind"] == "choice" and options:
                options = shuffled(options, *seed)
            elif spec["kind"] == "multi":
                options = shuffled(options, *seed)
            reference = spec["reference"](ref, scene) if reference is None else reference
            _check_reference(spec, options, reference)
            status = "eligible"
        except Ineligible as error:
            status, reason = "ineligible", str(error)
            options = _fallback_options(spec, seed)
        tag = ood_vqa.variant(case, qid)
        text = spec.get("text") or meta["question_en"]
        if text == CASE_TEXT:
            text = scene.v1_text(qid)
        public = _public(scene, case, qid, {**spec, "dimension": meta["dimension"]},
                         ood_vqa.apply(text, tag), options, meta["input_kind"])
        private = {"instance_id": public["instance_id"], "question_id": qid, "source": "converted_v1",
                   "group": meta["aggregation_group"], "dimension": meta["dimension"], "kind": spec["kind"],
                   "multiset": bool(spec.get("multiset")), "reference": reference,
                   "eligibility": {"status": status, "reason": reason},
                   "v1_reference_sha256": fingerprint(item.get("reference")) if item else None}
        out.append((public, private | ({"ood24_vqa": tag} if tag else {})))
    for qid, spec in NEW.items():
        if spec["task"] != task:
            continue
        seed = (case["case_id"], qid)
        text, proof, reason = spec["text"], {}, None
        options = shuffled(spec["options"], *seed) if spec.get("options") else None
        try:
            if spec["builder"] == "nearest":
                label, target = spec["resolve"](scene)
                text = text.format(target=target)
                reference, proof = nearest_gripper(scene, label)
            elif spec["builder"] == "distance":
                label, target = spec["resolve"](scene)
                point, goal_labels, goal = spec["goal"](scene)
                if point is None:
                    raise Ineligible("goal_missing")
                text = text.format(target=target, goal=goal)
                reference, proof = distance_cm(scene, label, point, goal_labels)
            else:
                reference = spec["builder"](scene)
            _check_reference(spec, options, reference)
            status = "eligible"
        except (Ineligible, KeyError) as error:
            status, reason, reference = "ineligible", f"{type(error).__name__}:{error}", None
            text = text.replace("{target}", "the task object").replace("{goal}", "its goal")
        input_kind = {"measurements": "measurements", "instruction": "images_and_public_instruction"}[spec["input"]]
        public = _public(scene, case, qid, spec, text, options, input_kind)
        tag = ood_vqa.variant(case, qid)
        private = {"instance_id": public["instance_id"], "question_id": qid, "source": "new_v2",
                   "group": spec["group"], "dimension": spec["dimension"], "kind": spec["kind"],
                   "multiset": False, "reference": reference, "proof": proof,
                   "eligibility": {"status": status, "reason": reason}}
        out.append((public, private | ({"ood24_vqa": tag} if tag else {})))
    return out


def _base_options(spec):
    for key in ("options", "items", "fields"):
        if spec.get(key) is not None:
            return spec[key]
    return None


def _fallback_options(spec, seed):
    options = _base_options(spec)
    if options in ("palette", "scene_categories"):
        return list(PALETTE[:4]) if options == "palette" else list(CATEGORY_DISTRACTORS[:4])
    if options == "categories":
        return {"category": ("left", "middle", "right")}
    return shuffled(options, *seed) if isinstance(options, (list, tuple)) else options


def _check_reference(spec, options, reference):
    kind = spec["kind"]
    if kind == "choice" and reference not in options:
        raise ValueError(f"reference {reference!r} not among options")
    if kind == "integer" and (type(reference) is not int or reference < 0):
        raise ValueError("integer reference invalid")
    if kind == "number" and (not isinstance(reference, float) or reference < MIN_DISTANCE_CM):
        raise ValueError("number reference invalid")
    if kind == "multi" and (not reference or any(r not in options for r in reference)):
        raise ValueError(f"multi reference {reference!r} outside options")
    if kind == "ordered" and options != "digit" and any(r not in options for r in reference):
        raise ValueError(f"ordered reference {reference!r} outside items")
    if kind == "fields":
        for key, value in reference.items():
            allowed = options[key]
            if (allowed == "integer" and type(value) is not int) or (allowed != "integer" and value not in allowed):
                raise ValueError(f"field {key}={value!r} outside allowed values")


# --------------------------------------------------------------------- grading

class FormatViolation(ValueError):
    pass


def _validate(value, schema):
    if "enum" in schema:
        if value not in schema["enum"] or type(value) is bool:
            raise FormatViolation("value_not_allowed")
        return
    kind = schema.get("type")
    if kind == "integer":
        if type(value) is not int or value < schema.get("minimum", value) or value > schema.get("maximum", value):
            raise FormatViolation("integer_required")
    elif kind == "number":
        if type(value) not in (int, float) or not math.isfinite(value) or value < schema.get("minimum", value):
            raise FormatViolation("number_required")
    elif kind == "array":
        if not isinstance(value, list) or len(value) < schema.get("minItems", 0):
            raise FormatViolation("array_required")
        if schema.get("uniqueItems") and len(set(map(json.dumps, value))) != len(value):
            raise FormatViolation("duplicate_items")
        for row in value:
            _validate(row, schema["items"])
    elif kind == "object":
        if not isinstance(value, dict) or set(value) != set(schema["required"]):
            raise FormatViolation("fields_mismatch")
        for key, sub in schema["properties"].items():
            _validate(value[key], sub)


def grade(public, private, answer):
    """Deterministic score in [0, 1]; ``None`` only for ineligible or missing first answers."""
    from ..native16.protocol import strict_json_loads

    base = {"instance_id": private["instance_id"], "question_id": private["question_id"], "grader": GRADER}
    if private["eligibility"]["status"] != "eligible":
        return base | {"status": "ineligible", "score": None}
    if answer is None:
        return base | {"status": "pending", "score": None}
    if answer.get("status") == "infrastructure_missing":
        return base | {"status": "infrastructure_missing", "score": None}
    text = answer.get("answer_text")
    try:
        if answer.get("protocol_violation") or not isinstance(text, str):
            raise FormatViolation(answer.get("protocol_violation") or "no_text")
        try:
            value = strict_json_loads(text)
        except Exception:
            raise FormatViolation("invalid_json") from None
        if not isinstance(value, dict) or set(value) != {"answer"}:
            raise FormatViolation("top_level_fields")
        _validate(value["answer"], public["answer_schema"]["properties"]["answer"])
    except FormatViolation as error:
        return base | {"status": "scored", "score": 0.0, "format_compliant": False, "reason": str(error)}
    got, ref, kind = value["answer"], private["reference"], private["kind"]
    if kind in ("choice", "integer"):
        score = float(got == ref)
    elif kind == "number":
        error = abs(got - ref) / ref
        score = sum(error < 1 - theta for theta in MRA_THRESHOLDS) / len(MRA_THRESHOLDS)
    elif kind == "multi":
        if private.get("multiset"):
            from collections import Counter
            hit = sum((Counter(got) & Counter(ref)).values())
        else:
            hit = len(set(got) & set(ref))
        score = 0.0 if not hit else 2 * hit / (len(got) + len(ref))
    elif kind == "ordered":
        score = sum(a == b for a, b in zip(got, ref)) / max(len(got), len(ref))
    else:
        score = sum(got[k] == v for k, v in ref.items()) / len(ref)
    return base | {"status": "scored", "score": score, "format_compliant": True, "answer": got}


def messages(public, public_root):
    """System + user(text, three original PNG views), the same transport as v1 initial VQA."""
    import base64

    text = public["question_en"]
    if "public_instruction_en" in public:
        text = "Task instruction: " + public["public_instruction_en"] + "\n\nQuestion: " + text
    if "public_measurements" in public:
        text += "\nPublic calibration and measured robot state:\n" + json.dumps(
            public["public_measurements"], sort_keys=True, separators=(",", ":"), allow_nan=False)
    text += "\nAnswer schema:\n" + json.dumps(public["answer_schema"], sort_keys=True, separators=(",", ":")) + \
        "\n" + public["output_rule"]
    content = [{"type": "text", "text": text}]
    for image in public["images"]:
        data = (Path(public_root) / image["path"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != image["sha256"]:
            raise ValueError("public image changed")
        content += [{"type": "text", "text": "Initial view: " + image["view"]},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(data).decode()}}]
    system = ("Answer the visual question in English using the supplied initial images and public information. "
              "Do not use tools. Return only one JSON object following the supplied answer schema.")
    return [{"role": "system", "content": system}, {"role": "user", "content": content}]
