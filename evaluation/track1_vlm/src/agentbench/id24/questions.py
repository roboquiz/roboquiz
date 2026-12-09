"""Frozen ID24 questions and source-bound recipes; no simulator or model calls.

The source catalogue is not a reset.  Even a compilable source reference remains
pending until the caller supplies a measured, image-bound reset qualification.
Only public_questions may enter a model request.  Everything else is private.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from itertools import product
from pathlib import Path

from ..storage import fingerprint, case_digest
from ..structured_protocol import export_runtime_question
from ..structured_reference import compile_item
from . import ood_vqa
from .eval24_v3 import RULE as V3_RULE
from .instructions import model_instruction, scene_bound_instruction

BANK_PATH = Path(__file__).parents[1] / "data/id24.questions.v1.json"
NEW7 = frozenset({
    "clear_keyboard_then_close_laptop", "find_category_outlier",
    "hold_button_until_cue", "hold_water_mug", "mirror_pair_layout",
    "place_between_references", "set_button_colors",
})

# One shared public dictionary, not a task-selected list of correct parameters.
PLAN_PARAMETERS = {
    "target": "Public destination selector.",
    "target_rule": "Public geometric or instruction rule identifying a destination.",
    "criterion": "Public object-selection rule.",
    "remember": "Public observation to remember.",
    "reference": "Previously visible reference used for matching.",
    "count": "Number of full press-and-release cycles.",
    "target_color": "Requested visible final color.",
    "duration_s": "Duration in seconds.",
    "within_s": "Maximum response delay in seconds.",
    "until": "Observable stopping event; do not use hidden simulation time.",
    "direction": "Required orientation or direction.",
    "contact_part": "Tool feature contacting the target.",
    "comparison": "Comparison such as at_least or greater_than.",
    "height_delta_m": "Height change from the initial state, in meters.",
    "height_delta_min_m": "Minimum height change, in meters.",
    "height_delta_max_m": "Maximum height change, in meters.",
    "tilt_max_deg": "Largest permitted tilt from upright, in degrees.",
    "tilt_constraint_starts_at_height_m": "Height change at which tilt is constrained.",
    "closed_angle_max_deg": "Largest final lid angle from fully closed, in degrees.",
    "base_displacement_max_m": "Maximum displacement of a fixture base.",
    "other_objects_displacement_max_m": "Maximum displacement of non-target objects.",
    "reference_displacement_max_m": "Maximum displacement of reference objects.",
    "reference_rotation_max_deg": "Maximum rotation of reference objects.",
    "contact_center_tolerance_m": "Maximum offset of contact centers.",
    "position_tolerance_m": "Allowed placement error, in meters.",
    "axis_tolerance_deg": "Allowed axis orientation error, in degrees.",
    "reflection_axis": "Public object/line defining a reflection.",
    "midpoint_radius_m": "Radius of an allowed region around a midpoint.",
    "reference_clearance_min_m": "Minimum clearance from reference objects.",
    "effective_retained_fraction_min": "Minimum fraction of effective fluid particles retained.",
    "ignored_scattered_fraction_max": "Maximum fraction ignored as scattered droplets.",
    **{key: "Boolean task constraint; fill from the instruction and observation." for key in (
        "released", "stable", "untouched", "all_objects", "fully_on_target",
        "objects_remain_on_mat", "clear_of_table", "continuous",
        "maintain_pressure", "release_button", "fully_released",
        "do_not_press_again", "retain_main_water", "inside_bowl",
        "full_release_each_cycle",
    )},
}


class QuestionBindingError(ValueError):
    """Missing or contradictory source/reset facts, never a candidate failure."""


def load_question_bank():
    return json.loads(BANK_PATH.read_text())


def _instruction(case):
    return model_instruction(case)["text"]


def _documents(case):
    docs = case.get("source_documents", {})
    if not isinstance(docs, dict):
        raise QuestionBindingError("source_documents_not_object")
    # No automatic filesystem discovery: it could silently bind an unfrozen
    # neighbouring case, expert trace, or a newer scene release.
    return {Path(k).name: copy.deepcopy(v) for k, v in docs.items()}


def _objects(case):
    docs = _documents(case)
    bound = docs.get("bound_initial_state.json", {})
    if bound.get("objects"):
        return copy.deepcopy(bound["objects"])
    initial = docs.get("task_initial_state.json", {})
    if initial.get("objects"):
        return copy.deepcopy(initial["objects"])
    objects = {}
    for kind, categories in docs.get("layout.json", {}).items():
        if not isinstance(categories, dict):
            continue
        for rows in categories.values():
            if not isinstance(rows, list):
                continue
            for row in rows:
                if isinstance(row, dict) and isinstance(row.get("label"), str):
                    objects[row["label"]] = copy.deepcopy(row) | {"kind": kind}
    return objects


def _state(case):
    docs = _documents(case)
    return docs.get("bound_initial_state.json", docs.get("task_initial_state.json", {}))


def _category(obj):
    if obj.get("category"):
        return obj["category"]
    asset = obj.get("asset", "").split("/")
    return asset[-2] if len(asset) >= 2 else None


def case_program(case):
    """Compile only instruction/initial-inventory semantics, never trace events.

    This also supplies the process compiler with case-specific order/counts.
    It deliberately does not assert any stage has actually been completed.
    """
    receipt = model_instruction(case)
    task, instruction = case["task_name"], receipt["text"]
    objects = _objects(case)
    program = {"instruction": instruction, "task_name": task}
    ood = case.get("ood24") is not None
    roboquiz = (case.get("runtime") or {}).get("family") == "roboquiz"
    bound = scene_bound_instruction(case) if ood or roboquiz else receipt["original_text"]
    # An evaluation24 v3 rewording (ID or OOD) changes only what the model
    # reads; order and targets still come from the recording's own text. The
    # RoboQuiz scenes show their revised instruction the same way (e.g. "five-
    # pointed star" for the recording's "pentagonal" Play pieces).
    scene_semantics = ood or receipt.get("rule") == V3_RULE or (roboquiz and bound != receipt["text"])
    source_program = case.get("source_facts", {}).get("task_program")
    if isinstance(source_program, dict) and source_program.get("instruction") not in (None, bound):
        raise QuestionBindingError("case_program_instruction_mismatch")
    if receipt["changed"]:
        program["instruction_normalization"] = receipt
    if scene_semantics:
        # The model sees the approved view (a paraphrase for semantic OOD);
        # order and targets come from the recording's own task text, which the
        # native success logic was generated from.
        instruction = bound
        program["semantics_source"] = "scene_bound_instruction"
    if task == "arrange_largest_number":
        count = sum(_category(o) == "number" for o in objects.values())
        if count not in (4, 5):
            raise QuestionBindingError("arrange_digit_inventory_not_four_or_five")
        program.update(digit_count=count, native_scores=[5, 15, 30, 100] if count == 4 else [5, 15, 25, 40, 100])
    elif task == "cover_blocks":
        match = re.search(r"uncover.*?order:\s*([^.]+)", instruction, re.I)
        colors = re.findall(r"\b(red|green|blue)\b", match.group(1), re.I) if match else []
        if len(colors) != 3 or len(set(map(str.lower, colors))) != 3:
            raise QuestionBindingError("cover_instruction_order_unbound")
        program.update(cover_order=["left", "middle", "right"], uncover_order=[c.lower() for c in colors], native_scores=[0, 0, 5, 15, 30, 100])
    elif task == "fold_clothes":
        parts = re.findall(r"left sleeve|right sleeve|lower part", instruction.lower())
        if len(parts) != 3 or len(set(parts)) != 3:
            raise QuestionBindingError("fold_instruction_order_unbound")
        program["fold_order"] = [{"left sleeve": "left_sleeve", "right sleeve": "right_sleeve", "lower part": "bottom"}[p] for p in parts]
    elif task == "play_stacking_toy":
        groups = re.findall(r"all\s+(\d+)\s+(star-shaped|square|rectangular|circular)\s+pieces", instruction.lower())
        if scene_semantics:
            # evaluation24 wordings: "pentagonal"/"five-pointed star" pieces and
            # "then complete the 3 rectangle, 2 ..., and 1 circle groups".
            shape = {"pentagonal": "star-shaped", "five-pointed star": "star-shaped", "rectangle": "rectangular",
                     "circle": "circular"}
            groups = [(n, shape.get(s, s)) for n, s in re.findall(
                r"(\d+)\s+(five-pointed star|star-shaped|pentagonal|square|rectangular|rectangle|circular|circle)\b",
                instruction.lower())]
        if len(groups) != 4 or {int(n) for n, _ in groups} != {1, 2, 3, 4} or len({s for _, s in groups}) != 4:
            raise QuestionBindingError("toy_instruction_groups_unbound")
        program["groups"] = [{"count": int(n), "shape": s} for n, s in groups]
        program["native_scores"] = [10, 30, 60, 100]
    elif task == "pack_mixed_objects_into_box_v1":
        first = instruction.split(" into the box.", 1)[0]
        entries = re.findall(r"([^,]+?)\s*\(([ABCD])\)", first)
        order = [letter for _, letter in entries]
        if len(order) != 4 or set(order) != set("ABCD"):
            raise QuestionBindingError("pack_instruction_order_unbound")
        program["object_order"] = order
        program["object_names"] = {letter: re.sub(r"^(Place|then)\s+", "", name.strip()).strip() for name, letter in entries}
        declared = case.get("source_facts", {}).get("program")
        if isinstance(declared, str) and declared != "".join(order):
            raise QuestionBindingError("pack_declared_program_mismatch")
        program["native_scores"] = [25, 50, 75, 100]
    elif task == "store_tools_in_toolbox":
        first = instruction.split(" into their", 1)[0]
        order = re.findall(r"hammer|wrench|pliers|tape measure", first.lower())
        if len(order) != 4 or len(set(order)) != 4:
            raise QuestionBindingError("tool_instruction_order_unbound")
        program["tool_order"] = [x.replace(" ", "_") for x in order]
    elif task == "set_button_colors":
        match = re.search(r"left button to (red|blue|green) and the right button to (red|blue|green)", instruction)
        if match:
            program["target_colors"] = list(match.groups())
        else:
            # Other wordings name each side once: the RoboQuiz scenes' "until the left button is red and the
            # right button is blue", semantic OOD paraphrases such as "For the right button use blue; for the
            # left button use red."
            request = instruction.split("Colors cycle", 1)[0].lower()
            sides = [re.findall(rf"\b{side}\b(?:\s+button)?[^.;,]*?\b(red|blue|green)\b", request) for side in ("left", "right")]
            if any(len(colors) != 1 for colors in sides):
                raise QuestionBindingError("target_button_colors_unbound")
            program["target_colors"] = [colors[0] for colors in sides]
        declared = _state(case).get("target_colors")
        if declared is not None and [["red", "blue", "green"][v] for v in declared] != program["target_colors"]:
            raise QuestionBindingError("target_colors_instruction_state_mismatch")
    return program


def _facts(rows):
    return {"required_units": [{"id": f"u{i}", "canonical_fact": {"slot": s, "subject": o, "value": v}} for i, (s, o, v) in enumerate(rows, 1)]}


class _Plan:
    def __init__(self):
        self.nodes, self.edges, self.inventory = [], [], []

    def bind(self, identity, selector):
        self.inventory.append({"id": identity, "kind": selector["kind"], "aliases": [], "selector": selector})

    def add(self, action, kind, goal, *, parameters=None, after=(), selector=None, instance=None):
        node = {"id": f"n{len(self.nodes) + 1}", "action": action, "object": selector or {"kind": kind}, "goal": goal, "parameters": parameters or {}, "mandatory_parameters": list(parameters or {}), "instance_id": instance}
        self.nodes.append(node)
        self.edges.extend([[old, node["id"]] for old in after])
        return node["id"]

    def finish(self):
        v = {"id": "instruction_program", "nodes": self.nodes, "edges": self.edges}
        return {"canonical_plan": {"version": "agentbench.initial-plan.v2", "variants": [v], "inventory": self.inventory, "domain": {}}, "variants": [{"id": v["id"], "edges": v["edges"], "nodes": [{"id": n["id"], "text_en": f"{n['action']} {n['object']} {n['goal']}", "critical_fact_ids": []} for n in self.nodes]}]}


def _special_plan(case, program):
    """Fresh instruction DAGs for changed semantics and the seven new tasks.

    Unchanged RoboDojo plans remain delegated to the audited runtime compiler;
    substituting a simpler generic DAG would silently change their scoring.
    """
    task = case["task_name"]
    p = _Plan()
    if task == "cover_blocks":
        last = p.add("observe", "block", "remember_initial_colors")
        for side in program["cover_order"]:
            last = p.add("cover", "block", "cover_block", selector={"kind": "block", "position": side}, after=[last])
        for color in program["uncover_order"]:
            last = p.add("uncover", "block", "uncover_block", selector={"kind": "block", "color": color}, after=[last])
    elif task == "fold_clothes":
        last = []
        for part in program["fold_order"]:
            last = [p.add("fold", "garment", "compact_garment" if part == "bottom" else "fold_sleeve", selector={"kind": "garment", "part": part}, after=last)]
        p.add("reset", "robot_arm", "arm_home", after=last)
    elif task == "pack_mixed_objects_into_box_v1":
        last = []
        for letter in program["object_order"]:
            selector = {"kind": "task_object", "name": program["object_names"][letter]}
            place = p.add("place", "task_object", "inside_box", selector=selector, parameters={"target": {"kind": "box"}}, after=last)
            last = [p.add("wait", "task_object", "target_position", selector=selector, parameters={"released": True, "stable": True}, after=[place])]
        p.add("reset", "robot_arm", "arm_home", after=last)
    elif task == "store_tools_in_toolbox":
        last = []
        for tool in program["tool_order"]:
            last = [p.add("place", "tool", "matching_oriented_tool_recess", selector={"kind": "tool", "category": tool}, parameters={"target": {"kind": "matching_toolbox_recess"}, "released": True}, after=last)]
        p.add("reset", "robot_arm", "arm_home", after=last)
    elif task == "play_stacking_toy":
        # Ten repeated pieces need the actual visible identity inventory.
        # Synthetic indices would falsely claim visual grounding and cause
        # the unchanged v3 duplicate-step handling to collapse valid pieces.
        return None
    elif task == "match_and_pick_from_conveyor":
        remember = p.add("observe", "conveyor", "matching_candidate", parameters={"remember": "first_object"})
        arrival = p.add("wait", "arriving_candidate", "candidate_arrival", after=[remember])
        match = p.add("match", "arriving_candidate", "matching_candidate", parameters={"reference": "remembered_first_object"}, after=[arrival])
        p.add("pick", "arriving_candidate", "matching_candidate", after=[match])
    elif task == "clear_keyboard_then_close_laptop":
        moved = p.add("place", "keyboard_objects", "target_position", parameters={"target": {"kind": "mouse_mat"}, "all_objects": True, "fully_on_target": True})
        stable = p.add("wait", "keyboard_objects", "target_position", parameters={"released": True, "stable": True, "duration_s": 0.5}, after=[moved])
        closed = p.add("push", "laptop_lid", "target_orientation", parameters={"closed_angle_max_deg": 10, "base_displacement_max_m": 0.02}, after=[stable])
        p.add("wait", "laptop_lid", "target_orientation", parameters={"released": True, "duration_s": 0.5, "objects_remain_on_mat": True}, after=[closed])
    elif task == "find_category_outlier":
        selection = p.add("select", "candidate", "matching_candidate", parameters={"criterion": "category_differs_from_other_two"})
        raised = p.add("lift", "selected_candidate", "target_position", parameters={"height_delta_m": 0.08, "comparison": "at_least", "clear_of_table": True}, after=[selection])
        p.add("wait", "selected_candidate", "secure_grasp", parameters={"duration_s": 0.5, "other_objects_displacement_max_m": 0.02}, after=[raised])
    elif task == "hold_button_until_cue":
        grasp = p.add("grasp", "mallet", "secure_grasp")
        contact = p.add("push", "button", "target_position", parameters={"contact_part": "mallet_head", "contact_center_tolerance_m": 0.015, "continuous": True}, after=[grasp])
        cue = p.add("condition", "button", "confirm", parameters={"until": "color_change", "maintain_pressure": True}, after=[contact])
        release = p.add("reposition", "mallet", "target_position", parameters={"release_button": True, "within_s": 1, "fully_released": True}, after=[cue])
        p.add("wait", "button", "target_position", parameters={"untouched": True, "duration_s": 0.5, "do_not_press_again": True}, after=[release])
    elif task == "hold_water_mug":
        grasp = p.add("grasp", "mug", "secure_grasp")
        raised = p.add("lift", "mug", "target_position", parameters={"height_delta_min_m": 0.08, "height_delta_max_m": 0.12, "clear_of_table": True, "tilt_max_deg": 8, "tilt_constraint_starts_at_height_m": 0.01}, after=[grasp])
        p.add("wait", "mug", "secure_grasp", parameters={"duration_s": 1, "retain_main_water": True, "effective_retained_fraction_min": 0.95, "ignored_scattered_fraction_max": 0.2}, after=[raised])
    elif task == "mirror_pair_layout":
        # Every movable piece mirrors its reference: one block and one short board in ID/V/S, while the
        # behavior variants drop a pair (B2, B3) or add a second block or board (B1, B4, B5).
        kinds = {"Rigid/block/00002": "block", "Rigid/block/00001": "short_board"}
        current_roles = _objects(case)
        movable = sorted(label for label, row in current_roles.items() if row.get("role") == "movable")
        if not movable or any(current_roles[label].get("asset") not in kinds for label in movable):
            raise QuestionBindingError("mirror_plan_actor_source_unbound")
        for label in movable:
            p.bind(label, {"kind": kinds[current_roles[label]["asset"]]})
            if p.inventory[-1]["kind"] == "short_board":
                p.inventory[-1]["aliases"] = ["short plank", "short wooden plank"]
        places = [p.add("place", kinds[current_roles[label]["asset"]], "target_position", parameters={"target_rule": "reflection_of_matching_reference", "reflection_axis": "initial_long_board_centerline", "position_tolerance_m": 0.015, "reference_displacement_max_m": 0.01, "reference_rotation_max_deg": 3}, instance=label) for label in movable]
        orients = [p.add("orient", "short_board", "target_orientation", parameters={"direction": "reflected_reference_orientation", "axis_tolerance_deg": 15}, instance=label) for label in movable if kinds[current_roles[label]["asset"]] == "short_board"]
        p.add("wait", "loose_pair" if len(movable) == 2 else "loose_objects", "target_position", parameters={"released": True, "stable": True, "duration_s": 0.5}, after=places + orients)
    elif task == "place_between_references":
        target = p.add("select", "table_region", "target_position", parameters={"target_rule": "midpoint_of_initial_speaker_and_bowl_centers"})
        place = p.add("place", "figurine", "target_position", parameters={"target": {"kind": "table_region"}, "midpoint_radius_m": 0.05, "reference_clearance_min_m": 0.02, "reference_displacement_max_m": 0.02, "inside_bowl": False}, after=[target])
        p.add("wait", "figurine", "target_position", parameters={"released": True, "duration_s": 0.5}, after=[place])
    elif task == "set_button_colors":
        # Correct colors permit either no press or complete extra color cycles.
        # Explicit variants keep a real press distinct from skipping the button.
        start = _state(case).get("start_colors")
        if not isinstance(start, list) or len(start) != 2 or any(type(n) is not int or n not in (0, 1, 2) for n in start):
            raise QuestionBindingError("button_initial_colors_unbound")
        deltas = [(("red", "blue", "green").index(color) - start[i]) % 3 for i, color in enumerate(program["target_colors"])]
        variants = []
        for counts in product(*[(0, 3) if delta == 0 else (delta,) for delta in deltas]):
            option, finals = _Plan(), []
            for side, color, count in zip(("left", "right"), program["target_colors"], counts):
                if count:
                    finals.append(option.add("press", "button", "target_orientation", selector={"kind": "button", "position": side}, parameters={"count": count, "target_color": color, "full_release_each_cycle": True}))
            option.add("wait", "buttons", "target_orientation", parameters={"released": True, "untouched": True, "duration_s": 0.5}, after=finals)
            variant = option.finish()
            identity = "instruction_program_cycles_" + "_".join(map(str, counts))
            variant["canonical_plan"]["variants"][0]["id"] = variant["variants"][0]["id"] = identity
            variants.append(variant)
        result = variants[0]
        for variant in variants[1:]:
            result["canonical_plan"]["variants"].extend(variant["canonical_plan"]["variants"])
            result["variants"].extend(variant["variants"])
        return result
    else:
        return None
    return p.finish()


def _source_reference(case, template, program):
    task, name = case["task_name"], template["reference_builder"]
    if template["dimension"] == "A":
        return None
    if template["dimension"] == "C":
        return _special_plan(case, program)
    if task == "pack_mixed_objects_into_box_v1":
        return {"value": program["object_order"] if name == "packing_order" else "box"}
    if task == "match_and_pick_from_conveyor":
        return {"value": "matching_first_object", "aliases": {"matching_first_object": ["the object matching the first object"]}}
    if task == "set_button_colors":
        return {"value": program["target_colors"] if name == "target_colors" else "yes"}
    fixed = {
        "clutter_destination": "mouse_mat", "closure_precondition": "no",
        "other_objects_move": "no", "contact_part": "mallet_head",
        "release_signal": "color_change", "hold_duration": 1,
        "pour_allowed": "no", "target_relation": "mirror_images",
        "placement_order": "yes", "placement_region": "midpoint_between_references",
        "inside_bowl": "no",
    }
    if task in NEW7 and name in fixed:
        accepted = {
            "placement_region": ["midpoint_between_references", "middle_between_references", "midpoint", "middle"],
            "target_relation": ["mirror_images", "mirror_image", "reflection"],
            "clutter_destination": ["mouse_mat", "mouse_pad", "mousemat", "mousepad"],
            "release_signal": ["color_change", "button_changes_color", "color_cue"],
        }
        reference = {"value": fixed[name]}
        if name in accepted:
            reference["accepted_values"] = accepted[name]
        return reference
    if task == "find_category_outlier" and name == "outlier_target":
        # Metadata can nominate a source reference but does not prove the
        # category is actually visible; qualification still requires reset.
        objects, state = _objects(case), _state(case)
        target = state.get("target")
        if target not in objects:
            raise QuestionBindingError("outlier_target_unbound")
        category = _category(objects[target])
        categories = [_category(o) for o in objects.values() if o.get("role") in {"outlier", "majority"}]
        if len(categories) != 3 or categories.count(category) != 1 or len(set(categories)) != 2:
            raise QuestionBindingError("outlier_category_not_unique")
        return {"value": category}
    rules = json.loads((Path(__file__).parents[1] / "data/initial_task_rules.v2.json").read_text())
    rule = rules["questions"].get(template.get("legacy_question_id", ""), {})
    if rule.get("builder") == "fixed_facts":
        return _facts([(r["slot"], r["subject"], r["value"]) for r in rule["facts"]])
    if rule.get("builder") == "fixed_value":
        return {"value": copy.deepcopy(rule["value"])}
    return None


def _arrange_plan(scene, dependencies, instruction):
    """Legacy arrange recipe, with the final arm reset optional.

    The robodojo17 wording ended with "then reset the robot arm", so the legacy
    recipe ends with a reset step. The finalized ID instruction does not ask
    for it, so a plan with or without that final reset is complete. All other
    steps stay exactly the legacy recipe.
    """
    from ..initial_plan_rules import compile_initial_plan

    plan = compile_initial_plan(scene, dependencies)
    if re.search(r"\b(reset|home)\b", instruction, re.I):
        return plan
    canonical = plan["canonical_plan"]
    if len(canonical["variants"]) != 1:
        raise QuestionBindingError("arrange_legacy_plan_variants_unexpected")
    with_reset = canonical["variants"][0]
    resets = [n["id"] for n in with_reset["nodes"]
              if (n["action"], n["goal"]) == ("reset", "arm_home")]
    if len(resets) != 1 or any(edge[0] in resets for edge in with_reset["edges"]):
        raise QuestionBindingError("arrange_legacy_plan_final_reset_missing")
    without_reset = {
        "id": "without_final_arm_reset",
        "nodes": [copy.deepcopy(n) for n in with_reset["nodes"] if n["id"] not in resets],
        "edges": [copy.deepcopy(e) for e in with_reset["edges"] if e[1] not in resets],
    }
    canonical["variants"] = [without_reset, dict(with_reset, id="with_final_arm_reset")]
    plan["variants"] = [
        {"id": v["id"], "edges": copy.deepcopy(v["edges"]),
         "nodes": [{"id": n["id"], "text_en": f"{n['action']} {n['object']} to {n['goal']}",
                    "critical_fact_ids": []} for n in v["nodes"]]}
        for v in canonical["variants"]
    ]
    return plan


def compile_measured_reference(case_record, scene, question_id):
    """Automatically compile a question from a certified measured SceneFacts API.

    The scene-owner adapter creates ``scene`` from the *actual* initial reset,
    with ``id24_binding`` recording its case/image/source proof.  This function
    does not instantiate legacy SceneFacts (which only admits old source SHAs),
    waive visibility checks, or manufacture a measurement from expert data.
    The returned dependencies must still pass the normal visual qualifier.
    """
    from ..initial_scene import SceneFactMissing
    from ..initial_task_rules import Dependencies, _dynamic_b
    from ..initial_plan_rules import Plan, compile_initial_plan, targets
    from ..initial_perception import (
        _answer, _count, _coordinates, _trait_answer,
        compile_perception_reference, prepare_runtime_perception_question,
    )

    case = copy.deepcopy(case_record)
    bank = load_question_bank()
    task = case["task_name"]
    template = next((q for q in bank["tasks"][task]["questions"] if q["question_id"] == question_id), None)
    if template is None:
        raise QuestionBindingError("unknown_id24_question")
    binding = getattr(scene, "id24_binding", {})
    images = binding.get("image_sha256")
    if (binding.get("case_contract_sha256") != case_digest(case)
        or binding.get("native_step_id") != 0
        or not isinstance(images, list) or not images
        or not all(isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v) for v in images)
        or binding.get("source_task_sha256") != case.get("runtime", {}).get("task_source", {}).get("sha256")
        or getattr(scene, "instruction", None) != _instruction(case)):
        raise QuestionBindingError("measured_scene_not_bound_to_id24_case")
    program = case_program(case)
    source_reference = _source_reference(case, template, program)
    dependencies = Dependencies()
    name = template["reference_builder"]
    if template["dimension"] == "A" and task in NEW7:
        state = _state(case)
        roles = state.get("objects", {})
        labels = [label for label in roles if label in scene.objects]
        if set(roles) - set(labels) - {"water"}:
            raise SceneFactMissing("new7_initial_object_missing")
        if task == "mirror_pair_layout" and name == "movable_count":
            # Public A asks for short wooden boards, not the private movable
            # role. Both the reference and loose short board belong here.
            if not callable(getattr(scene, "mirror_axis_geometry", None)):
                raise SceneFactMissing("mirror_short_board_visual_binding_required")
            geometry = scene.mirror_axis_geometry()
            short_boards = [label for label in labels
                            if roles[label].get("asset") == "Rigid/block/00001"]
            answer = _count(scene, short_boards, visible=True)
            answer["measurement_proof"] = {
                "schema": "agentbench.id24.mirror-short-board-inventory.v1",
                "source_asset": "Rigid/block/00001",
                "counted_object_labels": short_boards,
                "geometry": geometry,
            }
            return answer
        if name in {"keyboard_object_count", "button_count"}:
            labels = ([x for x in labels if roles[x].get("role") == "obstacle"] if name == "keyboard_object_count" else
                      [x for x in labels if roles[x].get("role") == "button"])
            return _count(scene, labels, visible=True)
        if name in {"candidate_categories", "reference_categories"}:
            labels = ([x for x in labels if roles[x].get("role") in {"majority", "outlier"}] if name == "candidate_categories" else
                      [x for x in labels if roles[x].get("role") == "reference"])
            visible = scene.visible_labels(labels, view="any")
            if set(visible) != set(labels):
                raise SceneFactMissing("new7_requested_inventory_not_visible", labels=labels)
            return _answer({"value": [scene.trait(label, "kind") for label in labels]}, labels, semantic=[(label, "kind") for label in labels])
        if name == "initial_colors":
            labels = scene.head_order(["left_button", "right_button"])
            return _answer({"value": [scene.trait(x, "color") for x in labels]}, labels, semantic=[(label, "color") for label in labels])
        if name == "mat_side":
            return _answer({"value": scene.relative("mat", "laptop")}, ["mat", "laptop"])
        select = {
            "outlier_category": state.get("target"), "pressing_tool": "mallet",
            "button_color": "button", "carrier_type": "cup",
            "initial_orientation": "cup", "mirror_axis": "axis",
            "movable_category": "figurine",
        }
        label = select.get(name)
        if not label:
            raise SceneFactMissing("new7_perception_recipe_missing")
        if name == "outlier_category":
            candidates = [x for x in labels if roles[x].get("role") in {"majority", "outlier"}]
            if set(scene.visible_labels(candidates, view="any")) != set(candidates):
                raise SceneFactMissing("outlier_comparison_objects_not_visible", labels=candidates)
        if name == "initial_orientation":
            return _answer({"value": scene.upright(label)}, [label])
        if name == "mirror_axis":
            if not callable(getattr(scene, "mirror_axis_geometry", None)):
                raise SceneFactMissing("mirror_axis_long_board_visual_binding_required", labels=[label])
            proof = scene.mirror_axis_geometry()
            answer = _answer({"value": "long_board", "aliases": {"long_board": [
                "long board", "long wooden board", "long wood board"]}}, [label])
            answer["measurement_proof"] = proof
            return answer
        trait = "color" if name == "button_color" else "kind"
        answer = _trait_answer(scene, label, trait)
        if name == "carrier_type" and answer["reference"]["value"] == "mug":
            # This specific carrier is a handled drinking cup. Do not make cup
            # and mug globally interchangeable for unrelated category tasks.
            answer["reference"]["aliases"] = {"mug": ["cup", "handled cup", "cup with a handle"]}
        return answer
    if template["dimension"] == "A" and task == "match_and_pick_from_conveyor":
        # Bind the entire current stream before deciding which actors are
        # visible. An absent inventory is engineering pending, never count 0.
        if not callable(getattr(scene, "conveyor_candidate_inventory", None)):
            raise SceneFactMissing("current_conveyor_candidate_inventory_missing")
        labels, proof = scene.conveyor_candidate_inventory()
        answer = _count(scene, labels, visible=True, view="cam_head")
        answer["measurement_proof"] = proof
        return answer
    # A lightweight view selects an audited pure recipe without rewriting
    # source proof.  ID24 remains the public/source identity of the result.
    legacy = copy.copy(scene)
    legacy.task_name = bank["tasks"][task]["semantic_task_name"]
    if template["dimension"] == "A":
        if task == "hang_mugs" and name == "mug_relative_position":
            from ..initial_perception import _relation, render_mug_relation
            pair, proof = scene.mug_color_pair()
            subject, target = pair
            result = _relation(scene, subject[0], target[0])
            result["requirements"]["semantic"] = [{"label": label, "trait": "color", "view": "cam_head"} for label, _ in pair]
            result["public_runtime_fields"] = render_mug_relation(subject[1], target[1])
            result["measurement_proof"] = proof
            return result
        if task == "pack_mixed_objects_into_box_v1" and name == "box_center":
            return _coordinates(legacy)
        if task == "play_stacking_toy" and name in {"piece_relative_position", "circular_piece_center"}:
            # ID2-ID5 contain several circular pieces. The same public selector
            # applies to every case; only the current head view selects its
            # referent. Hidden pieces never silently become the requested one.
            labels = scene.labels(category="stackingblocks")
            visible = scene.visible_labels(labels, view="cam_head")
            circular = [label for label in visible if scene.trait(label, "shape") == "circular"]
            if not circular:
                raise SceneFactMissing("no_visible_circular_toy_piece", labels=labels)
            target = scene.head_order(circular)[0]
            if name == "piece_relative_position":
                reference = {"value": scene.relative(target, "stack_base", axis="y")}
                required = list(dict.fromkeys([*visible, "stack_base"]))
            else:
                reference = {
                    "objects": [{"id": target, "selector": {"kind": "toy_piece", "category": "circular", "position": "leftmost"}, "aliases": [], "center_m": scene.center(target)}],
                    "exempt_objects": [], "frame": "environment_origin", "tolerance_m": 0.02,
                    "center_definition": "verified_asset_bbox_midpoint_at_actual_reset_pose",
                }
                required = visible
            result = _answer(reference, required, view="cam_head", semantic=[(label, "shape") for label in visible])
            result["requirements"]["visibility_inventory"] = [{"label": label, "view": "cam_head"} for label in labels]
            return result
        item = {"question_id": template["legacy_question_id"], "task_name": legacy.task_name, "dimension": "A", "input_kind": template["input_kind"], "scoring_type": template["scoring_type"], "question_en": template["question_en"]}
        from .question_revision import legacy_recipe_contract
        item, wording_bridge = legacy_recipe_contract(item, public_question_id=template["question_id"])
        if item["question_id"] == "hang_mugs.revised.mug_relative_position":
            from ..initial_perception import MUG_RELATION_TEMPLATE_ID
            item.update(template_id=MUG_RELATION_TEMPLATE_ID, template_parameters={"axis": "horizontal", "subject": "the purple mug", "reference": "the mustard-yellow mug"})
        public = copy.deepcopy(item)
        item, public = prepare_runtime_perception_question(legacy, item, public)
        result = compile_perception_reference(legacy, item, public)
        if wording_bridge is not None:
            result.setdefault("measurement_proof", {})["question_wording_bridge"] = wording_bridge
        if task == "arrange_largest_number" and name == "visible_head_left_to_right":
            # This asks for the complete sequence in the head image. A known
            # unreadable block cannot silently disappear from that sequence.
            # The separate visible-values/coordinates recipes may exempt it.
            labels = scene.visible_labels(scene.labels(category="number"), view="cam_head")
            for label in labels:
                required = {"label": label, "view": "cam_head"}
                if required not in result["requirements"].setdefault("readable", []):
                    result["requirements"]["readable"].append(required)
        if item["question_id"] == "hang_mugs.revised.mug_relative_position":
            result["public_runtime_fields"] = {k: public[k] for k in ("question_en", "template_id", "template_parameters")}
        return result
    if template["dimension"] == "C":
        if task == "mirror_pair_layout":
            missing = [label for label, row in _objects(case).items()
                       if row.get("role") == "movable" and label not in scene.objects]
            if missing:
                # A missing engineering actor has no visual capability to
                # classify. Keep truth pending instead of inventing absence.
                raise SceneFactMissing("mirror_plan_current_actor_missing:" + ",".join(missing))
        if task == "set_button_colors":
            observed_colors = [scene.trait(label, "color") for label in ("left_button", "right_button")]
            expected_colors = [("red", "blue", "green")[i] for i in _state(case)["start_colors"]]
            if observed_colors != expected_colors:
                raise SceneFactMissing("button_reset_colors_differ_from_frozen_initial_state")
            dependencies.use(["left_button", "right_button"], view="cam_head", traits=["color"])
        if task == "play_stacking_toy":
            p = Plan(legacy, dependencies)
            labels = targets(legacy, "stack_base")
            selectors = dict(zip(labels, p.bind(labels, "toy_piece")))
            before = [p.add("select", "toy_piece", "all_movable_pieces")]
            all_places = []
            for group in program["groups"]:
                members = [x for x in labels if scene.trait(x, "shape") == group["shape"]]
                if len(members) != group["count"]:
                    raise SceneFactMissing("current_toy_group_does_not_match_program", labels=labels)
                current = []
                for label in members:
                    align = p.add("align", "toy_piece", "piece_opening_to_peg", object=selectors[label], parameters={"target": {"kind": "compatible_peg"}}, mandatory=["target"], instance=label, after=before)
                    current.append(p.add("place", "toy_piece", "peg_engaged", object=selectors[label], parameters={"target": {"kind": "compatible_peg"}}, mandatory=["target"], instance=label, after=[align]))
                all_places.extend(current)
                before = current
            p.reset(all_places)
            source_reference = p.finish()
        elif task == "arrange_largest_number" and source_reference is None:
            source_reference = _arrange_plan(legacy, dependencies, program["instruction"])
        elif source_reference is None:
            source_reference = compile_initial_plan(legacy, dependencies)
    elif source_reference is None:
        if task == "arrange_largest_number" and name == "visible_goal_relative_order":
            # A final maximum-number order depends on every digit, including
            # any currently occluded member. Partial visible order would be
            # a different question. Qualification excludes unreadable cases.
            labels = scene.labels(category="number")
            dependencies.use(labels, view="any", readable=True, traits=["digit"])
            source_reference = {"value": sorted([scene.trait(label, "digit") for label in labels], reverse=True), "exempt_tokens": []}
        elif task == "cover_blocks":
            labels = scene.labels(category="cube")
            ordered = scene.head_order(labels)
            if len(labels) != 3:
                raise SceneFactMissing("cover_current_block_inventory_invalid")
            by_color = {scene.trait(label, "color"): side for label, side in zip(ordered, ("left", "middle", "right"))}
            if set(by_color) != {"red", "green", "blue"}:
                raise SceneFactMissing("cover_current_block_colors_invalid")
            dependencies.use(labels, view="cam_head", traits=["color"])
            source_reference = {"value": [by_color[color] for color in program["uncover_order"]]}
        else:
            rules = json.loads((Path(__file__).parents[1] / "data/initial_task_rules.v2.json").read_text())
            rule = rules["questions"][template["legacy_question_id"]]
            source_reference = _dynamic_b(legacy, rule, dependencies)
    if task == "find_category_outlier" and name == "outlier_target":
        dependencies.use([label for label, obj in _state(case)["objects"].items() if obj.get("role") in {"majority", "outlier"}], view="any", traits=["kind"])
    return {"reference": source_reference, "required_object_labels": sorted(dependencies.labels), "exempt_object_labels": sorted(dependencies.exempt), "requirements": dependencies.output(), "provenance": {"method": "id24_current_reset_and_frozen_instruction", "case_contract_sha256": case_digest(case), "source_task_sha256": binding["source_task_sha256"]}}


def _reset_record(reset_facts, case, binding):
    if reset_facts is None:
        return None
    if not isinstance(reset_facts, dict) or reset_facts.get("schema") != "agentbench.id24.reset-facts.v1":
        raise QuestionBindingError("unsupported_reset_facts")
    if (reset_facts.get("case_id") != case["case_id"] or reset_facts.get("case_contract_sha256") != binding or reset_facts.get("native_step_id") != 0):
        raise QuestionBindingError("reset_case_binding_mismatch")
    digest = lambda v: isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v) is not None
    images = reset_facts.get("image_sha256")
    if not reset_facts.get("episode_id") or not digest(reset_facts.get("reset_sha256")) or not isinstance(images, list) or not images or not all(digest(v) for v in images):
        raise QuestionBindingError("reset_evidence_incomplete")
    return reset_facts


def build_questions(case_record, reset_facts=None):
    """Return a reproducible public bank, private items, and dispatch verdict.

    ``reset_facts`` is produced by the measured reset adapter.  Each entry of
    ``questions`` supplies ``eligibility``, ``evidence_sha256``, and optionally
    a freshly compiled ``reference``.  An empty eligibility is never guessed.
    A source reference is a preparation aid, not an authorized model request.
    """
    case = copy.deepcopy(case_record)
    task = case.get("task_name")
    bank = load_question_bank()
    if task not in bank["tasks"] or not isinstance(case.get("case_id"), str):
        raise QuestionBindingError("case_outside_frozen_id24")
    from .manifest import RELEASES, ManifestError, case_key, release_of
    try:
        release = release_of(case)
        valid_slot = (type(case.get("layout_id")) is int and case["layout_id"] in RELEASES[release]["layout_ids"]
                      and case_key(release, task, case["layout_id"]) == case["case_id"])
    except ManifestError:
        valid_slot = False
    if not valid_slot:
        raise QuestionBindingError("id24_case_index_must_be_zero_to_four")
    instruction_receipt = model_instruction(case)
    instruction = instruction_receipt["text"]
    binding = case_digest(case)
    reset = _reset_record(reset_facts, case, binding)
    program = case_program(case)
    public, items, qualification = [], [], []
    for template in bank["tasks"][task]["questions"]:
        qid = template["question_id"]
        instance = case["case_id"] + "/" + qid
        q = {k: copy.deepcopy(template[k]) for k in ("question_id", "dimension", "input_kind", "question_en")}
        q.update(instance_id=instance, task_name=task, layout_id=case["layout_id"], template_id=qid, template_parameters={})
        ood_tag = ood_vqa.variant(case, qid)
        q["question_en"] = ood_vqa.apply(q["question_en"], ood_tag)
        if q["dimension"] != "A":
            q["public_instruction_en"] = instruction
        q = export_runtime_question(q, template["scoring_type"])
        if template["dimension"] == "C":
            q["response_contract"]["id24_plan_parameters"] = [
                {"name": key, "description": value} for key, value in PLAN_PARAMETERS.items()
            ]
            q["response_contract"]["id24_plan_conventions"] = (
                "Use target_position/target_orientation for explicit placement or orientation constraints; "
                "secure_grasp for holding an object; condition/confirm for a mandatory observable event. "
                "A continuous button hold uses push, then condition/confirm until the cue, then reposition to release. "
                "Remembering a conveyor reference uses observe/matching_candidate with remember. "
                "A press denotes a full press-and-release cycle. Put duration and preservation constraints "
                "in typed parameters. Use order='parallel' and dependencies when placements may occur in either order."
            )
            q["answer_protocol_version"] = "agentbench.id24.structured-plan.v1"
            q["response_contract"]["version"] = q["answer_protocol_version"]
            q["answer_protocol_sha256"] = fingerprint(q["response_contract"])
        source_ref = _source_reference(case, template, program)
        observed = reset.get("questions", {}).get(qid, {}) if reset else {}
        runtime_fields = observed.get("public_runtime_fields")
        if runtime_fields is not None:
            if qid != "hang_mugs.revised.mug_relative_position" or not isinstance(runtime_fields, dict) or set(runtime_fields) != {"question_en", "template_id", "template_parameters"}:
                raise QuestionBindingError("unsupported_runtime_question_parameterization")
            from ..initial_perception import runtime_mug_relation_public
            updated = q | copy.deepcopy(runtime_fields)
            if not runtime_mug_relation_public(updated):
                raise QuestionBindingError("invalid_runtime_mug_question")
            q = updated
        reference = copy.deepcopy(observed.get("reference", source_ref))
        status, reason = "pending", "actual_reset_and_visual_qualification_required"
        evidence = observed.get("evidence_sha256")
        verdict = observed.get("eligibility", {})
        if reset and verdict.get("status") in {"eligible", "ineligible"} and isinstance(evidence, str) and re.fullmatch(r"[0-9a-f]{64}", evidence):
            status, reason = verdict["status"], verdict.get("reason", "verified_current_reset")
        if status == "eligible" and reference is None:
            raise QuestionBindingError("eligible_question_without_current_reference:" + qid)
        if template["dimension"] == "A" and status == "eligible" and "reference" not in observed:
            raise QuestionBindingError("perception_requires_measured_reset_reference:" + qid)
        item = {"instance_id": instance, "task_name": task, "layout_id": case["layout_id"], "question_id": qid, "dimension": template["dimension"], "aggregation_group": template["aggregation_group"], "scoring_type": template["scoring_type"], "truth_mode": "runtime", "truth_status": "verified" if status == "eligible" else "source_bound_unqualified" if reference is not None else "unknown", "reference": reference or {}, "eligibility": {"status": status, "reason": reason}, "required_object_labels": [], "exempt_object_labels": [], "requirements": {"current_reset": True}, "source_reference_status": "available" if source_ref is not None else "runtime_compiler_required", "provenance": {"case_contract_sha256": binding, "question_bank_sha256": hashlib.sha256(BANK_PATH.read_bytes()).hexdigest(), "instruction_sha256": hashlib.sha256(instruction.encode()).hexdigest(), "reset_sha256": reset.get("reset_sha256") if reset else None, "question_evidence_sha256": evidence}}
        if ood_tag is not None:
            item["ood24_vqa"] = ood_tag
        from .word_equivalence import bind_item
        item = bind_item(item)
        if reference is not None:
            item = compile_item(item)
        item["provenance"]["instruction_normalization_policy_sha256"] = instruction_receipt["policy_sha256"]
        item["provenance"]["original_instruction_sha256"] = instruction_receipt["original_instruction_sha256"]
        if task in NEW7 and template["dimension"] == "C":
            from .plan_equivalence import receipt
            item["id24_plan_policy"] = receipt(binding)
        public.append(q)
        items.append(item)
        qualification.append({"question_id": qid, "status": status, "reason": reason})
    return {"schema": "agentbench.id24.compiled-questions.v1", "case_id": case["case_id"], "case_contract_sha256": binding, "public_questions": public, "private_items": items, "qualification": qualification, "dispatch_ready": all(x["status"] in {"eligible", "ineligible"} for x in qualification), "private_instruction_receipt": instruction_receipt, "private_case_program": program, "process_contract": {"policy": bank["tasks"][task]["process_vqa"], "program_sha256": fingerprint(program), "historical_completion_gold_requires_live_native_events": True, "new_subtasks_invented": False}, "scorer_revision": bank["scorer"]}
