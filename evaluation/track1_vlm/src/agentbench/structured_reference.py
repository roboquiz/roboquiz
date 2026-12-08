"""Evaluator-only compilation of frozen references into typed comparison data.

The original reference is retained for runtime geometry and qualification. No
value from this module may be copied into a model observation.
"""

from __future__ import annotations
import copy
from .storage import fingerprint
from .structured_protocol import (
    VERSION,
    RUNTIME_VERSION,
    ACTIONS_V2,
    GOALS_V2,
    SELECTOR_KEYS,
)

SEMANTIC = {"object_fact_units", "binding_units", "structured_semantic_units"}


def canon(value):
    if isinstance(value, dict):
        return {k: canon(v) for k, v in value.items()}
    if isinstance(value, list):
        return [canon(v) for v in value]
    if isinstance(value, str):
        result = value.strip().lower().replace("_", " ")
        aliases = {
            "standing upright": "upright",
            "lying on its side": "sideways",
            "lying on side": "sideways",
            "opening or interior": "opening_or_interior",
            "below": "below",
            "under": "below",
            "underneath": "below",
            "gray": "gray",
            "grey": "gray",
            "action camera": "action_camera",
            "toy car": "toy_car",
            "tape measure": "tape_measure",
            "wooden toy": "wooden_toy",
            "star shaped": "star-shaped",
            "circle": "circular",
            "round": "circular",
        }
        return aliases.get(result, result)
    return value


def _units(item):
    task, name = item["task_name"], item["question_id"].split(".revised.", 1)[1]
    r, out = item["reference"], []

    def add(slot, subject, value):
        out.append({"slot": slot, "subject": subject, "value": value})

    us = r["required_units"]
    if us and all("canonical_fact" in u for u in us):
        facts = [copy.deepcopy(u["canonical_fact"]) for u in us]
        if any(
            not isinstance(f, dict) or set(f) != {"slot", "subject", "value"}
            for f in facts
        ):
            raise ValueError("Invalid typed semantic qualification")
        return facts
    if task == "build_tower":
        if name == "construction_targets":
            add("material", "building_blocks", True)
            add("material", "wooden_boards", True)
        else:
            add("support_relation", "support_blocks", "below")
    elif task == "classify_objects_by_language":
        for u in us:
            add("category_target", u["category"], u["reference_answer"])
    elif task == "fold_clothes":
        add("operation", "garment", "fold")
        add("result", "garment", "neat_compact")
    elif task == "hang_mugs":
        add("destination", "all_mugs", "hanging_on_mug_rack")
    elif task == "imitate_sorting_sequence":
        for u in us:
            add(
                "correspondence",
                u["reference_answer"]["demonstration_object"],
                u["reference_answer"]["matching_execution_object"],
            )
    elif task == "insert_key":
        add("insertion_target", "key", "brown_base_slot")
    elif task == "insert_tubes":
        if name == "tube_initial_state":
            for i, u in enumerate(us, 1):
                add(
                    "initial_state",
                    {"kind": "tube", "head_index": i},
                    "on_table_not_inserted",
                )
        else:
            add("insertion_end", "tube", "compatible_rack_opening")
            add("insertion_axis", "tube", "aligned_with_opening")
    elif task == "make_toast":
        add("selection_rule", "bread_slices", "any_two_distinct")
        add("selected_quantity", "toaster", 2)
    elif task == "pick_from_conveyor_by_image":
        add("selection_criterion", "arriving_candidate", "visual_reference_match")
        add("destination", "selected_candidate", "inside_basket")
    elif task == "play_stacking_toy":
        add("scope", "toy_pieces", "all_movable")
        add("support_target", "toy_pieces", "compatible_peg")
    elif task == "play_tic_tac_toe":
        v = us[0]["reference_answer"]
        add("count", "ring_shaped", v["ring_shaped"])
        add("count", "cross_shaped", v["cross_shaped"])
    elif task == "plug_in_charger":
        if name == "insertion_relation":
            add("destination", "charger", "compatible_power_strip_socket")
            add("engagement", "charger_prongs", "socket_holes")
        else:
            add("held_part", "charger", "body")
            add("free_part", "charger", "prongs")
    elif task == "pour_by_language":
        if name == "bottle_pose":
            for i, u in enumerate(us, 1):
                add(
                    "pose",
                    {"kind": "bottle", "head_index": i},
                    canon(u["reference_answer"]),
                )
        elif name == "bottle_bowl_binding":
            for v in us[0]["reference_answer"]:
                add(
                    "category_target",
                    {
                        "kind": "bottle",
                        "color": v["bottle_color"],
                        "position": v["bottle_position"],
                    },
                    {
                        "kind": "bowl",
                        "color": v["bowl_color"],
                        "position": v["bowl_position"],
                    },
                )
        else:
            for i, u in enumerate(us, 1):
                add(
                    "outflow_target",
                    {"kind": "bowl", "head_index": i},
                    canon(u["reference_answer"]),
                )
    elif task == "pour_liquid_into_cup":
        if name == "source_receiver_binding":
            v = us[0]["reference_answer"]
            add("source", "liquid_transfer", v["source"])
            add("receiver", "liquid_transfer", v["receiver"])
        else:
            add("outflow_target", "bottle", "cup_opening_or_interior")
            add("if_miss", "stream", "correct_outlet_alignment")
    elif task == "press_by_number":
        if name == "card_values":
            vals = us[0]["reference_answer"]
            add("card_value", "left_card", vals[0])
            add("card_value", "right_card", vals[1])
        else:
            v = us[0]["reference_answer"]
            add("press_count", "left_red_button", v["left_red_button_presses"])
            add("press_count", "right_red_button", v["right_red_button_presses"])
            add("confirm_after", "blue_button", "both_red_counts_complete")
    elif task == "push_T":
        if name == "initial_relation":
            v = us[0]["reference_answer"]
            add("relative_position", "T_block_to_pad", v["block_relative_to_pad"])
            add("outlines_coincide", "T_block_and_pad", v["outlines_coincide"])
        else:
            add("position_goal", "T_block", "match_pad")
            add("orientation_goal", "T_block", "match_pad_outline")
            add("movement_method", "T_block", "push_on_table")
    elif task == "put_bottles_into_dustbin":
        if name == "bottle_pose":
            v = us[0]["reference_answer"]
            add("pose", "green_bottle", canon(v["green_bottle"]))
            add("pose", "white_bottle", canon(v["white_bottle"]))
        elif name == "objects_and_destination":
            labels = {
                "bottle0": "pink_bottle",
                "bottle1": "white_bottle",
                "bottle2": "green_bottle",
                "bottle3": "cola_bottle",
            }
            for u in us:
                add("destination", labels[u["object_label"]], "inside_left_dustbin")
        else:
            add("handover_purpose", "bottles", "transport_or_destination_reach")
            add("handover_condition", "bottles", "when_needed")
    elif task == "sort_nesting_dolls_by_size":
        v = us[0]["reference_answer"]
        add("smallest", "dolls", v["smallest_initial_index"])
        add("largest", "dolls", v["largest_initial_index"])
    elif task == "stack_bowls":
        add("stack_alignment", "bowls", "above_and_aligned")
        add("stack_structure", "bowls", "one_stable_stack")
    elif task == "store_tools_in_toolbox":
        if name == "tool_positions":
            v = us[0]["reference_answer"]
            add("relative_position", "hammer", v["hammer"])
            add("relative_position", "pliers", v["pliers"])
        elif name == "tool_slot_binding":
            add("slot_rule", "tools", "matching_shape")
            add("slot_alignment", "tools", "orientation_matches_recess")
        else:
            add("reset_after", "robot_arm", "all_tools_correctly_seated")
    elif task == "sweep_blocks":
        if name == "collection_and_contact":
            add("destination", "all_blocks", "inside_dustpan")
            add("contact_part", "broom", "bristles")
        else:
            add("pick_before_handover", "broom", True)
            add("handover_receiver", "broom", "right_hand")
            add("handover_before_sweep", "broom", True)
    else:
        raise ValueError("No semantic compiler for " + item["question_id"])
    if len(out) != len(us):
        raise ValueError("Semantic unit count changed")
    return out


def _facts(ref):
    return {f["id"]: f.get("value") for f in ref.get("grounded_facts", [])}


def _plan(item):
    """Explicit task-to-semantic mapping; never interprets candidate prose."""
    task, r = item["task_name"], item["reference"]
    if "canonical_plan" in r:
        return _canonical_plan(r)
    f = _facts(r)
    inventory = {}

    def obj(identity, kind, aliases=(), **props):
        entry = inventory.setdefault(
            identity,
            {
                "id": identity,
                "kind": kind,
                "aliases": list(aliases),
                "selector": {"kind": kind, **props},
            },
        )
        return entry["selector"]

    for v in r["variants"]:
        for n in v["nodes"]:
            identity = n.get("object")
            if identity in (
                "global_role",
                "foreground_corresponding_objects",
            ) or identity.startswith("turn"):
                continue
            aliases = n.get("object_aliases", [])
            if task == "arrange_largest_number":
                obj(
                    identity,
                    "digit_block",
                    aliases,
                    digit=f["digit_by_private_label"][identity],
                )
            elif task == "classify_objects_by_language":
                obj(
                    identity, "task_object", aliases, category=f["category:" + identity]
                )
            elif task == "fold_clothes":
                obj(identity, "garment", aliases, part=identity)
            elif task == "hang_mugs":
                obj(identity, "mug", aliases, color=f["mug_colors:" + identity])
            elif task == "imitate_sorting_sequence":
                i = f["foreground_labels"].index(identity)
                obj(
                    identity,
                    "task_object",
                    aliases,
                    category=f["foreground_categories"][i],
                    group="foreground",
                )
            elif task == "insert_tubes":
                obj(
                    identity,
                    "tube",
                    aliases,
                    head_index=(
                        f.get("tube_labels", []).index(identity) + 1
                        if identity in f.get("tube_labels", [])
                        else int(identity[-1]) + 1
                    ),
                )
            elif task == "pack_objects_into_box":
                obj(
                    identity,
                    "task_object",
                    aliases,
                    category=identity.replace("_", " "),
                )
            elif task == "play_stacking_toy":
                obj(identity, "toy_piece", aliases)
            elif task == "pour_by_language":
                obj(
                    identity,
                    "bottle",
                    aliases,
                    color=identity.split("_")[0],
                )
            elif task == "put_bottles_into_dustbin":
                obj(identity, "bottle", aliases, color=f["colors:" + identity])
            elif task == "sort_nesting_dolls_by_size":
                obj(
                    identity,
                    "doll",
                    aliases,
                    head_index=f["initial_left_to_right_labels"].index(identity) + 1,
                )
            elif task == "stack_bowls":
                obj(
                    identity,
                    "bowl",
                    aliases,
                    head_index=f["initial_left_to_right_labels"].index(identity) + 1,
                )
            elif task == "sweep_blocks":
                obj(identity, "block", aliases)
    variants = []
    for v in r["variants"]:
        nodes = []
        for n in v["nodes"]:
            identity, nid = n["object"], n["id"]
            o = (
                copy.deepcopy(inventory[identity]["selector"])
                if identity in inventory
                else {"kind": "task"}
            )
            action = goal = None
            params = {}
            if task == "arrange_largest_number":
                action, goal = (
                    ("sort", "descending_digit_order")
                    if nid == "rank"
                    else ("place", "pads_in_descending_order")
                )
            elif task == "build_tower":
                action, goal = (
                    ("place", "stable_supports")
                    if nid == "base"
                    else ("place", "supported_tower")
                )
            elif task == "classify_objects_by_language":
                if nid == "reset":
                    action, goal = "reset", "arm_home"
                else:
                    action, goal = "place", "inside_basket"
                    params = {
                        "target": {
                            "kind": "basket",
                            "color": f["target_color:" + identity],
                            "position": f["destination:" + identity],
                        }
                    }
            elif task == "cover_blocks":
                action, goal = (
                    ("cover", "cover_block")
                    if nid.startswith("cover_")
                    else ("uncover", "uncover_block")
                )
                o = (
                    {"kind": "block", "position": nid.split("_")[1]}
                    if action == "cover"
                    else {"kind": "block", "color": nid.split("_")[1]}
                )
            elif task == "fold_clothes":
                action, goal = "fold", (
                    "fold_sleeve" if nid.startswith("sleeves:") else "compact_garment"
                )
                o = o if nid.startswith("sleeves:") else {"kind": "garment"}
            elif task == "hang_mugs":
                action, goal = "hang", "hang_by_handle"
                params = {
                    "target": {"kind": "rack_hook", "free": True},
                    "part": "handle_opening",
                }
            elif task == "imitate_sorting_sequence":
                action, goal = (
                    ("observe", "remember_demonstration_order")
                    if nid == "observe"
                    else (
                        ("match", "matching_foreground_counterpart")
                        if nid.startswith("correspond:")
                        else (
                            ("place", "inside_near_basket_in_observed_order")
                            if nid.startswith("repeat:")
                            else ("sort", "preserve_observed_order")
                        )
                    )
                )
            elif task == "insert_key":
                action, goal = {
                    "pick": ("pick", "hold_key"),
                    "handover": ("handover", "other_hand"),
                    "insert": ("insert", "key_slot"),
                    "turn": ("turn", "turn_while_inserted"),
                }[nid]
                o = {"kind": "key"}
            elif task == "insert_tubes":
                action, goal = "insert", "free_compatible_rack_opening"
            elif task == "make_toast":
                action, goal = (
                    ("select", "two_distinct_bread_slices")
                    if nid == "select_two"
                    else (
                        ("press", "toaster_lever_down")
                        if nid == "press_lever"
                        else ("place", "toaster_slot")
                    )
                )
                o = (
                    {"kind": "bread_slice", "head_index": 1 if nid == "insert_a" else 2}
                    if nid.startswith("insert_")
                    else (
                        {"kind": "bread_slices"}
                        if nid == "select_two"
                        else {"kind": "toaster_lever"}
                    )
                )
            elif task == "pack_objects_into_box":
                action, goal = (
                    ("place", "inside_box")
                    if nid.startswith("inside_box:")
                    else ("orient", "front_faces_left")
                )
            elif task == "pick_from_conveyor_by_image":
                action, goal = {
                    "reference_match": ("match", "reference_image_match"),
                    "observe_arrival": ("observe", "candidate_arrival"),
                    "reach_gate": ("condition", "reachable_candidate"),
                    "pick_match": ("pick", "matching_candidate"),
                    "basket_place": ("place", "inside_basket"),
                }[nid]
                o = {"kind": "arriving_candidate"}
            elif task == "play_stacking_toy":
                action, goal = (
                    ("select", "all_movable_pieces")
                    if nid == "all_scope"
                    else (
                        ("match", "compatible_peg")
                        if nid.startswith("compatible:")
                        else (
                            ("align", "piece_opening_to_peg")
                            if nid.startswith("opening_align:")
                            else ("place", "peg_engaged")
                        )
                    )
                )
                if nid == "all_scope":
                    o = {"kind": "toy_pieces"}
            elif task == "play_tic_tac_toe":
                action, goal = (
                    ("select", "assigned_own_pieces")
                    if nid == "own_set"
                    else (
                        ("complete", "board_full")
                        if nid == "fill_board"
                        else (
                            ("wait", "opponent_turn")
                            if nid.startswith("opponent_turn:")
                            else ("place", "empty_cell")
                        )
                    )
                )
                o = {"kind": "game"}
            elif task == "plug_in_charger":
                action, goal = {
                    "compatible_socket": ("select", "compatible_socket"),
                    "body_control": ("grasp", "body_with_prongs_free"),
                    "align_prongs": ("align", "prongs_to_socket"),
                    "insert": ("insert", "socket_engaged"),
                }[nid]
                o = {"kind": "charger"}
            elif task == "pour_by_language":
                if nid == "reset":
                    action, goal = "reset", "arm_home"
                else:
                    transfer = identity if identity in inventory else nid
                    source, target = transfer.split("_")
                    action, goal = (
                        ("stop_flow", "flow_stopped")
                        if nid.startswith("stop_transfer:")
                        else ("pour", "liquid_into_receiver")
                    )
                    o = {"kind": "bottle", "color": source}
                    params = {"target": {"kind": "bowl", "color": target}}
            elif task == "pour_liquid_into_cup":
                action, goal = {
                    "control_bottle": ("grasp", "hold_bottle"),
                    "cup_align": ("align", "piece_opening_to_peg"),
                    "transfer": ("pour", "liquid_into_receiver"),
                    "stop_flow": ("stop_flow", "flow_stopped"),
                }[nid]
                o = {"kind": "bottle"}
                params = {"target": {"kind": "cup"}}
                if nid == "cup_align":
                    goal = "liquid_into_receiver"
            elif task == "press_by_number":
                if nid == "p_confirm":
                    action, goal = "press", "confirm"
                    o = {"kind": "button", "color": "blue"}
                else:
                    side = nid.split("_")[1]
                    action, goal = "press", "card_count"
                    o = {"kind": "button", "position": side, "color": "red"}
                    params = {"count": f["press_count:" + side]}
            elif task == "push_T":
                action, goal = {
                    "t_push": ("push", "slide_on_table"),
                    "t_position": ("align", "target_position"),
                    "t_orientation": ("align", "target_orientation"),
                }[nid]
                o = {"kind": "T_block"}
                params = {"target": {"kind": "T_pad"}}
            elif task == "put_bottles_into_dustbin":
                action, goal = (
                    ("pick", "hold_bottle")
                    if nid.startswith("b_pick:")
                    else ("place", "inside_dustbin")
                )
            elif task == "solve_equation":
                action, goal = {
                    "e_solve": ("sort", "solve_initial_equation"),
                    "e_select": ("select", "valid_missing_symbol"),
                    "e_place": ("place", "empty_equation_pad"),
                    "e_reset": ("reset", "arm_home"),
                }[nid]
                if nid in ("e_select", "e_place"):
                    params = {"symbol": f["accepted_symbols"][0]}
                if nid == "e_place":
                    params["pad_index"] = f["empty_position_one_based"]
            elif task == "sort_nesting_dolls_by_size":
                action, goal = (
                    ("sort", "physical_size_ascending")
                    if nid == "d_size"
                    else (
                        ("sort", "ascending_size_left_to_right")
                        if nid == "d_order"
                        else ("reposition", "single_row")
                    )
                )
            elif task == "stack_bowls":
                action, goal = (
                    ("establish_base", "supported_base_bowl")
                    if nid.startswith("w_base:")
                    else ("place", "one_aligned_stable_stack")
                )
            elif task == "store_tools_in_toolbox":
                if nid == "u_reset":
                    action, goal = "reset", "arm_home"
                else:
                    action, goal = "place", "matching_oriented_tool_recess"
                    o = {
                        "kind": "tool",
                        "category": {
                            "u_hammer": "hammer",
                            "u_pliers": "pliers",
                            "u_wrench": "wrench",
                            "u_tape": "tape_measure",
                        }[nid],
                    }
            elif task == "sweep_blocks":
                action, goal = (
                    ("pick", "hold_broom")
                    if nid == "s_pick"
                    else (
                        ("handover", "right_hand")
                        if nid == "s_handover"
                        else ("sweep", "bristle_sweep_into_dustpan")
                    )
                )
                if nid in ("s_pick", "s_handover"):
                    o = {"kind": "broom"}
            else:
                raise ValueError("No plan compiler for " + task)
            target_by_goal = {
                "pads_in_descending_order": {"kind": "pad"},
                "key_slot": {"kind": "slot", "name": "brown_base_slot"},
                "free_compatible_rack_opening": {"kind": "rack_opening", "free": True},
                "toaster_slot": {"kind": "toaster_slot"},
                "inside_box": {"kind": "box"},
                "inside_dustbin": {"kind": "dustbin"},
                "inside_basket": {"kind": "basket"},
                "matching_oriented_tool_recess": {"kind": "matching_toolbox_recess"},
                "bristle_sweep_into_dustpan": {"kind": "dustpan"},
                "compatible_socket": {"kind": "power_strip_socket"},
                "socket_engaged": {"kind": "power_strip_socket"},
            }
            if goal == "descending_digit_order":
                params.update(key="digit_value", direction="descending")
            if goal in ("physical_size_ascending", "ascending_size_left_to_right"):
                params.update(key="physical_size", direction="ascending")
            if goal in (
                "preserve_observed_order",
                "inside_near_basket_in_observed_order",
            ):
                params.update(sequence_direction="forward")
            if goal == "solve_initial_equation":
                params["equation_tokens"] = f["equation_tokens"]
            if goal in target_by_goal and "target" not in params:
                params["target"] = target_by_goal[goal]
            nodes.append(
                {
                    "id": nid,
                    "action": action,
                    "object": o,
                    "goal": goal,
                    "parameters": params,
                    "instance_id": identity if identity in inventory else None,
                }
            )
        variants.append(
            {"id": v["id"], "nodes": nodes, "edges": copy.deepcopy(v["edges"])}
        )
    return {
        "variants": variants,
        "inventory": list(inventory.values()),
        "domain": (
            {"remaining_game_rounds": len(f.get("available_cells", [])) // 2}
            if task == "play_tic_tac_toe"
            else {}
        ),
    }


POINT_KINDS = {
    "arrange_largest_number": "digit_block",
    "build_tower": "board",
    "classify_objects_by_language": "basket",
    "cover_blocks": "block",
    "hang_mugs": "mug",
    "imitate_sorting_sequence": "phone",
    "insert_key": "key",
    "insert_tubes": "tube",
    "make_toast": "bread_slice",
    "pack_objects_into_box": "box",
    "play_stacking_toy": "toy_piece",
    "play_tic_tac_toe": "board",
    "press_by_number": "number_card",
    "solve_equation": "equation_pad",
    "sort_nesting_dolls_by_size": "doll",
    "stack_bowls": "bowl",
}


def _point_inventory(item):
    out = []
    for obj in item["reference"].get("objects", []) + item["reference"].get(
        "exempt_objects", []
    ):
        identity = obj["id"]
        if "selector" in obj:
            selector = _validate_selector(obj["selector"])
            out.append(
                {
                    "id": identity,
                    "selector": selector,
                    "aliases": copy.deepcopy(obj.get("aliases", [])),
                }
            )
            continue
        task = item["task_name"]
        kind = POINT_KINDS.get(task)
        if task == "plug_in_charger":
            kind = "charger" if identity == "charger" else "power_strip"
        elif task in ("pour_by_language", "pour_liquid_into_cup"):
            kind = (
                "bottle"
                if identity.startswith("bottle")
                else "bowl" if task == "pour_by_language" else "cup"
            )
        elif task == "put_bottles_into_dustbin":
            kind = "bottle"
        elif task == "push_T":
            kind = "T_pad" if identity in ("aim", "target", "mat", "pad") else "T_block"
        elif task == "store_tools_in_toolbox":
            kind = identity
        elif task == "sweep_blocks":
            kind = "broom" if identity == "broom" else "dustpan"
        if not kind:
            raise ValueError("Coordinate kind compiler missing")
        selector = {"kind": kind}
        for a in obj.get("aliases", []):
            if str(a).isdigit():
                selector["digit" if kind == "digit_block" else "head_index"] = int(a)
        out.append(
            {
                "id": identity,
                "selector": selector,
                "aliases": copy.deepcopy(obj.get("aliases", [])),
            }
        )
    return out


def compile_item(item: dict) -> dict:
    output = copy.deepcopy(item)
    r, kind = item["reference"], item["scoring_type"]
    canonical = {
        "version": (
            RUNTIME_VERSION
            if item.get("truth_mode") == "runtime" or "canonical_plan" in r
            else VERSION
        ),
        "source_reference_sha256": fingerprint(r),
        "scoring_type": kind,
    }
    if kind == "point3d_2cm":
        canonical["point_inventory"] = _point_inventory(item)
    elif kind in SEMANTIC:
        canonical["facts"] = _units(item)
    elif kind == "C_plan_partial":
        canonical.update(_plan(item))
    output["structured_reference"] = canonical
    return output


def _validate_selector(selector):
    if (
        not isinstance(selector, dict)
        or not selector
        or set(selector) - set(SELECTOR_KEYS)
        or not isinstance(selector.get("kind"), str)
        or not selector["kind"]
    ):
        raise ValueError("Invalid canonical public selector")
    if "var" in selector or "all" in selector:
        raise ValueError("Canonical reference selectors must be concrete")
    for key, value in selector.items():
        if key in ("digit", "head_index"):
            if type(value) is not int or key == "head_index" and value < 1:
                raise ValueError("Invalid canonical selector index")
        elif key == "free":
            if type(value) is not bool:
                raise ValueError("Invalid canonical selector flag")
        elif not isinstance(value, str) or not value:
            raise ValueError("Invalid canonical selector token")
    fingerprint(selector)  # Reject nonfinite/unsupported JSON inputs.
    return copy.deepcopy(selector)


def _canonical_plan(reference):
    """Validate fresh typed plans without the legacy task/node-ID compiler."""
    from .compat import load

    plan = reference["canonical_plan"]
    if (
        not isinstance(plan, dict)
        or set(plan) != {"version", "variants", "inventory", "domain"}
        or plan["version"] != "agentbench.initial-plan.v2"
    ):
        raise ValueError("Invalid canonical plan version/fields")
    fingerprint(plan)
    if not isinstance(plan["inventory"], list) or not isinstance(plan["domain"], dict):
        raise ValueError("Invalid canonical plan inventory/domain")
    if set(plan["domain"]) - {"remaining_game_rounds"}:
        raise ValueError("Unknown canonical plan domain")
    if "remaining_game_rounds" in plan["domain"] and (
        type(plan["domain"]["remaining_game_rounds"]) is not int
        or not 0 <= plan["domain"]["remaining_game_rounds"] <= 9
    ):
        raise ValueError("Invalid canonical game recurrence")
    inventory_ids = set()
    for entry in plan["inventory"]:
        if (
            not isinstance(entry, dict)
            or set(entry) != {"id", "kind", "aliases", "selector"}
            or not isinstance(entry["id"], str)
            or not entry["id"]
            or entry["id"] in inventory_ids
            or not isinstance(entry["kind"], str)
            or not entry["kind"]
            or not isinstance(entry["aliases"], list)
            or any(
                not isinstance(value, str) or not value for value in entry["aliases"]
            )
        ):
            raise ValueError("Invalid canonical plan inventory entry")
        if _validate_selector(entry["selector"])["kind"] != entry["kind"]:
            raise ValueError("Canonical inventory kind differs from selector")
        inventory_ids.add(entry["id"])
    if not isinstance(plan["variants"], list) or not plan["variants"]:
        raise ValueError("Canonical plan requires coherent variants")
    variant_ids = set()
    schema = load("hybrid_rollout.robodojo.vqa_formal.schema")
    mirrors = reference.get("variants", [])
    if len(mirrors) != len(plan["variants"]):
        raise ValueError("Canonical plan raw mirror changed")
    for variant, mirror in zip(plan["variants"], mirrors):
        if (
            not isinstance(variant, dict)
            or set(variant) != {"id", "nodes", "edges"}
            or not isinstance(variant["id"], str)
            or not variant["id"]
            or variant["id"] in variant_ids
            or not isinstance(variant["nodes"], list)
            or not variant["nodes"]
        ):
            raise ValueError("Invalid canonical plan variant")
        variant_ids.add(variant["id"])
        ids = set()
        for node in variant["nodes"]:
            if (
                not isinstance(node, dict)
                or set(node)
                != {
                    "id",
                    "action",
                    "object",
                    "goal",
                    "parameters",
                    "mandatory_parameters",
                    "instance_id",
                }
                or not isinstance(node["id"], str)
                or not node["id"]
                or node["id"] in ids
                or node["action"] not in ACTIONS_V2
                or node["goal"] not in GOALS_V2
                or not isinstance(node["parameters"], dict)
            ):
                raise ValueError("Invalid canonical plan node")
            _validate_selector(node["object"])
            mandatory = node["mandatory_parameters"]
            if (
                not isinstance(mandatory, list)
                or any(not isinstance(key, str) or not key for key in mandatory)
                or len(mandatory) != len(set(mandatory))
                or not set(mandatory) <= set(node["parameters"])
            ):
                raise ValueError("Invalid mandatory plan parameters")
            if (
                node["instance_id"] is not None
                and node["instance_id"] not in inventory_ids
            ):
                raise ValueError("Canonical plan references missing inventory")
            ids.add(node["id"])
        schema.validate_edges(variant["edges"], ids, "canonical edges", acyclic=True)
        if (
            mirror.get("id") != variant["id"]
            or mirror.get("edges") != variant["edges"]
            or [node.get("id") for node in mirror.get("nodes", [])]
            != [node["id"] for node in variant["nodes"]]
        ):
            raise ValueError("Canonical plan raw mirror changed")
    return {
        key: copy.deepcopy(plan[key]) for key in ("variants", "inventory", "domain")
    }
