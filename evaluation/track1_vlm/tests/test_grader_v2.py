"""Grader v2 (user decision, 2026-10-21): correct content is never scored as
wrong, and an answer that breaks the required format scores 0.

Every equivalence is tested both ways: the correct answer in another spelling
counts, while a contradiction, a different object, a wrong order or a broken
format still fails. The tables live in data/grading_equivalences.v2.json and
are the same for every model.
"""

import copy
import json

import pytest

from agentbench import grading_equivalence as eq
from agentbench.structured_reference import compile_item
from agentbench.structured_scoring import GRADER_REVISION, grade_structured_item


def grade(row, answer):
    return grade_structured_item(
        row,
        {
            "instance_id": row["instance_id"],
            "status": "normal",
            "answer_text": json.dumps(answer),
        },
    )


def simple(task, scoring_type, reference, dimension="A"):
    return compile_item(
        dict(
            task_name=task,
            dimension=dimension,
            question_id=f"{task}.revised.fixture",
            scoring_type=scoring_type,
            instance_id=f"{task}:fixture",
            layout_id=1,
            aggregation_group=dimension + "1",
            truth_mode="runtime",
            eligibility={"status": "eligible"},
            reference=reference,
        )
    )


def facts_item(task, facts, dimension="B", scoring_type="structured_semantic_units"):
    reference = {
        "required_units": [
            {
                "id": f"u{i}",
                "text_en": f["slot"],
                "canonical_fact": copy.deepcopy(f),
                "reference_answer": copy.deepcopy(f["value"]),
            }
            for i, f in enumerate(facts, 1)
        ],
        "exempt_tokens": [],
    }
    return simple(task, scoring_type, reference, dimension)


def fact(slot, subject, value):
    return {"slot": slot, "subject": subject, "value": value}


def node(i, action, goal, obj, params=None, mandatory=(), instance=None):
    return {
        "id": i,
        "action": action,
        "goal": goal,
        "object": obj,
        "parameters": params or {},
        "mandatory_parameters": list(mandatory),
        "instance_id": instance,
    }


def plan_item(task, nodes, edges, inventory=()):
    variants = [{"id": "default", "nodes": nodes, "edges": edges}]
    plan = {
        "version": "agentbench.initial-plan.v2",
        "domain": {},
        "inventory": list(inventory),
        "variants": variants,
    }
    return compile_item(
        dict(
            task_name=task,
            dimension="C",
            question_id=f"{task}.revised.complete_plan",
            scoring_type="C_plan_partial",
            instance_id=f"{task}:plan",
            layout_id=1,
            aggregation_group="C1",
            truth_mode="runtime",
            eligibility={"status": "eligible"},
            reference={"canonical_plan": plan, "variants": copy.deepcopy(variants)},
        )
    )


def steps(*rows):
    return {
        "order": "sequential",
        "steps": [
            dict(id=f"s{i}", action=a, object=o, goal=g, parameters=p)
            for i, (a, o, g, p) in enumerate(rows)
        ],
    }


# ---------------------------------------------------------------- format


def test_revision_and_format_gate_scores_a_malformed_answer_zero():
    row = facts_item(
        "push_T",
        [fact("position_goal", "T_block", "match_pad"),
         fact("movement_method", "T_block", "push_on_table")],
    )
    good = [fact("position_goal", "T_block", "match_pad"),
            fact("movement_method", "T_block", "push_on_table")]
    assert grade(row, {"facts": good})["score"] == 1
    graded = grade(row, {"facts": [good[0], {"slot": "movement_method"}]})
    assert graded["grader_revision"] == GRADER_REVISION == "agentbench.lenient-matching.v3"
    assert graded["equivalences_sha256"] == eq.SHA256
    assert graded["format_compliant"] is False and graded["score"] == 0
    # The malformed fact also counts as an extra claim: 1 / (2 + 1).
    assert graded["content_score_ignored"] == pytest.approx(1 / 3)


def test_markdown_and_prose_around_json_are_format_errors():
    row = simple("insert_key", "enum_exact", {"value": "on the table", "exempt_tokens": []})
    for text in ['```json\n{"value": "on the table"}\n```', 'Answer: {"value": "on the table"}']:
        graded = grade_structured_item(
            row, {"instance_id": row["instance_id"], "status": "normal", "answer_text": text}
        )
        assert graded["score"] == 0 and graded["format_compliant"] is False


# ---------------------------------------------------------------- enums


@pytest.mark.parametrize(
    "task, reference, right, wrong",
    [
        ("hang_mugs", "handle_opening", ["handle", "the handle", "mug handle"], ["rim", "not the handle", "handle or rim"]),
        ("play_stacking_toy", "piece_opening", ["hole", "center hole", "opening"], ["peg", "edge"]),
        ("fold_clothes", "spread out", ["unfolded", "flat", "laid flat"], ["folded", "crumpled"]),
        ("insert_key", "on the table", ["on_table_not_inserted", "lying on the table"], ["inserted", "in the hand"]),
        ("solve_equation", "*", ["×", "x", "multiply"], ["+", "/", "-"]),
        ("fold_clothes", "long-sleeved top", ["shirt", "blouse", "long-sleeve shirt"], ["t-shirt", "pants", "dress"]),
    ],
)
def test_enum_synonyms_count_and_other_terms_do_not(task, reference, right, wrong):
    row = simple(task, "enum_exact", {"value": reference, "exempt_tokens": []})
    for value in right:
        assert grade(row, {"value": value})["score"] == 1, value
    for value in wrong:
        assert grade(row, {"value": value})["score"] == 0, value


def test_colors_purple_violet_and_cyan_turquoise_only():
    row = simple("pour_by_language", "sequence_pairs", {"value": ["violet", "turquoise"], "exempt_tokens": []})
    assert grade(row, {"order": ["purple", "cyan"]})["score"] == 1
    for value in ("white", "orange"):
        for reference in ("cream", "peach"):
            enum = simple("fold_clothes", "enum_exact", {"value": reference, "exempt_tokens": []})
            assert grade(enum, {"value": value})["score"] == 0


def test_asset_names_are_registered_per_task_after_image_review():
    toy = simple("pick_from_conveyor_by_image", "enum_exact", {"value": "toy", "exempt_tokens": []})
    for value in ("plush dog", "stuffed animal", "toy dog"):
        assert grade(toy, {"value": value})["score"] == 1, value
    # The board shows a plush dog: "teddy bear" names another animal and
    # "dog" is not a toy.
    for value in ("teddy bear", "dog", "bottle"):
        assert grade(toy, {"value": value})["score"] == 0, value
    figurine = simple(
        "imitate_sorting_sequence", "multiset_f1",
        {"value": ["figurine", "action_camera", "phone"], "exempt_tokens": []},
    )
    assert grade(figurine, {"values": ["plush toy", "camera", "cell phone"]})["score"] == 1
    assert grade(figurine, {"values": ["teddy bear", "black block", "remote control"]})["score"] == 0


def test_shape_word_forms_but_not_a_different_solid():
    shapes = simple(
        "play_stacking_toy", "multiset_f1",
        {"value": ["circular", "rectangular", "square", "star-shaped"], "exempt_tokens": []},
    )
    assert grade(shapes, {"values": ["circle", "rectangle", "square", "star"]})["score"] == 1
    prism = simple("build_tower", "enum_exact", {"value": "triangular prism", "exempt_tokens": []})
    assert grade(prism, {"value": "triangular prism"})["score"] == 1
    for value in ("triangle", "prism", "cube", "pyramid"):
        assert grade(prism, {"value": value})["score"] == 0, value


def test_positions_may_be_given_as_head_indices():
    row = simple("cover_blocks", "sequence_pairs", {"value": ["left", "right", "middle"], "exempt_tokens": []}, "B")
    assert grade(row, {"order": [1, 3, 2]})["score"] == 1
    assert grade(row, {"order": ["1", "3", "2"]})["score"] == 1
    assert grade(row, {"order": [1, 2, 3]})["score"] < 1
    assert grade(row, {"order": [4, 5, 6]})["score"] < 1


# ---------------------------------------------------------------- facts


def test_subject_and_value_spellings_name_the_unit():
    row = facts_item(
        "store_tools_in_toolbox",
        [fact("relative_position", "hammer", "left"), fact("relative_position", "pliers", "right")],
        "A", "binding_units",
    )
    good = [fact("relative_position", "the hammer", "left_of_the_toolbox"),
            fact("relative_position", "the pliers", "to the right of the toolbox")]
    assert grade(row, {"facts": good})["score"] == 1
    swapped = [fact("relative_position", "the hammer", "right of the toolbox"),
               fact("relative_position", "the pliers", "left of the toolbox")]
    assert grade(row, {"facts": swapped})["score"] == 0
    both = [fact("relative_position", "the hammer", "left and right of the toolbox")]
    assert grade(row, {"facts": both})["score"] == 0


def test_collective_subject_with_left_to_right_list():
    row = facts_item(
        "press_by_number",
        [fact("card_value", "left_card", 1), fact("card_value", "right_card", 9)],
        "A", "object_fact_units",
    )
    assert grade(row, {"facts": [fact("card_value", "the number cards", ["1", "9"])]})["score"] == 1
    assert grade(row, {"facts": [fact("card_value", "number cards", [1, 9])]})["score"] == 1
    assert grade(row, {"facts": [fact("card_value", "the number cards", [9, 1])]})["score"] == 0
    # A singular generic subject does not name either card.
    assert grade(row, {"facts": [fact("card_value", "card", 1)]})["score"] == 0


def test_other_slot_counts_only_with_the_same_value():
    row = facts_item("hang_mugs", [fact("destination", "all_mugs", "hanging_on_mug_rack")])
    assert grade(row, {"facts": [fact("result", "the mugs", "hanging_on_mug_rack")]})["score"] == 1
    assert grade(row, {"facts": [fact("result", "the mugs", "on_the_table")]})["score"] == 0
    key = facts_item("insert_key", [fact("insertion_target", "key", "key_slot")])
    # A fact about another slot never overwrites the required one.
    assert grade(key, {"facts": [fact("operation", "key", "inserted"),
                                 fact("destination", "key", "keyhole")]})["score"] == 1
    assert grade(key, {"facts": [fact("operation", "key", "inserted")]})["score"] == 0


def test_outline_match_entails_position_match_but_not_the_reverse():
    row = facts_item(
        "push_T",
        [fact("position_goal", "T_block", "match_pad"),
         fact("orientation_goal", "T_block", "match_pad_outline")],
    )
    assert grade(row, {"facts": [fact("position_goal", "movable T block", "match_pad_outline"),
                                 fact("orientation_goal", "movable T block", "match_pad_outline")]})["score"] == 1
    assert grade(row, {"facts": [fact("orientation_goal", "movable T block", "match_pad")]})["score"] == 0


def test_listed_subjects_and_open_roles():
    tower = facts_item(
        "build_tower",
        [fact("material", "building_blocks", True), fact("material", "wooden_boards", True)],
    )
    assert grade(tower, {"facts": [fact("material", "tower", ["wooden blocks", "wooden boards"])]})["score"] == 1
    assert grade(tower, {"facts": [fact("material", "tower", ["wooden boards"])]})["score"] == pytest.approx(0.5)
    pick = facts_item(
        "pick_from_conveyor_by_image",
        [fact("selection_criterion", "arriving_candidate", "visual_reference_match"),
         fact("destination", "selected_candidate", "inside_basket")],
        scoring_type="binding_units",
    )
    good = [fact("selection_rule", "target_object", "visual_reference_match"),
            fact("destination", "rabbit plush toy", "inside_basket")]
    assert grade(pick, {"facts": good})["score"] == 1
    assert grade(pick, {"facts": [fact("destination", "rabbit plush toy", "inside_box")]})["score"] == 0


def test_folded_result_entails_the_fold_operation_only():
    row = facts_item(
        "fold_clothes",
        [fact("operation", "garment", "fold"), fact("result", "garment", "neat_compact")],
    )
    assert grade(row, {"facts": [fact("result", "the garment", "compact_garment")]})["score"] == 1
    assert grade(row, {"facts": [fact("result", "the garment", "crumpled")]})["score"] == 0
    assert grade(row, {"facts": [fact("operation", "garment", "fold")]})["score"] == pytest.approx(0.5)


def test_subgroup_subject_is_not_the_whole_set():
    rewritten, notes = eq.resolve_facts(
        "play_stacking_toy",
        [{"slot": "support_target", "subject": "toy_pieces", "value": "compatible_peg"}],
        [fact("selected_quantity", "star-shaped pieces", 4)],
    )
    assert rewritten[0]["subject"] == "star-shaped pieces" and not notes


def test_v1_identity_rules_are_kept():
    # A generic name never stands for a specific colored object, a plural
    # unit is not named by a qualified singular, and selectors stay exact.
    row = facts_item("put_bottles_into_dustbin", [fact("destination", "green_bottle", "inside_left_dustbin")])
    for subject in ("bottle", "red_bottle", "unrelated bottle gadget"):
        assert grade(row, {"facts": [fact("destination", subject, "inside_left_dustbin")]})["score"] == 0
    assert grade(row, {"facts": [fact("destination", "the green bottle", "inside_left_dustbin")]})["score"] == 1


# ---------------------------------------------------------------- plans


def classify_plan():
    inventory = [
        {"id": c, "kind": "task_object", "aliases": [c],
         "selector": {"kind": "task_object", "category": c, "head_index": 1}}
        for c in ("toy_car", "watch")
    ]
    nodes = [
        node("n1", "place", "inside_basket", inventory[0]["selector"],
             {"target": {"kind": "basket", "color": "white", "position": "left"}}, ["target"], "toy_car"),
        node("n2", "place", "inside_basket", inventory[1]["selector"],
             {"target": {"kind": "basket", "color": "blue", "position": "middle"}}, ["target"], "watch"),
        node("n3", "reset", "arm_home", {"kind": "robot_arm"}),
    ]
    return plan_item("classify_objects_by_language", nodes, [["n1", "n3"], ["n2", "n3"]], inventory)


def test_plan_targets_spelled_like_the_instruction_count():
    row = classify_plan()
    good = steps(
        ("place", "yellow_car", "inside_basket", {"destination": "left basket"}),
        ("place", "black watch", "inside_basket", {"target": "middle_basket", "basket_color": "blue"}),
        ("reset", "robot arm", "arm_home", {}),
    )
    assert grade(row, good)["score"] == 1
    for bad in ("basket", "right basket", "white basket on the right"):
        answer = copy.deepcopy(good)
        answer["steps"][0]["parameters"] = {"target": bad}
        assert grade(row, answer)["score"] < 1, bad


def test_plan_preparatory_motions_and_grasps_are_not_extra_steps():
    inventory = [{"id": "mug0", "kind": "mug", "aliases": [],
                  "selector": {"kind": "mug", "color": "mustard-yellow", "head_index": 1}}]
    nodes = [node("n1", "hang", "hang_by_handle", inventory[0]["selector"],
                  {"target": {"kind": "rack_hook", "free": True}, "part": "handle_opening"},
                  ["target", "part"], "mug0")]
    row = plan_item("hang_mugs", nodes, [], inventory)
    good = steps(
        ("grasp", "handle of the yellow mug", "secure_grasp", {"contact_part": "handle"}),
        ("lift", "yellow mug", "target_position", {"target": "mug rack"}),
        ("align", "yellow mug", "free_compatible_rack_opening", {"held_part": "handle"}),
        ("hang", "yellow mug", "hang_by_handle", {"support_target": "free branch on mug rack"}),
    )
    assert grade(row, good)["score"] == 1
    wrong_object = copy.deepcopy(good)
    wrong_object["steps"][3]["object"] = "white mug"
    assert grade(row, wrong_object)["score"] < 1


def toy_plan(order=("star", "rectangle")):
    shapes = {"star": "star-shaped", "rectangle": "rectangular"}
    inventory, nodes = [], []
    for i, shape in enumerate(order):
        label = f"piece{i}"
        sel = {"kind": "toy_piece", "category": shapes[shape], "head_index": i + 1}
        inventory.append({"id": label, "kind": "toy_piece", "aliases": [], "selector": sel})
        nodes.append(node(f"a{i}", "align", "piece_opening_to_peg", sel,
                          {"target": {"kind": "compatible_peg"}}, ["target"], label))
        nodes.append(node(f"p{i}", "place", "peg_engaged", sel,
                          {"target": {"kind": "compatible_peg"}}, ["target"], label))
    edges = [["a0", "p0"], ["p0", "a1"], ["a1", "p1"]]
    return plan_item("play_stacking_toy", nodes, edges, inventory)


def test_plan_pieces_bind_by_shape_and_keep_the_group_order():
    row = toy_plan()
    right = steps(
        ("insert", {"kind": "star", "head_index": 1}, "peg_engaged", {"target": "matching peg on the pegboard"}),
        ("place", "rectangular piece", "compatible_peg", {"insertion_target": "compatible_peg"}),
    )
    assert grade(row, right)["score"] == 1
    wrong_order = copy.deepcopy(right)
    wrong_order["steps"].reverse()
    assert grade(row, wrong_order)["score"] < 1


def test_plan_cover_with_the_cup_as_object_and_the_block_as_target():
    nodes = [
        node("n1", "cover", "cover_block", {"kind": "block", "position": "left"}),
        node("n2", "uncover", "uncover_block", {"kind": "block", "color": "red"}),
    ]
    row = plan_item("cover_blocks", nodes, [["n1", "n2"]])
    good = steps(
        ("cover", "left yellow cup", "cover_block", {"target": "red block"}),
        ("uncover", "left yellow cup", "uncover_block", {"target": {"kind": "block", "color": "red"}}),
    )
    assert grade(row, good)["score"] == 1
    wrong = copy.deepcopy(good)
    wrong["steps"][1]["parameters"]["target"] = {"kind": "block", "color": "blue"}
    assert grade(row, wrong)["score"] < 1


def test_plan_class_level_nodes_absorb_per_member_steps():
    nodes = [
        node("n1", "place", "stable_supports", {"kind": "building_material"}),
        node("n2", "place", "supported_tower", {"kind": "building_material"}),
    ]
    row = plan_item("build_tower", nodes, [["n1", "n2"]])
    good = steps(
        ("establish_base", "long wooden board", "stable_supports", {}),
        ("place", "left white cube", "stable_supports", {}),
        ("place", "right white rectangular block", "stable_supports", {}),
        ("place", "short board", "supported_tower", {}),
        ("place", "green block", "supported_tower", {}),
    )
    assert grade(row, good)["score"] == 1
    # Steps toward a goal the reference does not have still cost precision.
    padded = copy.deepcopy(good)
    padded["steps"].append(dict(id="x", action="place", object="green block", goal="inside_box", parameters={}))
    assert grade(row, padded)["score"] < 1


def test_plan_entailed_steps_and_implied_parameters():
    nodes = [
        node("n1", "lift", "basket_above_initial_height", {"kind": "basket"},
             {"height_delta_m": 0.08, "comparison": "greater_than"}, ["height_delta_m", "comparison"]),
        node("n2", "pick", "matching_candidate", {"kind": "arriving_candidate"}),
        node("n3", "place", "inside_basket", {"kind": "selected_candidate"},
             {"target": {"kind": "basket"}}, ["target"]),
    ]
    row = plan_item("pick_from_conveyor_by_image", nodes, [["n1", "n2"], ["n2", "n3"]])
    good = steps(
        ("lift", {"kind": "basket", "color": "light_blue"}, "basket_above_initial_height",
         {"height_delta_m": 0.08, "comparison": "greater_than"}),
        ("pick", "plush dog on the conveyor", "secure_grasp", {}),
        ("place", "plush dog", "inside_basket", {"target": {"kind": "basket"}}),
    )
    assert grade(row, good)["score"] == 1
    # The open candidate role is never filled by an object kind the tables
    # know (a key is not an arriving candidate).
    key = copy.deepcopy(good)
    key["steps"][1]["object"] = "key"
    key["steps"][2]["object"] = "key"
    assert grade(row, key)["score"] < 1


def test_plan_for_each_without_a_match_is_not_a_format_error():
    row = classify_plan()
    answer = {
        "order": "sequential",
        "steps": [
            {"id": "all", "action": "for_each", "object": {"all": {"kind": "spaceship"}},
             "goal": "inside_basket",
             "parameters": {"body": [{"id": "p", "action": "place", "object": {"var": "item"},
                                      "goal": "inside_basket", "parameters": {}}]}},
            {"id": "r", "action": "reset", "object": "robot arm", "goal": "arm_home", "parameters": {}},
        ],
        "dependencies": [["all", "r"]],
    }
    graded = grade(row, answer)
    assert graded["format_compliant"] is True and 0 < graded["score"] < 1


def test_plan_step_with_a_vocabulary_violation_scores_zero():
    row = classify_plan()
    answer = steps(
        ("place", "yellow_car", "inside_basket", {"target": "left basket"}),
        ("place", "black watch", "inside_basket", {"target": "middle basket"}),
        ("reset", {"kind": "robot_arm", "all": True}, "arm_home", {}),
    )
    graded = grade(row, answer)
    assert graded["format_compliant"] is False and graded["score"] == 0


# ---------------------------------------------------------------- scope


def test_scoring_scope_excludes_pour_and_pack():
    from agentbench.report import SCORING_SCOPE

    assert set(SCORING_SCOPE["excluded_tasks"]) == {"pour_by_language", "pack_objects_into_box"}
