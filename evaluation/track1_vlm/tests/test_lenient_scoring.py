"""Lenient content matching inside strictly formatted answers (2026-10-19).

The answer format stays strict. Inside a valid answer, a phrase that names
exactly one reference term counts as that term, points are paired by position
when their names bind no single object, and plan steps accept equivalent
object/target spellings. Negations, conjunctions, contradictions and several
named terms never match.
"""

import copy
import json

import pytest

from agentbench.structured_reference import compile_item
from agentbench.structured_scoring import (
    GRADER_REVISION,
    _lenient_choice,
    grade_structured_item,
)
from test_initial_perception import compile_scene, current_scene, measured_object


def grade(row, answer):
    return grade_structured_item(
        row,
        {"instance_id": row["instance_id"], "status": "normal", "answer_text": json.dumps(answer)},
    )


def simple_item(scoring_type, reference, dimension="B"):
    return compile_item(
        dict(
            task_name="pack_objects_into_box",
            dimension=dimension,
            question_id="pack_objects_into_box.revised.packing_target",
            scoring_type=scoring_type,
            instance_id="fixture",
            layout_id=1,
            aggregation_group="B1",
            truth_mode="runtime",
            eligibility={"status": "eligible"},
            reference=reference,
        )
    )


@pytest.mark.parametrize(
    "text, candidates, expected",
    [
        ("inside the box", ["box"], "box"),
        ("bottom bowl", ["bowl"], "bowl"),
        ("bowls", ["bowl"], "bowl"),
        ("boxes", ["box"], "box"),
        ("digit 7", ["7", "1"], "7"),
        ("toy car", ["toy_car"], "toy_car"),
        ("dark blue", ["blue", "dark blue"], "dark blue"),
        ("yes, it is visible", ["yes"], "yes"),
        ("not the box", ["box"], None),
        ("box or table", ["box"], None),
        ("blue and yellow", ["blue", "yellow"], None),
        ("blue-green", ["blue"], None),
        ("basket", ["box"], None),
        ("left, slightly right", ["left"], None),
        ("blue with a red stripe", ["blue"], None),
        ("the shoe next to the big red box", ["box"], None),
    ],
)
def test_phrase_names_exactly_one_term(text, candidates, expected):
    assert _lenient_choice(text, candidates) == expected


def test_enum_accepts_a_phrase_naming_the_reference_term():
    row = simple_item("enum_exact", {"value": "box", "exempt_tokens": []})
    for value, score in [
        ("box", 1), ("inside the box", 1), ("Into the box.", 1),
        ("not the box", 0), ("basket", 0), ("the box or the table", 0),
    ]:
        graded = grade(row, {"value": value})
        assert graded["score"] == score, value
        assert graded["grader_revision"] == GRADER_REVISION
    assert grade(row, {"value": "inside the box"})["lenient_matches"] == {
        "inside the box": "box"
    }
    # The format stays strict: a wrong field name is a format error, score 0.
    graded = grade(row, {"answer": "box"})
    assert graded["score"] == 0 and graded["format_compliant"] is False


def test_token_lists_map_phrases_to_reference_tokens():
    row = simple_item("sequence_pairs", {"value": [8, 7, 2, 0], "exempt_tokens": []}, "A")
    assert grade(row, {"order": ["digit 8", "7", "block 2", "0"]})["score"] == 1
    assert grade(row, {"order": ["8", "7 and 2", "0"]})["score"] < 1


def test_single_point_is_scored_by_position_whatever_its_name():
    scene = current_scene("insert_key", {"k": measured_object("key", (0.1, 0.2, 0.8))})
    row = compile_scene(scene, "key_center", "point3d_2cm")
    near = [0.1 + 0.015, 0.2, 0.8]
    for name in ("key", "the brass key", "unknown"):
        assert grade(row, {"objects": [{"object": name, "center_m": near}]})["score"] == 1
    far = {"objects": [{"object": "key", "center_m": [0.3, 0.2, 0.8]}]}
    assert grade(row, far)["score"] == 0


def test_points_pair_by_name_then_position_and_extras_still_cost():
    scene = current_scene(
        "arrange_largest_number",
        {
            "d7": measured_object("number", (-0.3, -0.15, 0.77), index=7, digit=7),
            "d1": measured_object("number", (-0.2, -0.15, 0.77), index=1, digit=1),
        },
    )
    row = compile_scene(scene, "visible_digit_positions", "point3d_2cm")
    # Numerals name the digits; generic names fall back to position.
    named = {"objects": [
        {"object": "7", "center_m": [-0.3, -0.15, 0.77]},
        {"object": "digit 1", "center_m": [-0.2, -0.15, 0.77]},
    ]}
    assert grade(row, named)["score"] == 1
    generic = {"objects": [
        {"object": {"kind": "digit block", "head_index": 2}, "center_m": [-0.2, -0.15, 0.77]},
        {"object": {"kind": "digit block", "head_index": 1}, "center_m": [-0.3, -0.15, 0.77]},
    ]}
    graded = grade(row, generic)
    assert graded["score"] == 1 and graded["bound_by_position"] == 2
    # A name asserting the wrong digit is kept: that point is a miss.
    swapped = copy.deepcopy(named)
    swapped["objects"][0]["object"], swapped["objects"][1]["object"] = "1", "7"
    assert grade(row, swapped)["score"] == 0
    # An extra point beyond the required objects still enlarges the denominator.
    extra = copy.deepcopy(generic)
    extra["objects"].append({"object": "digit block", "center_m": [0.5, 0.5, 0.77]})
    assert grade(row, extra)["score"] == pytest.approx(2 / 3)


def plan_item():
    def node(i, action, goal, cat, params=None, mandatory=()):
        return {
            "id": i, "action": action, "goal": goal,
            "object": {"kind": "task_object", "category": cat, "head_index": 1 if cat == "shoe" else 2},
            "parameters": params or {}, "mandatory_parameters": list(mandatory), "instance_id": cat,
        }

    nodes = [
        node("n1", "place", "inside_box", "shoe", {"target": {"kind": "box"}}, ["target"]),
        node("n2", "orient", "front_faces_left", "shoe"),
        node("n3", "place", "inside_box", "hammer", {"target": {"kind": "box"}}, ["target"]),
        node("n4", "orient", "front_faces_left", "hammer"),
        {"id": "n5", "action": "reset", "goal": "arm_home", "object": {"kind": "robot_arm"},
         "parameters": {}, "mandatory_parameters": [], "instance_id": None},
    ]
    inventory = [
        {"id": c, "kind": "task_object", "aliases": [c],
         "selector": {"kind": "task_object", "category": c, "head_index": 1 if c == "shoe" else 2}}
        for c in ("shoe", "hammer")
    ]
    variants = [{"id": "default", "nodes": nodes,
                 "edges": [["n1", "n2"], ["n2", "n3"], ["n3", "n4"], ["n4", "n5"]]}]
    plan = {"version": "agentbench.initial-plan.v2", "domain": {}, "inventory": inventory, "variants": variants}
    return compile_item(dict(
        task_name="pack_objects_into_box", dimension="C",
        question_id="pack_objects_into_box.revised.complete_plan", scoring_type="C_plan_partial",
        instance_id="fixture", layout_id=1, aggregation_group="C1", truth_mode="runtime",
        eligibility={"status": "eligible"},
        reference={"canonical_plan": plan, "variants": copy.deepcopy(variants)},
    ))


def plan(target, direction=None, pick=False, obj=lambda o: o):
    steps = []
    for o in ("shoe", "hammer"):
        if pick:
            steps.append({"id": f"p_{o}", "action": "pick", "object": obj(o), "goal": "secure_grasp"})
        steps.append({"id": f"l_{o}", "action": "place", "object": obj(o), "goal": "inside_box",
                      "parameters": {"target": target}})
        steps.append({"id": f"o_{o}", "action": "orient", "object": obj(o), "goal": "front_faces_left",
                      "parameters": {"direction": direction} if direction else {}})
    steps.append({"id": "r", "action": "reset", "object": "robot arm", "goal": "arm_home"})
    return {"order": "sequential", "steps": steps}


def test_plan_accepts_equivalent_spellings_and_preparatory_picks():
    row = plan_item()
    assert grade(row, plan({"kind": "box"}))["score"] == 1
    # String target, a direction consistent with the goal, pick steps, and
    # "the shoe"/{"kind": "shoe"} object spellings are all the same plan.
    assert grade(row, plan("box", "left", pick=True))["score"] == 1
    with_hand = plan("box", pick=True)
    for step in with_hand["steps"]:
        if step["action"] == "pick":
            step["parameters"] = {"hand": "right"}
    assert grade(row, with_hand)["score"] == 1
    assert grade(row, plan("the box", obj=lambda o: {"kind": o}))["score"] == 1
    assert grade(row, plan("box", obj=lambda o: f"the {o}"))["score"] == 1


def test_plan_still_rejects_contradictions_and_wrong_targets():
    row = plan_item()
    assert grade(row, plan("box", "right"))["score"] < 1
    assert grade(row, plan("basket"))["score"] < 1


def test_kinds_ignore_generic_words_and_empty_selections_are_misses():
    from agentbench.structured_scoring import _same_kind

    assert _same_kind("digit", "digit_block") and _same_kind("digit block", "digit_block")
    assert not _same_kind("block", "digit_block") and not _same_kind("car", "toy_car")
    row = plan_item()
    answer = plan("box")
    answer["steps"].insert(0, {"id": "x", "action": "place", "object": {"all": {"kind": "basket"}},
                               "goal": "inside_box", "parameters": {"target": "box"}})
    graded = grade(row, answer)
    # Well-formed but naming nothing: an extra step, not a format error.
    assert graded["format_compliant"] is True and 0 < graded["score"] < 1


def test_plan_restatements_implied_targets_and_selector_spellings():
    from agentbench.structured_scoring import _matches_selector, _param_match

    row = plan_item()
    # "complete X inside_box" after "place X inside_box" restates the same goal.
    answer = plan("box")
    for o in ("shoe", "hammer"):
        answer["steps"].insert(-1, {"id": f"c_{o}", "action": "complete", "object": o,
                                    "goal": "inside_box", "parameters": {"released": True}})
    assert grade(row, answer)["score"] == 1
    # The goal "inside_box" already names the target box.
    no_target = plan("box")
    for step in no_target["steps"]:
        step.get("parameters", {}).pop("target", None)
    assert grade(row, no_target)["score"] == 1
    assert not _param_match({}, {"target": {"kind": "box"}}, ["target"], goal="hang_by_handle")
    # Kind plus part, and generic value words.
    assert _matches_selector({"kind": "robot", "part": "arm"}, {"kind": "robot_arm"})
    assert not _matches_selector({"kind": "robot", "part": "leg"}, {"kind": "robot_arm"})
    assert _param_match({"key": "digit"}, {"key": "digit_value"}, ["key"])
    assert not _param_match({"key": "color"}, {"key": "digit_value"}, ["key"])


def test_collective_sort_over_all_objects_is_one_step():
    from agentbench.structured_scoring import _expand_plan

    inventory = [
        {"id": f"d{i}", "kind": "digit_block", "aliases": [],
         "selector": {"kind": "digit_block", "digit": i}}
        for i in (1, 2)
    ]
    answer = {"steps": [{"id": "s", "action": "sort", "object": {"all": {"kind": "digit"}},
                         "goal": "descending_digit_order", "parameters": {}}]}
    steps, _ = _expand_plan(answer, inventory, {}, version="agentbench.structured-vqa.v2")
    assert [(p["id"], p["object"]) for p in steps] == [("s", {"kind": "digit"})]
