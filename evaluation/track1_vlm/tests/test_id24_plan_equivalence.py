"""ID24 additive semantics: valid refinements, strict counterexamples, old v3."""
import copy
import json
from pathlib import Path

import pytest

from agentbench.id24.questions import NEW7, build_questions
from agentbench.id24.plan_equivalence import POLICY, SHA256, VERSION, active_policy
from agentbench.structured_scoring import grade_structured_item
from agentbench import grading_equivalence
from agentbench import datapaths

pytestmark = pytest.mark.needs_data

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="module")
def cases():
    return json.loads((datapaths.contract("scenes/unibench-id24-v1.json")).read_text())["cases"]


def plan(case):
    return next(i for i in build_questions(case)["private_items"] if i["dimension"] == "C")


def answer(item, variant=0):
    v = copy.deepcopy(item["reference"]["canonical_plan"]["variants"][variant])
    return {"steps": [{k: n[k] for k in ("id", "action", "object", "goal", "parameters")} for n in v["nodes"]],
            "dependencies": v["edges"], "order": "parallel"}


def grade(item, value):
    item = copy.deepcopy(item)
    item["eligibility"] = {"status": "eligible", "reason": "synthetic_scorer_test_only"}
    return grade_structured_item(item, {"instance_id": item["instance_id"], "status": "normal",
                                       "answer_text": value if isinstance(value, str) else json.dumps(value)})


def mutate(value, node_id, key, replacement):
    altered = copy.deepcopy(value)
    parameters = next(n for n in altered["steps"] if n["id"] == node_id)["parameters"]
    if replacement is None:
        parameters.pop(key)
    else:
        parameters[key] = replacement
    return altered


@pytest.mark.parametrize("task", sorted(NEW7))
def test_every_case_canonical_and_stricter_numeric_constraints(task, cases):
    for case in (c for c in cases if c["task_name"] == task):
        item = plan(case)
        for variant in range(len(item["reference"]["canonical_plan"]["variants"])):
            a = answer(item, variant)
            result = grade(item, a)
            assert result["score"] == 1 and result["format_compliant"]
            assert result["grader_revision"] == "agentbench.lenient-matching.v3"
            assert result["additive_grading_policy"]["version"] == VERSION
            assert result["additive_grading_policy"]["table_sha256"] == SHA256
            for n in a["steps"]:
                for key, value in n["parameters"].items():
                    if type(value) not in (int, float):
                        continue
                    relation = POLICY["rules"][key]["relation"]
                    stronger = value + 3 if key == "count" else value + (0.1 if key == "duration_s" else 0.001) if relation == "at_least" else value * .9
                    result = grade(item, mutate(a, n["id"], key, stronger))
                    assert result["score"] == 1, (case["case_id"], n["id"], key, result)
                    weaker = value + 1 if key == "count" else value * .9 if relation == "at_least" else value + .1
                    assert grade(item, mutate(a, n["id"], key, weaker))["score"] < 1, (case["case_id"], key)


def test_full_cycles_on_initially_correct_buttons_are_optional(cases):
    for case in (c for c in cases if c["task_name"] == "set_button_colors"):
        item = plan(case)
        variants = item["reference"]["canonical_plan"]["variants"]
        assert grade(item, answer(item))["score"] == 1
        if case["layout_id"] != 3:
            assert len(variants) == 2
            assert any(n["parameters"].get("count") == 3 for n in variants[1]["nodes"])
        for index in range(len(variants)):
            a = answer(item, index)
            for n in a["steps"]:
                if n["action"] == "press":
                    n["parameters"]["count"] += 6
            assert grade(item, a)["score"] == 1
        assert grade(item, answer(item) | {"explanation": "extra"})["score"] == 0


def test_wrong_extra_press_cannot_disappear_into_skip_variant(cases):
    for case in (c for c in cases if c["task_name"] == "set_button_colors" and c["layout_id"] != 3):
        item = plan(case)
        a = answer(item, 1)
        optional = next(n for n in a["steps"] if n["parameters"].get("count") == 3)
        for key, value in (("count", 4), ("count", 0), ("target_color", "wrong"),
                           ("full_release_each_cycle", False), ("full_release_each_cycle", None)):
            assert grade(item, mutate(a, optional["id"], key, value))["score"] < 1
        wrong_object = copy.deepcopy(a)
        next(n for n in wrong_object["steps"] if n["id"] == optional["id"])["object"] = {"kind": "mug"}
        assert grade(item, wrong_object)["score"] < 1


def test_finite_integer_duration_has_no_invented_horizon(cases):
    item = plan(next(c for c in cases if c["task_name"] == "hold_button_until_cue"))
    a = answer(item)
    node = next(n for n in a["steps"] if "duration_s" in n["parameters"])
    assert grade(item, mutate(a, node["id"], "duration_s", 10 ** 400))["score"] == 1


@pytest.mark.parametrize("bad", [True, False, 1.0, "4", None])
def test_button_cycle_count_retains_strict_format_and_presence(cases, bad):
    item = plan(next(c for c in cases if c["task_name"] == "set_button_colors"))
    a = answer(item)
    node = next(n for n in a["steps"] if n["action"] == "press")
    result = grade(item, mutate(a, node["id"], "count", bad))
    assert result["score"] < 1
    if bad is not None:
        assert result["score"] == 0 and not result["format_compliant"]


@pytest.mark.parametrize("bad", [-2, 0, 2, 3, 5])
def test_button_wrong_residue_and_nonpositive_counts_do_not_match(cases, bad):
    item = plan(next(c for c in cases if c["task_name"] == "set_button_colors"))
    a = answer(item)
    node = next(n for n in a["steps"] if n["action"] == "press")
    assert node["parameters"]["count"] == 1
    assert grade(item, mutate(a, node["id"], "count", bad))["score"] < 1


@pytest.mark.parametrize("bad", [True, "0.6", float("inf"), float("nan")])
def test_wait_invalid_numeric_type_or_nonfinite_is_format_zero(cases, bad):
    item = plan(next(c for c in cases if c["task_name"] == "hold_water_mug"))
    a = answer(item)
    node = next(n for n in a["steps"] if "duration_s" in n["parameters"])
    result = grade(item, mutate(a, node["id"], "duration_s", bad))
    assert result["score"] == 0 and not result["format_compliant"]


def test_height_interval_and_fraction_domain_cannot_be_contradictory(cases):
    item = plan(next(c for c in cases if c["task_name"] == "hold_water_mug"))
    a = answer(item)
    lift = next(n for n in a["steps"] if n["action"] == "lift")
    invalid = mutate(mutate(a, lift["id"], "height_delta_min_m", .11), lift["id"], "height_delta_max_m", .09)
    assert grade(item, invalid)["score"] < 1
    hold = next(n for n in a["steps"] if "effective_retained_fraction_min" in n["parameters"])
    for key, bad in (("effective_retained_fraction_min", 1.01), ("ignored_scattered_fraction_max", -.01)):
        assert grade(item, mutate(a, hold["id"], key, bad))["score"] < 1


@pytest.mark.parametrize("task", sorted(NEW7))
def test_boolean_conditions_and_required_fields_are_not_inferred(cases, task):
    item = plan(next(c for c in cases if c["task_name"] == task))
    a = answer(item)
    for node in a["steps"]:
        for key, value in node["parameters"].items():
            if isinstance(value, bool):
                for bad in (not value, int(value), None):
                    assert grade(item, mutate(a, node["id"], key, bad))["score"] < 1, (task, key, bad)
            elif key in {"until", "target_color", "target", "comparison"}:
                for bad in ("wrong", None):
                    assert grade(item, mutate(a, node["id"], key, bad))["score"] < 1, (task, key)


def test_missing_cue_or_final_hold_and_invalid_dependency_still_fail(cases):
    item = plan(next(c for c in cases if c["task_name"] == "hold_button_until_cue"))
    for omitted in ("condition", "wait"):
        a = answer(item)
        ids = {n["id"] for n in a["steps"] if n["action"] == omitted}
        a["steps"] = [n for n in a["steps"] if n["id"] not in ids]
        a["dependencies"] = [e for e in a["dependencies"] if not ids.intersection(e)]
        assert grade(item, a)["score"] < 1
    a = answer(item)
    a["dependencies"].append([a["steps"][-1]["id"], a["steps"][0]["id"]])
    assert grade(item, a)["score"] == 0
    a = answer(item); a["steps"][0]["action"] = "invalid"
    assert grade(item, a)["score"] == 0


def test_policy_must_be_explicit_current_and_case_bound(cases):
    item = plan(next(c for c in cases if c["task_name"] == "set_button_colors"))
    a = answer(item)
    node = next(n for n in a["steps"] if n["action"] == "press")
    a = mutate(a, node["id"], "count", 4)
    assert grade(item, a)["score"] == 1
    legacy = copy.deepcopy(item); legacy.pop("id24_plan_policy")
    old = grade(legacy, a)
    assert old["score"] < 1 and "additive_grading_policy" not in old
    for key in ("table_sha256", "implementation_sha256", "case_contract_sha256", "version"):
        bad = copy.deepcopy(item); bad["id24_plan_policy"][key] = "wrong"
        result = grade(bad, a)
        assert result["score"] is None and result["status"] == "structured_reference_error"
    bad = copy.deepcopy(item); bad["task_name"] = "press_by_number"
    with pytest.raises(ValueError, match="binding_invalid"):
        active_policy(bad)


def test_frozen_v3_table_and_non_new7_opt_out(cases):
    assert grading_equivalence.SHA256 == "dcfc9494e5fcba708e07c6374a5cd93ccc4a05c8e838aa09a0d8425dade8a087"
    assert grading_equivalence.REGISTRATION_ONLY_PREDECESSORS == ("a31589e911514ddbc7b5861a186c8ca5544af63497b2e8e1bc91aaed11718f97",)
    for case in (c for c in cases if c["task_name"] not in NEW7):
        for item in build_questions(case)["private_items"]:
            assert "id24_plan_policy" not in item


def test_conveyor_reference_aliases_all_cases(cases):
    for case in (c for c in cases if c["task_name"] == "match_and_pick_from_conveyor"):
        item = next(i for i in build_questions(case)["private_items"] if i["dimension"] == "B")
        for value in ("matching_first_object", "the object matching the first object"):
            assert grade(item, {"value": value})["score"] == 1
        for value in ("not the object matching the first object", "the first object", "another object"):
            assert grade(item, {"value": value})["score"] == 0
        assert grade(item, '{"value":"the object matching the first object","extra":true}')["score"] == 0
