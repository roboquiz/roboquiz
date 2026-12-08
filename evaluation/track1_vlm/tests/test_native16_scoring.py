"""Native16 differs deliberately from conditional legacy snapshot scoring."""

import copy
import json

import pytest

from agentbench.native16 import Native16Invalid, PROTOCOL
from agentbench.native16.aggregation import aggregate_scores
from agentbench.native16.protocol import (
    layout_spec,
    load_catalogue,
    planned_slots,
    task_spec,
)
from agentbench.native16.scoring import score_answer


def compilation():
    return {
        "protocol": PROTOCOL,
        "public": {
            "subtasks": [{"subtask_id": "ONE"}, {"subtask_id": "TWO"}],
            "objects": [{"object_id": item} for item in ("A", "B", "PAD_0", "PAD_1")],
            "operators": [
                {
                    "skill": "PLACE",
                    "object_domain": {"enum": ["A", "B"]},
                    "parameter_schema": {
                        "type": "object",
                        "properties": {
                            "target": {"type": "string", "enum": ["PAD_0", "PAD_1"]}
                        },
                        "required": ["target"],
                        "additionalProperties": False,
                    },
                },
                {
                    "skill": "STOP",
                    "object_domain": {"enum": [None]},
                    "parameter_schema": {
                        "type": "object",
                        "properties": {},
                        "required": [],
                        "additionalProperties": False,
                    },
                },
            ],
        },
        "reference": {
            "completed_subtasks": ["ONE"],
            "legal_next_actions": [action("A", "PAD_0"), action("B", "PAD_1")],
        },
        "eligibility": {key: {"eligible": True, "reasons": []} for key in ("C2", "C3")},
        "evidence": {"legal_actions_complete": True},
    }


def action(obj="A", target="PAD_0"):
    return {"skill": "PLACE", "object": obj, "parameter": {"target": target}}


def answer(stages=None, next_action=None):
    return json.dumps(
        {
            "completed_subtasks": ["ONE"] if stages is None else stages,
            "next_action": action() if next_action is None else next_action,
        }
    )


def rows(catalogue):
    return [
        {
            "slot_id": slot["slot_id"],
            "task_name": slot["task_name"],
            "layout_id": slot["layout_id"],
            "status": "not_reached",
            "C2_score": 0,
            "C3_score": 0,
        }
        for slot in planned_slots(catalogue)
    ]


def test_package_catalogue_complete_source_pinned_and_exact_task_names():
    catalogue = load_catalogue()
    assert catalogue["counts"] == {"tasks": 16, "scenes": 80, "planned_slots": 237}
    assert len(list(planned_slots(catalogue))) == 237
    assert all(len(task["layouts"]) == 5 for task in catalogue["tasks"])
    assert all(
        len(task["native_source"]["sha256"]) == 64 for task in catalogue["tasks"]
    )
    assert all(
        task["reference_rule_text"] and task["full_action_schema_templates"]
        for task in catalogue["tasks"]
    )
    assert task_spec(catalogue, "push_T")["task_name"] == "push_T"
    with pytest.raises(Native16Invalid, match="unknown_task"):
        task_spec(catalogue, "push_t")
    with pytest.raises(Native16Invalid, match="layout_id_not_integer"):
        layout_spec(task_spec(catalogue, "push_T"), True)


def test_zero_native_score_is_still_a_planned_trigger():
    cover = task_spec(load_catalogue(), "cover_blocks")
    assert [
        slot["trigger"]["native_score_value"] for slot in cover["layouts"][0]["slots"]
    ][:2] == [0, 0]


@pytest.mark.parametrize(
    "text",
    [
        "```json\n{}\n```",
        '{"completed_subtasks":["ONE"],"completed_subtasks":[],"next_action":{"skill":"STOP","object":null,"parameter":{}}}',
        answer(["ONE", "ONE"]),
        answer(["PRIVATE_STAGE"]),
        answer(
            next_action={
                "skill": "PLACE",
                "object": "UNKNOWN",
                "parameter": {"target": "PAD_0"},
            }
        ),
        answer(
            next_action={
                "skill": "PLACE",
                "object": "A",
                "parameter": {"target": "PAD_99"},
            }
        ),
        answer(
            next_action={
                "skill": "PLACE",
                "object": "A",
                "parameter": {"target": "PAD_0", "comment": "hi"},
            }
        ),
        answer(next_action={"skill": "PRIVATE_SKILL", "object": "A", "parameter": {}}),
        '{"completed_subtasks":["ONE"],"next_action":{"skill":"PLACE","object":"A","parameter":{"target":NaN}}}',
        '{"completed_subtasks":["ONE"],"next_action":{"skill":"PLACE","object":"A","parameter":{"target":1e999}}}',
        answer(next_action={"skill": "PLACE", "object": "A", "parameter": {}}),
        '{"completed_subtasks":["ONE"],"next_action":{"skill":"STOP","object":null,"parameter":{}},"explanation":"done"}',
    ],
)
def test_any_joint_format_error_zeroes_both_components(text):
    result = score_answer(text, compilation())
    assert result["format_valid"] is False
    assert result["C2_score"] == result["C3_score"] == 0
    assert result["parse_error"]


def test_known_object_in_wrong_role_is_content_error():
    result = score_answer(answer(next_action=action("PAD_0")), compilation())
    assert result["format_valid"] is True
    assert result["C2_score"] == 1
    assert result["C3_score"] == pytest.approx(1 / 3)


def test_null_for_a_manipulation_skill_is_a_joint_format_violation():
    result = score_answer(answer(next_action=action(None)), compilation())
    assert result["format_valid"] is False
    assert result["parse_error"] == "next_action_null_object_not_allowed"
    assert result["C2_score"] == result["C3_score"] == 0


def test_cleanup_null_is_valid_but_known_entity_in_wrong_role_is_content_error():
    data = compilation()
    data["reference"]["legal_next_actions"] = [
        {"skill": "STOP", "object": None, "parameter": {}}
    ]
    valid = score_answer(
        answer(next_action={"skill": "STOP", "object": None, "parameter": {}}), data
    )
    assert valid["C2_score"] == valid["C3_score"] == 1
    wrong_role = score_answer(
        answer(next_action={"skill": "STOP", "object": "A", "parameter": {}}), data
    )
    assert wrong_role["format_valid"] is True
    assert wrong_role["C2_score"] == 1
    assert wrong_role["C3_score"] == pytest.approx(1 / 3)


def test_sscs_cannot_splice_references():
    # A and PAD_1 each occur in a gold triple, but their combination is not gold.
    result = score_answer(answer(next_action=action("A", "PAD_1")), compilation())
    assert result["SSCS"] == pytest.approx(2 / 3)
    assert result["FullActionAccuracy"] == result["JointAccuracy"] == 0


def test_skill_gate_and_c2_exact_set_supplemental_f1():
    result = score_answer(
        answer(["ONE", "TWO"], {"skill": "STOP", "object": None, "parameter": {}}),
        compilation(),
    )
    assert result["C2_score"] == 0
    assert result["SetF1"] == pytest.approx(2 / 3)
    assert result["C3_score"] == 0
    exact = score_answer(answer(next_action=action("B", "PAD_1")), compilation())
    assert exact["C2_score"] == exact["C3_score"] == exact["JointAccuracy"] == 1


def test_c2_order_irrelevant_empty_sets_and_bool_not_number():
    data = compilation()
    data["reference"]["completed_subtasks"] = ["ONE", "TWO"]
    assert score_answer(answer(["TWO", "ONE"]), data)["C2_score"] == 1
    data["reference"]["completed_subtasks"] = []
    assert score_answer(answer([]), data)["SetF1"] == 1
    data["public"]["operators"][0]["parameter_schema"]["properties"]["target"] = {
        "type": "integer",
        "enum": [1],
    }
    data["reference"]["legal_next_actions"] = [action("A", 1)]
    assert score_answer(answer([], action("A", True)), data)["format_valid"] is False


def test_transport_and_incomplete_reference_do_not_become_model_errors():
    data = compilation()
    pending = score_answer(None, data, response_status="transport_error")
    assert pending["status"] == "pending"
    assert pending["C2_score"] is pending["C3_score"] is None
    data["evidence"]["legal_actions_complete"] = False
    blocked = score_answer(answer(), data)
    assert blocked["C2_score"] == 1
    assert blocked["C3_score"] is None
    assert blocked["status"] == "reached_reference_blocked"


def test_bad_compilation_is_not_a_candidate_format_error():
    data = compilation()
    data["public"]["operators"][0]["parameter_schema"]["properties"]["target"] = {
        "domain_template": "PAD_{i}"
    }
    with pytest.raises(
        Native16Invalid, match="compilation_parameter_schema_unsupported"
    ):
        score_answer(answer(), data)


def test_all_unreached_is_complete_zero_with_237_slots():
    catalogue = load_catalogue()
    result = aggregate_scores(catalogue, rows(catalogue), model_id="future-model")
    assert result["status"] == "complete"
    assert result["metrics"] == {"C2_score": 0, "C3_score": 0}
    assert (
        result["coverage"]["planned_slots"]
        == result["coverage"]["not_reached_slots"]
        == 237
    )
    assert result["conditional"]["metrics"]["C2_score"] is None


def test_scene_then_task_weighting_does_not_flatten_237_slots():
    catalogue = load_catalogue()
    data = rows(catalogue)
    data[0].update(status="scored", C2_score=1, C3_score=1)
    result = aggregate_scores(catalogue, data)
    assert result["metrics"]["C2_score"] == pytest.approx(1 / 4 / 5 / 16)
    assert result["metrics"]["C2_score"] != pytest.approx(1 / 237)
    assert result["conditional"]["metrics"] == {"C2_score": 1, "C3_score": 1}


@pytest.mark.parametrize(
    "status",
    [
        "missing_episode",
        "source_infra_error",
        "ready",
        "pending",
        "reached_reference_blocked",
    ],
)
def test_unresolved_preserves_denominator_and_prevents_null_drop(status):
    catalogue = load_catalogue()
    data = rows(catalogue)
    data[0].update(status=status, C2_score=None, C3_score=None)
    result = aggregate_scores(catalogue, data)
    assert result["status"] == "incomplete"
    assert result["metrics"]["C2_score"] is None
    assert result["coverage"]["planned_slots"] == 237
    assert result["bounds"]["C2_score"] == {
        "lower": 0,
        "upper": pytest.approx(1 / 4 / 5 / 16),
    }


def test_reference_block_can_retain_one_known_component_without_finalizing():
    catalogue = load_catalogue()
    data = rows(catalogue)
    data[0].update(status="reached_reference_blocked", C2_score=1, C3_score=None)
    result = aggregate_scores(catalogue, data)
    assert result["status"] == "incomplete"
    assert result["metrics"]["C2_score"] == pytest.approx(1 / 320)
    assert result["metrics"]["C3_score"] is None


@pytest.mark.parametrize(
    "mutation,reason",
    [
        (lambda data: data.pop(), "aggregation_missing_planned_slots"),
        (
            lambda data: data.append(copy.deepcopy(data[0])),
            "aggregation_duplicate_slot",
        ),
        (
            lambda data: data[0].update(task_name="push_t"),
            "aggregation_slot_identity_mismatch",
        ),
        (
            lambda data: data[0].update(status="pending", C2_score=0, C3_score=0),
            "aggregation_unresolved_score_present",
        ),
        (
            lambda data: data[0].update(status="scored", C2_score=True),
            "aggregation_metric_invalid",
        ),
    ],
)
def test_aggregation_rejects_plan_or_score_corruption(mutation, reason):
    catalogue = load_catalogue()
    data = rows(catalogue)
    mutation(data)
    with pytest.raises(Native16Invalid, match=reason):
        aggregate_scores(catalogue, data)
