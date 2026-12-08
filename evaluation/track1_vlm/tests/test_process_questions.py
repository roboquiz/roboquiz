"""Causal public inputs and independently authored process-scoring examples."""

import copy
import json

import pytest

from agentbench.process_questions import (
    PARTIAL_SCORER,
    PREFIX_SCHEMA,
    STRICT_SCORER,
    ProcessContractError,
    build_c2_question,
    build_c3a_question,
    build_c3b_question,
    score_c2,
    score_c3a,
    score_c3b,
    validate_public_prefix,
)


def public_prefix(cutoff=2):
    frames = []
    for step in range(cutoff + 1):
        frames.append(
            {
                "step_id": step,
                "clock": {
                    "native_control_dt": 0.04,
                    "nominal_time_seconds": step * 0.04,
                    "actual_sim_time_seconds": None,
                    "actual_physics_step_index": None,
                    "episode_actual_time_seconds": None,
                },
                "measurements": {
                    "coordinate_frame": "environment_origin",
                    "position_unit": "m",
                    "cameras": {
                        "cam_head": {
                            "intrinsic_matrix": [[2, 0, 1], [0, 2, 1], [0, 0, 1]],
                            "T_environment_camera_opencv": [
                                [1, 0, 0, 0],
                                [0, 1, 0, 0],
                                [0, 0, 1, 0],
                                [0, 0, 0, 1],
                            ],
                            "image_shape_hwc": [10, 10, 3],
                        }
                    },
                    "robot_measured_state": {"left_arm_joint_state": [0] * 6},
                    "table_plane": None,
                },
                "images": [
                    {
                        "camera": camera,
                        "path": f"images/{step:06d}-{camera}.png",
                        "sha256": str(step + 1) * 64,
                    }
                    for camera in ("cam_head", "cam_left_wrist", "cam_right_wrist")
                ],
            }
        )
    return {
        "schema": PREFIX_SCHEMA,
        "task_name": "insert_tubes",
        "episode_id": "episode-owned",
        "cutoff_step": cutoff,
        "instruction": "Insert the tubes into the rack.",
        "history_policy": "native_observer_prefix",
        "frames": frames,
        "actions": [
            {"step_id": step, "executed_action": [0.0] * 14}
            for step in range(1, cutoff + 1)
        ],
    }


def stages():
    return [
        {"stage_id": "S0", "description": "Approach an uninserted tube."},
        {"stage_id": "S1", "description": "A held tube is being inserted."},
    ]


def candidates():
    return [
        {
            "action_id": ident,
            "description": description,
            "skill": "INSERT",
            "object": obj,
            "parameter": {"target": "rack_1"},
        }
        for ident, obj, description in (
            ("A", "tube_1", "Insert the first visible tube into the rack."),
            ("B", "tube_2", "Insert the second visible tube into the rack."),
            ("C", "tube_3", "Insert the third visible tube into the rack."),
            ("D", "rack_1", "Insert the rack into itself."),
        )
    ]


def operators():
    return [
        {
            "skill": "INSERT",
            "description": "Insert an object into a named target.",
            "object_mode": "required",
            "parameter_schema": {
                "type": "object",
                "properties": {"target": {"type": "string"}},
                "required": ["target"],
                "additionalProperties": False,
            },
        },
        {
            "skill": "FINISH",
            "description": "Stop when the task goal is satisfied.",
            "object_mode": "none",
            "parameter_schema": {"type": "null"},
        },
    ]


def objects():
    return [
        {
            "object_id": "tube_1",
            "description": "The leftmost initial tube.",
            "first_seen_step": 0,
        },
        {
            "object_id": "rack_1",
            "description": "The visible rack.",
            "first_seen_step": 0,
        },
    ]


def test_three_builders_use_independent_explicit_public_contracts():
    prefix = public_prefix()
    original = copy.deepcopy(prefix)
    c2 = build_c2_question(prefix, "q001", stages())
    c3a = build_c3a_question(prefix, "q001", candidates())
    c3b = build_c3b_question(prefix, "q001", operators(), objects())
    assert prefix == original
    assert c2["dimension"] == "vlm.C2"
    assert c2["task_category"] == prefix["task_name"]
    assert c2["answer_schema"]["required"] == ["current_stage"]
    assert c3a["answer_schema"]["required"] == ["action_id"]
    assert c3b["answer_schema"]["oneOf"][0]["required"] == [
        "skill",
        "object",
        "parameter",
    ]
    assert "candidate_actions" not in c3b and "stage_definitions" not in c3a
    assert "reference" not in c2 and "legal_action_ids" not in c3a
    assert len({q["public_input_sha256"] for q in (c2, c3a, c3b)}) == 3
    c2["public_evidence"]["frames"][0]["images"][0]["path"] = "changed.png"
    assert c3a["public_evidence"] == prefix


def test_public_prefix_accepts_native_head_alias_and_sampled_frames():
    prefix = public_prefix()
    prefix["frames"] = [prefix["frames"][0], prefix["frames"][-1]]
    prefix["frames"][0]["images"][0]["camera"] = "cam_high"
    assert validate_public_prefix(prefix) == prefix
    assert validate_public_prefix(public_prefix(0))["actions"] == []


@pytest.mark.parametrize(
    "change",
    (
        "future",
        "unsorted",
        "no_cutoff",
        "private_top",
        "private_frame",
        "private_measurement",
        "private_camera",
        "private_robot_array",
        "private_action",
        "missing_ack",
        "nonfinite",
        "duplicate_camera",
        "path_escape",
        "video",
        "private_clock",
    ),
)
def test_public_inputs_fail_closed_on_future_private_or_unconfirmed_evidence(change):
    prefix = public_prefix()
    frame = prefix["frames"][0]
    if change == "future":
        prefix["frames"][-1]["step_id"] = 3
    elif change == "unsorted":
        prefix["frames"].reverse()
    elif change == "no_cutoff":
        prefix["frames"].pop()
    elif change == "private_top":
        prefix["native_score"] = 1.0
    elif change == "private_frame":
        frame["truth"] = {"current_stage": "S1"}
    elif change == "private_measurement":
        frame["measurements"]["native_reward"] = 0.8
    elif change == "private_camera":
        frame["measurements"]["cameras"]["cam_head"]["required_objects"] = ["tube_1"]
    elif change == "private_robot_array":
        frame["measurements"]["robot_measured_state"]["left_arm_joint_state"] = {
            "reward": 1
        }
    elif change == "private_action":
        prefix["actions"][0]["success"] = True
    elif change == "missing_ack":
        prefix["actions"].pop()
    elif change == "nonfinite":
        prefix["actions"][0]["executed_action"][0] = float("nan")
    elif change == "duplicate_camera":
        frame["images"][1]["camera"] = "cam_high"
    elif change == "path_escape":
        frame["images"][0]["path"] = "../private/truth.png"
    elif change == "video":
        frame["images"][0]["path"] = "sensors.mp4"
    elif change == "private_clock":
        frame["clock"]["total_episode_frames"] = 400
    with pytest.raises(ProcessContractError):
        build_c2_question(prefix, "q001", stages())


def test_task_vocabularies_are_explicit_and_cannot_smuggle_reference_fields():
    definitions = stages()
    definitions[0]["answer"] = True
    with pytest.raises(ProcessContractError):
        build_c2_question(public_prefix(), "q001", definitions)
    options = candidates()
    options[0]["legal"] = True
    with pytest.raises(ProcessContractError):
        build_c3a_question(public_prefix(), "q001", options)
    public_objects = objects()
    public_objects[0]["first_seen_step"] = 3
    with pytest.raises(ProcessContractError, match="future_public_object"):
        build_c3b_question(public_prefix(), "q001", operators(), public_objects)
    declared = operators()
    declared[0]["parameter_schema"] = {"$ref": "https://external.example/schema"}
    with pytest.raises(ProcessContractError):
        build_c3b_question(public_prefix(), "q001", declared, objects())


@pytest.mark.parametrize(
    "signature",
    (
        {},
        {"description": "Anything"},
        {"type": "object"},
        {"type": "object", "properties": {}},
        {"type": "object", "properties": {}, "additionalProperties": True},
        {"type": "object", "properties": {"target": {}}, "additionalProperties": False},
        {"type": "array"},
        {"type": "array", "items": {}},
        {"type": "string", "items": {"type": "number"}},
        {"type": "string", "minimum": 0},
        {"type": "number", "minimum": True},
        {"type": "number", "minimum": 2, "maximum": 1},
        {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 1},
        {"type": "array", "items": {"type": "number"}, "minItems": False},
        {"type": "number", "enum": ["not a number"]},
        {"enum": [1, 1.0]},
        {"enum": [1], "const": 2},
        {"oneOf": []},
        {"type": ["string", "string"]},
        {"type": "invented_type"},
    ),
)
def test_operator_parameter_signatures_are_closed_typed_and_consistent(signature):
    declared = operators()
    declared[0]["parameter_schema"] = signature
    with pytest.raises(ProcessContractError):
        build_c3b_question(public_prefix(), "q001", declared, objects())


def test_operator_parameter_signature_supports_declared_values_and_typed_combinations():
    declared = operators()
    declared[0]["parameter_schema"] = {
        "oneOf": [
            {"type": "null"},
            {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 3,
                "maxItems": 3,
            },
            {"enum": ["left", "right"]},
            {"const": {"unit": "m"}},
        ]
    }
    result = build_c3b_question(public_prefix(), "q001", declared, objects())
    assert (
        result["answer_schema"]["oneOf"][0]["properties"]["parameter"]
        == declared[0]["parameter_schema"]
    )


def test_c2_exact_labels_leave_confusion_aggregation_to_campaign_layer():
    assert score_c2('{"current_stage":"S1"}', "S1", ["S0", "S1"])["score"] == 1
    miss = score_c2('{"current_stage":"S0"}', "S1", ["S0", "S1"])
    assert miss["score"] == 0 and miss["predicted_stage_id"] == "S0"
    invalid = score_c2('{"current_stage":"unknown"}', "S1", ["S0", "S1"])
    assert invalid["score"] == 0 and invalid["format_compliant"] is False
    with pytest.raises(ProcessContractError):
        score_c2("{}", "S2", ["S0", "S1"])


def test_c3a_accepts_every_legal_option_and_reports_actual_random_baseline():
    for option in ("A", "C"):
        result = score_c3a(json.dumps({"action_id": option}), ["A", "C"])
        assert result["score"] == 1 and result["random_baseline"] == 0.5
    assert score_c3a('{"action_id":"B"}', ["A", "C"])["score"] == 0
    assert score_c3a('{"action_id":["A","C"]}', ["A", "C"])["score"] == 0
    with pytest.raises(ProcessContractError):
        score_c3a("{}", ["E"])


def test_sscs_exact_null_and_skill_object_parameter_dependency():
    reference = {
        "skill": "INSERT",
        "object": "tube_1",
        "parameter": {"target": "rack_1"},
    }
    assert score_c3b(json.dumps(reference), [reference])["score"] == 1
    wrong_skill = score_c3b(json.dumps({**reference, "skill": "POUR"}), [reference])
    assert wrong_skill["object"] == 1 and wrong_skill["parameter"] == 0
    assert wrong_skill["score"] == pytest.approx(1 / 3)
    wrong_object = score_c3b(json.dumps({**reference, "object": "tube_2"}), [reference])
    assert wrong_object["parameter"] == 0 and wrong_object["score"] == pytest.approx(
        1 / 3
    )
    wrong_parameter = score_c3b(
        json.dumps({**reference, "parameter": {"target": "rack_2"}}), [reference]
    )
    assert wrong_parameter["score"] == pytest.approx(2 / 3)
    finish = {"skill": "FINISH", "object": None, "parameter": None}
    assert score_c3b(json.dumps(finish), [finish])["score"] == 1
    assert (
        score_c3b(json.dumps({**finish, "parameter": "invented"}), [finish])[
            "parameter"
        ]
        == 0
    )


def test_sscs_never_assembles_components_from_different_reference_actions():
    references = [
        {"skill": "PICK", "object": "cup_1", "parameter": None},
        {"skill": "PLACE", "object": "bottle_1", "parameter": "tray_1"},
    ]
    candidate = {"skill": "PICK", "object": "bottle_1", "parameter": "tray_1"}
    result = score_c3b(json.dumps(candidate), references)
    assert result["score"] == pytest.approx(1 / 3)
    assert result["parameter"] == 0
    assert result["reference_index"] == 0  # stable complete-reference tie break
    assert len(result["reference_scores"]) == 2


def test_sscs_only_declared_scoped_half_credit_changes_exact_v1():
    reference = {
        "skill": "INSERT",
        "object": "tube_1",
        "parameter": {"target": "rack_1"},
    }
    candidate = {**reference, "object": "tube_part"}
    strict = score_c3b(json.dumps(candidate), [reference])
    assert strict["scorer_revision"] == STRICT_SCORER and strict["object"] == 0
    rule = {
        "reference_action": reference,
        "component": "object",
        "prediction": "tube_part",
        "score": 0.5,
    }
    partial = score_c3b(json.dumps(candidate), [reference], partial_credit=[rule])
    assert partial["scorer_revision"] == PARTIAL_SCORER
    assert partial["object"] == 0.5 and partial["score"] == pytest.approx(2.5 / 3)
    assert partial["scoring_policy_sha256"] != strict["scoring_policy_sha256"]
    wrong_skill = score_c3b(
        json.dumps({**candidate, "skill": "PLACE"}), [reference], partial_credit=[rule]
    )
    assert wrong_skill["parameter"] == 0
    with pytest.raises(ProcessContractError):
        score_c3b("{}", [reference], partial_credit=[{**rule, "component": "skill"}])
    with pytest.raises(ProcessContractError):
        score_c3b(
            "{}",
            [reference],
            partial_credit=[
                {**rule, "reference_action": {**reference, "skill": "PLACE"}}
            ],
        )


@pytest.mark.parametrize(
    "answer",
    (
        "{}",
        "[]",
        "",
        '```json\n{"current_stage":"S1"}\n```',
        '{"current_stage":"S0","current_stage":"S1"}',
        '{"current_stage":NaN}',
        '{"current_stage":"S1","segments":[]}',
    ),
)
def test_invalid_normal_stage_output_is_zero_without_query_retry(answer):
    result = score_c2(answer, "S1", ["S0", "S1"])
    assert result["status"] == "scored" and result["score"] == 0
    assert result["format_compliant"] is False


def test_provider_failure_is_null_but_normal_empty_answer_is_zero():
    result = score_c2(None, "S1", ["S0", "S1"], answer_status="infrastructure_missing")
    assert result["score"] is None and result["format_compliant"] is None
    assert score_c2(None, "S1", ["S0", "S1"])["score"] == 0
    with pytest.raises(ProcessContractError):
        score_c3a("{}", ["A"], answer_status="invented_status")


def test_boolean_parameter_does_not_equal_integer_and_evaluator_errors_raise():
    reference = {"skill": "PRESS", "object": "button_1", "parameter": 1}
    assert (
        score_c3b(json.dumps({**reference, "parameter": True}), [reference])[
            "parameter"
        ]
        == 0
    )
    with pytest.raises(ProcessContractError):
        score_c3b("{}", [])
    with pytest.raises(ProcessContractError):
        score_c3b("{}", [{**reference, "legal": True}])
    invalid = score_c3b(
        json.dumps({**reference, "second_action": reference}), [reference]
    )
    assert invalid["score"] == 0 and invalid["candidate_invalid"] is True
