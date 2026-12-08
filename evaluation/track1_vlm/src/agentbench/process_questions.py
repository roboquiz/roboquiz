"""Public-only deferred process questions and pure, versioned item scoring.

There are no filesystem, simulator or provider calls here. Builders receive an
explicit public prefix; private references are accepted only by score functions.
Task vocabularies and checkpoint selection are data supplied by the caller.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import PurePosixPath

from .storage import fingerprint

VERSION = "agentbench.process-vqa.v1"
STRICT_SCORER = "agentbench.process-scoring.strict.v1"
PARTIAL_SCORER = "agentbench.process-scoring.declared-partial.v1"
PREFIX_SCHEMA = "agentbench.process-prefix.v1"
SAMPLED_HISTORY_POLICY = "sampled_visual_observer.v1"
HISTORY_POLICIES = {
    "native_observer_prefix": "Three views and all confirmed 14D actions through cutoff.",
    SAMPLED_HISTORY_POLICY: "At most six past head views and three current views; no low-level actions. Identity anchors are oracle-assisted projected centres, not visibility assertions.",
}
OBSERVED_EVENT_POLICY = {
    "kind": "measured_button_actuation.v1",
    "press": "Strict transition from any joint ratio > 0.95 to any ratio < 0.5, with hysteresis through the middle band.",
    "release": "Measured joint ratio > 0.9; rearming for another press requires > 0.95.",
    "initial": "An initial low button is not counted as a press.",
    "scope": "Measured actuation assistance only; no required count, native query count, reward or stage is supplied.",
}
TEMPLATES = {
    "C2": "Based on the task instruction, the provided stage definitions, and the ordered visual history up to this checkpoint, which stage is currently active? Return exactly one stage ID from the provided stage vocabulary.",
    "C3A": "Given the task goal and the ordered visual history up to this checkpoint, select one candidate high-level action that is a valid next step in the current state. Return exactly one action ID.",
    "C3B": "Given the task goal, the ordered visual history up to this checkpoint, the operator definitions, and the public object catalogue, generate one valid next high-level action. Return exactly one JSON object with skill, object, and parameter.",
}
RESPONSE_CONTRACT = {
    "format": "Exactly one JSON object, without a code fence or explanation.",
    "cutoff": "Use only the supplied evidence at or before the checkpoint.",
    "independence": "Each question is answered in a fresh observer context; other process answers and the initial model plan are absent.",
    "scope": "C2 identifies one current stage. C3 chooses or generates one next action, never a remaining plan.",
}
CAMERAS = {"cam_head", "cam_left_wrist", "cam_right_wrist"}
CLOCK_KEYS = {
    "native_control_dt",
    "nominal_time_seconds",
    "actual_sim_time_seconds",
    "actual_physics_step_index",
    "episode_actual_time_seconds",
}
MEASUREMENT_KEYS = {
    "coordinate_frame",
    "position_unit",
    "quaternion_order",
    "axis_convention",
    "cameras",
    "robot_measured_state",
    "table_plane",
    "camera_convention",
}
CAMERA_KEYS = {
    "intrinsic_matrix",
    "T_environment_camera_opencv",
    "image_shape_hwc",
    "distortion_coefficients",
    "image_sha256",
}
ROBOT_KEYS = {
    f"{arm}_{field}"
    for arm in ("left", "right")
    for field in ("arm_joint_state", "ee_joint_state", "arm_ee_pose")
}
# Keep the legacy answer-protocol fingerprint stable.  Goal observations have
# their own capture protocol, frozen by the source/capture contract, and must
# supply this complete, typed extension rather than arbitrary robot metadata.
GOAL_ROBOT_REQUIRED_KEYS = {
    *(
        f"{arm}_{field}"
        for arm in ("left", "right")
        for field in ("actual_finger_joints_m", "native_drive_target_finger_joints_m")
    ),
    "legacy_native_gripper_control_feedback",
    "legacy_gripper_feedback_semantics",
}
GOAL_ROBOT_OPTIONAL_KEYS = {
    "left_gripper_opening_command",
    "right_gripper_opening_command",
    "physical_gripper_measurement_semantics",
}
GOAL_ROBOT_KEYS = ROBOT_KEYS | GOAL_ROBOT_REQUIRED_KEYS | GOAL_ROBOT_OPTIONAL_KEYS
LEGACY_GRIPPER_FEEDBACK_SEMANTICS = (
    "normalized native prev_control position after low-level rate limiting; "
    "neither issued model intent nor physical measurement"
)
PHYSICAL_GRIPPER_MEASUREMENT_SEMANTICS = (
    "actual finger joint displacement in metres and primary-joint normalized "
    "opening; neither contact state nor measured fingertip gap"
)
PARAMETER_SCHEMA_KEYS = {
    "type",
    "enum",
    "const",
    "properties",
    "required",
    "additionalProperties",
    "items",
    "oneOf",
    "anyOf",
    "minItems",
    "maxItems",
    "minimum",
    "maximum",
    "description",
}
PROTOCOL_SHA256 = fingerprint(
    {
        "version": VERSION,
        "templates": TEMPLATES,
        "response_contract": RESPONSE_CONTRACT,
        "prefix_schema": PREFIX_SCHEMA,
        "public_clock_fields": sorted(CLOCK_KEYS),
        "public_measurement_fields": sorted(MEASUREMENT_KEYS),
        "public_camera_fields": sorted(CAMERA_KEYS),
        "public_robot_fields": sorted(ROBOT_KEYS),
        "parameter_schema_keywords": sorted(PARAMETER_SCHEMA_KEYS),
        "history_policies": HISTORY_POLICIES,
        "observed_event_policy": OBSERVED_EVENT_POLICY,
    }
)


class ProcessContractError(ValueError):
    """Invalid evaluator/public-input contract, rather than a candidate miss."""


def _keys(value, allowed, required=()):
    if (
        not isinstance(value, dict)
        or set(value) - set(allowed)
        or not set(required) <= set(value)
    ):
        raise ProcessContractError("unexpected_or_missing_contract_fields")


def _text(value):
    if not isinstance(value, str) or not value.strip():
        raise ProcessContractError("nonempty_text_required")


def _integer(value):
    if type(value) is not int or value < 0:
        raise ProcessContractError("nonnegative_integer_required")


def _finite_json(value):
    """Reject non-JSON values, non-string map keys and nonfinite measurements."""
    if value is None or type(value) in (str, bool, int):
        return
    if type(value) is float and math.isfinite(value):
        return
    if isinstance(value, list):
        for item in value:
            _finite_json(item)
        return
    if isinstance(value, dict) and all(type(key) is str for key in value):
        for item in value.values():
            _finite_json(item)
        return
    raise ProcessContractError("finite_json_required")


def _measurements(value):
    _keys(value, MEASUREMENT_KEYS)
    for key in MEASUREMENT_KEYS - {"cameras", "robot_measured_state", "table_plane"}:
        if key in value:
            _text(value[key])
    cameras = value.get("cameras", {})
    _keys(cameras, CAMERAS)
    for camera in cameras.values():
        _keys(camera, CAMERA_KEYS | {"rgb_array_sha256"})
        for key, size in (("intrinsic_matrix", 3), ("T_environment_camera_opencv", 4)):
            if key in camera:
                matrix = camera[key]
                if not isinstance(matrix, list) or len(matrix) != size:
                    raise ProcessContractError("calibration_matrix_shape")
                for row in matrix:
                    _numbers(row, size)
        if "image_shape_hwc" in camera:
            shape = camera["image_shape_hwc"]
            if (
                not isinstance(shape, list)
                or len(shape) != 3
                or any(type(v) is not int or v < 1 for v in shape)
            ):
                raise ProcessContractError("image_shape_required")
        if "distortion_coefficients" in camera:
            _numbers(camera["distortion_coefficients"])
        if "image_sha256" in camera:
            _digest(camera["image_sha256"])
        if "rgb_array_sha256" in camera:
            _digest(camera["rgb_array_sha256"])
    robot = value.get("robot_measured_state", {})
    _robot_measurements(robot)
    plane = value.get("table_plane")
    if plane is not None:
        _keys(
            plane, {"normal_environment", "offset_m", "point_environment_m", "equation"}
        )
        for key in ("normal_environment", "point_environment_m"):
            if key in plane:
                _numbers(plane[key], 3)
        if "offset_m" in plane and type(plane["offset_m"]) not in (int, float):
            raise ProcessContractError("numeric_plane_offset_required")
        if "equation" in plane:
            _text(plane["equation"])
    _finite_json(value)


def _robot_measurements(robot):
    """Validate the legacy vectors or the explicit goal physical/intent schema.

    This is public-input shape/meaning validation only. Physical provenance is
    established independently by process_evidence against immutable raw arrays.
    """
    _keys(robot, GOAL_ROBOT_KEYS)
    goal = bool(set(robot) - ROBOT_KEYS)
    if goal:
        _keys(robot, GOAL_ROBOT_KEYS, ROBOT_KEYS | GOAL_ROBOT_REQUIRED_KEYS)
    for key in set(robot) & ROBOT_KEYS:
        _numbers(
            robot[key],
            (
                7
                if key.endswith("arm_ee_pose")
                else 6 if key.endswith("arm_joint_state") else 1
            ),
        )
    if not goal:
        return
    for arm in ("left", "right"):
        _numbers(robot[f"{arm}_actual_finger_joints_m"], 2)
        drive = robot[f"{arm}_native_drive_target_finger_joints_m"]
        if drive is not None:
            _numbers(drive, 2)
    feedback = robot["legacy_native_gripper_control_feedback"]
    _keys(feedback, {"left", "right"}, {"left", "right"})
    for values in feedback.values():
        _numbers(values, 1)
    if robot["legacy_gripper_feedback_semantics"] != LEGACY_GRIPPER_FEEDBACK_SEMANTICS:
        raise ProcessContractError("goal_robot_measurement_semantics_invalid")
    commands = {"left_gripper_opening_command", "right_gripper_opening_command"}
    if set(robot) & commands:
        if (
            not commands <= set(robot)
            or "physical_gripper_measurement_semantics" not in robot
        ):
            raise ProcessContractError("goal_robot_intent_contract_incomplete")
        for key in commands:
            value = robot[key]
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or not 0 <= value <= 1
            ):
                raise ProcessContractError("goal_robot_gripper_command_invalid")
    if (
        "physical_gripper_measurement_semantics" in robot
        and robot["physical_gripper_measurement_semantics"]
        != PHYSICAL_GRIPPER_MEASUREMENT_SEMANTICS
    ):
        raise ProcessContractError("goal_robot_measurement_semantics_invalid")


def _numbers(values, length=None):
    if (
        not isinstance(values, list)
        or length is not None
        and len(values) != length
        or any(type(v) not in (int, float) for v in values)
    ):
        raise ProcessContractError("numeric_array_required")
    _finite_json(values)


def _digest(value):
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(c not in "0123456789abcdef" for c in value)
    ):
        raise ProcessContractError("image_sha256_required")


def validate_public_prefix(prefix):
    """Validate the PNG-export envelope without opening any referenced path.

    Complete confirmed actions are retained. Frames may be sampled, but must be
    ordered, unique, and include the cutoff. Unknown/private fields fail closed.
    """
    required = {
        "schema",
        "task_name",
        "episode_id",
        "cutoff_step",
        "instruction",
        "history_policy",
        "frames",
        "actions",
    }
    _keys(
        prefix,
        required | {"observed_events", "identity_catalogue", "observed_event_policy"},
        required,
    )
    if (
        prefix["schema"] != PREFIX_SCHEMA
        or prefix["history_policy"] not in HISTORY_POLICIES
    ):
        raise ProcessContractError("unsupported_public_prefix")
    for field in ("task_name", "episode_id", "instruction"):
        _text(prefix[field])
    cutoff = prefix["cutoff_step"]
    _integer(cutoff)
    frames, actions = prefix["frames"], prefix["actions"]
    sampled = prefix["history_policy"] == SAMPLED_HISTORY_POLICY
    if set(prefix) & {"observed_events", "identity_catalogue", "observed_event_policy"}:
        if not sampled or prefix.get("observed_event_policy") != OBSERVED_EVENT_POLICY:
            raise ProcessContractError("unsupported_observed_event_policy")
        ids = set(_validate_objects(prefix.get("identity_catalogue"), prefix))
        events = prefix.get("observed_events")
        if not isinstance(events, list):
            raise ProcessContractError("observed_events_required")
        previous = -1
        for event in events:
            _keys(
                event,
                {"step_id", "object_id", "event", "joint_ratios"},
                {"step_id", "object_id", "event", "joint_ratios"},
            )
            _integer(event["step_id"])
            if (
                not previous <= event["step_id"] <= cutoff
                or event["object_id"] not in ids
            ):
                raise ProcessContractError("causal_grounded_observed_events_required")
            if event["event"] not in {
                "initial_joint_state",
                "press",
                "release",
                "rearmed",
            }:
                raise ProcessContractError("unknown_observed_event")
            _numbers(event["joint_ratios"])
            if not event["joint_ratios"]:
                raise ProcessContractError("joint_ratio_measurements_required")
            previous = event["step_id"]
    if not isinstance(frames, list) or not frames or not isinstance(actions, list):
        raise ProcessContractError("prefix_frames_and_actions_required")
    steps = []
    for frame in frames:
        _keys(
            frame,
            {"step_id", "clock", "measurements", "images"},
            {"step_id", "clock", "measurements", "images"},
        )
        _integer(frame["step_id"])
        if frame["step_id"] > cutoff:
            raise ProcessContractError("future_frame")
        steps.append(frame["step_id"])
        _keys(frame["clock"], CLOCK_KEYS)
        _finite_json(frame["clock"])
        for field, value in frame["clock"].items():
            if value is None:
                continue
            if field == "actual_physics_step_index":
                _integer(value)
            elif type(value) not in (int, float):
                raise ProcessContractError("numeric_clock_required")
        _measurements(frame["measurements"])
        images = frame["images"]
        historical = sampled and frame["step_id"] < cutoff
        if not isinstance(images, list) or len(images) != (1 if historical else 3):
            raise ProcessContractError("three_camera_images_required")
        names = []
        for image in images:
            _keys(image, {"camera", "path", "sha256"}, {"camera", "path", "sha256"})
            names.append(
                "cam_head" if image["camera"] == "cam_high" else image["camera"]
            )
            path, digest = image["path"], image["sha256"]
            if not isinstance(path, str) or not path or "\\" in path:
                raise ProcessContractError("relative_png_path_required")
            parsed = PurePosixPath(path)
            if (
                parsed.is_absolute()
                or ".." in parsed.parts
                or parsed.suffix.lower() != ".png"
            ):
                raise ProcessContractError("relative_png_path_required")
            _digest(digest)
        if set(names) != ({"cam_head"} if historical else CAMERAS):
            raise ProcessContractError("three_distinct_camera_views_required")
    if steps != sorted(set(steps)) or steps[-1] != cutoff:
        raise ProcessContractError("ordered_frames_including_cutoff_required")
    if sampled:
        if actions or len(frames) > 7:
            raise ProcessContractError("sampled_visual_budget_exceeded")
        return copy.deepcopy(prefix)
    for expected, action in enumerate(actions, 1):
        _keys(action, {"step_id", "executed_action"}, {"step_id", "executed_action"})
        if type(action["step_id"]) is not int or action["step_id"] != expected:
            raise ProcessContractError("confirmed_action_sequence_required")
        values = action["executed_action"]
        if (
            not isinstance(values, list)
            or len(values) != 14
            or any(type(v) not in (int, float) for v in values)
        ):
            raise ProcessContractError("finite_14d_action_required")
        _finite_json(values)
    if len(actions) != cutoff:
        raise ProcessContractError("all_confirmed_actions_through_cutoff_required")
    return copy.deepcopy(prefix)


def _question(kind, public_prefix, checkpoint_id, extra, schema):
    _text(checkpoint_id)
    question = {
        "schema": "agentbench.process-question.v1",
        "answer_protocol_version": VERSION,
        "answer_protocol_sha256": PROTOCOL_SHA256,
        "public_evidence_schema_id": PREFIX_SCHEMA,
        "question_type": kind,
        "dimension": "vlm.C2" if kind == "C2" else "vlm.C3",
        "checkpoint_id": checkpoint_id,
        "question_en": TEMPLATES[kind],
        "public_evidence": validate_public_prefix(public_prefix),
        "response_contract": copy.deepcopy(RESPONSE_CONTRACT),
        "answer_schema": schema,
        **copy.deepcopy(extra),
    }
    question["public_input_sha256"] = fingerprint(question)
    return question


def _object_schema(properties):
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def _ids(values):
    if not isinstance(values, (list, tuple)) or not values:
        raise ProcessContractError("nonempty_vocabulary_required")
    for value in values:
        _text(value)
    if len(set(values)) != len(values):
        raise ProcessContractError("unique_vocabulary_required")
    return list(values)


def build_c2_question(public_prefix, checkpoint_id, stage_definitions):
    if not isinstance(stage_definitions, list):
        raise ProcessContractError("stage_definitions_required")
    for stage in stage_definitions:
        _keys(stage, {"stage_id", "description"}, {"stage_id", "description"})
        _text(stage["description"])
    ids = _ids([stage["stage_id"] for stage in stage_definitions])
    schema = _object_schema({"current_stage": {"type": "string", "enum": ids}})
    return _question(
        "C2",
        public_prefix,
        checkpoint_id,
        {
            "task_category": public_prefix["task_name"],
            "stage_definitions": stage_definitions,
        },
        schema,
    )


def _action(value):
    _keys(value, {"skill", "object", "parameter"}, {"skill", "object", "parameter"})
    _text(value["skill"])
    if value["object"] is not None:
        _text(value["object"])
    _finite_json(value["parameter"])


def build_c3a_question(
    public_prefix, checkpoint_id, candidate_actions, public_objects=None
):
    if not isinstance(candidate_actions, list) or len(candidate_actions) != 4:
        raise ProcessContractError("four_candidates_required")
    ids = []
    for candidate in candidate_actions:
        _keys(
            candidate,
            {"action_id", "description", "skill", "object", "parameter"},
            {"action_id", "description", "skill", "object", "parameter"},
        )
        ids.append(candidate["action_id"])
        _text(candidate["description"])
        _action({key: candidate[key] for key in ("skill", "object", "parameter")})
    if ids != ["A", "B", "C", "D"]:
        raise ProcessContractError("candidate_ids_must_be_A_B_C_D")
    schema = _object_schema({"action_id": {"type": "string", "enum": ids}})
    extra = {"candidate_actions": candidate_actions}
    if public_objects is not None:
        _validate_objects(public_objects, public_prefix)
        extra["public_objects"] = public_objects
    return _question(
        "C3A",
        public_prefix,
        checkpoint_id,
        extra,
        schema,
    )


def _parameter_schema(schema):
    _keys(schema, PARAMETER_SCHEMA_KEYS)
    _finite_json(schema)
    types = {"null", "boolean", "integer", "number", "string", "array", "object"}
    declared = []
    if not set(schema) & {"type", "const", "enum", "oneOf", "anyOf"}:
        raise ProcessContractError("explicit_parameter_type_required")
    if "type" in schema:
        declared = (
            schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        )
        if not declared or any(
            not isinstance(t, str) or t not in types for t in declared
        ):
            raise ProcessContractError("unsupported_parameter_type")
        if len(set(declared)) != len(declared):
            raise ProcessContractError("duplicate_parameter_type")
    if "enum" in schema and (
        not isinstance(schema["enum"], list) or not schema["enum"]
    ):
        raise ProcessContractError("nonempty_parameter_enum_required")
    if "enum" in schema:
        values = schema["enum"]
        if any(
            _equal(value, other)
            for i, value in enumerate(values)
            for other in values[:i]
        ):
            raise ProcessContractError("unique_parameter_enum_required")
        if "const" in schema and not any(
            _equal(schema["const"], value) for value in values
        ):
            raise ProcessContractError("parameter_const_outside_enum")
    constrained = schema.get("enum", []) + (
        [schema["const"]] if "const" in schema else []
    )
    if declared and any(
        not any(_json_type(value, name) for name in declared) for value in constrained
    ):
        raise ProcessContractError("parameter_value_outside_declared_type")
    if "description" in schema:
        _text(schema["description"])
    if "object" in declared and (
        "properties" not in schema or schema.get("additionalProperties") is not False
    ):
        raise ProcessContractError("closed_parameter_objects_required")
    if "array" in declared and "items" not in schema:
        raise ProcessContractError("typed_array_items_required")
    if "additionalProperties" in schema and schema["additionalProperties"] is not False:
        raise ProcessContractError("closed_parameter_objects_required")
    if "properties" in schema:
        if "object" not in declared:
            raise ProcessContractError("typed_parameter_object_required")
        if not isinstance(schema["properties"], dict):
            raise ProcessContractError("parameter_properties_required")
        for key, value in schema["properties"].items():
            _text(key)
            _parameter_schema(value)
    if "required" in schema:
        fields = schema["required"]
        if (
            not isinstance(fields, list)
            or any(not isinstance(field, str) for field in fields)
            or len(set(fields)) != len(fields)
            or not set(fields) <= set(schema.get("properties", {}))
        ):
            raise ProcessContractError("invalid_required_parameter_fields")
    if "items" in schema:
        if "array" not in declared:
            raise ProcessContractError("typed_parameter_array_required")
        _parameter_schema(schema["items"])
    for lo, hi, required_types in (
        ("minimum", "maximum", {"number", "integer"}),
        ("minItems", "maxItems", {"array"}),
    ):
        if set(schema) & {lo, hi} and not set(declared) & required_types:
            raise ProcessContractError("constraint_requires_matching_parameter_type")
        for key in (lo, hi):
            if key in schema:
                value = schema[key]
                if lo == "minItems":
                    _integer(value)
                elif type(value) not in (int, float):
                    raise ProcessContractError("numeric_parameter_constraint_required")
        if lo in schema and hi in schema and schema[lo] > schema[hi]:
            raise ProcessContractError("contradictory_parameter_range")
    for key in ("oneOf", "anyOf"):
        if key in schema:
            if not isinstance(schema[key], list) or not schema[key]:
                raise ProcessContractError("parameter_alternatives_required")
            for value in schema[key]:
                _parameter_schema(value)


def _json_type(value, name):
    if name == "null":
        return value is None
    if name == "boolean":
        return type(value) is bool
    if name == "number":
        return type(value) in (int, float)
    if name == "integer":
        return type(value) is int or type(value) is float and value.is_integer()
    if name == "string":
        return type(value) is str
    return isinstance(value, list if name == "array" else dict)


def _validate_objects(public_objects, public_prefix):
    if not isinstance(public_objects, list):
        raise ProcessContractError("object_catalogue_required")
    for obj in public_objects:
        _keys(
            obj,
            {"object_id", "description", "first_seen_step"},
            {"object_id", "description"},
        )
        _text(obj["description"])
        if "first_seen_step" in obj:
            _integer(obj["first_seen_step"])
            if obj["first_seen_step"] > public_prefix["cutoff_step"]:
                raise ProcessContractError("future_public_object")
    object_ids = (
        _ids([obj["object_id"] for obj in public_objects]) if public_objects else []
    )
    return object_ids


def build_c3b_question(public_prefix, checkpoint_id, operators, public_objects):
    if not isinstance(operators, list):
        raise ProcessContractError("operator_catalogue_required")
    object_ids = _validate_objects(public_objects, public_prefix)
    alternatives, skills = [], []
    for operator in operators:
        _keys(
            operator,
            {"skill", "description", "object_mode", "parameter_schema"},
            {"skill", "description", "object_mode", "parameter_schema"},
        )
        _text(operator["description"])
        skills.append(operator["skill"])
        mode = operator["object_mode"]
        if mode not in ("required", "none") or mode == "required" and not object_ids:
            raise ProcessContractError("invalid_operator_object_mode")
        _parameter_schema(operator["parameter_schema"])
        alternatives.append(
            _object_schema(
                {
                    "skill": {"const": operator["skill"]},
                    "object": (
                        {"type": "string", "enum": object_ids}
                        if mode == "required"
                        else {"type": "null"}
                    ),
                    "parameter": copy.deepcopy(operator["parameter_schema"]),
                }
            )
        )
    _ids(skills)
    return _question(
        "C3B",
        public_prefix,
        checkpoint_id,
        {"operators": operators, "public_objects": public_objects},
        {"oneOf": alternatives},
    )


def _equal(left, right):
    if type(left) is bool or type(right) is bool:
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return set(left) == set(right) and all(
            _equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _equal(a, b) for a, b in zip(left, right)
        )
    return (
        type(left) is type(right)
        and left == right
        or type(left) in (int, float)
        and type(right) in (int, float)
        and left == right
    )


def _answer(answer_text, answer_status, metric, fields, revision=STRICT_SCORER):
    base = {
        "schema": "agentbench.process-item-score.v1",
        "scorer_revision": revision,
        "metric": metric,
    }
    if answer_status == "infrastructure_missing":
        return None, {
            **base,
            "status": "infrastructure_missing",
            "score": None,
            "format_compliant": None,
        }
    if answer_status != "normal":
        raise ProcessContractError("unknown_answer_status")

    def pairs(rows):
        result = {}
        for key, value in rows:
            if key in result:
                raise ValueError("duplicate_key")
            result[key] = value
        return result

    try:
        if not isinstance(answer_text, str) or len(answer_text) > 262144:
            raise ValueError("invalid_answer_text")
        value = json.loads(answer_text, object_pairs_hook=pairs)
        _finite_json(value)
        _keys(value, fields, fields)
    except (ValueError, TypeError, RecursionError):
        return None, {
            **base,
            "status": "scored",
            "score": 0.0,
            "format_compliant": False,
            "candidate_invalid": True,
            "reason": "invalid_json_or_response_fields",
        }
    return value, {
        **base,
        "status": "scored",
        "format_compliant": True,
        "answer_sha256": fingerprint(answer_text),
    }


def score_c2(answer_text, correct_stage_id, stage_ids, *, answer_status="normal"):
    ids = _ids(stage_ids)
    if correct_stage_id not in ids:
        raise ProcessContractError("reference_stage_outside_vocabulary")
    value, result = _answer(
        answer_text, answer_status, "stage_accuracy", {"current_stage"}
    )
    if value is None:
        return {
            **result,
            "reference_stage_id": correct_stage_id,
            "predicted_stage_id": None,
        }
    predicted = value["current_stage"]
    valid = isinstance(predicted, str) and predicted in ids
    return {
        **result,
        "score": float(valid and predicted == correct_stage_id),
        "format_compliant": valid,
        "reference_stage_id": correct_stage_id,
        "predicted_stage_id": predicted if valid else None,
    }


def score_c3a(answer_text, legal_action_ids, *, answer_status="normal"):
    legal = _ids(legal_action_ids)
    if not set(legal) <= {"A", "B", "C", "D"}:
        raise ProcessContractError("reference_action_outside_candidates")
    value, result = _answer(
        answer_text, answer_status, "next_action_accuracy", {"action_id"}
    )
    if value is None:
        return result
    predicted = value["action_id"]
    valid = isinstance(predicted, str) and predicted in ("A", "B", "C", "D")
    return {
        **result,
        "score": float(valid and predicted in legal),
        "format_compliant": valid,
        "random_baseline": len(legal) / 4,
    }


def score_c3b(answer_text, references, *, partial_credit=(), answer_status="normal"):
    """Max SSCS over whole references; only explicitly declared partial matches.

    Each optional 0.5 rule names the complete reference action, a component
    (object/parameter), and the exact predicted component. No alias, proximity,
    weak equivalence or numerical tolerance is guessed by this scorer.
    """
    if not isinstance(references, (list, tuple)) or not references:
        raise ProcessContractError("complete_action_references_required")
    for reference in references:
        _action(reference)
    if not isinstance(partial_credit, (list, tuple)):
        raise ProcessContractError("declared_partial_rules_required")
    for rule in partial_credit:
        _keys(
            rule,
            {"reference_action", "component", "prediction", "score"},
            {"reference_action", "component", "prediction", "score"},
        )
        _action(rule["reference_action"])
        if (
            rule["component"] not in ("object", "parameter")
            or type(rule["score"]) not in (int, float)
            or rule["score"] != 0.5
        ):
            raise ProcessContractError("only_declared_half_credit_components_allowed")
        _finite_json(rule["prediction"])
        if not any(
            _equal(rule["reference_action"], reference) for reference in references
        ):
            raise ProcessContractError("partial_rule_reference_outside_contract")
    revision = PARTIAL_SCORER if partial_credit else STRICT_SCORER
    value, result = _answer(
        answer_text,
        answer_status,
        "single_step_component_score",
        {"skill", "object", "parameter"},
        revision,
    )
    result["scoring_policy_sha256"] = fingerprint(
        {
            "revision": revision,
            "references": list(references),
            "partial_credit": list(partial_credit),
        }
    )
    if value is None:
        return result
    try:
        _action(value)
    except ProcessContractError:
        return {
            **result,
            "score": 0.0,
            "format_compliant": False,
            "candidate_invalid": True,
            "reason": "invalid_action_structure",
        }
    variants = []
    for index, reference in enumerate(references):
        components = {"skill": float(_equal(value["skill"], reference["skill"]))}
        for component in ("object", "parameter"):
            components[component] = float(
                _equal(value[component], reference[component])
            )
            if not components[component] and any(
                rule["component"] == component
                and _equal(rule["reference_action"], reference)
                and _equal(rule["prediction"], value[component])
                for rule in partial_credit
            ):
                components[component] = 0.5
        if components["skill"] == 0 or components["object"] == 0:
            components["parameter"] = 0.0
        variants.append(
            {
                **components,
                "score": sum(components.values()) / 3,
                "reference_index": index,
            }
        )
    best = max(variants, key=lambda row: (row["score"], -row["reference_index"]))
    return {**result, **best, "reference_scores": variants}
