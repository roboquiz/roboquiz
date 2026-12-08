"""Verify recorded process evidence and read causal public trajectory prefixes.

This module has no simulator, control, provider or task-predicate imports. Source
recordings stay immutable; prefix materialization belongs in a new derivative.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from .process_questions import (
    GOAL_ROBOT_REQUIRED_KEYS,
    ROBOT_KEYS,
    ProcessContractError,
    _robot_measurements,
)
from .storage import file_sha, read_json, verify_directory, write_new

FRAME_SCHEMA = "agentbench.process-frame.v1"
CONTRACT_SCHEMA = "agentbench.process-capture-contract.v1"
RECEIPT_SCHEMA = "agentbench.process-verification.v1"
PREFIX_SCHEMA = "agentbench.process-prefix.v1"
GOAL_PHYSICAL_SCHEMA = "agentbench.goal-physical-observation.v1"
CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
CAMERA_NAMES = {"cam_high": "cam_head", **{c: c for c in CAMERAS[1:]}}
RECEIPT_NAME = "process_evidence_verification.json"
CAPTURE_STATUSES = {"captured", "unavailable", "not_applicable", "unverified"}
CORE_CHANNELS = {
    "observation",
    "truth",
    "measurements",
    "reward_observer",
    "reward_state",
    "object_metadata",
}


class ProcessEvidenceInvalid(RuntimeError):
    category = "process_evidence_invalid"


def _fail(reason):
    raise ProcessEvidenceInvalid(reason)


def _json(path):
    try:
        value = read_json(path)
    except (OSError, ValueError, TypeError):
        _fail("process_metadata_missing_or_invalid")
    if not isinstance(value, dict):
        _fail("process_metadata_missing_or_invalid")
    return value


def _path(root, relative):
    if not isinstance(relative, str) or not relative:
        _fail("process_evidence_path_invalid")
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts or str(path) != relative:
        _fail("process_evidence_path_invalid")
    candidate = root / path
    try:
        if any(p.is_symlink() for p in (candidate, *candidate.parents)):
            _fail("process_evidence_path_symlink")
        resolved = candidate.resolve(strict=True)
        if not resolved.is_relative_to(root.resolve()) or not resolved.is_file():
            _fail("process_evidence_path_invalid")
    except (OSError, ValueError):
        _fail("process_evidence_path_missing_or_invalid")
    return candidate


def _bound_file(root, descriptor, *, expected=None):
    if not isinstance(descriptor, dict):
        _fail("process_evidence_descriptor_invalid")
    relative = descriptor.get("path")
    path = _path(root, relative)
    if expected is not None and relative != expected:
        _fail("process_evidence_path_mapping_invalid")
    digest = descriptor.get("sha256")
    if not isinstance(digest, str) or file_sha(path) != digest:
        _fail("process_evidence_checksum_mismatch")
    return path


def _finite_array(value, shape, reason):
    try:
        array = np.asarray(value)
        if (
            array.shape != shape
            or array.dtype.kind not in "iuf"
            or not np.isfinite(array).all()
        ):
            _fail(reason)
    except (TypeError, ValueError):
        _fail(reason)
    return array


def _observation(path):
    try:
        with np.load(path, allow_pickle=False) as archive:
            arrays = {
                key: archive[key]
                for key in (
                    *CAMERAS,
                    "states",
                    "eef_positions",
                    "eef_quaternions_wxyz",
                    "instruction",
                )
            }
    except (OSError, ValueError, KeyError, TypeError, EOFError, BadZipFile):
        _fail("process_observation_arrays_invalid")
    _finite_array(arrays["states"], (14,), "process_observation_arrays_invalid")
    _finite_array(arrays["eef_positions"], (2, 3), "process_observation_arrays_invalid")
    quaternions = _finite_array(
        arrays["eef_quaternions_wxyz"], (2, 4), "process_observation_arrays_invalid"
    )
    if np.any(np.linalg.norm(quaternions, axis=1) <= 1e-8):
        _fail("process_observation_arrays_invalid")
    for camera in CAMERAS:
        value = arrays[camera]
        if (
            value.dtype != np.uint8
            or value.ndim != 3
            or value.shape[-1] != 3
            or min(value.shape[:2]) < 1
        ):
            _fail("process_observation_arrays_invalid")
    instruction = arrays["instruction"]
    if instruction.shape != () or instruction.dtype.kind not in "US":
        _fail("process_observation_arrays_invalid")
    value = instruction.item()
    if isinstance(value, bytes):
        try:
            value = value.decode("utf-8")
        except UnicodeError:
            _fail("process_observation_arrays_invalid")
    arrays["instruction"] = value
    return arrays


def _goal_physical_source(root, descriptor, episode_id, step):
    """Load raw robot getters bound to this exact native observation tick.

    The sidecar is written independently of the calibration JSON. It is private
    evidence, never an extra public field or a substitute for an action ACK.
    """
    reason = "process_goal_physical_source_invalid"
    if (
        not isinstance(descriptor, dict)
        or set(descriptor) != {"schema", "path", "sha256"}
        or descriptor.get("schema") != GOAL_PHYSICAL_SCHEMA
    ):
        _fail(reason)
    path = _bound_file(
        root,
        descriptor,
        expected=f"private/process_robot_state/step-{step:06d}.npz",
    )
    fields = {
        "schema",
        "episode_id",
        "native_step_id",
        "arm_joint_positions_rad",
        "finger_joint_positions_m",
        "eef_poses_environment_wxyz",
        "gripper_scale_m",
        "gripper_move_sign",
        "finger_joint_drive_targets_m",
        "drive_target_available",
    }
    try:
        with np.load(path, allow_pickle=False) as archive:
            if set(archive.files) != fields or len(archive.files) != len(fields):
                _fail(reason)
            source = {key: archive[key] for key in fields}
    except (OSError, ValueError, KeyError, TypeError, EOFError, BadZipFile):
        _fail(reason)
    for key, expected in (("schema", GOAL_PHYSICAL_SCHEMA), ("episode_id", episode_id)):
        value = source[key]
        if value.shape != () or value.dtype.kind != "U" or value.item() != expected:
            _fail("process_goal_physical_source_identity_invalid")
    native_step = source["native_step_id"]
    if (
        native_step.shape != ()
        or native_step.dtype.kind not in "iu"
        or native_step.item() != step
    ):
        _fail("process_goal_physical_source_identity_invalid")
    for key, shape in (
        ("arm_joint_positions_rad", (2, 6)),
        ("finger_joint_positions_m", (2, 2)),
        ("eef_poses_environment_wxyz", (2, 7)),
        ("gripper_scale_m", (2, 2)),
        ("finger_joint_drive_targets_m", (2, 2)),
    ):
        _finite_array(source[key], shape, reason)
    signs, available = source["gripper_move_sign"], source["drive_target_available"]
    scales = source["gripper_scale_m"]
    if (
        signs.shape != (2,)
        or signs.dtype.kind not in "iu"
        or not np.isin(signs, (-1, 1)).all()
        or available.shape != (2,)
        or available.dtype.kind != "b"
        or np.any(scales[:, 1] <= scales[:, 0])
        or np.any(
            np.linalg.norm(source["eef_poses_environment_wxyz"][:, 3:], axis=1) <= 1e-8
        )
        or np.any(source["finger_joint_drive_targets_m"][~available] != 0)
    ):
        _fail(reason)
    return source


def _calibration(measurements, arrays, physical=None):
    if (
        not isinstance(measurements, dict)
        or measurements.get("coordinate_frame") != "environment_origin"
        or measurements.get("position_unit") != "m"
        or measurements.get("quaternion_order") != "wxyz"
        or not isinstance(measurements.get("cameras"), dict)
        or set(measurements["cameras"]) != set(CAMERA_NAMES.values())
    ):
        _fail("process_dynamic_calibration_invalid")
    for camera in CAMERAS:
        value = measurements["cameras"][CAMERA_NAMES[camera]]
        if not isinstance(value, dict):
            _fail("process_dynamic_calibration_invalid")
        k = _finite_array(
            value.get("intrinsic_matrix"), (3, 3), "process_dynamic_calibration_invalid"
        )
        t = _finite_array(
            value.get("T_environment_camera_opencv"),
            (4, 4),
            "process_dynamic_calibration_invalid",
        )
        if (
            k[0, 0] <= 0
            or k[1, 1] <= 0
            or abs(np.linalg.det(k)) <= 1e-10
            or not np.allclose(t[3], [0, 0, 0, 1])
            or abs(np.linalg.det(t[:3, :3])) <= 1e-10
            or not isinstance(value.get("image_shape_hwc"), list)
            or any(type(n) is not int for n in value["image_shape_hwc"])
            or value["image_shape_hwc"] != list(arrays[camera].shape)
        ):
            _fail("process_dynamic_calibration_invalid")
        if (
            "rgb_array_sha256" in value
            and value["rgb_array_sha256"]
            != hashlib.sha256(
                np.ascontiguousarray(arrays[camera]).tobytes()
            ).hexdigest()
        ):
            _fail("process_dynamic_calibration_image_binding_invalid")
    robot = measurements.get("robot_measured_state")
    if not isinstance(robot, dict):
        _fail("process_dynamic_calibration_invalid")
    expected_robot = ROBOT_KEYS | (
        GOAL_ROBOT_REQUIRED_KEYS if physical is not None else set()
    )
    if set(robot) != expected_robot:
        _fail("process_dynamic_calibration_robot_binding_invalid")
    try:
        _robot_measurements(robot)
    except ProcessContractError:
        _fail("process_dynamic_calibration_robot_binding_invalid")
    for index, arm in enumerate(("left", "right")):
        state = _finite_array(
            robot.get(f"{arm}_arm_joint_state"),
            (6,),
            "process_dynamic_calibration_robot_binding_invalid",
        )
        gripper = _finite_array(
            robot.get(f"{arm}_ee_joint_state"),
            (1,),
            "process_dynamic_calibration_robot_binding_invalid",
        )
        pose = _finite_array(
            robot.get(f"{arm}_arm_ee_pose"),
            (7,),
            "process_dynamic_calibration_robot_binding_invalid",
        )
        if (
            not np.allclose(
                state, arrays["states"][index * 7 : index * 7 + 6], rtol=0, atol=1e-5
            )
            or (
                physical is None
                and not np.allclose(
                    gripper,
                    arrays["states"][index * 7 + 6 : index * 7 + 7],
                    rtol=0,
                    atol=1e-5,
                )
            )
            or not np.allclose(
                pose,
                np.r_[
                    arrays["eef_positions"][index],
                    arrays["eef_quaternions_wxyz"][index],
                ],
                rtol=0,
                atol=1e-5,
            )
        ):
            _fail("process_dynamic_calibration_robot_binding_invalid")
        if physical is not None:
            low, high = physical["gripper_scale_m"][index]
            primary = physical["finger_joint_positions_m"][index, 0]
            normalized = (
                (primary - low) / (high - low)
                if physical["gripper_move_sign"][index] == 1
                else (high - primary) / (high - low)
            )
            drive = robot[f"{arm}_native_drive_target_finger_joints_m"]
            available = physical["drive_target_available"][index]
            if (
                not np.allclose(
                    state, physical["arm_joint_positions_rad"][index], rtol=0, atol=1e-5
                )
                or not np.allclose(
                    pose,
                    physical["eef_poses_environment_wxyz"][index],
                    rtol=0,
                    atol=1e-5,
                )
                or not np.allclose(gripper, [normalized], rtol=0, atol=1e-5)
                or not np.allclose(
                    robot[f"{arm}_actual_finger_joints_m"],
                    physical["finger_joint_positions_m"][index],
                    rtol=0,
                    atol=1e-8,
                )
                or not np.allclose(
                    robot["legacy_native_gripper_control_feedback"][arm],
                    arrays["states"][index * 7 + 6 : index * 7 + 7],
                    rtol=0,
                    atol=1e-5,
                )
                or (
                    available
                    and (
                        drive is None
                        or not np.allclose(
                            drive,
                            physical["finger_joint_drive_targets_m"][index],
                            rtol=0,
                            atol=1e-8,
                        )
                    )
                )
                or (not available and drive is not None)
            ):
                _fail("process_dynamic_calibration_robot_physical_binding_invalid")


def _finite_json(value, depth=0):
    if depth > 32:
        _fail("process_task_signal_json_invalid")
    if value is None or type(value) in (str, bool, int):
        return
    if type(value) is float and math.isfinite(value):
        return
    if isinstance(value, list):
        for item in value:
            _finite_json(item, depth + 1)
        return
    if isinstance(value, dict) and all(isinstance(k, str) for k in value):
        for item in value.values():
            _finite_json(item, depth + 1)
        return
    _fail("process_task_signal_json_invalid")


def _clock(value, step):
    if not isinstance(value, dict):
        _fail("process_clock_invalid")
    dt = value.get("native_control_dt")
    nominal = value.get("nominal_time_seconds")
    if (
        type(dt) not in (int, float)
        or not math.isfinite(dt)
        or dt <= 0
        or type(nominal) not in (int, float)
        or not math.isfinite(nominal)
        or not math.isclose(nominal, step * dt, rel_tol=1e-8, abs_tol=1e-8)
    ):
        _fail("process_clock_invalid")
    for key in ("actual_sim_time_seconds", "episode_actual_time_seconds"):
        actual = value.get(key)
        if actual is not None and (
            type(actual) not in (int, float) or not math.isfinite(actual)
        ):
            _fail("process_clock_invalid")
    index = value.get("actual_physics_step_index")
    if index is not None and (type(index) is not int or index < 0):
        _fail("process_clock_invalid")
    if (value.get("actual_sim_time_seconds") is None) != (index is None):
        _fail("process_clock_invalid")


def _capabilities(value, required):
    if not isinstance(value, dict):
        _fail("process_capabilities_invalid")
    for key, channel in value.items():
        if (
            not isinstance(key, str)
            or not isinstance(channel, dict)
            or type(channel.get("required")) is not bool
            or channel.get("status") not in CAPTURE_STATUSES
        ):
            _fail("process_capabilities_invalid")
        if channel["required"] and channel["status"] != "captured":
            _fail("process_required_channel_missing")
    for key in required:
        channel = value.get(key)
        if (
            not isinstance(channel, dict)
            or channel.get("required") is not True
            or channel.get("status") != "captured"
        ):
            _fail("process_required_channel_missing")
    return [
        key
        for key, channel in value.items()
        if channel["status"] in ("unavailable", "unverified")
    ]


def _particles(root, value):
    if not isinstance(value, list):
        _fail("process_particles_invalid")
    captured = []
    labels = set()
    for item in value:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("label"), str)
            or item["label"] in labels
            or item.get("status") not in ("captured", "unavailable")
        ):
            _fail("process_particles_invalid")
        labels.add(item["label"])
        if item["status"] == "unavailable":
            continue
        if (
            item.get("kind") not in ("Garment", "Fluid")
            or type(item.get("backend_verified")) is not bool
            or not isinstance(item.get("source"), str)
        ):
            _fail("process_particles_invalid")
        path = _bound_file(root, item)
        try:
            with np.load(path, allow_pickle=False) as archive:
                positions = archive[item["array"]]
        except (OSError, ValueError, TypeError, KeyError, EOFError, BadZipFile):
            _fail("process_particles_invalid")
        if (
            positions.ndim != 2
            or positions.shape[1] != 3
            or positions.shape[0] < 1
            or positions.dtype.kind not in "iuf"
            or not np.isfinite(positions).all()
            or item.get("coordinate_frame") not in ("world", "native_fluid_local")
        ):
            _fail("process_particles_invalid")
        if "shape" in item and item["shape"] != list(positions.shape):
            _fail("process_particles_invalid")
        if "dtype" in item and item["dtype"] != str(positions.dtype):
            _fail("process_particles_invalid")
        if item.get("kind") == "Fluid":
            _finite_array(
                item.get("init_pos"), (3,), "process_particles_transform_invalid"
            )
            _finite_array(
                item.get("init_ori"), (4,), "process_particles_transform_invalid"
            )
        captured.append({"path": item["path"], "sha256": item["sha256"]})
    return captured


_SENSOR_CHANNELS = {
    "depth",
    "distance_to_camera",
    "distance_to_image_plane",
    "instance_segmentation",
    "instance_id_segmentation",
    "semantic_segmentation",
    "normals",
    "motion_vectors",
}


def _sensor_metadata(value, depth=0):
    if depth > 20:
        _fail("process_extra_sensor_metadata_invalid")
    if value is None or type(value) in (str, bool, int):
        return
    if type(value) is float and math.isfinite(value):
        return
    if isinstance(value, dict) and all(isinstance(k, str) for k in value):
        for item in value.values():
            _sensor_metadata(item, depth + 1)
        return
    if isinstance(value, list):
        for item in value:
            _sensor_metadata(item, depth + 1)
        return
    _fail("process_extra_sensor_metadata_invalid")


def _extra_sensors(root, value, episode_id, step):
    if not isinstance(value, list):
        _fail("process_extra_sensors_invalid")
    records, keys = [], set()
    for item in value:
        if not isinstance(item, dict):
            _fail("process_extra_sensors_invalid")
        key = (item.get("camera"), item.get("channel"))
        if (
            not isinstance(key[0], str)
            or key[1] not in _SENSOR_CHANNELS
            or key in keys
            or item.get("episode_id") != episode_id
            or type(item.get("native_step_id")) is not int
            or item["native_step_id"] != step
            or item.get("source") != "existing_native_get_obs_packet"
            or item.get("info_status")
            not in ("absent", "captured", "unsupported_metadata_type")
        ):
            _fail("process_extra_sensors_identity_invalid")
        keys.add(key)
        _sensor_metadata(item.get("info"))
        if item["info_status"] != "captured" and item.get("info") is not None:
            _fail("process_extra_sensor_metadata_invalid")
        path = _bound_file(
            root, item, expected=f"private/sensor_trace/step-{step:06d}.npz"
        )
        try:
            with np.load(path, allow_pickle=False) as archive:
                array = archive[item["array_key"]]
        except (OSError, ValueError, TypeError, KeyError, EOFError, BadZipFile):
            _fail("process_extra_sensor_arrays_invalid")
        if (
            array.dtype.kind not in "buif"
            or not array.size
            or item.get("shape") != list(array.shape)
            or item.get("dtype") != str(array.dtype)
            or type(item.get("finite_elements")) is not int
            or type(item.get("nonfinite_elements")) is not int
            or item["finite_elements"] != int(np.isfinite(array).sum())
            or item["nonfinite_elements"] != array.size - item["finite_elements"]
        ):
            _fail("process_extra_sensor_arrays_invalid")
        records.append(
            {
                key: item[key]
                for key in ("path", "sha256", "array_key", "camera", "channel")
            }
        )
    return records


_TASK_STATE_FIELDS = {
    "imitate_sorting_sequence": {
        "query_support_times",
        "support_checked",
        "target_label",
        "aim_label",
        "target_place_tag",
        "support_arm_queue_remaining",
        "support_arm_queue_scope",
    },
    "play_tic_tac_toe": {
        "query_support_times",
        "pending_support_check",
        "support_arm_queue_remaining",
        "support_arm_queue_scope",
    },
}
_DIRECT_PARSER_METHODS = {
    "is_A_xy_close_to_B_support_point",
    "is_A_point_above_B_point_by_z_range",
    "all_robot_back_to_origin",
}
_QUEUE_SCOPE = "lengths only; future commands not serialized"


def _task_state_values(task, value):
    expected = _TASK_STATE_FIELDS[task]
    if not isinstance(value, dict) or set(value) != expected:
        _fail("process_required_task_state_missing")
    _finite_json(value)
    for key in ("query_support_times", "support_arm_queue_remaining"):
        counts = value[key]
        if (
            not isinstance(counts, list)
            or len(counts) != 1
            or type(counts[0]) is not int
            or counts[0] < 0
        ):
            _fail("process_task_state_counter_invalid")
    if value["support_arm_queue_scope"] != _QUEUE_SCOPE:
        _fail("process_task_state_queue_scope_invalid")
    if task == "imitate_sorting_sequence":
        flags = value["support_checked"]
        if not isinstance(flags, list) or len(flags) != 1 or type(flags[0]) is not bool:
            _fail("process_task_state_flag_invalid")
        for key in ("target_label", "aim_label", "target_place_tag"):
            mapping = value[key]
            if (
                not isinstance(mapping, list)
                or len(mapping) != 5
                or any(
                    not isinstance(group, list) or len(group) != 1 for group in mapping
                )
            ):
                _fail("process_task_state_mapping_invalid")
    else:
        pending = value["pending_support_check"]
        if not isinstance(pending, list) or len(pending) != 1:
            _fail("process_task_state_pending_invalid")
        selected = pending[0]
        if selected is not None and (
            not isinstance(selected, list)
            or len(selected) != 2
            or any(type(n) is not int for n in selected)
            or not 0 <= selected[0] <= 3
            or not 0 <= selected[1] <= 8
        ):
            _fail("process_task_state_pending_invalid")


def _task_state_contract(contract, row, task):
    expected = _TASK_STATE_FIELDS.get(task)
    if expected is None:
        if "task_state" in row:
            _finite_json(row["task_state"])
        return
    fields = contract.get("task_state_fields")
    if (
        not isinstance(fields, list)
        or not all(isinstance(field, str) for field in fields)
        or len(fields) != len(expected)
        or set(fields) != expected
    ):
        _fail("process_task_state_contract_invalid")
    for capabilities in (contract.get("capabilities", {}), row.get("capabilities", {})):
        channel = capabilities.get("task_state")
        if (
            not isinstance(channel, dict)
            or channel.get("required") is not True
            or channel.get("status") != "captured"
        ):
            _fail("process_required_task_state_missing")
    if "task_state" not in contract["required_channels"]:
        _fail("process_task_state_contract_invalid")
    _task_state_values(task, contract.get("task_state"))
    _task_state_values(task, row.get("task_state"))
    if task == "play_tic_tac_toe":
        methods = contract.get("direct_parser_methods")
        if (
            not isinstance(methods, list)
            or not all(isinstance(method, str) for method in methods)
            or len(methods) != 3
            or set(methods) != _DIRECT_PARSER_METHODS
        ):
            _fail("process_direct_parser_contract_invalid")


def _sdk_compatibility_bindings(root):
    """Bind new SDK repairs without changing old sealed receipt schemas."""
    relative = "private/native_sdk_repairs.json"
    repair_path = root / relative
    if not repair_path.exists() and not repair_path.is_symlink():
        return None
    repair_path = _path(root, relative)
    receipt = _json(repair_path)
    repairs = receipt.get("repairs")
    implementation = receipt.get("implementation_sha256")
    if (
        receipt.get("schema") != "agentbench.native-sdk-repairs.v1"
        or not isinstance(repairs, list)
        or not isinstance(implementation, str)
        or len(implementation) != 64
        or any(c not in "0123456789abcdef" for c in implementation)
    ):
        _fail("process_sdk_compatibility_receipt_invalid")
    ids = []
    for repair in repairs:
        if (
            not isinstance(repair, dict)
            or not isinstance(repair.get("id"), str)
            or not repair["id"]
            or repair["id"] in ids
        ):
            _fail("process_sdk_compatibility_receipt_invalid")
        _finite_json(repair)
        ids.append(repair["id"])
    bindings = [{"path": relative, "sha256": file_sha(repair_path), "repair_ids": ids}]
    original = "private/native_compatibility.json"
    if (root / original).exists() or (root / original).is_symlink():
        original_path = _path(root, original)
        _finite_json(_json(original_path))
        bindings.append(
            {"path": original, "sha256": file_sha(original_path), "repair_ids": []}
        )
    return bindings


def _validate(root, *, initial_episode_id=None):
    root = Path(root)
    contract_path = root / "private/process_capture_contract.json"
    trace = root / "private/process_trace"
    if not contract_path.exists() and not trace.exists():
        return {
            "schema": RECEIPT_SCHEMA,
            "status": "unavailable",
            "verified": False,
            "core_verified": False,
            "task_signal_status": "unavailable",
            "reason": "process_capture_missing",
            "native_task_score_modified": False,
        }, []
    contract = _json(_path(root, "private/process_capture_contract.json"))
    required = contract.get("required_channels")
    if (
        contract.get("schema") != CONTRACT_SCHEMA
        or contract.get("frame_schema") != FRAME_SCHEMA
        or not isinstance(required, list)
        or not required
        or not all(isinstance(key, str) and key for key in required)
        or len(set(required)) != len(required)
        or not CORE_CHANNELS.issubset(required)
    ):
        _fail("process_capture_contract_invalid")
    robot_protocol = contract.get("robot_measurement_protocol")
    if (
        "robot_measurement_protocol" in contract
        and robot_protocol != GOAL_PHYSICAL_SCHEMA
    ):
        _fail("process_robot_measurement_protocol_invalid")
    _capabilities(contract.get("capabilities"), required)
    reset = _json(_path(root, "sim/reset.json"))
    if initial_episode_id is None:
        summary = _json(_path(root, "sim/summary.json"))
        episode_id, steps = summary.get("episode_id"), summary.get("step_id")
        outcome = _json(_path(root, "sim/evaluation_outcome.json"))
        if (
            type(summary.get("video_frames")) is not int
            or type(outcome.get("native_control_steps")) is not int
            or type(steps) is not int
            or summary["video_frames"] != steps + 1
            or outcome["native_control_steps"] != steps
        ):
            _fail("process_native_step_count_mismatch")
    else:
        episode_id, steps = initial_episode_id, 0
    if (
        not isinstance(episode_id, str)
        or not episode_id
        or type(steps) is not int
        or steps < 0
        or reset.get("episode_id") != episode_id
        or reset.get("step_id") != 0
    ):
        _fail("process_native_identity_invalid")
    expected = {f"step-{step:06d}.json" for step in range(steps + 1)}
    if not trace.is_dir() or {p.name for p in trace.iterdir()} != expected:
        _fail("process_frame_inventory_incomplete")
    records, verified, actions, limitations = [], [], [], set()
    next_event = 0
    reset_dt = (reset.get("metadata") or {}).get("control_dt")
    if (
        type(reset_dt) not in (int, float)
        or not math.isfinite(reset_dt)
        or reset_dt <= 0
    ):
        _fail("process_native_clock_binding_invalid")
    if initial_episode_id is None:
        summary_dt = summary.get("control_dt")
        if (
            type(summary_dt) not in (int, float)
            or not math.isfinite(summary_dt)
            or not math.isclose(summary_dt, reset_dt, rel_tol=0, abs_tol=1e-9)
        ):
            _fail("process_native_clock_binding_invalid")
    initial_actual_time = None
    previous_actual_time = previous_actual_index = None
    task = None
    contract_metadata = contract.get("object_metadata")
    if not isinstance(contract_metadata, dict) or any(
        not isinstance(label, str) or not isinstance(item, dict)
        for label, item in contract_metadata.items()
    ):
        _fail("process_capture_contract_metadata_invalid")
    for step in range(steps + 1):
        path = _path(root, f"private/process_trace/step-{step:06d}.json")
        row = _json(path)
        if task is None:
            task = row.get("task_name")
        if (
            row.get("schema") != FRAME_SCHEMA
            or row.get("episode_id") != episode_id
            or type(row.get("native_step_id")) is not int
            or row["native_step_id"] != step
            or type(row.get("video_frame_index")) is not int
            or row["video_frame_index"] != step
            or not isinstance(task, str)
            or not task
            or row.get("task_name") != task
        ):
            _fail("process_frame_identity_invalid")
        obs = _bound_file(
            root,
            row.get("observation"),
            expected=f"sim/{episode_id}/observations/{step:06d}.npz",
        )
        if (
            contract.get("episode_id") != episode_id
            or contract.get("task_name") != task
        ):
            _fail("process_capture_contract_identity_invalid")
        arrays = _observation(obs)
        truth_path = _bound_file(
            root, row.get("truth"), expected=f"private/sim_trace/step-{step:06d}.json"
        )
        truth = _json(truth_path)
        if (
            truth.get("episode_id") != episode_id
            or type(truth.get("native_step_id")) is not int
            or truth["native_step_id"] != step
        ):
            _fail("process_truth_identity_invalid")
        physical = None
        if robot_protocol == GOAL_PHYSICAL_SCHEMA:
            physical = _goal_physical_source(
                root, row.get("robot_physical_source"), episode_id, step
            )
        elif "robot_physical_source" in row:
            _fail("process_robot_measurement_protocol_invalid")
        _calibration(row.get("measurements"), arrays, physical)
        _clock(row.get("clock"), step)
        clock = row["clock"]
        if not math.isclose(
            clock["native_control_dt"], reset_dt, rel_tol=0, abs_tol=1e-9
        ):
            _fail("process_native_clock_binding_invalid")
        actual = clock.get("actual_sim_time_seconds")
        actual_index = clock.get("actual_physics_step_index")
        relative = clock.get("episode_actual_time_seconds")
        if step == 0:
            initial_actual_time = actual
        if actual is not None:
            if (previous_actual_time is not None and actual < previous_actual_time) or (
                previous_actual_index is not None
                and actual_index < previous_actual_index
            ):
                _fail("process_actual_clock_not_monotonic")
            previous_actual_time, previous_actual_index = actual, actual_index
        if initial_actual_time is not None and actual is not None:
            if relative is None or not math.isclose(
                relative, actual - initial_actual_time, rel_tol=0, abs_tol=1e-6
            ):
                _fail("process_episode_clock_binding_invalid")
        elif relative is not None:
            _fail("process_episode_clock_binding_invalid")
        limitations.update(_capabilities(row.get("capabilities"), required))
        _task_state_contract(contract, row, task)
        metadata = row.get("object_metadata")
        objects = row.get("object_states")
        if (
            not isinstance(row.get("reward_state"), dict)
            or not isinstance(metadata, dict)
            or not isinstance(objects, dict)
            or not isinstance(row.get("events"), list)
        ):
            _fail("process_task_signals_invalid")
        for signal in (
            row["reward_state"],
            metadata,
            objects,
            row["events"],
            contract_metadata,
        ):
            _finite_json(signal)
        online_rules = contract.get("native_evaluator") == "agentbench.id24.new7-online-rules.v1"
        if online_rules:
            from .runtime.id24_new7_backend import validate_rule_capture
            validate_rule_capture(contract, row, root)
        parser = row["reward_state"].get("parser")
        if not online_rules and (not isinstance(parser, dict) or any(
            key not in parser
            or not isinstance(parser[key], list)
            or len(parser[key]) != 1
            for key in (
                "pre_state",
                "robot_origin_endpose",
                "joint_ratio_transition_state",
            )
        )):
            _fail("process_required_parser_state_missing")
        if set(metadata) != set(contract_metadata):
            _fail("process_required_object_metadata_missing")
        for label, item in metadata.items():
            if (
                not isinstance(item, dict)
                or item.get("kind") != contract_metadata[label].get("kind")
                or not isinstance(item.get("metadata"), dict)
                or not isinstance(item.get("instance_config"), dict)
                or not isinstance(item.get("declared_config"), dict)
            ):
                _fail("process_required_object_metadata_invalid")
        for key in ("check_list", "final_check_list", "trigger_check_list"):
            if online_rules:
                continue
            values = row["reward_state"].get(key)
            if (
                not isinstance(values, list)
                or len(values) != 1
                or not isinstance(values[0], list)
            ):
                _fail("process_required_reward_state_missing")
        for key in row["capabilities"]:
            if row["capabilities"][key].get("required") and key.startswith("joints:"):
                label = key.split(":", 1)[1]
                if (
                    label not in objects
                    or not isinstance(objects[label], dict)
                    or not isinstance(objects[label].get("joints"), dict)
                    or not objects[label]["joints"]
                ):
                    _fail("process_required_joint_signal_missing")
            if row["capabilities"][key].get("required") and key.startswith(
                "particles:"
            ):
                label = key.split(":", 1)[1]
                if not any(
                    isinstance(p, dict)
                    and p.get("label") == label
                    and p.get("status") == "captured"
                    for p in row.get("particles", [])
                ):
                    _fail("process_required_particle_signal_missing")
        for event in row["events"]:
            if (
                not isinstance(event, dict)
                or event.get("kind") not in ("predicate", "check")
                or event.get("status") not in ("returned", "raised")
                or type(event.get("sequence")) is not int
                or event["sequence"] != next_event
                or type(event.get("native_control_step")) is not int
                or not 0 <= event["native_control_step"] <= step
            ):
                _fail("process_native_events_invalid")
            via = event.get("observed_via")
            if via is not None and via not in ("reward_manager", "parser_method"):
                _fail("process_native_event_source_invalid")
            if task in _TASK_STATE_FIELDS and via is None:
                _fail("process_native_event_source_missing")
            if via == "parser_method" and (
                task != "play_tic_tac_toe"
                or event.get("function") not in _DIRECT_PARSER_METHODS
            ):
                _fail("process_native_event_source_invalid")
            next_event += 1
        particles = _particles(root, row.get("particles"))
        sensors = _extra_sensors(root, row.get("extra_sensors", []), episode_id, step)
        if step == 0:
            if (
                row.get("preceding_action_path") is not None
                or row.get("preceding_action_status") != "not_applicable"
            ):
                _fail("process_action_mapping_invalid")
        else:
            action_relative = f"sim/{episode_id}/action_{step - 1:06d}.json"
            if (
                row.get("preceding_action_path") != action_relative
                or row.get("preceding_action_status") != "pending_native_write"
            ):
                _fail("process_action_mapping_invalid")
            action_path = _path(root, action_relative)
            action = _json(action_path)
            if type(action.get("step_id")) is not int or action["step_id"] != step:
                _fail("process_action_ack_mapping_invalid")
            _finite_array(
                action.get("executed_action"), (14,), "process_action_ack_invalid"
            )
            state = action.get("obs")
            if action.get("valid") is not True or not isinstance(state, dict):
                _fail("process_action_ack_invalid")
            action_states = _finite_array(
                state.get("states"), (14,), "process_action_ack_invalid"
            )
            if not np.allclose(action_states, arrays["states"], rtol=0, atol=1e-5):
                _fail("process_action_ack_state_binding_invalid")
            actions.append(
                {
                    "step_id": step,
                    "path": action_relative,
                    "sha256": file_sha(action_path),
                }
            )
        verified.append(
            {
                "step_id": step,
                "frame_sha256": file_sha(path),
                "observation": row["observation"],
                "truth": row["truth"],
                "particles": particles,
                "extra_sensors": sensors,
                **(
                    {"robot_physical_source": dict(row["robot_physical_source"])}
                    if physical is not None
                    else {}
                ),
            }
        )
        # Keep validated descriptors only. Pixel arrays are re-opened per exported
        # frame rather than retaining a full long trajectory in memory.
        records.append(
            {
                "native_step_id": step,
                "observation": dict(row["observation"]),
                "measurements": _public_measurements(row["measurements"]),
                "clock": {key: row["clock"].get(key) for key in _CLOCK_PUBLIC},
            }
        )
    receipt = {
        "schema": RECEIPT_SCHEMA,
        "status": "verified",
        "verified": True,
        "core_verified": True,
        "task_signal_status": "complete",
        "task_name": task,
        "episode_id": episode_id,
        "native_control_steps": steps,
        "verified_frames": steps + 1,
        "contract_sha256": file_sha(contract_path),
        "frames": verified,
        "actions": actions,
        "optional_channel_limitations": sorted(limitations),
        "process_scoring_status": "pending",
        "native_task_score_modified": False,
    }
    compatibility = _sdk_compatibility_bindings(root)
    if compatibility is not None:
        receipt["native_compatibility_bindings"] = compatibility
    if robot_protocol is not None:
        receipt["robot_measurement_protocol"] = robot_protocol
    return receipt, records


def verify_initial_process_capture(root, episode_id) -> dict:
    """Fail closed on the new step0 contract before any paid model dispatch.

    The same frame validator is used after close; native summary and action ACK
    files are intentionally not required during this initial capability gate.
    """
    receipt, _ = _validate(root, initial_episode_id=episode_id)
    if not receipt["verified"]:
        _fail("process_capture_missing")
    return {
        "schema": "agentbench.process-initial-verification.v1",
        "status": "verified",
        "verified": True,
        "core_verified": True,
        "task_signal_status": receipt["task_signal_status"],
        "episode_id": episode_id,
        "contract_sha256": receipt["contract_sha256"],
        "frame_sha256": receipt["frames"][0]["frame_sha256"],
        "native_task_score_modified": False,
        **(
            {
                "robot_measurement_protocol": receipt["robot_measurement_protocol"],
                "robot_physical_source": receipt["frames"][0]["robot_physical_source"],
            }
            if "robot_measurement_protocol" in receipt
            else {}
        ),
        **(
            {"native_compatibility_bindings": receipt["native_compatibility_bindings"]}
            if "native_compatibility_bindings" in receipt
            else {}
        ),
    }


def verify_process_evidence(root, *, write_receipt=True) -> dict:
    """Validate before sealing, or read an existing sealed recording unchanged.

    Missing legacy capture is unavailable. Corrupt new-schema evidence raises a
    process-specific fault; callers must preserve its independent native score.
    """
    root = Path(root)
    if (root / "EVIDENCE_MANIFEST.json").exists():
        try:
            verify_directory(root)
        except (OSError, ValueError, TypeError, KeyError):
            _fail("process_source_seal_invalid")
    receipt, _ = _validate(root)
    path = root / RECEIPT_NAME
    if path.exists():
        if _json(path) != receipt:
            _fail("process_verification_receipt_mismatch")
    elif (
        write_receipt
        and receipt["verified"]
        and not (root / "EVIDENCE_MANIFEST.json").exists()
    ):
        write_new(path, receipt)
    return receipt


_MEASUREMENTS = {
    "coordinate_frame",
    "position_unit",
    "quaternion_order",
    "axis_convention",
    "cameras",
    "robot_measured_state",
    "table_plane",
    "camera_convention",
}
_CAMERA = {
    "intrinsic_matrix",
    "T_environment_camera_opencv",
    "image_shape_hwc",
    "distortion_coefficients",
    "image_sha256",
    "rgb_array_sha256",
}
_TABLE = {"normal_environment", "offset_m", "point_environment_m", "equation"}
_CLOCK_PUBLIC = (
    "native_control_dt",
    "nominal_time_seconds",
    "actual_sim_time_seconds",
    "actual_physics_step_index",
    "episode_actual_time_seconds",
)


def _public_measurements(value):
    if set(value) - _MEASUREMENTS:
        _fail("process_public_measurements_undeclared_field")
    if any(set(camera) - _CAMERA for camera in value["cameras"].values()):
        _fail("process_public_measurements_undeclared_field")
    try:
        _robot_measurements(value["robot_measured_state"])
    except ProcessContractError as exc:
        if str(exc) == "unexpected_or_missing_contract_fields":
            _fail("process_public_measurements_undeclared_field")
        _fail("process_public_measurements_invalid_value")
    table = value.get("table_plane")
    if table is not None and (not isinstance(table, dict) or set(table) - _TABLE):
        _fail("process_public_measurements_undeclared_field")
    for key in ("axis_convention", "camera_convention"):
        if key in value and not isinstance(value[key], str):
            _fail("process_public_measurements_invalid_value")
    for camera in value["cameras"].values():
        _finite_array(
            camera.get("distortion_coefficients"),
            (5,),
            "process_public_measurements_invalid_value",
        )
        for key in ("image_sha256", "rgb_array_sha256"):
            digest = camera.get(key)
            if digest is not None and (
                not isinstance(digest, str)
                or len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)
            ):
                _fail("process_public_measurements_invalid_value")
    if table is not None:
        for key in ("normal_environment", "point_environment_m"):
            _finite_array(
                table.get(key), (3,), "process_public_measurements_invalid_value"
            )
        offset = table.get("offset_m")
        if (
            type(offset) not in (float, int)
            or not math.isfinite(offset)
            or not isinstance(table.get("equation"), str)
        ):
            _fail("process_public_measurements_invalid_value")
    # Re-read JSON gives primitive-only values; returning a new projected mapping
    # cannot expose sibling truth/reward/event/object metadata in the frame.
    return {key: value[key] for key in value if key in _MEASUREMENTS}


def open_process_prefix(root, cutoff_step) -> dict:
    """Read only public frames/actions through cutoff from a verified seal.

    Image descriptors refer to a single validated public NPZ and camera key. The
    exporter must materialize PNGs in a new directory, replacing these internal
    descriptors with {camera, path, sha256}; do not send source paths to a model.
    No simulator state is restored, no source file is changed, and no full video
    or final-outcome metadata is returned.
    """
    root = Path(root)
    if not (root / "EVIDENCE_MANIFEST.json").is_file():
        _fail("process_source_seal_required")
    try:
        verify_directory(root)
    except (OSError, ValueError, KeyError, TypeError):
        _fail("process_source_seal_invalid")
    receipt, records = _validate(root)
    if not receipt["verified"]:
        _fail("process_capture_missing")
    if (
        type(cutoff_step) is not int
        or not 0 <= cutoff_step <= receipt["native_control_steps"]
    ):
        _fail("process_cutoff_invalid")
    frames = []
    instruction = None
    for row in records[: cutoff_step + 1]:
        arrays = _observation(_bound_file(root, row["observation"]))
        if instruction is None:
            instruction = arrays["instruction"]
        images = []
        for camera in CAMERAS:
            array = arrays[camera]
            images.append(
                {
                    "camera": camera,
                    "observation_path": row["observation"]["path"],
                    "array_key": camera,
                    "array_sha256": hashlib.sha256(
                        np.ascontiguousarray(array).tobytes()
                    ).hexdigest(),
                    "shape_hwc": list(array.shape),
                    "dtype": str(array.dtype),
                }
            )
        frames.append(
            {
                "step_id": row["native_step_id"],
                "clock": {key: row["clock"].get(key) for key in _CLOCK_PUBLIC},
                "measurements": _public_measurements(row["measurements"]),
                "images": images,
            }
        )
    actions = []
    for item in receipt["actions"][:cutoff_step]:
        action = _json(_path(root, item["path"]))
        actions.append(
            {"step_id": item["step_id"], "executed_action": action["executed_action"]}
        )
    return {
        "schema": PREFIX_SCHEMA,
        "task_name": receipt["task_name"],
        "episode_id": receipt["episode_id"],
        "cutoff_step": cutoff_step,
        "instruction": instruction,
        "history_policy": "native_observer_prefix",
        "frames": frames,
        "actions": actions,
    }
