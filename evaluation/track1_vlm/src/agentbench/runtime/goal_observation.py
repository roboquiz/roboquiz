"""Capture-bound public calibration for the optional goal-motion interface."""

from __future__ import annotations

import copy
import hashlib

import numpy as np

from ..storage import fingerprint, write_new
from .goal_planner import (
    GoalPlannerHost,
    install_goal_planner,
    native_gripper_drive_targets,
    normalized_gripper_joint_position,
    validate_goal_planner_config,
)


PUBLIC_FIELDS = (
    "coordinate_frame",
    "position_unit",
    "quaternion_order",
    "axis_convention",
    "cameras",
    "robot_measured_state",
    "table_plane",
    "camera_convention",
)


def public_measurements(session):
    """Select existing public fields only, without consulting scene objects."""
    if getattr(session, "agentbench_public_measurements_tick", None) != session.step_id:
        raise RuntimeError("Public calibration does not match the cached RGB tick")
    cached = session.agentbench_public_measurements
    if any(key not in cached for key in PUBLIC_FIELDS):
        raise RuntimeError("The capture-bound public calibration is incomplete")
    measured = {key: copy.deepcopy(cached[key]) for key in PUBLIC_FIELDS}
    for camera, calibration in measured["cameras"].items():
        native = "cam_high" if camera == "cam_head" else camera
        rgb = np.asarray(session.obs[native])
        if list(rgb.shape) != calibration["image_shape_hwc"]:
            raise RuntimeError("Public RGB and camera calibration disagree")
        calibration["rgb_array_sha256"] = hashlib.sha256(rgb.tobytes()).hexdigest()
    return measured


def resolve_public_table(config, measured):
    """Use the already declared horizontal plane as a static collision surface."""
    result = validate_goal_planner_config(config)
    table = measured.get("table_plane")
    if table is None:
        if result["table_plane_z_m"] is not None:
            raise ValueError("A planner table must be declared in public calibration")
        return result
    normal = np.asarray(table["normal_environment"], float)
    point = np.asarray(table["point_environment_m"], float)
    if (
        normal.shape != (3,)
        or point.shape != (3,)
        or not np.isfinite(normal).all()
        or not np.isfinite(point).all()
        or not np.allclose(normal, [0, 0, 1], atol=1e-6, rtol=0)
        or abs(float(normal @ point) + table["offset_m"]) > 1e-6
    ):
        raise ValueError("Goal v1 requires a valid public horizontal table plane")
    height = float(point[2])
    declared = result["table_plane_z_m"]
    if declared is not None and abs(declared - height) > 1e-6:
        raise ValueError("Configured planner table differs from public calibration")
    result["table_plane_z_m"] = height
    return result


def capture_actual_robot_measurements(session, measured):
    """Read physical robot state at the existing ACK; never advance a command ledger."""
    from .capture import array

    result = copy.deepcopy(measured)
    robot = result["robot_measured_state"]
    manager = session.env.robot_manager
    arms = {
        value.arm_name.split("_")[0]: value
        for value in manager.robot_list
        if value.type == "target"
    }
    if set(arms) != {"left", "right"}:
        raise RuntimeError("Public goal measurements require both target arms")
    legacy = {}
    for arm, native in arms.items():
        legacy[arm] = copy.deepcopy(robot[f"{arm}_ee_joint_state"])
        joints = array(manager.get_joint(native)[0]).astype(float)
        fingers = array(manager.get_end_effector_real_val(native)[0]).astype(float)
        if (
            joints.shape != (6,)
            or fingers.shape != (2,)
            or not np.isfinite(joints).all()
            or not np.isfinite(fingers).all()
        ):
            raise RuntimeError("Physical goal robot measurements are malformed")
        robot[f"{arm}_arm_joint_state"] = joints.tolist()
        robot[f"{arm}_ee_joint_state"] = [
            normalized_gripper_joint_position(native, fingers[0])
        ]
        robot[f"{arm}_actual_finger_joints_m"] = fingers.tolist()
        drive = native_gripper_drive_targets(manager, native)
        robot[f"{arm}_native_drive_target_finger_joints_m"] = (
            None if drive is None else drive.tolist()
        )
    robot["legacy_native_gripper_control_feedback"] = legacy
    robot["legacy_gripper_feedback_semantics"] = (
        "normalized native prev_control position after low-level rate limiting; "
        "neither issued model intent nor physical measurement"
    )
    return result


def bind_actual_robot_measurements(measured, capabilities):
    """Separate physical state, bounded native control feedback and issued intent."""
    result = copy.deepcopy(measured)
    robot = result["robot_measured_state"]
    legacy = copy.deepcopy(robot.get("legacy_native_gripper_control_feedback", {}))
    for arm in ("left", "right"):
        state = capabilities["arms"][arm]
        legacy.setdefault(arm, copy.deepcopy(robot[f"{arm}_ee_joint_state"]))
        robot[f"{arm}_arm_joint_state"] = copy.deepcopy(state["joint_positions"])
        robot[f"{arm}_ee_joint_state"] = [state["measured_gripper_opening_normalized"]]
        robot[f"{arm}_actual_finger_joints_m"] = copy.deepcopy(
            state["actual_finger_joints_m"]
        )
        robot[f"{arm}_native_drive_target_finger_joints_m"] = copy.deepcopy(
            state["native_drive_target_finger_joints_m"]
        )
        robot[f"{arm}_gripper_opening_command"] = capabilities[
            "last_gripper_opening_commands"
        ][arm]
    robot["legacy_native_gripper_control_feedback"] = legacy
    robot["legacy_gripper_feedback_semantics"] = (
        "normalized native prev_control position after low-level rate limiting; "
        "neither issued model intent nor physical measurement"
    )
    robot["physical_gripper_measurement_semantics"] = (
        "actual finger joint displacement in metres and primary-joint normalized "
        "opening; neither contact state nor measured fingertip gap"
    )
    return result


def goal_session_class(base_class, config):
    """Install goal RPCs on a fresh subclass, leaving the legacy class untouched."""
    frozen = validate_goal_planner_config(config)

    class GoalBackendSession(base_class):
        pass

    install_goal_planner(GoalBackendSession, frozen)

    class PublicGoalSession(GoalBackendSession):
        agentbench_goal_interface = True

        def dispatch(self, operation, arguments):
            if operation not in (
                "goal_public_observation",
                "goal_capabilities",
                "goal_plan",
            ):
                return super().dispatch(operation, arguments)
            self._check_identity(arguments["episode_id"], arguments["step_id"])
            measured = public_measurements(self)
            if not hasattr(self, "_agentbench_goal_planner"):
                resolved = resolve_public_table(frozen, measured)
                write_new(
                    self.agentbench_root / "private/goal_backend_configuration.json",
                    dict(
                        schema="agentbench.goal-backend-configuration.v1",
                        configured=frozen,
                        resolved=resolved,
                        table_source="capture_bound_public_table_plane",
                        public_calibration_sha256=fingerprint(measured),
                        private_scene_objects_read=False,
                    ),
                )
                self._agentbench_goal_planner = GoalPlannerHost(self, resolved)
            if operation != "goal_public_observation":
                return super().dispatch(operation, arguments)
            capabilities = super().dispatch("goal_capabilities", arguments)
            measured = bind_actual_robot_measurements(measured, capabilities)
            return dict(
                schema="agentbench.goal-public-observation.v1",
                observation_id=f"{self.episode_id}:{self.step_id}",
                episode_id=self.episode_id,
                step_id=self.step_id,
                **measured,
                embodiment=capabilities,
            )

    return PublicGoalSession
