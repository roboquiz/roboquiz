"""Bounded robot-only goal planning behind the existing no-rollback RPC.

The server only plans. The host must execute each returned 14-D action through
the existing single-ACK ``chunk_step`` and its unchanged recording/budget gates.
No task object, reward, layout pose or semantic recovery enters this module.
"""

from __future__ import annotations

from contextlib import contextmanager
import copy
import hashlib
from importlib import import_module
import json
import math
from pathlib import Path
import signal
import threading
import time
import traceback
import uuid

import numpy as np

from .goal_frames import (
    fixed_mount_table_contacts,
    matrix_pose,
    nominal_tcp_calibration,
    pose_matrix,
    partition_native_joint_locks,
    prove_finger_collision_independence,
    static_table_world,
)


GOAL_PLANNER_VERSION = "agentbench.goal-planner.v1"
FIXED_MOUNT_TABLE_POLICY = "agentbench.fixed-root-table-pairs.v1"
DEFAULT_GOAL_PLANNER_CONFIG = dict(
    max_planner_calls=64,
    max_plan_seconds=30.0,
    max_initialization_seconds=180.0,
    planner_attempts=2,
    max_trajectory_steps=500,
    max_joint_velocity_rad_s=1.0,
    max_joint_step_rad=0.05,
    max_start_joint_error_rad=0.002,
    enable_nominal_tcp=True,
    table_plane_z_m=None,
    table_dimensions_m=[3.0, 3.0, 0.05],
)


def validate_goal_planner_config(config=None):
    config = {} if config is None else dict(config)
    if set(config) - set(DEFAULT_GOAL_PLANNER_CONFIG):
        raise ValueError("Unknown goal-planner configuration field")
    result = copy.deepcopy(DEFAULT_GOAL_PLANNER_CONFIG)
    result.update(copy.deepcopy(config))
    integers = ("max_planner_calls", "planner_attempts", "max_trajectory_steps")
    for key in integers:
        if type(result[key]) is not int or result[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in (
        "max_plan_seconds",
        "max_initialization_seconds",
        "max_joint_velocity_rad_s",
        "max_joint_step_rad",
        "max_start_joint_error_rad",
    ):
        if (
            type(result[key]) not in (int, float)
            or not math.isfinite(result[key])
            or result[key] <= 0
        ):
            raise ValueError(f"{key} must be finite and positive")
    if type(result["enable_nominal_tcp"]) is not bool:
        raise ValueError("enable_nominal_tcp must be boolean")
    plane = result["table_plane_z_m"]
    if plane is not None and (
        type(plane) not in (int, float) or not math.isfinite(plane)
    ):
        raise ValueError("table_plane_z_m must be a declared finite height or null")
    dims = np.asarray(result["table_dimensions_m"], float)
    if dims.shape != (3,) or not np.isfinite(dims).all() or np.any(dims <= 0):
        raise ValueError("table_dimensions_m must contain three positive dimensions")
    static_table_world(
        [0, 0, 0, 1, 0, 0, 0],
        plane_z_m=plane,
        dimensions_m=result["table_dimensions_m"],
    )
    return result


class PlanningDeadline(RuntimeError):
    pass


@contextmanager
def planning_deadline(seconds):
    """Bound Python-side work; native C/CUDA hangs still need process supervision.

    Never continue a timed-out planner on a background thread. A supervising
    native-process timeout is necessary because Python signal delivery waits
    for a non-returning native/CUDA call to regain the interpreter.
    """
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("Goal planner requires main-thread deadline ownership")
    previous = signal.getsignal(signal.SIGALRM)
    timer = signal.getitimer(signal.ITIMER_REAL)
    if timer[0] > 0:
        raise RuntimeError("An existing native timer owns the planner deadline")

    def expired(*_):
        raise PlanningDeadline("Goal planning deadline exceeded")

    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, float(seconds))
    started = time.monotonic()
    try:
        yield
        if time.monotonic() - started > seconds:
            raise PlanningDeadline("Goal planning returned after its deadline")
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, float)


def _scalar(value):
    try:
        array = _numpy(value)
        value = float(array.reshape(-1)[0]) if array.size == 1 else None
        return value if value is not None and math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def normalized_gripper_joint_position(robot, position):
    """Inverse native drive mapping; a normalized joint position is not a gap."""
    low, high = map(float, robot.gripper_scale)
    if not np.isfinite([low, high, position]).all() or high <= low:
        raise ValueError("Invalid gripper scale or joint position")
    return (
        (float(position) - low) / (high - low)
        if robot.gripper_move["sign"] == 1
        else (high - float(position)) / (high - low)
    )


def native_gripper_drive_targets(manager, robot):
    """Read current native actuator targets, distinct from measured q and intent."""
    key = manager.robot_key[manager.robot_list.index(robot)]
    values = getattr(key.data, "joint_pos_target", None)
    if values is None:
        return None
    targets = _numpy(values[0, robot.gripper_joint_indices])
    if targets.shape != (2,) or not np.isfinite(targets).all():
        raise ValueError("Malformed native finger drive targets")
    return targets


class GripperCommandLedger:
    """Last ACKed high-level drive commands, never reconstructed from observation."""

    def __init__(self, session):
        self.session = session
        self.commands, self.sources = {}, {}
        manager = session.env.robot_manager
        robots = {
            r.arm_name.split("_")[0]: r
            for r in manager.robot_list
            if r.type == "target"
        }
        if set(robots) != {"left", "right"}:
            raise ValueError("Expected dual-arm gripper command mapping")
        self.manager, self.robots = manager, robots
        for index, arm in enumerate(("left", "right")):
            robot = robots[arm]
            drive = native_gripper_drive_targets(manager, robot)
            if drive is not None:
                command = normalized_gripper_joint_position(robot, drive[0])
                source = "initial_native_joint_pos_target"
            else:
                # Explicitly disclosed compatibility fallback, never used to
                # update the command after an ACK or infer a grasp outcome.
                command = float(session.obs["states"][index * 7 + 6])
                source = (
                    "initial_legacy_prev_control_assumption_drive_target_unavailable"
                )
            if not math.isfinite(command) or not -1e-5 <= command <= 1 + 1e-5:
                raise ValueError("Initial normalized gripper command is invalid")
            self.commands[arm] = float(np.clip(command, 0, 1))
            self.sources[arm] = dict(source=source, step_id=int(session.step_id))
        self.path = (
            Path(getattr(session, "episode_root", session.output.parent))
            / "private/goal_gripper_commands.ndjson"
        )
        self._append("initialized")

    def _append(self, event, **details):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        row = dict(
            event=event,
            episode_id=self.session.episode_id,
            last_gripper_opening_commands=copy.deepcopy(self.commands),
            sources=copy.deepcopy(self.sources),
            **details,
        )
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")

    def record_ack(self, result):
        rows = result["steps"]
        if len(rows) != 1:
            raise RuntimeError("Goal command ledger requires one physical ACK per RPC")
        for row in rows:
            if row.get("valid") is not True:
                continue
            action = np.asarray(row["executed_action"], float)
            if (
                action.shape != (14,)
                or not np.isfinite(action).all()
                or np.any(action[[6, 13]] < 0)
                or np.any(action[[6, 13]] > 1)
            ):
                raise RuntimeError("Malformed executed-action ACK for gripper ledger")
            step = int(row["step_id"])
            self.commands = dict(left=float(action[6]), right=float(action[13]))
            self.sources = {
                arm: dict(source="ack_executed_action", step_id=step)
                for arm in ("left", "right")
            }
            self._append("acknowledged_command", step_id=step)
            self._save_robot_state(row, action)

    def _save_robot_state(self, row, action):
        """Read public robot sensors after the ACK, without physics or scene truth."""
        arms = {}
        for arm in ("left", "right"):
            robot = self.robots[arm]
            joints = _numpy(self.manager.get_joint(robot)[0])
            fingers = _numpy(self.manager.get_end_effector_real_val(robot)[0])
            drive = native_gripper_drive_targets(self.manager, robot)
            if (
                joints.shape != (6,)
                or fingers.shape != (2,)
                or not np.isfinite(joints).all()
                or not np.isfinite(fingers).all()
            ):
                raise RuntimeError("Malformed post-ACK native robot measurement")
            arms[arm] = dict(
                joint_positions=joints.tolist(),
                actual_finger_joints_m=fingers.tolist(),
                measured_gripper_opening_normalized=normalized_gripper_joint_position(
                    robot, fingers[0]
                ),
                native_drive_target_finger_joints_m=(
                    None if drive is None else drive.tolist()
                ),
                eef_link6_pose_environment_origin=_numpy(
                    self.manager.get_real_endpose(robot, is_relative=True)[0]
                ).tolist(),
            )
        snapshot = dict(
            schema="agentbench.goal-robot-state.v1",
            episode_id=self.session.episode_id,
            step_id=int(row["step_id"]),
            source="post_ack_native_robot_manager",
            physical_steps_added=0,
            goal_plan_id=row.get("goal_plan_id"),
            goal_command_id=row.get("goal_command_id"),
            goal_stage=row.get("goal_stage"),
            issued_action=action.tolist(),
            issued_action_sha256=hashlib.sha256(
                json.dumps(
                    action.tolist(), allow_nan=False, separators=(",", ":")
                ).encode()
            ).hexdigest(),
            arms=arms,
            last_gripper_opening_commands=copy.deepcopy(self.commands),
            last_gripper_command_sources=copy.deepcopy(self.sources),
            legacy_state_semantics=dict(
                arm_joints="measured_native_arm_joint_positions_rad",
                gripper="normalized_native_prev_control_applied_position_target",
            ),
        )
        directory = self.path.parent / "goal_robot_state"
        directory.mkdir(exist_ok=True)
        path = directory / f"step-{snapshot['step_id']:06d}.json"
        with path.open("x", encoding="utf-8") as stream:
            json.dump(snapshot, stream, allow_nan=False, separators=(",", ":"))


def gripper_command_ledger(session):
    if not hasattr(session, "_agentbench_goal_gripper_commands"):
        session._agentbench_goal_gripper_commands = GripperCommandLedger(session)
    return session._agentbench_goal_gripper_commands


def _numeric_summary(value):
    try:
        values = _numpy(value).reshape(-1)
        finite = values[np.isfinite(values)]
        return dict(
            count=int(values.size),
            finite_count=int(finite.size),
            minimum=float(finite.min()) if finite.size else None,
            maximum=float(finite.max()) if finite.size else None,
        )
    except (TypeError, ValueError):
        return None


def solver_result_summary(result):
    """Small facts from an actual cuRobo2 result, without extra solver calls."""
    summary = dict(result_type=type(result).__name__, returned_none=result is None)
    for key in ("success", "feasible"):
        value = getattr(result, key, None)
        if value is not None:
            values = _numpy(value).reshape(-1)
            summary[key + "_count"] = int(np.count_nonzero(values))
            summary[key + "_total"] = int(values.size)
    for key in ("position_error", "rotation_error", "cspace_error"):
        value = getattr(result, key, None)
        if value is not None:
            summary[key] = _numeric_summary(value)
    for key in ("solve_time", "total_time"):
        summary[key] = _scalar(getattr(result, key, None))
    return summary


@contextmanager
def observe_solver_results(planner, receipts):
    replacements = []
    for name, solver in (
        ("ik", getattr(planner, "ik_solver", None)),
        ("trajopt", getattr(planner, "trajopt_solver", None)),
    ):
        original = getattr(solver, "solve_pose", None)
        if not callable(original):
            continue
        existed = "solve_pose" in vars(solver)
        previous = vars(solver).get("solve_pose")

        def observe(original, family):
            def call(*args, **kwargs):
                result = original(*args, **kwargs)
                try:
                    receipts.append(
                        dict(solver=family, **solver_result_summary(result))
                    )
                except Exception as error:
                    receipts.append(
                        dict(solver=family, capture_error=type(error).__name__)
                    )
                return result

            return call

        solver.solve_pose = observe(original, name)
        replacements.append((solver, existed, previous))
    try:
        yield
    finally:
        for solver, existed, previous in replacements:
            if existed:
                solver.solve_pose = previous
            else:
                del solver.solve_pose


def install_fixed_mount_world_filter(checker, indices):
    """Mask proven fixed mount/table pairs only in scene queries, never self cost."""
    if not indices:
        return
    if checker is None:
        raise ValueError("Static-table collision checker is unavailable")

    def mask(spheres):
        filtered = (
            spheres.clone()
            if hasattr(spheres, "clone")
            else np.array(spheres, copy=True)
        )
        # Fixed basic indexing creates no CPU index tensor during CUDA capture.
        for index in indices:
            filtered[..., index, 3] = -1.0  # cuRobo inactive-sphere sentinel.
        return filtered

    def filtered_call(original, raw):
        def call(state, *args, **kwargs):
            if raw:
                filtered = mask(state)
            else:
                filtered = copy.copy(state)
                filtered.robot_spheres = mask(state.robot_spheres)
            return original(filtered, *args, **kwargs)

        return call

    for name in (
        "get_sphere_distance",
        "get_sphere_collision",
        "get_swept_sphere_distance",
        "get_swept_sphere_collision",
        "get_sphere_distance_raw",
        "get_swept_sphere_distance_raw",
    ):
        method = getattr(checker, name, None)
        if callable(method):
            setattr(checker, name, filtered_call(method, name.endswith("_raw")))


def retime_trajectory(position, current, limits, *, source_dt, control_dt, config):
    """Preserve every planner knot and endpoint; slow joint segments as needed."""
    points = np.asarray(position, float)
    current, limits = np.asarray(current, float), np.asarray(limits, float)
    if (
        points.ndim != 2
        or points.shape[1] != 6
        or len(points) < 1
        or current.shape != (6,)
        or limits.shape != (6, 2)
        or not np.isfinite(points).all()
        or not np.isfinite(current).all()
        or not np.isfinite(limits).all()
        or np.any(limits[:, 0] >= limits[:, 1])
        or not math.isfinite(source_dt)
        or source_dt <= 0
        or not math.isfinite(control_dt)
        or control_dt <= 0
    ):
        raise ValueError("Malformed native trajectory/state/timing/limits")
    if np.any(points < limits[:, 0] - 1e-7) or np.any(points > limits[:, 1] + 1e-7):
        raise ValueError("Planner trajectory violates robot joint limits")
    if np.any(current < limits[:, 0] - 1e-7) or np.any(current > limits[:, 1] + 1e-7):
        raise ValueError("Measured robot state violates joint limits")
    output, previous = [], current
    max_delta = min(
        config["max_joint_step_rad"], config["max_joint_velocity_rad_s"] * control_dt
    )
    for index, point in enumerate(points):
        delta = float(np.max(np.abs(point - previous)))
        # First planner knot may equal the measured start; it still consumes one ACK.
        count = max(
            1,
            int(math.ceil(delta / max_delta - 1e-12)),
            int(math.ceil((source_dt if index else 0) / control_dt - 1e-12)),
        )
        if len(output) + count > config["max_trajectory_steps"]:
            raise ValueError("Retimed trajectory exceeds max_trajectory_steps")
        output.extend(
            previous + (point - previous) * (i / count) for i in range(1, count)
        )
        output.append(point.copy())
        previous = point
    return np.asarray(output, float), dict(
        method="piecewise_linear_preserve_all_planner_knots",
        source_samples=len(points),
        retimed_samples=len(output),
        source_dt=float(source_dt),
        control_dt=float(control_dt),
        max_joint_step_rad=float(max_delta),
        planner_endpoint_changed=False,
    )


class NativeCuroboGoalPlanner:
    """Reuse installed X5 cuRobo2 adaptation with one single-arm planner only."""

    def __init__(self, robot, base_pose, finger_joints, control_dt, config):
        native = import_module("env.planner_manager.curobo_planner")
        yaml = import_module("yaml")
        adapter = native.CuroboPlanner.__new__(native.CuroboPlanner)
        adapter.yml_path = str(robot.curobo_yml_path)
        adapter.dt = float(control_dt)
        adapter.robot_origin_pose = [0, 0, 0, 1, 0, 0, 0]
        adapter.active_joints_name = list(robot.arm_joints_name)
        adapter.all_joints = list(robot.arm_joints_name)
        source = Path(adapter.yml_path).read_bytes()
        yml = yaml.safe_load(source)
        # Installed YAML retains a previous asset-root path. Resolve the SAME
        # robot's URDF and meshes in memory without writing the shared SDK/assets.
        kinematics = yml["robot_cfg"]["kinematics"]
        kinematics["urdf_path"] = str(Path(robot.urdf_path).resolve(strict=True))
        kinematics["asset_root_path"] = str(Path(robot.urdf_path).resolve().parent)
        adapter.frame_bias = list(yml["planner"]["frame_bias"])
        bias = np.asarray(adapter.frame_bias, float)
        if (
            bias.shape != (3,)
            or not np.isfinite(bias).all()
            or np.any(abs(bias) > 1e-12)
        ):
            raise ValueError(
                "Nonzero native frame_bias is unverified for measured X5/table frames"
            )
        adapter.robot_cfg, _ = adapter._build_robot_and_scene_cfg(yml, 0.0)
        kinematics = adapter.robot_cfg["robot_cfg"]["kinematics"]
        self.finger_collision_dependency = prove_finger_collision_independence(
            robot.urdf_path, kinematics, robot.gripper_joints_name
        )
        self.finger_collision_independent = self.finger_collision_dependency["proved"]
        requested_locks = {
            **dict(kinematics.get("lock_joints") or {}),
            **dict(zip(robot.gripper_joints_name, map(float, finger_joints))),
        }
        self.joint_lock_strategy = partition_native_joint_locks(
            robot.urdf_path, kinematics, requested_locks
        )
        cspace = kinematics["cspace"]
        old_names = list(cspace["joint_names"])
        old_retract = list(cspace["default_joint_position"])
        adapter.cspace_joint_names = old_names
        adapter.cspace_retract_config = np.asarray(old_retract, np.float32)
        adapter._active_to_cspace_idx = [
            old_names.index(name) for name in robot.arm_joints_name
        ]
        adapter.scene_model = static_table_world(
            base_pose,
            plane_z_m=config["table_plane_z_m"],
            dimensions_m=config["table_dimensions_m"],
        )
        adapter.device_cfg = native.DeviceCfg()
        adapter.use_cuda_graph = True
        adapter.use_graph_planner = False
        adapter.motion_planner = native.MotionPlanner(
            adapter._build_motion_planner_cfg(1)
        )
        self.fixed_mount_table_contacts = fixed_mount_table_contacts(
            robot.urdf_path,
            kinematics,
            base_pose,
            plane_z_m=config["table_plane_z_m"],
            dimensions_m=config["table_dimensions_m"],
        )
        if self.fixed_mount_table_contacts:
            index_sets = []
            for model in (
                adapter.motion_planner.kinematics,
                adapter.motion_planner.ik_solver.kinematics,
            ):
                params = model.config.kinematics_config
                indices = (
                    _numpy(
                        params.get_sphere_index_from_link_name(kinematics["base_link"])
                    )
                    .astype(int)
                    .tolist()
                )
                if len(indices) != len(
                    kinematics["collision_spheres"][kinematics["base_link"]]
                ):
                    raise RuntimeError(
                        "Cannot verify fixed-base collision sphere ordering"
                    )
                index_sets.append(
                    [
                        indices[row["sphere_index"]]
                        for row in self.fixed_mount_table_contacts
                    ]
                )
            if index_sets[0] != index_sets[1]:
                raise RuntimeError("IK/TrajOpt fixed-base sphere ordering differs")
            install_fixed_mount_world_filter(
                adapter.motion_planner.scene_collision_checker, index_sets[0]
            )
        names = list(adapter.motion_planner.joint_names)
        if names != list(robot.arm_joints_name):
            raise RuntimeError("Native planner active-joint ordering differs from X5")
        self.verified_finger_locks = {}
        for solver_name, kinematic_model in (
            ("trajopt", adapter.motion_planner.kinematics),
            ("ik", adapter.motion_planner.ik_solver.kinematics),
        ):
            locked = kinematic_model.lock_jointstate
            if locked is None:
                raise RuntimeError(
                    "Native cuRobo omitted the measured finger lock state"
                )
            lock_names = list(locked.joint_names)
            values = _numpy(locked.position).reshape(-1)
            if len(lock_names) != len(values):
                raise RuntimeError("Malformed native cuRobo lock state")
            verified = {}
            for name, expected in zip(robot.gripper_joints_name, finger_joints):
                if (
                    name not in lock_names
                    or abs(values[lock_names.index(name)] - expected) > 1e-6
                ):
                    raise RuntimeError(
                        "Native cuRobo finger lock differs from measured state"
                    )
                verified[name] = float(values[lock_names.index(name)])
            self.verified_finger_locks[solver_name] = verified
        adapter.cspace_joint_names = names
        adapter.cspace_retract_config = np.asarray(
            [old_retract[old_names.index(name)] for name in names], np.float32
        )
        adapter._active_to_cspace_idx = [
            names.index(name) for name in robot.arm_joints_name
        ]
        adapter.tool_frames = list(adapter.motion_planner.tool_frames)
        if adapter.tool_frames != [robot.ee_link_name]:
            raise RuntimeError("Native planner tool frame differs from measured EEF")
        adapter.ee_link = adapter.tool_frames[0]
        adapter.motion_planner.warmup(enable_graph=False, num_warmup_iterations=1)
        self.adapter, self.native, self.config = adapter, native, config
        self.yaml_sha256 = hashlib.sha256(source).hexdigest()

    def plan(self, current, eef_target, base_pose):
        adapter = self.adapter
        relative = np.linalg.inv(
            pose_matrix(base_pose[:3], base_pose[3:])
        ) @ pose_matrix(eef_target[:3], eef_target[3:])
        target = matrix_pose(relative)
        goal = adapter._build_goal_pose(
            np.asarray(target[:3]) + np.asarray(adapter.frame_bias), target[3:]
        )
        state = adapter._build_joint_state(current)
        solver_receipts = []
        with observe_solver_results(adapter.motion_planner, solver_receipts):
            result = adapter.motion_planner.plan_pose(
                goal_tool_poses=goal,
                current_state=state,
                max_attempts=self.config["planner_attempts"],
                enable_graph_attempt=self.config["planner_attempts"] + 1,
            )
        diagnostics = dict(
            backend="installed_robodojo_curobo2_single_arm",
            planner_config_sha256=self.yaml_sha256,
            max_attempts=self.config["planner_attempts"],
            graph_planner=False,
            finger_collision_dependency=self.finger_collision_dependency,
            joint_lock_strategy=self.joint_lock_strategy,
            verified_finger_locks=self.verified_finger_locks,
            fixed_mount_table_contacts=self.fixed_mount_table_contacts,
            fixed_mount_table_policy=FIXED_MOUNT_TABLE_POLICY,
            solver_attempts=solver_receipts,
            native_result_present=result is not None,
            raw_status=(
                None if getattr(result, "status", None) is None else str(result.status)
            ),
            status_detail_available=getattr(result, "status", None) is not None,
        )
        for key in ("solve_time", "total_time", "position_error", "rotation_error"):
            value = _scalar(getattr(result, key, None))
            diagnostics[key] = (
                value if value is not None and math.isfinite(value) else None
            )
        if result is None or not adapter._is_success(result.success):
            diagnostics["failed_solver_stage"] = (
                "ik"
                if solver_receipts
                and not any(row.get("solver") == "trajopt" for row in solver_receipts)
                else (
                    "trajopt"
                    if any(row.get("solver") == "trajopt" for row in solver_receipts)
                    else "unreported"
                )
            )
            return dict(
                status="rejected",
                failure_category="planner_refused",
                diagnostics=diagnostics,
            )
        trajectory = result.get_interpolated_plan()
        names = getattr(trajectory, "joint_names", None)
        points = adapter._extract_trajectory(
            trajectory.position, batched=False, traj_joint_names=names
        )
        velocities = getattr(trajectory, "velocity", None)
        if velocities is not None:
            velocities = adapter._extract_trajectory(
                velocities, batched=False, traj_joint_names=names
            )
        return dict(
            status="planned",
            position=points,
            velocity=velocities,
            source_dt=adapter.dt,
            diagnostics=diagnostics,
        )


class GoalPlannerHost:
    def __init__(self, session, config, *, planner_factory=None):
        self.session, self.config = session, validate_goal_planner_config(config)
        self.factory = planner_factory or NativeCuroboGoalPlanner
        self.planners, self.calls, self.quarantined = {}, 0, False
        self.planner_robot_states = {}
        self.manager = session.env.robot_manager
        self.gripper_ledger = gripper_command_ledger(session)
        self.robots = {
            r.arm_name.split("_")[0]: r
            for r in self.manager.robot_list
            if r.type == "target"
        }
        if set(self.robots) != {"left", "right"}:
            raise ValueError("Goal planner requires the measured dual X5 target arms")
        self.directory = (
            Path(getattr(session, "episode_root", session.output.parent))
            / "private/goal_plans"
        )

    def _arm(self, arm):
        robot = self.robots[arm]
        if robot.ee_link_name != "link6":
            raise ValueError("Unverified EEF link; expected the measured X5 link6")
        key = self.manager.robot_key[self.manager.robot_list.index(robot)]
        base = _numpy(
            self.manager.get_link_pose(robot, robot.base_link, is_relative=True)[0]
        ).tolist()
        eef = _numpy(self.manager.get_real_endpose(robot, is_relative=True)[0]).tolist()
        joints = _numpy(self.manager.get_joint(robot)[0])
        limits = _numpy(key.data.soft_joint_pos_limits[0, robot.arm_joint_indices])
        fingers = _numpy(self.manager.get_end_effector_real_val(robot)[0])
        drive_targets = native_gripper_drive_targets(self.manager, robot)
        if (
            joints.shape != (6,)
            or limits.shape != (6, 2)
            or not np.isfinite(joints).all()
            or not np.isfinite(limits).all()
            or np.any(limits[:, 0] >= limits[:, 1])
            or fingers.shape != (2,)
            or not np.isfinite(fingers).all()
        ):
            raise ValueError("Malformed measured X5 robot state")
        pose_matrix(base[:3], base[3:])
        pose_matrix(eef[:3], eef[3:])
        tcp = dict(available=False, reason="nominal_tcp_not_enabled")
        if self.config["enable_nominal_tcp"]:
            try:
                value = nominal_tcp_calibration(robot.urdf_path)
                tcp = dict(available=True, **value)
            except (OSError, ValueError, KeyError, AttributeError) as error:
                tcp = dict(available=False, reason=str(error)[:256])
        tcp["actual_finger_joint_symmetry_error_m"] = float(
            abs(fingers[0] - fingers[1])
        )
        tcp_pose = None
        if tcp["available"]:
            tcp_pose = matrix_pose(
                pose_matrix(eef[:3], eef[3:])
                @ pose_matrix(tcp["position_in_link6"], tcp["quaternion_wxyz_in_link6"])
            )
        return dict(
            robot=robot,
            base_pose=base,
            eef_pose=eef,
            joint_positions=joints,
            joint_limits=limits,
            finger_joints=fingers,
            calibration=tcp,
            tcp_pose=tcp_pose,
            actual_finger_joints_m=fingers.tolist(),
            measured_gripper_opening_normalized=normalized_gripper_joint_position(
                robot, fingers[0]
            ),
            native_drive_target_finger_joints_m=(
                None if drive_targets is None else drive_targets.tolist()
            ),
        )

    def _coverage(self):
        return dict(
            robot_self=True,
            table=self.config["table_plane_z_m"] is not None,
            scene_objects=False,
            other_arm=False,
            attached_object=False,
            table_source=(
                "explicit_public_static_plane"
                if self.config["table_plane_z_m"] is not None
                else "not_configured_no_silent_native_table_assumption"
            ),
            robot_geometry="installed_robot_collision_spheres_with_native_ignore_pairs",
            fixed_mount_table_policy=FIXED_MOUNT_TABLE_POLICY,
        )

    def capabilities(self):
        arms = {}
        for arm in ("left", "right"):
            value = self._arm(arm)
            arms[arm] = {
                key: (item.tolist() if isinstance(item, np.ndarray) else item)
                for key, item in value.items()
                if key not in ("robot", "finger_joints")
            }
        frames = ["link6"]
        if all(value["calibration"]["available"] for value in arms.values()):
            frames.append("tcp")
        return dict(
            schema="agentbench.goal-capabilities.v1",
            version=GOAL_PLANNER_VERSION,
            pose_frame="tcp" if "tcp" in frames else "link6",
            supported_pose_frames=frames,
            frame="environment_origin",
            eef_link="link6",
            arms=arms,
            control_dt=float(self.session.metadata["control_dt"]),
            remaining_steps=max(
                0, self.session.metadata["max_episode_steps"] - self.session.step_id
            ),
            limits=copy.deepcopy(self.config),
            planner_calls_used=self.calls,
            collision_coverage=self._coverage(),
            physical_steps=0,
            last_gripper_opening_commands=copy.deepcopy(self.gripper_ledger.commands),
            last_gripper_command_sources=copy.deepcopy(self.gripper_ledger.sources),
            gripper_command_ledger=dict(
                commands=copy.deepcopy(self.gripper_ledger.commands),
                sources=copy.deepcopy(self.gripper_ledger.sources),
            ),
            legacy_observation_arm_state_semantics="measured_native_arm_joint_positions_rad",
            legacy_observation_gripper_state_semantics="normalized_native_prev_control_position; neither_measured_finger_q_nor_last_ACKed_high_level_command",
            timeout_semantics="main_thread_signal_and_return_deadline; native_CUDA_hang_requires_process_supervisor",
        )

    def plan(self, arguments):
        started = time.monotonic()
        stage = "argument_validation"
        private_trace = {}
        identifier = uuid.uuid4().hex
        result = dict(
            schema=GOAL_PLANNER_VERSION,
            status="rejected",
            plan_id=None,
            actions=[],
            physical_steps=0,
            start_step_id=self.session.step_id,
            remaining_steps=max(
                0, self.session.metadata["max_episode_steps"] - self.session.step_id
            ),
            collision_coverage=self._coverage(),
            diagnostics={},
        )
        try:
            allowed = {
                "episode_id",
                "step_id",
                "arm",
                "target_position",
                "quaternion_wxyz",
                "pose_frame",
            }
            if set(arguments) - allowed or arguments.get("arm") not in (
                "left",
                "right",
            ):
                raise ValueError(
                    "Use one arm, target_position, optional quaternion_wxyz and pose_frame"
                )
            arm = arguments["arm"]
            measured = self._arm(arm)
            measured_arms = {arm: measured}
            other_arm = "right" if arm == "left" else "left"
            measured_arms[other_arm] = self._arm(other_arm)
            frame = arguments.get(
                "pose_frame", "tcp" if measured["calibration"]["available"] else "link6"
            )
            kinematics = getattr(self.session, "kinematics", None)
            if kinematics is not None:
                kinematics.check()
            if frame not in ("link6", "tcp"):
                raise ValueError("Unknown goal pose frame")
            if frame == "tcp" and not measured["calibration"]["available"]:
                raise ValueError("Requested nominal TCP calibration is unavailable")
            quaternion = arguments.get("quaternion_wxyz", measured["eef_pose"][3:])
            target = pose_matrix(arguments["target_position"], quaternion)
            if frame == "tcp":
                offset = pose_matrix(
                    measured["calibration"]["position_in_link6"], [1, 0, 0, 0]
                )
                target = target @ np.linalg.inv(offset)
            eef_target = matrix_pose(target)
            result.update(
                arm=arm,
                pose_frame=frame,
                requested_target=copy.deepcopy(
                    {
                        key: value
                        for key, value in arguments.items()
                        if key not in ("episode_id", "step_id")
                    }
                ),
                resolved_eef_target=eef_target,
                control_dt=float(self.session.metadata["control_dt"]),
            )
            if self.quarantined:
                result["failure_category"] = "planner_quarantined_after_timeout"
                return self._save(identifier, arguments, result, started, private_trace)
            if self.calls >= self.config["max_planner_calls"]:
                result["failure_category"] = "planner_call_budget"
                return self._save(identifier, arguments, result, started, private_trace)
            self.calls += 1
            cached = self.planner_robot_states.get(arm)
            old_planner = self.planners.get(arm)
            unchanged_base = cached is not None and np.array_equal(
                cached["base_pose"], measured["base_pose"]
            )
            unchanged_fingers = cached is not None and np.array_equal(
                cached["finger_joints"], measured["finger_joints"]
            )
            finger_independent = bool(
                getattr(old_planner, "finger_collision_independent", False)
            )
            reusable = (
                old_planner is not None
                and unchanged_base
                and (unchanged_fingers or finger_independent)
            )
            if not reusable:
                stage = "planner_initialization"
                with planning_deadline(self.config["max_initialization_seconds"]):
                    self.planners[arm] = self.factory(
                        measured["robot"],
                        measured["base_pose"],
                        measured["finger_joints"],
                        result["control_dt"],
                        self.config,
                    )
                self.planner_robot_states[arm] = dict(
                    base_pose=np.asarray(measured["base_pose"], float).copy(),
                    finger_joints=measured["finger_joints"].copy(),
                )
            stage = "planning"
            with planning_deadline(self.config["max_plan_seconds"]):
                proposal = self.planners[arm].plan(
                    measured["joint_positions"], eef_target, measured["base_pose"]
                )
            result["diagnostics"] = proposal.get("diagnostics", {})
            result["diagnostics"]["planner_reused"] = reusable
            result["diagnostics"]["measured_finger_joints_m"] = measured[
                "finger_joints"
            ].tolist()
            result["diagnostics"]["cached_locked_finger_joints_m"] = (
                self.planner_robot_states[arm]["finger_joints"].tolist()
            )
            if proposal.get("status") != "planned":
                result["failure_category"] = proposal.get(
                    "failure_category", "planner_refused"
                )
                result["failure_stage"] = stage
                return self._save(identifier, arguments, result, started, private_trace)
            stage = "trajectory_validation"
            source_points = np.asarray(proposal["position"], float)
            private_trace["native_joint_trajectory"] = dict(
                joint_names=list(measured["robot"].arm_joints_name),
                positions=source_points.tolist(),
                source_dt=proposal.get("source_dt"),
            )
            if proposal.get("velocity") is not None:
                private_trace["native_joint_trajectory"]["velocities"] = np.asarray(
                    proposal["velocity"], float
                ).tolist()
            if (
                source_points.ndim != 2
                or source_points.shape[1] != 6
                or not len(source_points)
                or np.max(np.abs(source_points[0] - measured["joint_positions"]))
                > self.config["max_start_joint_error_rad"]
            ):
                raise ValueError("Native trajectory does not start at measured joints")
            steps, retiming = retime_trajectory(
                source_points,
                measured["joint_positions"],
                measured["joint_limits"],
                source_dt=float(proposal["source_dt"]),
                control_dt=result["control_dt"],
                config=self.config,
            )
            if len(steps) > result["remaining_steps"]:
                result["failure_category"] = "remaining_native_step_budget"
                return self._save(identifier, arguments, result, started, private_trace)
            held_commands = copy.deepcopy(self.gripper_ledger.commands)
            hold_state = np.concatenate(
                [
                    np.r_[
                        measured_arms[name]["joint_positions"],
                        held_commands[name],
                    ]
                    for name in ("left", "right")
                ]
            )
            actions = np.repeat(hold_state[None, :], len(steps), axis=0)
            offset = 0 if arm == "left" else 7
            actions[:, offset : offset + 6] = steps
            result.update(
                status="planned",
                plan_id=identifier,
                actions=actions.tolist(),
                source_dt=float(proposal["source_dt"]),
                retiming=retiming,
                planned_steps=len(actions),
                held_gripper_opening_commands=copy.deepcopy(held_commands),
                held_joint_positions={
                    name: measured_arms[name]["joint_positions"].tolist()
                    for name in ("left", "right")
                },
                source_trajectory_sha256=hashlib.sha256(
                    json.dumps(
                        private_trace["native_joint_trajectory"],
                        allow_nan=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode()
                ).hexdigest(),
            )
        except PlanningDeadline as error:
            private_trace["failure_traceback"] = traceback.format_exc()
            self.quarantined = True
            result.update(
                failure_category="planner_timeout",
                failure_stage=stage,
                message=str(error),
            )
        except (ValueError, KeyError, TypeError) as error:
            private_trace["failure_traceback"] = traceback.format_exc()
            result.update(
                failure_category=(
                    "invalid_goal_or_trajectory"
                    if stage in ("argument_validation", "trajectory_validation")
                    else "planner_unavailable"
                ),
                failure_stage=stage,
                error_type=type(error).__name__,
                message=str(error)[:256],
            )
        except Exception as error:
            private_trace["failure_traceback"] = traceback.format_exc()
            result.update(
                failure_category="planner_unavailable",
                failure_stage=stage,
                error_type=type(error).__name__,
                message=str(error)[:256],
            )
        return self._save(identifier, arguments, result, started, private_trace)

    def _save(self, identifier, arguments, result, started, private_trace):
        result["diagnostics"].update(
            planning_elapsed_seconds=time.monotonic() - started,
            planner_calls_used=self.calls,
        )
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"{identifier}.json"

        def audit_safe(value):
            if isinstance(value, dict):
                return {key: audit_safe(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [audit_safe(item) for item in value]
            if isinstance(value, float) and not math.isfinite(value):
                return {"invalid_nonfinite_number": str(value)}
            return value

        with path.open("x", encoding="utf-8") as stream:
            json.dump(
                dict(
                    request=audit_safe(arguments),
                    response=result,
                    private_trace=audit_safe(private_trace),
                ),
                stream,
                allow_nan=False,
                separators=(",", ":"),
            )
        return result


def install_goal_planner(session_class, config=None, *, planner_factory=None):
    """Install only two process-local RPC operations; all old operations are exact."""
    config = validate_goal_planner_config(config)
    original = session_class.dispatch

    def dispatch(self, operation, arguments):
        if operation == "reset":
            result = original(self, operation, arguments)
            gripper_command_ledger(self)
            return result
        if operation == "chunk_step":
            actions = np.asarray(arguments["actions"], float)
            if actions.shape != (1, 14):
                raise ValueError("Goal harness requires exactly one 14D action per ACK")
            ledger = gripper_command_ledger(self)
            result = original(self, operation, arguments)
            ledger.record_ack(result)
            return result
        if operation not in ("goal_capabilities", "goal_plan"):
            return original(self, operation, arguments)
        self._check_identity(arguments["episode_id"], arguments["step_id"])
        if operation == "goal_plan" and (
            self.finished or self.terminated or self.truncated
        ):
            raise ValueError("Goal planning is unavailable after native episode end")
        if not hasattr(self, "_agentbench_goal_planner"):
            self._agentbench_goal_planner = GoalPlannerHost(
                self, config, planner_factory=planner_factory
            )
        host = self._agentbench_goal_planner
        return (
            host.capabilities()
            if operation == "goal_capabilities"
            else host.plan(arguments)
        )

    session_class.dispatch = dispatch
    return dict(
        version=GOAL_PLANNER_VERSION,
        configuration=copy.deepcopy(config),
        rpc_operations=["goal_capabilities", "goal_plan"],
        single_action_ack_required=True,
        server_execution=False,
    )
