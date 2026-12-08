"""Passive, simulator-side evidence for deferred process questions.

Native checks are observed on their existing path, never evaluated again. The
native action receipt is written after this recorder; frames contain its intended
path and the close-time verifier binds the actual receipt without editing frames.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import wraps
import inspect
import io
import math
from pathlib import Path

import numpy as np

from ..storage import file_sha, fingerprint, utc, write_bytes_new, write_new


FRAME_SCHEMA = "agentbench.process-frame.v1"
CONTRACT_SCHEMA = "agentbench.process-capture-contract.v1"
GOAL_PHYSICAL_SCHEMA = "agentbench.goal-physical-observation.v1"
_KINDS = ("Rigid", "Geometry", "Articulation", "Garment", "Fluid", "Dynamic")
_REWARD_FIELDS = (
    "check_list",
    "final_check_list",
    "trigger_check_list",
    "query_list",
    "trigger_query_list",
    "score_list",
    "score_achieved",
    "score_completed_count",
    "score_meta",
    "score_trigger_meta",
    "final_score_list",
    "final_score_achieved",
    "final_score_completed_count",
    "final_score_meta",
    "_gated_score_lst",
)
_PARSER_FIELDS = ("pre_state", "robot_origin_endpose", "joint_ratio_transition_state")
_ENV_FIELDS = ("success", "end_flag", "take_action_cnt")
_TASK_FIELDS = {
    "imitate_sorting_sequence": (
        "query_support_times",
        "support_checked",
        "target_label",
        "aim_label",
        "target_place_tag",
    ),
    "play_tic_tac_toe": ("query_support_times", "pending_support_check"),
}
_DIRECT_PARSER_METHODS = (
    "is_A_xy_close_to_B_support_point",
    "is_A_point_above_B_point_by_z_range",
    "all_robot_back_to_origin",
)
_CONFIG_FIELDS = frozenset(
    (
        "label",
        "category",
        "category_idx",
        "check_mode",
        "default_ori",
        "default_pos",
        "dynamic_layout",
        "group",
        "margin",
        "need_check_stable",
        "physics",
        "place_tag",
        "qpos",
        "relative_plane",
        "rotate_deg",
        "rotate_rand",
        "scale",
        "shared_y",
        "symmetric_index",
        "symmetric_total",
        "visual",
        "xlim",
        "ylim",
        "zlim",
        "inst_name",
        "name",
        "type",
        "prim_path",
        "usd_path",
        "asset_path",
        "model_id",
    )
)
_METADATA_FIELDS = frozenset(
    (
        "label",
        "name",
        "category",
        "category_idx",
        "model_id",
        "scale",
        "type",
        "active",
        "passive",
        "bbox",
        "bbox_vertices",
        "local_bbox",
        "bounding_box",
        "geometry",
        "functional",
        "support",
        "joints",
        "joint_names",
        "tags",
        "description",
        "semantic",
        "usd_path",
        "asset_path",
        "root",
        "instance_name",
        "inst_name",
    )
)
_REQUIRED = (
    "observation",
    "truth",
    "measurements",
    "reward_observer",
    "reward_state",
    "object_metadata",
)
_CREDENTIAL_FIELDS = frozenset(
    (
        "api_key",
        "access_token",
        "refresh_token",
        "authorization",
        "password",
        "secret",
        "wandb_api_key",
    )
)


class ProcessCaptureInvalid(RuntimeError):
    category = "process_capture_incomplete"


def _fail(reason):
    raise ProcessCaptureInvalid(reason)


def _goal_physical_source(env, session, root):
    """Bind goal calibration to raw robot getters at the already observed tick."""
    from .goal_planner import native_gripper_drive_targets

    manager = env.robot_manager
    robots = {
        robot.arm_name.split("_")[0]: robot
        for robot in manager.robot_list
        if robot.type == "target"
    }
    if set(robots) != {"left", "right"}:
        _fail("goal_physical_robot_set_invalid")
    joints, fingers, scales, signs, drives, available = [], [], [], [], [], []
    for arm in ("left", "right"):
        robot = robots[arm]
        joint = _array(manager.get_joint(robot)[0])
        finger = _array(manager.get_end_effector_real_val(robot)[0])
        scale = _array(robot.gripper_scale)
        sign = robot.gripper_move["sign"]
        if (
            joint.shape != (6,)
            or finger.shape != (2,)
            or scale.shape != (2,)
            or scale[1] <= scale[0]
            or type(sign) not in (int, float)
            or sign not in (-1, 1)
        ):
            _fail("goal_physical_robot_values_invalid")
        drive = native_gripper_drive_targets(manager, robot)
        joints.append(joint)
        fingers.append(finger)
        scales.append(scale)
        signs.append(int(sign))
        available.append(drive is not None)
        drives.append(np.zeros(2) if drive is None else drive)
    poses = np.concatenate(
        [session.obs["eef_positions"], session.obs["eef_quaternions_wxyz"]], axis=1
    )
    buffer = io.BytesIO()
    np.savez_compressed(
        buffer,
        schema=np.array(GOAL_PHYSICAL_SCHEMA),
        episode_id=np.array(session.episode_id),
        native_step_id=np.array(session.step_id, dtype=np.int64),
        arm_joint_positions_rad=np.asarray(joints),
        finger_joint_positions_m=np.asarray(fingers),
        eef_poses_environment_wxyz=poses,
        gripper_scale_m=np.asarray(scales),
        gripper_move_sign=np.asarray(signs, dtype=np.int64),
        finger_joint_drive_targets_m=np.asarray(drives),
        drive_target_available=np.asarray(available, dtype=bool),
    )
    relative = f"private/process_robot_state/step-{session.step_id:06d}.npz"
    digest = write_bytes_new(Path(root) / relative, buffer.getvalue())
    return dict(schema=GOAL_PHYSICAL_SCHEMA, path=relative, sha256=digest)


def _array(value):
    if type(value).__module__.split(".")[0] == "torch":
        value = value.detach().cpu().numpy()
    result = np.asarray(value)
    if result.dtype.kind not in "biuf" or not np.isfinite(result).all():
        _fail("nonfinite_or_nonnumeric_signal")
    return result


def _safe(value, depth=0):
    """Serialize known signal values; never repr, pickle or inspect an object."""
    if depth > 32:
        _fail("signal_nesting_limit")
    if type(value).__module__.split(".")[0] == "omegaconf":
        from omegaconf import OmegaConf

        # Preserve configuration data without resolving new environment-based
        # interpolations or treating the container as an arbitrary Python object.
        return _safe(
            OmegaConf.to_container(value, resolve=False, enum_to_str=True), depth + 1
        )
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            _fail("nonfinite_signal_value")
        return value
    if isinstance(value, np.generic):
        return _safe(value.item(), depth + 1)
    if isinstance(value, np.ndarray) or type(value).__module__.split(".")[0] == "torch":
        return _safe(_array(value).tolist(), depth + 1)
    if isinstance(value, (tuple, list)):
        return [_safe(part, depth + 1) for part in value]
    if isinstance(value, Mapping):
        if any(type(key) is str and key.lower() in _CREDENTIAL_FIELDS for key in value):
            _fail("credential_field_not_a_signal")
        if all(type(key) is str for key in value):
            return {key: _safe(part, depth + 1) for key, part in value.items()}
        # Native transition caches use tuple keys. Preserve their values exactly
        # as records rather than stringifying keys or dumping a private object.
        return {
            "entries": [
                {"key": _safe(key, depth + 1), "value": _safe(part, depth + 1)}
                for key, part in value.items()
            ]
        }
    if inspect.ismethod(value) or inspect.isfunction(value):
        return {"callable": f"{value.__module__}.{value.__qualname__}"}
    _fail("unsupported_signal_value")


def _selected(value, fields):
    if type(value).__module__.split(".")[0] == "omegaconf":
        from omegaconf import OmegaConf

        value = OmegaConf.to_container(value, resolve=False, enum_to_str=True)
    if not isinstance(value, Mapping):
        _fail("metadata_not_a_mapping")
    kept = {key: _safe(part) for key, part in value.items() if key in fields}
    omitted = sorted(key for key in value if type(key) is str and key not in fields)
    return kept, omitted


def _cap(required, status, source, reason=None):
    row = dict(required=required, status=status, source=source)
    if reason is not None:
        row["reason"] = reason
    return row


class ProcessRecorder:
    native_evaluator = "robodojo_native_reward_manager"

    def __init__(self, env, layout, episode_root, task):
        self.env, self.layout, self.root, self.task = (
            env,
            layout,
            Path(episode_root),
            task,
        )
        self.reward_manager = None
        self.observers = {}
        self.parser = None
        self.parser_observers = {}
        self.events = []
        self.event_errors = []
        self.sequence = 0
        self.next_step = 0
        self.episode = None
        self.initial_time = None

    def install(self):
        """Observe an owned manager before reset; leave native call count intact."""
        manager = self.env.reward_manager
        if self.observers:
            self._check_observers()
            return
        if getattr(manager, "_agentbench_process_recorder", None) is not None:
            _fail("another_process_recorder_installed")
        for name in ("call_func_parser", "check_once"):
            if not callable(getattr(manager, name, None)):
                _fail("required_native_reward_method_missing")
        self.reward_manager = manager
        for name in ("call_func_parser", "check_once"):
            original = getattr(manager, name)
            observer = self._observer(name, original)
            setattr(manager, name, observer)
            self.observers[name] = observer
        if self.task == "play_tic_tac_toe":
            self.parser = manager.func_parser
            for name in _DIRECT_PARSER_METHODS:
                original = getattr(self.parser, name, None)
                if not callable(original):
                    _fail("required_direct_parser_method_missing")
                observer = self._observer(name, original, via="parser_method")
                setattr(self.parser, name, observer)
                self.parser_observers[name] = observer
        manager._agentbench_process_recorder = self

    def _check_observers(self):
        if (
            self.env.reward_manager is not self.reward_manager
            or not self.observers
            or any(
                getattr(self.reward_manager, name, None) is not observer
                for name, observer in self.observers.items()
            )
        ):
            _fail("native_reward_observer_replaced")
        if self.parser_observers and (
            self.reward_manager.func_parser is not self.parser
            or any(
                getattr(self.parser, name, None) is not observer
                for name, observer in self.parser_observers.items()
            )
        ):
            _fail("native_parser_observer_replaced")

    def _observer(self, name, original, *, via="reward_manager"):
        @wraps(original)
        def observed(*args, **kwargs):
            index = self.sequence
            self.sequence += 1
            event = dict(
                sequence=index,
                kind="check" if name == "check_once" else "predicate",
                observed_via=via,
            )
            # Diagnostic capture must not replace the original native return or
            # exception. Serialization failures invalidate the next recorded frame.
            try:
                event["native_control_step"] = int(self.env.take_action_cnt[0])
                event["function"] = name
                event["arguments"] = _safe(dict(positional=list(args), keyword=kwargs))
                if (
                    name == "call_func_parser"
                    and args
                    and isinstance(args[0], (tuple, list))
                ):
                    event["predicate_name"] = _safe(args[0][0])
                elif via == "parser_method":
                    event["predicate_name"] = name
            except Exception as error:
                self.event_errors.append(type(error).__name__)
            try:
                result = original(*args, **kwargs)
            except BaseException as error:
                event.update(status="raised", exception_type=type(error).__name__)
                self.events.append(event)
                raise
            try:
                event.update(status="returned", return_value=_safe(result))
            except Exception as error:
                self.event_errors.append(type(error).__name__)
            self.events.append(event)
            return result

        return observed

    def _path(self, relative):
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts:
            _fail("evidence_path_not_relative")
        target = self.root / path
        if (
            not target.is_file()
            or any(
                (self.root / Path(*path.parts[:i])).is_symlink()
                for i in range(1, len(path.parts) + 1)
            )
            or not target.resolve().is_relative_to(self.root.resolve())
        ):
            _fail("required_evidence_missing_or_escaping")
        return target

    def _measurements(self, session, measurements):
        try:
            result = _safe(measurements)
            cameras = result["cameras"]
            if set(cameras) != {"cam_head", "cam_left_wrist", "cam_right_wrist"}:
                _fail("calibration_invalid")
            for camera, data in cameras.items():
                k = _array(data["intrinsic_matrix"])
                transform = _array(data["T_environment_camera_opencv"])
                native = "cam_high" if camera == "cam_head" else camera
                image = np.asarray(session.obs[native])
                if (
                    k.shape != (3, 3)
                    or transform.shape != (4, 4)
                    or k[0, 0] <= 0
                    or k[1, 1] <= 0
                    or np.allclose(k, np.eye(3))
                    or data["image_shape_hwc"] != list(image.shape)
                    or not np.allclose(transform[3], [0, 0, 0, 1])
                ):
                    _fail("calibration_invalid")
            if result["coordinate_frame"] != "environment_origin":
                _fail("calibration_invalid")
        except (KeyError, TypeError, ValueError, ProcessCaptureInvalid):
            _fail("calibration_invalid")
        return result

    def _clock(self, session, capabilities):
        dt = float(session.metadata["control_dt"])
        if not math.isfinite(dt) or dt <= 0:
            _fail("native_control_dt_invalid")
        actual, index = None, None
        source = "env.sim SDK SimulationContext read-only clock properties"
        try:
            # BaseEnv.sim is an IsaacRLEnv; BaseEnv.render uses sim.sim for the
            # actual SDK context. Direct contexts remain supported by fixtures.
            context = getattr(self.env.sim, "sim", self.env.sim)
            if context is not self.env.sim:
                source = "env.sim.sim SDK SimulationContext read-only clock properties"
            value = float(context.current_time)
            step = context.current_time_step_index
            if (
                math.isfinite(value)
                and isinstance(step, (int, np.integer))
                and step >= 0
            ):
                actual, index = value, int(step)
        except Exception:
            pass
        capabilities["actual_clock"] = _cap(
            False,
            "captured" if actual is not None else "unavailable",
            source,
        )
        if session.step_id == 0:
            self.initial_time = actual
        return dict(
            native_control_dt=dt,
            nominal_time_seconds=session.step_id * dt,
            actual_sim_time_seconds=actual,
            actual_physics_step_index=index,
            episode_actual_time_seconds=(
                actual - self.initial_time
                if actual is not None and self.initial_time is not None
                else None
            ),
            wall_utc=utc(),
        )

    def _reward_state(self):
        manager = self.reward_manager
        for name in ("check_list", "final_check_list", "trigger_check_list"):
            if not hasattr(manager, name):
                _fail("required_native_reward_state_missing")
        state = {
            name: _safe(getattr(manager, name))
            for name in _REWARD_FIELDS
            if hasattr(manager, name)
        }
        state["unavailable_fields"] = [
            name for name in _REWARD_FIELDS if not hasattr(manager, name)
        ]
        parser = getattr(manager, "func_parser", None)
        if any(not hasattr(parser, name) for name in _PARSER_FIELDS):
            _fail("required_native_parser_state_missing")
        state["parser"] = {
            name: _safe(getattr(parser, name))
            for name in _PARSER_FIELDS
            if hasattr(parser, name)
        }
        state["parser_unavailable_fields"] = [
            name for name in _PARSER_FIELDS if not hasattr(parser, name)
        ]
        state["environment"] = {
            name: _safe(getattr(self.env, name))
            for name in _ENV_FIELDS
            if hasattr(self.env, name)
        }
        state["environment_unavailable_fields"] = [
            name for name in _ENV_FIELDS if not hasattr(self.env, name)
        ]
        return state

    def _task_state(self, capabilities):
        fields = _TASK_FIELDS.get(self.task)
        if fields is None:
            capabilities["task_state"] = _cap(
                False, "not_applicable", "task has no declared NPC cache"
            )
            return {}
        if any(not hasattr(self.env, name) for name in (*fields, "support_arm_action")):
            _fail("required_native_task_state_missing")
        queues = self.env.support_arm_action
        if not isinstance(queues, (tuple, list)) or len(queues) != 1:
            _fail("native_support_arm_queue_invalid")
        if not all(isinstance(queue, (tuple, list)) for queue in queues):
            _fail("native_support_arm_queue_invalid")
        state = {name: _safe(getattr(self.env, name)) for name in fields}
        # The original queue may contain many future controller commands. Only
        # its remaining lengths are needed for the observed playback phase; no
        # full future trajectory or arbitrary SDK command object is exported.
        state["support_arm_queue_remaining"] = [len(queue) for queue in queues]
        state["support_arm_queue_scope"] = (
            "lengths only; future commands not serialized"
        )
        counts = state["query_support_times"]
        if (
            not isinstance(counts, list)
            or len(counts) != 1
            or type(counts[0]) is not int
            or counts[0] < 0
        ):
            _fail("native_task_counter_invalid")
        if self.task == "imitate_sorting_sequence":
            if (
                not isinstance(state["support_checked"], list)
                or len(state["support_checked"]) != 1
                or type(state["support_checked"][0]) is not bool
            ):
                _fail("native_task_flag_invalid")
            for name in ("target_label", "aim_label", "target_place_tag"):
                values = state[name]
                if (
                    not isinstance(values, list)
                    or len(values) != 5
                    or any(
                        not isinstance(group, list) or len(group) != 1
                        for group in values
                    )
                ):
                    _fail("native_task_demonstration_mapping_invalid")
        else:
            pending = state["pending_support_check"]
            if (
                not isinstance(pending, list)
                or len(pending) != 1
                or (
                    pending[0] is not None
                    and (
                        not isinstance(pending[0], list)
                        or len(pending[0]) != 2
                        or any(
                            type(value) is not int or value < 0 for value in pending[0]
                        )
                        or pending[0][0] > 3
                        or pending[0][1] > 8
                    )
                )
            ):
                _fail("native_task_opponent_selection_invalid")
        capabilities["task_state"] = _cap(
            True, "captured", "native task cache fields and support queue lengths"
        )
        return state

    def _objects(self):
        instances = {}
        for obj in self.env.scene_manager.get_objects(env_ids=[0]).values():
            config = getattr(obj, "instance_config", {})
            label = config.get("label") if isinstance(config, Mapping) else None
            if label:
                if label in instances and instances[label] is not obj:
                    _fail("duplicate_native_object_label")
                instances[label] = obj
        declared = {}
        for kind in _KINDS:
            for group in self.layout.get(kind, {}).values():
                for config in group:
                    label = config["label"]
                    if label in declared:
                        _fail("duplicate_declared_object_label")
                    declared[label] = (kind, config)
        if set(declared) - set(instances):
            _fail("declared_object_missing")
        return declared, instances

    def _metadata(self, declared, instances):
        rows = {}
        manager = getattr(self.env.scene_manager, "layout_manager", None)
        getter = getattr(manager, "get_instance_metadata", None)
        if declared and not callable(getter):
            _fail("required_instance_metadata_getter_missing")
        for label, (kind, declared_config) in declared.items():
            obj = instances[label]
            try:
                metadata = getter(env_idx=0, label=label)
            except Exception:
                _fail("required_instance_metadata_read_failed")
            if metadata is None:
                _fail("declared_object_metadata_missing")
            config, omitted_config = _selected(obj.instance_config, _CONFIG_FIELDS)
            details, omitted_metadata = _selected(metadata, _METADATA_FIELDS)
            rows[label] = dict(
                kind=kind,
                instance_config=config,
                metadata=details,
                declared_config=_selected(declared_config, _CONFIG_FIELDS)[0],
                omitted_instance_config_keys=omitted_config,
                omitted_metadata_keys=omitted_metadata,
                source="native object.instance_config and LayoutManager.get_instance_metadata",
            )
        return rows

    def _object_states(self, declared, instances, metadata, capabilities):
        rows = {}
        for label, (kind, _) in declared.items():
            if kind != "Articulation":
                continue
            obj = instances[label]
            getter = getattr(obj, "get_all_joints_info", None)
            if not callable(getter):
                _fail("required_articulation_joint_getter_missing")
            try:
                joints = _safe(getter())
            except Exception:
                _fail("required_articulation_joint_read_failed")
            if type(joints) is not dict or not joints:
                _fail("required_articulation_joint_state_missing")
            row = dict(
                joints=joints, source="native ArticulationObject.get_all_joints_info"
            )
            capabilities[f"joints:{label}"] = _cap(True, "captured", row["source"])
            links = {}
            for side in ("active", "passive"):
                fields = metadata[label]["metadata"].get(side, {})
                points = [
                    info
                    for group in ("functional", "support")
                    for info in fields.get(group, {}).values()
                ]
                for info in points:
                    link = info.get("base_link")
                    if link and link not in links:
                        read = getattr(obj, "get_link_pose", None)
                        if not callable(read):
                            links[link] = dict(
                                status="unavailable", source="native get_link_pose"
                            )
                        else:
                            try:
                                value = read(link)
                                if isinstance(value, (tuple, list)) and len(value) == 2:
                                    position, quaternion = _array(value[0]), _array(
                                        value[1]
                                    )
                                    if position.size != 3 or quaternion.size != 4:
                                        _fail("articulation_link_pose_invalid")
                                    pose = np.r_[
                                        position.reshape(3), quaternion.reshape(4)
                                    ]
                                else:
                                    pose = _array(value).reshape(-1)
                                if pose.shape != (7,):
                                    _fail("articulation_link_pose_invalid")
                                links[link] = dict(
                                    status="captured",
                                    pose_world=pose.tolist(),
                                    source="native ArticulationObject.get_link_pose -> USD Default ComputeLocalToWorldTransform",
                                    backend_verified=False,
                                )
                            except Exception:
                                links[link] = dict(
                                    status="unavailable",
                                    source="native get_link_pose",
                                    reason="native_link_read_failed_or_invalid",
                                )
                        capabilities[f"link:{label}:{link}"] = _cap(
                            False,
                            links[link]["status"],
                            "native ArticulationObject.get_link_pose -> USD Default ComputeLocalToWorldTransform",
                        )
            row["links"] = links
            rows[label] = row
        return rows

    def _particles(self, session, declared, instances, capabilities):
        rows = []
        for label, (kind, _) in declared.items():
            if kind not in ("Garment", "Fluid"):
                continue
            obj = instances[label]
            if kind == "Garment":
                view = getattr(obj, "_cloth_prim_view", None)
                physics = getattr(view, "_physics_view", None)
                if (
                    view is None
                    or physics is None
                    or not callable(getattr(view, "is_physics_handle_valid", None))
                    or not view.is_physics_handle_valid()
                    or getattr(physics, "count", None) != 1
                    or not callable(getattr(view, "get_world_positions", None))
                ):
                    _fail("cloth_live_view_unavailable")
                try:
                    positions = _array(view.get_world_positions())
                except Exception:
                    _fail("particle_positions_invalid")
                if positions.ndim != 3 or positions.shape[0] != 1:
                    _fail("particle_positions_invalid")
                positions = positions[0]
                source = "native particle cloth tensor view.get_world_positions"
                coordinate_frame, verified, transform = "world", True, {}
            else:
                getter = getattr(obj, "get_particle_positions", None)
                if not callable(getter):
                    _fail("native_fluid_particle_getter_missing")
                try:
                    positions = _array(getter()[0])
                except (TypeError, IndexError, ProcessCaptureInvalid):
                    _fail("particle_positions_invalid")
                source = "native FluidObject.get_particle_positions()[0]"
                coordinate_frame, verified = "native_fluid_local", False
                transform = dict(
                    init_pos=_safe(getattr(obj, "init_pos", None)),
                    init_ori=_safe(getattr(obj, "init_ori", None)),
                )
                if transform["init_pos"] is None or transform["init_ori"] is None:
                    _fail("native_fluid_transform_missing")
                position, quaternion = _array(transform["init_pos"]), _array(
                    transform["init_ori"]
                )
                if (
                    position.shape != (3,)
                    or quaternion.shape != (4,)
                    or np.linalg.norm(quaternion) < 1e-8
                ):
                    _fail("native_fluid_transform_invalid")
                capabilities[f"fluid_backend:{label}"] = _cap(
                    False,
                    "unverified",
                    source,
                    "native predicate input captured; live PhysX backend not proved by this getter",
                )
            if positions.ndim != 2 or positions.shape[1] != 3 or len(positions) == 0:
                _fail("particle_positions_invalid")
            path = f"private/process_particles/step-{session.step_id:06d}-{fingerprint(label)[:16]}.npz"
            buffer = io.BytesIO()
            np.savez_compressed(buffer, positions=positions)
            digest = write_bytes_new(self.root / path, buffer.getvalue())
            rows.append(
                dict(
                    label=label,
                    kind=kind,
                    status="captured",
                    path=path,
                    sha256=digest,
                    array="positions",
                    shape=list(positions.shape),
                    dtype=str(positions.dtype),
                    coordinate_frame=coordinate_frame,
                    source=source,
                    backend_verified=verified,
                    **transform,
                )
            )
            capabilities[f"particles:{label}"] = _cap(True, "captured", source)
        return rows

    def record(self, session, *, truth_ref, measurements, sensor_refs=None):
        """Capture one post-control observation, including the initial step zero."""
        self._check_observers()
        step, episode = session.step_id, session.episode_id
        if (
            type(step) is not int
            or step != self.next_step
            or not isinstance(episode, str)
            or not episode
            or (self.episode is not None and episode != self.episode)
            or int(self.env.take_action_cnt[0]) != step
        ):
            _fail("process_frame_identity_or_step_mismatch")
        for camera in ("cam_high", "cam_left_wrist", "cam_right_wrist"):
            image = np.asarray(session.obs.get(camera))
            if (
                image.dtype != np.uint8
                or image.ndim != 3
                or image.shape[2] != 3
                or not image.size
            ):
                _fail("required_rgb_observation_invalid")
        for key, shape in (
            ("states", (14,)),
            ("eef_positions", (2, 3)),
            ("eef_quaternions_wxyz", (2, 4)),
        ):
            if _array(session.obs.get(key)).shape != shape:
                _fail("required_robot_observation_invalid")
        observation_path = f"sim/{episode}/observations/{step:06d}.npz"
        observation = dict(
            path=observation_path, sha256=file_sha(self._path(observation_path))
        )
        if type(truth_ref) is not dict or set(truth_ref) != {"path", "sha256"}:
            _fail("truth_reference_invalid")
        if file_sha(self._path(truth_ref["path"])) != truth_ref["sha256"]:
            _fail("truth_reference_hash_mismatch")
        measured = self._measurements(session, measurements)
        if self.event_errors:
            _fail("native_event_serialization_incomplete")
        if any(event["native_control_step"] > step for event in self.events):
            _fail("native_event_without_matching_control_ack")
        capabilities = {name: _cap(True, "captured", name) for name in _REQUIRED}
        capabilities["contact"] = _cap(
            False,
            "unavailable",
            "not instrumented",
            "no verified native contact channel; no grasp truth inferred",
        )
        capabilities["extra_sensors"] = _cap(
            False,
            "captured" if sensor_refs else "unavailable",
            "scoped original raw observation",
        )
        clock = self._clock(session, capabilities)
        declared, instances = self._objects()
        metadata = self._metadata(declared, instances)
        object_states = self._object_states(declared, instances, metadata, capabilities)
        particles = self._particles(session, declared, instances, capabilities)
        reward_state = self._reward_state()
        task_state = self._task_state(capabilities)
        row = dict(
            schema=FRAME_SCHEMA,
            episode_id=episode,
            task_name=self.task,
            native_step_id=step,
            video_frame_index=step,
            observation=observation,
            preceding_action_path=(
                None if step == 0 else f"sim/{episode}/action_{step-1:06d}.json"
            ),
            preceding_action_status=(
                "not_applicable" if step == 0 else "pending_native_write"
            ),
            truth=_safe(truth_ref),
            measurements=measured,
            clock=clock,
            reward_state=reward_state,
            task_state=task_state,
            events=sorted(self.events, key=lambda event: event["sequence"]),
            object_metadata=metadata,
            object_states=object_states,
            particles=particles,
            extra_sensors=_safe(sensor_refs or []),
            capabilities=capabilities,
        )
        goal_interface = bool(getattr(session, "agentbench_goal_interface", False))
        if goal_interface:
            row["robot_physical_source"] = _goal_physical_source(
                self.env, session, self.root
            )
        if step == 0:
            write_new(
                self.root / "private/process_capture_contract.json",
                dict(
                    schema=CONTRACT_SCHEMA,
                    native_evaluator=self.native_evaluator,
                    frame_schema=FRAME_SCHEMA,
                    episode_id=episode,
                    task_name=self.task,
                    required_channels=[
                        name for name, cap in capabilities.items() if cap["required"]
                    ],
                    capabilities=capabilities,
                    object_metadata=metadata,
                    reward_state_fields=list(_REWARD_FIELDS),
                    parser_state_fields=list(_PARSER_FIELDS),
                    native_reward_registration=reward_state,
                    task_state_fields=(
                        [
                            *_TASK_FIELDS[self.task],
                            "support_arm_queue_remaining",
                            "support_arm_queue_scope",
                        ]
                        if self.task in _TASK_FIELDS
                        else []
                    ),
                    task_state=task_state,
                    direct_parser_methods=list(self.parser_observers),
                    predicate_event_semantics="Only native evaluated calls are recorded; absent calls are not_evaluated, never false.",
                    candidate_calls_added=0,
                    predicate_calls_added=0,
                    physical_steps_added=0,
                    **(
                        {"robot_measurement_protocol": GOAL_PHYSICAL_SCHEMA}
                        if goal_interface
                        else {}
                    ),
                    question_appendix_limits=[
                        "fresh observer of causal prefix; not exact controller private memory",
                        "only recorded and verified signals may ground later questions",
                        "native predicate events record evaluations; unevaluated checks are not false",
                        "contact and grasp are unavailable; fluid backend remains unverified",
                    ],
                ),
            )
        write_new(self.root / "private/process_trace" / f"step-{step:06d}.json", row)
        self.episode = episode
        self.next_step += 1
        self.events.clear()
        return row
