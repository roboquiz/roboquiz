"""Simulator-side hooks of the ``roboquiz`` family (RoboQuiz ``simulator/``, the shared 600 scenes).

The native reset is RoboQuiz's own: its seed manager places the episode layout, the scene settles, the task binds
the episode through ``load_episode`` (``env.evaluation_episode_dirs``). Inside that one reset this backend then
restores the recording's measured frame 0: the robot joints always, the object poses when the layout is rigid
only (cloth and fluid keep the simulator's own initialization). Every restored quantity is measured back and
written to ``private/id24_reset.json``; the zero-model qualification compares it with the recording.
"""

from __future__ import annotations

from copy import deepcopy
import inspect
import os
from pathlib import Path
from types import MethodType

from ..id24.roboquiz import CONVEYOR
from ..id24.runtime import ID24RuntimeError, NEW7
from ..storage import file_sha

# Frame-0 restore tolerance of the rigid backend (position m, rotation deg).
POSITION_TOLERANCE_M, ROTATION_TOLERANCE_DEG = 0.003, 3.0
NONRIGID_KINDS = ("Garment", "Fluid")


def configure_process(case, episode_root):
    """Process settings read by the simulator's task adapters and Metrics loggers (before any native import)."""
    spec = case["id24_roboquiz"]
    os.environ["SINGLE_LAYOUT"] = spec["source_layout_path"]
    os.environ["ROBOQUIZ_RULE_PROFILE"] = "strict"
    for name in ("ROBOQUIZ_LAYOUT_PATH", "ROBOEXAM_LAYOUT_PATH"):
        os.environ.pop(name, None)
    metrics = Path(episode_root) / "private/roboquiz_metrics"
    metrics.mkdir(parents=True, exist_ok=True)
    os.environ["ROBODOJO_ACTION_LOG_DIR"] = str(metrics)
    os.environ["ROBODOJO_TIMING_LOG_DIR"] = str(metrics)
    return dict(single_layout=spec["source_layout_path"], metrics_dir=str(metrics), rule_profile="strict")


def install_task_registry(registry, case):
    """Admit only the simulator's own task module, with the bytes source verification bound."""
    record, receipt = case["id24_record"], case["id24_runtime"]["receipt"]
    task = record["task_name"]
    expected = Path(receipt["native_root"]) / "task/RoboDojo/tasks" / (task + ".py")
    digest = receipt["simulator_sources"][f"task/RoboDojo/tasks/{task}.py"]
    if getattr(registry, "_agentbench_id24_case", None) is not None:
        raise ID24RuntimeError("id24_registry_already_bound")
    original = registry.load_task_class

    def load(task_name):
        result = original(task_name)
        if task_name == task:
            from .id24_rigid import native_registry_task_class

            base = native_registry_task_class(result, task_name)
            source = Path(inspect.getsourcefile(base)).resolve(strict=True)
            if source != expected.resolve() or file_sha(source) != digest:
                raise ID24RuntimeError("roboquiz_imported_task_source_changed")
        return result

    registry.load_task_class = load
    registry._agentbench_id24_case = record["case_id"]
    return dict(case_id=record["case_id"], simulator_task=str(expected), simulator_task_sha256=digest,
                original_class_factory_preserved=True)


def _plain(value):
    import numpy as np

    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float64).reshape(-1)


def _pose_error(current, expected):
    import numpy as np

    distance = float(np.linalg.norm(current[:3] - expected[:3]))
    dot = abs(float(np.dot(current[3:], expected[3:]))) / (
        float(np.linalg.norm(current[3:])) * float(np.linalg.norm(expected[3:])))
    return distance, float(np.degrees(2 * np.arccos(np.clip(dot, 0, 1))))


def frame_zero_poses(record, initial):
    """Object poses of the recording's frame 0 (environment frame), else the episode manifest's start poses."""
    poses = {label: frame["pose"] for label, frame in initial["objects"].items() if "pose" in frame}
    for label, pose in ((record.get("source_facts") or {}).get("initial_object_poses") or {}).items():
        poses.setdefault(label, pose)
    return poses


def _align_conveyor_robot_buffers(manager, device):
    """Use the articulation buffer device for relative link poses and native action tensors."""
    from copy import copy
    from types import SimpleNamespace

    # Only these two native methods use the simulation device for articulation arithmetic.
    # Keep the scene, simulation context and actual articulation objects on their original devices.
    view = copy(manager)
    view.scene = SimpleNamespace(num_envs=manager.scene.num_envs, env_origins=manager.scene.env_origins.to(device))
    view.sim = SimpleNamespace(sim=SimpleNamespace(device=device))
    manager.get_link_pose = MethodType(type(manager).get_link_pose, view)
    manager.control_robot = MethodType(type(manager).control_robot, view)


def install_conveyor_readback(env, settings):
    """Match the conveyor recordings' PhysX surface-velocity mode before the first physics reset."""
    setup = env._setup_scene

    def setup_scene(sim):
        settings.set_bool("/physics/suppressReadback", False)
        reset = sim._reset_idx

        def reset_idx(env_ids):
            # With readback the articulation buffers can be on the host even under GPU dynamics.
            if hasattr(env_ids, "to"):
                devices = {str(asset.device) for asset in sim.scene.articulations.values()}
                if len(devices) != 1:
                    raise ID24RuntimeError("roboquiz_conveyor_articulation_devices_invalid")
                device = devices.pop()
                env_ids = env_ids.to(device=device)
                if hasattr(env, "robot_manager"):
                    _align_conveyor_robot_buffers(env.robot_manager, device)
            return reset(env_ids)

        sim._reset_idx = reset_idx
        return setup(sim)

    env._setup_scene = setup_scene


def restore_objects(env, record, layout, initial):
    """Bind frame-0 poses to the native defaults and use the native restore (rigid layouts only)."""
    import numpy as np

    from .id24_rigid import _finite, bind_frame_velocity
    from .reward_view import NumpyPoseView

    if any(layout.get(kind) for kind in NONRIGID_KINDS):
        return dict(native_restore="simulator_reset_only", reason="cloth/fluid layout keeps the simulator's "
                    "own initialization", objects={}, skipped={})
    lm = env.scene_manager.layout_manager
    poses, bound, skipped, unrecorded = frame_zero_poses(record, initial), {}, {}, []
    moving_objects = []
    for label, raw in sorted(poses.items()):
        name = lm.get_instance_name(0, label)
        obj = lm.get_scene_object(0, name) if name is not None else None
        if obj is None or not hasattr(obj, "default_pos") or not hasattr(obj, "default_ori"):
            skipped[label] = "not_a_restorable_scene_object"
            continue
        pose = _finite(raw, 7, label)
        obj.default_pos, obj.default_ori = pose[:3].copy(), pose[3:].copy()
        if not bind_frame_velocity(obj, initial["objects"].get(label, {}), label):
            unrecorded.append(label)
        bound[label] = pose
        if record.get("task_name") in (CONVEYOR, "imitate_sorting_sequence"):
            moving_objects.append((obj, initial["objects"].get(label, {})))
    env.scene_manager.apply_saved_poses([0])
    # The native restore advances 20 settling ticks. These tasks replay motion from frame 0,
    # so reapply the measured start after settling and before the first observation.
    for obj, frame in moving_objects:
        obj.apply_saved_pose()
        if (record["task_name"] == "imitate_sorting_sequence" and frame.get("velocity_valid")
                and "linear_velocity" in frame and "angular_velocity" in frame):
            # The GPU pipeline ignores separate linear and angular writes.
            rigid = obj._rigid_prim_view
            velocity = obj._default_linear_velocity + obj._default_angular_velocity
            rigid.set_velocities(rigid.get_velocities().new_tensor([velocity]))
    view, measured = NumpyPoseView(lm), {}
    for label, expected in bound.items():
        native = view.get_instance_pose(0, label=label, relative=True)
        if isinstance(native, tuple) and len(native) == 2:
            native = np.r_[_plain(native[0]), _plain(native[1])]
        current = _plain(native)
        distance, angle = _pose_error(current, expected)
        measured[label] = dict(pose=current.tolist(), position_error_m=distance, rotation_error_deg=angle,
                               within_tolerance=distance <= POSITION_TOLERANCE_M
                               and angle <= ROTATION_TOLERANCE_DEG)
    return dict(native_restore="scene_manager.apply_saved_poses", objects=measured, skipped=skipped,
                velocity_not_recorded=unrecorded, includes_native_settling=True)


def _episode_directory(case, root):
    """Use the verified, key-sorted layout for the two mug manifests hashed in canonical JSON order."""
    from shutil import copyfile

    directory = Path(case["id24_roboquiz"]["episode_directory"])
    if not case["id24_record"]["case_id"].endswith(("/hold_water_mug/B4", "/hold_water_mug/B5")):
        return str(directory)

    # The native loader re-encodes in input order. Only the fluid fill keys are out of order.
    # prepare_launch already writes a sorted, value-identical layout. Keep the original manifest.
    target = Path(root) / "private/mug_episode"
    target.mkdir()
    copyfile(case["layout_path"], target / "layout.json")
    for name in ("scene_manifest.json", "task_initial_state.json", "particle_calibration.npz", "canonical_fluid_seed.npz"):
        if (directory / name).is_file():
            copyfile(directory / name, target / name)
    return str(target)


def install_environment(env, case, root):
    """Bind the episode directory, wrap the single reset with the frame-0 restore, observe native scores."""
    from .id24_rigid import install_rigid_native_score_observer, read_rigid_initial_state, \
        restore_measured_robot_state
    from ..storage import Journal, read_json, write_new

    record, spec = case["id24_record"], case["id24_roboquiz"]
    if getattr(env, "_agentbench_id24_policy_state", None) is not None:
        raise ID24RuntimeError("roboquiz_reset_bridge_duplicate")
    if record["task_name"] == CONVEYOR:
        import carb

        install_conveyor_readback(env, carb.settings.get_settings())
    env.evaluation_episode_dirs = [_episode_directory(case, root)]
    layout = read_json(case["layout_path"])
    initial = read_rigid_initial_state(record)
    state = dict(case_id=record["case_id"], reset_started=False, ready=False, poisoned=False)
    env._agentbench_id24_policy_state = state
    original = env.reset
    root = Path(root)

    def reset(this, seed=None, options=None):
        if state["reset_started"]:
            raise ID24RuntimeError("roboquiz_second_reset_forbidden")
        state["reset_started"] = True
        try:
            result = original(seed=seed, options=options)
            if record["task_name"] == CONVEYOR:
                import omni.physx

                if omni.physx.get_physx_interface().is_readback_suppressed():
                    raise ID24RuntimeError("roboquiz_conveyor_readback_suppressed")
            objects = restore_objects(this, record, layout, initial)
            robot = restore_measured_robot_state(this, initial)
            # Re-initialize the scores from the restored state. The reset's action observer registered the
            # goal-event sink that the prompt-dependent tasks' adapters write to; keep it.
            manager = this.reward_manager
            sink = getattr(manager, "_subtask_event_sink", None)
            start_tick = getattr(manager, "_subtask_start_tick", 0)
            manager.reset()
            manager.init_state()
            if sink is not None:
                manager.set_subtask_event_sink(sink, start_tick)
            if list(this.take_action_cnt) != [0]:
                raise ID24RuntimeError("roboquiz_reset_executed_policy_controls")
            text = spec["instruction"]
            this.gen_instruction = MethodType(lambda self, env_idx: [text], this)
            matches = all(row["within_tolerance"] for row in objects["objects"].values())
            receipt = dict(schema="agentbench.id24.roboquiz-reset.v1", case_id=record["case_id"],
                           task_name=record["task_name"], physical_reset_count=1, policy_action_count=0,
                           expert_action_count=0, future_trajectory_read=False,
                           episode_directory=spec["episode_directory"], robot=robot, objects=objects,
                           initial_state_matches=matches,
                           native_score_registration="existing_session_after_reset")
            write_new(root / "private/id24_reset.json", receipt)
            state.update(ready=True, receipt=receipt, initial_state_matches=matches)
            return result
        except BaseException:
            state["poisoned"] = True
            raise

    env.reset = MethodType(reset, env)
    journal = Journal(root / "private/id24_native_events.ndjson")
    install_rigid_native_score_observer(env, record, lambda event: journal.append("native_tick", **event),
                                        state_attribute="_agentbench_id24_policy_state")
    return state


def host_geometry_origins(env):
    """Keep every Geometry object's env origin on the host, as RoboQuiz's other object classes do.

    ``GeometryObject`` stores the scene's env origin as given (a CUDA tensor under GPU physics) and subtracts it from
    a host pose in ``get_state(is_relative=True)``; the six-task goal providers ask for the relative pose of a
    geometry label (the laptop scenes' ``mat``), which then fails on the mixed devices. Same values, host copy.
    """
    layout = env.scene_manager.layout_manager
    moved = []
    for index, types in enumerate(layout.instance_type_by_env):
        for name, kind in types.items():
            if kind != "geometry":
                continue
            obj = layout.get_scene_object(index, name)
            origin = getattr(obj, "env_origin", None)
            if hasattr(origin, "detach"):
                obj.env_origin = origin.detach().cpu().numpy()
                moved.append(name)
    return moved


def roboquiz_session_class(base):
    """Register the episode's evaluation as RoboQuiz's ``EvalEnv.run_eval`` does before its policy loop."""

    class RoboQuizSession(base):
        _finish_progress = None

        def _write_summary(self, reason):
            if self._finish_progress is not None:
                self._finish_progress()
                self._finish_progress = None
            return super()._write_summary(reason)

        def _register_native_evaluation(self):
            env = self.env
            host_origins = host_geometry_origins(env)
            env.run_reward()
            if hasattr(env, "get_score"):    # as run_eval: staged tasks only (conveyor has none)
                env.get_score()
            from Metrics.observer import bind_task_goals

            bind_task_goals(env)    # the task's goal adapters; prompt-dependent tasks step theirs once
            if getattr(env, "task_name", None) in NEW7:
                from .roboquiz_progress import capture_progress

                self._finish_progress = capture_progress(env, self.agentbench_root)
            manager = env.reward_manager
            names = ("check_list", "final_check_list", "trigger_check_list")
            counts = {name: [len(group) for group in getattr(manager, name)] for name in names}
            # Prompt-dependent tasks (classify, cover, fold, pack, play, buttons, tools) score through one adapter
            # per environment instead of the native check lists.
            adapters = len(getattr(manager, "prompt_adapters", None) or [])
            if not all(adapters > i or sum(counts[name][i] for name in names) for i in range(env.num_envs)):
                raise ID24RuntimeError("roboquiz_task_completion_conditions_empty")
            support = []
            if getattr(env, "interact", False) and hasattr(env, "query_support_arm_traj"):
                support = list(env.get_running_env_idx_list())
                for index in support:
                    env.query_support_arm_traj(env_idx=index)
            return dict(registered=True, source="RoboQuiz EvalEnv.run_eval preamble", condition_group_counts=counts,
                        prompt_adapters=adapters, initial_support_arm_query_envs=support,
                        geometry_origins_on_host=host_origins)

    return RoboQuizSession


def initial_checks(state):
    """Measured initialization checks for ``record_initial_check`` (never a qualification by itself)."""
    receipt = state.get("receipt") or {}
    checks = dict(simulator_layout_restored=True, measured_frame_zero_restored=True,
                  robot_state_matches=True)
    if receipt.get("initial_state_matches"):
        checks["initial_state_matches"] = True
    return deepcopy(checks)
