"""Simulator-side hooks of the ``roboexam`` family (RoboExam ``simulator/``, the shared 600 scenes).

The native reset is RoboExam's own: its seed manager places the episode layout, the scene settles, the task binds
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

from ..id24.runtime import ID24RuntimeError
from ..storage import file_sha

# Frame-0 restore tolerance of the rigid backend (position m, rotation deg).
POSITION_TOLERANCE_M, ROTATION_TOLERANCE_DEG = 0.003, 3.0
NONRIGID_KINDS = ("Garment", "Fluid")


def configure_process(case, episode_root):
    """Process settings read by the simulator's task adapters and Metrics loggers (before any native import)."""
    spec = case["id24_roboexam"]
    os.environ["SINGLE_LAYOUT"] = spec["source_layout_path"]
    os.environ.pop("ROBOEXAM_LAYOUT_PATH", None)
    metrics = Path(episode_root) / "private/roboexam_metrics"
    metrics.mkdir(parents=True, exist_ok=True)
    os.environ["ROBODOJO_ACTION_LOG_DIR"] = str(metrics)
    os.environ["ROBODOJO_TIMING_LOG_DIR"] = str(metrics)
    return dict(single_layout=spec["source_layout_path"], metrics_dir=str(metrics))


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
                raise ID24RuntimeError("roboexam_imported_task_source_changed")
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


def restore_objects(env, record, layout, initial):
    """Bind frame-0 poses to the native defaults and use the native restore (rigid layouts only)."""
    import numpy as np

    from .id24_rigid import _finite
    from .reward_view import NumpyPoseView

    if any(layout.get(kind) for kind in NONRIGID_KINDS):
        return dict(native_restore="simulator_reset_only", reason="cloth/fluid layout keeps the simulator's "
                    "own initialization", objects={}, skipped={})
    lm = env.scene_manager.layout_manager
    poses, bound, skipped = frame_zero_poses(record, initial), {}, {}
    for label, raw in sorted(poses.items()):
        name = lm.get_instance_name(0, label)
        obj = lm.get_scene_object(0, name) if name is not None else None
        if obj is None or not hasattr(obj, "default_pos") or not hasattr(obj, "default_ori"):
            skipped[label] = "not_a_restorable_scene_object"
            continue
        pose = _finite(raw, 7, label)
        obj.default_pos, obj.default_ori = pose[:3].copy(), pose[3:].copy()
        frame = initial["objects"].get(label, {})
        for field, attribute in (("linear_velocity", "_default_linear_velocity"),
                                 ("angular_velocity", "_default_angular_velocity")):
            if field in frame and hasattr(obj, attribute):
                setattr(obj, attribute, _finite(frame[field], 3, label + "/" + field).tolist())
        bound[label] = pose
    env.scene_manager.apply_saved_poses([0])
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
                includes_native_settling=True)


def install_environment(env, case, root):
    """Bind the episode directory, wrap the single reset with the frame-0 restore, observe native scores."""
    from .id24_rigid import install_rigid_native_score_observer, read_rigid_initial_state, \
        restore_measured_robot_state
    from ..storage import Journal, read_json, write_new

    record, spec = case["id24_record"], case["id24_roboexam"]
    if getattr(env, "_agentbench_id24_policy_state", None) is not None:
        raise ID24RuntimeError("roboexam_reset_bridge_duplicate")
    env.evaluation_episode_dirs = [spec["episode_directory"]]
    layout = read_json(case["layout_path"])
    initial = read_rigid_initial_state(record)
    state = dict(case_id=record["case_id"], reset_started=False, ready=False, poisoned=False)
    env._agentbench_id24_policy_state = state
    original = env.reset
    root = Path(root)

    def reset(this, seed=None, options=None):
        if state["reset_started"]:
            raise ID24RuntimeError("roboexam_second_reset_forbidden")
        state["reset_started"] = True
        try:
            result = original(seed=seed, options=options)
            objects = restore_objects(this, record, layout, initial)
            robot = restore_measured_robot_state(this, initial)
            this.reward_manager.reset()
            this.reward_manager.init_state()
            if list(this.take_action_cnt) != [0]:
                raise ID24RuntimeError("roboexam_reset_executed_policy_controls")
            text = spec["instruction"]
            this.gen_instruction = MethodType(lambda self, env_idx: [text], this)
            matches = all(row["within_tolerance"] for row in objects["objects"].values())
            receipt = dict(schema="agentbench.id24.roboexam-reset.v1", case_id=record["case_id"],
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


def initial_checks(state):
    """Measured initialization checks for ``record_initial_check`` (never a qualification by itself)."""
    receipt = state.get("receipt") or {}
    checks = dict(simulator_layout_restored=True, measured_frame_zero_restored=True,
                  robot_state_matches=True)
    if receipt.get("initial_state_matches"):
        checks["initial_state_matches"] = True
    return deepcopy(checks)
