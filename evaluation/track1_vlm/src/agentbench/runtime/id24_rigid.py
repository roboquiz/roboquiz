"""Real reset and policy hooks for the twelve rigid ID24 native tasks.

All state writes happen once, before the first policy observation. Source data
and native scoring code are read-only. Robot states are measured HDF5 frame 0,
not expert commands; no sample after frame 0 is read or replayed.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import importlib
import importlib.util
import inspect
import json
import math
from pathlib import Path
import re
import sys
from types import MethodType

from ..id24.manifest import _array_digest as array_digest, verify_initial_slices
from ..id24.runtime import ID24RuntimeError


RIGID_TASKS = frozenset({
    "arrange_largest_number", "build_tower", "classify_objects_by_language",
    "cover_blocks", "hang_mugs", "insert_key", "play_stacking_toy",
    "press_by_number", "push_T", "solve_equation", "stack_bowls",
    "store_tools_in_toolbox",
})
PROGRAM_TASKS = frozenset({"cover_blocks", "play_stacking_toy"})
_KINDS = ("Rigid", "Geometry", "Articulation")


def _sha(path):
    with Path(path).open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _one_file(record, filename):
    rows = [r for r in record["files"] if Path(r["path"]).name == filename]
    if len(rows) != 1:
        raise ID24RuntimeError("rigid_input_ambiguous: " + filename)
    row = rows[0]
    if _sha(row["path"]) != row["sha256"]:
        raise ID24RuntimeError("rigid_input_changed: " + filename)
    return Path(row["path"])


def _array(value):
    import numpy as np
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _finite(value, size, label):
    import numpy as np
    value = np.asarray(_array(value), dtype=float).reshape(-1)
    if len(value) != size or not np.isfinite(value).all():
        raise ID24RuntimeError("rigid_invalid_initial_state: " + label)
    return value


def bind_frame_velocity(obj, frame, label):
    """Bind the recorded frame-0 velocities to the native defaults. A recording without velocities for this
    object (``velocity_valid`` false: NaN rows, e.g. articulated bodies) keeps the simulator's own default."""
    if frame.get("velocity_valid") is False:
        return False
    for field, attribute in (("linear_velocity", "_default_linear_velocity"),
                             ("angular_velocity", "_default_angular_velocity")):
        if field in frame and hasattr(obj, attribute):
            setattr(obj, attribute, _finite(frame[field], 3, label + "/" + field).tolist())
    return True


def _sources(record):
    return {str(Path(row["path"]).resolve()): row["sha256"]
            for row in record["runtime"].get("source_files", [])}


def _locked_module(record, name):
    if name == "robodojo_data_generation.task_program":
        candidates = [r for r in record["runtime"].get("source_files", [])
                      if Path(r["path"]).name == "task_program.py"]
        if len(candidates) != 1 or _sha(candidates[0]["path"]) != candidates[0]["sha256"]:
            raise ID24RuntimeError("rigid_owner_program_source_missing_or_changed")
        row = candidates[0]
        module_id = "_agentbench_id24_program_" + row["sha256"]
        module = sys.modules.get(module_id)
        if module is None:
            # This owner module contains pure program construction and standard
            # library imports. Loading by its exact frozen file avoids importing
            # an unrelated/latest pipeline checkout into the runner process.
            spec = importlib.util.spec_from_file_location(module_id, row["path"])
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_id] = module
            try:
                spec.loader.exec_module(module)
            except BaseException:
                sys.modules.pop(module_id, None)
                raise
    else:
        module = importlib.import_module(name)
    source = Path(inspect.getsourcefile(module)).resolve(strict=True)
    if _sources(record).get(str(source)) != _sha(source):
        raise ID24RuntimeError("rigid_owner_module_not_source_bound: " + name)
    return module


def rigid_launch_description(record: dict) -> dict:
    """Read the actual case source to choose its native tree and scene program.

    This is also usable by a zero-model initialization launcher. It performs no
    physical initialization and grants no policy admission by itself.
    """
    task = record.get("task_name")
    if task not in RIGID_TASKS:
        raise ID24RuntimeError("not_a_rigid_id24_task")
    source = record["runtime"]["task_source"]
    path = Path(source["path"])
    suffix = Path("task/RoboDojo/tasks") / (task + ".py")
    if path.parts[-4:] != suffix.parts or _sha(path) != source["sha256"]:
        raise ID24RuntimeError("rigid_native_task_source_mismatch")
    layout = json.loads(_one_file(record, "layout.json").read_text())
    manifest = json.loads(_one_file(record, "episode_manifest.json").read_text())
    runtime = json.loads(_one_file(record, "runtime_resolved_config.json").read_text())
    if manifest.get("task_name") != task:
        raise ID24RuntimeError("rigid_manifest_task_mismatch")
    # OOD24 and REC24 (failure) episodes come from the owner's evaluation24
    # recorder: the model sees the approved evaluation24 view, the scene keeps
    # its own recorded text (``raw_episode_instruction``).
    rec = record.get("rec24") is not None
    ood = record.get("ood24") is not None or rec
    approved_view = ood and (rec or Path(record["instruction"]["source_path"]).name == "INSTRUCTION_VIEWS.v1.json")
    if record.get("instruction", {}).get("text") != manifest.get("instruction"):
        # Evaluation entry overrides (ID) and the official evaluation24
        # instruction views (OOD) are allowed only when explicitly frozen;
        # the record's instruction source remains authoritative in that case.
        if Path(record["instruction"]["source_path"]).name != "evaluation_entry.v1.json" and not approved_view:
            raise ID24RuntimeError("rigid_manifest_instruction_mismatch")
    if ood and record["instruction"].get("raw_episode_instruction") != manifest.get("instruction"):
        raise ID24RuntimeError("rigid_ood_raw_instruction_binding_changed")
    program = layout.get("task_program")
    if task in PROGRAM_TASKS:
        owner = _locked_module(record, "robodojo_data_generation.task_program")
        program = owner.read_program(layout, task)
        # The program is the scene's own task definition. OOD cases may show
        # the model an approved paraphrase/format view of the same program.
        expected = manifest.get("instruction") if approved_view else record["instruction"]["text"]
        if program is None and ood and "task_program" not in layout:
            # Legacy OOD65 Play scenes carry no explicit program: the native
            # task's own default group order (4,3,2,1) applies, exactly as when
            # the scene was recorded. Nothing is reparameterized.
            physical = deepcopy(layout)
        elif not program or program["instruction"] != expected:
            raise ID24RuntimeError("rigid_case_program_instruction_mismatch")
        else:
            physical = owner.native_physical_layout(layout)
    elif program is not None:
        raise ID24RuntimeError("rigid_unknown_task_program")
    else:
        physical = deepcopy(layout)
    if any(physical.get(kind) for kind in ("Garment", "Fluid")):
        raise ID24RuntimeError("rigid_nonrigid_state_requires_special_backend")
    return dict(
        schema="agentbench.id24.rigid-launch.v1", task_name=task,
        case_id=record["case_id"], native_root=str(path.parents[3]),
        native_task_source=deepcopy(source), source_runtime=runtime,
        source_layout=layout, physical_layout=physical, task_program=program,
        instruction=record["instruction"]["text"],
        initial_object_poses=manifest.get("initial_object_poses", {}),
        scene_seed=manifest["scene_seed"], layout_id=record["layout_id"],
    )


def materialize_rigid_layout(record: dict, destination: Path) -> dict:
    """Write a private native-only layout, preserving immutable source inputs."""
    spec = rigid_launch_description(record)
    destination = Path(destination)
    with destination.open("x") as stream:
        json.dump(spec["physical_layout"], stream, sort_keys=True, indent=2)
        stream.write("\n")
    return dict(path=str(destination), sha256=_sha(destination),
                source_layout_path=str(_one_file(record, "layout.json")),
                task_program=spec["task_program"], case_id=record["case_id"])


def configured_rigid_task_class(base, record: dict):
    """Select the original task class, with owner-authored case program only."""
    source = Path(inspect.getsourcefile(base)).resolve(strict=True)
    bound = record["runtime"]["task_source"]
    if _sha(source) != bound["sha256"]:
        raise ID24RuntimeError("rigid_imported_task_source_changed")
    spec = rigid_launch_description(record)
    if spec["task_program"] is None:
        return base
    owner = _locked_module(record, "robodojo_data_generation.task_program")
    return owner.configured_task_class(base, record["task_name"], spec["task_program"])


def native_registry_task_class(result, task_name):
    """Validate the frozen native registry's (resolved name, class) contract."""
    # All source-bound native registries return this pair; create_eval_env
    # unpacks it. Do not replace that API with a bare class in our adapter.
    if (not isinstance(result, tuple) or len(result) != 2
            or result[0] != task_name or not inspect.isclass(result[1])):
        raise ID24RuntimeError("id24_native_registry_result_invalid")
    return result[1]


def install_rigid_task_registry(registry, record: dict):
    """Install before create_eval_env; affect only this process's chosen task."""
    if getattr(registry, "_agentbench_id24_case", None) is not None:
        raise ID24RuntimeError("rigid_registry_already_bound")
    original = registry.load_task_class

    def load(task_name):
        result = original(task_name)
        if task_name != record["task_name"]:
            return result
        base = native_registry_task_class(result, task_name)
        configured = configured_rigid_task_class(base, record)
        return result if configured is base else (result[0], configured)

    registry.load_task_class = load
    registry._agentbench_id24_case = record["case_id"]
    return dict(case_id=record["case_id"], native_task=record["task_name"],
                original_class_factory_preserved=True)


def read_rigid_initial_state(record: dict) -> dict:
    """Read only frozen measured frame 0, never control/applied command rows."""
    import h5py
    slices = [dict(item, datasets=[row for row in item["datasets"]
                                  if row["dataset"].startswith(("state/", "objects/"))])
              for item in record.get("initial_state_slices", [])]
    slices = [item for item in slices if item["datasets"]]
    verify_initial_slices(slices)
    values, contracts = {}, {}
    for item in slices:
        with h5py.File(item["path"], "r") as handle:
            for row in item["datasets"]:
                name = row["dataset"]
                wanted = name.startswith("state/") or name.startswith("objects/")
                if not wanted:
                    continue
                if row["selection"] != "0:1":
                    raise ID24RuntimeError("rigid_initial_state_must_be_frame_zero")
                value = handle[name][0:1]
                if array_digest(value) != row["sha256"]:
                    raise ID24RuntimeError("rigid_initial_state_slice_changed")
                if name in values:
                    raise ID24RuntimeError("rigid_initial_state_duplicate_dataset")
                values[name] = _array(value[0]).tolist()
                contracts[name] = dict(path=item["path"], **row)
    robot = {}
    for side in ("left", "right"):
        robot[side] = {}
        for component, count in (("arm", 6), ("ee", 2)):
            for field, suffix in (("position", "state"), ("velocity", "velocity")):
                name = f"state/{side}_{component}_joint_{suffix}"
                if name not in values:
                    raise ID24RuntimeError("rigid_measured_robot_initial_state_missing: " + name)
                robot[side][f"{component}_{field}"] = _finite(values[name], count, name).tolist()
    # Imitation's public support arm is an additional native scene actor. Its
    # measured frame-zero joints must be restored too; its later public queue
    # is loaded by the native task, never from candidate expert controls.
    for name in values:
        match = re.fullmatch(r"state/(support_arm\d+)_joint_state", name)
        if not match:
            continue
        arm = match.group(1)
        ee = arm.replace("support_arm", "support_ee")
        # Support actors are not necessarily the candidate's six-joint arm.
        # Bind their DOF to the frozen measured vector shape (not control rows
        # or a guessed robot model), then require the live native mapping below.
        arm_shape = contracts[name]["source_shape"]
        if (not isinstance(arm_shape, list) or len(arm_shape) != 2
                or type(arm_shape[1]) is not int or arm_shape[1] <= 0):
            raise ID24RuntimeError("rigid_support_joint_shape_invalid: " + name)
        robot[arm] = dict(arm_name=arm, joint_count_contract={})
        for component, native, count in (("arm", arm, arm_shape[1]), ("ee", ee, 2)):
            refs = []
            for field, suffix in (("position", "state"), ("velocity", "velocity")):
                key = f"state/{native}_joint_{suffix}"
                if key not in values:
                    raise ID24RuntimeError("rigid_measured_support_state_missing: " + key)
                shape = contracts[key]["source_shape"]
                if (not isinstance(shape, list) or len(shape) != 2
                        or type(shape[1]) is not int or shape[1] != count):
                    raise ID24RuntimeError("rigid_support_joint_shape_mismatch: " + key)
                robot[arm][f"{component}_{field}"] = _finite(values[key], count, key).tolist()
                refs.append(contracts[key])
            robot[arm]["joint_count_contract"][component] = dict(count=count, measured_datasets=refs)
    objects = {}
    for name, value in values.items():
        if name.startswith("objects/"):
            _, label, field = name.split("/", 2)
            objects.setdefault(label, {})[field] = value
    return dict(robot=robot, objects=objects, read_scope="measured_frame_0_only")


def _copy_native(value):
    return value.clone() if hasattr(value, "clone") else value.copy()


def _as_native(reference, values):
    import numpy as np
    return reference.new_tensor(values) if hasattr(reference, "new_tensor") else np.asarray(values, dtype=reference.dtype)


def restore_measured_robot_state(env, initial: dict, *, control_factory=None) -> dict:
    """Use original Isaac articulation state setters, with no physical action."""
    if env.num_envs != 1:
        raise ID24RuntimeError("rigid_restore_requires_one_environment")
    manager, state, measured = env.robot_manager, {}, {}
    for side, expected in initial["robot"].items():
        arm_name = expected.get("arm_name", side + "_arm")
        wrapper = manager.get_robot_by_arm_name(arm_name)
        body = manager.robot_key[manager.robot_list.index(wrapper)]
        q, v = _copy_native(body.data.joint_pos), _copy_native(body.data.joint_vel)
        if q.shape[0] != 1 or v.shape != q.shape:
            raise ID24RuntimeError("rigid_robot_joint_shape_invalid")
        for component, indices, name in (
            ("arm", wrapper.arm_joint_indices, arm_name),
            ("ee", wrapper.gripper_joint_indices, wrapper.gripper_name),
        ):
            positions, velocities = expected[component + "_position"], expected[component + "_velocity"]
            if len(indices) != len(positions):
                raise ID24RuntimeError("rigid_robot_joint_mapping_changed")
            q[0, indices] = _as_native(q, positions)
            v[0, indices] = _as_native(v, velocities)
            state[manager.process_name(name)] = dict(position=positions, velocity=velocities)
        body.write_joint_state_to_sim(q, v)
        body.set_joint_position_target(q)
        body.set_joint_velocity_target(v)
        if not _close_array(body.data.joint_pos, q, 1e-6) or not _close_array(body.data.joint_vel, v, 1e-6):
            raise ID24RuntimeError("rigid_robot_initial_state_write_failed")
        measured[side] = dict(position=_array(body.data.joint_pos).tolist(),
                              velocity=_array(body.data.joint_vel).tolist())
        if "joint_count_contract" in expected:
            measured[side]["joint_count_contract"] = deepcopy(expected["joint_count_contract"])
    if control_factory is None:
        control_factory = importlib.import_module("env.robot_manager.control_manager").MetaControl
    manager.control_manager.update_prev_control(0, control_factory(state))
    manager.set_origin_endpose()
    return dict(robot_state=measured, physical_steps_added=0, control_commands_executed=0)


def _close_array(first, second, atol):
    import numpy as np
    return bool(np.allclose(_array(first), _array(second), rtol=0, atol=atol))


def restore_rigid_object_state(env, spec: dict, initial: dict) -> dict:
    """Bind recorded initial poses to native defaults, then use native restore.

    This occurs inside the sole reset. Native apply_saved_poses includes its own
    table/object settling steps; they are initialization ticks, not policy acts.
    """
    import numpy as np
    from .reward_view import NumpyPoseView
    lm = env.scene_manager.layout_manager
    pose_view = NumpyPoseView(lm)
    actual = {}
    for label, raw_pose in spec["initial_object_poses"].items():
        pose = _finite(raw_pose, 7, label)
        name = lm.get_instance_name(0, label)
        if name is None:
            raise ID24RuntimeError("rigid_object_label_missing: " + label)
        obj = lm.get_scene_object(0, name)
        if obj is None or not hasattr(obj, "default_pos") or not hasattr(obj, "default_ori"):
            raise ID24RuntimeError("rigid_object_native_restore_unavailable: " + label)
        obj.default_pos, obj.default_ori = pose[:3].copy(), pose[3:].copy()
        # Only rigid/articulation objects expose these native fields. Static
        # geometry has no velocity state; no velocity is invented for it.
        frame = initial["objects"].get(label, {})
        bind_frame_velocity(obj, frame, label)
        if "pose" in frame and not _close_array(frame["pose"], pose, 1e-5):
            raise ID24RuntimeError("rigid_manifest_and_frame_zero_pose_disagree: " + label)
    env.scene_manager.apply_saved_poses([0])
    for label, raw_pose in spec["initial_object_poses"].items():
        expected = _finite(raw_pose, 7, label)
        # Reuse the read-only predicate boundary: native Geometry's relative
        # state mixes USD-pose and environment-origin tensor devices. Read its
        # same world pose and subtract the same origin only after CPU transfer.
        native_pose = pose_view.get_instance_pose(0, label=label, relative=True)
        # The owner LayoutManager returns (position_tensor, quaternion_tensor),
        # not a flat pose. Convert each tensor without moving live simulation.
        if isinstance(native_pose, tuple) and len(native_pose) == 2:
            native_pose = np.r_[_array(native_pose[0]), _array(native_pose[1])]
        current = _finite(native_pose, 7, label)
        distance = float(np.linalg.norm(current[:3] - expected[:3]))
        dot = abs(float(np.dot(current[3:], expected[3:]))) / (
            float(np.linalg.norm(current[3:])) * float(np.linalg.norm(expected[3:])))
        angle = float(np.degrees(2 * np.arccos(np.clip(dot, 0, 1))))
        if distance > .003 or angle > 3:
            raise ID24RuntimeError("rigid_restored_pose_outside_source_tolerance: " + label)
        name = lm.get_instance_name(0, label)
        obj = lm.get_scene_object(0, name)
        joints = None
        if hasattr(obj, "initial_joint_positions"):
            expected_joints = _array(obj.initial_joint_positions)
            current_joints = _array(obj.get_current_joint_positions())
            if not _close_array(expected_joints, current_joints, 1e-4):
                raise ID24RuntimeError("rigid_native_articulation_initial_state_mismatch: " + label)
            joints = dict(source="locked_native_asset_initial_joint_positions",
                          expected=expected_joints.tolist(), actual=current_joints.tolist(),
                          recorded_case_joint_state_available=False)
        actual[label] = dict(pose=current.tolist(), position_error_m=distance,
                             rotation_error_deg=angle, articulation=joints)
    return dict(actual_object_states=actual, native_restore="scene_manager.apply_saved_poses",
                control_commands_executed=0, includes_native_settling=True)


def install_rigid_reset_bridge(env, record: dict, *, receipt_sink=None, control_factory=None):
    """Wrap the native reset once; use with the existing HybridSession unchanged.

    HybridSession calls this wrapped reset, then its existing
    register_native_evaluation exactly once. Do not separately register checks
    here: that would duplicate order predicates and score events.
    """
    if record.get("task_name") not in RIGID_TASKS or getattr(env, "_agentbench_id24_rigid", None):
        raise ID24RuntimeError("rigid_reset_bridge_invalid_or_duplicate")
    spec, initial = rigid_launch_description(record), read_rigid_initial_state(record)
    state = dict(case_id=record["case_id"], reset_started=False, ready=False, poisoned=False)
    env._agentbench_id24_rigid = state
    original = env.reset

    def reset(this, seed=None, options=None):
        if state["reset_started"]:
            raise ID24RuntimeError("rigid_second_reset_forbidden")
        requested = list(seed) if isinstance(seed, (list, tuple)) else [seed]
        if requested != [spec["scene_seed"]]:
            raise ID24RuntimeError("rigid_reset_layout_identity_mismatch")
        state["reset_started"] = True
        try:
            result = original(seed=seed, options=options)
            objects = restore_rigid_object_state(this, spec, initial)
            robot = restore_measured_robot_state(this, initial, control_factory=control_factory)
            # Bind task baselines to the restored state. Registering its checks
            # remains the existing native session's responsibility.
            this.reward_manager.reset()
            this.reward_manager.init_state()
            if list(this.take_action_cnt) != [0]:
                raise ID24RuntimeError("rigid_reset_executed_policy_controls")
            this.gen_instruction = MethodType(lambda self, env_idx: [spec["instruction"]], this)
            receipt = dict(schema="agentbench.id24.rigid-reset.v1", case_id=record["case_id"],
                           task_name=record["task_name"], physical_reset_count=1,
                           policy_action_count=0, expert_action_count=0,
                           future_trajectory_read=False, robot=robot, objects=objects,
                           native_score_registration="existing_session_after_reset")
            if receipt_sink:
                receipt_sink(receipt)
            state["ready"] = True
            state["receipt"] = receipt
            return result
        except BaseException:
            state["poisoned"] = True
            raise

    env.reset = MethodType(reset, env)
    return state


def install_rigid_native_score_observer(env, record: dict, sink, *, state_attribute="_agentbench_id24_rigid"):
    """Observe native post-action scoring without an extra rule evaluation."""
    if not callable(sink) or getattr(env, "_agentbench_id24_score_observer", False):
        raise ID24RuntimeError("rigid_score_observer_invalid_or_duplicate")
    env._agentbench_id24_score_observer = True
    original, native_step = env.take_action, env.reward_manager.step
    counts = {"reward_steps": 0}

    def observed_step(*args, **kwargs):
        result = native_step(*args, **kwargs)
        counts["reward_steps"] += 1
        return result

    env.reward_manager.step = observed_step

    def take_action(this, action):
        state = getattr(this, state_attribute, {})
        if not state.get("ready") or state.get("poisoned"):
            raise ID24RuntimeError("rigid_action_before_qualified_reset")
        previous, previous_reward = int(this.take_action_cnt[0]), counts["reward_steps"]
        try:
            result = original(action)
            if int(this.take_action_cnt[0]) != previous + 1 or counts["reward_steps"] != previous_reward + 1:
                raise ID24RuntimeError("rigid_native_control_or_score_not_exactly_once")
            ended = bool(this.end_flag[0])
            success = ended and bool(this.success[0])
            partial = record["scoring"]["kind"] == "native_partial"
            score = float(this.reward_manager.get_score()[0]) if partial else None
            if score is not None and (not math.isfinite(score) or not 0 <= score <= 100):
                raise ID24RuntimeError("rigid_native_process_score_invalid")
            sink(dict(case_id=record["case_id"], native_control_step=previous + 1,
                      native_process_score=score, native_process_score_available=partial,
                      native_success=success, native_terminal=ended,
                      execution_score=score if partial else (100.0 if success else 0.0),
                      native_score_state=deepcopy(getattr(this.reward_manager, "score_meta", []))))
            return result
        except BaseException:
            state["poisoned"] = True
            raise

    env.take_action = MethodType(take_action, env)
    return counts
