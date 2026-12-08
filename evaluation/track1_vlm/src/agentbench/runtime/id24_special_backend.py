"""Single-reset native lifecycle for ID24 cloth, imitation and fluid cases."""
from __future__ import annotations

from copy import deepcopy
import importlib
from pathlib import Path
from types import MethodType

from ..id24.runtime import ID24RuntimeError
from ..storage import file_sha, read_json
from .id24_rigid import read_rigid_initial_state, restore_measured_robot_state, restore_rigid_object_state

CONNECTED = {"fold_clothes", "imitate_sorting_sequence", "pour_liquid_into_cup"}
_RIGID_KINDS = {"Rigid", "Geometry", "Articulation"}
# These labels are the frozen owner initializers' contracts, not a type guess
# based on whether a runtime object happens to expose rigid-body attributes.
_PARTICLE_ACTORS = {"fold_clothes": {"target": "Garment"},
                    "pour_liquid_into_cup": {"wine": "Fluid"},
                    "imitate_sorting_sequence": {}}


def special_object_restore_plan(task, layout, initial_poses):
    kinds = {}
    for kind in (*sorted(_RIGID_KINDS), "Garment", "Fluid"):
        categories = layout.get(kind, {})
        if not isinstance(categories, dict):
            raise ID24RuntimeError("special_object_layout_invalid: " + kind)
        for entries in categories.values():
            if not isinstance(entries, list):
                raise ID24RuntimeError("special_object_layout_invalid: " + kind)
            for entry in entries:
                label = entry.get("label") if isinstance(entry, dict) else None
                if not isinstance(label, str) or not label or label in kinds:
                    raise ID24RuntimeError("special_object_label_invalid_or_duplicate")
                if entry.get("physics", {}).get("type", kind.lower()) != kind.lower():
                    raise ID24RuntimeError("special_object_physics_type_mismatch: " + label)
                kinds[label] = kind
    particles = {label: kind for label, kind in kinds.items() if kind not in _RIGID_KINDS}
    if particles != _PARTICLE_ACTORS[task]:
        raise ID24RuntimeError("special_particle_actor_contract_mismatch")
    if any(label not in kinds for label in initial_poses):
        raise ID24RuntimeError("special_initial_pose_actor_unclassified")
    return dict(rigid_initial_poses={label: deepcopy(pose) for label, pose in initial_poses.items()
                                    if kinds[label] in _RIGID_KINDS},
                particle_actors=particles, initial_pose_kinds={label: kinds[label] for label in initial_poses},
                classification_source="frozen_layout_kind_and_physics_type")


def _file(record, name):
    rows = [row for row in record["files"] if Path(row["path"]).name == name]
    if len(rows) != 1 or file_sha(rows[0]["path"]) != rows[0]["sha256"]:
        raise ID24RuntimeError("special_backend_input_changed: " + name)
    return read_json(rows[0]["path"])


def special_launch_description(record, binding):
    task = record["task_name"]
    if task not in CONNECTED:
        raise ID24RuntimeError("special_backend_lifecycle_not_connected: " + task)
    source = record["runtime"]["task_source"]
    path = Path(source["path"])
    if (path.parts[-4:] != ("task", "RoboDojo", "tasks", task + ".py")
            or file_sha(path) != source["sha256"]):
        raise ID24RuntimeError("special_backend_task_source_changed")
    layout, manifest = _file(record, "layout.json"), _file(record, "episode_manifest.json")
    if (manifest["task_name"] != task or manifest["scene_seed"] != record["scene_seed"]
            or "task_program" in layout):
        raise ID24RuntimeError("special_backend_case_identity_mismatch")
    plan = special_object_restore_plan(task, layout, manifest["initial_object_poses"])
    return dict(native_root=str(path.parents[3]), native_task_source=source,
                physical_layout=deepcopy(layout), source_layout=layout,
                source_runtime=_file(record, "runtime_resolved_config.json"),
                initial_object_poses=manifest["initial_object_poses"],
                object_restore_plan=plan,
                instruction=record["instruction"]["text"], scene_seed=record["scene_seed"],
                task_program=None)


def install_special_reset_bridge(env, case, *, receipt_sink=None, control_factory=None):
    record, runtime = case["id24_record"], case["id24_runtime"]
    binding, admission, purpose = runtime["binding"], runtime["receipt"], runtime["purpose"]
    spec = special_launch_description(record, binding)
    initial = read_rigid_initial_state(record)
    if getattr(env, "_agentbench_id24_policy_state", None) is not None:
        raise ID24RuntimeError("special_backend_already_installed")
    state = dict(ready=False, poisoned=False, reset_count=0)
    env._agentbench_id24_policy_state = state
    original = env.reset

    def reset(this, seed=None, options=None):
        if state["reset_count"]:
            raise ID24RuntimeError("special_backend_second_reset_forbidden")
        if list(seed or []) != [spec["scene_seed"]]:
            raise ID24RuntimeError("special_backend_seed_mismatch")
        state["reset_count"] += 1
        try:
            result = original(seed=seed, options=options)
            plan = spec["object_restore_plan"]
            if plan["rigid_initial_poses"]:
                rigid_spec = dict(spec, initial_object_poses=plan["rigid_initial_poses"])
                objects = restore_rigid_object_state(this, rigid_spec, initial)
            else:
                # Fold has only one recorded garment actor. Its root and
                # particle buffers are restored together by ClothStateAdapter;
                # an extra scene-wide rigid settling pass is not needed.
                objects = dict(actual_object_states={}, native_restore=None,
                               control_commands_executed=0, includes_native_settling=False)
            robot = restore_measured_robot_state(this, initial, control_factory=control_factory)
            preparation = dict(case_id=record["case_id"], physical_reset_count=1,
                               expert_action_count=0, policy_action_count=0,
                               future_trajectory_read=False, initialization_complete=True)
            from .id24_special import prepare_fold_trial, prepare_pour_trial, bind_imitation_teacher
            kwargs = dict(binding=binding, admission=admission, preparation=preparation, purpose=purpose)
            task = record["task_name"]
            if task == "fold_clothes":
                special = prepare_fold_trial(this, record, **kwargs)
            elif task == "pour_liquid_into_cup":
                special = prepare_pour_trial(
                    this, record, **kwargs, initialization_contract=binding["initialization_contract"])
            elif task == "imitate_sorting_sequence":
                native = importlib.import_module("task.RoboDojo.tasks.imitate_sorting_sequence")
                special = bind_imitation_teacher(this, native, record, **kwargs)
            else:
                raise ID24RuntimeError("special_backend_task_not_connected")
            # The original session registers the native conditions next. For
            # imitation it also starts the native public teacher queue once;
            # this bridge must not independently query/start that queue again.
            this.reward_manager.reset()
            this.reward_manager.init_state()
            if task == "fold_clothes":
                this._agentbench_id24_cloth_adapter.start()
            if list(this.take_action_cnt) != [0]:
                raise ID24RuntimeError("special_backend_initialization_used_policy_controls")
            this.gen_instruction = MethodType(lambda self, env_idx: [spec["instruction"]], this)
            receipt = dict(schema="agentbench.id24.special-reset.v1", case_id=record["case_id"],
                           task_name=task, physical_reset_count=1, expert_action_count=0,
                           policy_action_count=0, future_trajectory_read=False,
                           objects=objects, object_restore_plan=plan, robot=robot, special=special,
                           native_registration="existing_session_after_reset")
            if receipt_sink:
                receipt_sink(receipt)
            state.update(ready=True, receipt=receipt)
            return result
        except BaseException:
            state["poisoned"] = True
            raise

    env.reset = MethodType(reset, env)
    return state
