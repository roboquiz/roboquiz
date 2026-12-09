"""Pack Small's native geometry binding and 250 Hz online progress adapter.

The scene owner's SmallReward supplies all progress and success decisions.
Its update runs once after each real physics tick, matching the saved capture
contract; the EvalEnv control-ACK update becomes read-only, avoiding double ticks.
"""
from __future__ import annotations

import importlib
import inspect
from pathlib import Path
from types import MethodType, SimpleNamespace

from ..id24.runtime import ID24RuntimeError
from ..storage import file_sha, read_json, write_new, Journal
from .id24_rigid import read_rigid_initial_state, restore_measured_robot_state, restore_rigid_object_state
from .id24_special import configure_pack_task, prepare_pack_trial

TASK = "pack_mixed_objects_into_box_v1"
BACKEND = "agentbench.id24.pack-native-physics-clock.v1"


def _input(record, name):
    refs = [row for row in record["files"] if Path(row["path"]).name == name]
    if len(refs) != 1 or file_sha(refs[0]["path"]) != refs[0]["sha256"]:
        raise ID24RuntimeError("pack_backend_input_changed: " + name)
    return read_json(refs[0]["path"])


def pack_launch_description(record, binding):
    if record["task_name"] != TASK or binding["task_name"] != TASK:
        raise ID24RuntimeError("pack_backend_task_mismatch")
    source = record["runtime"]["task_source"]
    path = Path(source["path"])
    if file_sha(path) != source["sha256"]:
        raise ID24RuntimeError("pack_native_source_changed")
    manifest, layout = _input(record, "episode_manifest.json"), _input(record, "layout.json")
    if manifest["task_name"] != TASK or manifest["scene_seed"] != record["scene_seed"]:
        raise ID24RuntimeError("pack_backend_scene_identity_mismatch")
    return dict(native_root=str(path.parents[3]), native_task_source=source,
                physical_layout=layout, source_layout=layout, task_program=None,
                source_runtime=_input(record, "runtime_resolved_config.json"),
                initial_object_poses=manifest["initial_object_poses"],
                instruction=record["instruction"]["text"], scene_seed=record["scene_seed"])


def configure_pack_backend(case, config):
    runtime = case["id24_runtime"]
    return configure_pack_task(config, case["id24_record"], binding=runtime["binding"],
                               source_receipt=runtime["receipt"])


def install_pack_environment(env, case, root, *, control_factory=None):
    record, runtime = case["id24_record"], case["id24_runtime"]
    binding, admission, purpose = runtime["binding"], runtime["receipt"], runtime["purpose"]
    spec, initial = pack_launch_description(record, binding), read_rigid_initial_state(record)
    task_module = importlib.import_module("task.RoboDojo.tasks." + TASK)
    if file_sha(inspect.getsourcefile(task_module)) != record["runtime"]["task_source"]["sha256"]:
        raise ID24RuntimeError("pack_loaded_native_source_changed")
    if type(env.reward_manager) is not task_module.SmallReward or env.num_envs != 1:
        raise ID24RuntimeError("pack_native_reward_class_required")
    if getattr(env, "_agentbench_id24_pack", None) is not None:
        raise ID24RuntimeError("pack_backend_already_installed")
    state = dict(ready=False, poisoned=False, reset_count=0, physics_ticks=0, ack_calls=0)
    env._agentbench_id24_pack = env._agentbench_id24_policy_state = state
    root = Path(root)
    journal = Journal(root / "private/id24_pack_native_ticks.ndjson")
    reward = env.reward_manager
    original_reset, original_sim_step, native_reward_step = env.reset, env.sim_step, reward.step

    def sim_step(this, *args, **kwargs):
        result = original_sim_step(*args, **kwargs)
        if state["ready"] and not state["poisoned"]:
            before = int(reward.tick)
            try:
                native_reward_step(env_idx_list=[0])
                if int(reward.tick) != before + 1:
                    raise ID24RuntimeError("pack_native_physics_tick_not_exactly_once")
                state["physics_ticks"] += 1
                journal.append("native_physics_tick", physics_tick=int(reward.tick),
                               control_step=int(this.take_action_cnt[0]),
                               native_process_score=float(reward.get_score()[0]))
            except BaseException:
                state["poisoned"] = True
                raise
        return result

    def ack_step(env_idx_list=None):
        if not state["ready"] or state["poisoned"] or env_idx_list not in (None, [0], (0,)):
            raise ID24RuntimeError("pack_ack_before_native_trial")
        state["ack_calls"] += 1
        # The original native method already ran at every physical tick. Do
        # not call it a second time at this 25 Hz control acknowledgement.
        return None

    env.sim_step = MethodType(sim_step, env)
    reward.step = ack_step

    def reset(this, seed=None, options=None):
        if state["reset_count"]:
            raise ID24RuntimeError("pack_second_physical_reset_forbidden")
        if list(seed or []) != [spec["scene_seed"]]:
            raise ID24RuntimeError("pack_reset_seed_mismatch")
        state["reset_count"] += 1
        try:
            result = original_reset(seed=seed, options=options)
            if abs(float(this.dt) - .004) > 1e-12:
                raise ID24RuntimeError("pack_source_physics_clock_mismatch")
            objects = restore_rigid_object_state(this, spec, initial)
            robot = restore_measured_robot_state(this, initial, control_factory=control_factory)
            reward.reset()
            reward.init_state()
            preparation = dict(case_id=record["case_id"], physical_reset_count=1,
                               policy_action_count=0, expert_action_count=0,
                               future_trajectory_read=False, initialization_complete=True)
            # This measurement holder has no planner, expert policy or action
            # method. The owner collector can inspect its counters and env only.
            executor = SimpleNamespace(env=this, sim_step=0, action_attempt_index=0,
                                       action_attempts=[], recorder=SimpleNamespace())
            special = prepare_pack_trial(
                this, executor, task_module, record, binding=binding, admission=admission,
                preparation=preparation, purpose=purpose,
                geometry_output=root / "private/id24_pack_sdk_geometry.json")
            if int(reward.tick) != 0 or list(this.take_action_cnt) != [0]:
                raise ID24RuntimeError("pack_native_initialization_advanced_trial")
            this.gen_instruction = MethodType(lambda self, env_idx: [spec["instruction"]], this)
            receipt = dict(schema=BACKEND, case_id=record["case_id"], physical_reset_count=1,
                           policy_action_count=0, expert_action_count=0,
                           robot=robot, objects=objects, special=special,
                           native_rule_clock_hz=250, native_update_per_physics_tick=1,
                           additional_update_at_control_ack=0, qualification_passed=False)
            write_new(root / "private/id24_reset.json", receipt)
            state.update(ready=True, receipt=receipt)
            return result
        except BaseException:
            state["poisoned"] = True
            raise

    env.reset = MethodType(reset, env)
    return state


def pack_session_class(base):
    class PackSession(base):
        def _register_native_evaluation(self):
            state = getattr(self.env, "_agentbench_id24_pack", {})
            reward = self.env.reward_manager
            if (not state.get("ready") or state.get("poisoned") or reward.tick != 0
                    or reward.order.events or state.get("receipt", {}).get("special", {}).get(
                        "native_score_kind") != "native_partial"):
                raise ID24RuntimeError("pack_source_native_evaluator_not_initialized")
            return dict(registered=True, native_evaluator=BACKEND,
                        source="scene_owner_SmallReward_PhysicalOrder",
                        rule_clock="every_native_sim_step", partial_score_is_success=False,
                        native_partial_score_available=True)
    return PackSession


from .process_capture import ProcessRecorder, _safe


class PackProcessRecorder(ProcessRecorder):
    """Keep the real native predicate state plus SmallReward's physical order."""
    native_evaluator = BACKEND

    def _task_state(self, capabilities):
        reward = self.env.reward_manager
        return dict(native_evaluator=BACKEND, native_physics_tick=int(reward.tick),
                    native_program=str(reward.program), native_order=_safe(reward.order.verdict()),
                    native_order_events=_safe(reward.order.events),
                    native_process_score=float(reward.get_score()[0]),
                    native_process_score_is_success=False)
