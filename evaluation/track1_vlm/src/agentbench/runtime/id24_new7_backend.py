"""Policy-neutral lifecycle for the scene owner's seven online rule tasks."""
from __future__ import annotations

from copy import deepcopy
import importlib
import inspect
import math
from pathlib import Path
from types import MethodType

from ..id24.runtime import ID24RuntimeError, NEW7
from ..id24.instructions import model_instruction
from ..storage import file_sha, read_json, write_new
from .id24_new7 import (
    load_owner_new7_components, native_failure_reason,
    read_bound_new7_initial_state, read_new7_outcome,
)

BACKEND = "agentbench.id24.new7-online-rules.v1"


def _input(record, name):
    refs = [r for r in record["files"] if Path(r["path"]).name == name]
    if len(refs) != 1 or file_sha(refs[0]["path"]) != refs[0]["sha256"]:
        raise ID24RuntimeError("new7_bound_input_changed:" + name)
    return read_json(refs[0]["path"])


def _owned(case, name):
    binding = case["id24_runtime"]["binding"]
    module = importlib.import_module("robodojo_data_generation.new_scenes." + name)
    source = Path(inspect.getsourcefile(module)).resolve(strict=True)
    refs = {str(Path(r["path"]).resolve()): r["sha256"] for r in binding["execution_lock"]["source_files"]}
    if refs.get(str(source)) != file_sha(source):
        raise ID24RuntimeError("new7_owner_module_unbound:" + name)
    return module


def new7_launch_description(record, binding):
    if record.get("task_name") not in NEW7 or binding.get("case_id") != record.get("case_id"):
        raise ID24RuntimeError("new7_launch_identity_invalid")
    source = record["runtime"]["task_source"]
    if file_sha(source["path"]) != source["sha256"]:
        raise ID24RuntimeError("new7_task_source_changed")
    layout = _input(record, "layout.json")
    from .id24_assets import new7_asset_description

    assets = new7_asset_description(record, binding)
    return dict(native_root=str(Path(source["path"]).parents[3]),
                source_runtime=_input(record, "runtime_resolved_config.json"),
                source_layout=layout, physical_layout=layout, task_program=None,
                instruction=model_instruction(record)["text"], scene_seed=record["scene_seed"],
                native_task_source=source, asset_root=assets["asset_root"])


def install_new7_preinit(case, root):
    # Native source constructors own object physics. Only the water observer's
    # contact-report setting needs to precede scene construction.
    if case["task_name"] == "hold_water_mug":
        import carb
        settings = carb.settings.get_settings()
        settings.set_bool("/physics/disableContactProcessing", False)
        if settings.get("/physics/disableContactProcessing") is not False:
            raise ID24RuntimeError("new7_cpu_contact_reporting_unavailable")
        write_new(Path(root)/"private/id24_water_contact_preinit.json", dict(
            disable_contact_processing=False, purpose="observational_contact_reporting"))
    return dict(ready=False, poisoned=False, reset_count=0, provider=None)


def configure_new7_task(registry, case):
    """The source-bound task class already selects its native rule machine."""
    return None


class New7EvaluationReadback:
    """Mechanical EvalEnv adapter; never evaluate generic empty check groups."""
    def __init__(self, env):
        self.env = env
        self.calls = 0

    def init_state(self):
        # New7's baseline is prepare_new7 on the measured settled state.
        if getattr(self.env, "_trial_active", False):
            raise ID24RuntimeError("new7_baseline_cannot_be_reinitialized_during_trial")

    def step(self, env_idx_list=None):
        if env_idx_list not in (None, [0], (0,)):
            raise ID24RuntimeError("new7_single_environment_required")
        self.calls += 1
        return read_new7_outcome(self.env)

    def get_score(self):
        return self.env.get_score()

    def get_reward(self, final_check=False):
        return [float(read_new7_outcome(self.env)["success"])]


def close_new7_provider(env, state, output):
    """Stop the native trial and flush owned sensor evidence exactly once."""
    if state.get("provider_close_started"):
        return []
    state["provider_close_started"] = True
    errors = []
    if getattr(env, "_trial_active", False):
        try:
            state["final_native_report"] = env.end_new7_trial()
        except BaseException as error:
            errors.append(error)
    provider = state.get("provider")
    if provider is not None:
        try:
            provider.close()
        except BaseException as error:
            errors.append(error)
            # WaterContacts.close closes particles before its JSONL stream;
            # still attempt independent owned handles if the first close fails.
            for attribute in ("particles", "stream"):
                handle = getattr(provider, attribute, None)
                if handle is not None and callable(getattr(handle, "close", None)):
                    try:
                        handle.close()
                    except BaseException as close_error:
                        errors.append(close_error)
    state["provider_closed"] = not errors
    path = Path(output) / "provider_cleanup.json"
    if not path.exists():
        write_new(path, dict(schema="agentbench.id24.new7-provider-cleanup.v1",
                            provider_constructed=provider is not None,
                            provider_closed=not errors, physical_steps_added=0,
                            exceptions=[type(error).__name__ for error in errors]))
    return errors


def _native_end(this):
    """Map the native rule result and original action limit to EvalEnv flags."""
    outcome = read_new7_outcome(this)
    report = outcome["native_report"]
    failure = native_failure_reason(report)
    previous = bool(this.end_flag[0])
    done = outcome["success"] or failure is not None or int(this.take_action_cnt[0]) >= int(this.step_lim)
    this.success = [outcome["success"]]
    this.end_flag = [done]
    if done and not previous:
        this.get_obs_batch(env_idx_list=[0], last_frame=True)
    return done


def install_new7_setup_bridge(env, initial, case, preinit, output):
    """Adapt EvalEnv's construction mask without changing its stability test.

    New7.reset leaves success=False because no task has succeeded yet. The
    legacy EvalEnv instead uses that field as the eligible-environment mask
    inside setup_scene. Restore owner construction state before that check,
    and expose its mask only while the unchanged native setup runs.
    """
    if getattr(env, "_agentbench_id24_new7_setup", False) or env.num_envs != 1:
        raise ID24RuntimeError("new7_native_setup_bridge_invalid_or_duplicate")
    original = env.setup_scene
    refs = {str(Path(row["path"]).resolve()): row["sha256"]
            for row in case["id24_runtime"]["binding"]["execution_lock"]["source_files"]}
    sources = {}
    for name, method in (("setup_scene", original),
                         ("configure_initial_joints", env.configure_initial_joints),
                         ("restore_new7_scene", env.restore_new7_scene)):
        path = Path(inspect.getsourcefile(method)).resolve(strict=True)
        digest = file_sha(path)
        if refs.get(str(path)) != digest:
            raise ID24RuntimeError("new7_native_setup_source_not_locked: " + name)
        sources[name] = dict(path=str(path), sha256=digest)
    env._agentbench_id24_new7_setup = True

    def setup(this):
        if (preinit.get("native_setup_count", 0) or preinit.get("reset_count") != 1
                or this._trial_active or this._new7_tick != 0):
            raise ID24RuntimeError("new7_native_setup_outside_single_construction")
        preinit["native_setup_count"] = 1
        task_success, task_end = deepcopy(this.success), deepcopy(this.end_flag)
        if len(task_success) != 1 or len(task_end) != 1:
            raise ID24RuntimeError("new7_native_setup_state_shape_invalid")
        # These are the same source-owner operations used immediately after
        # bare New7.reset by new_capture.py. EvalEnv inserts its stability
        # phase at this boundary, so configure before it, exactly once.
        preinit["initial_joint_readbacks"] = this.configure_initial_joints(deepcopy(initial))
        preinit["initial_restore_readbacks"] = this.restore_new7_scene(deepcopy(initial))
        mask = [not bool(task_end[0])]
        this.success = mask.copy()
        completed = False
        try:
            result = original()
            if this.success != [True] or this.end_flag != [False]:
                raise ID24RuntimeError("new7_native_setup_did_not_accept_environment")
            completed = True
            return result
        finally:
            native_success, native_end = deepcopy(this.success), deepcopy(this.end_flag)
            # Never publish the eligibility mask as native task success. Keep
            # any native failure/end flag; a failed setup remains a failure.
            this.success = task_success
            if completed:
                this.end_flag = task_end
            write_new(Path(output)/"native_setup_bridge.json", dict(
                schema="agentbench.id24.new7-native-setup.v1", sources=sources,
                task_success_before=task_success, eligibility_mask=mask,
                native_setup_completed=completed, native_success_after=native_success,
                native_end_after=native_end, task_success_restored=deepcopy(this.success),
                task_end_after=deepcopy(this.end_flag), native_stability_check_unchanged=True,
                native_stability_thresholds_changed=False, physical_resets_added=0,
                initial_joint_configuration_count=1, initial_scene_restore_count=1,
                task_rule_clock_started=False))

    env.setup_scene = MethodType(setup, env)


def install_new7_environment(env, case, root, preinit):
    """Wrap a single native reset and start live rules after measured settling."""
    if getattr(env, "_agentbench_id24_new7", None) is not None:
        raise ID24RuntimeError("new7_environment_already_installed")
    record, runtime = case["id24_record"], case["id24_runtime"]
    binding, receipt = runtime["binding"], runtime["receipt"]
    initial = read_bound_new7_initial_state(binding)
    from .id24_rigid import read_rigid_initial_state, restore_measured_robot_state

    measured_robot = read_rigid_initial_state(record)
    components = load_owner_new7_components(binding, receipt)
    provider_type, validate = components["provider_type"], components["validate_initialized"]
    output = Path(root)/"private/id24_new7"
    output.mkdir(parents=True, exist_ok=False)
    original_reset = env.reset
    original_close = env.close
    env._agentbench_id24_new7 = preinit
    # EvalEnv's reset renders an observation before the task's live rules begin.
    # Bind the concrete public instruction without creating a rule baseline.
    env.gen_instruction = MethodType(lambda this, env_idx: [model_instruction(record)["text"]], env)
    env.reward_manager = New7EvaluationReadback(env)
    env.is_episode_end = MethodType(_native_end, env)
    install_new7_setup_bridge(env, initial, case, preinit, output)

    def close(this):
        if preinit.get("environment_close_started"):
            return
        preinit["environment_close_started"] = True
        errors = close_new7_provider(this, preinit, output)
        try:
            original_close()
        except BaseException as error:
            errors.append(error)
        if errors:
            raise errors[0]

    env.close = MethodType(close, env)

    def reset(this, *args, **kwargs):
        if preinit["reset_count"]:
            raise ID24RuntimeError("new7_physical_reset_cannot_repeat")
        preinit["reset_count"] += 1
        try:
            result = original_reset(*args, **kwargs)
            if this.task_id in {"set_button_colors", "hold_button_until_cue"}:
                _owned(case, "button_visual_state").install_button_visuals(this, output)
            if preinit.get("native_setup_count") != 1:
                raise ID24RuntimeError("new7_native_setup_bridge_not_called")
            joints = preinit["initial_joint_readbacks"]
            this.robot_manager.set_origin_endpose()
            this.robot_manager.set_robot_init_state()
            for _ in range(50):
                this.sim_step(render=False)
            this.prepare_new7(deepcopy(initial))
            from env.environment.task_env import TaskEnv
            policy_step = this.step
            this.step = MethodType(TaskEnv.step, this)
            try:
                warmup = _owned(case, "warmup").warmup_materials(
                    this, output/"material_readiness.json",
                    timeout_seconds=300. if this.task_id == "hold_water_mug" else 120.)
            finally:
                this.step = policy_step
            velocities = this.restore_new7_scene(deepcopy(initial))
            for _ in range(50):
                this.sim_step(render=False)
            before = this.measured_poses(initial["objects"])
            steps = int(math.ceil(.5 / float(this.dt)))
            for _ in range(steps):
                this.sim_step(render=False)
            actual = this.prepare_new7(deepcopy(initial))
            stability = dict(duration_seconds=steps*float(this.dt), before=before,
                             after=actual["actual_initial_poses"])
            actual["settled_stability"] = stability
            labels = tuple(initial["objects"])
            provider = (provider_type(this, labels, output, actual)
                        if this.task_id in {"hold_water_mug", "hold_button_until_cue"}
                        else provider_type(this, labels, output))
            preinit["provider"] = provider
            if this.task_id in {"set_button_colors", "hold_button_until_cue"}:
                this._button_visual_publication.accept_contact_reporting_setup()
            for _ in range(25):
                this.sim_step(render=False)
            provider.calibrate_initial_support()
            if this.task_id == "hold_water_mug":
                refs = [r for r in record["files"] if Path(r["path"]).name == "canonical_fluid_seed.npz"]
                reference = Path(refs[0]["path"]) if len(refs) == 1 else None
                if reference is not None and file_sha(reference) != refs[0]["sha256"]:
                    raise ID24RuntimeError("new7_canonical_water_seed_changed")
                _owned(case, "water_start").canonical_water_start(this, actual, output, reference)
            robot_restore = restore_measured_robot_state(this, measured_robot)
            actual = this.prepare_new7(deepcopy(initial))
            actual["settled_stability"] = {**stability, "after": actual["actual_initial_poses"]}
            for label in joints:
                joints[label]["actual"] = this.task_object(label).get_all_joints_info()
            checked = validate({"initial_state": deepcopy(initial)}, actual, joints)
            if checked.get("passed") is not True:
                raise ID24RuntimeError("new7_native_initialization_failed")
            if this.task_id == "clear_keyboard_then_close_laptop":
                window = _owned(case, "b06_live_window").install_prepared_b06_window(this)
                write_new(output/"live_window_binding.json", window)
            elif this.task_id == "hold_water_mug":
                window = _owned(case, "b08_live_window").install_prepared_b08_window(this)
                write_new(output/"live_window_binding.json", window)
            elif this.task_id == "hold_button_until_cue":
                _owned(case, "visible_cue_binding").prepare_visible_cue(this, actual, output)
            this._agentbench_id24_prepared = True
            this.begin_new7_trial(provider)
            this.render()
            preinit.update(ready=True, initial=actual, joints=joints)
            write_new(output/"initialization.json", dict(
                schema=BACKEND, case_id=record["case_id"], physical_reset_count=1,
                actual_initial_state=actual, native_initialization=checked,
                joint_readbacks=joints, cleared_velocities=velocities,
                measured_robot_restore=robot_restore,
                material_warmup_control_scope="source_owner_initialization_motion_before_policy_and_rule_clock",
                material_readiness=warmup, provider=provider.source_id,
                model_calls=0, policy_action_count=0, qualification_passed=False))
            return result
        except BaseException:
            preinit["poisoned"] = True
            # Preserve the reset failure; cleanup diagnostics are a separate
            # receipt, and server teardown still closes the native environment.
            try:
                close_new7_provider(this, preinit, output)
            except BaseException:
                pass
            raise
    env.reset = MethodType(reset, env)
    return preinit


def new7_session_class(base):
    class New7Session(base):
        def _register_native_evaluation(self):
            state = getattr(self.env, "_agentbench_id24_new7", {})
            if not state.get("ready") or state.get("poisoned") or not self.env._trial_active:
                raise ID24RuntimeError("new7_trial_not_initialized")
            return dict(registered=True, source="scene_owner_online_rules",
                        native_evaluator=BACKEND, rule_clock="every_native_sim_step",
                        native_report=read_new7_outcome(self.env)["native_report"],
                        native_partial_score_available=False)
    return New7Session


from .process_capture import ProcessRecorder, _safe


class New7ProcessRecorder(ProcessRecorder):
    """Archive real online-rule reports alongside the shared physical channels."""
    native_evaluator = BACKEND

    def install(self):
        if not isinstance(self.env.reward_manager, New7EvaluationReadback):
            raise ID24RuntimeError("new7_evaluation_readback_missing")
        self.reward_manager = self.env.reward_manager
        self._native_update = self.env._update_trial

    def _check_observers(self):
        if self.reward_manager is not self.env.reward_manager or self._native_update != self.env._update_trial:
            raise ID24RuntimeError("new7_rule_observer_replaced")
        if not getattr(self.env, "_agentbench_id24_prepared", False):
            raise ID24RuntimeError("new7_capture_before_trial")

    def _reward_state(self):
        report = read_new7_outcome(self.env)
        return dict(native_evaluator=BACKEND, report=_safe(report["native_report"]),
                    task_name=self.task, native_physics_tick=int(self.env._new7_tick),
                    native_score=report["native_score"], native_partial_score=None,
                    measured_provider=self.env._evidence_provider.source_id,
                    unavailable_fields=["check_list", "final_check_list", "trigger_check_list", "parser"],
                    environment={name: _safe(getattr(self.env, name))
                                 for name in ("success", "end_flag", "take_action_cnt", "step_lim")})

    def _task_state(self, capabilities):
        return dict(native_evaluator=BACKEND, native_report=_safe(self.env.run_reward()),
                    task_clock_tick=int(self.env._new7_tick))


def validate_rule_capture(contract, frame, root):
    """Validate the independent rule schema without fabricating legacy fields."""
    case = read_json(Path(root)/"private/native_case.json")
    if (contract.get("native_evaluator") != BACKEND
        or case.get("source") != "unibench_id24"
        or case.get("task_name") not in NEW7
        or frame.get("task_name") != case.get("task_name")):
        raise ID24RuntimeError("new7_capture_source_contract_invalid")
    state = frame.get("reward_state", {})
    report = state.get("report", {})
    binding = case["id24_runtime"]["binding"]
    try:
        failure = native_failure_reason(report)
    except ID24RuntimeError as error:
        raise ID24RuntimeError("new7_capture_native_report_invalid") from error
    if (state.get("native_evaluator") != BACKEND
        or state.get("task_name") != case["task_name"]
        or type(state.get("native_physics_tick")) is not int
        or state["native_physics_tick"] < 0
        or state.get("native_partial_score") is not None
        or type(report.get("success")) is not bool
        or (report.get("success") is True and failure is not None)
        or state.get("native_score") != (100.0 if report["success"] else 0.0)
        or state.get("measured_provider") != binding["execution_lock"].get("measured_provider")
        or any(key in state for key in ("check_list", "final_check_list", "trigger_check_list", "parser"))):
        raise ID24RuntimeError("new7_capture_native_report_invalid")
    if frame["native_step_id"] == 0 and state["native_physics_tick"] != 0:
        raise ID24RuntimeError("new7_initial_rule_clock_not_zero")
    return True
