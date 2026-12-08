"""Source-bound conveyor initialization; never run the owner's expert controller.

The owner's constructor compatibility, reset restoration, contact measurement
and native baseline are reused. Our initialization actuator only holds measured
joint positions; no task label or future trajectory chooses an action.
"""
from __future__ import annotations

from functools import partial
import importlib
import inspect
import json
import math
from numbers import Integral, Real
from pathlib import Path
from types import CodeType, MethodType, SimpleNamespace

from ..id24.runtime import ID24RuntimeError, conveyor_view_dependencies
from ..id24.instructions import model_instruction
from ..storage import file_sha

TASK = "match_and_pick_from_conveyor"
PROFILE = "authored_surface_readback_v3"


def _json_receipt_sink(sink):
    """Copy native signal containers to JSON at the audit-output boundary.

    Reuse the process recorder's strict finite-signal conversion. In particular,
    a native ndarray is preserved element-for-element, never stringified or
    substituted into the live state returned by the owner initializer.
    """
    if not callable(sink):
        raise ID24RuntimeError("conveyor_receipt_sink_required")
    from .process_capture import _safe

    def data_only(value, depth=0):
        if depth > 32 or callable(value):
            raise ID24RuntimeError("conveyor_unsupported_receipt_signal")
        if isinstance(value, dict):
            for part in value.values():
                data_only(part, depth + 1)
        elif isinstance(value, (list, tuple)):
            for part in value:
                data_only(part, depth + 1)

    def emit(event):
        if not isinstance(event, dict):
            raise ID24RuntimeError("conveyor_receipt_mapping_required")
        data_only(event)
        return sink(_safe(event))

    return emit


def _read_ref(ref):
    path = Path(ref["path"])
    if not path.is_file() or file_sha(path) != ref["sha256"]:
        raise ID24RuntimeError("conveyor_bound_input_changed:" + str(path))
    return json.loads(path.read_text())


def _input(record, name):
    refs = [r for r in record["files"] if Path(r["path"]).name == name]
    if len(refs) != 1:
        raise ID24RuntimeError("conveyor_input_not_unique:" + name)
    return _read_ref(refs[0])


def conveyor_launch_description(record, binding):
    if record.get("task_name") != TASK or binding.get("case_id") != record.get("case_id"):
        raise ID24RuntimeError("conveyor_case_identity_mismatch")
    view = _input(record, "view.json")
    layout, scene = _read_ref(view["layout"]), _read_ref(view["scene_manifest"])
    if view.get("scene_seed") != record["scene_seed"] or scene.get("task_name") != TASK:
        raise ID24RuntimeError("conveyor_view_identity_mismatch")
    lock = binding.get("execution_lock") or {}
    refs = {r["path"]: r["sha256"] for r in conveyor_view_dependencies(binding)}
    for ref in (view["layout"], view["scene_manifest"]):
        if refs.get(ref["path"]) != ref["sha256"]:
            raise ID24RuntimeError("conveyor_view_dependency_not_locked")
    source = record["runtime"]["task_source"]
    if file_sha(source["path"]) != source["sha256"]:
        raise ID24RuntimeError("conveyor_native_task_changed")
    native = str(Path(source["path"]).parents[3])
    if lock.get("native_root") != native:
        raise ID24RuntimeError("conveyor_native_root_mismatch")
    return dict(native_root=native, source_runtime=_input(record, "runtime_resolved_config.json"),
                source_layout=layout, physical_layout=layout, scene_manifest=scene,
                instruction=model_instruction(record)["text"], scene_seed=record["scene_seed"],
                task_program=None, native_task_source=source)


def _owned(binding, receipt, name):
    if (receipt.get("status") not in {"sources_verified", "admitted"}
        or receipt.get("binding_sha256") != binding.get("binding_sha256")
        or receipt.get("case_id") != binding.get("case_id")):
        raise ID24RuntimeError("conveyor_source_verification_required")
    module = importlib.import_module("robodojo_data_generation." + name)
    path = Path(inspect.getsourcefile(module)).resolve(strict=True)
    refs = {str(Path(r["path"]).resolve()): r["sha256"]
            for r in binding["execution_lock"]["source_files"]}
    if refs.get(str(path)) != file_sha(path):
        raise ID24RuntimeError("conveyor_owner_module_not_locked:" + name)
    return module


def install_conveyor_preinit(binding, source_receipt, receipt_sink):
    """Call after Isaac app startup but before constructing TaskEnv."""
    if binding.get("task_name") != TASK or not callable(receipt_sink):
        raise ID24RuntimeError("conveyor_preinit_arguments_invalid")
    receipt_sink = _json_receipt_sink(receipt_sink)
    from isaacsim.core.utils.extensions import enable_extension
    from isaaclab.sim import SimulationContext
    from env.scene_manager.objects.dynamic import DynamicObject
    from env.environment.task_env import TaskEnv
    import carb

    state = dict(recording_started=False, reset_count=0, repairs=[], readbacks=[])
    # The asset path comes from the source scene manifest, checked by the caller.
    view_ref = next(r for r in binding["input_files"] if Path(r["path"]).name == "view.json")
    scene = _read_ref(_read_ref(view_ref)["scene_manifest"])
    assets = [r for r in scene["asset_bindings"]["conveyor"]["files"]
              if Path(r["path"]).suffix in {".usd", ".usda", ".usdc", ".usdz"}]
    if len(assets) != 1 or file_sha(assets[0]["path"]) != assets[0]["sha256"]:
        raise ID24RuntimeError("conveyor_root_asset_binding_invalid")
    enable_extension("isaacsim.asset.gen.conveyor")
    repair = _owned(binding, source_receipt, "match_conveyor_preinit_repair")
    readback = _owned(binding, source_receipt, "match_conveyor_readback")
    reset = _owned(binding, source_receipt, "match_conveyor_reset_compat")
    contact = _owned(binding, source_receipt, "match_visible_contact")
    getter = lambda: state["recording_started"]

    def save(kind, row):
        state[kind].append(row)
        receipt_sink(dict(kind=kind, evidence=row))

    repair.install_match_conveyor_preinit_hook(
        DynamicObject, source_asset_path=Path(assets[0]["path"]),
        repair_config_id="match_conveyor.authored_surface_source_collision.candidate.v3",
        add_child_collision=False, recording_started_getter=getter,
        physics_step_getter=lambda: int(SimulationContext.instance().current_time_step_index),
        report_sink=partial(save, "repairs"))
    readback.install_readback_before_scene(
        TaskEnv, settings=carb.settings.get_settings(), context_getter=SimulationContext.instance,
        recording_started_getter=getter, report_sink=partial(save, "readbacks"),
        profile_id=PROFILE, reset_index_installer=partial(reset.install_reset_index_compatibility,
                                                        profile_id=PROFILE))
    state["contacts"] = contact.MatchCompleteContactDiagnostics()
    receipt_sink(dict(kind="contacts_preinit", evidence=state["contacts"].install_before_task_ctor()))
    return state


def _array(value):
    import numpy as np
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _pose(env, label, *, relative=True):
    import numpy as np
    p, q = env.scene_manager.layout_manager.get_instance_pose(env_idx=0, label=label, relative=relative)
    return np.concatenate([_array(p).reshape(-1)[:3], _array(q).reshape(-1)[:4]])


def _object_state(env, label):
    m = env.scene_manager.layout_manager
    obj = m.get_scene_object(0, m.get_instance_name(0, label))
    # Rigid conveyor objects must provide real velocities; never synthesize zeros.
    return dict(pose=_pose(env, label), pose_world=_pose(env, label, relative=False), exists=True,
                linear_velocity=_array(obj.get_linear_velocity()).reshape(-1)[:3],
                angular_velocity=_array(obj.get_angular_velocity()).reshape(-1)[:3],
                velocity_valid=True, velocity_missing_reason=None)


def _capture_rgb(camera):
    import numpy as np
    raw = camera._annotators["rgba"].get_data(device="cpu")
    if isinstance(raw, dict):
        raw = raw["data"]
    raw = _array(raw)
    tw, th = camera.tiled_resolution
    w, h = camera.camera_resolution
    return np.asarray(raw, dtype=np.uint8).reshape(th, tw, 4)[:h, :w, :3].copy()


def _native_lift_clock(env, state, *, physics_clock):
    """Read the owner's physical clocks plus the native recorded-action count.

    Wrapper steps and SDK steps are distinct counters, including during reset.
    Neither is a substitute for EvalEnv's actual recorded control count.
    """
    value = dict(physics_clock(env))
    counts = getattr(env, "take_action_cnt", None)
    if not isinstance(counts, (list, tuple)) or len(counts) != 1:
        raise ID24RuntimeError("conveyor_native_control_counter_unavailable")
    value.update(recorded_control_tick=counts[0],
                 recording_started=state.get("recording_started"))
    for key in ("wrapper_physics_step_counter", "physics_time_step_index", "recorded_control_tick"):
        item = value.get(key)
        if isinstance(item, bool) or not isinstance(item, Integral) or item < 0:
            raise ID24RuntimeError("conveyor_native_clock_invalid:" + key)
    seconds = value.get("physics_time_seconds")
    if (isinstance(seconds, bool) or not isinstance(seconds, Real)
            or not math.isfinite(float(seconds)) or seconds < 0):
        raise ID24RuntimeError("conveyor_native_clock_invalid:physics_time_seconds")
    if type(value["recording_started"]) is not bool:
        raise ID24RuntimeError("conveyor_native_clock_invalid:recording_started")
    return value


def _bind_native_lift_baseline(env, record, binding, reward, *, native_root, clock_getter):
    """Expose native source identities during this one read-only owner call.

    The locked owner's binder only inspects method sources and reads poses and
    clocks. Its source inspection does not unwrap our two process observers.
    Restore those exact observers before any scoring or control can continue;
    this scope must never be used for the owner's predicate measurement call.
    """
    from .process_capture import ProcessRecorder

    manager = env.reward_manager
    recorder = getattr(manager, "_agentbench_process_recorder", None)
    if (type(recorder) is not ProcessRecorder or recorder.env is not env
            or recorder.reward_manager is not manager):
        raise ID24RuntimeError("conveyor_baseline_process_recorder_required")
    recorder._check_observers()
    root = Path(native_root).resolve(strict=True)
    refs = {str(Path(r["path"]).resolve()): r["sha256"]
            for r in binding["execution_lock"]["source_files"]}
    observer_codes = [code for code in ProcessRecorder._observer.__code__.co_consts
                      if isinstance(code, CodeType) and code.co_name == "observed"]
    if len(observer_codes) != 1:
        raise ID24RuntimeError("conveyor_baseline_observer_implementation_invalid")
    originals, observers, sources = {}, {}, {}
    # Finish every validation before replacing either method.
    for name in ("check_once", "call_func_parser"):
        observer = getattr(manager, name)
        original = getattr(observer, "__wrapped__", None)
        if (observer is not recorder.observers.get(name) or not inspect.isfunction(observer)
                or observer.__code__ is not observer_codes[0]
                or not inspect.ismethod(original) or original.__self__ is not manager
                or original.__func__ is not getattr(type(manager), name, None)):
            raise ID24RuntimeError("conveyor_baseline_unknown_reward_wrapper:" + name)
        closure = inspect.getclosurevars(observer).nonlocals
        if (closure.get("self") is not recorder or closure.get("original") is not original
                or closure.get("name") != name or closure.get("via") != "reward_manager"):
            raise ID24RuntimeError("conveyor_baseline_unknown_reward_wrapper:" + name)
        source = Path(inspect.getsourcefile(original)).resolve(strict=True)
        digest = file_sha(source)
        if not source.is_relative_to(root) or refs.get(str(source)) != digest:
            raise ID24RuntimeError("conveyor_baseline_native_method_not_locked:" + name)
        originals[name], observers[name] = original, observer
        sources[name] = dict(path=str(source), sha256=digest,
                             qualified_name=original.__func__.__qualname__)
    clock_before = clock_getter()
    before = (recorder.sequence, len(recorder.events), len(recorder.event_errors))
    try:
        for name, original in originals.items():
            setattr(manager, name, original)
        result = reward.bind_native_lift_baseline(
            env, source_root=root, expected_task_sha256=record["runtime"]["task_source"]["sha256"],
            clock_getter=clock_getter)
    finally:
        for name, observer in observers.items():
            setattr(manager, name, observer)
        recorder._check_observers()
        clock_after = clock_getter()
        if (before != (recorder.sequence, len(recorder.events), len(recorder.event_errors))
                or clock_before != clock_after):
            raise ID24RuntimeError("conveyor_baseline_read_only_scope_changed_state")
    return result, dict(native_method_sources=sources, observers_restored=True,
                        observed_event_sequence_before=before[0],
                        observed_event_sequence_after=recorder.sequence,
                        clock_before=clock_before, clock_after=clock_after)


class _InitializationHold:
    """Hold the measured robot configuration during native reset settling."""
    def __init__(self, env, recorder=None, capture_interval=5):
        self.env, self.interval, self.tick = env, capture_interval, 0
        self.command = {}
        manager = env.robot_manager
        for arm in ("left_arm", "right_arm"):
            robot = manager.get_robot_by_arm_name(arm)
            values = ((arm, manager.get_joint(robot, [0])[0]),
                      (robot.gripper_name, manager.get_end_effector_real_val(robot, [0])[0]))
            for name, value in values:
                p = _array(value).reshape(-1).tolist()
                self.command[manager.process_name(name)] = dict(position=p, velocity=[0.] * len(p))

    def _step(self, phase):
        if phase != "native_reset_stabilization_before_Task_frame_zero" or self.tick >= 300:
            raise ID24RuntimeError("conveyor_initializer_cannot_execute_policy")
        from env.robot_manager.control_manager import MetaControl
        from env.environment.task_env import TaskEnv
        # EvalEnv.step consumes environment indices, unlike TaskEnv.step.
        # Hold actuators through the native base API, then advance physics once.
        TaskEnv.step(self.env, meta_control_list=[MetaControl(self.command)])
        self.env.sim_step(render=False)
        self.tick += 1
        if self.tick % self.interval == 0:
            self.env.render()


def install_conveyor_reset_bridge(env, record, binding, source_receipt, state, output_root, receipt_sink):
    """Wrap one native reset; all initialization ends before observation zero."""
    if getattr(env, "_agentbench_id24_conveyor", None) is not None:
        raise ID24RuntimeError("conveyor_reset_bridge_already_installed")
    receipt_sink = _json_receipt_sink(receipt_sink)
    spec = conveyor_launch_description(record, binding)
    capture = _owned(binding, source_receipt, "match_conveyor_capture")
    phase = _owned(binding, source_receipt, "match_visible_task_phase")
    reward = _owned(binding, source_receipt, "match_conveyor_reward")
    import torch
    r = SimpleNamespace(torch=torch, _pose=_pose, _object_state=_object_state, _capture_rgb=_capture_rgb,
                        CleanEpisodeExecutor=_InitializationHold, DiscardingCameraRecorder=lambda env: None)
    output = Path(output_root)
    output.mkdir(parents=True, exist_ok=False)
    original = env.reset
    env._agentbench_id24_conveyor = state

    def reset(this, *args, **kwargs):
        if state["reset_count"] or state["recording_started"]:
            raise ID24RuntimeError("conveyor_physical_reset_cannot_repeat")
        state["reset_count"] += 1
        result = original(*args, **kwargs)
        if abs(float(this.dt) - .004) > 1e-12 or not state["repairs"]:
            raise ID24RuntimeError("conveyor_native_initialization_profile_mismatch")
        if any(r.get("source_bytes_unchanged") is not True or r.get("add_child_collision") is not False
               or r.get("source_child_structure_verified") is not True for r in state["repairs"]):
            raise ID24RuntimeError("conveyor_source_asset_compatibility_failed")
        contacts = state["contacts"]
        contact_binding = contacts.bind_after_reset(this)
        receipt_sink(dict(kind="contact_binding", evidence=contact_binding))
        receipt_sink(dict(kind="restore", evidence=capture._restore_before_recording(this, spec["source_layout"], r)))
        receipt_sink(dict(kind="materials", evidence=capture._wait_for_conveyor_materials(this, r, output)))
        capture._restore_before_recording(this, spec["source_layout"], r, restore_scene=False)
        init = phase.canonical_native_initialization(r, this, output, contacts, contact_binding)
        this.reward_manager.init_state()
        state["baseline"], baseline_scope = _bind_native_lift_baseline(
            this, record, binding, reward, native_root=spec["native_root"],
            clock_getter=partial(_native_lift_clock, this, state, physics_clock=capture._physics_clock))
        state["recording_started"] = True
        receipt_sink(dict(kind="initialization_complete", physical_reset_count=1,
                          initialization_control_ticks=300, policy_action_count=0,
                          evidence=init, baseline=state["baseline"],
                          baseline_source_observer_scope=baseline_scope))
        return result

    env.reset = MethodType(reset, env)
    env.gen_instruction = MethodType(lambda this, env_idx: [model_instruction(record)["text"]], env)
    return state
