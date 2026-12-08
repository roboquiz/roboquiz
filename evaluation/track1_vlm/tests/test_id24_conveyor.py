import copy
import importlib.util
import inspect
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from agentbench.runtime.id24_conveyor import (
    _InitializationHold, _input, _object_state, _json_receipt_sink, _native_lift_clock,
    _bind_native_lift_baseline, conveyor_launch_description, install_conveyor_reset_bridge,
)
from agentbench.id24.runtime import ID24RuntimeError
from agentbench.storage import file_sha
from agentbench.id24.runtime import resolve_runtime, verify_runtime_sources, conveyor_view_dependencies


def _owner_clock_contract(clock_getter):
    # Exact _clock body from locked match_conveyor_reward.py (file SHA
    # 0af93a5eab7236f126b49198b6ff2491983d074d82ce4fe0c611e029d4504fa6).
    # A separate read-only CPU audit executes that source function itself.
    import math
    from numbers import Integral, Real
    value = dict(clock_getter())
    for key in ("wrapper_physics_step_counter", "physics_time_step_index", "recorded_control_tick"):
        item = value.get(key)
        if isinstance(item, bool) or not isinstance(item, Integral) or item < 0:
            raise ValueError(f"native lift clock lacks valid {key}")
    seconds = value.get("physics_time_seconds")
    if (isinstance(seconds, bool) or not isinstance(seconds, Real)
            or not math.isfinite(float(seconds)) or seconds < 0):
        raise ValueError("native lift clock lacks valid physics_time_seconds")
    if type(value.get("recording_started")) is not bool:
        raise ValueError("native lift clock lacks recording state")
    return value


def _native_manager_with_observers(tmp_path, env):
    from agentbench.runtime.process_capture import ProcessRecorder
    path = tmp_path / "native_reward.py"
    path.write_text("class RewardManager:\n"
                    "    def check_once(self, *args, **kwargs):\n        return True\n"
                    "    def call_func_parser(self, *args, **kwargs):\n        return True\n")
    spec = importlib.util.spec_from_file_location("conveyor_test_native_reward", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    env.reward_manager = module.RewardManager()
    recorder = ProcessRecorder(env, {}, tmp_path / "evidence", "match_and_pick_from_conveyor")
    recorder.install()
    binding = dict(execution_lock=dict(source_files=[dict(path=str(path), sha256=file_sha(path))]))
    return recorder, binding, path


def test_conveyor_baseline_native_source_scope_restores_exact_observers_and_events(tmp_path):
    env = SimpleNamespace(take_action_cnt=[0])
    recorder, binding, source = _native_manager_with_observers(tmp_path, env)
    observers = dict(recorder.observers)
    clock = dict(wrapper_physics_step_counter=10, physics_time_step_index=12,
                 recorded_control_tick=0, physics_time_seconds=.048, recording_started=False)
    calls = []
    def owner_bind(env, **kw):
        calls.append(True)
        for name in observers:
            method = getattr(env.reward_manager, name)
            assert inspect.ismethod(method) and method.__self__ is env.reward_manager
            assert Path(inspect.getsourcefile(method)) == source
        assert kw["clock_getter"]() == clock
        return {"measurement_valid": True}
    result, receipt = _bind_native_lift_baseline(env, dict(runtime=dict(task_source=dict(sha256="1" * 64))),
        binding, SimpleNamespace(bind_native_lift_baseline=owner_bind),
        native_root=tmp_path, clock_getter=lambda: dict(clock))
    assert result == {"measurement_valid": True} and len(calls) == 1
    assert receipt["observers_restored"] and receipt["clock_before"] == receipt["clock_after"]
    assert all(getattr(env.reward_manager, name) is observer for name, observer in observers.items())
    assert recorder.sequence == 0 and recorder.events == []
    env.reward_manager.check_once("predicate", 0)
    assert recorder.sequence == 1 and len(recorder.events) == 1


@pytest.mark.parametrize("change", ["raise", "clock", "events"])
def test_conveyor_baseline_scope_restores_observers_on_owner_failure_or_state_change(tmp_path, change):
    env = SimpleNamespace(take_action_cnt=[0])
    recorder, binding, _ = _native_manager_with_observers(tmp_path, env)
    observers = dict(recorder.observers)
    clock = {"tick": 12}
    def owner_bind(env, **kw):
        if change == "raise":
            raise ValueError("native baseline source failure")
        if change == "clock":
            clock["tick"] += 1
        else:
            recorder.sequence += 1
        return {}
    error = ValueError if change == "raise" else ID24RuntimeError
    message = "native baseline source failure" if change == "raise" else "read_only_scope_changed_state"
    with pytest.raises(error, match=message):
        _bind_native_lift_baseline(env, dict(runtime=dict(task_source=dict(sha256="1" * 64))),
            binding, SimpleNamespace(bind_native_lift_baseline=owner_bind),
            native_root=tmp_path, clock_getter=lambda: dict(clock))
    assert all(getattr(env.reward_manager, name) is observer for name, observer in observers.items())
    recorder._check_observers()


@pytest.mark.parametrize("change", ["unknown_wrapper", "copied_closure", "wrong_receiver", "wrong_descriptor", "wrong_sha", "outside_root"])
def test_conveyor_baseline_rejects_unverified_observer_before_either_method_changes(tmp_path, change):
    from functools import wraps
    env = SimpleNamespace(take_action_cnt=[0])
    recorder, binding, source = _native_manager_with_observers(tmp_path, env)
    manager = env.reward_manager
    if change == "unknown_wrapper":
        @wraps(manager.call_func_parser.__wrapped__)
        def unknown(*args, **kwargs): return True
        manager.call_func_parser = recorder.observers["call_func_parser"] = unknown
    elif change == "copied_closure":
        self, original, name, via = recorder, manager.call_func_parser.__wrapped__, "call_func_parser", "reward_manager"
        @wraps(original)
        def unknown(*args, **kwargs):
            assert self and name and via
            return original(*args, **kwargs)
        manager.call_func_parser = recorder.observers["call_func_parser"] = unknown
    elif change == "wrong_receiver":
        manager.call_func_parser.__wrapped__ = type(manager)().call_func_parser
    elif change == "wrong_descriptor":
        type(manager).call_func_parser = lambda self: True
    elif change == "wrong_sha":
        binding["execution_lock"]["source_files"][0]["sha256"] = "0" * 64
    root = tmp_path / "other" if change == "outside_root" else tmp_path
    root.mkdir(exist_ok=True)
    saved = {name: getattr(manager, name) for name in recorder.observers}
    called = []
    with pytest.raises(ID24RuntimeError, match="unknown_reward_wrapper|native_method_not_locked"):
        _bind_native_lift_baseline(env, dict(runtime=dict(task_source=dict(sha256="1" * 64))),
            binding, SimpleNamespace(bind_native_lift_baseline=lambda *a, **k: called.append(True)),
            native_root=root, clock_getter=lambda: {})
    assert called == []
    assert all(getattr(manager, name) is observer for name, observer in saved.items())


def test_conveyor_lift_callback_keeps_three_live_counters_distinct():
    env = SimpleNamespace(take_action_cnt=[0])
    physical = dict(wrapper_physics_step_counter=1182, physics_time_step_index=1184,
                    physics_time_seconds=4.736)
    state = dict(recording_started=False)
    calls = []
    def owner_physics_clock(actual_env):
        assert actual_env is env
        calls.append(True)
        return dict(physical)
    callback = lambda: _native_lift_clock(env, state, physics_clock=owner_physics_clock)
    before = _owner_clock_contract(callback)
    assert before == dict(physical, recorded_control_tick=0, recording_started=False)
    assert _owner_clock_contract(callback) == before
    physical.update(wrapper_physics_step_counter=1192, physics_time_step_index=1194,
                    physics_time_seconds=4.776)
    env.take_action_cnt[0] = 1
    state["recording_started"] = True
    assert _owner_clock_contract(callback) == dict(physical, recorded_control_tick=1,
                                                  recording_started=True)
    assert len(calls) == 3


@pytest.mark.parametrize("key", ["wrapper_physics_step_counter", "physics_time_step_index", "recorded_control_tick"])
@pytest.mark.parametrize("value", [None, True, -1, 1.5])
def test_conveyor_lift_callback_rejects_invalid_counters(key, value):
    physical = dict(wrapper_physics_step_counter=10, physics_time_step_index=12,
                    physics_time_seconds=.048)
    env = SimpleNamespace(take_action_cnt=[0])
    if key == "recorded_control_tick":
        env.take_action_cnt[0] = value
    elif value is None:
        del physical[key]
    else:
        physical[key] = value
    with pytest.raises(ID24RuntimeError, match="clock_invalid:" + key):
        _native_lift_clock(env, dict(recording_started=False), physics_clock=lambda env: physical)


@pytest.mark.parametrize("value", [None, True, -1., float("nan"), float("inf")])
def test_conveyor_lift_callback_rejects_invalid_physics_time(value):
    physical = dict(wrapper_physics_step_counter=10, physics_time_step_index=12,
                    physics_time_seconds=value)
    with pytest.raises(ID24RuntimeError, match="clock_invalid:physics_time_seconds"):
        _native_lift_clock(SimpleNamespace(take_action_cnt=[0]), dict(recording_started=False),
                           physics_clock=lambda env: physical)


@pytest.mark.parametrize("counts", [None, [], [0, 0]])
def test_conveyor_lift_callback_requires_single_actual_control_counter(counts):
    with pytest.raises(ID24RuntimeError, match="control_counter_unavailable"):
        _native_lift_clock(SimpleNamespace(take_action_cnt=counts), dict(recording_started=False),
                           physics_clock=lambda env: {})


@pytest.mark.parametrize("state", [{}, {"recording_started": 0}, {"recording_started": "false"}])
def test_conveyor_lift_callback_requires_actual_boolean_recording_state(state):
    with pytest.raises(ID24RuntimeError, match="clock_invalid:recording_started"):
        _native_lift_clock(SimpleNamespace(take_action_cnt=[0]), state,
            physics_clock=lambda env: dict(wrapper_physics_step_counter=10,
                physics_time_step_index=12, physics_time_seconds=.048))


def test_conveyor_reset_bridge_uses_owner_clock_and_only_one_physical_reset(tmp_path, monkeypatch):
    from agentbench.runtime import id24_conveyor as module
    calls, receipts, callbacks = [], [], []
    def owner_clock(env):
        calls.append("physics_clock")
        return dict(wrapper_physics_step_counter=env.sim._sim_step_counter,
                    physics_time_step_index=env.sim.sim.current_time_step_index,
                    physics_time_seconds=env.sim.sim.current_time)
    def baseline(env, *, source_root, expected_task_sha256, clock_getter):
        assert source_root == tmp_path and expected_task_sha256 == "1" * 64
        calls.append("baseline")
        first = _owner_clock_contract(clock_getter)
        assert first == _owner_clock_contract(clock_getter)
        assert first["recorded_control_tick"] == 0 and not first["recording_started"]
        callbacks.append(clock_getter)
        return dict(baseline_clock=first, measurement_valid=True)
    capture = SimpleNamespace(_physics_clock=owner_clock,
        _restore_before_recording=lambda env, layout, r, **kw: calls.append(("restore", kw)) or {},
        _wait_for_conveyor_materials=lambda env, r, out: calls.append("materials") or {})
    phase = SimpleNamespace(canonical_native_initialization=
        lambda r, env, out, contacts, binding: calls.append("canonical") or {})
    modules = dict(match_conveyor_capture=capture, match_visible_task_phase=phase,
                   match_conveyor_reward=SimpleNamespace(bind_native_lift_baseline=baseline))
    monkeypatch.setattr(module, "_owned", lambda binding, receipt, name: modules[name])
    monkeypatch.setattr(module, "conveyor_launch_description", lambda record, binding:
        dict(native_root=str(tmp_path), source_layout={}))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    env = SimpleNamespace(dt=.004, take_action_cnt=[0],
        sim=SimpleNamespace(_sim_step_counter=1182,
                            sim=SimpleNamespace(current_time_step_index=1184, current_time=4.736)),
        reset=lambda **kw: calls.append("reset") or "reset-result")
    _, binding, _ = _native_manager_with_observers(tmp_path, env)
    env.reward_manager.init_state = lambda: calls.append("init_state")
    state = dict(reset_count=0, recording_started=False,
        contacts=SimpleNamespace(bind_after_reset=lambda env: calls.append("contacts") or {}),
        repairs=[dict(source_bytes_unchanged=True, add_child_collision=False,
                      source_child_structure_verified=True)])
    install_conveyor_reset_bridge(env, dict(runtime=dict(task_source=dict(sha256="1" * 64))),
                                  binding, {}, state, tmp_path / "capture", receipts.append)
    assert env.reset(seed=[1]) == "reset-result"
    assert calls == ["reset", "contacts", ("restore", {}), "materials",
                     ("restore", {"restore_scene": False}), "canonical", "init_state",
                     "physics_clock", "baseline", "physics_clock", "physics_clock", "physics_clock"]
    assert state["reset_count"] == 1 and state["recording_started"] is True
    env.take_action_cnt[0] = 2
    env.sim.sim.current_time_step_index += 20
    assert _owner_clock_contract(callbacks[0])["recorded_control_tick"] == 2
    assert _owner_clock_contract(callbacks[0])["physics_time_step_index"] == 1204
    assert receipts[-1]["baseline"]["baseline_clock"]["physics_time_step_index"] == 1184
    with pytest.raises(ID24RuntimeError, match="cannot_repeat"):
        env.reset(seed=[1])


@pytest.mark.parametrize("event_type", ["native_preinit", "native_reset"])
def test_conveyor_native_receipt_arrays_are_preserved_in_sealed_journal(tmp_path, event_type):
    from agentbench.storage import Journal
    journal = Journal(tmp_path / "events.ndjson")
    sink = _json_receipt_sink(lambda row: journal.append(event_type, **row))
    velocity = np.array([.125, -.25, 0.], dtype=np.float32)
    event = dict(kind="restore", evidence=dict(
        objects=[dict(label="target0", linear_velocity_after_restore=velocity)],
        nested=(np.array([[1, 2], [3, 4]], dtype=np.int32),),
        passed=np.bool_(True), physics_steps=np.int64(0), error_m=np.float64(.125)))
    sink(event)
    rows = Journal.verify(tmp_path / "events.ndjson")
    assert len(rows) == 1 and rows[0]["event"] == event_type
    data = rows[0]["metadata"]["evidence"]
    assert data == dict(objects=[dict(label="target0", linear_velocity_after_restore=[.125, -.25, 0.])],
                        nested=[[[1, 2], [3, 4]]], passed=True, physics_steps=0, error_m=.125)
    assert event["evidence"]["objects"][0]["linear_velocity_after_restore"] is velocity
    assert np.array_equal(velocity, [.125, -.25, 0.])


@pytest.mark.parametrize("value", [float("nan"), np.array([float("inf")]), object(), lambda: None])
def test_conveyor_receipt_invalid_signal_never_reaches_journal(value):
    emitted = []
    sink = _json_receipt_sink(emitted.append)
    with pytest.raises((RuntimeError, ID24RuntimeError), match="nonfinite|unsupported.*signal"):
        sink({"kind": "restore", "evidence": {"nested": [value]}})
    assert emitted == []


def test_conveyor_receipt_tensor_conversion_reads_detached_cpu_values():
    calls, emitted = [], []
    class Tensor:
        __module__ = "torch"
        def detach(self): calls.append("detach"); return self
        def cpu(self): calls.append("cpu"); return self
        def numpy(self): calls.append("numpy"); return np.array([.25, .5], dtype=np.float32)
    tensor = Tensor()
    _json_receipt_sink(emitted.append)({"kind": "restore", "evidence": {"velocity": tensor}})
    assert calls == ["detach", "cpu", "numpy"]
    assert emitted == [{"kind": "restore", "evidence": {"velocity": [.25, .5]}}]


def conveyor_case(tmp_path):
    def write(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
        return dict(path=str(path), sha256=file_sha(path), role="initialization")
    task = "match_and_pick_from_conveyor"
    native = tmp_path / "native"
    source = write(native / "task/RoboDojo/tasks" / (task + ".py"), "# original native task")
    layout = write(tmp_path / "source_scene/layout.json", {"Rigid": []})
    scene = write(tmp_path / "source_scene/scene_manifest.json", {"task_name": task})
    view = write(tmp_path / "case/view.json", dict(layout=layout, scene_manifest=scene, scene_seed=12))
    files = [view, write(tmp_path / "case/runtime_resolved_config.json", {}),
             write(tmp_path / "case/episode_manifest.json", {})]
    files.extend(write(tmp_path / "case" / name, {}) for name in (
        "delivery_case.json", "runtime_nonusd_inputs.json", "runtime_asset_bindings.json"))
    record = dict(task_name=task, case_id="unibench-id24-v1/" + task + "/ID1",
                  payload_directory=str(tmp_path / "case"), scene_seed=12, files=files,
                  runtime=dict(task_source=source, execution_lock=dict(
                      schema="agentbench.id24.execution-lock.v1", task_name=task,
                      native_root=str(native), pipeline_root=str(tmp_path / "pipeline"),
                      source_files=[source], simulator_python=write(tmp_path / "python", "interpreter"))))
    return record, resolve_runtime(record), layout, scene, view


def test_conveyor_view_freezes_transitive_inputs_outside_python_source_lock(tmp_path, monkeypatch):
    from agentbench.runtime import id24_conveyor
    record, binding, layout, scene, view = conveyor_case(tmp_path)
    monkeypatch.setattr(id24_conveyor, "model_instruction", lambda r: {"text": "Pick matching object."})
    assert layout["path"] not in [r["path"] for r in binding["execution_lock"]["source_files"]]
    receipt = verify_runtime_sources(binding)
    assert receipt["verified_conveyor_view_dependencies"] == 2
    deps = receipt["conveyor_view_dependencies"]
    assert [(x["path"], x["sha256"]) for x in deps] == [(x["path"], x["sha256"]) for x in (layout, scene)]
    assert all(x["source_view"]["path"] == view["path"] and
               x["source_view"]["sha256"] == view["sha256"] for x in deps)
    spec = conveyor_launch_description(record, binding)
    assert spec["source_layout"] == {"Rigid": []}
    assert spec["scene_manifest"]["task_name"] == record["task_name"]


@pytest.mark.parametrize("target", ["layout", "scene_manifest"])
def test_conveyor_changed_transitive_input_rejected_before_admission_and_at_launch(tmp_path, monkeypatch, target):
    from agentbench.runtime import id24_conveyor
    record, binding, layout, scene, _ = conveyor_case(tmp_path)
    monkeypatch.setattr(id24_conveyor, "model_instruction", lambda r: {"text": "Pick matching object."})
    selected = layout if target == "layout" else scene
    Path(selected["path"]).write_text('{"changed":true}')
    with pytest.raises(ID24RuntimeError, match="runtime_bound_file_changed"):
        verify_runtime_sources(binding)
    with pytest.raises(ID24RuntimeError, match="conveyor_bound_input_changed"):
        conveyor_launch_description(record, binding)


def test_conveyor_parent_view_must_match_frozen_hash_before_child_refs_are_used(tmp_path):
    _, binding, _, _, view = conveyor_case(tmp_path)
    Path(view["path"]).write_text('{"layout":{"path":"/unbound/layout.json"}}')
    with pytest.raises(ID24RuntimeError, match="view_bound_input_changed"):
        conveyor_view_dependencies(binding)


@pytest.mark.parametrize("field,value", [("path", "relative/layout.json"),
                                          ("path", "/source/action_trace.json"),
                                          ("sha256", "not-a-hash")])
def test_conveyor_transitive_reference_contract_is_exact(tmp_path, field, value):
    record, _, _, _, view = conveyor_case(tmp_path)
    path = Path(view["path"])
    document = json.loads(path.read_text())
    document["layout"][field] = value
    path.write_text(json.dumps(document))
    record["files"][0]["sha256"] = file_sha(path)
    with pytest.raises(ID24RuntimeError, match="dependency_reference_invalid|file_sha256_required"):
        conveyor_view_dependencies(resolve_runtime(record))


def test_conveyor_no_unbounded_recursive_or_unrelated_task_following(tmp_path):
    record, _, _, _, view = conveyor_case(tmp_path)
    path = Path(view["path"])
    document = json.loads(path.read_text())
    document["future_trajectory"] = {"path": "/must-not-be-opened/action.hdf5", "sha256": "1" * 64}
    path.write_text(json.dumps(document))
    record["files"][0]["sha256"] = file_sha(path)
    assert len(conveyor_view_dependencies(resolve_runtime(record))) == 2
    assert conveyor_view_dependencies({"task_name": "fold_clothes", "input_files": []}) == []


def test_conveyor_input_is_not_a_recorded_success_or_future_state(tmp_path):
    path = tmp_path / "view.json"
    path.write_text('{"layout":{"path":"layout.json"}}')
    record = dict(files=[dict(path=str(path), sha256=file_sha(path))])
    assert _input(record, "view.json") == {"layout": {"path": "layout.json"}}
    path.write_text('{}')
    with pytest.raises(ID24RuntimeError, match="changed"):
        _input(record, "view.json")
    with pytest.raises(ID24RuntimeError, match="not_unique"):
        _input(record, "trajectory.hdf5")


def test_conveyor_initialization_hold_cannot_select_objects_or_continue_as_policy(monkeypatch):
    manager = SimpleNamespace(
        get_robot_by_arm_name=lambda arm: SimpleNamespace(gripper_name=arm + "_gripper"),
        get_joint=lambda robot, ids: [np.arange(6)],
        get_end_effector_real_val=lambda robot, ids: [np.array([.01, .01])],
        process_name=lambda name: name,
    )
    commands, ticks, renders = [], [], []
    env = SimpleNamespace(robot_manager=manager, step=lambda x: commands.append(x),
                          sim_step=lambda **k: ticks.append(k), render=lambda: renders.append(True))
    monkeypatch.setitem(sys.modules, "env.robot_manager.control_manager", SimpleNamespace(MetaControl=lambda c: copy.deepcopy(c)))
    monkeypatch.setitem(sys.modules, "env.environment.task_env", SimpleNamespace(
        TaskEnv=SimpleNamespace(step=lambda env, meta_control_list: commands.append(meta_control_list))))
    hold = _InitializationHold(env)
    with pytest.raises(ID24RuntimeError, match="cannot_execute_policy"):
        hold._step("grasp_target")
    for _ in range(300):
        hold._step("native_reset_stabilization_before_Task_frame_zero")
    assert len(ticks) == 300 and len(renders) == 60
    assert all(c == commands[0] for c in commands)
    assert len(commands[0][0]) == 4
    with pytest.raises(ID24RuntimeError, match="cannot_execute_policy"):
        hold._step("native_reset_stabilization_before_Task_frame_zero")
    assert len(ticks) == 300


def test_conveyor_live_velocity_cannot_be_invented():
    obj = SimpleNamespace(get_linear_velocity=lambda: np.array([.1, .2, .3]))
    lm = SimpleNamespace(get_instance_name=lambda *a: "x", get_scene_object=lambda *a: obj,
                         get_instance_pose=lambda **k: (np.zeros(3), np.array([1, 0, 0, 0])))
    env = SimpleNamespace(scene_manager=SimpleNamespace(layout_manager=lm))
    with pytest.raises(AttributeError):
        _object_state(env, "target0")


def test_conveyor_refuses_wrong_task_before_any_input_read():
    with pytest.raises(ID24RuntimeError, match="identity"):
        conveyor_launch_description(dict(task_name="old_image_conveyor", case_id="a"), dict(case_id="a"))
