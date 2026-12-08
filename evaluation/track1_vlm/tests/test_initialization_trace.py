"""Initialization-only tracing must preserve native behavior and scope lifetime."""

import inspect
import json
from types import SimpleNamespace
import pytest
from agentbench.runtime.initialization_trace import ScopedInitializationTrace


@pytest.fixture
def timer(monkeypatch):
    calls = []
    monkeypatch.setattr(
        "agentbench.runtime.initialization_trace.faulthandler.dump_traceback_later",
        lambda interval, **kwargs: calls.append(("arm", interval, kwargs)),
    )
    monkeypatch.setattr(
        "agentbench.runtime.initialization_trace.faulthandler.cancel_dump_traceback_later",
        lambda: calls.append(("cancel",)),
    )
    return calls


def trace(tmp_path, **kwargs):
    return ScopedInitializationTrace(
        tmp_path / "private/events.ndjson", tmp_path / "private/stacks.log", **kwargs
    )


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_timer_is_scoped_repeat_and_separate_file(tmp_path, timer):
    t = trace(tmp_path)
    with t:
        assert t.active and timer[0][0:2] == ("arm", 120)
        assert timer[0][2]["repeat"] is True and timer[0][2]["exit"] is False
        handle = timer[0][2]["file"]
        assert handle.name == str(t.stack_path) and not handle.closed
        with t.stage("env_create"):
            pass
    assert timer[-1] == ("cancel",) and handle.closed and not t.active
    assert [r["event"] for r in rows(t.ndjson_path)] == [
        "scope.enter",
        "enter",
        "exit",
        "scope.exit",
    ]


def test_arguments_return_identity_signature_and_nested_records_preserved(
    tmp_path, timer
):
    class Scene:
        def reload_scene(self):
            self.count += 1

        def __init__(self):
            self.count = 0

    class Env:
        def __init__(self):
            self.scene_manager = Scene()
            self.calls = []
            self.result = object()

        def reset(self, seed=None, *, options=None):
            self.calls.append((seed, options))
            self.scene_manager.reload_scene()
            return self.result

    env = Env()
    original = env.reset
    signature = inspect.signature(original)
    t = trace(tmp_path)
    with t:
        t.install_native(env)
        t.install_native(env)
        assert inspect.signature(env.reset) == signature
        assert env.reset([104], options={"initial": True}) is env.result
    assert env.calls == [([104], {"initial": True})] and env.scene_manager.count == 1
    assert "reset" not in vars(env) and env.reset.__func__ is original.__func__
    method = [r for r in rows(t.ndjson_path) if r["event"] in ("enter", "exit")]
    assert [(r["event"], r["label"], r["depth"]) for r in method] == [
        ("enter", "env.reset", 0),
        ("enter", "scene_manager.reload_scene", 1),
        ("exit", "scene_manager.reload_scene", 1),
        ("exit", "env.reset", 0),
    ]
    # Normal later control is untraced and no timer remains armed.
    env.reset([105])
    assert env.scene_manager.count == 2
    assert len([r for r in rows(t.ndjson_path) if r["event"] == "enter"]) == 2


def test_error_does_not_get_replaced_by_cancel_failure_and_methods_restored(
    tmp_path, timer, monkeypatch
):
    failure = RuntimeError("native failure")

    class Native:
        def reset(self):
            raise failure

    native = Native()
    original = native.reset
    t = trace(tmp_path)

    def broken_cancel():
        raise OSError("diagnostic cleanup only")

    monkeypatch.setattr(
        "agentbench.runtime.initialization_trace.faulthandler.cancel_dump_traceback_later",
        broken_cancel,
    )
    with pytest.raises(RuntimeError) as got:
        with t:
            t.wrap_method(native, "reset")
            native.reset()
    assert got.value is failure
    assert native.reset.__func__ is original.__func__ and "reset" not in vars(native)
    assert not t.active and t._events is None and t._stacks is None
    assert "OSError" in t.diagnostic_errors
    assert [r["event"] for r in rows(t.ndjson_path)].count("error") == 1


def test_existing_instance_override_restored_and_no_extra_native_calls(tmp_path, timer):
    calls = []
    native = SimpleNamespace(reset=lambda *a, **k: calls.append((a, k)))
    original = native.reset
    t = trace(tmp_path)
    with t:
        t.wrap_method(native, "reset")
        native.reset(7, x=3)
    assert native.reset is original and calls == [((7,), {"x": 3})]


def test_timer_start_failure_closes_files_and_releases_scope(
    tmp_path, timer, monkeypatch
):
    def broken(*a, **k):
        raise ValueError("timer failure")

    monkeypatch.setattr(
        "agentbench.runtime.initialization_trace.faulthandler.dump_traceback_later",
        broken,
    )
    t = trace(tmp_path)
    with pytest.raises(ValueError, match="timer failure"):
        with t:
            pytest.fail("initializer must not run without trace setup")
    assert not t.active and not t._owns_timer_lock and t._events is None
    monkeypatch.setattr(
        "agentbench.runtime.initialization_trace.faulthandler.dump_traceback_later",
        lambda *a, **k: None,
    )
    with ScopedInitializationTrace(
        tmp_path / "other/events", tmp_path / "other/stacks"
    ):
        pass


def test_overlap_cannot_replace_process_timer_or_cancel_outer_scope(tmp_path, timer):
    one = trace(tmp_path)
    two = ScopedInitializationTrace(tmp_path / "two/events", tmp_path / "two/stacks")
    with one:
        with pytest.raises(RuntimeError, match="owns the process timer"):
            with two:
                pass
        assert one.active and len(timer) == 1
    assert timer[-1] == ("cancel",)


def test_diagnostic_write_failure_does_not_change_native_result(tmp_path, timer):
    class Native:
        def reset(self):
            self.calls += 1
            return "same-result"

        def __init__(self):
            self.calls = 0

    native = Native()
    t = trace(tmp_path)
    with t:
        t.wrap_method(native, "reset")
        t._events.close()
        assert native.reset() == "same-result"
    assert native.calls == 1 and not t.active
    assert "ValueError" in t.diagnostic_errors


def test_private_files_are_exclusive_and_constructor_parameters_explicit(
    tmp_path, timer
):
    t = trace(tmp_path)
    with t:
        pass
    with pytest.raises(FileExistsError):
        with trace(tmp_path):
            pass
    for bad in [0, -1, float("nan"), True]:
        with pytest.raises(ValueError):
            trace(tmp_path, interval_seconds=bad)
    with pytest.raises(ValueError):
        ScopedInitializationTrace(tmp_path / "same", tmp_path / "same")
    with pytest.raises(RuntimeError, match="active trace"):
        t.wrap_method(SimpleNamespace(reset=lambda: None), "reset")
