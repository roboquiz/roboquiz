"""Read actual SDK clocks/settings without a scene-owner helper or GPU."""

import sys
from types import ModuleType, SimpleNamespace

import pytest

from agentbench.runtime.initial_visual_capture import (
    ZERO_DELAY_SETTINGS,
    _render_state,
    _sdk_render_state,
)
from agentbench.runtime.server import configure_id24_render_sync


def sdk(monkeypatch, settings=None, clock=(8, 2)):
    actual = {**ZERO_DELAY_SETTINGS, "/rtx/rendermode": "PathTracing"}
    if settings is not None:
        actual.update(settings)
    calls = []

    def read(key):
        calls.append(key)
        return actual.get(key)

    def node(path):
        assert path == "/Render/PostProcess/SDGPipeline/PostProcessDispatcher"
        return SimpleNamespace(get_attribute=lambda name: SimpleNamespace(
            get=lambda: clock[0 if name.endswith("Numerator") else 1]))

    carb = ModuleType("carb")
    carb.settings = ModuleType("carb.settings")
    carb.settings.get_settings = lambda: SimpleNamespace(get=read)
    omni, graph, core = (ModuleType(name) for name in ("omni", "omni.graph", "omni.graph.core"))
    omni.graph, graph.core = graph, core
    core.get_node_by_path = node
    for name, module in {"carb": carb, "carb.settings": carb.settings,
                         "omni": omni, "omni.graph": graph, "omni.graph.core": core}.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setitem(sys.modules, "env.camera_manager.capture.render_sync", None)
    return actual, calls


def test_missing_owner_helper_uses_real_sdk_state_without_changing_it(monkeypatch):
    actual, calls = sdk(monkeypatch)
    result = _render_state()
    assert result == {
        "source": "direct_kit_readback", "zero_delay_settings": ZERO_DELAY_SETTINGS,
        "dispatcher_time": 4.0, "dispatcher_rational_time": [8, 2],
        "zero_delay_active": True, "renderer_mode": "PathTracing",
    }
    assert actual == {**ZERO_DELAY_SETTINGS, "/rtx/rendermode": "PathTracing"}
    assert set(calls) == set(actual)


@pytest.mark.parametrize("key,value", [(key, value) for key in ZERO_DELAY_SETTINGS
    for value in (None, False, "false")] + [("/app/updateOrder/checkForHydraRenderComplete", 999)])
def test_missing_or_disabled_zero_delay_never_claims_synchronization(monkeypatch, key, value):
    sdk(monkeypatch, {key: value})
    result = _sdk_render_state()
    assert result["zero_delay_active"] is False
    assert result["dispatcher_time"] == 4.0
    assert result["renderer_mode"] == "PathTracing"


@pytest.mark.parametrize("clock", [(0, 0), (2, -1), (float("nan"), 2),
                                   (float("inf"), 2), (True, 1), (1, None)])
def test_invalid_real_dispatcher_clock_stays_unknown(monkeypatch, clock):
    sdk(monkeypatch, clock=clock)
    result = _sdk_render_state()
    assert result["dispatcher_time"] is None
    assert "dispatcher_rational_time" not in result
    assert result["zero_delay_active"] is True


def test_sdk_setting_strings_are_parsed_without_treating_false_as_true(monkeypatch):
    sdk(monkeypatch, {"/app/updateOrder/checkForHydraRenderComplete": "1000",
                      "/app/renderer/waitIdle": "true", "/app/hydraEngine/waitIdle": "1"})
    assert _sdk_render_state()["zero_delay_active"] is True


def test_launch_flags_are_id24_only_and_idempotent():
    args = SimpleNamespace(kit_args="--/another/setting=123")
    assert configure_id24_render_sync(args, {"source": "robodojo_eval"}) is None
    assert args.kit_args == "--/another/setting=123"
    receipt = configure_id24_render_sync(args, {"source": "unibench_id24"})
    assert receipt["runtime_readback_required"] is True
    assert receipt["additional_physics_steps"] == receipt["additional_render_calls"] == 0
    configured = args.kit_args
    configure_id24_render_sync(args, {"source": "unibench_id24"})
    assert args.kit_args == configured
    assert all(args.kit_args.count("--" + key + "=") == 1 for key in ZERO_DELAY_SETTINGS)


@pytest.mark.parametrize("argument", ["--/app/renderer/waitIdle=false", "--/app/renderer/waitIdle false",
    "--/app/updateOrder/checkForHydraRenderComplete=999",
    "--/app/hydraEngine/waitIdle=true --/app/hydraEngine/waitIdle=true"])
def test_conflicting_flags_fail_before_app_start_instead_of_silent_override(argument):
    args = SimpleNamespace(kit_args=argument)
    with pytest.raises(ValueError, match="conflicting render"):
        configure_id24_render_sync(args, {"source": "unibench_id24"})
    assert args.kit_args == argument
