"""No simulator, no API: harness variants load only when approved and hook in as documented."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from agentbench.e2rua import variant as va

PLUGIN = '''
from agentbench.e2rua import sdk


class Plugin:
    def prompt(self, base_prompt, ctx):
        return base_prompt + "\\n# extra"

    def tools(self, ctx):
        return [dict(name="look", description="d", parameters=dict(type="object", properties={}),
                     handler=self.look)]

    def look(self, ctx):
        path = sdk.save_image(ctx.image("cam_high"), ctx.scratch / "x.png")
        return dict(images=[dict(path=path, camera="x")])

    def after_tool(self, ctx, name, arguments, result):
        result["seen_by_plugin"] = name
        return result
'''


def approve(directory, source=PLUGIN):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "plugin.py").write_text(source)
    digest = va.file_sha(directory / "plugin.py")
    (directory / "variant.json").write_text(json.dumps(dict(
        schema=va.SCHEMA, name="t", round=2, parent="r1", plugin="plugin.py", plugin_sha256=digest,
        guard=dict(passed=True, plugin_sha256=digest), approval=dict(by="t", mode="test", plugin_sha256=digest))))
    return directory


def test_static_guard_blocks_truth_processes_and_files():
    bad = {
        "self.rollout._rpc('state')": "simulator",
        "import subprocess": "process",
        "open('/x')": "file access",
        "p = 'attempt/private/initial_truth.json'": "private",
        "q = '../result.json'": "record",
        "eval('1')": "dynamic",
    }
    for code, what in bad.items():
        assert va.static_guard(code), what
    assert va.static_guard(PLUGIN) == []
    assert va.static_guard("text = 'never use private truth or an oracle'\nimport re\nre.compile('a')") == []


def test_load_variant_requires_matching_sha_and_approval(tmp_path):
    loaded = va.load_variant(approve(tmp_path / "v"))
    assert loaded["round"] == 2 and loaded["plugin_sha256"] == va.file_sha(tmp_path / "v/plugin.py")
    (tmp_path / "v/plugin.py").write_text(PLUGIN + "\n# changed\n")
    with pytest.raises(va.VariantError, match="sha"):
        va.load_variant(tmp_path / "v")
    approve(tmp_path / "w", PLUGIN + "\nimport subprocess\n")
    with pytest.raises(va.VariantError, match="guard"):
        va.load_variant(tmp_path / "w")


def test_install_and_dispatch_hooks(tmp_path, monkeypatch):
    controller = tmp_path / "controller"
    agent_dir = controller / "minimax_workspace/agent"
    (agent_dir / "scratch").mkdir(parents=True)
    obs = controller / "observations/001"
    obs.mkdir(parents=True)
    Image.new("RGB", (8, 8), (1, 2, 3)).save(obs / "cam_high.png")
    (obs / "observation.json").write_text(json.dumps(dict(images=[dict(camera="cam_high", path=str(obs / "cam_high.png"))])))
    agent = SimpleNamespace(agent=agent_dir, output=controller, audit=controller / "minimax_workspace",
                            prompt="base", specs=[dict(type="function", function=dict(name="robodojo_act"))],
                            _handlers=lambda rollout: {"robodojo_act": lambda **a: {}},
                            analysis=SimpleNamespace(path=lambda p: Path(p)), model_calls=0)

    class Images:
        image_attachment = staticmethod(lambda source: dict(type="image_url", image_url=dict(url=str(source))))
        image_reference = staticmethod(lambda attachment, source, **kw: dict(source=str(source), **kw))

    monkeypatch.setattr(va, "import_plugin", lambda path: va.import_plugin.__wrapped__(path)
                        if hasattr(va.import_plugin, "__wrapped__") else _import(path))
    directory = approve(tmp_path / "v")
    loaded = va.load_variant(directory)
    import agentbench.compat as compat

    monkeypatch.setattr(compat, "load", lambda name: SimpleNamespace(image_attachment=Images.image_attachment,
                                                                    image_reference=Images.image_reference))
    plugin, ctx = va.install(agent, loaded, "build_tower")
    assert agent.prompt == "base\n# extra" and any(s["function"]["name"] == "look" for s in agent.specs)
    rollout = SimpleNamespace(observation_path=str(obs / "observation.json"), tick=7)
    handlers = agent._handlers(rollout)
    assert set(handlers) == {"robodojo_act", "look"}

    def base_dispatch(rollout, call):
        return dict(success=True, result=handlers[call["function"]["name"]]()), [], []

    result, attachments, references = va.wrap_dispatch(
        agent, rollout, dict(id="c1", function=dict(name="look", arguments="{}")), base_dispatch)
    assert result["seen_by_plugin"] == "look" and len(attachments) == 1 and references[0]["tool"] == "look"


def _import(path):
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location("plugin_under_test_" + va.file_sha(path)[:8], path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_before_model_edits_projected_request_not_history():
    class Plugin:
        def before_model(self, ctx, messages):
            messages.append(dict(role="system", content="card"))

    history = [dict(role="system", content="base")]
    agent = SimpleNamespace(e2rua_plugin=Plugin(), e2rua_ctx=SimpleNamespace(rollout=None), messages=history)
    projected = [dict(role="system", content="base")]
    va.before_model(agent, "rollout", projected)
    assert projected[-1] == dict(role="system", content="card")
    assert history == [dict(role="system", content="base")]
    assert agent.e2rua_ctx.rollout == "rollout"


class _Log:
    def __init__(self):
        self.events = []

    def log(self, event, **data):
        self.events.append((event, data))


def test_plugin_tool_bugs_return_tool_errors_but_harness_stops_pass_through():
    ctx = _Log()

    def buggy(ctx, x):
        return dict(value=[1][x])

    call = va.guarded_handler(ctx, "buggy", buggy)
    assert call(x=0) == dict(value=1)
    error = call(x=5)
    assert "IndexError" in error["error"] and ctx.events[-1][0] == "plugin_tool_error"
    assert "TypeError" in call(y=1)["error"]  # wrong arguments from the agent

    class HarnessStop(Exception):
        pass

    def stopped(ctx):
        raise HarnessStop("turn_budget")

    with pytest.raises(HarnessStop):
        va.guarded_handler(ctx, "s", stopped)()

    def transport(ctx):
        failure = RuntimeError("simulator gone")
        failure.e2rua_passthrough = True
        raise failure

    with pytest.raises(RuntimeError, match="simulator gone"):
        va.guarded_handler(ctx, "t", transport)()


def test_failing_hooks_are_logged_and_leave_data_unchanged():
    class Plugin:
        def after_tool(self, ctx, name, arguments, result):
            raise KeyError("x")

        def before_model(self, ctx, messages):
            messages.append("half")
            raise ValueError("bad edit")

    ctx = _Log()
    ctx.rollout = None
    agent = SimpleNamespace(e2rua_plugin=Plugin(), e2rua_ctx=ctx, e2rua_plugin_tools=set())
    result, _, _ = va.wrap_dispatch(agent, "r", dict(id="c", function=dict(name="robodojo_act", arguments="{}")),
                                    lambda rollout, call: (dict(success=True, result=dict(a=1)), [], []))
    assert result == dict(success=True, result=dict(a=1))
    projected = [dict(role="system", content="base")]
    va.before_model(agent, "r", projected)
    assert projected == [dict(role="system", content="base")]
    assert [e for e, _ in ctx.events] == ["plugin_hook_error", "plugin_hook_error"]



def test_robot_commands_only_inside_agent_tool_calls_and_capped():
    events = []

    class Rollout:
        phase = "act"
        request = dict(request_id="r")

        def next_call(self):
            return dict(observation_path="o")

        def act(self, observation_path, response):
            return dict(step_id=1)

    ctx = va.PluginContext.__new__(va.PluginContext)
    ctx.rollout = Rollout()
    ctx.log = lambda event, **data: events.append(event)
    outside = ctx.act(mode="hold", arm="left", steps=1, reason="hook")
    assert outside["ok"] is False and events[-1] == "plugin_rule_violation"

    def macro(ctx, n):
        return dict(results=[ctx.act(mode="hold", arm="left", steps=1, reason="m")["ok"] for _ in range(n)])

    results = va.guarded_handler(ctx, "macro", macro)(n=va.MAX_COMMANDS_PER_TOOL_CALL + 2)["results"]
    assert results.count(True) == va.MAX_COMMANDS_PER_TOOL_CALL and results[-1] is False
    assert ctx._tool_call is None and ctx.act(mode="hold", arm="left", steps=1, reason="after")["ok"] is False


# -- widened interface (RSI v3b): packages, base-tool overrides, on_start / after_model, vetoes ----------------
PACKAGE_PLUGIN = '''
from . import helper
from .lib.deep import value


class Plugin:
    def tools(self, ctx):
        return [dict(name="robodojo_act", override=True, physical=True, description="checked act",
                     parameters=dict(type="object", properties={}), handler=self.act),
                dict(name="note", description="n", parameters=dict(type="object", properties={}),
                     handler=lambda ctx: dict(text=ctx.asset("facts.md"), h=helper.NAME, v=value()))]

    def act(self, ctx, **arguments):
        return dict(base=ctx.base_tool("robodojo_act", **arguments))

    def base_tools(self, specs, ctx):
        out = []
        for spec in specs:
            if spec["function"]["name"] == "calculate":
                continue
            spec["function"]["description"] = "re-described"
            out.append(spec)
        return out
'''


def _package(directory):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "plugin.py").write_text(PACKAGE_PLUGIN)
    (directory / "helper.py").write_text("NAME = 'helper'\n")
    (directory / "lib/deep").mkdir(parents=True)
    (directory / "lib/deep/__init__.py").write_text("def value():\n    return 7\n")
    (directory / "assets").mkdir()
    (directory / "assets/facts.md").write_text("task-type procedure notes\n")
    (directory / "plugin.failed-smoke1.py").write_text("import subprocess\n")  # saved copies are not code
    plugin_sha, package = va.file_sha(directory / "plugin.py"), va.package_sha(directory)
    (directory / "variant.json").write_text(json.dumps(dict(
        schema=va.SCHEMA, name="p", round=3, parent="r2", plugin="plugin.py", plugin_sha256=plugin_sha,
        package_sha256=package, guard=dict(passed=True, plugin_sha256=plugin_sha, package_sha256=package),
        approval=dict(by="t", mode="test", plugin_sha256=plugin_sha, package_sha256=package))))
    return directory


def test_package_is_pinned_guarded_and_imports_relatively(tmp_path):
    directory = _package(tmp_path / "pkg")
    assert set(va.package_files(directory)) == {"plugin.py", "helper.py", "lib/deep/__init__.py", "assets/facts.md"}
    loaded = va.load_variant(directory)
    assert loaded["package_sha256"] == va.package_sha(directory)
    module = va.import_plugin(loaded["plugin"])
    assert module.helper.NAME == "helper"
    (directory / "helper.py").write_text("NAME = 'changed'\n")
    with pytest.raises(va.VariantError, match="package_sha"):
        va.load_variant(directory)
    (directory / "helper.py").write_text("import socket\n")
    assert any("helper.py" in p for p in va.package_guard(directory))
    (directory / "helper.py").write_text("NAME = 'helper'\n")
    (directory / "assets/facts.md").write_text("see attempt/private/initial_truth.json\n")
    assert any("assets/facts.md" in p for p in va.package_guard(directory))


def test_override_hide_and_redescribe_base_tools(tmp_path, monkeypatch):
    directory = _package(tmp_path / "pkg2")
    loaded = va.load_variant(directory)
    controller = tmp_path / "controller"
    (controller / "minimax_workspace/agent/scratch").mkdir(parents=True)
    calls = []
    specs = [dict(type="function", function=dict(name=n, description="orig", parameters=dict(type="object", properties={})))
             for n in ("robodojo_act", "calculate", "view_image")]
    agent = SimpleNamespace(agent=controller / "minimax_workspace/agent", output=controller,
                            audit=controller / "minimax_workspace", prompt="base", specs=specs,
                            _handlers=lambda rollout: {"robodojo_act": lambda **a: calls.append(a) or dict(moved=True),
                                                       "calculate": lambda **a: {}, "view_image": lambda **a: {}},
                            analysis=SimpleNamespace(path=lambda p: Path(p)), model_calls=0)
    import agentbench.compat as compat

    monkeypatch.setattr(compat, "load", lambda name: SimpleNamespace(image_attachment=None, image_reference=None))
    plugin, ctx = va.install(agent, loaded, "build_tower")
    exposed = {s["function"]["name"]: s["function"]["description"] for s in agent.specs}
    assert exposed == {"view_image": "re-described", "robodojo_act": "checked act", "note": "n"}
    handlers = agent._handlers(SimpleNamespace(observation_path=None))
    assert handlers["robodojo_act"](mode="hold", arm="left") == dict(base=dict(moved=True)) and len(calls) == 1
    assert handlers["note"]()["v"] == 7 and handlers["note"]()["text"].startswith("task-type")
    # outside an agent tool call the original physical tool is refused
    assert ctx.base_tool("robodojo_act", mode="hold")["ok"] is False and len(calls) == 1
    assert "robodojo_act" in agent.e2rua_physical_tools


def test_after_model_can_veto_but_never_add_or_rewrite_physical_calls():
    act = dict(id="a1", type="function", function=dict(name="robodojo_act", arguments='{"mode":"hold"}'))
    reply = dict(role="assistant", content="go", tool_calls=[act])

    class Veto:
        def after_model(self, ctx, message):
            ctx.veto("a1", "the target is outside the workspace; re-check the image")
            message["content"] = "go (checked)"

    class Rewrite:
        def after_model(self, ctx, message):
            message["tool_calls"][0]["function"]["arguments"] = '{"mode":"reach"}'
            return message

    class Add:
        def after_model(self, ctx, message):
            message["tool_calls"].append(dict(id="new", type="function", function=dict(name="robodojo_act", arguments="{}")))

    def agent_with(plugin):
        ctx = _Log()
        ctx._vetoes, ctx.rollout = {}, None
        ctx.veto = lambda call_id, feedback: ctx._vetoes.__setitem__(call_id, feedback)
        return SimpleNamespace(e2rua_plugin=plugin, e2rua_ctx=ctx, e2rua_plugin_tools=set(),
                               e2rua_physical_tools={"robodojo_act"})

    agent = agent_with(Veto())
    out = va.after_model(agent, "r", json.loads(json.dumps(reply)))
    assert out["content"] == "go (checked)" and set(agent.e2rua_ctx._vetoes) == {"a1"}
    executed = []
    result, _, _ = va.wrap_dispatch(agent, "r", act, lambda rollout, call: executed.append(call) or (dict(success=True), [], []))
    assert executed == [] and result["success"] is False and "re-check" in result["result"]["feedback"]
    for plugin in (Rewrite(), Add()):
        agent = agent_with(plugin)
        out = va.after_model(agent, "r", json.loads(json.dumps(reply)))
        assert out == reply and agent.e2rua_ctx.events[-1][0] == "plugin_rule_violation"


def test_on_start_runs_once_and_cannot_move_the_robot():
    seen = []

    class Plugin:
        def on_start(self, ctx):
            seen.append(ctx.act(mode="hold", arm="left", steps=1, reason="start")["ok"])

    ctx = va.PluginContext.__new__(va.PluginContext)
    events = []
    ctx.log = lambda event, **data: events.append(event)
    ctx.rollout = None
    agent = SimpleNamespace(e2rua_plugin=Plugin(), e2rua_ctx=ctx)
    va.on_start(agent, "r")
    va.on_start(agent, "r")
    assert seen == [False] and events == ["plugin_rule_violation"]
