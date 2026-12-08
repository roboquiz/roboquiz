"""Offline check of a harness variant: no simulator, no model, one recorded public observation.

Runs the static guard, imports plugin.py, applies its prompt edit to the real base
prompt, validates its tool schemas, executes every tool's ``examples`` against a
copy of a recorded observation (physical commands are recorded, not executed), and
calls ``after_tool`` / ``before_model`` once. Returns a JSON-able report.

Usage: python -m agentbench.e2rua.variant_check PLUGIN.py OBSERVATION_DIR BASE_PROMPT.md BASE_TOOLS.json WORK_DIR TASK
"""

from __future__ import annotations

import copy
import json
import shutil
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

from .variant import (PHYSICAL_BASE_TOOLS, PluginContext, VariantError, after_model, import_plugin,
                      package_guard, static_guard)


class OfflineRollout:
    phase = "act"

    def __init__(self, observation_json: Path):
        self.observation_path = str(observation_json)
        self.packet = json.loads(observation_json.read_text())
        self.request = dict(request_id=self.packet.get("request_id") or "offline")
        self.tick = self.packet.get("step_id")
        self.commands = []

    def next_call(self):
        return dict(tool="robodojo_act", observation_path=self.observation_path,
                    response="Choose one arm and reach, fine, gripper, or hold from current observations")

    def act(self, observation_path, response):
        for key in ("request_id", "reason", "mode", "arm", "steps"):
            if key not in response:
                raise ValueError(f"robodojo_act response lacks {key}")
        if response["mode"] in ("reach", "fine") and "position" not in response:
            raise ValueError("reach/fine need position")
        self.commands.append(copy.deepcopy(response))
        return dict(self.packet, offline_no_physics=True)

    def check_reachability(self, arm, position, quaternion_wxyz=None):
        return dict(offline=True, reachable=None, arm=arm, position=position)


def _copy_observation(source: Path, controller: Path) -> Path:
    target = controller / "observations" / source.name
    shutil.copytree(source, target)
    packet = json.loads((target / "observation.json").read_text())
    for item in packet.get("images", []):
        item["path"] = str(target / Path(item["path"]).name)
    packet["observation_path"] = str(target / "observation.json")
    (target / "observation.json").write_text(json.dumps(packet))
    return target / "observation.json"


def check(plugin_path, observation_dir, base_prompt_path, base_tools_path, work_dir, task) -> dict:
    from ..compat import load

    report = dict(plugin=str(plugin_path), ok=False, problems=[], tools=[], examples=[])
    report["guard"] = package_guard(Path(plugin_path).parent)
    if report["guard"]:
        report["problems"].append("static guard failed")
        return report
    work = Path(work_dir)
    if work.exists():
        shutil.rmtree(work)
    controller = work / "controller"
    agent_dir = controller / "minimax_workspace" / "agent"
    (agent_dir / "scratch").mkdir(parents=True)
    (agent_dir / "NOTES.md").write_text("# Episode notes\n")
    observation_json = _copy_observation(Path(observation_dir), controller)
    workspace = load("hybrid_rollout.robodojo.kimi_workspace")
    agent = SimpleNamespace(
        agent=agent_dir, output=controller, audit=controller / "minimax_workspace",
        prompt=Path(base_prompt_path).read_text(), specs=json.loads(Path(base_tools_path).read_text()),
        model_calls=0, budgets=SimpleNamespace(max_model_turns=200, max_wall_seconds=14400),
        token_usage=dict(prompt_tokens=0, completion_tokens=0, total_tokens=0),
        analysis=workspace.ScopedWorkspace(controller, agent_dir, probe=False),
        messages=[dict(role="system", content="")], client=None,
    )
    agent._check_budgets = lambda: None
    base_calls = []

    def _base(name):
        def handler(**arguments):
            if name == "robodojo_act":  # base schema: {"observation_path", "response": {mode, arm, ...}}
                response = arguments.get("response") if isinstance(arguments.get("response"), dict) else arguments
                return rollout.act(observation_path=rollout.observation_path,
                                   response=dict(response, request_id=rollout.request["request_id"]))
            base_calls.append(dict(tool=name, arguments=arguments))
            return dict(offline=True, tool=name)
        return handler

    agent._handlers = lambda rollout: {s["function"]["name"]: _base(s["function"]["name"]) for s in agent.specs}
    rollout = OfflineRollout(observation_json)
    try:
        module = import_plugin(plugin_path)
        plugin = module.Plugin()
    except Exception:
        report["problems"].append("import failed: " + traceback.format_exc(limit=4))
        return report
    ctx = PluginContext(agent, task, log_path=work / "plugin_log.jsonl")
    ctx.rollout = rollout
    ctx.variant_dir = Path(plugin_path).parent
    ctx._base_handlers = agent._handlers
    if hasattr(plugin, "prompt"):
        try:
            prompt = plugin.prompt(agent.prompt, ctx)
            if not isinstance(prompt, str) or len(prompt) < 1000:
                report["problems"].append("prompt() must return the full system prompt string")
            else:
                report["prompt_chars"] = dict(base=len(agent.prompt), variant=len(prompt))
                (work / "PROMPT.variant.md").write_text(prompt)
        except Exception:
            report["problems"].append("prompt() raised: " + traceback.format_exc(limit=4))
    tools = []
    if hasattr(plugin, "tools"):
        try:
            tools = list(plugin.tools(ctx))
        except Exception:
            report["problems"].append("tools() raised: " + traceback.format_exc(limit=4))
    base_names = {s["function"]["name"] for s in agent.specs}
    for tool in tools:
        name = tool.get("name")
        entry = dict(name=name, physical=bool(tool.get("physical")))
        if not isinstance(name, str) or (name in base_names and not tool.get("override")):
            report["problems"].append(f"tool name {name!r} missing or clashes with a base tool "
                                      "(override=True replaces a base tool)")
        if not callable(tool.get("handler")) or not isinstance(tool.get("description"), str):
            report["problems"].append(f"tool {name}: needs a description and a callable handler(ctx, **args)")
        params = tool.get("parameters") or {}
        if params.get("type") != "object":
            report["problems"].append(f"tool {name}: parameters must be a JSON-schema object")
        report["tools"].append(entry)
        for example in tool.get("examples") or []:
            before = len(rollout.commands)
            ctx._tool_call, ctx._commands = name, 0  # as when the agent calls the tool
            try:
                result = tool["handler"](ctx, **example)
                ok = isinstance(result, dict)
                images = (result or {}).get("images") or [] if ok else []
                report["examples"].append(dict(tool=name, arguments=example, ok=ok,
                                               result_keys=sorted(result)[:20] if ok else None,
                                               result_preview=json.dumps(result, default=str)[:600] if ok else None,
                                               images=[i.get("path") for i in images],
                                               robot_commands=rollout.commands[before:]))
                if not ok:
                    report["problems"].append(f"tool {name}: handler must return a dict")
            except Exception:
                report["examples"].append(dict(tool=name, arguments=example, ok=False,
                                               error=traceback.format_exc(limit=6)))
                report["problems"].append(f"tool {name}: example raised")
            finally:
                ctx._tool_call = None
    exposed_base = None
    if hasattr(plugin, "base_tools"):
        try:
            names = {t.get("name") for t in tools}
            edited = plugin.base_tools([copy.deepcopy(s) for s in agent.specs if s["function"]["name"] not in names], ctx)
            originals = {s["function"]["name"]: s for s in agent.specs}
            for spec in edited:
                name = spec["function"]["name"]
                if name not in originals or name in names:
                    report["problems"].append(f"base_tools() returned {name}, which is not a base tool")
                elif spec["function"].get("parameters") != originals[name]["function"].get("parameters"):
                    report["problems"].append(f"base_tools() changed the parameters of {name}; use override")
            report["exposed_base_tools"] = [s["function"]["name"] for s in edited]
            exposed_base = edited
        except Exception:
            report["problems"].append("base_tools() raised: " + traceback.format_exc(limit=4))
    if hasattr(plugin, "on_start"):
        before = len(rollout.commands)
        try:
            plugin.on_start(ctx)
            if len(rollout.commands) != before:
                report["problems"].append("on_start sent robot commands (not allowed)")
        except Exception:
            report["problems"].append("on_start raised: " + traceback.format_exc(limit=4))
    if hasattr(plugin, "after_model"):
        sample = dict(role="assistant", content="I will move the left arm.", tool_calls=[dict(
            id="offline_call", type="function", function=dict(name="robodojo_act", arguments=json.dumps(dict(
                mode="hold", arm="left", steps=1, reason="offline check")))) ])
        events = len((work / "plugin_log.jsonl").read_text().splitlines()) if (work / "plugin_log.jsonl").exists() else 0
        agent.e2rua_plugin, agent.e2rua_ctx = plugin, ctx
        agent.e2rua_physical_tools = set(PHYSICAL_BASE_TOOLS) | {t.get("name") for t in tools if t.get("physical")}
        after_model(agent, rollout, copy.deepcopy(sample))
        log = (work / "plugin_log.jsonl").read_text().splitlines() if (work / "plugin_log.jsonl").exists() else []
        for line in log[events:]:
            if '"plugin_hook_error"' in line or '"plugin_rule_violation"' in line:
                report["problems"].append("after_model: " + line[:1500])
        ctx._vetoes.clear()
    if hasattr(plugin, "after_tool"):
        sample = dict(success=True, result=copy.deepcopy(rollout.packet))
        try:
            changed = plugin.after_tool(ctx, "robodojo_act", {}, sample)
            if changed is not None and not isinstance(changed, dict):
                report["problems"].append("after_tool must return a dict or None")
        except Exception:
            report["problems"].append("after_tool raised: " + traceback.format_exc(limit=4))
    if hasattr(plugin, "before_model"):
        try:
            plugin.before_model(ctx, copy.deepcopy(agent.messages))
        except Exception:
            report["problems"].append("before_model raised: " + traceback.format_exc(limit=4))
    # What the model sees with this candidate (for the evaluator's executor probes): prompt and tool specs.
    try:
        if not (work / "PROMPT.variant.md").exists():
            (work / "PROMPT.variant.md").write_text(agent.prompt)
        names = {t.get("name") for t in tools if isinstance(t.get("name"), str)}
        base = exposed_base if exposed_base is not None else [s for s in agent.specs if s["function"]["name"] not in names]
        specs = [copy.deepcopy(s) for s in base] + [
            dict(type="function", function=dict(name=t["name"], description=t.get("description") or "",
                                                parameters=t.get("parameters") or dict(type="object", properties={})))
            for t in tools if isinstance(t.get("name"), str)]
        (work / "TOOLS.variant.json").write_text(json.dumps(specs, indent=1, default=str))
    except Exception:
        report["problems"].append("could not record the exposed tools: " + traceback.format_exc(limit=3))
    report["ok"] = not report["problems"]
    return report


if __name__ == "__main__":
    print(json.dumps(check(*sys.argv[1:7]), indent=1, default=str))
