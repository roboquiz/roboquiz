"""e²RUA harness variants: code-level harness evolution on top of the shared base harness.

The shared base harness stays frozen for cross-model evaluation. An RSI round may
replace it for the agent under study with a *variant*: a directory holding
``variant.json`` and a plugin package (``plugin.py`` defining ``Plugin``, optional
helper modules ``*.py`` / ``lib/**.py`` imported relatively, optional read-only data
in ``assets/``). A plugin can

* rewrite the system prompt (``prompt``),
* add tools, override base tools (``override=True``, the original stays reachable as
  ``ctx.base_tool``) and hide or re-describe base tools (``base_tools``),
* run once before the first request (``on_start``; e.g. a planning sub-call to the agent's model),
* post-process any tool result before the model sees it (``after_tool``),
* adjust the conversation before each model request (``before_model``),
* inspect the agent's reply before it is dispatched and veto tool calls with feedback
  (``after_model`` / ``ctx.veto``),
* and reach the agent for deeper architectural changes (``ctx.agent``).

It may NOT read simulator truth, scores, grading files, private episode files or
other episodes; ``static_guard`` rejects code that names those surfaces and the
Python sandbox blocks file access outside public evidence. The agent stays the
executor: robot commands are sent only inside a tool the agent called (a capped macro on
targets the agent chose) and never from hooks; hooks cannot add or rewrite the agent's
physical tool calls. Budgets (native controls, planner calls, model requests, wall time)
and the executor's physics are unchanged.

A variant is usable only with matching ``plugin_sha256`` (and ``package_sha256`` for
multi-file packages), a passed guard and an approval receipt. Without a variant the
harness is unchanged.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import traceback
import re
import sys
import time
from pathlib import Path

SCHEMA = "agentbench.e2rua.harness-variant.v1"
# Checked on code tokens (names, attributes; strings and comments removed).
FORBIDDEN_CODE = [
    (re.compile(r"\b_rpc\b|\bsim\.request\b|teacher_observation|rpc_factory|\bsim\b\s*\."), "direct simulator access"),
    (re.compile(r"\bsubprocess\b|\bos\.system\b|\bos\.popen\b|\bsocket\b|\burllib\b|\brequests\b|"
                r"\bhttp\.client\b|\bctypes\b|\bos\.exec|\bos\.fork\b"), "process, network or native access"),
    (re.compile(r"\b(open|read_text|read_bytes|listdir|glob|rglob|walk|scandir)\b"),
     "direct file access (use ctx.image/ctx.observation or ctx.run_python)"),
    (re.compile(r"\bimportlib\b|\b__import__\b|\beval\b|\bexec\b"), "dynamic code loading"),
]
# Checked on string literals (paths and record names).
FORBIDDEN_TEXT = [
    (re.compile(r"private/|initial_truth|grading_manifest|evaluation_outcome|native_evaluation", re.I),
     "private truth / scoring file"),
    (re.compile(r"/sim/|sensors\.mp4|result\.json|events\.jsonl|manifest\.json|progress\.json"),
     "episode record file"),
    (re.compile(r"\.\./|/(?:mnt|root|home)/"), "path outside the episode workspace"),
]


class VariantError(ValueError):
    pass


def file_sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


CODE_DIRS = ("lib",)
ASSET_DIR = "assets"
MAX_ASSET_BYTES = 2_000_000


def package_files(directory) -> dict:
    """Code and asset files of a plugin package: {relative path: Path}.

    Code = ``*.py`` in the variant root (except saved failed copies) and ``lib/**/*.py``; assets = files under
    ``assets/``. Prototypes, check outputs and transcripts are not part of the package.
    """
    directory = Path(directory)
    out = {}
    for path in sorted(directory.glob("*.py")):
        if not path.name.startswith("plugin.failed"):
            out[path.name] = path
    for sub in CODE_DIRS:
        for path in sorted((directory / sub).rglob("*.py")):
            out[str(path.relative_to(directory))] = path
    for path in sorted((directory / ASSET_DIR).rglob("*")):
        if path.is_file():
            out[str(path.relative_to(directory))] = path
    return out


def package_sha(directory) -> str:
    digest = hashlib.sha256()
    for rel, path in package_files(directory).items():
        digest.update(f"{rel}\0{file_sha(path)}\n".encode())
    return digest.hexdigest()


def package_guard(directory) -> list[str]:
    """static_guard over every code file; forbidden text and a size cap over assets."""
    problems, size = [], 0
    for rel, path in package_files(directory).items():
        if rel.endswith(".py"):
            problems += [f"{rel}: {p}" for p in static_guard(path.read_text(errors="replace"))]
        else:
            data = path.read_bytes()
            size += len(data)
            text = data.decode("utf-8", errors="replace")
            for pattern, what in FORBIDDEN_TEXT:
                match = pattern.search(text)
                if match:
                    problems.append(f"{rel}: {what}: {match.group(0)!r}")
    if size > MAX_ASSET_BYTES:
        problems.append(f"assets/ holds {size} bytes (limit {MAX_ASSET_BYTES})")
    return problems


def static_guard(source: str) -> list[str]:
    """Reject plugin code that reaches simulator truth, scores, records, processes or the network."""
    import io
    import tokenize

    problems = []
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
        compile(source, "plugin.py", "exec")
    except (tokenize.TokenError, SyntaxError) as error:
        return [f"syntax: {error}"]
    code_lines = {}
    for token in tokens:
        if token.type == tokenize.STRING:
            for pattern, what in FORBIDDEN_TEXT:
                match = pattern.search(token.string)
                if match:
                    problems.append(f"line {token.start[0]}: {what}: {match.group(0)!r}")
        elif token.type not in (tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE):
            code_lines.setdefault(token.start[0], []).append(token.string)
    for number, parts in sorted(code_lines.items()):
        line = " ".join(parts).replace(" . ", ".")
        for pattern, what in FORBIDDEN_CODE:
            match = pattern.search(line)
            if match:
                problems.append(f"line {number}: {what}: {match.group(0)!r}")
    return problems


def load_variant(path) -> dict:
    """Validate an approved variant directory (or its variant.json) for a run config."""
    path = Path(path)
    if path.is_dir():
        path = path / "variant.json"
    value = json.loads(path.read_text())
    if value.get("schema") != SCHEMA:
        raise VariantError("variant_schema")
    plugin = path.parent / value.get("plugin", "plugin.py")
    if not plugin.is_file():
        raise VariantError("variant_plugin_missing")
    digest = file_sha(plugin)
    if value.get("plugin_sha256") != digest:
        raise VariantError("variant_plugin_sha_mismatch")
    guard = value.get("guard") or {}
    approval = value.get("approval") or {}
    if guard.get("passed") is not True or guard.get("plugin_sha256") != digest:
        raise VariantError("variant_guard_not_passed_for_this_code")
    if approval.get("plugin_sha256") != digest or not approval.get("by") or not approval.get("mode"):
        raise VariantError("variant_not_approved")
    package = value.get("package_sha256")
    if package is not None:  # multi-file package: every code and asset file is pinned
        if package_sha(path.parent) != package:
            raise VariantError("variant_package_sha_mismatch")
        if guard.get("package_sha256") != package or approval.get("package_sha256") != package:
            raise VariantError("variant_package_not_approved")
        problems = package_guard(path.parent)
    else:
        problems = static_guard(plugin.read_text())
    if problems:
        raise VariantError("variant_static_guard: " + "; ".join(problems[:5]))
    return dict(path=str(path), plugin=str(plugin), plugin_sha256=digest, name=value.get("name"),
                round=value.get("round"), parent=value.get("parent"), package_sha256=package,
                variant_sha256=file_sha(path))


def import_plugin(plugin_path):
    """Import plugin.py as ``<package>.plugin`` so helper modules load with relative imports."""
    plugin_path = Path(plugin_path)
    directory = plugin_path.parent
    package = f"e2rua_variant_{package_sha(directory)[:16]}"
    name = f"{package}.plugin"
    if name in sys.modules:
        return sys.modules[name]
    if package not in sys.modules:
        init = importlib.util.spec_from_loader(package, loader=None, is_package=True)
        root = importlib.util.module_from_spec(init)
        root.__path__ = [str(directory)]
        sys.modules[package] = root
    spec = importlib.util.spec_from_file_location(name, plugin_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    if not hasattr(module, "Plugin"):
        raise VariantError("plugin.py must define class Plugin")
    return module


class PluginContext:
    """What a plugin may use. Public evidence only; robot commands go through the shared executor."""

    def __init__(self, agent, task, *, log_path=None):
        self.agent = agent
        self.task = task
        self.rollout = None  # set at first dispatch
        self.workspace = Path(agent.agent)
        self.scratch = self.workspace / "scratch"
        self.controller = Path(agent.output)
        self.log_path = Path(log_path) if log_path else self.controller / "e2rua_plugin_log.jsonl"
        self.state = {}  # plugin-owned memory for this episode
        self._python_calls = 0
        self.variant_dir = None  # set by install (read-only assets)
        self._base_handlers = None  # original handlers of base tools (set by install)
        self._vetoes = {}  # tool-call id -> feedback (after_model)

    # -- evidence -------------------------------------------------------------
    def observation(self) -> dict:
        """The latest public observation packet (observation.json), or {} before start."""
        path = getattr(self.rollout, "observation_path", None) if self.rollout else None
        if not path or not Path(path).is_file():
            return {}
        return json.loads(Path(path).read_text())

    def image_path(self, camera="cam_high") -> str | None:
        """PNG path of the latest observation image; cam_head and cam_high both mean the head camera."""
        names = {camera, {"cam_head": "cam_high", "cam_high": "cam_head"}.get(camera, camera)}
        for item in self.observation().get("images", []):
            if item.get("camera") in names:
                return item.get("path")
        return None

    def image(self, camera="cam_high"):
        """RGB numpy array (H, W, 3) of the latest observation for a camera."""
        from PIL import Image
        import numpy as np

        path = self.image_path(camera)
        if path is None:
            raise ValueError(f"no image for camera {camera}")
        with Image.open(path) as handle:
            return np.asarray(handle.convert("RGB"))

    def cameras(self) -> dict:
        """Public calibration per camera (cam_head, cam_left_wrist, cam_right_wrist): intrinsic_matrix and
        T_environment_camera_opencv (camera->environment, OpenCV axes). Also available as cam_high."""
        cams = copy.deepcopy((self.observation().get("public_measurements") or {}).get("cameras") or {})
        if "cam_head" in cams:
            cams.setdefault("cam_high", cams["cam_head"])
        return cams

    def table_plane(self) -> dict:
        return copy.deepcopy((self.observation().get("public_measurements") or {}).get("table_plane") or {})

    def robot(self) -> dict:
        """Measured end-effector poses (pose frame, environment_origin), remaining budgets and capabilities."""
        o = self.observation()
        return dict(current_eef=copy.deepcopy(o.get("current_eef")), embodiment=copy.deepcopy(o.get("embodiment")),
                    remaining_native_steps=o.get("remaining_goal_native_steps", o.get("remaining_steps")),
                    planner_calls_remaining=o.get("planner_calls_remaining"),
                    last_gripper_opening_commands=copy.deepcopy(o.get("last_gripper_opening_commands")),
                    step_id=o.get("step_id"), model_calls_used=self.agent.model_calls,
                    model_calls_limit=self.agent.budgets.max_model_turns)

    # -- robot ----------------------------------------------------------------
    def act(self, *, mode, arm, steps, reason, position=None, quaternion_wxyz=None, gripper_closed=None) -> dict:
        """One shared goal-executor command (same validation, budgets and physics as robodojo_act).

        Returns {"ok": True, "packet": observation packet} or {"ok": False, "rejected": message}.
        """
        rollout = self.rollout
        refused = self._command_gate(mode)
        if refused:
            return refused
        if rollout is None or getattr(rollout, "phase", None) != "act":
            return dict(ok=False, rejected="robot is not in the act phase")
        expected = rollout.next_call() or {}
        response = dict(request_id=rollout.request["request_id"], reason=reason, mode=mode, arm=arm, steps=steps)
        if position is not None:
            response["position"] = [float(v) for v in position]
        if quaternion_wxyz is not None:
            response["quaternion_wxyz"] = [float(v) for v in quaternion_wxyz]
        if gripper_closed is not None:
            response["gripper_closed"] = bool(gripper_closed)
        try:
            packet = rollout.act(observation_path=expected.get("observation_path"), response=response)
        except Exception as error:  # InputError / PhysicalActionInputError: nothing executed
            if type(error).__name__ in ("InputError", "PhysicalActionInputError"):
                return dict(ok=False, rejected=str(error))
            error.e2rua_passthrough = True  # executor/transport failure: never hidden from the harness
            raise
        self._commands = getattr(self, "_commands", 0) + 1
        self.log("act", mode=mode, arm=arm, steps=steps, reason=reason[:200], tool=self._tool_call)
        return dict(ok=True, packet=packet)

    def _command_gate(self, what):
        """The agent stays the executor: commands only inside an agent-called tool, capped per call."""
        if getattr(self, "_tool_call", None) is None:
            self.log("plugin_rule_violation", rule="robot command outside an agent-called tool", mode=what)
            return dict(ok=False, rejected="robot commands are allowed only inside a tool the agent called")
        if getattr(self, "_commands", 0) >= MAX_COMMANDS_PER_TOOL_CALL:
            self.log("plugin_rule_violation", rule="command cap", tool=self._tool_call)
            return dict(ok=False, rejected=f"at most {MAX_COMMANDS_PER_TOOL_CALL} executor commands per agent tool "
                                           "call; return control to the agent")
        return None

    def base_tool(self, name, **arguments):
        """Call an original base tool (e.g. the overridden robodojo_act) from inside a plugin tool.

        Physical base tools (robodojo_act) count as one executor command under the same rules as ``act``.
        Returns the base handler's result.
        """
        if self._base_handlers is None:
            raise VariantError("base tools are not available here")
        handlers = self._base_handlers(self.rollout)
        if name not in handlers:
            raise VariantError(f"unknown base tool {name}")
        if name in PHYSICAL_BASE_TOOLS:
            refused = self._command_gate(name)
            if refused:
                return refused
            try:
                result = handlers[name](**arguments)
            except Exception as error:
                if type(error).__name__ not in ("InputError", "PhysicalActionInputError"):
                    error.e2rua_passthrough = True
                raise
            self._commands = getattr(self, "_commands", 0) + 1
            response = arguments.get("response") if isinstance(arguments.get("response"), dict) else arguments
            self.log("act", mode=response.get("mode"), arm=response.get("arm"), via=name, tool=self._tool_call)
            return result
        return handlers[name](**arguments)

    def veto(self, call_id, feedback):
        """From after_model: do not execute this tool call; the agent receives ``feedback`` as its result."""
        self._vetoes[call_id] = str(feedback)[:4000]

    def asset(self, name) -> str:
        """Read-only text of a file in the variant's assets/ directory."""
        if self.variant_dir is None:
            raise VariantError("no variant directory")
        root = (Path(self.variant_dir) / ASSET_DIR).resolve()
        target = (root / name).resolve()
        if root not in target.parents:
            raise VariantError("asset path outside assets/")
        return target.read_text(errors="replace")

    def check_reachability(self, arm, position, quaternion_wxyz=None) -> dict:
        try:
            return self.rollout.check_reachability(arm, [float(v) for v in position],
                                                   quaternion_wxyz=None if quaternion_wxyz is None
                                                   else [float(v) for v in quaternion_wxyz])
        except Exception as error:
            if type(error).__name__ in ("InputError", "PhysicalActionInputError"):
                raise
            error.e2rua_passthrough = True
            raise

    # -- model ----------------------------------------------------------------
    def complete(self, messages, tools=None) -> dict:
        """One extra request to the same model (counts toward the episode's model-request budget)."""
        try:
            self.agent._check_budgets()
            completion = self.agent.client.complete(messages, tools=tools, tool_choice="auto" if tools else None)
        except Exception as error:  # budget stop or model failure: the harness decides, not the plugin
            error.e2rua_passthrough = True
            raise
        self.agent.model_calls += 1
        usage = completion.usage or {}
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            if isinstance(usage.get(key), int):
                self.agent.token_usage[key] += usage[key]
        self.log("sub_model_call", prompt_tokens=usage.get("prompt_tokens"))
        return dict(content=completion.message.get("content"), tool_calls=completion.tool_calls)

    # -- code -----------------------------------------------------------------
    def run_python(self, code: str, *, timeout=60) -> dict:
        from .sdk import run_python

        self._python_calls += 1
        return run_python(code, controller=self.controller, workspace=self.workspace,
                          index=self._python_calls, timeout=timeout)

    # -- bookkeeping ----------------------------------------------------------
    def log(self, event, **data):
        with open(self.log_path, "a") as handle:
            handle.write(json.dumps(dict(event=event, utc=time.time(), **data), ensure_ascii=False, default=str) + "\n")


def _attachments(agent, module, packet, name, call_id, rollout):
    """Attach images a plugin tool returned in packet['images'] like robodojo_act observations."""
    images = packet.get("images") if isinstance(packet, dict) else None
    if not images:
        return [], []
    attachments, references = [], []
    for item in images[:3]:
        source = agent.analysis.path(item["path"])
        attachment = module.image_attachment(source)
        reference = module.image_reference(attachment, source, camera=item.get("camera", "plugin"),
                                           step_id=getattr(rollout, "tick", None), tool=name,
                                           tool_call_id=call_id, view_path=source)
        attachments.append(attachment)
        references.append(reference)
    return attachments, references


# The agent stays the executor: plugin code moves the robot only inside a tool the agent called, and a
# single call (a macro on targets the agent chose) sends at most this many executor commands.
MAX_COMMANDS_PER_TOOL_CALL = 24
# Base tools that move the robot (agent calls; plugins reach them via ctx.base_tool under the rules above).
PHYSICAL_BASE_TOOLS = frozenset({"robodojo_act", "robodojo_start", "robodojo_stop"})


def passthrough(error) -> bool:
    """Errors the harness must see (budget stops, executor/transport/model failures)."""
    return bool(getattr(error, "e2rua_passthrough", False)) or type(error).__name__ == "HarnessStop"


def guarded_handler(ctx, name, handler):
    """A plugin tool whose own bugs come back to the agent as a tool error instead of ending the episode."""

    def call(**arguments):
        ctx._tool_call, ctx._commands = name, 0
        try:
            return handler(ctx, **arguments)
        except Exception as error:
            if passthrough(error):
                raise
            tail = traceback.format_exc(limit=8)[-1800:]
            ctx.log("plugin_tool_error", tool=name, error=repr(error)[:400], traceback=tail)
            return dict(error=f"tool {name} failed: {type(error).__name__}: {str(error)[:400]}",
                        traceback_tail=tail[-700:],
                        note="this tool call stopped at the error; any robot command it already sent did execute. "
                             "Check the latest observation before acting again.")
        finally:
            ctx._tool_call = None

    return call


def install(agent, variant, task):
    """Apply a loaded variant to a constructed HarnessAgent (prompt, tools, hooks)."""
    module = import_plugin(variant["plugin"])
    ctx = PluginContext(agent, task)
    ctx.variant_dir = Path(variant["plugin"]).parent
    plugin = module.Plugin()
    agent.e2rua_plugin, agent.e2rua_ctx = plugin, ctx
    if hasattr(plugin, "prompt"):
        agent.prompt = plugin.prompt(agent.prompt, ctx)
    base_specs = {s["function"]["name"]: s for s in agent.specs}
    tools = list(plugin.tools(ctx)) if hasattr(plugin, "tools") else []
    names, overrides = set(), set()
    for tool in tools:
        name = tool["name"]
        if name in names:
            raise VariantError(f"duplicate tool name {name}")
        if name in base_specs and not tool.get("override"):
            raise VariantError(f"tool {name} clashes with a base tool (set override=True to replace it)")
        names.add(name)
        spec = dict(type="function", function=dict(
            name=name, description=tool["description"],
            parameters=tool.get("parameters") or dict(type="object", properties={})))
        if name in base_specs:
            overrides.add(name)
            agent.specs[agent.specs.index(base_specs[name])] = spec
        else:
            agent.specs.append(spec)
    if hasattr(plugin, "base_tools"):  # hide or re-describe base tools (schemas stay; replace via override)
        edited = plugin.base_tools([copy.deepcopy(s) for s in agent.specs if s["function"]["name"] not in names], ctx)
        kept = []
        for spec in edited:
            name = spec["function"]["name"]
            if name not in base_specs or name in names:
                raise VariantError(f"base_tools() may only return base tools ({name})")
            if spec["function"].get("parameters") != base_specs[name]["function"].get("parameters"):
                raise VariantError(f"base_tools() changed the parameters of {name}; override the tool instead")
            kept.append(spec)
        agent.specs[:] = kept + [s for s in agent.specs if s["function"]["name"] in names]
    handlers_by_name = {tool["name"]: tool["handler"] for tool in tools}
    original_handlers = agent._handlers
    ctx._base_handlers = original_handlers

    def handlers(rollout):
        ctx.rollout = rollout
        result = dict(original_handlers(rollout))
        for name, handler in handlers_by_name.items():
            result[name] = guarded_handler(ctx, name, handler)
        return result

    agent._handlers = handlers
    agent.e2rua_plugin_tools = names
    agent.e2rua_physical_tools = (set(PHYSICAL_BASE_TOOLS) | {t["name"] for t in tools if t.get("physical")})
    from ..compat import load

    class _Images:
        image_attachment = staticmethod(load("hybrid_rollout.robodojo.kimi_workspace").image_attachment)
        image_reference = staticmethod(load("hybrid_rollout.robodojo.kimi_visual_history").image_reference)

    agent.e2rua_images = _Images
    (agent.audit / "tools.json").write_text(json.dumps(agent.specs, indent=2) + "\n")
    ctx.log("installed", variant=variant["name"], plugin_sha256=variant["plugin_sha256"],
            package_sha256=variant.get("package_sha256"), tools=sorted(names), overrides=sorted(overrides),
            exposed=[s["function"]["name"] for s in agent.specs])
    return plugin, ctx


def wrap_dispatch(agent, rollout, call, base_dispatch):
    """Dispatch with plugin hooks: image attachments for plugin tools and after_tool post-processing."""
    plugin, ctx = agent.e2rua_plugin, agent.e2rua_ctx
    ctx.rollout = rollout
    name = call["function"]["name"]
    vetoes = getattr(ctx, "_vetoes", None) or {}
    if call.get("id") in vetoes:  # after_model vetoed this call: nothing executes, the agent gets the feedback
        feedback = vetoes.pop(call["id"])
        ctx.log("veto", tool=name, call_id=call.get("id"), feedback=feedback[:300])
        return dict(success=False, result=dict(error="not executed (harness check)", feedback=feedback)), [], []
    result, attachments, references = base_dispatch(rollout, call)
    if name in agent.e2rua_plugin_tools and result.get("success") and not attachments:
        extra, refs = _attachments(agent, agent.e2rua_images, result.get("result"), name, call["id"], rollout)
        attachments, references = attachments + extra, references + refs
    if hasattr(plugin, "after_tool"):
        try:
            arguments = json.loads(call["function"]["arguments"] or "{}")
        except ValueError:
            arguments = {}
        try:
            changed = plugin.after_tool(ctx, name, arguments, result)
        except Exception as error:
            if passthrough(error):
                raise
            ctx.log("plugin_hook_error", hook="after_tool", tool=name, error=repr(error)[:400],
                    traceback=traceback.format_exc(limit=8)[-1800:])
            changed = None
        if isinstance(changed, dict):
            result = changed
    return result, attachments, references


def before_model(agent, rollout, messages):
    """Let the plugin edit ``messages``: the projected payload of the next request (a copy)."""
    plugin = getattr(agent, "e2rua_plugin", None)
    if plugin is not None and hasattr(plugin, "before_model"):
        agent.e2rua_ctx.rollout = rollout
        snapshot = copy.deepcopy(messages)
        try:
            plugin.before_model(agent.e2rua_ctx, messages)
        except Exception as error:
            if passthrough(error):
                raise
            agent.e2rua_ctx.log("plugin_hook_error", hook="before_model", error=repr(error)[:400],
                                traceback=traceback.format_exc(limit=8)[-1800:])
            messages[:] = snapshot  # a failed edit never leaves a half-edited request


def _tool_calls(message):
    return [c for c in (message.get("tool_calls") or []) if isinstance(c, dict)]


def on_start(agent, rollout):
    """Run the plugin's on_start once, before the first model request (no robot motion allowed)."""
    plugin, ctx = getattr(agent, "e2rua_plugin", None), getattr(agent, "e2rua_ctx", None)
    if plugin is None or getattr(ctx, "_started", False):
        return
    ctx._started = True
    if not hasattr(plugin, "on_start"):
        return
    ctx.rollout = rollout
    try:
        plugin.on_start(ctx)
    except Exception as error:
        if passthrough(error):
            raise
        ctx.log("plugin_hook_error", hook="on_start", error=repr(error)[:400],
                traceback=traceback.format_exc(limit=8)[-1800:])


def after_model(agent, rollout, message):
    """Let the plugin inspect or edit the agent's reply before dispatch.

    The plugin may edit text, edit or drop non-physical tool calls and veto calls (``ctx.veto``). It may not add
    physical tool calls or change their arguments: robot actions remain the agent's own decisions. An invalid
    edit or an exception keeps the agent's original reply.
    """
    plugin = getattr(agent, "e2rua_plugin", None)
    if plugin is None or not hasattr(plugin, "after_model"):
        return message
    ctx = agent.e2rua_ctx
    ctx.rollout = rollout
    original = copy.deepcopy(message)
    physical = getattr(agent, "e2rua_physical_tools", PHYSICAL_BASE_TOOLS)
    try:
        changed = plugin.after_model(ctx, message)
    except Exception as error:
        if passthrough(error):
            raise
        ctx.log("plugin_hook_error", hook="after_model", error=repr(error)[:400],
                traceback=traceback.format_exc(limit=8)[-1800:])
        ctx._vetoes.clear()
        return original
    changed = message if changed is None else changed
    if not isinstance(changed, dict):
        ctx.log("plugin_rule_violation", rule="after_model must return a message dict or None")
        ctx._vetoes.clear()
        return original
    before = {c.get("id"): c for c in _tool_calls(original)}
    for call in _tool_calls(changed):
        name = (call.get("function") or {}).get("name")
        if name in physical:
            old = before.get(call.get("id"))
            if old is None or old.get("function") != call.get("function"):
                ctx.log("plugin_rule_violation", rule="after_model added or rewrote a physical tool call", tool=name)
                ctx._vetoes.clear()
                return original
    known = {c.get("id") for c in _tool_calls(changed)}
    for call_id in list(ctx._vetoes):
        if call_id not in known:
            ctx._vetoes.pop(call_id)
    changed.setdefault("role", "assistant")
    return changed
