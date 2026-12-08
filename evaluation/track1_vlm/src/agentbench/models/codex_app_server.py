"""Codex app-server transport: our request, billed to a Codex (ChatGPT) login.

The harness builds every request exactly as for a chat-completions model
(system prompt, tools, projected history, JPEG images); ``prepare`` and the
archived wire are unchanged. Only the last hop differs: instead of an HTTP
call, each request

* starts a fresh ``codex app-server`` and one ephemeral thread whose base
  instructions are our system message and whose only client tools are the
  harness tools (``dynamicTools``);
* injects the projected history as raw Responses items and samples once;
* stops the turn as soon as the response is complete, so Codex never runs or
  answers a tool call itself.

Codex's own context (environment, permissions, skills, collaboration and
multi-agent text) and its built-in tools are switched off below, and the model
entry comes from a pinned catalog file so the model sees plain function tools
instead of Codex code mode. Codex keeps one tool that cannot be switched off,
``request_user_input``; a call to it reaches the harness like any other call
and is rejected there as an unavailable tool.

When the login's usage limit is reached the client waits for the reset and
sends the same request again (no action has run). The waiting time is kept in
``quota_wait_seconds`` so the harness can leave it out of the wall budget.
"""

from __future__ import annotations

import collections
import json
import os
import queue
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from ..compat import project_root
from .client import ChatClient, _Fatal, _Retryable

TRANSPORT = "agentbench.codex-app-server.v1"
RESPONSE_FORMAT = "json"
ITEMS_KEY = "codex_output_items_v1"
QUOTA_POLL_SECONDS = 900
QUOTA_MARGIN_SECONDS = 60
# Re-check a usage limit every two minutes instead of sleeping until the reported reset (rsi/backend,
# 2026-11-06): limits often lift long before the reset time Codex reports, and a long sleep stalled every
# episode of a study for up to two hours. A re-check that is still limited costs no model request.
QUOTA_RECHECK_SECONDS = 120

# Codex built-in features that add tools or context the other models never see.
FEATURES_OFF = (
    "apps",
    "browser_use",
    "browser_use_external",
    "code_mode_host",
    "computer_use",
    "goals",
    "hooks",
    "image_generation",
    "in_app_browser",
    "multi_agent",
    "plugins",
    "remote_plugin",
    "shell_tool",
    "unified_exec",
    "view_image",
    "sleep_tool",
    "skill_search",
    "tool_suggest",
    "realtime_conversation",
    "shell_snapshot",
    "workspace_dependencies",
    "skill_mcp_dependency_install",
    "worktrees",
    "mentions_v2",
    "tool_call_mcp_elicitation",
)
CONFIG = (
    "include_permissions_instructions=false",
    "include_environment_context=false",
    "include_collaboration_mode_instructions=false",
    "include_apps_instructions=false",
    "include_skills_usage_instructions=false",
    "include_plugin_usage_instructions=false",
    "include_apps_usage_instructions=false",
    'web_search="disabled"',
    "skills.include_instructions=false",
    "skills.bundled.enabled=false",
    "features.skip_host_skill_discovery=true",
    'history.persistence="none"',
    "model_auto_compact_token_limit=1000000000",
)
# Variables that would make Codex use another account, endpoint or proxy.
DROPPED_ENV = ("OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL", "CODEX_HOME")
QUOTA_ERRORS = {"usageLimitExceeded", "rateLimitExceeded"}
FATAL_ERRORS = {
    "contextWindowExceeded": "context_window_exceeded",
    "unauthorized": "http_401",
    "badRequest": "http_400",
    "cyberPolicy": "policy_refusal",
    "misalignmentPolicyViolation": "policy_refusal",
    "sessionBudgetExceeded": "session_budget",
}


class _QuotaExhausted(Exception):
    def __init__(self, detail="", resets_at=None):
        super().__init__(detail)
        self.detail = detail
        self.resets_at = resets_at


@dataclass(frozen=True)
class CodexSettings:
    home: Path
    catalog: Path
    proxy: str | None = None
    binary: str = "codex"
    quota_wait_max_seconds: int = 8 * 86400
    episode_headroom_percent: int = 10
    quota_recheck_seconds: int = QUOTA_RECHECK_SECONDS

    @classmethod
    def from_profile(cls, profile, root: Path | None = None) -> "CodexSettings":
        value = dict(profile.codex or {})
        root = root or project_root()
        catalog = Path(value["catalog"]).expanduser()
        return cls(
            home=Path(value["home"]).expanduser(),
            catalog=catalog if catalog.is_absolute() else root / catalog,
            proxy=value.get("proxy"),
            binary=value.get("binary", "codex"),
            quota_wait_max_seconds=value.get("quota_wait_max_seconds", 8 * 86400),
            episode_headroom_percent=value.get("episode_headroom_percent", 10),
            quota_recheck_seconds=value.get("quota_recheck_seconds", QUOTA_RECHECK_SECONDS),
        )


def codex_arguments(settings: CodexSettings, extra_config=()) -> list[str]:
    argv = [settings.binary, "app-server"]
    for item in (
        f'model_catalog_json="{settings.catalog}"',
        *CONFIG,
        *(f"features.{name}=false" for name in FEATURES_OFF),
        *extra_config,
    ):
        argv += ["-c", item]
    return argv


def codex_environment(settings: CodexSettings, base=None) -> dict:
    env = {
        key: value
        for key, value in (os.environ if base is None else base).items()
        if key not in DROPPED_ENV and not key.lower().endswith("_proxy")
    }
    # An empty HOME keeps host skills (~/.agents/skills) out of the request.
    env.update(CODEX_HOME=str(settings.home), HOME=str(settings.home / "home"))
    if settings.proxy:
        for key in ("HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy"):
            env[key] = settings.proxy
        env["NO_PROXY"] = env["no_proxy"] = "127.0.0.1,localhost"
    return env


# -- request conversion ------------------------------------------------------


def _text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "".join(
        part.get("text", "")
        for part in content
        if isinstance(part, dict) and part.get("type") == "text"
    )


def _user_content(content) -> list[dict]:
    if isinstance(content, str):
        return [dict(type="input_text", text=content)]
    parts = []
    for part in content or []:
        kind = part.get("type")
        if kind == "text":
            parts.append(dict(type="input_text", text=part.get("text", "")))
        elif kind == "image_url":
            image = part.get("image_url") or {}
            url = image.get("url") if isinstance(image, dict) else image
            parts.append(
                dict(
                    type="input_image",
                    image_url=url,
                    detail=(image.get("detail") if isinstance(image, dict) else None)
                    or "auto",
                )
            )
        else:
            raise ValueError(f"Unsupported user content part {kind!r}")
    return parts


def encode_output_items(items) -> str:
    return json.dumps({ITEMS_KEY: items}, ensure_ascii=False, separators=(",", ":"))


def decode_output_items(reasoning) -> list[dict] | None:
    if not isinstance(reasoning, str) or not reasoning.startswith('{"' + ITEMS_KEY):
        return None
    try:
        items = json.loads(reasoning)[ITEMS_KEY]
    except (ValueError, KeyError, TypeError):
        return None
    return items if isinstance(items, list) else None


def _assistant_items(message) -> list[dict]:
    calls = message.get("tool_calls") or []
    saved = decode_output_items(message.get("reasoning_content"))
    if saved is not None:
        # Replay the model's own items (encrypted reasoning included). The
        # harness may rename a duplicate call id, so ids follow the message.
        saved_calls = [i for i in saved if i.get("type") == "function_call"]
        if len(saved_calls) == len(calls) and all(
            item.get("name") == call["function"]["name"]
            for item, call in zip(saved_calls, calls)
        ):
            ids = iter(call["id"] for call in calls)
            return [
                (
                    dict(item, call_id=next(ids))
                    if item.get("type") == "function_call"
                    else dict(item)
                )
                for item in saved
            ]
    items = []
    text = _text(message.get("content"))
    if text:
        items.append(
            dict(
                type="message",
                role="assistant",
                content=[dict(type="output_text", text=text)],
            )
        )
    for call in calls:
        items.append(
            dict(
                type="function_call",
                call_id=call["id"],
                name=call["function"]["name"],
                arguments=call["function"]["arguments"],
            )
        )
    return items


def to_responses(messages) -> tuple[str, list[dict]]:
    """Return (base instructions, Responses input items) for chat messages."""
    instructions = []
    items = []
    leading = True
    for message in messages:
        role = message.get("role")
        if role == "system" and leading:
            instructions.append(_text(message.get("content")))
            continue
        leading = False
        if role in ("system", "developer"):
            items.append(
                dict(
                    type="message",
                    role="developer",
                    content=[
                        dict(type="input_text", text=_text(message.get("content")))
                    ],
                )
            )
        elif role == "user":
            items.append(
                dict(
                    type="message",
                    role="user",
                    content=_user_content(message.get("content")),
                )
            )
        elif role == "assistant":
            items.extend(_assistant_items(message))
        elif role == "tool":
            content = message.get("content")
            items.append(
                dict(
                    type="function_call_output",
                    call_id=message["tool_call_id"],
                    output=content if isinstance(content, str) else _text(content),
                )
            )
        else:
            raise ValueError(f"Unsupported message role {role!r}")
    return "\n\n".join(instructions), items


def to_dynamic_tools(tools) -> list[dict]:
    result = []
    for tool in tools or []:
        if tool.get("type") != "function":
            raise ValueError("Only function tools can be sent through Codex")
        function = tool["function"]
        result.append(
            dict(
                type="function",
                name=function["name"],
                description=function.get("description") or "",
                inputSchema=function.get("parameters")
                or dict(type="object", properties={}),
            )
        )
    return result


def request_plan(body) -> dict:
    """What one request asks Codex to do; derived only from the chat body."""
    if body.get("tool_choice") not in (None, "auto"):
        raise ValueError("Codex app-server only supports tool_choice=auto")
    instructions, items = to_responses(body["messages"])
    return dict(
        model=body["model"],
        effort=body.get("reasoning_effort"),
        base_instructions=instructions,
        dynamic_tools=to_dynamic_tools(body.get("tools")),
        items=items,
    )


# -- response conversion -----------------------------------------------------


def to_chat_message(items) -> tuple[dict, str]:
    texts, calls = [], []
    for item in items:
        if item.get("type") == "message" and item.get("role") == "assistant":
            for part in item.get("content") or []:
                if part.get("type") == "output_text":
                    texts.append(part.get("text", ""))
        elif item.get("type") == "function_call":
            calls.append(
                dict(
                    id=item["call_id"],
                    type="function",
                    function=dict(
                        name=item["name"], arguments=item.get("arguments") or "{}"
                    ),
                )
            )
    message = dict(role="assistant", content="".join(texts) or None)
    if calls:
        message["tool_calls"] = calls
    if items:
        message["reasoning_content"] = encode_output_items(items)
    return message, "tool_calls" if calls else "stop"


def to_chat_usage(usage) -> dict:
    if not isinstance(usage, dict):
        return {}
    return dict(
        prompt_tokens=usage.get("inputTokens"),
        completion_tokens=usage.get("outputTokens"),
        total_tokens=usage.get("totalTokens"),
        prompt_tokens_details=dict(cached_tokens=usage.get("cachedInputTokens")),
        completion_tokens_details=dict(
            reasoning_tokens=usage.get("reasoningOutputTokens")
        ),
    )


def classify_error(error: dict) -> Exception:
    """Map a Codex TurnError to a quota wait, a retry or a fatal error."""
    info = error.get("codexErrorInfo")
    detail = str(error.get("message") or "")[:2000]
    if isinstance(info, str):
        if info in QUOTA_ERRORS:
            return _QuotaExhausted(detail)
        if info in FATAL_ERRORS:
            return _Fatal(FATAL_ERRORS[info], detail)
        if info in ("serverOverloaded", "internalServerError"):
            return _Retryable("http_5xx", detail)
        return _Retryable("codex_" + info, detail)
    if isinstance(info, dict) and info:
        kind, value = next(iter(info.items()))
        status = (value or {}).get("httpStatusCode") if isinstance(value, dict) else None
        if status == 401:
            return _Fatal("http_401", detail, status)
        if status == 429:
            return _QuotaExhausted(detail)
        if status in (400, 403, 404):
            return _Fatal(f"http_{status}", detail, status)
        return _Retryable(
            "stream_interrupted" if "Stream" in kind else "connection", detail, status
        )
    if "max_output_tokens" in detail:
        return _Retryable("truncated", detail)
    return _Retryable("codex_error", detail)


# -- app-server process ------------------------------------------------------


class AppServer:
    """One ``codex app-server`` process spoken to as JSON lines over stdio."""

    def __init__(self, argv, env, cwd, *, popen=subprocess.Popen):
        try:
            self.proc = popen(
                argv,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                cwd=str(cwd),
                text=True,
                bufsize=1,
            )
        except OSError as error:
            raise _Fatal("codex_unavailable", type(error).__name__) from None
        self.inbox = queue.Queue()
        self.backlog = collections.deque()
        self.stderr = collections.deque(maxlen=40)
        self.next_id = 0
        threading.Thread(target=self._read_stdout, daemon=True).start()
        threading.Thread(target=self._read_stderr, daemon=True).start()

    def _read_stdout(self):
        for line in self.proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                self.inbox.put(json.loads(line))
            except ValueError:
                self.stderr.append("non-JSON stdout line")
        self.inbox.put(None)

    def _read_stderr(self):
        for line in self.proc.stderr:
            self.stderr.append(line.rstrip()[:500])

    def send(self, value):
        try:
            self.proc.stdin.write(json.dumps(value, ensure_ascii=False) + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError, ValueError):
            raise _Retryable("codex_exited", self.tail()) from None

    def next(self, deadline):
        if self.backlog:
            return self.backlog.popleft()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise _Retryable("timeout", "no app-server message before the deadline")
        try:
            message = self.inbox.get(timeout=remaining)
        except queue.Empty:
            raise _Retryable(
                "timeout", "no app-server message before the deadline"
            ) from None
        if message is None:
            self.inbox.put(None)
            raise _Retryable("codex_exited", self.tail())
        return message

    def request(self, method, params, deadline):
        self.next_id += 1
        ident = self.next_id
        self.send(dict(id=ident, method=method, params=params))
        held = []
        try:
            while True:
                message = self.next(deadline)
                if message.get("id") == ident and "method" not in message:
                    if "error" in message:
                        raise _Fatal(
                            "codex_protocol",
                            f"{method}: {json.dumps(message['error'])[:500]}",
                        )
                    return message.get("result")
                held.append(message)
        finally:
            self.backlog.extendleft(reversed(held))

    def notify(self, method, params=None):
        self.send(dict(method=method, params=params or {}))

    def respond(self, ident, result=None, error=None):
        value = dict(id=ident)
        if error is not None:
            value["error"] = error
        else:
            value["result"] = result
        self.send(value)

    def tail(self) -> str:
        return "\n".join(self.stderr)[-2000:]

    def close(self):
        try:
            self.proc.stdin.close()
        except (OSError, ValueError):
            pass
        try:
            self.proc.terminate()
            self.proc.wait(timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            self.proc.kill()
            self.proc.wait(timeout=10)


# -- client ------------------------------------------------------------------


class CodexAppServerClient(ChatClient):
    """ChatClient whose last hop is one Codex app-server turn per request."""

    controller_context_provider = "codex-app-server"

    def __init__(
        self,
        profile,
        api_key=None,
        *,
        settings: CodexSettings | None = None,
        extra_config=(),
        server_factory=AppServer,
        clock=time.monotonic,
        wall_clock=time.time,
        **kwargs,
    ):
        if profile.provider != "codex-app-server":
            raise ValueError("CodexAppServerClient needs a codex-app-server profile")
        self.profile = profile
        self._key = None
        self.sleep = kwargs.get("sleep", time.sleep)
        self.backoff = tuple(kwargs.get("backoff", (10, 30, 90)))
        self.url = "codex-app-server"
        self.settings = settings or CodexSettings.from_profile(profile)
        self.extra_config = tuple(extra_config)
        self.server_factory = server_factory
        self.clock = clock
        self.wall_clock = wall_clock
        self.quota_wait_seconds = 0.0
        self.quota_waits = []
        self.codex_user_agent = None

    @property
    def response_format(self) -> str:
        return RESPONSE_FORMAT

    def _start(self):
        home = self.settings.home
        for path in (home / "home", home / "work"):
            path.mkdir(mode=0o700, parents=True, exist_ok=True)
        server = self.server_factory(
            codex_arguments(self.settings, self.extra_config),
            codex_environment(self.settings),
            home / "work",
        )
        return server

    def _initialize(self, server, deadline):
        result = server.request(
            "initialize",
            dict(
                clientInfo=dict(name="agentbench", version=TRANSPORT),
                capabilities=dict(experimentalApi=True),
            ),
            deadline,
        )
        server.notify("initialized")
        # e.g. "agentbench/0.163.0 (...)": the Codex version that sent it.
        self.codex_user_agent = (result or {}).get("userAgent")

    def _send(self, prepared):
        while True:
            try:
                return self._exchange(prepared)
            except _QuotaExhausted as error:
                self._wait_for_quota(error)

    def _wait_for_quota(self, error):
        now = self.wall_clock()
        resets = [t for t in (error.resets_at,) if isinstance(t, (int, float))]
        wait = (
            max(min(resets) - now + QUOTA_MARGIN_SECONDS, QUOTA_MARGIN_SECONDS)
            if resets
            else QUOTA_POLL_SECONDS
        )
        wait = min(wait, QUOTA_POLL_SECONDS * 8, self.settings.quota_recheck_seconds)
        if self.quota_wait_seconds + wait > self.settings.quota_wait_max_seconds:
            raise _Fatal("usage_limit", error.detail)
        self.quota_waits.append(
            dict(
                started_epoch=round(now, 3),
                seconds=round(wait, 3),
                resets_at=error.resets_at,
                detail=error.detail[:300],
            )
        )
        self.sleep(wait)
        self.quota_wait_seconds += wait

    def _exchange(self, prepared):
        plan = request_plan(prepared.body)
        deadline = self.clock() + self.profile.timeout_seconds
        server = self._start()
        try:
            self._initialize(server, deadline)
            started = server.request(
                "thread/start",
                dict(
                    model=plan["model"],
                    cwd=str(self.settings.home / "work"),
                    approvalPolicy="never",
                    sandbox="read-only",
                    baseInstructions=plan["base_instructions"],
                    developerInstructions=None,
                    dynamicTools=plan["dynamic_tools"],
                    ephemeral=True,
                    experimentalRawEvents=True,
                ),
                deadline,
            )
            thread = started["thread"]["id"]
            model = started.get("model") or plan["model"]
            if plan["items"]:
                server.request(
                    "thread/inject_items", dict(threadId=thread, items=plan["items"]),
                    deadline,
                )
            turn_params = dict(threadId=thread, input=[])
            if plan["effort"] is not None:
                turn_params["effort"] = plan["effort"]
            turn = server.request("turn/start", turn_params, deadline)["turn"]["id"]
            try:
                return self._collect(server, thread, turn, model, deadline)
            except _QuotaExhausted as error:
                if error.resets_at is None:
                    error.resets_at = self._read_reset(server)
                raise
        finally:
            server.close()

    def _read_reset(self, server):
        try:
            limits = server.request(
                "account/rateLimits/read", None, self.clock() + 30
            )
        except (_Retryable, _Fatal):
            return None
        return _earliest_reset((limits or {}).get("rateLimits"))

    def _collect(self, server, thread, turn, model, deadline):
        items, usage, response_id, warnings = [], None, None, []
        limits = None
        while True:
            message = server.next(deadline)
            method = message.get("method")
            params = message.get("params") or {}
            if "id" in message and method:
                # A server request (tool call, user input, approval): never
                # answered with a result; the turn is stopped below.
                if method in ("item/tool/call", "item/tool/requestUserInput"):
                    continue
                server.respond(
                    message["id"],
                    error=dict(code=-32601, message="not available in agentbench"),
                )
                continue
            if params.get("turnId") not in (None, turn):
                continue
            if method == "rawResponseItem/completed":
                # Codex's own turn bookkeeping; it never goes upstream.
                item = dict(params["item"])
                item.pop("internal_chat_message_metadata_passthrough", None)
                items.append(item)
            elif method == "rawResponse/completed":
                usage, response_id = params.get("usage"), params.get("responseId")
                break
            elif method == "account/rateLimits/updated":
                limits = params.get("rateLimits")
            elif method == "model/rerouted":
                model = params.get("toModel") or params.get("model") or model
                warnings.append(f"model_rerouted:{model}")
            elif method == "error":
                if params.get("willRetry"):
                    warnings.append("codex_retry")
                    continue
                failure = classify_error(params.get("error") or {})
                if isinstance(failure, _QuotaExhausted):
                    failure.resets_at = _earliest_reset(limits)
                raise failure
            elif method == "turn/completed":
                status = (params.get("turn") or {}).get("status")
                if status == "completed" and items:
                    break
                error = (params.get("turn") or {}).get("error") or {}
                failure = classify_error(error) if error else _Retryable(
                    "codex_turn_" + str(status), server.tail()
                )
                if isinstance(failure, _QuotaExhausted):
                    failure.resets_at = _earliest_reset(limits)
                raise failure
        interrupted = True
        try:
            server.request(
                "turn/interrupt",
                dict(threadId=thread, turnId=turn),
                min(deadline, self.clock() + 10),
            )
        except (_Retryable, _Fatal):
            # A text answer may already have completed the turn.
            interrupted = False
        message, finish = to_chat_message(items)
        value = dict(
            object="codex.app_server.turn",
            model=model,
            choices=[dict(index=0, message=message, finish_reason=finish)],
            usage=to_chat_usage(usage),
            codex=dict(
                transport=TRANSPORT,
                codex_user_agent=self.codex_user_agent,
                thread_id=thread,
                turn_id=turn,
                response_id=response_id,
                output_items=items,
                interrupted=interrupted,
                warnings=warnings,
                rate_limits=limits,
                quota_waits=list(self.quota_waits),
            ),
        )
        raw = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()
        return value, raw, 200

    def account_status(self) -> dict:
        """Login, plan and usage windows of this Codex home (no model call)."""
        deadline = self.clock() + 120
        server = self._start()
        try:
            self._initialize(server, deadline)
            account = server.request("account/read", dict(refreshToken=False), deadline)
            limits = server.request("account/rateLimits/read", None, deadline)
        finally:
            server.close()
        login = (account or {}).get("account") or {}
        return dict(
            codex_user_agent=self.codex_user_agent,
            account_type=login.get("type"),
            plan_type=login.get("planType"),
            rate_limits=(limits or {}).get("rateLimits"),
        )


def wait_for_episode_headroom(
    profile, *, log=print, client=None, sleep=time.sleep, wall_clock=time.time
):
    """Before an episode starts (no simulator yet), wait until the login's
    usage windows leave ``episode_headroom_percent`` free, so an episode rarely
    has to wait for a reset while its simulator is up."""
    client = client or CodexAppServerClient(profile)
    headroom = client.settings.episode_headroom_percent
    while True:
        try:
            limits = client.account_status().get("rate_limits") or {}
        except Exception as error:  # the episode itself will report a real failure
            category = getattr(error, "category", None) or type(error).__name__
            log(f"    codex usage check failed ({category}); starting the episode")
            return None
        windows = [
            w for w in (limits.get("primary"), limits.get("secondary"))
            if isinstance(w, dict)
        ]
        used = [w.get("usedPercent", 0) for w in windows]
        full = [w for w in windows if w.get("usedPercent", 0) > 100 - headroom]
        if not full:
            return dict(used_percent=used)
        resets = [
            w["resetsAt"] for w in full if isinstance(w.get("resetsAt"), (int, float))
        ]
        wait = (
            max(resets) - wall_clock() + QUOTA_MARGIN_SECONDS
            if resets
            else QUOTA_POLL_SECONDS
        )
        wait = min(max(wait, QUOTA_MARGIN_SECONDS), QUOTA_POLL_SECONDS * 8)
        log(
            f"    codex usage {used}% leaves under {headroom}% free; "
            f"waiting {wait / 3600:.1f} h before the next episode"
        )
        sleep(wait)


def _earliest_reset(limits):
    if not isinstance(limits, dict):
        return None
    times = []
    for window in (limits.get("primary"), limits.get("secondary")):
        if isinstance(window, dict) and window.get("usedPercent", 0) >= 100:
            if isinstance(window.get("resetsAt"), (int, float)):
                times.append(window["resetsAt"])
    return max(times) if times else None
