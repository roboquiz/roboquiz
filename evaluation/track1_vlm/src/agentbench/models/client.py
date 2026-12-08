"""OpenAI-compatible chat client with explicit output length and safe retries.

A model call never moves the robot, so failed calls are retried: connection
errors, timeouts, HTTP 408/409/425/429/5xx, malformed bodies and interrupted
streams. Client errors such as 400/401/403/404/422 are not retried. Output
length is always sent explicitly (``max_tokens`` by default) because proxy
defaults can be small; temperature and reasoning effort are sent only when the
profile sets them. Error text never contains the API key.
"""

from __future__ import annotations

import copy
import hashlib
import http.client
import json
import logging
import re
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

from ..config import ModelProfile, redact
from ..image_transport import prepare_image_transport
from .sse import SSECollector, StreamError

RETRYABLE_STATUS = {408, 409, 425, 429}
DEFAULT_BACKOFF = (10.0, 30.0, 90.0)
MAX_BODY_BYTES = 64 * 1024 * 1024
LOGGER = logging.getLogger(__name__)


class ModelUnavailable(RuntimeError):
    """The model could not produce an answer after the allowed attempts."""

    def __init__(self, category: str, attempts: list[dict], detail: str = ""):
        super().__init__(f"{category}: {detail}" if detail else category)
        self.category = category
        self.attempts = attempts
        self.detail = detail


class _Retryable(Exception):
    def __init__(self, category, detail="", status=None):
        super().__init__(category)
        self.category, self.detail, self.status = category, detail, status


# A plan's usage limit (MiniMax Token Plan 5-hour window, code 2056; OpenAI-style insufficient_quota) comes back
# as HTTP 429. It is not a transport failure: wait and re-check every QUOTA_RECHECK_SECONDS without spending a
# retry. The profile caps total waiting (8 days by default; null = indefinitely); the harness leaves
# quota_wait_seconds out of the wall budget.
QUOTA_RECHECK_SECONDS = 600
QUOTA_MARKERS = ("(2056)", "Token Plan", "用量上限", "insufficient_quota", "usage limit", "quota exceeded",
                 "exceeded your current quota")
# An account without balance waits the same way until it is topped up, instead of failing every episode at once
# (a 402 otherwise burns every retry of every episode within minutes).
# Any HTTP 402 counts: Payment Required is about the account, never about the request.
BALANCE_MARKERS = ("insufficient_balance", "insufficient balance", "(1008)")


def is_quota_exhausted(error) -> bool:
    detail = str(getattr(error, "detail", "") or "").lower()
    status = getattr(error, "status", None)
    return (status == 429 and any(m.lower() in detail for m in QUOTA_MARKERS)) or (
        status == 402)


class _Fatal(Exception):
    def __init__(self, category, detail="", status=None):
        super().__init__(category)
        self.category, self.detail, self.status = category, detail, status


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


@dataclass
class Completion:
    message: dict
    finish_reason: str | None
    usage: dict
    response_model: str | None
    request_sha256: str
    attempts: list[dict] = field(default_factory=list)
    latency_seconds: float = 0.0
    warnings: list[str] = field(default_factory=list)
    stream_metadata: dict | None = None
    image_audit: dict | None = None

    @property
    def tool_calls(self) -> list[dict]:
        return list(self.message.get("tool_calls") or [])

    @property
    def truncated(self) -> bool:
        return self.finish_reason == "length"


def normalize_usage(usage) -> dict:
    if not isinstance(usage, dict):
        return {}
    result = {
        key: usage[key]
        for key in ("prompt_tokens", "completion_tokens", "total_tokens")
        if type(usage.get(key)) is int and usage[key] >= 0
    }
    details = usage.get("completion_tokens_details")
    if isinstance(details, dict) and type(details.get("reasoning_tokens")) is int:
        result["reasoning_tokens"] = details["reasoning_tokens"]
    cached = usage.get("prompt_tokens_details")
    if isinstance(cached, dict) and type(cached.get("cached_tokens")) is int:
        result["cached_tokens"] = cached["cached_tokens"]
    return result


def normalize_message(message) -> dict:
    if not isinstance(message, dict):
        raise _Retryable("malformed_response", "assistant message is not an object")
    result = dict(role="assistant", content=message.get("content"))
    reasoning = message.get("reasoning_content", message.get("reasoning"))
    if isinstance(reasoning, str) and reasoning:
        result["reasoning_content"] = reasoning
    calls = []
    for order, call in enumerate(message.get("tool_calls") or []):
        function = call.get("function") if isinstance(call, dict) else None
        if not isinstance(function, dict) or not isinstance(function.get("name"), str):
            raise _Retryable("malformed_response", "tool call without a function name")
        arguments = function.get("arguments", "")
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments, ensure_ascii=False)
        calls.append(
            dict(
                id=call.get("id") or f"call_{order}",
                type="function",
                function=dict(name=function["name"], arguments=arguments),
            )
        )
    if calls:
        result["tool_calls"] = calls
    return result


def _digest(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


@dataclass
class Prepared:
    """One request exactly as it will be sent: body, compact wire and image audit."""

    body: dict
    wire: bytes
    image_audit: dict
    source_sha256: str


def compact_wire(body) -> bytes:
    return json.dumps(
        body, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode("utf-8")


class ChatClient:
    """Send chat completions; optional observers see every request boundary.

    An observer may implement ``dispatched()``, ``responded(raw, http_status,
    response_model, response_format)`` and ``failed(category, http_status,
    raw)``. The controller-context archive uses these to keep the exact wire
    and raw response bytes for later context restoration.
    """

    def __init__(
        self,
        profile: ModelProfile,
        api_key: str | None,
        *,
        sleep=time.sleep,
        backoff=DEFAULT_BACKOFF,
        opener=None,
        fallback_api_key: str | None = None,
    ):
        if profile.provider != "openai-compatible":
            raise ValueError("ChatClient needs an openai-compatible profile")
        self.profile = profile
        self._key = api_key
        self._keys = [api_key] + ([fallback_api_key] if fallback_api_key else [])
        self._active = 0
        self._exhausted_at = {}
        self.key_switches = []
        self.sleep = sleep
        self.backoff = tuple(backoff)
        self.url = profile.base_url.rstrip("/") + "/chat/completions"
        self.quota_wait_seconds = 0.0
        self.quota_waits = []
        self.quota_recheck_seconds = QUOTA_RECHECK_SECONDS
        self.opener = opener or urllib.request.build_opener(
            urllib.request.ProxyHandler({}), _NoRedirect()
        )

    @property
    def response_format(self) -> str:
        return "openai-chat-sse.v3" if self.profile.transport == "sse" else "json"

    def payload(self, messages, *, tools=None, tool_choice=None) -> dict:
        profile = self.profile
        if profile.assistant_content_null_as_empty:
            # Some gateways require explicit string content for reasoning-only
            # assistant turns. Preserve reasoning and tool history without mutating input.
            messages = [
                dict(message, content="")
                if (isinstance(message, dict)
                    and message.get("role") == "assistant"
                    and message.get("content") is None
                    and not message.get("tool_calls"))
                else message
                for message in messages
            ]
        body = dict(model=profile.model, messages=messages)
        body[profile.output_token_field] = profile.max_output_tokens
        if profile.temperature is not None:
            body["temperature"] = profile.temperature
        if profile.reasoning_effort is not None:
            body["reasoning_effort"] = profile.reasoning_effort
        if profile.extra_body:
            body.update(copy.deepcopy(profile.extra_body))
        if tools:
            body["tools"] = tools
            body["tool_choice"] = tool_choice or "auto"
            body["parallel_tool_calls"] = False
        if profile.transport == "sse":
            body["stream"] = True
            body["stream_options"] = dict(include_usage=True)
        else:
            body["stream"] = False
        return body

    def prepare(self, messages, *, tools=None, tool_choice=None) -> Prepared:
        """Encode images once as JPEG and serialise the exact request wire."""
        source_sha256 = _digest(
            self.payload(messages, tools=tools, tool_choice=tool_choice)
        )
        transported, audit = prepare_image_transport(
            dict(messages=messages),
            dict(
                image_transport=dict(format="jpeg", quality=self.profile.image_quality)
            ),
        )
        body = self.payload(
            transported["messages"], tools=tools, tool_choice=tool_choice
        )
        return Prepared(
            body=body,
            wire=compact_wire(body),
            image_audit=audit,
            source_sha256=source_sha256,
        )

    def _redact(self, text) -> str:
        return redact(str(text), getattr(self, "_keys", [self._key]))

    def _send(self, prepared: Prepared):
        """Return ``(value, raw_bytes, http_status)`` or raise _Retryable/_Fatal."""
        stream = prepared.body["stream"]
        request = urllib.request.Request(
            self.url,
            data=prepared.wire,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Accept": "text/event-stream" if stream else "application/json",
                **({"Authorization": f"Bearer {self._key}"} if self._key else {}),
            },
        )
        try:
            response = self.opener.open(request, timeout=self.profile.timeout_seconds)
        except urllib.error.HTTPError as error:
            status = error.code
            # Close even when a control deadline interrupts error-body reads.
            # An exception traceback may otherwise retain HTTPError and its fp.
            with error:
                try:
                    text = error.read(4096).decode("utf-8", "replace")
                except Exception:
                    text = ""
            text = self._redact(text)
            if status in RETRYABLE_STATUS or status >= 500:
                raise _Retryable(f"http_{status}", text, status) from None
            raise _Fatal(f"http_{status}", text, status) from None
        except (urllib.error.URLError, ConnectionError, OSError) as error:
            reason = getattr(error, "reason", error)
            category = (
                "timeout"
                if isinstance(reason, (socket.timeout, TimeoutError))
                else "connection"
            )
            raise _Retryable(category, self._redact(reason)) from None
        status = getattr(response, "status", 200)
        chunks = []
        with response:
            try:
                if stream:
                    collector = SSECollector()
                    total = 0
                    while True:
                        line = response.readline()
                        if not line:
                            break
                        chunks.append(line)
                        total += len(line)
                        if total > MAX_BODY_BYTES:
                            raise _Retryable("response_too_large", "", status)
                        collector.feed(line)
                    collector.close()
                    try:
                        return collector.result(), b"".join(chunks), status
                    except StreamError as error:
                        raise _Retryable(error.category, "", status) from None
                raw = response.read(MAX_BODY_BYTES + 1)
            except (http.client.HTTPException, ConnectionError, OSError) as error:
                category = (
                    "timeout"
                    if isinstance(error, (socket.timeout, TimeoutError))
                    else "stream_interrupted"
                )
                raise _Retryable(category, self._redact(error), status) from None
            except StreamError as error:
                raise _Retryable(error.category, "", status) from None
        if len(raw) > MAX_BODY_BYTES:
            raise _Retryable("response_too_large", "", status)
        try:
            value = json.loads(raw)
        except ValueError:
            raise _Retryable("malformed_response", "body is not JSON", status) from None
        if not isinstance(value, dict):
            raise _Retryable("malformed_response", "body is not an object", status)
        if value.get("error"):
            raise _Retryable(
                "provider_error",
                self._redact(json.dumps(value["error"])[:2000]),
                status,
            )
        return value, raw, status

    def _send_waiting_for_quota(self, prepared):
        """``_send``, but a usage limit waits for the plan window instead of failing the request."""
        waited_before = self.quota_wait_seconds
        while True:
            try:
                result = self._send(prepared)
                if self.quota_wait_seconds > waited_before:
                    LOGGER.warning("quota_recovered waited_seconds=%.0f", self.quota_wait_seconds - waited_before)
                return result
            except (_Retryable, _Fatal) as error:
                if not is_quota_exhausted(error):
                    raise
                if len(self._keys) > 1:
                    # Two keys: switch at once to the other key unless it was exhausted within the last
                    # re-check interval; when both are exhausted, wait, then start again from the first key.
                    now = time.time()
                    self._exhausted_at[self._active] = now
                    other = 1 - self._active
                    if now - self._exhausted_at.get(other, float("-inf")) >= self.quota_recheck_seconds:
                        self._use_key(other, str(error.detail)[:200])
                        continue
                wait = self.quota_recheck_seconds
                limit = self.profile.quota_wait_max_seconds
                if limit is not None and self.quota_wait_seconds + wait > limit:
                    raise _Fatal("usage_limit", error.detail, error.status) from None
                self.quota_waits.append(dict(started_epoch=round(time.time(), 3), seconds=wait,
                                             detail=str(error.detail)[:300]))
                LOGGER.warning("quota_wait http_status=%s total_waited_seconds=%.0f retry_in_seconds=%s",
                               error.status, self.quota_wait_seconds, wait)
                self.sleep(wait)
                self.quota_wait_seconds += wait
                if len(self._keys) > 1 and self._active != 0:
                    self._use_key(0, "re-check the first key after a wait")

    def _use_key(self, index, reason):
        self._active, self._key = index, self._keys[index]
        LOGGER.warning("quota_key_switch to=%s", "fallback" if index else "primary")
        self.key_switches.append(dict(epoch=round(time.time(), 3), to="fallback" if index else "primary",
                                      reason=reason))

    def complete(
        self, messages, *, tools=None, tool_choice=None, observer=None
    ) -> Completion:
        return self.send(
            self.prepare(messages, tools=tools, tool_choice=tool_choice), observer
        )

    def send(self, prepared: Prepared, observer=None) -> Completion:
        request_sha256 = hashlib.sha256(prepared.wire).hexdigest()
        attempts = []
        notify = (
            (lambda name, *a, **k: getattr(observer, name)(*a, **k))
            if observer
            else (lambda *a, **k: None)
        )
        notify("dispatched")
        for attempt in range(self.profile.retries + 1):
            started = time.monotonic()
            try:
                value, raw, status = self._send_waiting_for_quota(prepared)
                choices = value.get("choices")
                if not isinstance(choices, list) or not choices:
                    raise _Retryable("malformed_response", "no choices", status)
                choice = choices[0]
                message = normalize_message(choice.get("message"))
            except _Fatal as error:
                attempts.append(
                    dict(
                        attempt=attempt,
                        category=error.category,
                        retryable=False,
                        seconds=round(time.monotonic() - started, 3),
                    )
                )
                notify("failed", error.category, error.status, None)
                raise ModelUnavailable(error.category, attempts, error.detail) from None
            except _Retryable as error:
                attempts.append(
                    dict(
                        attempt=attempt,
                        category=error.category,
                        retryable=True,
                        seconds=round(time.monotonic() - started, 3),
                    )
                )
                if attempt >= self.profile.retries:
                    notify("failed", error.category, error.status, None)
                    raise ModelUnavailable(
                        error.category, attempts, error.detail
                    ) from None
                self.sleep(self.backoff[min(attempt, len(self.backoff) - 1)])
                continue
            latency = time.monotonic() - started
            attempts.append(
                dict(attempt=attempt, category="ok", seconds=round(latency, 3))
            )
            response_model = value.get("model")
            notify(
                "responded",
                raw,
                status,
                response_model or self.profile.model,
                self.response_format,
            )
            warnings = []
            if isinstance(response_model, str) and response_model != self.profile.model:
                if self.profile.model.split("/")[-1] != response_model:
                    warnings.append(f"response_model_differs:{response_model}")
            audit = prepared.image_audit
            return Completion(
                message=message,
                finish_reason=choice.get("finish_reason"),
                usage=normalize_usage(value.get("usage")),
                response_model=response_model,
                request_sha256=request_sha256,
                attempts=attempts,
                latency_seconds=latency,
                warnings=warnings,
                stream_metadata=value.get("stream_metadata"),
                image_audit=dict(
                    image_count=audit["image_count"],
                    transmitted_encoded_bytes=audit.get("transmitted_encoded_bytes", 0),
                    quality=audit["quality"],
                ),
            )
        raise AssertionError("unreachable")


_NEXT_CALL = re.compile(r"(?:First|Next) call:\s*(\{.*\})\s*$", re.S)


def _latest_next_call(messages) -> dict | None:
    """Find the controller's most recent ``next_call`` in the conversation."""
    for message in reversed(messages):
        content = message.get("content")
        if not isinstance(content, str):
            continue
        if message.get("role") == "tool":
            try:
                packet = json.loads(content)
            except ValueError:
                continue
            for holder in (
                packet,
                packet.get("result") if isinstance(packet, dict) else None,
            ):
                if isinstance(holder, dict) and isinstance(
                    holder.get("next_call"), dict
                ):
                    return holder["next_call"]
        match = _NEXT_CALL.search(content)
        if match:
            try:
                return json.loads(match.group(1))
            except ValueError:
                continue
    return None


def _latest_packet(messages) -> dict | None:
    """The latest robodojo observation packet returned to the model."""
    for message in reversed(messages):
        if message.get("role") != "tool" or not isinstance(message.get("content"), str):
            continue
        try:
            value = json.loads(message["content"])
        except ValueError:
            continue
        packet = value.get("result") if isinstance(value, dict) else None
        if isinstance(packet, dict) and "request_id" in packet:
            return packet
    return None


class ScriptedClient:
    """Replays a fixed script; used for zero-API smoke tests and unit tests.

    Entries with ``"vqa": true`` answer every request that has no tools.
    Other entries are consumed in order by tool-bearing (harness) requests.
    A tool call whose ``arguments`` is ``"$NEXT_CALL"`` receives the latest
    ``next_call`` arguments from the conversation (minus its ``tool`` key).
    ``{"$act": {...}}`` becomes a robodojo_act call on the latest observation:
    its ``observation_path`` plus a response with the current ``request_id``.
    An entry with ``"repeat": true`` is never consumed: it answers every later
    harness request (a smoke test then runs until a native limit or a budget).
    """

    def __init__(self, profile: ModelProfile):
        if profile.provider != "scripted":
            raise ValueError("ScriptedClient needs a scripted profile")
        self.profile = profile
        self.vqa, self.steps = [], []
        for entry in profile.script:
            entry = copy.deepcopy(dict(entry))
            (self.vqa if entry.pop("vqa", False) else self.steps).append(entry)
        self.calls = 0

    response_format = "json"

    def prepare(self, messages, *, tools=None, tool_choice=None) -> Prepared:
        body = dict(model=self.profile.model, messages=messages, stream=False)
        if tools:
            body.update(tools=tools, tool_choice=tool_choice or "auto")
        audit = dict(
            image_count=0, transmitted_encoded_bytes=0, quality=None, images=[]
        )
        return Prepared(
            body=body,
            wire=compact_wire(body),
            image_audit=audit,
            source_sha256=_digest(body),
        )

    def complete(
        self, messages, *, tools=None, tool_choice=None, observer=None
    ) -> Completion:
        return self.send(
            self.prepare(messages, tools=tools, tool_choice=tool_choice), observer
        )

    def send(self, prepared: Prepared, observer=None) -> Completion:
        self.calls += 1
        messages, tools = prepared.body["messages"], prepared.body.get("tools")
        if observer is not None:
            observer.dispatched()
        if not tools:
            if not self.vqa:
                raise ModelUnavailable("script_has_no_vqa_answer", [])
            entry = copy.deepcopy(self.vqa[0])
        else:
            if not self.steps:
                if observer is not None:
                    observer.failed("script_exhausted", None, None)
                raise ModelUnavailable("script_exhausted", [])
            entry = (copy.deepcopy(self.steps[0]) if self.steps[0].get("repeat")
                     else self.steps.pop(0))
            entry.pop("repeat", None)
        finish = entry.pop(
            "finish_reason", "tool_calls" if entry.get("tool_calls") else "stop"
        )
        for order, call in enumerate(entry.get("tool_calls") or []):
            call.setdefault("id", f"call_{self.calls}_{order}")
            function = call.setdefault("function", {})
            if function.get("arguments") == "$NEXT_CALL":
                next_call = dict(_latest_next_call(messages) or {})
                next_call.pop("tool", None)
                function["arguments"] = next_call
            elif (
                isinstance(function.get("arguments"), dict)
                and "$act" in function["arguments"]
            ):
                packet = _latest_packet(messages) or {}
                function["arguments"] = dict(
                    observation_path=packet.get("observation_path"),
                    response=dict(
                        function["arguments"]["$act"],
                        request_id=packet.get("request_id"),
                    ),
                )
        message = normalize_message(dict(entry, role="assistant"))
        if observer is not None:
            raw = compact_wire(
                dict(
                    model=self.profile.model,
                    choices=[dict(index=0, message=message, finish_reason=finish)],
                )
            )
            observer.responded(raw, 200, self.profile.model, "json")
        return Completion(
            message=message,
            finish_reason=finish,
            usage={},
            response_model=self.profile.model,
            request_sha256=hashlib.sha256(prepared.wire).hexdigest(),
            attempts=[dict(attempt=0, category="ok", seconds=0.0)],
        )


def make_client(profile: ModelProfile, api_key: str | None, **kwargs):
    if profile.provider == "scripted":
        return ScriptedClient(profile)
    if profile.provider == "codex-app-server":
        from .codex_app_server import CodexAppServerClient

        return CodexAppServerClient(profile, **kwargs)
    if profile.provider == "openai-responses":
        from .openai_responses import OpenAIResponsesClient

        return OpenAIResponsesClient(profile, api_key, **kwargs)
    if profile.provider == "python":
        from .adapter import PythonAdapterClient

        return PythonAdapterClient(profile, api_key)
    return ChatClient(profile, api_key, **kwargs)
