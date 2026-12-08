"""Official OpenAI Responses API transport (API key instead of a Codex login).

GPT-6 models accept function tools together with reasoning effort only on
``/v1/responses``. The harness builds every request exactly as for a
chat-completions model (system prompt, tools, projected history, JPEG images);
``prepare`` and the archived wire are unchanged. Only the last hop differs, and
it is the same conversion the Codex transport uses:

* the chat body becomes Responses ``instructions`` + input items
  (``codex_app_server.to_responses``), tools become function tools,
  ``parallel_tool_calls`` is off and nothing is stored server-side;
* the model's own output items, encrypted reasoning included, come back in the
  assistant message's reasoning wrapper and are replayed on the next request,
  so the model keeps its reasoning across turns as it did through Codex.

The raw response kept by the controller-context archive is a chat-shaped JSON
object with a ``responses`` envelope (``object = openai.responses.turn``) that
the archive recognises as provider-owned opaque ciphertext, exactly like the
Codex envelope.
"""

from __future__ import annotations

import json
import time
import urllib.request

from ..config import ModelProfile
from .client import DEFAULT_BACKOFF, ChatClient, _NoRedirect, _Retryable
from .codex_app_server import to_chat_message, to_responses

TRANSPORT = "agentbench.openai-responses.v1"
RESPONSE_FORMAT = "json"


def to_function_tools(tools) -> list[dict]:
    result = []
    for tool in tools or []:
        if tool.get("type") != "function":
            raise ValueError("Only function tools can be sent to the Responses API")
        function = tool["function"]
        result.append(
            dict(
                type="function",
                name=function["name"],
                description=function.get("description") or "",
                parameters=function.get("parameters")
                or dict(type="object", properties={}),
                strict=False,
            )
        )
    return result


def _normalise_items(items) -> list[dict]:
    """Drop empty ``content`` from reasoning items (replay accepts both shapes)."""
    out = []
    for item in items or []:
        item = dict(item)
        if item.get("type") == "reasoning" and item.get("content") in ([], None):
            item.pop("content", None)
        out.append(item)
    return out


def to_chat_usage(usage) -> dict:
    if not isinstance(usage, dict):
        return {}
    return dict(
        prompt_tokens=usage.get("input_tokens"),
        completion_tokens=usage.get("output_tokens"),
        total_tokens=usage.get("total_tokens"),
        prompt_tokens_details=dict(
            cached_tokens=(usage.get("input_tokens_details") or {}).get("cached_tokens")
        ),
        completion_tokens_details=dict(
            reasoning_tokens=(usage.get("output_tokens_details") or {}).get(
                "reasoning_tokens"
            )
        ),
    )


class OpenAIResponsesClient(ChatClient):
    """ChatClient whose last hop is one stateless ``POST /v1/responses``."""

    controller_context_provider = "openai-responses"

    def __init__(self, profile: ModelProfile, api_key, *, sleep=time.sleep,
                 backoff=DEFAULT_BACKOFF, opener=None):
        if profile.provider != "openai-responses":
            raise ValueError("OpenAIResponsesClient needs an openai-responses profile")
        self.profile = profile
        self._key = api_key
        self.sleep = sleep
        self.backoff = tuple(backoff)
        self.url = profile.base_url.rstrip("/") + "/responses"
        proxy = (profile.responses or {}).get("proxy")
        self.opener = opener or urllib.request.build_opener(
            urllib.request.ProxyHandler({"https": proxy, "http": proxy} if proxy else {}),
            _NoRedirect(),
        )
        self.quota_wait_seconds = 0.0

    @property
    def response_format(self) -> str:
        return RESPONSE_FORMAT

    def payload(self, messages, *, tools=None, tool_choice=None) -> dict:
        body = super().payload(messages, tools=tools, tool_choice=tool_choice)
        body["stream"] = False  # the last hop is never a chat stream
        body.pop("stream_options", None)
        return body

    def responses_request(self, body) -> dict:
        if body.get("tool_choice") not in (None, "auto"):
            raise ValueError("Only tool_choice=auto is supported")
        instructions, items = to_responses(body["messages"])
        request = dict(model=body["model"], input=items, store=False,
                       include=["reasoning.encrypted_content"])
        if instructions:
            request["instructions"] = instructions
        if body.get("tools"):
            request["tools"] = to_function_tools(body["tools"])
            request["tool_choice"] = "auto"
            request["parallel_tool_calls"] = False
        if body.get("reasoning_effort") is not None:
            request["reasoning"] = dict(effort=body["reasoning_effort"])
        limit = body.get(self.profile.output_token_field)
        if limit:
            request["max_output_tokens"] = limit
        if body.get("temperature") is not None:
            request["temperature"] = body["temperature"]
        return request

    def _send(self, prepared):
        request = self.responses_request(prepared.body)
        wire = json.dumps(request, ensure_ascii=False, separators=(",", ":")).encode()
        chat_prepared = type(prepared)(body=dict(stream=False), wire=wire,
                                       image_audit=prepared.image_audit,
                                       source_sha256=prepared.source_sha256)
        value, _raw, status = super()._send(chat_prepared)
        state = value.get("status")
        items = _normalise_items(value.get("output"))
        if state != "completed":
            detail = json.dumps(value.get("incomplete_details") or value.get("error") or {})[:500]
            raise _Retryable("truncated" if "max_output_tokens" in detail else f"responses_{state}",
                             detail, status)
        if not items:
            raise _Retryable("malformed_response", "no output items", status)
        message, finish = to_chat_message(items)
        chat = dict(
            object="openai.responses.turn",
            model=value.get("model") or self.profile.model,
            choices=[dict(index=0, message=message, finish_reason=finish)],
            usage=to_chat_usage(value.get("usage")),
            responses=dict(
                transport=TRANSPORT,
                response_id=value.get("id"),
                status=state,
                service_tier=value.get("service_tier"),
                output_items=items,
            ),
        )
        raw = json.dumps(chat, ensure_ascii=False, separators=(",", ":")).encode()
        return chat, raw, status
