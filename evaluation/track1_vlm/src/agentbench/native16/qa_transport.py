"""One exact-wire QA transmission, with complete or partial private evidence.

No image conversion, generation overlay, retry, redirect, proxy discovery, tool
handler or simulator exists here. A successful transport does not certify that
the model followed the answer schema; that is the deterministic scorer's job.
"""

from __future__ import annotations

import copy
import hashlib
import http.client
import json
import math
import socket
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit

from ..config import ModelProfile
from ..gateway_stream import (
    CURRENT_SSE_FORMAT,
    MAX_RESPONSE_BYTES,
    SSE_FORMATS,
    StreamFailure,
    consume_sse,
    decode_saved_response,
)
from ..storage import fingerprint
from .protocol import finite_json, same_json, strict_json_loads

CODEX_QA_CATALOGUE_SHA256 = (
    "dd6c13ad80b24217402b755eb78a45c7b8837794e819e1b9fc0629041fbf8fdd"
)
# Only these reviewed model/catalogue byte pairs may reach the QA transport.
# A known catalogue for another model, a model prefix, or an edited catalogue
# is never an authority to relax the tool-free projection below.
CODEX_QA_CATALOGUE_SHA256_BY_MODEL = {
    "gpt-6.1-sol": CODEX_QA_CATALOGUE_SHA256,
    "gpt-6-luna": "6bb3b422341afe783d7d9211e93ca95f655e51ccb6c2b7542f4ea23b48f270f1",
}
CODEX_QA_EXTRA_CONFIG = ("project_doc_max_bytes=0", "mcp_servers={}")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class _ReadFailure(Exception):
    def __init__(self, category, raw):
        self.category = category
        self.raw = raw


def _result(response_format, *, raw=None, http_status=None, error=None, **extra):
    return dict(
        raw=raw,
        http_status=http_status,
        response_format=response_format,
        complete=error is None,
        error=error,
        **extra,
    )


def _accepted(accepted_models):
    if (
        type(accepted_models) is not list
        or not accepted_models
        or any(type(item) is not str or not item for item in accepted_models)
        or len(accepted_models) != len(set(accepted_models))
    ):
        raise ValueError("qa_transport_accepted_models_invalid")
    return list(accepted_models)


def decode_response(
    raw,
    *,
    http_status,
    response_format,
    complete,
    error,
    accepted_models,
):
    """Re-derive a saved provider response without trusting answer projections.

    Errors/partial bodies cannot be promoted to normal answers. Empty assistant
    content, length finishes and tool calls remain decoded provider results; no
    text repair, thought stripping or answer-format judgment is performed.
    """
    accepted = _accepted(accepted_models)
    if (
        type(http_status) is not int
        or not 200 <= http_status < 300
        or complete is not True
        or error is not None
    ):
        raise ValueError("qa_transport_response_not_complete")
    if response_format != "json" and response_format not in SSE_FORMATS:
        raise ValueError("qa_transport_response_format_unsupported")
    try:
        value = decode_saved_response(
            raw, response_format=response_format, accepted_models=accepted
        )
    except StreamFailure as failure:
        raise ValueError(failure.category) from None
    if value.get("model") not in accepted:
        raise ValueError("model_identity_mismatch")
    if value.get("error"):
        raise ValueError("qa_transport_provider_error")
    return value


def _read_raw(response):
    """Bound memory and retain bytes preceding every read failure."""
    raw = bytearray()
    reader = getattr(response, "read1", None) or response.read
    while True:
        try:
            chunk = reader(min(65536, MAX_RESPONSE_BYTES + 1 - len(raw)))
        except http.client.IncompleteRead as error:
            raw.extend(error.partial[: MAX_RESPONSE_BYTES + 1 - len(raw)])
            raise _ReadFailure("transport_interrupted", bytes(raw)) from None
        except (socket.timeout, TimeoutError):
            raise _ReadFailure("timeout", bytes(raw)) from None
        except (OSError, EOFError, http.client.HTTPException):
            raise _ReadFailure("transport_interrupted", bytes(raw)) from None
        if type(chunk) is not bytes:
            raise _ReadFailure("invalid_response_read", bytes(raw))
        if not chunk:
            if type(getattr(response, "length", None)) is int and response.length > 0:
                raise _ReadFailure("transport_interrupted", bytes(raw))
            return bytes(raw)
        raw.extend(chunk)
        if len(raw) > MAX_RESPONSE_BYTES:
            raise _ReadFailure("response_too_large", bytes(raw))


def preflight_profile(profile):
    """Pure local capability checks; no model/API or app-server is started."""
    if not isinstance(profile, ModelProfile):
        return dict(supported=False, error="qa_transport_profile_invalid")
    if (
        type(profile.timeout_seconds) not in (int, float)
        or not math.isfinite(profile.timeout_seconds)
        or profile.timeout_seconds <= 0
    ):
        return dict(
            supported=False,
            error="qa_transport_timeout_invalid",
            provider=profile.provider,
        )
    if profile.provider == "openai-compatible":
        try:
            endpoint = urlsplit(profile.base_url or "")
        except (ValueError, TypeError):
            return dict(
                supported=False,
                error="qa_transport_endpoint_invalid",
                provider=profile.provider,
            )
        valid = bool(
            endpoint.scheme in {"http", "https"}
            and endpoint.netloc
            and not any(
                (
                    endpoint.username,
                    endpoint.password,
                    endpoint.query,
                    endpoint.fragment,
                )
            )
        )
        return dict(
            supported=valid,
            error=None if valid else "qa_transport_endpoint_invalid",
            provider=profile.provider,
        )
    if profile.provider != "codex-app-server":
        return dict(
            supported=False,
            error="qa_transport_provider_unsupported",
            provider=profile.provider,
        )
    from ..models.codex_app_server import (
        CONFIG,
        FEATURES_OFF,
        CodexSettings,
        codex_arguments,
    )

    try:
        if profile.transport != "json" or any(
            value is not None
            for value in (
                profile.base_url,
                profile.key_env,
                profile.extra_body,
                profile.temperature,
                profile.max_output_tokens,
            )
        ):
            raise ValueError("codex_qa_profile_not_qualified")
        settings = CodexSettings.from_profile(profile)
        if settings.home.is_symlink() or settings.catalog.is_symlink():
            raise ValueError("codex_qa_symlink_configuration")
        catalog_raw = settings.catalog.read_bytes()
        qualified_sha256 = CODEX_QA_CATALOGUE_SHA256_BY_MODEL.get(profile.model)
        if qualified_sha256 is None or hashlib.sha256(catalog_raw).hexdigest() != qualified_sha256:
            raise ValueError("codex_qa_catalogue_not_qualified")
        catalog = strict_json_loads(catalog_raw.decode("utf-8"))
        entries = catalog.get("models")
        if not isinstance(entries, list) or len(entries) != 1:
            raise ValueError("codex_qa_catalogue_not_qualified")
        entry = entries[0]
        if (
            entry.get("slug") != profile.model
            or entry.get("experimental_supported_tools") != []
            or entry.get("shell_type") != "disabled"
            or entry.get("supports_search_tool") is not False
            or any(
                key in entry
                for key in (
                    "tool_mode",
                    "multi_agent",
                    "multi_agent_version",
                    "model_messages",
                )
            )
            or profile.reasoning_effort
            not in {row["effort"] for row in entry["supported_reasoning_levels"]}
        ):
            raise ValueError("codex_qa_catalogue_tools_not_empty")
        config = settings.home / "config.toml"
        if config.is_symlink():
            raise ValueError("codex_qa_home_config_not_qualified")
        raw = config.read_bytes() if config.exists() else None
        if raw is not None and any(
            line.strip() and not line.lstrip().startswith("#")
            for line in raw.decode("utf-8").splitlines()
        ):
            # A dedicated blank home configuration rules out user MCP servers,
            # provider overrides, instructions and hooks without exposing them.
            raise ValueError("codex_qa_home_config_not_qualified")
        config_dir = settings.home / "config.d"
        if (
            config_dir.is_symlink()
            or config_dir.exists()
            and (not config_dir.is_dir() or any(config_dir.iterdir()))
        ):
            raise ValueError("codex_qa_home_config_not_qualified")
        return dict(
            supported=True,
            error=None,
            provider=profile.provider,
            catalogue_sha256=qualified_sha256,
            qualified_model=entry["slug"],
            home_config_present=raw is not None,
            home_config_sha256=(
                hashlib.sha256(raw).hexdigest() if raw is not None else None
            ),
            startup_arguments=codex_arguments(settings, CODEX_QA_EXTRA_CONFIG),
            disabled_builtin_features=list(FEATURES_OFF),
            startup_config=[*CONFIG, *CODEX_QA_EXTRA_CONFIG],
            dynamic_tools=[],
            tool_handlers=[],
            automatic_retry=False,
        )
    except (OSError, ValueError, TypeError, KeyError, UnicodeError) as error:
        category = (
            str(error)
            if isinstance(error, ValueError) and str(error).startswith("codex_qa_")
            else "codex_qa_configuration_unavailable"
        )
        return dict(supported=False, error=category, provider=profile.provider)


def _codex_projection(body, wire, preflight):
    """Audit the isolated chat→RPC projection and the original declarations."""
    from ..models.codex_app_server import CONFIG, FEATURES_OFF, to_responses

    instructions, items = to_responses(copy.deepcopy(body["messages"]))
    return dict(
        schema="agentbench.native16.codex-qa-projection.v1",
        supported=preflight["supported"],
        capability_preflight=copy.deepcopy(preflight),
        source_request_sha256=hashlib.sha256(wire).hexdigest(),
        historical_messages_sha256=fingerprint(body["messages"]),
        original_tools_sha256=fingerprint(body.get("tools")),
        original_tools_declarations=copy.deepcopy(body.get("tools", [])),
        original_tool_choice=body.get("tool_choice"),
        model=body["model"],
        reasoning_effort=body.get("reasoning_effort"),
        base_instructions=instructions,
        input_items=items,
        dynamic_tools=[],
        disabled_builtin_features=list(FEATURES_OFF),
        startup_config=[*CONFIG, *CODEX_QA_EXTRA_CONFIG],
        registered_tool_handlers=[],
        app_server_started=False,
        model_calls=0,
    )


def request_projection(profile, body, *, wire):
    """Pure, re-derivable Codex projection of the exact frozen request bytes."""
    if profile.provider != "codex-app-server":
        raise ValueError("qa_transport_projection_provider_invalid")
    if type(wire) is not bytes or not same_json(
        strict_json_loads(wire.decode("utf-8")), body
    ):
        raise ValueError("qa_transport_projection_wire_mismatch")
    return _codex_projection(body, wire, preflight_profile(profile))


def verify_projection(profile, body, projection, *, wire):
    """Verify a saved Codex projection without trusting its self-reported flags."""
    if not isinstance(projection, dict):
        raise ValueError("codex_qa_projection_missing")
    expected = request_projection(profile, body, wire=wire)
    runtime = {"app_server_started", "model_calls", "thread_start", "turn_start"}
    if set(projection) - (set(expected) | runtime):
        raise ValueError("codex_qa_projection_extra_field")
    if not same_json(
        {key: value for key, value in projection.items() if key not in runtime},
        {key: value for key, value in expected.items() if key not in runtime},
    ):
        raise ValueError("codex_qa_projection_changed")
    started, calls = projection.get("app_server_started"), projection.get("model_calls")
    if (
        type(started) is not bool
        or type(calls) is not int
        or calls not in {0, 1}
        or calls
        and not started
    ):
        raise ValueError("codex_qa_projection_call_count_invalid")
    if not expected["supported"] and (started or calls):
        raise ValueError("codex_qa_unsupported_configuration_dispatched")
    if "thread_start" in projection:
        if not started:
            raise ValueError("codex_qa_projection_call_count_invalid")
        from ..models.codex_app_server import CodexSettings

        settings = CodexSettings.from_profile(profile)
        expected_thread = dict(
            model=body["model"],
            cwd=str(settings.home / "work"),
            approvalPolicy="never",
            sandbox="read-only",
            baseInstructions=expected["base_instructions"],
            developerInstructions=None,
            dynamicTools=[],
            ephemeral=True,
            experimentalRawEvents=True,
        )
        if not same_json(projection["thread_start"], expected_thread):
            raise ValueError("codex_qa_thread_projection_changed")
    turn = projection.get("turn_start")
    if turn is not None:
        if (
            not isinstance(turn, dict)
            or type(turn.get("threadId")) is not str
            or not turn["threadId"]
        ):
            raise ValueError("codex_qa_turn_projection_changed")
        expected_turn = dict(threadId=turn["threadId"], input=[])
        if body.get("reasoning_effort") is not None:
            expected_turn["effort"] = body["reasoning_effort"]
        if not same_json(turn, expected_turn) or "thread_start" not in projection:
            raise ValueError("codex_qa_turn_projection_changed")
    if calls == 1 and turn is None:
        raise ValueError("codex_qa_turn_projection_missing")
    if turn is not None and calls != 1:
        raise ValueError("codex_qa_projection_call_count_invalid")
    return True


def _codex_transmit(profile, body, wire, accepted, preflight):
    """One isolated Codex turn; no shared client changes or retry/quota loop."""
    from ..models.codex_app_server import (
        CodexAppServerClient,
        _Fatal,
        _QuotaExhausted,
        _Retryable,
    )

    try:
        projection = _codex_projection(body, wire, preflight)
    except (ValueError, TypeError, KeyError):
        return _result("json", error="codex_qa_history_projection_invalid")
    if not preflight["supported"]:
        return _result("json", error=preflight["error"], projection=projection)

    class Recorder:
        def __init__(self, server):
            self.server, self.events = server, []

        def request(self, method, params, deadline):
            self.events.append(
                dict(direction="request", method=method, params=copy.deepcopy(params))
            )
            value = self.server.request(method, params, deadline)
            self.events.append(
                dict(direction="result", method=method, result=copy.deepcopy(value))
            )
            return value

        def next(self, deadline):
            value = self.server.next(deadline)
            self.events.append(dict(direction="event", value=copy.deepcopy(value)))
            return value

        def notify(self, method, params=None):
            self.events.append(
                dict(direction="notify", method=method, params=copy.deepcopy(params))
            )
            return self.server.notify(method, params)

        def respond(self, ident, result=None, error=None):
            # The collector may reject unsupported RPC methods. It cannot send
            # a successful tool result, including the unavoidable input tool.
            if result is not None or error is None:
                raise ValueError("codex_qa_tool_execution_forbidden")
            self.events.append(
                dict(direction="rpc_error", id=ident, error=copy.deepcopy(error))
            )
            return self.server.respond(ident, error=error)

        def __getattr__(self, name):
            return getattr(self.server, name)

    client = CodexAppServerClient(profile, extra_config=CODEX_QA_EXTRA_CONFIG)
    server = None
    raw, status = None, None
    try:
        # Recheck mutable local config immediately before process creation.
        if preflight_profile(profile) != preflight:
            return _result(
                "json", error="codex_qa_configuration_changed", projection=projection
            )
        deadline = time.monotonic() + profile.timeout_seconds
        server = Recorder(client._start())
        projection["app_server_started"] = True
        client._initialize(server, deadline)
        thread_params = dict(
            model=body["model"],
            cwd=str(client.settings.home / "work"),
            approvalPolicy="never",
            sandbox="read-only",
            baseInstructions=projection["base_instructions"],
            developerInstructions=None,
            dynamicTools=[],
            ephemeral=True,
            experimentalRawEvents=True,
        )
        projection["thread_start"] = copy.deepcopy(thread_params)
        started = server.request("thread/start", thread_params, deadline)
        thread = started["thread"]["id"]
        model = started.get("model") or body["model"]
        if model not in accepted:
            raise ValueError("codex_qa_model_identity_mismatch")
        if projection["input_items"]:
            server.request(
                "thread/inject_items",
                dict(threadId=thread, items=projection["input_items"]),
                deadline,
            )
        turn_params = dict(threadId=thread, input=[])
        if body.get("reasoning_effort") is not None:
            turn_params["effort"] = body["reasoning_effort"]
        projection["turn_start"] = copy.deepcopy(turn_params)
        projection["model_calls"] = 1
        turn = server.request("turn/start", turn_params, deadline)["turn"]["id"]
        # _collect terminates the turn at the first completed provider output.
        # No _send/send/_wait_for_quota wrapper is entered.
        _, raw, status = client._collect(server, thread, turn, model, deadline)
        decode_response(
            raw,
            http_status=status,
            response_format="json",
            complete=True,
            error=None,
            accepted_models=accepted,
        )
        return _result("json", raw=raw, http_status=status, projection=projection)
    except (
        _Fatal,
        _Retryable,
        _QuotaExhausted,
        OSError,
        ValueError,
        KeyError,
        TypeError,
    ) as failure:
        if isinstance(failure, _QuotaExhausted):
            category = "codex_usage_limit"
        elif isinstance(failure, (_Fatal, _Retryable)):
            category = "codex_" + failure.category
        elif (
            isinstance(failure, ValueError)
            and str(failure) == "model_identity_mismatch"
        ):
            category = "model_identity_mismatch"
        elif isinstance(failure, ValueError) and str(failure).startswith("codex_qa_"):
            category = str(failure)
        else:
            category = "codex_qa_transport_failure"
        if raw is None and server is not None:
            raw = json.dumps(
                dict(
                    schema="agentbench.native16.codex-partial-rpc.v1",
                    events=server.events,
                ),
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode()
        return _result(
            "json", raw=raw, http_status=status, error=category, projection=projection
        )
    finally:
        if server is not None:
            server.close()


def transmit(
    profile: ModelProfile,
    body: dict,
    wire: bytes,
    credential: str | None,
    *,
    accepted_models: list[str],
) -> dict:
    """Attempt at most one transmission of the already-frozen wire bytes.

    Return ``raw, http_status, response_format, complete, error``. Success means
    a complete 2xx JSON/SSE provider envelope whose model matches the frozen
    accepted set; it says nothing about answer correctness. Every failure has
    ``complete=False`` and a non-content category. ``raw`` is retained whenever
    any body was read, including HTTP error, malformed and partial responses.
    Callers must durably mark dispatch *before* entering this function.
    """
    response_format = (
        CURRENT_SSE_FORMAT
        if isinstance(body, dict) and body.get("stream") is True
        else "json"
    )
    try:
        accepted = _accepted(accepted_models)
        if (
            not isinstance(profile, ModelProfile)
            or type(body) is not dict
            or not finite_json(body)
            or type(wire) is not bytes
            or not same_json(strict_json_loads(wire.decode("utf-8")), body)
            or body.get("model") != profile.model
            or not isinstance(body.get("messages"), list)
            or body.get("tool_choice") != "none"
            or body.get("parallel_tool_calls") is not False
            or type(body.get("stream")) is not bool
        ):
            return _result(response_format, error="qa_transport_request_invalid")
    except (ValueError, TypeError, UnicodeError):
        return _result(response_format, error="qa_transport_request_invalid")
    preflight = preflight_profile(profile)
    if profile.provider == "codex-app-server":
        if body["stream"]:
            return _result(response_format, error="codex_qa_streaming_not_supported")
        return _codex_transmit(profile, body, wire, accepted, preflight)
    if not preflight["supported"]:
        return _result(response_format, error=preflight["error"])
    endpoint = urlsplit(profile.base_url or "")
    if (
        endpoint.scheme not in {"http", "https"}
        or not endpoint.netloc
        or endpoint.username
        or endpoint.password
        or endpoint.query
        or endpoint.fragment
        or type(credential) is not str
        or not credential
    ):
        return _result(
            response_format, error="qa_transport_endpoint_or_credential_invalid"
        )
    request = urllib.request.Request(
        profile.base_url.rstrip("/") + "/chat/completions",
        data=wire,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if body["stream"] else "application/json",
            "Authorization": "Bearer " + credential,
        },
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    try:
        response = opener.open(request, timeout=profile.timeout_seconds)
    except urllib.error.HTTPError as error:
        try:
            try:
                raw = _read_raw(error)
                diagnostic = None
            except _ReadFailure as failure:
                raw, diagnostic = failure.raw, dict(body_error=failure.category)
        finally:
            error.close()
        return _result(
            response_format,
            raw=raw,
            http_status=error.code,
            error=f"http_{error.code}",
            diagnostic=diagnostic,
        )
    except (socket.timeout, TimeoutError):
        return _result(response_format, error="timeout")
    except urllib.error.URLError as error:
        category = (
            "timeout"
            if isinstance(error.reason, (socket.timeout, TimeoutError))
            else "connection"
        )
        return _result(response_format, error=category)
    except (OSError, http.client.HTTPException):
        return _result(response_format, error="connection")
    status = getattr(response, "status", None)
    try:
        if type(status) is not int or not 200 <= status < 300:
            try:
                raw = _read_raw(response)
                diagnostic = None
            except _ReadFailure as failure:
                raw, diagnostic = failure.raw, dict(body_error=failure.category)
            return _result(
                response_format,
                raw=raw,
                http_status=status,
                error=(
                    f"http_{status}" if type(status) is int else "http_status_invalid"
                ),
                diagnostic=diagnostic,
            )
        if body["stream"]:
            try:
                _, raw, receipt = consume_sse(
                    response,
                    accepted_models=accepted,
                    response_format=CURRENT_SSE_FORMAT,
                )
                if (
                    type(getattr(response, "length", None)) is int
                    and response.length > 0
                ):
                    return _result(
                        response_format,
                        raw=raw,
                        http_status=status,
                        error="transport_interrupted",
                        diagnostic=receipt,
                    )
                return _result(
                    response_format, raw=raw, http_status=status, diagnostic=receipt
                )
            except StreamFailure as failure:
                return _result(
                    response_format,
                    raw=failure.raw,
                    http_status=status,
                    error=failure.category,
                    diagnostic=failure.diagnostic,
                )
        try:
            raw = _read_raw(response)
        except _ReadFailure as failure:
            return _result(
                response_format,
                raw=failure.raw,
                http_status=status,
                error=failure.category,
            )
        try:
            value = decode_saved_response(raw, response_format="json")
            if value.get("error"):
                return _result(
                    response_format, raw=raw, http_status=status, error="provider_error"
                )
            if value.get("model") not in accepted:
                return _result(
                    response_format,
                    raw=raw,
                    http_status=status,
                    error="model_identity_mismatch",
                )
        except StreamFailure as failure:
            return _result(
                response_format, raw=raw, http_status=status, error=failure.category
            )
        return _result(response_format, raw=raw, http_status=status)
    finally:
        response.close()
