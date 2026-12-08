"""Explicit OpenAI-compatible gateway transport for an independently named pilot."""

from __future__ import annotations

import copy
import fcntl
import hashlib
import ipaddress
import json
import math
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import contextmanager
from pathlib import Path

from .compat import load
from .storage import read_json, fingerprint
from .providers import messages_for, validate_initial_request_scope
from .calls import completion_with_heartbeat


GENERATION_FIELDS = frozenset(
    {
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "presence_penalty",
        "frequency_penalty",
        "repetition_penalty",
        "seed",
        "reasoning_effort",
        "max_tokens",
        "max_completion_tokens",
        "stop",
        "chat_template_kwargs",
        "tool_choice",
        "parallel_tool_calls",
    }
)


def generation_parameters(config):
    """Only these declared generation settings can modify the outbound payload."""
    parameters = {
        key: config[key] for key in sorted(GENERATION_FIELDS) if key in config
    }
    extra = config.get("extra_body", {})
    nested = config.get("generation", {})
    for source in (extra, nested):
        if not isinstance(source, dict) or set(source) - GENERATION_FIELDS:
            raise ValueError(
                "Unknown generation field; model/messages/tools cannot be overridden"
            )
        for key, value in source.items():
            if key in parameters and parameters[key] != value:
                raise ValueError("Conflicting generation settings")
            parameters[key] = value
    if {"max_tokens", "max_completion_tokens"} <= set(parameters):
        raise ValueError("Select exactly one completion-token limit field")
    for key, value in parameters.items():
        if key in ("max_tokens", "max_completion_tokens", "top_k", "seed"):
            if type(value) is not int or (key != "seed" and value <= 0):
                raise ValueError("Invalid integer generation setting")
        elif key in (
            "temperature",
            "top_p",
            "min_p",
            "presence_penalty",
            "frequency_penalty",
            "repetition_penalty",
        ):
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("Invalid numeric generation setting")
            if key in ("temperature", "repetition_penalty") and value < 0:
                raise ValueError("Invalid generation range")
            if key in ("top_p", "min_p") and not 0 <= value <= 1:
                raise ValueError("Invalid generation range")
        elif key == "chat_template_kwargs":
            if (
                not isinstance(value, dict)
                or set(value) != {"enable_thinking"}
                or type(value["enable_thinking"]) is not bool
            ):
                raise ValueError(
                    "Only the public enable_thinking chat-template flag is supported"
                )
        elif key == "parallel_tool_calls":
            if type(value) is not bool:
                raise ValueError("parallel_tool_calls must be a boolean")
        elif key == "tool_choice":
            if value not in ("auto", "required", "none"):
                raise ValueError("tool_choice must use the common enum")
        elif key == "reasoning_effort":
            if value not in ("none", "minimal", "low", "medium", "high", "xhigh"):
                raise ValueError("Invalid reasoning_effort")
        elif key == "stop":
            if not (
                isinstance(value, str)
                or isinstance(value, list)
                and all(isinstance(x, str) for x in value)
            ):
                raise ValueError("Invalid stop sequences")
    return {key: parameters[key] for key in sorted(parameters)}


class GatewayFailure(RuntimeError):
    def __init__(
        self,
        category,
        *,
        transport_error=None,
        provider_receipt=None,
        transport_evidence=None,
    ):
        super().__init__(category)
        self.category = category
        self.transport_error = transport_error
        self.provider_receipt = provider_receipt
        self.transport_evidence = transport_evidence


class GatewayChatTransport:
    """One request, no redirect/proxy, exact declared upstream aliases, no retry."""

    def __init__(self, config, credential, *, opener=None):
        self.config = dict(config)
        self.credential = credential
        self.local = config.get("provider") == "local-openai"
        allow_private_http = config.get("allow_private_http", False)
        if type(allow_private_http) is not bool:
            raise ValueError("allow_private_http must be a boolean")
        self.generation = generation_parameters(config)
        if config.get("response_transport", "json") not in ("json", "sse"):
            raise ValueError("response_transport must be json or sse")
        from .image_transport import prepare_image_transport

        _, image_config = prepare_image_transport({"messages": []}, config)
        if image_config.get("enabled") and config.get("diagnostic_only") is not True:
            raise ValueError("Image transcoding is currently diagnostic-only")
        self.request_audit_root = None
        self._request_audit_index = 0
        omit_limit = config.get("omit_output_token_limit", False)
        if type(omit_limit) is not bool:
            raise ValueError("omit_output_token_limit must be a boolean")
        if type(config.get("stop_on_output_truncation", False)) is not bool:
            raise ValueError("stop_on_output_truncation must be a boolean")
        if omit_limit and (
            config.get("diagnostic_only") is not True
            or {"max_tokens", "max_completion_tokens"} & self.generation.keys()
        ):
            raise ValueError(
                "Omitting output limits requires an explicit diagnostic without declared limits"
            )
        url = urllib.parse.urlparse(config["endpoint"])
        if (
            not url.netloc
            or url.username
            or url.password
            or url.query
            or url.fragment
            or not url.path.endswith("/chat/completions")
        ):
            raise ValueError(
                "Gateway endpoint must be a credential-free chat-completions URL"
            )
        if self.local:
            try:
                loopback = (
                    url.hostname == "localhost"
                    or ipaddress.ip_address(url.hostname or "").is_loopback
                )
            except ValueError:
                loopback = False
            if url.scheme != "http" or not loopback:
                raise ValueError(
                    "local-openai requires an explicitly loopback HTTP endpoint"
                )
            if credential is not None and not isinstance(credential, str):
                raise ValueError("Local credential must be absent or a string")
        else:
            if url.scheme != "https":
                try:
                    address = ipaddress.IPv4Address(url.hostname or "")
                    private_address = any(
                        address in ipaddress.IPv4Network(network)
                        for network in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
                    )
                except ValueError:
                    private_address = False
                if not (
                    allow_private_http and url.scheme == "http" and private_address
                ):
                    raise ValueError(
                        "External gateway requires HTTPS or explicit RFC1918 HTTP opt-in"
                    )
            if not isinstance(credential, str) or not credential:
                raise ValueError("Gateway credential is absent")
        self.accepted = set(config.get("accepted_response_models", [config["model"]]))
        if not self.accepted or not all(
            isinstance(x, str) and x for x in self.accepted
        ):
            raise ValueError("Explicit response model identities are required")

        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, *args, **kwargs):
                return None

        self.opener = opener or urllib.request.build_opener(
            urllib.request.ProxyHandler({}), NoRedirect()
        )
        self.last_wire = None
        self.heartbeat = None
        self.resource_guard = None
        # Bound only by gateway_policy. VQA and judges never acquire this state.
        self.controller_context_archive = None
        self.controller_context_snapshot = None
        self._controller_context_prepared = None

    def prepare_payload(self, payload):
        body = copy.deepcopy(payload)
        if body.get("model") != self.config["model"]:
            raise ValueError("Policy model differs from configured gateway candidate")
        if self.config.get("omit_output_token_limit", False):
            body.pop("max_tokens", None)
            body.pop("max_completion_tokens", None)
        elif "max_tokens" in self.generation:
            body.pop("max_completion_tokens", None)
        elif "max_completion_tokens" in self.generation:
            body.pop("max_tokens", None)
        if (
            self.local or self.config.get("omit_undeclared_reasoning_effort", False)
        ) and "reasoning_effort" not in self.generation:
            body.pop("reasoning_effort", None)
        body.update(copy.deepcopy(self.generation))
        if self.config.get("response_transport", "json") == "sse":
            body["stream"] = True
            body["stream_options"] = {"include_usage": True}
        if not body.get("tools"):
            body.pop("tool_choice", None)
            body.pop("parallel_tool_calls", None)
        return body

    def complete(self, payload):
        return completion_with_heartbeat(
            lambda: self._complete_once(payload), heartbeat=self.heartbeat
        )

    def _prepare_transmission(self, payload):
        body = self.prepare_payload(payload)
        original_prepared_sha = fingerprint(body)
        from .image_transport import prepare_image_transport

        body, image_audit = prepare_image_transport(body, self.config)
        serial_tools = body.get("parallel_tool_calls") is False and bool(
            body.get("tools")
        )
        if serial_tools:
            body["parallel_tool_calls"] = False
        wire = json.dumps(
            body, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode()
        limit = 60_000_000
        if len(wire) > limit:
            raise GatewayFailure("request_size")
        return body, wire, image_audit, original_prepared_sha

    def stage_controller_payload(
        self, payload, *, anchor, projection=None, current_observation=None
    ):
        """Persist the final wire before a resource wrapper may reject the call.

        Keep the source payload unchanged for the existing budget/public audit.
        The exact JPEG-encoded wire is cached and reused at HTTP dispatch.
        """
        if self.controller_context_archive is None:
            return None
        body, wire, images, source_sha = self._prepare_transmission(payload)
        snapshot = self.controller_context_archive.before_dispatch(
            wire=wire,
            anchor=anchor,
            image_audit=images,
            prepared_source_sha256=source_sha,
            projection=projection,
            current_observation=current_observation,
        )
        self.controller_context_snapshot = snapshot
        self._controller_context_prepared = dict(
            body=body,
            wire=wire,
            images=images,
            source_sha=source_sha,
        )
        return snapshot

    def _complete_once(self, payload):
        archive, snapshot = (
            self.controller_context_archive,
            self.controller_context_snapshot,
        )
        if archive is not None:
            from .controller_context import ControllerContextError

            cached = self._controller_context_prepared
            if (
                cached is None
                or snapshot is None
                or fingerprint(self.prepare_payload(payload)) != cached["source_sha"]
            ):
                raise ControllerContextError("unstaged_or_changed_controller_request")
            body, wire, image_audit, original_prepared_sha = (
                cached["body"],
                cached["wire"],
                cached["images"],
                cached["source_sha"],
            )
            if hashlib.sha256(wire).hexdigest() != snapshot["wire_sha256"]:
                raise ControllerContextError("staged_wire_checksum")
        else:
            body, wire, image_audit, original_prepared_sha = self._prepare_transmission(
                payload
            )
        serial_tools = body.get("parallel_tool_calls") is False and bool(
            body.get("tools")
        )
        limit = 60_000_000
        if self.request_audit_root is not None:
            from .storage import write_new

            write_new(
                Path(self.request_audit_root) / f"{self._request_audit_index:06d}.json",
                dict(
                    schema="agentbench.gateway-transmission.v1",
                    prepared_source_payload_sha256=original_prepared_sha,
                    transmitted_payload_sha256=hashlib.sha256(wire).hexdigest(),
                    transmitted_wire_bytes=len(wire),
                    client_output_token_limit=body.get(
                        "max_tokens", body.get("max_completion_tokens")
                    ),
                    image_transport=image_audit,
                ),
            )
            self._request_audit_index += 1
        path = Path(self.config["account_lock"])
        path.parent.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        headers = {"Content-Type": "application/json"}
        if self.credential:
            headers["Authorization"] = "Bearer " + self.credential
        request = urllib.request.Request(
            self.config["endpoint"],
            data=wire,
            method="POST",
            headers=headers,
        )
        stream_receipt, stream_result = None, None
        try:
            with path.open("a") as lock:
                if self.resource_guard is None:
                    fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
                else:
                    while True:
                        self.resource_guard.check_execution()
                        try:
                            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                            break
                        except BlockingIOError:
                            time.sleep(
                                min(0.05, self.resource_guard.remaining_seconds())
                            )
                stamp = path.with_name(path.name + ".start-time")
                try:
                    previous = float(stamp.read_text())
                except (ValueError, FileNotFoundError):
                    previous = 0
                interval = self.config.get("min_start_interval_seconds", 5)
                delay = max(0, interval - (time.time() - previous))
                if self.resource_guard is None:
                    time.sleep(delay)
                else:
                    until = time.monotonic() + delay
                    while time.monotonic() < until:
                        self.resource_guard.check_execution()
                        time.sleep(
                            max(
                                0,
                                min(
                                    0.05,
                                    until - time.monotonic(),
                                    self.resource_guard.remaining_seconds(),
                                ),
                            )
                        )
                    self.resource_guard.check_execution()
                stamp.write_text(str(time.time()))
                acquired = time.monotonic()
                if archive is not None:
                    # A durable intent precedes open; it cannot prove receipt
                    # by the provider if the following network operation fails.
                    archive.mark_dispatched(snapshot, wire=wire)
                with self.opener.open(
                    request, timeout=self.config.get("timeout_seconds", 600)
                ) as response:
                    status = response.status
                    if body.get("stream") is True:
                        from .gateway_stream import CURRENT_SSE_FORMAT, consume_sse

                        stream_result, raw, stream_receipt = consume_sse(
                            response,
                            accepted_models=self.accepted,
                            response_format=CURRENT_SSE_FORMAT,
                            check=(
                                self.resource_guard.check_execution
                                if self.resource_guard is not None
                                else None
                            ),
                        )
                    else:
                        raw = response.read(32 * 1024 * 1024 + 1)
                finished = time.monotonic()
        except urllib.error.HTTPError as error:
            from .transport_errors import HTTP_ERROR_BODY_LIMIT, summarize_http_error

            try:
                error_body = error.read(HTTP_ERROR_BODY_LIMIT + 1)
            except (OSError, ValueError):
                error_body = None
            finally:
                error.close()
            diagnostic = summarize_http_error(error.code, error_body)
            if archive is not None:
                archive.after_error(
                    snapshot,
                    category="http_" + str(error.code),
                    http_status=error.code,
                    raw=error_body,
                    complete=error_body is not None
                    and len(error_body) <= HTTP_ERROR_BODY_LIMIT,
                )
            raise GatewayFailure(
                "http_" + str(error.code), transport_error=diagnostic
            ) from None
        except (urllib.error.URLError, TimeoutError, OSError):
            if archive is not None:
                archive.after_error(snapshot, category="transport_failure")
            raise GatewayFailure("transport_failure") from None
        except Exception as error:
            from .gateway_stream import StreamFailure

            if not isinstance(error, StreamFailure):
                raise
            if archive is not None:
                archive.after_error(
                    snapshot,
                    category=error.category,
                    http_status=locals().get("status"),
                    raw=error.raw,
                    complete=error.complete,
                    stream_diagnostic=error.diagnostic,
                )
            if getattr(error, "source_error", None) is not None:
                raise error.source_error
            raise GatewayFailure(
                error.category,
                transport_evidence=dict(
                    http_status=locals().get("status"),
                    transport_attempts=1,
                    stream_failure=copy.deepcopy(error.diagnostic),
                ),
            ) from None

        provider_receipt, evidence = None, None

        def reject(category):
            if archive is not None:
                archive.after_error(
                    snapshot,
                    category=category,
                    http_status=status,
                    raw=raw,
                    complete=len(raw) <= 32 * 1024 * 1024,
                )
            safe_evidence = (
                dict(evidence, response_rejection=category) if evidence else None
            )
            raise GatewayFailure(
                category,
                provider_receipt=provider_receipt,
                transport_evidence=safe_evidence,
            ) from None

        if archive is not None:
            if self.credential and self.credential.encode() in raw:
                reject("credential_echo")
            archive.after_response(
                snapshot,
                raw=raw,
                http_status=status,
                complete=len(raw) <= 32 * 1024 * 1024,
                **(
                    dict(
                        response_format=stream_receipt["response_format"],
                        response_model=stream_result["model"],
                    )
                    if stream_result is not None
                    else {}
                ),
            )
        if len(raw) > 32 * 1024 * 1024:
            reject("response_too_large")
        if self.credential and self.credential.encode() in raw:
            reject("credential_echo")
        try:
            result = stream_result if stream_result is not None else json.loads(raw)
        except (ValueError, UnicodeError):
            reject("invalid_json")
        if not isinstance(result, dict) or result.get("error"):
            reject("provider_error")
        provider_receipt = (
            {
                "usage": {
                    k: v
                    for k, v in (result.get("usage") or {}).items()
                    if k in {"prompt_tokens", "completion_tokens", "total_tokens"}
                    and type(v) is int
                    and v >= 0
                }
            }
            if isinstance(result.get("usage"), dict)
            else {"usage": {}}
        )
        billed = result.get("billing")
        if (
            isinstance(billed, dict)
            and type(billed.get("amount")) in (int, float)
            and math.isfinite(billed["amount"])
            and billed["amount"] >= 0
            and isinstance(billed.get("currency"), str)
            and re.fullmatch("[A-Za-z]{3}", billed["currency"])
        ):
            provider_receipt["billing"] = dict(
                amount=billed["amount"], currency=billed["currency"]
            )
        if result.get("model") not in self.accepted:
            reject("model_identity_mismatch")
        if not isinstance(result.get("choices"), list) or not result["choices"]:
            reject("missing_choices")
        evidence = dict(
            http_status=status,
            transport_attempts=1,
            request_model=body["model"],
            response_model=result["model"],
            endpoint=self.config["endpoint"],
            provider=(
                "local-openai"
                if self.local
                else "user-supplied-openai-compatible-gateway"
            ),
            timeout_seconds=self.config.get("timeout_seconds", 600),
            lock_wait_seconds=acquired - started,
            provider_seconds=finished - acquired,
            payload_sha256=hashlib.sha256(wire).hexdigest(),
            response_sha256=hashlib.sha256(raw).hexdigest(),
            wire_bytes=len(wire),
            local_wire_byte_limit=limit,
            credential_label=self.config.get(
                "credential_label", "none" if not self.credential else "key-1"
            ),
            serial_tool_calls_requested=serial_tools,
            prepared_source_payload_sha256=original_prepared_sha,
            image_transport=image_audit,
            client_output_token_limit=(
                body.get("max_tokens", body.get("max_completion_tokens"))
            ),
            actual_generation_parameters={
                key: body[key] for key in GENERATION_FIELDS if key in body
            },
        )
        from .tool_contract import (
            TOOL_CONTRACT_REVISION,
            ToolContractError,
            validate_tool_calls,
        )

        evidence["tool_contract_revision"] = TOOL_CONTRACT_REVISION
        if stream_receipt is not None:
            evidence.update(stream_receipt)
        if body.get("tools") and body.get("tool_choice") != "none":
            names = {t.get("function", {}).get("name") for t in body["tools"]}
            for choice in result["choices"]:
                calls = choice.get("message", {}).get("tool_calls") or []
                if len(calls) > 1:
                    try:
                        validate_tool_calls(calls, declared_tool_names=names)
                    except ToolContractError:
                        reject("serial_tool_contract_violation")
        self.last_wire = evidence
        return result, evidence


class GatewayVQA:
    def __init__(self, config, credential):
        self.config = dict(config)
        self.transport = GatewayChatTransport(config, credential)
        self._unbudgeted_transport = self.transport

    def bind_resources(self, budget):
        """Use the same episode ledger as the subsequent controller."""
        from .resources import BudgetedTransport

        self.transport = (
            BudgetedTransport(self._unbudgeted_transport, budget)
            if budget is not None
            else self._unbudgeted_transport
        )

    def validate_scope(self, questions, public_root):
        """Check every initial request before spending on the first answer."""
        return validate_initial_request_scope(questions, public_root)

    def answer(self, question, public_root):
        body = dict(
            model=self.config["model"],
            messages=messages_for(question, Path(public_root)),
            stream=False,
        )
        try:
            obj, evidence = self.transport.complete(body)
            if len(obj["choices"]) != 1:
                raise GatewayFailure("malformed_response")
            choice = obj["choices"][0]
            if not isinstance(choice, dict):
                raise GatewayFailure("malformed_response")
            message = choice["message"]
            if (
                not isinstance(message, dict)
                or message.get("role", "assistant") != "assistant"
            ):
                raise GatewayFailure("malformed_response")
            content = message.get("content")
            violation = None
            if message.get("tool_calls") or message.get("function_call"):
                # A valid provider response containing an unrequested model
                # tool call is a candidate format error, not missing inference.
                content, violation = "", "unexpected_tool_call"
            elif not isinstance(content, str):
                if content is None and choice.get("finish_reason") in (
                    "length",
                    "stop",
                    "content_filter",
                ):
                    content = ""
                else:
                    raise GatewayFailure("nontext_answer")
            content = re.sub(
                r"<think\b[^>]*>.*?</think\s*>", "", content, flags=re.S | re.I
            ).strip()
            if re.search(r"(?i)</?think\b", content):
                # Never persist an incomplete reasoning envelope, regardless
                # of the finish reason. Its empty final answer scores zero.
                content, violation = "", "unclosed_reasoning"
            elif re.search(
                r'(?i)</?(?:tool_call|function_call)\b|"(?:tool_calls|function_call)"\s*:',
                content,
            ):
                content, violation = "", "unexpected_text_tool_call"
            elif re.search(r"(?i)data:image/|sk-[A-Za-z0-9_-]{12,}", content):
                raise GatewayFailure("sensitive_answer")
            usage = obj.get("usage") or {}
            if not isinstance(usage, dict):
                raise GatewayFailure("malformed_response")
            answer = dict(
                status="normal",
                answer_text=content,
                model=self.config["model"],
                response_model=obj["model"],
                finish_reason=choice.get("finish_reason"),
                usage={
                    k: v
                    for k, v in usage.items()
                    if k in ("prompt_tokens", "completion_tokens", "total_tokens")
                    and type(v) is int
                    and v >= 0
                },
                transport=evidence,
            )
            if violation is not None:
                answer["protocol_violation"] = violation
            return answer
        except GatewayFailure as error:
            answer = dict(
                status="infrastructure_missing",
                reason=error.category,
                model=self.config["model"],
                transport_error=error.transport_error,
            )
            if error.transport_evidence is not None:
                answer["transport"] = copy.deepcopy(error.transport_evidence)
            return answer
        except (KeyError, IndexError, TypeError):
            return dict(
                status="infrastructure_missing",
                reason="malformed_response",
                model=self.config["model"],
            )


class GatewayJSONJudge:
    def __init__(self, config, credential):
        self.config = dict(config)
        self.transport = GatewayChatTransport(config, credential)
        self.module = load("hybrid_rollout.robodojo.vqa_formal.judge")

    def complete_json(self, payload):
        body = dict(
            model=self.config["model"],
            messages=[
                dict(role="system", content=self.module.SYSTEM),
                dict(
                    role="user",
                    content=json.dumps(payload, ensure_ascii=False, allow_nan=False),
                ),
            ],
            stream=False,
        )
        for key in ("reasoning_effort", "temperature", "max_completion_tokens"):
            if key in self.config:
                body[key] = self.config[key]
        if self.config.get("json_response_format"):
            body["response_format"] = {"type": "json_object"}
        try:
            result, evidence = self.transport.complete(body)
            self.last_call_evidence = dict(
                transport=evidence, usage=result.get("usage") or {}
            )
            message = result["choices"][0]["message"]
            if message.get("tool_calls"):
                raise GatewayFailure("unexpected_judge_tools")
            value = json.loads(message["content"])
            if not isinstance(value, dict):
                raise GatewayFailure("judge_nonobject_json")
            return value
        except GatewayFailure as error:
            raise self.module.JudgeFailure("gateway_judge_" + error.category) from None
        except (ValueError, KeyError, IndexError, TypeError) as error:
            raise self.module.JudgeFailure(
                "gateway_judge_" + type(error).__name__
            ) from None


@contextmanager
def gateway_policy(
    output,
    config,
    credential,
    *,
    host_action_interface_v3=False,
    heartbeat=None,
    motion_config=None,
    goal_config=None,
    resource_budget=None,
    legacy_quaternion_adapter=None,
    context_policy=None,
):
    """Apply the declared common capacity before constructing the pinned policy."""
    from .context_capacity import context_capacity_scope

    module = load("hybrid_rollout.robodojo.minimax_backend")
    with context_capacity_scope(module, context_policy) as capacity:
        with _gateway_policy(
            output, config, credential,
            host_action_interface_v3=host_action_interface_v3,
            heartbeat=heartbeat,
            motion_config=motion_config,
            goal_config=goal_config,
            resource_budget=resource_budget,
            legacy_quaternion_adapter=legacy_quaternion_adapter,
            context_capacity_receipt=capacity,
        ) as policy:
            yield policy


@contextmanager
def _gateway_policy(
    output,
    config,
    credential,
    *,
    host_action_interface_v3=False,
    heartbeat=None,
    motion_config=None,
    goal_config=None,
    resource_budget=None,
    legacy_quaternion_adapter=None,
    context_capacity_receipt=None,
):
    """Reuse the pinned policy loop; change only provider and identity surfaces."""
    from .legacy_quaternion import validate_legacy_quaternion_config

    legacy_quaternion_adapter = validate_legacy_quaternion_config(
        legacy_quaternion_adapter
    )
    if motion_config is not None and goal_config is not None:
        raise ValueError("Choose exactly one goal or tracking interface")
    if legacy_quaternion_adapter is not None and (
        motion_config is not None or goal_config is not None
    ):
        raise ValueError("Legacy quaternion adapter requires legacy EEF control")
    if goal_config is not None and not host_action_interface_v3:
        raise ValueError("Goal control requires host-managed action output")
    module = load("hybrid_rollout.robodojo.minimax_backend")
    settings = load("hybrid_rollout.robodojo.settings")
    client = load("hybrid_rollout.robodojo.robodojo_server.client")
    tools = load("hybrid_rollout.robodojo.robodojo_server.gpt_only_client")
    modules = [module, settings, client, tools]
    saved = [
        (m, {k: getattr(m, k) for k in ("MODEL", "EFFORT", "PROVIDER")})
        for m in modules
    ]
    revision, adapted = module.REVISION, module.adapted_text
    original_rejected_input = module.rejected_input
    model = config["model"]
    provider = (
        "local-openai"
        if config.get("provider") == "local-openai"
        else "user-supplied-openai-compatible-gateway"
    )

    def identity_text(value):
        return (
            adapted(value)
            .replace("MiniMax M3.1 Flash Preview", model)
            .replace("MiniMax tool agent", model + " tool agent")
        )

    try:
        for m in modules:
            m.MODEL, m.EFFORT, m.PROVIDER = (
                model,
                config.get(
                    "reasoning_effort",
                    (
                        "provider_default"
                        if config.get("omit_undeclared_reasoning_effort", False)
                        else "high"
                    ),
                ),
                provider,
            )
        module.REVISION = "agentbench.gateway-pure-vlm.v2"
        module.adapted_text = identity_text
        if motion_config is None and goal_config is None:
            from .legacy_input_feedback import rejected_input_with_feedback

            def rejected_input(error, rollout, arguments, count):
                return rejected_input_with_feedback(
                    original_rejected_input, error, rollout, arguments, count
                )

            module.rejected_input = rejected_input
        identity = dict(
            revision=module.REVISION,
            substituted=dict(MODEL=model, EFFORT=module.EFFORT, PROVIDER=provider),
            scope=(
                "process-local identity; common goal executor and public geometry"
                if goal_config is not None
                else "process-local identity; native EEF actions and 1–5-step limits unchanged; common tool-call contract recorded separately"
            ),
        )
        transport = GatewayChatTransport(config, credential)
        transport.heartbeat = heartbeat
        if config.get("image_transport"):
            transport.request_audit_root = output / "gateway_transmissions"
        if resource_budget is not None:
            from .resources import BudgetedTransport

            transport = BudgetedTransport(transport, resource_budget)
        policy = module.MiniMaxPolicy(
            output,
            transport,
            model_identity=identity,
            context_compaction_v2=True,
            host_action_interface_v3=host_action_interface_v3,
        )
        from .controller_context import ControllerContextArchive

        protocol = "legacy-eef-1-5"
        if motion_config is not None:
            from .motion_tools import MOTION_VERSION

            protocol = MOTION_VERSION
        elif goal_config is not None:
            from .goal_tools import GOAL_VERSION

            protocol = GOAL_VERSION
        transport.controller_context_archive = ControllerContextArchive(
            Path(output).parent / "private/controller_context",
            control_protocol=protocol,
            secrets=(credential,),
        )
        original_payload = policy._payload

        def configured_payload(rollout=None):
            prepared = transport.prepare_payload(original_payload(rollout))
            request = getattr(rollout, "request", None) or {}
            episode_id = getattr(rollout, "episode", None)
            reset_path = Path(output).parent / "sim/reset.json"
            if episode_id is None and reset_path.is_file():
                episode_id = read_json(reset_path).get("episode_id")
            anchor = dict(
                episode_id=episode_id,
                native_tick=getattr(rollout, "tick", 0),
                decision=len(getattr(rollout, "history", [])),
                model_call=getattr(policy, "model_calls", 0),
                tool_call=getattr(policy, "call_index", 0),
                request_id=request.get("request_id"),
                phase=getattr(rollout, "phase", "unbound"),
            )
            images = []
            for image in request.get("images", []):
                source = image.get("path")
                known = getattr(policy, "image_sources", {}).get(str(source), {})
                images.append(dict(image, source_reference=copy.deepcopy(known)))
            transport.stage_controller_payload(
                prepared,
                anchor=anchor,
                projection=dict(
                    context_compaction=copy.deepcopy(
                        getattr(policy, "last_context_audit", None)
                    ),
                    visual_history=copy.deepcopy(
                        getattr(policy, "last_visual_audit", None)
                    ),
                    **(
                        {"context_capacity_policy": copy.deepcopy(context_capacity_receipt)}
                        if context_capacity_receipt is not None else {}
                    ),
                ),
                current_observation=dict(
                    request_id=request.get("request_id"),
                    native_tick=anchor["native_tick"],
                    observation_path=request.get("observation_path"),
                    images=images,
                ),
            )
            return prepared

        policy._payload = configured_payload
        if config.get("stop_on_output_truncation", False):
            original_model = policy._model

            def model_with_truncation_guard(rollout=None):
                assistant, finish = original_model(rollout)
                if finish == "length":
                    # The original _model has already saved the first response
                    # and reconciled usage. Do not ask again with the same
                    # ceiling or dispatch potentially truncated tool arguments.
                    from .storage import write_new

                    write_new(
                        output / "provider_output_truncation.json",
                        dict(
                            schema="agentbench.provider-output-truncation.v1",
                            finish_reason=finish,
                            client_output_token_limit_omitted=bool(
                                config.get("omit_output_token_limit", False)
                            ),
                            model_calls=policy.model_calls,
                            automatic_continuation=False,
                            physical_action_dispatched=False,
                        ),
                    )
                    raise module.ProviderFailure(
                        "Provider ended generation at its output limit",
                        "provider_output_truncated",
                    )
                return assistant, finish

            policy._model = model_with_truncation_guard
        metadata = transport.prepare_payload(
            dict(policy.context_payload_metadata, tools=policy.specs)
        )
        metadata.pop("tools", None)
        policy.context_payload_metadata = metadata
        policy.prompt = policy.prompt.replace(
            "MiniMax M3.1 Flash Preview", model
        ).replace(
            "MiniMax backend and tool boundary", "Gateway backend and tool boundary"
        )
        if (
            config.get("omit_undeclared_reasoning_effort", False)
            and "reasoning_effort" not in transport.generation
        ):
            policy.prompt = policy.prompt.replace(
                "using reasoning_effort=high",
                "using the declared provider generation settings",
            )
        if config.get("image_transport"):
            policy.prompt = policy.prompt.replace(
                "Original three camera image bytes are attached without downscaling.",
                "Three camera views are attached at captured dimensions using the "
                "diagnostic JPEG transport. Original source PNGs remain in the "
                "observation archive; transmitted images are not lossless.",
            )
        from .tool_contract import TOOL_CONTRACT_REVISION

        policy.prompt = policy.prompt.replace(
            "Use one tool call at a time and follow next_call exactly. ",
            "Issue each stateful or analysis tool call alone and follow next_call exactly. "
            "You may request two or three view_image calls together; the complete "
            "read-only pack is executed serially in your original order. ",
        )
        policy.prompt += (
            "\nCommon function protocol: one tool call per response, except a pack of "
            "two or three view_image calls. Never combine robot, stop, file-write, "
            "Python or other tools in a pack. Include complete declared arguments "
            "and wait for all corresponding results before another response. "
            "The harness preserves your call order and original argument record. "
            "Only an explicitly declared numeric adapter may change the effective "
            "handler representation.\n"
        )
        legacy_validation_receipt = None
        if motion_config is None and goal_config is None:
            from .legacy_input_feedback import (
                LEGACY_INPUT_FEEDBACK_PROMPT,
                LEGACY_INPUT_FEEDBACK_REVISION,
            )

            # Keep the original operation manuals intact. This shared supplement
            # exposes numerical requirements and any explicitly configured
            # representation adapter. Raw candidate records remain unchanged.
            validation_prompt = LEGACY_INPUT_FEEDBACK_PROMPT
            if legacy_quaternion_adapter is not None:
                from .legacy_quaternion import LEGACY_QUATERNION_PROMPT

                validation_prompt = LEGACY_QUATERNION_PROMPT
            policy.prompt += "\n" + validation_prompt + "\n"
            supplement = policy.agent / "context/legacy_numeric_validation.md"
            supplement.write_text(validation_prompt + "\n")
            legacy_validation_receipt = dict(
                revision=LEGACY_INPUT_FEEDBACK_REVISION,
                public_supplement="context/legacy_numeric_validation.md",
                supplement_sha256=hashlib.sha256(supplement.read_bytes()).hexdigest(),
                action_arguments_modified=False,
                native_validator_modified=False,
                **(
                    dict(
                        quaternion_adapter=legacy_quaternion_adapter,
                        raw_candidate_arguments_modified=False,
                        effective_handler_quaternion_may_be_canonicalized=True,
                        modification_scope="quaternion representation only; direction preserved",
                    )
                    if legacy_quaternion_adapter is not None
                    else {}
                ),
            )
        if config.get("flow_smoke_single_action"):
            if goal_config is not None:
                raise ValueError("Legacy flow smoke is incompatible with goal control")
            policy.specs = [
                spec
                for spec in policy.specs
                if spec["function"]["name"] in ("robodojo_start", "robodojo_act")
            ]
            policy.prompt += (
                "\nThis run checks only the live control chain. Call robodojo_start, "
                "then use its original images and measured state to choose one legal "
                "bounded dual-arm EEF command with steps=5. Use robodojo_act directly; "
                "no file analysis is needed for this short check. The host stops at "
                "five acknowledged control steps; task completion is not evaluated.\n"
            )
            (policy.audit / "tools.json").write_text(
                json.dumps(policy.specs, ensure_ascii=False, indent=2) + "\n"
            )
        policy.messages[0]["content"] = policy.prompt
        policy.prompt_sha256 = hashlib.sha256(policy.prompt.encode()).hexdigest()
        (policy.audit / "PROMPT.md").write_text(policy.prompt)
        worker = read_json(policy.audit / "worker.json")
        for key in GENERATION_FIELDS:
            worker.pop(key, None)
        worker.update(
            {key: metadata[key] for key in GENERATION_FIELDS if key in metadata}
        )
        worker.update(
            tool_contract_revision=TOOL_CONTRACT_REVISION,
            legacy_input_feedback=legacy_validation_receipt,
            legacy_quaternion_adapter=legacy_quaternion_adapter,
            reasoning_content_handling=(
                "Opaque original API fields are retained only in the private controller-context "
                "archive for permitted client-visible continuation; saved public model logs "
                "withhold reasoning. No server-only hidden state is captured."
            ),
            controller_context_archive=dict(
                schema="agentbench.controller-context-archive.v1",
                path=str(Path(output).parent / "private/controller_context"),
                control_protocol=protocol,
                archive_config_sha256=hashlib.sha256(
                    (
                        transport.controller_context_archive.root / "archive.json"
                    ).read_bytes()
                ).hexdigest(),
                request_representation="ordered JSON template and content-addressed actual media",
                responses="private opaque bytes; excluded from their own request snapshot",
            ),
            provider=provider,
            endpoint=config["endpoint"],
            accepted_response_models=config.get("accepted_response_models", [model]),
            credential_label=config.get("credential_label", "key-1"),
            prompt_sha256=policy.prompt_sha256,
            provider_documented_request_limit=None,
            pilot_only=bool(config.get("pilot_only", False)),
            parallel_tool_calls=metadata.get("parallel_tool_calls"),
            flow_smoke_single_action=bool(config.get("flow_smoke_single_action")),
            omit_output_token_limit=bool(config.get("omit_output_token_limit", False)),
            diagnostic_only=bool(config.get("diagnostic_only", False)),
            image_transport=config.get("image_transport"),
            model_images=(
                "Source RGB preserved; diagnostic image encoding recorded per transmission"
                if config.get("image_transport")
                else "original captured bytes"
            ),
            stop_on_output_truncation=bool(
                config.get("stop_on_output_truncation", False)
            ),
            exposed_tool_names=[spec["function"]["name"] for spec in policy.specs],
            configured_generation_parameters=transport.generation,
            actual_request_generation_audit="each model response transport.actual_generation_parameters",
            candidate_config_sha256=fingerprint(config),
            candidate_identity_receipt=dict(
                schema="agentbench.candidate-identity.v1",
                model=model,
                provider=config.get("provider", "gateway-chat-completions"),
                endpoint=config["endpoint"],
                accepted_response_models=config.get(
                    "accepted_response_models", [model]
                ),
                version={
                    key: config[key]
                    for key in ("model_version", "model_revision", "model_snapshot")
                    if key in config
                },
            ),
        )
        if context_capacity_receipt is not None:
            worker["context_capacity_policy"] = copy.deepcopy(context_capacity_receipt)
            policy.context_capacity_policy = copy.deepcopy(context_capacity_receipt)
        # Constructor-owned audit is finalized before the first model request.
        (policy.audit / "worker.json").write_text(
            json.dumps(worker, ensure_ascii=False, indent=2) + "\n"
        )
        if motion_config is not None:
            from .control_protocol import configure_tracking_policy

            configure_tracking_policy(policy, motion_config)
        elif goal_config is not None:
            from .goal_protocol import configure_goal_policy

            configure_goal_policy(policy, goal_config)
        if resource_budget is not None:
            from .control_protocol import budget_prompt

            policy.prompt += budget_prompt(
                resource_budget.config,
                motion_config=motion_config,
                goal_config=goal_config,
            )
            policy.messages[0]["content"] = policy.prompt
            policy.prompt_sha256 = hashlib.sha256(policy.prompt.encode()).hexdigest()
            (policy.audit / "PROMPT.md").write_text(policy.prompt)
            worker = read_json(policy.audit / "worker.json")
            worker.update(
                prompt_sha256=policy.prompt_sha256,
                episode_resources=resource_budget.config,
            )
            (policy.audit / "worker.json").write_text(
                json.dumps(worker, indent=2) + "\n"
            )
        # Passive terminal supplement: dispatch already obtained the real public
        # return and camera bytes. Copy them without another payload projection,
        # simulator RPC, model request or change to the pinned control messages.
        original_dispatch = getattr(policy, "dispatch", None)

        def dispatch_with_terminal_capture(rollout, call):
            returned = original_dispatch(rollout, call)
            if getattr(rollout, "phase", None) == "done":
                from .snapshot_v3.terminal import capture_terminal_from_dispatch
                from .controller_context import _private_write
                from .storage import encoded

                try:
                    capture_terminal_from_dispatch(
                        policy, transport, rollout, call, returned
                    )
                except (ValueError, RuntimeError, KeyError, TypeError, OSError):
                    # Missing terminal evidence never replays a completed action
                    # or changes its return. Formal V3 admission remains closed.
                    root = (
                        transport.controller_context_archive.root.parent
                        / "controller_terminal"
                    )
                    if not (root / "unavailable.json").exists():
                        try:
                            _private_write(
                                root / "unavailable.json",
                                encoded(
                                    dict(
                                        schema="agentbench.terminal-delivery-unavailable.v3",
                                        reason="terminal_capture_incomplete",
                                        native_tick=getattr(rollout, "tick", None),
                                        physical_action_replayed=False,
                                    )
                                ),
                            )
                        except OSError:
                            # A full disk must not replace a completed native
                            # return with an exception encouraging action replay.
                            pass
            return returned

        if callable(original_dispatch):
            policy.dispatch = dispatch_with_terminal_capture
        yield policy
    finally:
        for m, values in saved:
            for key, value in values.items():
                setattr(m, key, value)
        module.REVISION, module.adapted_text = revision, adapted
        module.rejected_input = original_rejected_input
