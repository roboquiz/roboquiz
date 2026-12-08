"""Bounded SSE decoding for the common OpenAI-compatible chat transport.

This module reconstructs one upstream answer; it neither retries nor interprets
tools. Returned response bytes may contain private reasoning and belong only in
the existing private response archive, never in a public transport receipt.
"""

from __future__ import annotations

import codecs
import copy
import http.client
import io
import json
import math
from time import monotonic


MAX_RESPONSE_BYTES = 32 * 1024 * 1024
LEGACY_SSE_FORMAT = "openai-chat-sse.v1"
V2_SSE_FORMAT = "openai-chat-sse.v2"
CURRENT_SSE_FORMAT = "openai-chat-sse.v3"
SSE_FORMATS = frozenset((LEGACY_SSE_FORMAT, V2_SSE_FORMAT, CURRENT_SSE_FORMAT))
REASONING_ALIAS_FORMATS = frozenset((V2_SSE_FORMAT, CURRENT_SSE_FORMAT))
MONOTONIC_CREATED_FORMATS = frozenset((CURRENT_SSE_FORMAT,))
CREATED_COMPAT_REVISION = "agentbench.sse-monotonic-created.v1"
_USAGE_COUNTS = ("prompt_tokens", "completion_tokens", "total_tokens")
_DIAGNOSTIC_SCHEMA = "agentbench.gateway-stream-failure.v1"
_DIAGNOSTIC_REQUIRED = frozenset(
    "schema category response_format done_marker clean_eof event_count response_bytes "
    "model_identity_verified usage_updates usage_trailer_last reported_usage "
    "reported_usage_final".split()
)
_DIAGNOSTIC_COUNTS = frozenset(
    "event_count response_bytes usage_updates choice_count finished_choice_count "
    "content_characters reasoning_content_characters reasoning_characters "
    "tool_call_count tool_argument_characters".split()
)
_DIAGNOSTIC_TIMINGS = frozenset(
    ("first_byte_seconds", "max_inter_chunk_seconds", "duration_seconds")
)
_FAILURE_CATEGORIES = frozenset(
    "stream_invalid_index stream_invalid_delta stream_duplicate_json_field "
    "stream_invalid_utf8 stream_incomplete_event stream_data_after_done "
    "stream_invalid_json stream_provider_error model_identity_mismatch "
    "stream_identity_changed stream_invalid_usage stream_missing_choices "
    "stream_invalid_choice stream_duplicate_choice_index stream_choice_after_finish "
    "stream_invalid_role stream_unsupported_legacy_function_call stream_invalid_tool_call "
    "stream_duplicate_tool_index stream_invalid_finish stream_invalid_tool_type "
    "stream_missing_model missing_choices stream_sparse_choice_index "
    "stream_missing_finish stream_incomplete_response stream_sparse_tool_index "
    "stream_incomplete_tool_call stream_duplicate_tool_id stream_invalid_read "
    "response_too_large stream_transport_failure stream_execution_stopped "
    "saved_response_not_bytes saved_response_invalid_json saved_response_unknown_format "
    "saved_stream_model_binding_required saved_response_trailing_bytes".split()
)


def _reported_usage(usage):
    """Only the complete flat consistent count triple can leave a raw archive."""
    if not isinstance(usage, dict) or any(
        type(usage.get(key)) is not int or usage[key] < 0 for key in _USAGE_COUNTS
    ):
        return None
    if usage["total_tokens"] != usage["prompt_tokens"] + usage["completion_tokens"]:
        return None
    return {key: usage[key] for key in _USAGE_COUNTS}


def validate_stream_diagnostic(value):
    """Copy only a strictly versioned, non-content failure diagnostic.

    This is shared by archival/accounting readers so provider text cannot enter
    public evidence through a free-form diagnostics mapping.
    """
    if not isinstance(value, dict) or not _DIAGNOSTIC_REQUIRED <= value.keys():
        raise ValueError("Incomplete stream diagnostic")
    allowed = (
        _DIAGNOSTIC_REQUIRED
        | _DIAGNOSTIC_COUNTS
        | _DIAGNOSTIC_TIMINGS
        | {"created_timestamp_compatibility"}
    )
    if set(value) - allowed or value["schema"] != _DIAGNOSTIC_SCHEMA:
        raise ValueError("Unknown stream diagnostic field or schema")
    if (
        type(value["category"]) is not str
        or value["category"] not in _FAILURE_CATEGORIES
    ):
        raise ValueError("Unknown stream diagnostic category")
    if value["response_format"] is not None and (
        type(value["response_format"]) is not str
        or value["response_format"] not in SSE_FORMATS
    ):
        raise ValueError("Unknown stream diagnostic format")
    if "created_timestamp_compatibility" in value:
        if value["response_format"] not in MONOTONIC_CREATED_FORMATS:
            raise ValueError("Created compatibility requires SSE v3")
        detail = value["created_timestamp_compatibility"]
        keys = {"revision", "first", "last", "change_count"}
        if not isinstance(detail, dict) or set(detail) != keys:
            raise ValueError("Invalid created compatibility fields")
        if detail["revision"] != CREATED_COMPAT_REVISION:
            raise ValueError("Unknown created compatibility revision")
        if any(type(detail[key]) is not int for key in ("first", "last", "change_count")):
            raise ValueError("Created compatibility values must be integers")
        if not (
            0 <= detail["first"] < detail["last"]
            and 1 <= detail["change_count"] <= min(
                MAX_RESPONSE_BYTES + 1, detail["last"] - detail["first"]
            )
        ):
            raise ValueError("Inconsistent created compatibility values")
    for key in (
        "done_marker",
        "clean_eof",
        "model_identity_verified",
        "usage_trailer_last",
        "reported_usage_final",
    ):
        if type(value[key]) is not bool:
            raise ValueError("Stream diagnostic flag must be boolean")
    for key in _DIAGNOSTIC_COUNTS & value.keys():
        if type(value[key]) is not int or not 0 <= value[key] <= MAX_RESPONSE_BYTES + 1:
            raise ValueError("Stream diagnostic count must be a nonnegative integer")
    for key in _DIAGNOSTIC_TIMINGS & value.keys():
        if value[key] is None and key == "first_byte_seconds":
            continue
        if (
            type(value[key]) not in (int, float)
            or not math.isfinite(value[key])
            or value[key] < 0
        ):
            raise ValueError("Stream diagnostic time must be finite and nonnegative")
    usage = value["reported_usage"]
    if usage is not None and (
        not isinstance(usage, dict)
        or set(usage) != set(_USAGE_COUNTS)
        or _reported_usage(usage) is None
    ):
        raise ValueError("Invalid reported stream usage")
    if value["reported_usage_final"] and not (
        value["category"] == "stream_missing_finish"
        and value["response_format"] in SSE_FORMATS
        and value["done_marker"]
        and value["model_identity_verified"]
        and value["usage_updates"] == 1
        and value["usage_trailer_last"]
        and usage is not None
    ):
        raise ValueError("Unproven final failed-stream usage")
    if (
        "finished_choice_count" in value
        and "choice_count" in value
        and value["finished_choice_count"] > value["choice_count"]
    ):
        raise ValueError("Inconsistent stream diagnostic choice counts")
    return copy.deepcopy(value)


class StreamFailure(RuntimeError):
    """A rejected or interrupted stream, with bounded opaque evidence."""

    def __init__(self, category, *, raw=b"", complete=False, source_error=None):
        super().__init__(category)
        self.category = category
        self.raw = raw
        self.complete = complete
        self.source_error = source_error
        self.diagnostic = dict(
            schema=_DIAGNOSTIC_SCHEMA,
            category=category,
            response_format=None,
            done_marker=False,
            clean_eof=False,
            event_count=0,
            response_bytes=len(raw),
            model_identity_verified=False,
            usage_updates=0,
            usage_trailer_last=False,
            reported_usage=None,
            reported_usage_final=False,
        )


def _index(value):
    if type(value) is not int or value < 0 or value >= 128:
        raise StreamFailure("stream_invalid_index")
    return value


def _text(value, *, optional=False):
    if value is None and optional:
        return ""
    if not isinstance(value, str):
        raise StreamFailure("stream_invalid_delta")
    return value


def _unique_json(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise StreamFailure("stream_duplicate_json_field")
        result[key] = value
    return result


def _invalid_constant(_):
    raise ValueError("Nonfinite JSON number")


def _terminal_usage_metadata(delta, usage, *, response_format):
    """Recognize a repeated finish marker carrying only final usage metadata.

    Some compatible gateways emit a conventional finish chunk, then repeat that
    choice beside the usage trailer. This is not another assistant delta. A full
    consistent usage triple and strictly empty assistant metadata distinguish it
    from an attempt to continue text or tool arguments after termination.
    """
    counts = ("prompt_tokens", "completion_tokens", "total_tokens")
    if not isinstance(usage, dict) or any(
        type(usage.get(key)) is not int or usage[key] < 0 for key in counts
    ):
        return False
    if usage["total_tokens"] != usage["prompt_tokens"] + usage["completion_tokens"]:
        return False
    fields = ("content", "reasoning_content", "refusal")
    if response_format in REASONING_ALIAS_FORMATS:
        fields += ("reasoning",)
    if set(delta) - {"role", "tool_calls", *fields}:
        return False
    if delta.get("role") not in (None, "assistant"):
        return False
    if any(delta.get(key) not in (None, "") for key in fields):
        return False
    if "tool_calls" in delta and delta["tool_calls"] != []:
        return False
    return True


class _Collector:
    def __init__(self, accepted_models, response_format):
        if isinstance(accepted_models, (str, bytes)):
            raise ValueError("accepted_models must contain explicit model identities")
        self.accepted = frozenset(accepted_models)
        if not self.accepted or any(
            not isinstance(value, str) or not value for value in self.accepted
        ):
            raise ValueError("accepted_models must contain explicit model identities")
        self.decoder = codecs.getincrementaldecoder("utf-8-sig")("strict")
        self.buffer = ""
        self.data = []
        self.model = None
        self.metadata = {}
        self.created_last = None
        self.created_bound_id = None
        self.created_bound_model = None
        self.created_change_count = 0
        self.choices = {}
        self.usage = None
        self.usage_updates = 0
        self.events = 0
        self.done = False
        self.response_format = response_format
        self.model_identity_verified = False
        self.usage_trailer_last = False

    def feed(self, raw, *, eof=False):
        try:
            self.buffer += self.decoder.decode(raw, final=eof)
        except UnicodeError:
            raise StreamFailure("stream_invalid_utf8") from None
        while True:
            locations = [
                index
                for index in (self.buffer.find("\n"), self.buffer.find("\r"))
                if index >= 0
            ]
            if not locations:
                break
            index = min(locations)
            if self.buffer[index] == "\r" and index + 1 == len(self.buffer) and not eof:
                break
            width = 2 if self.buffer[index : index + 2] == "\r\n" else 1
            line, self.buffer = self.buffer[:index], self.buffer[index + width :]
            self._line(line)
        if eof and (self.buffer or self.data):
            # A missing event delimiter is a truncated SSE event, even if the
            # incomplete tail happens to contain syntactically valid JSON.
            raise StreamFailure("stream_incomplete_event")

    def _line(self, line):
        if not line:
            if self.data:
                data, self.data = "\n".join(self.data), []
                self._event(data)
            return
        if line.startswith(":"):
            return
        field, separator, value = line.partition(":")
        if separator and value.startswith(" "):
            value = value[1:]
        if field == "data":
            self.data.append(value)

    def _event(self, data):
        if self.done:
            raise StreamFailure("stream_data_after_done")
        if data == "[DONE]":
            self.done = True
            return
        try:
            chunk = json.loads(
                data,
                object_pairs_hook=_unique_json,
                parse_constant=_invalid_constant,
            )
        except (ValueError, UnicodeError):
            raise StreamFailure("stream_invalid_json") from None
        self.usage_trailer_last = False
        if not isinstance(chunk, dict) or chunk.get("error"):
            raise StreamFailure("stream_provider_error")
        self.events += 1
        if "model" in chunk and chunk["model"] is not None:
            model = chunk["model"]
            if (
                not isinstance(model, str)
                or model not in self.accepted
                or self.model not in (None, model)
            ):
                self.model_identity_verified = False
                raise StreamFailure("model_identity_mismatch")
            self.model = model
            self.model_identity_verified = True
        for key in ("id", "created", "system_fingerprint", "service_tier"):
            if key not in chunk or chunk[key] is None:
                continue
            value = chunk[key]
            if key == "created" and self.response_format in MONOTONIC_CREATED_FORMATS:
                self._created(chunk, value)
                continue
            if key in self.metadata and self.metadata[key] != value:
                self.model_identity_verified = False
                raise StreamFailure("stream_identity_changed")
            self.metadata[key] = value
        if "usage" in chunk and chunk["usage"] is not None:
            usage = chunk["usage"]
            if not isinstance(usage, dict):
                raise StreamFailure("stream_invalid_usage")
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                if key in usage and (type(usage[key]) is not int or usage[key] < 0):
                    raise StreamFailure("stream_invalid_usage")
            self.usage = usage
            self.usage_updates += 1
        if not isinstance(chunk.get("choices"), list):
            raise StreamFailure("stream_missing_choices")
        self.usage_trailer_last = (
            chunk["choices"] == [] and _reported_usage(chunk.get("usage")) is not None
        )
        seen = set()
        for choice in chunk["choices"]:
            if not isinstance(choice, dict):
                raise StreamFailure("stream_invalid_choice")
            index = _index(choice.get("index"))
            if index in seen:
                raise StreamFailure("stream_duplicate_choice_index")
            seen.add(index)
            self._choice(index, choice, usage=chunk.get("usage"))

    def _created(self, chunk, value):
        if "created" not in self.metadata:
            self.metadata["created"] = value
            self.created_last = value
            self.created_bound_id = chunk.get("id")
            self.created_bound_model = chunk.get("model")
            return
        previous = self.created_last
        if type(previous) is type(value) and previous == value:
            return
        first = self.metadata["created"]
        valid = (
            all(type(v) is int and v >= 0 for v in (first, previous, value))
            and value >= previous
            and isinstance(self.created_bound_id, str)
            and bool(self.created_bound_id)
            and chunk.get("id") == self.created_bound_id
            and self.metadata.get("id") == self.created_bound_id
            and isinstance(self.created_bound_model, str)
            and bool(self.created_bound_model)
            and self.created_bound_model in self.accepted
            and chunk.get("model") == self.created_bound_model
            and self.model == self.created_bound_model
        )
        if not valid:
            self.model_identity_verified = False
            raise StreamFailure("stream_identity_changed")
        self.created_last = value
        self.created_change_count += 1

    def _created_compatibility(self):
        if not self.created_change_count:
            return None
        return dict(
            revision=CREATED_COMPAT_REVISION,
            first=self.metadata["created"],
            last=self.created_last,
            change_count=self.created_change_count,
        )

    def _choice(self, index, incoming, *, usage=None):
        choice = self.choices.setdefault(
            index,
            dict(
                content=[],
                reasoning_content=[],
                reasoning=[],
                refusal=[],
                tools={},
                finish=None,
            ),
        )
        delta = incoming.get("delta")
        if not isinstance(delta, dict):
            raise StreamFailure("stream_invalid_delta")
        finish = incoming.get("finish_reason")
        if choice["finish"] is not None:
            if finish == choice["finish"] and _terminal_usage_metadata(
                delta, usage, response_format=self.response_format
            ):
                # Usage was recorded by _event. Never append this metadata to
                # the assistant or reinterpret it as a second tool decision.
                return
            raise StreamFailure("stream_choice_after_finish")
        if "role" in delta and delta["role"] not in (None, "assistant"):
            raise StreamFailure("stream_invalid_role")
        fields = ("content", "reasoning_content", "refusal")
        if self.response_format in REASONING_ALIAS_FORMATS:
            fields += ("reasoning",)
        for key in fields:
            if key in delta:
                choice[key].append(_text(delta[key], optional=True))
        if delta.get("function_call"):
            raise StreamFailure("stream_unsupported_legacy_function_call")
        calls = delta.get("tool_calls")
        if calls is not None:
            if not isinstance(calls, list):
                raise StreamFailure("stream_invalid_tool_call")
            seen = set()
            for call in calls:
                if not isinstance(call, dict):
                    raise StreamFailure("stream_invalid_tool_call")
                tool_index = _index(call.get("index"))
                if tool_index in seen:
                    raise StreamFailure("stream_duplicate_tool_index")
                seen.add(tool_index)
                self._tool(choice["tools"], tool_index, call)
        if finish is not None:
            if not isinstance(finish, str) or not finish:
                raise StreamFailure("stream_invalid_finish")
            choice["finish"] = finish

    @staticmethod
    def _tool(tools, index, incoming):
        tool = tools.setdefault(index, dict(id=[], name=[], arguments=[], type=None))
        if incoming.get("id") is not None:
            tool["id"].append(_text(incoming["id"]))
        if "type" in incoming and incoming["type"] is not None:
            if incoming["type"] != "function":
                raise StreamFailure("stream_invalid_tool_type")
            tool["type"] = "function"
        function = incoming.get("function")
        if function is not None:
            if not isinstance(function, dict):
                raise StreamFailure("stream_invalid_tool_call")
            for key in ("name", "arguments"):
                if function.get(key) is not None:
                    tool[key].append(_text(function[key]))

    def result(self, *, clean_eof):
        if self.model is None:
            raise StreamFailure("stream_missing_model")
        if not self.choices:
            raise StreamFailure("missing_choices")
        if sorted(self.choices) != list(range(len(self.choices))):
            raise StreamFailure("stream_sparse_choice_index")
        if any(choice["finish"] is None for choice in self.choices.values()):
            raise StreamFailure("stream_missing_finish")
        if not self.done and not clean_eof:
            raise StreamFailure("stream_incomplete_response")
        choices = []
        for index, choice in sorted(self.choices.items()):
            message = {
                "role": "assistant",
                "content": "".join(choice["content"]) or None,
            }
            fields = ("reasoning_content", "refusal")
            if self.response_format in REASONING_ALIAS_FORMATS:
                fields += ("reasoning",)
            for key in fields:
                if choice[key]:
                    message[key] = "".join(choice[key])
            if choice["tools"]:
                if sorted(choice["tools"]) != list(range(len(choice["tools"]))):
                    raise StreamFailure("stream_sparse_tool_index")
                calls, identities = [], set()
                for _, tool in sorted(choice["tools"].items()):
                    identity, name = "".join(tool["id"]), "".join(tool["name"])
                    if not identity or not name or tool["type"] != "function":
                        raise StreamFailure("stream_incomplete_tool_call")
                    if identity in identities:
                        raise StreamFailure("stream_duplicate_tool_id")
                    identities.add(identity)
                    calls.append(
                        dict(
                            id=identity,
                            type="function",
                            function=dict(
                                name=name, arguments="".join(tool["arguments"])
                            ),
                        )
                    )
                message["tool_calls"] = calls
            choices.append(
                dict(index=index, message=message, finish_reason=choice["finish"])
            )
        result = dict(
            self.metadata, object="chat.completion", model=self.model, choices=choices
        )
        if self.usage is not None:
            result["usage"] = self.usage
        return result

    def diagnostic(self, category, *, clean_eof, response_bytes, **timing):
        usage = _reported_usage(self.usage)
        value = dict(
            schema=_DIAGNOSTIC_SCHEMA,
            category=category,
            response_format=self.response_format,
            done_marker=self.done,
            clean_eof=clean_eof,
            event_count=self.events,
            response_bytes=response_bytes,
            model_identity_verified=self.model_identity_verified,
            usage_updates=self.usage_updates,
            usage_trailer_last=self.usage_trailer_last,
            reported_usage=usage,
            reported_usage_final=(
                category == "stream_missing_finish"
                and self.done
                and self.model_identity_verified
                and self.usage_updates == 1
                and self.usage_trailer_last
                and usage is not None
            ),
            choice_count=len(self.choices),
            finished_choice_count=sum(
                c["finish"] is not None for c in self.choices.values()
            ),
            tool_call_count=sum(len(c["tools"]) for c in self.choices.values()),
            tool_argument_characters=sum(
                len(part)
                for c in self.choices.values()
                for tool in c["tools"].values()
                for part in tool["arguments"]
            ),
            **timing,
        )
        for field in ("content", "reasoning_content", "reasoning"):
            value[field + "_characters"] = sum(
                len(part) for choice in self.choices.values() for part in choice[field]
            )
        compatibility = self._created_compatibility()
        if compatibility is not None:
            value["created_timestamp_compatibility"] = compatibility
        return validate_stream_diagnostic(value)


def consume_sse(
    response,
    *,
    accepted_models,
    max_bytes=MAX_RESPONSE_BYTES,
    read_size=65536,
    check=None,
    response_format=LEGACY_SSE_FORMAT,
):
    """Return ``(standard_response, raw_sse_bytes, public_receipt)`` once.

    ``read1`` avoids waiting for a large requested buffer while upstream sends
    small keepalive or reasoning events. Socket timeouts remain transport errors;
    a clean EOF is accepted only after explicit finish markers for every choice.
    Missing usage stays absent, rather than becoming a zero-token assertion.
    ``check`` enforces the caller's elapsed-time budget between reads; an ordinary
    callback exception is retained in ``StreamFailure.source_error`` with partial
    raw bytes so the caller can archive first, then propagate the original stop.
    Receipt latency starts when this body consumer is entered, after HTTP headers.
    """
    if type(max_bytes) is not int or not 0 < max_bytes <= MAX_RESPONSE_BYTES:
        raise ValueError("max_bytes must be positive and at most 32 MiB")
    if type(read_size) is not int or read_size <= 0:
        raise ValueError("read_size must be positive")
    if type(response_format) is not str or response_format not in SSE_FORMATS:
        raise ValueError(
            "response_format must explicitly select a supported SSE version"
        )
    collector = _Collector(accepted_models, response_format)
    raw = bytearray()
    clean_eof = False
    started = monotonic()
    first_byte, last_byte, max_gap = None, None, 0.0
    reader = getattr(response, "read1", None) or response.read

    def failure_evidence(error):
        error.raw = bytes(raw)
        error.diagnostic = collector.diagnostic(
            error.category,
            clean_eof=clean_eof,
            response_bytes=len(raw),
            first_byte_seconds=first_byte,
            max_inter_chunk_seconds=max_gap,
            duration_seconds=max(0.0, monotonic() - started),
        )
        return error

    def check_execution():
        if check is None:
            return
        try:
            check()
        except Exception as error:
            raise StreamFailure(
                "stream_execution_stopped", raw=bytes(raw), source_error=error
            ) from None

    try:
        while not collector.done:
            check_execution()
            chunk = reader(min(read_size, max_bytes + 1 - len(raw)))
            if not isinstance(chunk, bytes):
                raise StreamFailure("stream_invalid_read")
            if not chunk:
                clean_eof = True
                collector.feed(b"", eof=True)
                break
            arrived = monotonic()
            if first_byte is None:
                first_byte = max(0.0, arrived - started)
            if last_byte is not None:
                max_gap = max(max_gap, arrived - last_byte)
            last_byte = arrived
            raw.extend(chunk)
            if len(raw) > max_bytes:
                raise StreamFailure("response_too_large")
            collector.feed(chunk)
            # Settle a completed provider answer's usage before the outer budget
            # rejects physical dispatch. Incomplete streams must stop promptly.
            if not collector.done:
                check_execution()
        if collector.done:
            collector.feed(b"", eof=True)
        result = collector.result(clean_eof=clean_eof)
    except StreamFailure as error:
        error.complete = clean_eof or collector.done
        failure_evidence(error)
        raise
    except http.client.IncompleteRead as error:
        # IncompleteRead may carry bytes that read1 did not return normally.
        raw.extend(error.partial[: max_bytes + 1 - len(raw)])
        raise failure_evidence(StreamFailure("stream_transport_failure")) from None
    except (OSError, TimeoutError, EOFError, http.client.HTTPException):
        raise failure_evidence(StreamFailure("stream_transport_failure")) from None
    receipt = dict(
        response_format=response_format,
        done_marker=collector.done,
        clean_eof=clean_eof,
        event_count=collector.events,
        response_bytes=len(raw),
        usage_present=collector.usage is not None,
        usage_updates=collector.usage_updates,
        first_byte_seconds=first_byte,
        max_inter_chunk_seconds=max_gap,
        duration_seconds=max(0.0, monotonic() - started),
    )
    compatibility = collector._created_compatibility()
    if compatibility is not None:
        receipt["created_timestamp_compatibility"] = compatibility
    return result, bytes(raw), receipt


def decode_saved_response(raw, *, response_format=None, accepted_models=None):
    """Decode an already archived answer without contacting any service.

    Older archives omit ``response_format`` and contain ordinary JSON. Streaming
    archives must declare their SSE format and a separately bound model identity.
    All raw bytes remain the provenance source; this function only reconstructs
    the same response value originally returned to the common controller.
    """
    if not isinstance(raw, bytes):
        raise StreamFailure("saved_response_not_bytes")
    if len(raw) > MAX_RESPONSE_BYTES:
        raise StreamFailure("response_too_large")
    if response_format in (None, "json"):
        try:
            result = json.loads(
                raw, object_pairs_hook=_unique_json, parse_constant=_invalid_constant
            )
        except (ValueError, UnicodeError):
            raise StreamFailure("saved_response_invalid_json") from None
        if not isinstance(result, dict):
            raise StreamFailure("saved_response_invalid_json")
        if accepted_models is not None and result.get("model") not in accepted_models:
            raise StreamFailure("model_identity_mismatch")
        return result
    if type(response_format) is not str or response_format not in SSE_FORMATS:
        raise StreamFailure("saved_response_unknown_format")
    if accepted_models is None:
        raise StreamFailure("saved_stream_model_binding_required")
    result, consumed, _ = consume_sse(
        io.BytesIO(raw),
        accepted_models=accepted_models,
        read_size=MAX_RESPONSE_BYTES + 1,
        response_format=response_format,
    )
    if consumed != raw:
        raise StreamFailure("saved_response_trailing_bytes")
    return result
