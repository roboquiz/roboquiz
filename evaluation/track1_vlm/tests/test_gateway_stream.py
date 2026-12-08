"""Zero-API regression evidence for the common bounded SSE decoder."""

import http.client
import json

import pytest

from agentbench.gateway_stream import StreamFailure, consume_sse


MODEL = "fixture/M3"


def event(value, *, ending="\n\n"):
    return ("data: " + json.dumps(value, ensure_ascii=False) + ending).encode()


def chunk(delta, finish=None, *, model=MODEL, index=0, **extra):
    result = dict(
        id="chat-fixture",
        model=model,
        choices=[dict(index=index, delta=delta, finish_reason=finish)],
    )
    result.update(extra)
    return result


class Response:
    def __init__(self, pieces):
        self.pieces = list(pieces)
        self.read_sizes = []

    def read1(self, size):
        self.read_sizes.append(size)
        if not self.pieces:
            return b""
        value = self.pieces.pop(0)
        if isinstance(value, BaseException):
            raise value
        if len(value) > size:
            self.pieces.insert(0, value[size:])
            value = value[:size]
        return value

    def read(self, size):
        raise AssertionError("read1 must be preferred so progress is not buffered")


def consume(raw, *, pieces=None, **kwargs):
    response = Response([raw] if pieces is None else pieces)
    return consume_sse(response, accepted_models=[MODEL], **kwargs)


def finished(content="ok", *, done=True):
    raw = event(chunk({"role": "assistant", "content": content}))
    raw += event(chunk({}, "stop"))
    return raw + (b"data: [DONE]\n\n" if done else b"")


def test_byte_fragmentation_keeps_unicode_reasoning_usage_and_exact_raw_private():
    raw = b"\xef\xbb\xbf: keepalive\r\n\r\n"
    raw += event(chunk({"role": "assistant", "reasoning_content": "private reasoning"}))
    raw += event(chunk({"content": "左边"}), ending="\r\n\r\n")
    raw += event(chunk({"content": "红色"}, "stop"))
    usage = dict(prompt_tokens=12, completion_tokens=19, total_tokens=31)
    raw += event(dict(choices=[], usage=usage))
    raw += b"data: [DONE]\n\n"
    result, actual_raw, receipt = consume(raw, pieces=[bytes([byte]) for byte in raw])
    assert actual_raw == raw
    assert result == dict(
        id="chat-fixture",
        object="chat.completion",
        model=MODEL,
        choices=[
            dict(
                index=0,
                message=dict(
                    role="assistant",
                    content="左边红色",
                    reasoning_content="private reasoning",
                ),
                finish_reason="stop",
            )
        ],
        usage=usage,
    )
    timing = {
        key: receipt.pop(key)
        for key in ("first_byte_seconds", "max_inter_chunk_seconds", "duration_seconds")
    }
    assert all(value >= 0 for value in timing.values())
    assert timing["duration_seconds"] >= timing["first_byte_seconds"]
    assert receipt == dict(
        response_format="openai-chat-sse.v1",
        done_marker=True,
        clean_eof=False,
        event_count=4,
        response_bytes=len(raw),
        usage_present=True,
        usage_updates=1,
    )
    assert "private reasoning" not in json.dumps(receipt)


def test_tool_calls_keep_model_chosen_order_and_fragmented_fields():
    raw = event(
        chunk(
            dict(
                tool_calls=[
                    dict(
                        index=0,
                        id="call_",
                        type="function",
                        function=dict(name="read_"),
                    ),
                    dict(
                        index=1,
                        id="second",
                        type="function",
                        function=dict(name="read_right"),
                    ),
                ]
            )
        )
    )
    raw += event(
        chunk(
            dict(
                tool_calls=[
                    dict(
                        index=0,
                        id="first",
                        function=dict(name="left", arguments='{"camera":'),
                    ),
                    dict(index=1, function=dict(arguments='{"camera":"right"}')),
                ]
            )
        )
    )
    raw += event(
        chunk(dict(tool_calls=[dict(index=0, function=dict(arguments='"left"}'))]))
    )
    raw += event(chunk({}, "tool_calls")) + b"data: [DONE]\n\n"
    result, actual_raw, _ = consume(raw)
    assert actual_raw == raw
    assert result["choices"][0]["message"] == dict(
        role="assistant",
        content=None,
        tool_calls=[
            dict(
                id="call_first",
                type="function",
                function=dict(name="read_left", arguments='{"camera":"left"}'),
            ),
            dict(
                id="second",
                type="function",
                function=dict(name="read_right", arguments='{"camera":"right"}'),
            ),
        ],
    )
    assert result["choices"][0]["finish_reason"] == "tool_calls"


def test_multiline_sse_json_and_comments_are_valid():
    raw = (
        b"event: message\n: comment\nid: ignored\nretry: 5000\n"
        b'data: {"model":"fixture/M3",\n'
        b'data: "choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n'
        b"data: [DONE]\n\n"
    )
    result, actual_raw, _ = consume(raw)
    assert actual_raw == raw
    assert result["choices"][0]["message"]["content"] == "ok"


def test_nullable_tool_metadata_in_later_delta_means_no_new_fragment():
    raw = event(
        chunk(
            dict(
                tool_calls=[
                    dict(
                        index=0,
                        id="one",
                        type="function",
                        function=dict(name="read", arguments="{"),
                    )
                ]
            )
        )
    )
    raw += event(
        chunk(
            dict(
                tool_calls=[
                    dict(
                        index=0,
                        id=None,
                        type=None,
                        function=dict(name=None, arguments="}"),
                    )
                ]
            ),
            "tool_calls",
        )
    )
    raw += b"data: [DONE]\n\n"
    result, _, _ = consume(raw)
    call = result["choices"][0]["message"]["tool_calls"][0]
    assert call == dict(
        id="one", type="function", function=dict(name="read", arguments="{}")
    )


def test_explicit_finish_clean_eof_is_accepted_and_distinguished_from_done():
    result, _, receipt = consume(finished(done=False))
    assert result["choices"][0]["message"]["content"] == "ok"
    assert "usage" not in result
    assert receipt["done_marker"] is False
    assert receipt["clean_eof"] is True
    assert receipt["usage_present"] is False


@pytest.mark.parametrize(
    "failure", [TimeoutError(), ConnectionResetError(), EOFError()]
)
def test_connection_failure_after_finish_is_not_clean_eof(failure):
    raw = finished(done=False)
    with pytest.raises(StreamFailure) as caught:
        consume(raw, pieces=[raw, failure])
    assert caught.value.category == "stream_transport_failure"
    assert caught.value.raw == raw
    assert caught.value.complete is False


def test_incomplete_http_read_retains_partial_bytes_and_never_counts_as_eof():
    raw = event(chunk({"content": "first"}))
    tail = b"data: {"
    with pytest.raises(StreamFailure) as caught:
        consume(raw, pieces=[raw, http.client.IncompleteRead(tail, 20)])
    assert caught.value.category == "stream_transport_failure"
    assert caught.value.raw == raw + tail
    assert caught.value.complete is False


@pytest.mark.parametrize("suffix", [b"", b"data: [DONE]\n\n"])
def test_no_finish_is_incomplete_even_with_done_marker(suffix):
    raw = event(chunk({"content": "partial"})) + suffix
    with pytest.raises(StreamFailure, match="stream_missing_finish") as caught:
        consume(raw)
    assert caught.value.raw == raw


@pytest.mark.parametrize(
    "tail", [b"data: [DONE]", b"data: [DONE]\n", b"data: {", b"\xe4"]
)
def test_incomplete_tail_is_rejected(tail):
    raw = finished(done=False) + tail
    with pytest.raises(StreamFailure) as caught:
        consume(raw)
    assert caught.value.category in {"stream_incomplete_event", "stream_invalid_utf8"}
    assert caught.value.raw == raw


def test_data_after_done_in_received_chunk_is_rejected():
    raw = finished() + event(chunk({"content": "extra"}))
    with pytest.raises(StreamFailure, match="stream_data_after_done"):
        consume(raw)


@pytest.mark.parametrize("model", ["other-model", "", {}, [], 5])
def test_model_identity_must_match_declared_alias(model):
    raw = event(chunk({"content": "ok"}, "stop", model=model)) + b"data: [DONE]\n\n"
    with pytest.raises(StreamFailure, match="model_identity_mismatch"):
        consume(raw)


def test_even_two_accepted_aliases_cannot_change_identity_within_response():
    raw = event(chunk({"content": "one"}))
    raw += event(chunk({"content": "two"}, "stop", model="accepted-alias"))
    raw += b"data: [DONE]\n\n"
    with pytest.raises(StreamFailure, match="model_identity_mismatch"):
        consume_sse(Response([raw]), accepted_models=[MODEL, "accepted-alias"])


def test_response_requires_at_least_one_explicit_model_identity():
    value = chunk({"content": "ok"}, "stop")
    value.pop("model")
    with pytest.raises(StreamFailure, match="stream_missing_model"):
        consume(event(value) + b"data: [DONE]\n\n")


@pytest.mark.parametrize("index", [None, -1, True, 1.0, "0", 128])
def test_choice_index_is_bounded_nonnegative_integer(index):
    with pytest.raises(StreamFailure, match="stream_invalid_index"):
        consume(event(chunk({}, "stop", index=index)) + b"data: [DONE]\n\n")


@pytest.mark.parametrize("index", [None, -1, False, 1.0, "0", 128])
def test_tool_index_is_bounded_nonnegative_integer(index):
    with pytest.raises(StreamFailure, match="stream_invalid_index"):
        consume(event(chunk(dict(tool_calls=[dict(index=index)]), "tool_calls")))


def test_duplicate_tool_index_in_same_delta_is_rejected():
    raw = event(chunk(dict(tool_calls=[dict(index=0), dict(index=0)])))
    with pytest.raises(StreamFailure, match="stream_duplicate_tool_index"):
        consume(raw)


def test_duplicate_choice_index_in_same_event_is_rejected():
    value = chunk({}, "stop")
    value["choices"] *= 2
    with pytest.raises(StreamFailure, match="stream_duplicate_choice_index"):
        consume(event(value))


@pytest.mark.parametrize(
    "tool",
    [
        dict(
            index=1,
            id="id",
            type="function",
            function=dict(name="read", arguments="{}"),
        ),
        dict(index=0, type="function", function=dict(name="read", arguments="{}")),
        dict(index=0, id="id", type="function", function=dict(arguments="{}")),
        dict(index=0, id="id", function=dict(name="read", arguments="{}")),
    ],
)
def test_sparse_or_incomplete_tool_is_rejected(tool):
    raw = event(chunk(dict(tool_calls=[tool]), "tool_calls")) + b"data: [DONE]\n\n"
    with pytest.raises(StreamFailure) as caught:
        consume(raw)
    assert caught.value.category in {
        "stream_sparse_tool_index",
        "stream_incomplete_tool_call",
    }


def test_two_tools_cannot_share_final_call_identity():
    calls = [
        dict(
            index=i,
            id="duplicate",
            type="function",
            function=dict(name="read", arguments="{}"),
        )
        for i in (0, 1)
    ]
    with pytest.raises(StreamFailure, match="stream_duplicate_tool_id"):
        consume(
            event(chunk(dict(tool_calls=calls), "tool_calls")) + b"data: [DONE]\n\n"
        )


@pytest.mark.parametrize(
    "usage", [[], 7, dict(total_tokens=-1), dict(prompt_tokens=True)]
)
def test_invalid_usage_is_never_reinterpreted_as_zero(usage):
    with pytest.raises(StreamFailure, match="stream_invalid_usage"):
        consume(event(chunk({"content": "ok"}, "stop", usage=usage)))


def test_repeated_usage_snapshots_are_not_summed():
    raw = event(chunk({"content": "ok"}, "stop", usage=dict(total_tokens=10)))
    raw += event(dict(choices=[], usage=dict(total_tokens=12)))
    raw += b"data: [DONE]\n\n"
    result, _, receipt = consume(raw)
    assert result["usage"] == dict(total_tokens=12)
    assert receipt["usage_updates"] == 2


@pytest.mark.parametrize(
    "raw,category",
    [
        (
            b'data: {"model":"fixture/M3","model":"fixture/M3","choices":[]}\n\n',
            "stream_duplicate_json_field",
        ),
        (
            b'data: {"error":{"message":"opaque provider error"}}\n\n',
            "stream_provider_error",
        ),
        (b"data: not-json\n\n", "stream_invalid_json"),
        (b'data: {"choices":NaN}\n\n', "stream_invalid_json"),
    ],
)
def test_malformed_events_fail_without_leaking_provider_text(raw, category):
    with pytest.raises(StreamFailure) as caught:
        consume(raw)
    assert caught.value.category == category
    assert str(caught.value) == category
    assert caught.value.raw == raw


def test_maximum_byte_limit_retains_only_bounded_prefix():
    response = Response([b":" + b"x" * 1000])
    with pytest.raises(StreamFailure, match="response_too_large") as caught:
        consume_sse(response, accepted_models=[MODEL], max_bytes=20)
    assert caught.value.raw == b":" + b"x" * 20
    assert max(response.read_sizes) == 21
    assert caught.value.complete is False


def test_read_fallback_and_budget_checks_are_used_without_retry():
    raw = finished()

    class ReadOnlyResponse:
        calls = 0

        def read(self, size):
            self.calls += 1
            return raw

    response, checks = ReadOnlyResponse(), []
    result, _, _ = consume_sse(
        response, accepted_models=[MODEL], check=lambda: checks.append(True)
    )
    assert result["model"] == MODEL
    assert response.calls == 1
    assert len(checks) == 1


def test_finish_reason_length_is_preserved_for_existing_truncation_guard():
    raw = event(chunk({"content": "truncated"}, "length")) + b"data: [DONE]\n\n"
    result, _, _ = consume(raw)
    assert result["choices"][0]["finish_reason"] == "length"


def test_repeated_empty_finish_without_usage_is_still_rejected():
    raw = event(chunk({"content": "ok"}, "stop"))
    raw += event(chunk({"role": "assistant", "content": ""}, "stop"))
    raw += b"data: [DONE]\n\n"
    with pytest.raises(StreamFailure, match="stream_choice_after_finish"):
        consume(raw)


@pytest.mark.parametrize("stop_after", [0, 1])
def test_execution_stop_preserves_original_exception_and_partial_wire(stop_after):
    source_error = RuntimeError("private stop detail never in public exception")
    raw = event(chunk({"reasoning_content": "opaque provider bytes"}))
    checks = []

    def check():
        if len(checks) == stop_after:
            raise source_error
        checks.append(True)

    with pytest.raises(StreamFailure, match="stream_execution_stopped") as caught:
        consume(raw, pieces=[raw], check=check)
    assert caught.value.source_error is source_error
    assert caught.value.raw == (raw if stop_after else b"")
    assert caught.value.complete is False
    assert "private stop detail" not in str(caught.value)


@pytest.mark.parametrize("source_error", [KeyboardInterrupt(), SystemExit(2)])
def test_process_interrupts_are_not_converted_to_transport_failures(source_error):
    def check():
        raise source_error

    with pytest.raises(type(source_error)):
        consume(finished(), check=check)


def test_latency_receipt_measures_body_arrival_and_inter_chunk_progress(monkeypatch):
    clock = iter([10.0, 12.0, 17.0, 19.0])
    monkeypatch.setattr("agentbench.gateway_stream.monotonic", lambda: next(clock))
    first = event(chunk({"content": "ok"}))
    second = event(chunk({}, "stop")) + b"data: [DONE]\n\n"
    _, _, receipt = consume(b"", pieces=[first, second])
    assert receipt["first_byte_seconds"] == 2
    assert receipt["max_inter_chunk_seconds"] == 5
    assert receipt["duration_seconds"] == 9
