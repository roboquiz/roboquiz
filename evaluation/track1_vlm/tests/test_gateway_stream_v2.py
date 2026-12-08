"""Versioned private reasoning reconstruction and content-free failure evidence."""

import copy
import io
import json

import pytest

from agentbench.gateway_stream import (
    CURRENT_SSE_FORMAT,
    V2_SSE_FORMAT,
    LEGACY_SSE_FORMAT,
    SSE_FORMATS,
    StreamFailure,
    consume_sse,
    decode_saved_response,
    validate_stream_diagnostic,
)


MODEL = "fixture/M3"
DONE = b"data: [DONE]\n\n"
USAGE = dict(prompt_tokens=68681, completion_tokens=14820, total_tokens=83501)


def event(value):
    return ("data: " + json.dumps(value, ensure_ascii=False) + "\n\n").encode()


def chunk(delta, finish=None, **changes):
    value = dict(
        id="fixture",
        model=MODEL,
        choices=[dict(index=0, delta=delta, finish_reason=finish)],
    )
    value.update(changes)
    return value


def consume(raw, *, response_format=V2_SSE_FORMAT, **kwargs):
    return consume_sse(
        io.BytesIO(raw),
        accepted_models=[MODEL],
        response_format=response_format,
        **kwargs,
    )


def failed(raw, **kwargs):
    with pytest.raises(StreamFailure) as caught:
        consume(raw, **kwargs)
    return caught.value


def test_v2_preserves_both_reasoning_fields_and_tool_fragments_without_merging():
    raw = event(
        chunk(dict(role="assistant", reasoning="思考甲", reasoning_content="other-"))
    )
    raw += event(
        chunk(
            dict(
                reasoning="乙",
                reasoning_content="field",
                tool_calls=[
                    dict(
                        index=0,
                        id="call-",
                        type="function",
                        function=dict(name="move", arguments='{"x":'),
                    )
                ],
            )
        )
    )
    raw += event(
        chunk(
            dict(tool_calls=[dict(index=0, id="1", function=dict(arguments="1}"))]),
            "tool_calls",
        )
    )
    raw += event(dict(choices=[], usage=USAGE)) + DONE
    result, archived, receipt = consume(raw)
    assert archived == raw and receipt["response_format"] == V2_SSE_FORMAT
    message = result["choices"][0]["message"]
    assert message == dict(
        role="assistant",
        content=None,
        reasoning="思考甲乙",
        reasoning_content="other-field",
        tool_calls=[
            dict(
                id="call-1",
                type="function",
                function=dict(name="move", arguments='{"x":1}'),
            )
        ],
    )
    assert "思考" not in json.dumps(receipt, ensure_ascii=False)


def test_default_and_explicit_v1_preserve_historical_omission_byte_for_byte():
    raw = (
        event(
            chunk(
                dict(
                    reasoning="historical alias omitted",
                    reasoning_content="retained",
                    content="answer",
                ),
                "stop",
            )
        )
        + DONE
    )
    default, _, default_receipt = consume_sse(io.BytesIO(raw), accepted_models=[MODEL])
    legacy, _, legacy_receipt = consume(raw, response_format=LEGACY_SSE_FORMAT)
    assert default == legacy
    assert default["choices"][0]["message"] == dict(
        role="assistant", content="answer", reasoning_content="retained"
    )
    assert (
        default_receipt["response_format"]
        == legacy_receipt["response_format"]
        == LEGACY_SSE_FORMAT
    )
    assert set(default_receipt) == set(legacy_receipt)


@pytest.mark.parametrize("version", [LEGACY_SSE_FORMAT, V2_SSE_FORMAT])
def test_saved_decode_explicitly_binds_version_and_model(version):
    raw = (
        event(chunk(dict(reasoning="alias", reasoning_content="canonical"), "stop"))
        + DONE
    )
    result = decode_saved_response(
        raw, response_format=version, accepted_models=[MODEL]
    )
    assert ("reasoning" in result["choices"][0]["message"]) is (
        version == V2_SSE_FORMAT
    )
    with pytest.raises(StreamFailure, match="saved_stream_model_binding_required"):
        decode_saved_response(raw, response_format=version)
    with pytest.raises(StreamFailure, match="saved_response_invalid_json"):
        decode_saved_response(raw)


def test_v2_one_byte_fragmentation_preserves_utf8_alias_exactly():
    raw = b"\xef\xbb\xbf:alive\r\n\r\n"
    raw += event(chunk(dict(reasoning="左边\n碗", reasoning_content="右边")))
    raw += event(chunk(dict(content="继续"), "stop")) + DONE
    result, saved, _ = consume(raw, read_size=1)
    assert saved == raw
    assert result["choices"][0]["message"] == dict(
        role="assistant", content="继续", reasoning="左边\n碗", reasoning_content="右边"
    )


@pytest.mark.parametrize("bad", [True, 0, [], {}, 1.5])
def test_v2_reasoning_wrong_type_fails_while_v1_keeps_old_omission(bad):
    raw = event(chunk(dict(reasoning=bad, content="answer"), "stop")) + DONE
    assert failed(raw).category == "stream_invalid_delta"
    old, _, _ = consume(raw, response_format=LEGACY_SSE_FORMAT)
    assert old["choices"][0]["message"] == dict(role="assistant", content="answer")


def test_v2_repeated_finish_usage_accepts_empty_reasoning_only_as_metadata():
    raw = event(chunk(dict(content="answer"), "stop"))
    raw += (
        event(
            chunk(
                dict(role="assistant", reasoning="", reasoning_content=None),
                "stop",
                usage=USAGE,
            )
        )
        + DONE
    )
    result, _, _ = consume(raw)
    assert result["choices"][0]["message"] == dict(role="assistant", content="answer")
    assert (
        failed(raw, response_format=LEGACY_SSE_FORMAT).category
        == "stream_choice_after_finish"
    )


@pytest.mark.parametrize("reasoning", ["more private thought", 1, [], {}])
def test_terminal_usage_never_accepts_nonempty_or_invalid_reasoning(reasoning):
    raw = event(chunk(dict(content="answer"), "stop"))
    raw += event(chunk(dict(reasoning=reasoning), "stop", usage=USAGE)) + DONE
    assert failed(raw).category == "stream_choice_after_finish"


def test_missing_finish_with_done_and_exact_original_83501_usage_still_fails():
    # Matches the original event/length/usage shape using synthetic, nonprivate text.
    raw = b"".join(
        event(chunk(dict(reasoning="r" * (4 if i < 6545 else 3)))) for i in range(12268)
    )
    raw += event(dict(choices=[], usage=USAGE)) + DONE
    error = failed(raw)
    assert error.category == "stream_missing_finish" and error.raw == raw
    diagnostic = validate_stream_diagnostic(error.diagnostic)
    assert diagnostic["schema"] == "agentbench.gateway-stream-failure.v1"
    assert diagnostic["response_format"] == V2_SSE_FORMAT
    assert diagnostic["done_marker"] is True
    assert diagnostic["clean_eof"] is False
    assert diagnostic["event_count"] == 12269
    assert diagnostic["response_bytes"] == len(raw)
    assert diagnostic["reasoning_characters"] == 43349
    assert diagnostic["model_identity_verified"] is True
    assert diagnostic["usage_updates"] == 1
    assert diagnostic["usage_trailer_last"] is True
    assert diagnostic["reported_usage"] == USAGE
    assert diagnostic["reported_usage_final"] is True
    assert "reasoning" not in diagnostic and "model" not in diagnostic


@pytest.mark.parametrize("suffix", [b"", event(chunk(dict(reasoning="later"))) + DONE])
def test_eof_or_nonfinal_usage_is_not_final_reported_usage(suffix):
    raw = (
        event(chunk(dict(reasoning="private")))
        + event(dict(choices=[], usage=USAGE))
        + suffix
    )
    diagnostic = failed(raw).diagnostic
    assert diagnostic["reported_usage"] == USAGE
    assert diagnostic["reported_usage_final"] is False


@pytest.mark.parametrize(
    "usage",
    [
        dict(prompt_tokens=1, completion_tokens=2),
        dict(prompt_tokens=1, completion_tokens=2, total_tokens=4),
        dict(prompt_tokens=True, completion_tokens=2, total_tokens=3),
        dict(prompt_tokens=-1, completion_tokens=2, total_tokens=1),
        dict(prompt_tokens="1", completion_tokens=2, total_tokens=3),
        dict(prompt_tokens=1, completion_tokens=2.0, total_tokens=3),
    ],
)
def test_incomplete_inconsistent_or_malicious_usage_cannot_be_final(usage):
    raw = (
        event(chunk(dict(reasoning="private")))
        + event(dict(choices=[], usage=usage))
        + DONE
    )
    diagnostic = failed(raw).diagnostic
    assert diagnostic["reported_usage"] is None
    assert diagnostic["reported_usage_final"] is False


def test_diagnostic_usage_whitelist_drops_nested_provider_text_and_does_not_sum():
    extended = dict(USAGE, secret_provider_field={"text": "must never appear"})
    raw = (
        event(chunk(dict(reasoning="must never appear")))
        + event(dict(choices=[], usage=extended))
        + DONE
    )
    diagnostic = failed(raw).diagnostic
    assert diagnostic["reported_usage"] == USAGE
    assert "must never appear" not in json.dumps(diagnostic)
    raw = (
        event(chunk(dict(reasoning="private"), usage=USAGE))
        + event(dict(choices=[], usage=USAGE))
        + DONE
    )
    diagnostic = failed(raw).diagnostic
    assert diagnostic["usage_updates"] == 2
    assert diagnostic["reported_usage"] == USAGE
    assert diagnostic["reported_usage_final"] is False


@pytest.mark.parametrize(
    "changes", [dict(model="unaccepted"), dict(model=3), dict(id="changed")]
)
def test_changed_or_unaccepted_identity_cannot_establish_final_usage(changes):
    raw = event(chunk(dict(reasoning="private"))) + event(chunk({}, **changes))
    raw += event(dict(choices=[], usage=USAGE)) + DONE
    diagnostic = failed(raw).diagnostic
    assert diagnostic["model_identity_verified"] is False
    assert diagnostic["reported_usage_final"] is False


def test_missing_model_identity_cannot_establish_final_usage():
    first = chunk(dict(reasoning="private"))
    del first["model"]
    diagnostic = failed(
        event(first) + event(dict(choices=[], usage=USAGE)) + DONE
    ).diagnostic
    assert diagnostic["model_identity_verified"] is False
    assert diagnostic["reported_usage_final"] is False


def test_even_accepted_alias_identity_change_revokes_failed_usage_proof():
    raw = event(chunk(dict(reasoning="private")))
    raw += event(chunk({}, model="accepted-alias"))
    raw += event(dict(choices=[], usage=USAGE)) + DONE
    with pytest.raises(StreamFailure) as caught:
        consume_sse(
            io.BytesIO(raw),
            accepted_models=[MODEL, "accepted-alias"],
            response_format=V2_SSE_FORMAT,
        )
    diagnostic = validate_stream_diagnostic(caught.value.diagnostic)
    assert diagnostic["category"] == "model_identity_mismatch"
    assert diagnostic["model_identity_verified"] is False
    assert diagnostic["reported_usage_final"] is False


@pytest.mark.parametrize(
    "tail", [event(dict(error={"message": "private"})), event(dict(choices=[]))]
)
def test_json_event_after_usage_trailer_clears_trailer_last(tail):
    raw = event(chunk(dict(reasoning="private")))
    raw += event(dict(choices=[], usage=USAGE)) + tail + DONE
    diagnostic = failed(raw).diagnostic
    assert diagnostic["usage_trailer_last"] is False
    assert diagnostic["reported_usage_final"] is False


def test_choice_bearing_usage_does_not_count_as_empty_choice_usage_trailer():
    raw = event(chunk(dict(reasoning="private"), usage=USAGE)) + DONE
    diagnostic = failed(raw).diagnostic
    assert diagnostic["usage_updates"] == 1
    assert diagnostic["reported_usage"] == USAGE
    assert diagnostic["usage_trailer_last"] is False
    assert diagnostic["reported_usage_final"] is False


def test_failure_diagnostic_is_safe_for_transport_errors_and_budget_stops():
    raw = event(
        chunk(
            dict(
                reasoning="sensitive thought",
                tool_calls=[dict(index=0, function=dict(arguments="sensitive args"))],
            )
        )
    )

    class Interrupted:
        count = 0

        def read(self, _):
            self.count += 1
            if self.count == 1:
                return raw
            raise OSError("sensitive transport error")

    with pytest.raises(StreamFailure) as caught:
        consume_sse(
            Interrupted(), accepted_models=[MODEL], response_format=V2_SSE_FORMAT
        )
    error = caught.value
    diagnostic = validate_stream_diagnostic(error.diagnostic)
    assert diagnostic["category"] == "stream_transport_failure"
    assert diagnostic["response_bytes"] == len(raw)
    assert diagnostic["reported_usage_final"] is False
    assert "sensitive" not in json.dumps(diagnostic)


def test_diagnostic_validator_rejects_unknown_content_and_forged_final_proof():
    raw = (
        event(chunk(dict(reasoning="private")))
        + event(dict(choices=[], usage=USAGE))
        + DONE
    )
    valid = failed(raw).diagnostic
    restored = validate_stream_diagnostic(valid)
    restored["reported_usage"]["total_tokens"] = -1
    assert valid["reported_usage"] == USAGE
    for key, value in [
        ("thought", "private"),
        ("event_count", True),
        ("done_marker", False),
        ("usage_updates", 2),
        ("model_identity_verified", False),
        ("category", {"untrusted": "private"}),
        ("response_format", [V2_SSE_FORMAT]),
        ("duration_seconds", float("nan")),
        ("event_count", 2**64),
        ("reported_usage", dict(prompt_tokens=1, completion_tokens=2, total_tokens=4)),
    ]:
        invalid = copy.deepcopy(valid)
        invalid[key] = value
        with pytest.raises(ValueError):
            validate_stream_diagnostic(invalid)


def test_public_diagnostic_never_copies_callback_exception_text():
    source = RuntimeError("private callback details")

    def check():
        raise source

    with pytest.raises(StreamFailure) as caught:
        consume_sse(
            io.BytesIO(b""),
            accepted_models=[MODEL],
            check=check,
            response_format=V2_SSE_FORMAT,
        )
    assert caught.value.source_error is source
    assert caught.value.diagnostic["response_bytes"] == len(caught.value.raw) == 0
    assert "private" not in json.dumps(
        validate_stream_diagnostic(caught.value.diagnostic)
    )


def test_sse_format_registry_and_unknown_format_rejection():
    assert set(SSE_FORMATS) == {LEGACY_SSE_FORMAT, V2_SSE_FORMAT, CURRENT_SSE_FORMAT}
    with pytest.raises(ValueError, match="response_format"):
        consume(b"", response_format="unbound-version")
    with pytest.raises(StreamFailure, match="saved_response_unknown_format"):
        decode_saved_response(
            b"{}", response_format="unbound-version", accepted_models=[MODEL]
        )
