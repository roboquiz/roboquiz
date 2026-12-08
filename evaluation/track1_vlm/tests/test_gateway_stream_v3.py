"""Zero-API evidence for narrowly versioned monotonic SSE timestamps."""

import copy
import io
import json

import pytest

from agentbench.gateway_stream import (
    MAX_RESPONSE_BYTES,
    StreamFailure,
    consume_sse,
    decode_saved_response,
    validate_stream_diagnostic,
)


MODEL = "mimo-v2.6-pro"
V1, V2, V3 = ("openai-chat-sse.v1", "openai-chat-sse.v2", "openai-chat-sse.v3")


def raw_stream(values=(10, 11, 11, 12), overrides=None, done=True):
    overrides = overrides or {}
    chunks = []
    for index, value in enumerate(values):
        item = dict(
            id="same-response",
            model=MODEL,
            created=value,
            choices=[dict(
                index=0,
                delta=dict(role="assistant", content="x"),
                finish_reason="stop" if index == len(values) - 1 else None,
            )],
        )
        for key, replacement in overrides.get(index, {}).items():
            if replacement is ...:
                item.pop(key, None)
            else:
                item[key] = replacement
        chunks.append(item)
    return ("".join("data: " + json.dumps(c, ensure_ascii=False) + "\n\n" for c in chunks)
            + ("data: [DONE]\n\n" if done else "")).encode()


def decode(raw, version=V3, read_size=1):
    return consume_sse(io.BytesIO(raw), accepted_models=[MODEL],
                       response_format=version, read_size=read_size)


def test_v3_monotonic_created_keeps_first_and_exact_raw():
    raw = raw_stream()
    obj, saved, receipt = decode(raw)
    assert saved == raw and obj["created"] == 10
    assert obj["choices"][0]["message"]["content"] == "xxxx"
    assert receipt["created_timestamp_compatibility"] == dict(
        revision="agentbench.sse-monotonic-created.v1",
        first=10, last=12, change_count=2)


@pytest.mark.parametrize("version", [V1, V2])
def test_historical_formats_still_reject_created_change(version):
    with pytest.raises(StreamFailure) as caught:
        decode(raw_stream(), version)
    assert caught.value.category == "stream_identity_changed"


@pytest.mark.parametrize("values", [(10, 11, 10), (10, -1),
    (10, 10.5), (10, "11"), (10, True), (10, 10.0)])
def test_v3_invalid_created_variation_rejected(values):
    with pytest.raises(StreamFailure) as caught:
        decode(raw_stream(values))
    assert caught.value.category == "stream_identity_changed"


@pytest.mark.parametrize("index,field", [(0, "id"), (1, "id"),
                                        (0, "model"), (1, "model")])
def test_v3_created_change_needs_explicit_bound_identity(index, field):
    with pytest.raises(StreamFailure) as caught:
        decode(raw_stream((10, 11), {index: {field: ...}}))
    assert caught.value.category == "stream_identity_changed"


@pytest.mark.parametrize("values", [(10, 10), (None, None), (None, 10), (10, None, 10)])
def test_stable_or_null_created_does_not_invoke_compatibility(values):
    raw = raw_stream(values)
    obj, saved, receipt = decode(raw)
    assert saved == raw
    assert "created_timestamp_compatibility" not in receipt


def test_effective_finish_clean_eof_stays_accepted():
    obj, saved, receipt = decode(raw_stream((10, 11), done=False))
    assert receipt["clean_eof"] is True and receipt["done_marker"] is False
    assert obj["choices"][0]["finish_reason"] == "stop"


@pytest.mark.parametrize("values", [(1, True), (True, 1), (10.0, 11),
                                    ("10", 11), (-1, 0)])
def test_created_type_equality_or_invalid_first_never_bypasses_variation(values):
    with pytest.raises(StreamFailure, match="stream_identity_changed"):
        decode(raw_stream(values))


@pytest.mark.parametrize("value", ["10", 10.0, True, -1, [], {}])
def test_stable_noninteger_created_retains_existing_behavior(value):
    obj, _, receipt = decode(raw_stream((value, value)))
    assert obj["created"] == value
    assert type(obj["created"]) is type(value)
    assert "created_timestamp_compatibility" not in receipt


def test_missing_and_null_created_do_not_replace_last_or_require_identity():
    raw = raw_stream((None, 10, None, 11, 11, None, 12), {
        0: {"id": ..., "model": ...},
        2: {"id": ..., "model": ...},
        4: {"id": ..., "model": ...},
        5: {"created": ..., "id": ..., "model": ...},
    })
    obj, saved, receipt = decode(raw)
    assert saved == raw and obj["created"] == 10
    assert receipt["created_timestamp_compatibility"] == dict(
        revision="agentbench.sse-monotonic-created.v1",
        first=10, last=12, change_count=2)


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("field", ["id", "model"])
@pytest.mark.parametrize("replacement", [None, ""])
def test_created_variation_requires_nonempty_explicit_bound_identity(
    index, field, replacement
):
    with pytest.raises(StreamFailure) as caught:
        decode(raw_stream((10, 11), {index: {field: replacement}}))
    expected = "model_identity_mismatch" if field == "model" and replacement == "" else "stream_identity_changed"
    assert caught.value.category == expected
    assert caught.value.diagnostic["model_identity_verified"] is False


@pytest.mark.parametrize("field", ["id", "model"])
def test_first_created_identity_cannot_be_inherited_from_prior_chunk(field):
    with pytest.raises(StreamFailure, match="stream_identity_changed"):
        decode(raw_stream((None, 10, 11), {1: {field: ...}}))


@pytest.mark.parametrize("field,first,last", [
    ("id", "same-response", "different-response"),
    ("system_fingerprint", "fp-a", "fp-b"),
    ("service_tier", "default", "priority"),
])
def test_v3_other_identity_fields_remain_strict(field, first, last):
    raw = raw_stream((10, 11), {0: {field: first}, 1: {field: last}})
    with pytest.raises(StreamFailure) as caught:
        decode(raw)
    assert caught.value.category == "stream_identity_changed"
    assert caught.value.diagnostic["model_identity_verified"] is False


def test_v3_two_accepted_models_cannot_switch_midstream():
    raw = raw_stream((10, 11), {1: {"model": "other-accepted"}})
    with pytest.raises(StreamFailure) as caught:
        consume_sse(io.BytesIO(raw), accepted_models=[MODEL, "other-accepted"],
                    response_format=V3)
    assert caught.value.category == "model_identity_mismatch"
    assert caught.value.diagnostic["model_identity_verified"] is False


def test_v3_utf8_single_byte_fragmentation_keeps_exact_raw():
    choice = dict(index=0, delta=dict(role="assistant", content="机械臂"), finish_reason=None)
    raw = raw_stream((10, 11), {0: {"choices": [choice]}})
    obj, saved, _ = decode(raw, read_size=1)
    assert saved == raw
    assert obj["choices"][0]["message"]["content"] == "机械臂x"


def test_v3_aliases_and_fragmented_tools_keep_canonical_fields_and_usage():
    first = dict(index=0, delta=dict(
        reasoning="alias-", reasoning_content="canonical-",
        tool_calls=[dict(index=0, id="call-", type="function",
                         function=dict(name="robo", arguments='{'))]), finish_reason=None)
    last = dict(index=0, delta=dict(
        reasoning="end", reasoning_content="end",
        tool_calls=[dict(index=0, id="1", function=dict(name="dojo_act", arguments='}'))]),
        finish_reason="tool_calls")
    usage = dict(prompt_tokens=1, completion_tokens=2, total_tokens=3,
                 completion_tokens_details=dict(reasoning_tokens=1))
    raw = raw_stream((10, 11), {0: {"choices": [first]},
                                1: {"choices": [last], "usage": usage}})
    obj, saved, _ = decode(raw)
    assert saved == raw and obj["created"] == 10 and obj["usage"] == usage
    assert obj["choices"][0]["message"] == dict(
        role="assistant", content=None, reasoning="alias-end", reasoning_content="canonical-end",
        tool_calls=[dict(id="call-1", type="function",
                         function=dict(name="robodojo_act", arguments="{}"))])
    assert decode_saved_response(raw, response_format=V3, accepted_models=[MODEL]) == obj


@pytest.mark.parametrize("reasoning", ["more", 1, [], {}])
def test_v3_repeated_finish_never_continues_reasoning(reasoning):
    first = dict(index=0, delta=dict(content="answer"), finish_reason="stop")
    last = dict(index=0, delta=dict(reasoning=reasoning), finish_reason="stop")
    usage = dict(prompt_tokens=1, completion_tokens=2, total_tokens=3)
    with pytest.raises(StreamFailure, match="stream_choice_after_finish"):
        decode(raw_stream((10, 11), {0: {"choices": [first]},
                                    1: {"choices": [last], "usage": usage}}))


def test_v3_repeated_finish_with_empty_alias_and_usage_is_metadata_only():
    first = dict(index=0, delta=dict(content="answer"), finish_reason="stop")
    last = dict(index=0, delta=dict(reasoning="", reasoning_content=None), finish_reason="stop")
    usage = dict(prompt_tokens=1, completion_tokens=2, total_tokens=3)
    raw = raw_stream((10, 11), {0: {"choices": [first]},
                               1: {"choices": [last], "usage": usage}})
    obj, _, _ = decode(raw)
    assert obj["choices"][0]["message"] == dict(role="assistant", content="answer")
    assert obj["usage"] == usage


@pytest.mark.parametrize("done", [False, True])
def test_v3_reasoning_only_without_finish_stays_rejected(done):
    unfinished = dict(index=0, delta=dict(role="assistant", reasoning_content="synthetic"),
                      finish_reason=None)
    raw = raw_stream((10, 11), {0: {"choices": [unfinished]},
                               1: {"choices": [unfinished]}}, done=done)
    with pytest.raises(StreamFailure) as caught:
        decode(raw)
    assert caught.value.category == "stream_missing_finish"
    assert caught.value.diagnostic["reported_usage_final"] is False


@pytest.mark.parametrize("done", [False, True])
def test_v3_missing_finish_usage_remains_failure_with_original_accounting_proof(done):
    unfinished = dict(index=0, delta=dict(reasoning="synthetic"), finish_reason=None)
    usage = dict(prompt_tokens=1, completion_tokens=2, total_tokens=3)
    raw = raw_stream((10, 11, 12), {0: {"choices": [unfinished]},
        1: {"choices": [unfinished]}, 2: {"choices": [], "usage": usage}}, done=done)
    with pytest.raises(StreamFailure) as caught:
        decode(raw)
    diagnostic = validate_stream_diagnostic(caught.value.diagnostic)
    assert caught.value.category == "stream_missing_finish" and caught.value.raw == raw
    assert diagnostic["reported_usage"] == usage
    assert diagnostic["reported_usage_final"] is done
    assert diagnostic["created_timestamp_compatibility"]["change_count"] == 2


@pytest.mark.parametrize("arguments", ["{", "[]", "null", "true", '{"a":1,"a":2}'])
def test_v3_created_compatibility_does_not_repair_tool_arguments(arguments):
    from agentbench.tool_contract import ToolContractError, validate_tool_calls

    call = dict(index=0, id="synthetic-call", type="function",
                function=dict(name="robodojo_act", arguments=arguments))
    choice = dict(index=0, delta=dict(tool_calls=[call]), finish_reason="tool_calls")
    raw = raw_stream((10, 11), {1: {"choices": [choice]}})
    obj, _, _ = decode(raw)
    calls = obj["choices"][0]["message"]["tool_calls"]
    assert calls[0]["function"]["arguments"] == arguments
    with pytest.raises(ToolContractError, match="arguments_must_be_json_object"):
        validate_tool_calls(calls, declared_tool_names={"robodojo_act"})


@pytest.mark.parametrize("missing", ["id", "type", "name"])
def test_v3_incomplete_tool_identity_remains_rejected(missing):
    call = dict(index=0, id="synthetic-call", type="function",
                function=dict(name="robodojo_act", arguments="{}"))
    if missing == "name":
        call["function"].pop(missing)
    else:
        call.pop(missing)
    choice = dict(index=0, delta=dict(tool_calls=[call]), finish_reason="tool_calls")
    with pytest.raises(StreamFailure, match="stream_incomplete_tool_call"):
        decode(raw_stream((10, 11), {1: {"choices": [choice]}}))


@pytest.mark.parametrize("problem,category", [
    ("sparse", "stream_sparse_tool_index"),
    ("duplicate_id", "stream_duplicate_tool_id"),
    ("duplicate_index", "stream_duplicate_tool_index"),
])
def test_v3_tool_index_and_identity_rejections_remain_strict(problem, category):
    calls = [dict(index=0, id="call", type="function",
                  function=dict(name="view_image", arguments='{"path":"/x.png"}'))]
    if problem == "sparse":
        calls[0]["index"] = 1
    else:
        calls.append(copy.deepcopy(calls[0]))
        if problem == "duplicate_id":
            calls[1]["index"] = 1
    choice = dict(index=0, delta=dict(tool_calls=calls), finish_reason="tool_calls")
    with pytest.raises(StreamFailure) as caught:
        decode(raw_stream((10, 11), {1: {"choices": [choice]}}))
    assert caught.value.category == category


@pytest.mark.parametrize("tail,category", [
    (b"data: [DONE]", "stream_incomplete_event"),
    (b"data: [DONE]\n", "stream_incomplete_event"),
    (b"data: {", "stream_incomplete_event"),
    (b"\xe4", "stream_invalid_utf8"),
    (b'data: {"choices":[],"choices":[]}\n\n', "stream_duplicate_json_field"),
])
def test_v3_truncated_utf8_events_and_duplicate_json_remain_rejected(tail, category):
    raw = raw_stream((10, 11), done=False) + tail
    with pytest.raises(StreamFailure) as caught:
        decode(raw)
    assert caught.value.category == category and caught.value.raw == raw


def test_v3_data_after_done_in_received_chunk_remains_rejected():
    raw = raw_stream((10, 11)) + b'data: {"choices":[]}\n\n'
    with pytest.raises(StreamFailure, match="stream_data_after_done"):
        decode(raw, read_size=65536)


def test_v3_disconnect_after_finish_is_not_clean_eof():
    from test_gateway_stream import Response

    raw = raw_stream((10, 11), done=False)
    with pytest.raises(StreamFailure) as caught:
        consume_sse(Response([raw, ConnectionResetError()]), accepted_models=[MODEL],
                    response_format=V3)
    assert caught.value.category == "stream_transport_failure"
    assert caught.value.raw == raw and caught.value.complete is False
    assert caught.value.diagnostic["clean_eof"] is False


def failed_after_compatibility():
    raw = raw_stream((10, 11, 12), {2: {"id": "different-response"}})
    with pytest.raises(StreamFailure) as caught:
        decode(raw)
    diagnostic = caught.value.diagnostic
    assert diagnostic["model_identity_verified"] is False
    assert diagnostic["reported_usage_final"] is False
    assert diagnostic["created_timestamp_compatibility"] == dict(
        revision="agentbench.sse-monotonic-created.v1", first=10, last=11, change_count=1)
    return diagnostic


@pytest.mark.parametrize("version", [None, V1, V2])
def test_v3_compatibility_diagnostic_cannot_be_attached_to_old_formats(version):
    changed = copy.deepcopy(failed_after_compatibility())
    changed["response_format"] = version
    with pytest.raises(ValueError):
        validate_stream_diagnostic(changed)


@pytest.mark.parametrize("field,replacement", [
    ("revision", "unknown"), ("first", True), ("first", -1),
    ("first", 12), ("last", 10), ("last", 11.0),
    ("last", False), ("change_count", True), ("change_count", 0),
    ("change_count", -1), ("change_count", 2),
    ("change_count", MAX_RESPONSE_BYTES + 2),
    ("provider_text", "must not escape"),
])
def test_v3_compatibility_diagnostic_rejects_nested_forgery(field, replacement):
    changed = copy.deepcopy(failed_after_compatibility())
    changed["created_timestamp_compatibility"][field] = replacement
    if field == "change_count" and replacement == MAX_RESPONSE_BYTES + 2:
        # Isolate the absolute bound from the independent timestamp-span bound.
        changed["created_timestamp_compatibility"]["last"] = 10 + replacement
    with pytest.raises(ValueError):
        validate_stream_diagnostic(changed)


@pytest.mark.parametrize("replacement", [None, [], "provider text", {},
    dict(revision="agentbench.sse-monotonic-created.v1", first=10, last=11)])
def test_v3_compatibility_diagnostic_requires_exact_fixed_shape(replacement):
    changed = copy.deepcopy(failed_after_compatibility())
    changed["created_timestamp_compatibility"] = replacement
    with pytest.raises(ValueError):
        validate_stream_diagnostic(changed)


def test_v3_compatibility_diagnostic_returns_deepcopy_without_content():
    diagnostic = failed_after_compatibility()
    restored = validate_stream_diagnostic(diagnostic)
    restored["created_timestamp_compatibility"]["first"] = -1
    assert diagnostic["created_timestamp_compatibility"]["first"] == 10
    assert "provider" not in json.dumps(diagnostic)
    assert "same-response" not in json.dumps(diagnostic)
