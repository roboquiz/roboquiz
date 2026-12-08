"""Minimal M3 usage-trailer regression; no private live response is copied."""

import io
import json

import pytest

from agentbench.gateway_stream import StreamFailure, consume_sse, decode_saved_response
from agentbench.snapshot_v3.evidence import verify_original_delivery
from agentbench.storage import file_sha, read_json, seal_directory
from test_snapshot_v3_evidence import episode


MODEL = "MiniMax-M3"
USAGE = dict(prompt_tokens=4580, completion_tokens=63, total_tokens=4643)


def event(delta, finish=None, *, usage=None, model=MODEL):
    value = dict(
        model=model,
        choices=[dict(index=0, delta=delta, finish_reason=finish)],
    )
    if usage is not None:
        value["usage"] = usage
    return ("data: " + json.dumps(value) + "\n\n").encode()


def prefix(*, model=MODEL):
    return event(
        dict(
            role="assistant",
            tool_calls=[
                dict(
                    index=0,
                    id="fixture-call",
                    type="function",
                    function=dict(name="view_image", arguments='{"path":"camera.png"}'),
                )
            ],
        ),
        model=model,
    ) + event({}, "tool_calls", model=model)


def decode(raw, *, response=None):
    return consume_sse(
        io.BytesIO(raw) if response is None else response, accepted_models=[MODEL]
    )


def test_m3_repeated_terminal_choice_carries_final_usage_without_second_decision():
    raw = prefix() + event(
        dict(role="assistant", content=""), "tool_calls", usage=USAGE
    )
    raw += b"data: [DONE]\n\n"
    result, saved, receipt = decode(raw)
    assert saved == raw
    assert result["usage"] == USAGE
    assert result["choices"] == [
        dict(
            index=0,
            message=dict(
                role="assistant",
                content=None,
                tool_calls=[
                    dict(
                        id="fixture-call",
                        type="function",
                        function=dict(
                            name="view_image", arguments='{"path":"camera.png"}'
                        ),
                    )
                ],
            ),
            finish_reason="tool_calls",
        )
    ]
    assert receipt["usage_updates"] == 1
    assert receipt["done_marker"] is True
    assert receipt["clean_eof"] is False


@pytest.mark.parametrize(
    "delta",
    [
        {},
        dict(role=None, content=None),
        dict(role="assistant", content="", reasoning_content=None, refusal=""),
        dict(role="assistant", tool_calls=[]),
    ],
)
def test_usage_terminal_metadata_is_semantically_empty(delta):
    raw = prefix() + event(delta, "tool_calls", usage=USAGE) + b"data: [DONE]\n\n"
    result, _, _ = decode(raw)
    assert result["usage"]["total_tokens"] == 4643
    message = result["choices"][0]["message"]
    assert message["content"] is None
    assert "reasoning_content" not in message and "refusal" not in message
    assert len(message["tool_calls"]) == 1


@pytest.mark.parametrize(
    "delta",
    [
        dict(content="new text"),
        dict(reasoning_content="new private text"),
        dict(refusal="new refusal"),
        dict(role="user", content=""),
        dict(tool_calls=None),
        dict(tool_calls=[dict(index=0, function=dict(arguments="more"))]),
        dict(function_call={}),
        dict(unknown_metadata=""),
    ],
)
def test_no_new_content_role_or_tool_data_can_follow_finish_even_with_usage(delta):
    raw = prefix() + event(delta, "tool_calls", usage=USAGE) + b"data: [DONE]\n\n"
    with pytest.raises(StreamFailure, match="stream_choice_after_finish"):
        decode(raw)


@pytest.mark.parametrize("finish", [None, "stop", "length", ""])
def test_usage_does_not_authorize_changed_or_missing_finish_reason(finish):
    raw = prefix() + event(dict(role="assistant", content=""), finish, usage=USAGE)
    with pytest.raises(StreamFailure, match="stream_choice_after_finish"):
        decode(raw)


@pytest.mark.parametrize(
    "usage",
    [
        None,
        {},
        dict(prompt_tokens=4580, completion_tokens=63),
        dict(prompt_tokens=4580, completion_tokens=63, total_tokens=1),
    ],
)
def test_repeated_finish_requires_complete_consistent_usage_in_same_event(usage):
    raw = prefix() + event(
        dict(role="assistant", content=""), "tool_calls", usage=usage
    )
    with pytest.raises(StreamFailure, match="stream_choice_after_finish"):
        decode(raw)


@pytest.mark.parametrize(
    "usage",
    [
        dict(prompt_tokens=True, completion_tokens=63, total_tokens=64),
        dict(prompt_tokens=4580, completion_tokens=63, total_tokens="4643"),
        dict(prompt_tokens=-1, completion_tokens=63, total_tokens=62),
    ],
)
def test_invalid_usage_schema_is_rejected_before_terminal_metadata(usage):
    raw = prefix() + event({}, "tool_calls", usage=usage)
    with pytest.raises(StreamFailure, match="stream_invalid_usage"):
        decode(raw)


def test_prior_usage_event_does_not_authorize_later_repeated_finish_without_usage():
    raw = prefix()
    raw += ("data: " + json.dumps(dict(choices=[], usage=USAGE)) + "\n\n").encode()
    raw += event(dict(role="assistant", content=""), "tool_calls")
    with pytest.raises(StreamFailure, match="stream_choice_after_finish"):
        decode(raw)


def test_usage_trailer_still_waits_for_done_or_clean_eof():
    raw = prefix() + event(
        dict(role="assistant", content=""), "tool_calls", usage=USAGE
    )

    class Interrupted(io.BytesIO):
        def read1(self, size):
            chunk = super().read1(size)
            if not chunk:
                raise TimeoutError()
            return chunk

    with pytest.raises(StreamFailure, match="stream_transport_failure") as caught:
        decode(raw, response=Interrupted(raw))
    assert caught.value.raw == raw
    assert caught.value.complete is False
    result, _, receipt = decode(raw)
    assert result["usage"] == USAGE
    assert receipt["done_marker"] is False and receipt["clean_eof"] is True


def test_new_decoder_does_not_requalify_or_change_sealed_failed_attempt(tmp_path):
    root, archive, snapshots = episode(tmp_path, statuses=["prepared"], seal=False)
    snapshot = snapshots[0]
    archive.mark_dispatched(snapshot)
    raw = prefix(model="fixture/version") + event(
        dict(role="assistant", content=""),
        "tool_calls",
        usage=USAGE,
        model="fixture/version",
    )
    archive.after_error(
        snapshot,
        category="stream_choice_after_finish",
        http_status=200,
        raw=raw,
        complete=False,
    )
    seal_directory(root)
    before = file_sha(root / "EVIDENCE_MANIFEST.json")
    # Clean EOF allows independent diagnosis of already saved bytes, but is not
    # a replacement receipt proving that the original failed request completed.
    diagnosed = decode_saved_response(
        raw, response_format="openai-chat-sse.v1", accepted_models=["fixture/version"]
    )
    assert diagnosed["usage"] == USAGE
    proof = verify_original_delivery(root, snapshot["snapshot_id"])
    assert proof["normal_response_proven"] is proof["eligible"] is False
    assert proof["reasons"] == ["original_request_has_error_record"]
    record = read_json(archive.root / "errors" / f"{snapshot['snapshot_id']}.json")
    assert record["complete"] is False
    assert record["category"] == "stream_choice_after_finish"
    assert file_sha(root / "EVIDENCE_MANIFEST.json") == before
