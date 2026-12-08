"""Saved SSE responses retain exact V3 delivery and terminal provenance."""

import copy
import hashlib
import json
import shutil

import pytest

from agentbench.controller_context import restore_payload
from agentbench.gateway_stream import StreamFailure, decode_saved_response
from agentbench.snapshot_v3.evidence import (
    SnapshotEvidenceInvalid,
    decode_original_response,
    verify_original_delivery,
)
from agentbench.snapshot_v3.selection import select_snapshots
from agentbench.snapshot_v3.terminal import (
    capture_terminal_delivery,
    export_snapshot_context,
    load_snapshot_context,
    load_terminal_capture,
)
from agentbench.storage import file_sha, read_json, seal_directory, write_new
from test_snapshot_v3_evidence import (
    SPEC,
    assistant,
    episode,
    images,
    terminal_result,
    wire,
)


FORMAT = "openai-chat-sse.v1"
MODEL = "fixture/version"


def sse_response(*, reasoning="OPAQUE_CURRENT_RESPONSE_NEVER_IN_REQUEST"):
    def event(delta, finish=None):
        return (
            "data: "
            + json.dumps(
                dict(
                    id="fixture-stream",
                    model=MODEL,
                    choices=[dict(index=0, delta=delta, finish_reason=finish)],
                ),
                ensure_ascii=False,
            )
            + "\n\n"
        ).encode()

    value = assistant()
    first = dict(role="assistant", reasoning_content=reasoning)
    raw = event(first)
    call = copy.deepcopy(value["tool_calls"][0])
    arguments = call["function"].pop("arguments")
    call["index"] = 0
    raw += event(dict(tool_calls=[call]))
    raw += event(dict(tool_calls=[dict(index=0, function=dict(arguments=arguments))]))
    raw += event({}, "tool_calls")
    raw += b'data: {"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":8,"total_tokens":20}}\n\n'
    return raw + b"data: [DONE]\n\n"


def stream_episode(tmp_path, *, tick=1, raw=None, seal=True):
    root, archive, initial = episode(
        tmp_path, ticks=(tick,), statuses=["prepared"], seal=False
    )
    body = restore_payload(archive.root, initial[0]["snapshot_id"])
    body["stream"] = True
    body["stream_options"] = dict(include_usage=True)
    snapshot = archive.before_dispatch(
        wire=wire(body),
        anchor=initial[0]["anchor"],
        current_observation=initial[0]["current_observation"],
    )
    archive.mark_dispatched(snapshot)
    raw = sse_response() if raw is None else raw
    archive.after_response(
        snapshot,
        raw=raw,
        http_status=200,
        response_format=FORMAT,
        response_model=MODEL,
    )
    result = decode_saved_response(
        sse_response(), response_format=FORMAT, accepted_models=[MODEL]
    )
    worker = read_json(root / "controller/minimax_workspace/worker.json")
    write_new(
        root / "controller/minimax_workspace/model_00000_response.json",
        dict(
            response=result,
            transport=dict(
                http_status=200,
                transport_attempts=1,
                request_model=worker["model"],
                response_model=MODEL,
                response_format=FORMAT,
                endpoint=worker["endpoint"],
                payload_sha256=snapshot["wire_sha256"],
                response_sha256=hashlib.sha256(raw).hexdigest(),
            ),
        ),
    )
    if seal:
        seal_directory(root)
    return root, archive, snapshot, raw


def capture_terminal(root, archive, snapshot, *, returned_assistant=None):
    result = terminal_result()
    path = "controller/minimax_workspace/call_00000_result.json"
    write_new(root / path, result)
    return capture_terminal_delivery(
        archive.root,
        snapshot,
        assistant=assistant() if returned_assistant is None else returned_assistant,
        tool_results=[
            dict(
                role="tool",
                tool_call_id="action-final",
                content=wire(result).decode(),
            )
        ],
        attachments=images(),
        native_tick=3,
        episode_id="ep",
        image_config={},
        tool_result_paths=[path],
    )


def test_shared_decoder_preserves_legacy_json_without_format_field():
    result = dict(model=MODEL, choices=[dict(message=assistant())])
    assert decode_saved_response(wire(result)) == result
    assert decode_saved_response(wire(result), response_format="json") == result


def test_saved_stream_reconstructs_actual_message_but_needs_bound_identity():
    raw = sse_response()
    result = decode_saved_response(raw, response_format=FORMAT, accepted_models=[MODEL])
    assert result["choices"][0]["message"] == assistant()
    assert result["usage"]["total_tokens"] == 20
    with pytest.raises(StreamFailure, match="model_binding_required"):
        decode_saved_response(raw, response_format=FORMAT)


def test_stream_delivery_binds_actual_raw_bytes_and_excludes_reasoning_from_proof(
    tmp_path,
):
    root, archive, snapshot, raw = stream_episode(tmp_path)
    proof = verify_original_delivery(root, snapshot["snapshot_id"])
    assert proof["normal_response_proven"] and proof["eligible"]
    assert proof["response_format"] == FORMAT
    assert proof["response_model"] == MODEL
    assert "OPAQUE_CURRENT_RESPONSE" not in json.dumps(proof)
    assert (root / proof["response_blob_path"]).read_bytes() == raw
    record = read_json(archive.root / "responses" / f"{snapshot['snapshot_id']}.json")
    assert record["raw"]["sha256"] == hashlib.sha256(raw).hexdigest()
    reconstructed = decode_saved_response(
        raw, response_format=FORMAT, accepted_models=[MODEL]
    )
    assert record["raw"]["sha256"] != hashlib.sha256(wire(reconstructed)).hexdigest()


def test_decision_snapshot_can_restore_sse_proof_without_source_or_current_answer(
    tmp_path,
):
    root, _, snapshot, _ = stream_episode(tmp_path)
    checkpoint = select_snapshots(root, SPEC, diagnostic=True)["checkpoints"][0]
    assert checkpoint["snapshot_id"] == snapshot["snapshot_id"]
    before = file_sha(root / "EVIDENCE_MANIFEST.json")
    output = tmp_path / "decision-context"
    export_snapshot_context(root, checkpoint, output, diagnostic=True)
    assert file_sha(root / "EVIDENCE_MANIFEST.json") == before
    shutil.rmtree(root)
    loaded = load_snapshot_context(output)
    assert loaded["payload"]["stream"] is True
    assert loaded["payload"]["stream_options"] == dict(include_usage=True)
    assert "OPAQUE_CURRENT_RESPONSE" not in json.dumps(loaded["payload"])


def test_terminal_snapshot_uses_same_stream_assistant_and_restores_without_source(
    tmp_path,
):
    root, archive, snapshot, raw = stream_episode(tmp_path, tick=0, seal=False)
    receipt = capture_terminal(root, archive, snapshot)
    assert receipt["source_response_sha256"] == hashlib.sha256(raw).hexdigest()
    assert (
        receipt["model_inference_calls"] == receipt["physical_control_steps_added"] == 0
    )
    seal_directory(root)
    terminal = load_terminal_capture(root)
    assert terminal["payload"]["messages"][-3] == assistant()
    report = select_snapshots(root, SPEC, diagnostic=True)
    assert len(report["checkpoints"]) == 1
    checkpoint = report["checkpoints"][0]
    assert checkpoint["snapshot_kind"] == "terminal_delivery"
    output = tmp_path / "terminal-context"
    export_snapshot_context(root, checkpoint, output, diagnostic=True)
    shutil.rmtree(root)
    loaded = load_snapshot_context(output)
    assert loaded["payload"]["messages"][-3] == assistant()
    text = json.dumps(loaded["payload"]["messages"][-2:])
    assert all(
        marker not in text for marker in ("GOLD", "native_score", "private_truth")
    )


def test_terminal_rejects_assistant_that_differs_from_saved_stream(tmp_path):
    root, archive, snapshot, _ = stream_episode(tmp_path, seal=False)
    changed = assistant()
    changed["reasoning_content"] = "forged continuation"
    with pytest.raises(
        SnapshotEvidenceInvalid, match="assistant_not_original_response"
    ):
        capture_terminal(root, archive, snapshot, returned_assistant=changed)


@pytest.mark.parametrize(
    "raw",
    [
        sse_response().replace(b"data: [DONE]\n\n", b"data: [DONE]"),
        sse_response().replace(
            b'"finish_reason": "tool_calls"', b'"finish_reason": null'
        ),
        sse_response().replace(MODEL.encode(), b"other-model"),
        b"data: invalid-json\n\n",
    ],
    ids=["truncated_done", "missing_finish", "wrong_model", "invalid_json"],
)
def test_malformed_or_unbound_stream_is_not_eligible_delivery(tmp_path, raw):
    root, _, snapshot, _ = stream_episode(tmp_path, raw=raw)
    proof = verify_original_delivery(root, snapshot["snapshot_id"])
    assert proof["normal_response_proven"] is False
    assert proof["eligible"] is False
    assert proof["reasons"][0].startswith("original_response_")


def test_malformed_stream_terminal_fails_as_snapshot_evidence_invalid(tmp_path):
    root, archive, snapshot, _ = stream_episode(
        tmp_path, raw=b"data: invalid\n\n", seal=False
    )
    with pytest.raises(
        SnapshotEvidenceInvalid, match="original_response_stream_invalid_json"
    ):
        capture_terminal(root, archive, snapshot)


@pytest.mark.parametrize(
    "field,value",
    [
        ("response_format", None),
        ("response_model", "other-model"),
    ],
)
def test_stream_record_format_and_identity_are_not_inferred_from_body(
    tmp_path, field, value
):
    root, archive, snapshot, raw = stream_episode(tmp_path, seal=False)
    record = read_json(archive.root / "responses" / f"{snapshot['snapshot_id']}.json")
    record[field] = value
    with pytest.raises(SnapshotEvidenceInvalid):
        decode_original_response(record, raw)


def test_saved_stream_does_not_ignore_later_bytes_after_done_marker():
    raw = sse_response() + b"data: {}\n\n" * 10000
    with pytest.raises(StreamFailure, match="stream_data_after_done"):
        decode_saved_response(raw, response_format=FORMAT, accepted_models=[MODEL])


def test_stream_delivery_requires_public_transport_format_binding(tmp_path):
    root, _, snapshot, _ = stream_episode(tmp_path, seal=False)
    path = root / "controller/minimax_workspace/model_00000_response.json"
    public = read_json(path)
    public["transport"].pop("response_format")
    path.unlink()
    write_new(path, public)
    seal_directory(root)
    proof = verify_original_delivery(root, snapshot["snapshot_id"])
    assert proof["normal_response_proven"] is False
    assert proof["reasons"] == ["original_response_format_binding_mismatch"]


def test_legacy_delivery_proof_does_not_gain_stream_fields(tmp_path):
    root, _, snapshots = episode(tmp_path)
    proof = verify_original_delivery(root, snapshots[0]["snapshot_id"])
    assert proof["normal_response_proven"] is True
    assert "response_format" not in proof
