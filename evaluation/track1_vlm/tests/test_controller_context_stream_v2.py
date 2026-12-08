"""Versioned, private SSE continuity and immutable V3 delivery evidence."""

from copy import deepcopy
import hashlib
import json
import shutil

import pytest

from agentbench.controller_context import (
    ControllerContextArchive,
    ControllerContextError,
    restore_payload,
    restore_wire,
    verify_context_snapshot,
)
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
from test_controller_context_capture import anchor, payload
from test_snapshot_v3_evidence import SPEC, episode, images, terminal_result, wire


V1 = "openai-chat-sse.v1"
V2 = "openai-chat-sse.v2"
V3 = "openai-chat-sse.v3"
MODEL = "fixture/version"
ALIAS = "SYNTHETIC_CURRENT_REASONING_ALIAS"
CANONICAL = "SYNTHETIC_CURRENT_REASONING_CONTENT"
PRIOR = "SYNTHETIC_PRIOR_REASONING_ALIAS"


def event(delta=None, finish=None, *, usage=None):
    value = dict(
        model=MODEL,
        choices=(
            [] if delta is None else [dict(index=0, delta=delta, finish_reason=finish)]
        ),
    )
    if usage is not None:
        value["usage"] = usage
    return ("data: " + json.dumps(value, ensure_ascii=False) + "\n\n").encode()


def raw_response(*, finished=True):
    raw = event(dict(role="assistant", reasoning=ALIAS, reasoning_content=CANONICAL))
    raw += event(
        dict(
            tool_calls=[
                dict(
                    index=0,
                    id="action-final",
                    type="function",
                    function=dict(
                        name="robodojo_act", arguments='{"response":{"steps":1}}'
                    ),
                )
            ]
        )
    )
    if finished:
        raw += event({}, "tool_calls")
    raw += event(usage=dict(prompt_tokens=12, completion_tokens=8, total_tokens=20))
    return raw + b"data: [DONE]\n\n"


def versioned_episode(tmp_path, response_format, *, tick=1, error=False, seal=True):
    root, archive, previous = episode(
        tmp_path, ticks=(tick,), statuses=["prepared"], seal=False
    )
    body = restore_payload(archive.root, previous[0]["snapshot_id"])
    body["messages"][1]["reasoning"] = PRIOR
    body["messages"][1]["reasoning_content"] = "SYNTHETIC_PRIOR_CANONICAL"
    body["stream"] = True
    body["stream_options"] = dict(include_usage=True)
    snapshot = archive.before_dispatch(
        wire=wire(body),
        anchor=previous[0]["anchor"],
        current_observation=previous[0]["current_observation"],
    )
    archive.mark_dispatched(snapshot)
    raw = raw_response(finished=not error)
    if response_format == V3:
        # Bind every synthetic timestamp variation to this explicit response.
        frames = []
        for index, frame in enumerate(raw.split(b"\n\n")[:-1]):
            if frame == b"data: [DONE]":
                frames.append(frame + b"\n\n")
                continue
            value = json.loads(frame.removeprefix(b"data: "))
            value.update(id="synthetic-v3-response", created=10 + index)
            frames.append(("data: " + json.dumps(value) + "\n\n").encode())
        raw = b"".join(frames)
    if error:
        with pytest.raises(StreamFailure) as caught:
            decode_saved_response(
                raw, response_format=response_format, accepted_models=[MODEL]
            )
        failure = caught.value
        archive.after_error(
            snapshot,
            category=failure.category,
            http_status=200,
            raw=raw,
            complete=failure.complete,
            stream_diagnostic=failure.diagnostic,
        )
        result = None
    else:
        result = decode_saved_response(
            raw, response_format=response_format, accepted_models=[MODEL]
        )
        archive.after_response(
            snapshot,
            raw=raw,
            http_status=200,
            response_format=response_format,
            response_model=MODEL,
        )
        worker = read_json(root / "controller/minimax_workspace/worker.json")
        # Public transport receipt need not expose either opaque message field.
        public = deepcopy(result)
        message = public["choices"][0]["message"]
        for key in ("reasoning", "reasoning_content"):
            if key in message:
                opaque = message.pop(key)
                message[key + "_withheld"] = {
                    "sha256": hashlib.sha256(wire(opaque)).hexdigest()
                }
        write_new(
            root / "controller/minimax_workspace/model_00000_response.json",
            dict(
                response=public,
                transport=dict(
                    http_status=200,
                    transport_attempts=1,
                    request_model=worker["model"],
                    response_model=MODEL,
                    response_format=response_format,
                    endpoint=worker["endpoint"],
                    payload_sha256=snapshot["wire_sha256"],
                    response_sha256=hashlib.sha256(raw).hexdigest(),
                ),
            ),
        )
    if seal:
        seal_directory(root)
    return root, archive, snapshot, raw, result, body


@pytest.mark.parametrize("response_format", [V1, V2, V3])
def test_versioned_private_decode_and_exact_request_restore(tmp_path, response_format):
    root, archive, snapshot, raw, result, body = versioned_episode(
        tmp_path, response_format
    )
    assistant = result["choices"][0]["message"]
    assert assistant["reasoning_content"] == CANONICAL
    if response_format == V1:
        assert "reasoning" not in assistant
    else:
        assert assistant["reasoning"] == ALIAS
    assert restore_wire(archive.root, snapshot["snapshot_id"]) == wire(body)
    assert restore_payload(archive.root, snapshot["snapshot_id"]) == body
    restored = verify_context_snapshot(archive.root, snapshot["snapshot_id"])
    assert restored["verified"]
    assert all(
        not row["path"].startswith(("errors/", "responses/"))
        for row in restored["inventory"]
    )
    record = read_json(archive.root / "responses" / f"{snapshot['snapshot_id']}.json")
    assert decode_original_response(record, raw) == result
    proof = verify_original_delivery(root, snapshot["snapshot_id"])
    assert proof["normal_response_proven"] and proof["eligible"]
    assert proof["response_format"] == response_format
    assert ALIAS not in json.dumps(proof) and CANONICAL not in json.dumps(proof)


@pytest.mark.parametrize("response_format", [V2, V3])
def test_versioned_decision_bundle_restores_exact_prior_fields_without_current_response(
    tmp_path, response_format,
):
    root, _, snapshot, _, _, body = versioned_episode(tmp_path, response_format)
    checkpoint = select_snapshots(root, SPEC, diagnostic=True)["checkpoints"][0]
    assert checkpoint["snapshot_id"] == snapshot["snapshot_id"]
    source_sha = file_sha(root / "EVIDENCE_MANIFEST.json")
    output = tmp_path / "decision"
    export_snapshot_context(root, checkpoint, output, diagnostic=True)
    assert file_sha(root / "EVIDENCE_MANIFEST.json") == source_sha
    shutil.rmtree(root)
    loaded = load_snapshot_context(output)
    assert loaded["payload"] == body
    assert loaded["payload"]["messages"][1]["reasoning"] == PRIOR
    assert ALIAS not in json.dumps(loaded["payload"])
    assert CANONICAL not in json.dumps(loaded["payload"])


@pytest.mark.parametrize("response_format", [V2, V3])
def test_versioned_terminal_uses_complete_original_assistant_including_both_keys(
    tmp_path, response_format,
):
    root, archive, snapshot, raw, decoded, _ = versioned_episode(
        tmp_path, response_format, tick=0, seal=False
    )
    result = terminal_result()
    path = "controller/minimax_workspace/call_00000_result.json"
    write_new(root / path, result)
    assistant = decoded["choices"][0]["message"]
    receipt = capture_terminal_delivery(
        archive.root,
        snapshot,
        assistant=assistant,
        tool_results=[
            dict(
                role="tool", tool_call_id="action-final", content=wire(result).decode()
            )
        ],
        attachments=images(),
        native_tick=3,
        episode_id="ep",
        image_config={},
        tool_result_paths=[path],
    )
    assert receipt["source_response_sha256"] == hashlib.sha256(raw).hexdigest()
    seal_directory(root)
    terminal = load_terminal_capture(root)
    assert terminal["payload"]["messages"][-3] == assistant
    report = select_snapshots(root, SPEC, diagnostic=True)
    checkpoint = report["checkpoints"][0]
    assert checkpoint["snapshot_kind"] == "terminal_delivery"
    output = tmp_path / "terminal"
    export_snapshot_context(root, checkpoint, output, diagnostic=True)
    shutil.rmtree(root)
    loaded = load_snapshot_context(output)
    assert loaded["payload"]["messages"][-3]["reasoning"] == ALIAS
    assert loaded["payload"]["messages"][-3]["reasoning_content"] == CANONICAL


@pytest.mark.parametrize("response_format", [V2, V3])
@pytest.mark.parametrize("field", ["reasoning", "reasoning_content"])
def test_versioned_terminal_rejects_any_changed_original_opaque_field(
    tmp_path, field, response_format,
):
    root, archive, snapshot, _, decoded, _ = versioned_episode(
        tmp_path, response_format, tick=0, seal=False
    )
    result = terminal_result()
    path = "controller/minimax_workspace/call_00000_result.json"
    write_new(root / path, result)
    assistant = deepcopy(decoded["choices"][0]["message"])
    assistant[field] = "SYNTHETIC_FORGED_FIELD"
    with pytest.raises(SnapshotEvidenceInvalid, match="assistant_not_original"):
        capture_terminal_delivery(
            archive.root,
            snapshot,
            assistant=assistant,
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
    assert not (root / "private/controller_terminal").exists()


@pytest.mark.parametrize("response_format", [V1, V2, V3])
@pytest.mark.parametrize("response_model", [None, "", " ", "wrong/model"])
def test_stream_decode_requires_declared_matching_model_binding(
    response_format, response_model
):
    record = dict(response_format=response_format, response_model=response_model)
    with pytest.raises(SnapshotEvidenceInvalid):
        decode_original_response(record, raw_response())


@pytest.mark.parametrize("response_format", [V1, V2, V3])
def test_archive_requires_model_binding_for_stream_records(tmp_path, response_format):
    archive = ControllerContextArchive(tmp_path)
    snapshot = archive.before_dispatch(wire=wire(payload()), anchor=anchor())
    with pytest.raises(ControllerContextError, match="model_binding"):
        archive.after_response(
            snapshot,
            raw=raw_response(),
            http_status=200,
            response_format=response_format,
        )
    assert not (tmp_path / "responses").exists()


@pytest.mark.parametrize("response_format", [{}, [], 2, "openai-chat-sse.v99"])
def test_unknown_or_untyped_stream_format_is_never_inferred(tmp_path, response_format):
    archive = ControllerContextArchive(tmp_path)
    snapshot = archive.before_dispatch(wire=wire(payload()), anchor=anchor())
    with pytest.raises(ControllerContextError, match="response_format_invalid"):
        archive.after_response(
            snapshot,
            raw=raw_response(),
            http_status=200,
            response_format=response_format,
            response_model=MODEL,
        )
    with pytest.raises(SnapshotEvidenceInvalid):
        decode_original_response(
            dict(response_format=response_format, response_model=MODEL), raw_response()
        )
    assert not (tmp_path / "responses").exists()


@pytest.mark.parametrize("response_format", [V2, V3])
def test_versioned_failed_stream_diagnostic_is_private_metadata_and_never_delivery(
    tmp_path, response_format,
):
    root, archive, snapshot, raw, _, _ = versioned_episode(tmp_path, response_format, error=True)
    error = read_json(archive.root / "errors" / f"{snapshot['snapshot_id']}.json")
    diagnostic = error["stream_diagnostic"]
    assert diagnostic["schema"] == "agentbench.gateway-stream-failure.v1"
    assert diagnostic["category"] == "stream_missing_finish"
    assert diagnostic["response_format"] == response_format
    assert diagnostic["reported_usage"] == dict(
        prompt_tokens=12, completion_tokens=8, total_tokens=20
    )
    assert diagnostic["response_bytes"] == len(raw)
    assert ALIAS not in json.dumps(diagnostic) and CANONICAL not in json.dumps(
        diagnostic
    )
    assert not (archive.root / "responses" / f"{snapshot['snapshot_id']}.json").exists()
    proof = verify_original_delivery(root, snapshot["snapshot_id"])
    assert not proof["normal_response_proven"] and not proof["eligible"]
    assert proof["reasons"] == ["original_request_has_error_record"]


def test_legacy_error_record_does_not_gain_diagnostic_fields(tmp_path):
    archive = ControllerContextArchive(tmp_path)
    snapshot = archive.before_dispatch(wire=wire(payload()), anchor=anchor())
    record = archive.after_error(snapshot, category="transport_failure")
    assert set(record) == {
        "schema",
        "snapshot_id",
        "request_sha256",
        "wire_sha256",
        "utc",
        "category",
        "http_status",
        "complete",
        "raw",
        "body_omitted",
        "body_sha256",
        "opaque",
    }


@pytest.mark.parametrize("change", ["content", "category", "size", "schema"])
def test_error_diagnostic_cannot_carry_text_or_wrong_binding(tmp_path, change):
    raw = raw_response(finished=False)
    with pytest.raises(StreamFailure) as caught:
        decode_saved_response(raw, response_format=V2, accepted_models=[MODEL])
    diagnostic = deepcopy(caught.value.diagnostic)
    if change == "content":
        diagnostic["reasoning"] = ALIAS
    elif change == "category":
        diagnostic["category"] = "stream_transport_failure"
    elif change == "size":
        diagnostic["response_bytes"] += 1
    else:
        diagnostic["schema"] = "arbitrary.metadata"
    archive = ControllerContextArchive(tmp_path)
    snapshot = archive.before_dispatch(wire=wire(payload()), anchor=anchor())
    with pytest.raises(ControllerContextError, match="diagnostic"):
        archive.after_error(
            snapshot,
            category="stream_missing_finish",
            raw=raw,
            stream_diagnostic=diagnostic,
        )
    assert not (archive.root / "errors").exists()


@pytest.mark.parametrize("response_format", [V2, V3])
def test_versioned_public_format_mismatch_remains_unproven(tmp_path, response_format):
    root, _, snapshot, _, _, _ = versioned_episode(tmp_path, response_format, seal=False)
    path = root / "controller/minimax_workspace/model_00000_response.json"
    public = read_json(path)
    public["transport"]["response_format"] = V1
    path.unlink()
    write_new(path, public)
    seal_directory(root)
    proof = verify_original_delivery(root, snapshot["snapshot_id"])
    assert not proof["eligible"]
    assert proof["reasons"] == ["original_response_format_binding_mismatch"]
