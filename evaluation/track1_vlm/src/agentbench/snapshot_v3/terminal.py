"""Passive terminal public material and independently sealed V3 context seeds.

The terminal branch has never been a control input. Its permitted public return
projection is explicit; scores, reports, mutable paths and final results are not
copied. No function in this module projects context or contacts the simulator.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path

from ..controller_context import (
    _private_write,
    _transaction_complete,
    restore_payload,
    restore_wire,
    verify_context_snapshot,
)
from ..controller_context_export import (
    export_controller_context,
    load_controller_context_bundle,
    restore_controller_context_payload,
)
from ..image_transport import prepare_image_transport
from ..process_identity import resolve_process_rollout_identity
from ..storage import (
    encoded,
    file_sha,
    fingerprint,
    read_json,
    seal_directory,
    verify_directory,
    write_new,
)
from .evidence import (
    ARCHIVE,
    SnapshotEvidenceInvalid,
    bound_path,
    decode_original_response,
    sealed_episode,
    verify_copied_delivery,
    verify_original_delivery,
)

TERMINAL = "private/controller_terminal"
SCHEMA = "agentbench.snapshot-context.v3"
_PACKET_FIELDS = {
    "episode_id",
    "step_id",
    "task",
    "instruction",
    "remaining_steps",
    "max_episode_steps",
    "require_native_termination",
    "current_state",
    "current_eef",
    "rollout_finished",
}
_PREVIOUS_FIELDS = {
    "decision",
    "start_tick",
    "end_tick",
    "executed_steps",
    "terminal",
    "native_success",
}
_EEF_FIELDS = {
    "position",
    "quaternion_wxyz",
    "frame",
    "link",
    "gripper_opening_command",
    "rpy_degrees",
    "rpy_radians",
}


def _wire(value):
    return json.dumps(
        value, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode()


def terminal_public_result(result):
    """Whitelist a real returned packet; never accept the entire finish_pilot."""
    if (
        not isinstance(result, dict)
        or result.get("success") is not True
        or not isinstance(result.get("result"), dict)
    ):
        raise SnapshotEvidenceInvalid("terminal_public_tool_result_unavailable")
    packet = result["result"]
    if packet.get("rollout_finished") is not True:
        raise SnapshotEvidenceInvalid("terminal_public_return_not_terminal")
    public = {
        key: copy.deepcopy(value)
        for key, value in packet.items()
        if key in _PACKET_FIELDS
    }
    if (
        not {"episode_id", "step_id", "instruction", "current_state", "current_eef"}
        <= public.keys()
    ):
        raise SnapshotEvidenceInvalid("terminal_public_measurements_missing")
    eef = public["current_eef"]
    if not isinstance(eef, dict) or set(eef) != {"left", "right"}:
        raise SnapshotEvidenceInvalid("terminal_eef_invalid")
    public["current_eef"] = {
        arm: {
            key: copy.deepcopy(value)
            for key, value in pose.items()
            if key in _EEF_FIELDS
        }
        for arm, pose in eef.items()
    }
    previous = packet.get("previous_result")
    if isinstance(previous, dict):
        public["previous_result"] = {
            key: copy.deepcopy(value)
            for key, value in previous.items()
            if key in _PREVIOUS_FIELDS
        }
    return dict(success=True, result=public)


def capture_terminal_delivery(
    archive_root,
    snapshot,
    *,
    assistant,
    tool_results,
    attachments,
    native_tick,
    episode_id,
    image_config,
    tool_result_paths=None,
):
    """Copy one already-returned transaction, without changing live messages.

    ``tool_results`` are actual ordered tool messages from this response;
    ``attachments`` are the current original public camera image blocks already
    loaded by dispatch. Only these new terminal images are encoded once using
    the existing transport policy; all historical images stay byte-identical.
    """
    archive_root = Path(archive_root)
    base = restore_payload(archive_root, snapshot["snapshot_id"])
    original_wire = restore_wire(archive_root, snapshot["snapshot_id"])
    if hashlib.sha256(original_wire).hexdigest() != snapshot["wire_sha256"]:
        raise SnapshotEvidenceInvalid("terminal_source_wire_mismatch")
    if (
        snapshot["anchor"].get("episode_id") != episode_id
        or type(native_tick) is not int
        or native_tick < snapshot["anchor"]["native_tick"]
    ):
        raise SnapshotEvidenceInvalid("terminal_anchor_invalid")
    if (
        not isinstance(assistant, dict)
        or assistant.get("role", "assistant") != "assistant"
    ):
        raise SnapshotEvidenceInvalid("terminal_assistant_unavailable")
    response_record = read_json(
        archive_root / "responses" / f"{snapshot['snapshot_id']}.json"
    )
    response_raw = (archive_root / response_record["raw"]["path"]).read_bytes()
    original_response = decode_original_response(response_record, response_raw)
    actual_assistant = copy.deepcopy(original_response["choices"][0]["message"])
    actual_assistant["role"] = "assistant"
    actual_assistant.setdefault("content", None)
    if (
        actual_assistant != assistant
        or response_record.get("wire_sha256") != snapshot["wire_sha256"]
    ):
        raise SnapshotEvidenceInvalid("terminal_assistant_not_original_response")
    if not isinstance(tool_results, list) or not tool_results:
        raise SnapshotEvidenceInvalid("terminal_tool_results_missing")
    messages = [copy.deepcopy(assistant), *copy.deepcopy(tool_results)]
    if not _transaction_complete([*base["messages"], *messages]):
        raise SnapshotEvidenceInvalid("terminal_unmatched_tool_calls")
    calls = assistant.get("tool_calls") or []
    if len(calls) != len(tool_results) or any(
        m.get("tool_call_id") != call.get("id") for m, call in zip(tool_results, calls)
    ):
        raise SnapshotEvidenceInvalid("terminal_tool_result_order_invalid")
    if not isinstance(tool_result_paths, list) or len(tool_result_paths) != len(
        tool_results
    ):
        raise SnapshotEvidenceInvalid("terminal_actual_tool_return_proofs_required")
    episode_root = archive_root.parent.parent
    return_proofs = []
    for message, name in zip(tool_results, tool_result_paths):
        path = episode_root / name
        if (
            Path(name).is_absolute()
            or ".." in Path(name).parts
            or not path.resolve(strict=True).is_relative_to(episode_root.resolve())
        ):
            raise SnapshotEvidenceInvalid("terminal_return_proof_path_invalid")
        row = read_json(path)
        value = dict(success=row.get("success"), result=row.get("result"))
        if value != json.loads(message["content"]):
            raise SnapshotEvidenceInvalid("terminal_return_not_actual_dispatch")
        return_proofs.append(
            dict(path=name, sha256=file_sha(path), bytes=path.stat().st_size)
        )
    # Every return in this final batch must be a native public tool return. An
    # analysis-tool batch cannot be guessed into a physical terminal snapshot.
    original_hashes = []
    for call, message in zip(calls, messages[1:]):
        if call.get("function", {}).get("name") not in {
            "robodojo_act",
            "robodojo_start",
        }:
            raise SnapshotEvidenceInvalid("terminal_non_native_tool_batch_unsupported")
        original_hashes.append(hashlib.sha256(message["content"].encode()).hexdigest())
        value = json.loads(message["content"])
        if call is calls[-1]:
            value = terminal_public_result(value)
        else:
            # Earlier results are still real public returns; whitelist the
            # packet with a terminal marker only for projection validation.
            clone = copy.deepcopy(value)
            clone["result"]["rollout_finished"] = True
            value = terminal_public_result(clone)
            value["result"]["rollout_finished"] = False
        if value["result"]["episode_id"] != episode_id:
            raise SnapshotEvidenceInvalid("terminal_tool_episode_mismatch")
        message["content"] = _wire(value).decode()
    if (
        messages[-1]["role"] != "tool"
        or json.loads(messages[-1]["content"])["result"]["step_id"] != native_tick
    ):
        raise SnapshotEvidenceInvalid("terminal_public_cutoff_mismatch")
    if (
        not isinstance(attachments, list)
        or len(attachments) != 3
        or any(b.get("type") != "image_url" for b in attachments)
    ):
        raise SnapshotEvidenceInvalid("terminal_three_original_camera_images_required")
    converted, image_audit = prepare_image_transport(
        {"messages": [{"role": "user", "content": copy.deepcopy(attachments)}]},
        image_config,
    )
    current = converted["messages"][0]
    for block in current["content"]:
        if isinstance(block.get("image_url"), dict):
            block["image_url"]["detail"] = "high"
    body = copy.deepcopy(base)
    body["messages"].extend([*messages, current])
    if not _transaction_complete(body["messages"]):
        raise SnapshotEvidenceInvalid("terminal_transaction_not_closed")
    wire = _wire(body)
    root = archive_root.parent / "controller_terminal"
    receipt = dict(
        schema="agentbench.terminal-delivery.v3",
        snapshot_id=f"terminal-{snapshot['snapshot_id']}",
        snapshot_kind="terminal_delivery",
        episode_id=episode_id,
        cutoff_native_step=native_tick,
        source_request_snapshot_id=snapshot["snapshot_id"],
        source_request_wire_sha256=snapshot["wire_sha256"],
        historical_wire_sha256=hashlib.sha256(wire).hexdigest(),
        wire_bytes=len(wire),
        original_tool_result_sha256=original_hashes,
        tool_call_ids=[call["id"] for call in calls],
        actual_assistant_sha256=fingerprint(assistant),
        source_response_sha256=hashlib.sha256(response_raw).hexdigest(),
        actual_tool_return_proofs=return_proofs,
        image_transport=image_audit,
        terminal_image_count=3,
        projection_policy="terminal_public_measurements_and_actual_acks.v3",
        original_prefix_unchanged=True,
        context_projection_calls_added=0,
        model_inference_calls=0,
        physical_control_steps_added=0,
        never_transmitted=True,
        primary_column_eligible=False,
    )
    _private_write(root / "payload.json", wire)
    _private_write(root / "record.json", encoded(receipt))
    return receipt


def capture_terminal_from_dispatch(policy, transport, rollout, call, returned):
    """Gateway hook after original dispatch; do not invoke its handler twice."""
    if getattr(rollout, "phase", None) != "done" or call.get("function", {}).get(
        "name"
    ) not in {"robodojo_act", "robodojo_start"}:
        return None
    archive = transport.controller_context_archive
    snapshot = transport.controller_context_snapshot
    if archive is None or snapshot is None:
        raise SnapshotEvidenceInvalid("terminal_original_request_missing")
    result, attachments, _ = returned
    # _model already appended the actual normalized assistant before dispatch.
    # Use only this batch's suffix; never the unprojected final message history.
    start = next(
        (
            i
            for i in range(len(policy.messages) - 1, -1, -1)
            if policy.messages[i].get("role") == "assistant"
            and any(
                c.get("id") == call["id"]
                for c in policy.messages[i].get("tool_calls", [])
            )
        ),
        None,
    )
    if start is None:
        raise SnapshotEvidenceInvalid("terminal_actual_assistant_missing")
    suffix = copy.deepcopy(policy.messages[start:])
    suffix.append(
        dict(role="tool", tool_call_id=call["id"], content=_wire(result).decode())
    )
    return capture_terminal_delivery(
        archive.root,
        snapshot,
        assistant=suffix[0],
        tool_results=suffix[1:],
        attachments=attachments,
        native_tick=rollout.tick,
        episode_id=rollout.episode,
        image_config=transport.config,
        tool_result_paths=[
            f"controller/minimax_workspace/call_{index:05d}_result.json"
            for index in range(policy.call_index - len(suffix) + 1, policy.call_index)
        ],
    )


def load_terminal_capture(episode):
    root, entries = sealed_episode(episode)
    record = read_json(bound_path(root, f"{TERMINAL}/record.json", entries))
    raw = bound_path(root, f"{TERMINAL}/payload.json", entries).read_bytes()
    payload = json.loads(raw)
    if (
        record.get("schema") != "agentbench.terminal-delivery.v3"
        or record.get("never_transmitted") is not True
        or record.get("primary_column_eligible") is not False
        or record.get("historical_wire_sha256") != hashlib.sha256(raw).hexdigest()
        or record.get("wire_bytes") != len(raw)
        or not _transaction_complete(payload.get("messages"))
    ):
        raise SnapshotEvidenceInvalid("terminal_capture_invalid")
    sid = record["source_request_snapshot_id"]
    base = restore_payload(root / ARCHIVE, sid)
    if payload.get("messages", [])[: len(base["messages"])] != base["messages"] or any(
        payload.get(k) != v for k, v in base.items() if k != "messages"
    ):
        raise SnapshotEvidenceInvalid("terminal_historical_prefix_changed")
    if (
        record["source_request_wire_sha256"]
        != hashlib.sha256(restore_wire(root / ARCHIVE, sid)).hexdigest()
    ):
        raise SnapshotEvidenceInvalid("terminal_original_wire_mismatch")
    proof = verify_original_delivery(root, sid)
    if not proof["normal_response_proven"]:
        raise SnapshotEvidenceInvalid("terminal_predecessor_delivery_unproven")
    response_raw = (root / proof["response_blob_path"]).read_bytes()
    response = decode_original_response(
        proof, response_raw, accepted_models=[proof["response_model"]]
    )
    expected_assistant = copy.deepcopy(response["choices"][0]["message"])
    expected_assistant["role"] = "assistant"
    expected_assistant.setdefault("content", None)
    suffix = payload["messages"][len(base["messages"]) :]
    if (
        not suffix
        or suffix[0] != expected_assistant
        or record.get("actual_assistant_sha256") != fingerprint(expected_assistant)
        or record.get("source_response_sha256")
        != hashlib.sha256(response_raw).hexdigest()
    ):
        raise SnapshotEvidenceInvalid("terminal_assistant_provenance_mismatch")
    calls = expected_assistant.get("tool_calls") or []
    returns = suffix[1:-1]
    if len(calls) != len(returns) or len(
        record.get("actual_tool_return_proofs", [])
    ) != len(returns):
        raise SnapshotEvidenceInvalid("terminal_return_proof_incomplete")
    for call, message, descriptor in zip(
        calls, returns, record["actual_tool_return_proofs"]
    ):
        path = bound_path(root, descriptor["path"], entries)
        if (
            descriptor != entries[descriptor["path"]]
            or message.get("tool_call_id") != call["id"]
        ):
            raise SnapshotEvidenceInvalid("terminal_return_proof_mismatch")
        native = read_json(path)
        value = dict(success=native.get("success"), result=native.get("result"))
        terminal_flag = value["result"].get("rollout_finished")
        value["result"]["rollout_finished"] = True
        expected = terminal_public_result(value)
        expected["result"]["rollout_finished"] = terminal_flag
        if json.loads(message["content"]) != expected:
            raise SnapshotEvidenceInvalid("terminal_public_projection_changed")
    return dict(metadata=record, payload=payload)


def export_snapshot_context(episode, checkpoint, output, diagnostic=False):
    """Seal a V3 wrapper, with current-response proof outside replay input."""
    root, entries = sealed_episode(episode)
    identity = resolve_process_rollout_identity(root, verify_seal=False)
    if type(diagnostic) is not bool:
        raise SnapshotEvidenceInvalid("snapshot_diagnostic_flag_invalid")
    if identity["diagnostic_only"] and not diagnostic:
        raise SnapshotEvidenceInvalid("diagnostic_source_requires_diagnostic_context")
    if checkpoint.get("source_manifest_sha256") != file_sha(
        root / "EVIDENCE_MANIFEST.json"
    ):
        raise SnapshotEvidenceInvalid("checkpoint_source_seal_mismatch")
    if any(
        checkpoint.get(key) != identity[key]
        for key in ("episode_id", "task_name", "layout_id")
    ):
        raise SnapshotEvidenceInvalid("checkpoint_episode_identity_mismatch")
    if identity["diagnostic_only"] and checkpoint.get("diagnostic_only") is not True:
        raise SnapshotEvidenceInvalid("checkpoint_source_diagnostic_taint_missing")
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if output.resolve().is_relative_to(root) or root.is_relative_to(output.resolve()):
        raise SnapshotEvidenceInvalid("snapshot_context_output_must_be_outside_source")
    output.mkdir(parents=True)
    os.chmod(output, 0o700)
    kind = checkpoint["snapshot_kind"]
    if kind == "decision_boundary":
        export_controller_context(
            root,
            output / "private/historical",
            checkpoint["snapshot_id"],
            diagnostic=diagnostic,
        )
        historical = load_controller_context_bundle(output / "private/historical")
        source = copy.deepcopy(historical["source"])
        if checkpoint.get("cutoff_native_step") != source["native_tick"]:
            raise SnapshotEvidenceInvalid(
                "checkpoint_cutoff_not_historical_observation"
            )
        payload = restore_controller_context_payload(output / "private/historical")
        proof = verify_original_delivery(root, checkpoint["snapshot_id"])
        if checkpoint.get("delivery") != proof:
            raise SnapshotEvidenceInvalid("checkpoint_delivery_proof_changed")
        _private_write(output / "private/delivery.json", encoded(proof))
        for row in proof["inventory"]:
            _private_write(
                output / "private/original_delivery" / row["path"],
                bound_path(root, row["path"], entries).read_bytes(),
            )
    elif kind == "terminal_delivery":
        terminal = load_terminal_capture(root)
        if terminal["metadata"]["snapshot_id"] != checkpoint["snapshot_id"]:
            raise SnapshotEvidenceInvalid("terminal_checkpoint_id_mismatch")
        payload = terminal["payload"]
        if (
            checkpoint.get("cutoff_native_step")
            != terminal["metadata"]["cutoff_native_step"]
        ):
            raise SnapshotEvidenceInvalid("checkpoint_cutoff_not_terminal_observation")
        sid = terminal["metadata"]["source_request_snapshot_id"]
        export_controller_context(
            root, output / "private/historical", sid, diagnostic=diagnostic
        )
        source = copy.deepcopy(
            load_controller_context_bundle(output / "private/historical")["source"]
        )
        _private_write(
            output / "private/terminal.json",
            (root / TERMINAL / "record.json").read_bytes(),
        )
        _private_write(
            output / "private/payload.json",
            (root / TERMINAL / "payload.json").read_bytes(),
        )
        proof = verify_original_delivery(root, sid)
        _private_write(output / "private/delivery.json", encoded(proof))
        for row in proof["inventory"]:
            _private_write(
                output / "private/original_delivery" / row["path"],
                bound_path(root, row["path"], entries).read_bytes(),
            )
        for row in terminal["metadata"]["actual_tool_return_proofs"]:
            _private_write(
                output / "private/terminal_proofs" / row["path"],
                bound_path(root, row["path"], entries).read_bytes(),
            )
    else:
        raise SnapshotEvidenceInvalid("unknown_snapshot_kind")
    wire_sha = hashlib.sha256(_wire(payload)).hexdigest()
    if checkpoint.get("historical_wire_sha256") != wire_sha:
        raise SnapshotEvidenceInvalid("checkpoint_wire_mismatch")
    metadata = dict(
        source,
        schema=SCHEMA,
        episode=str(root),
        **{
            key: copy.deepcopy(checkpoint[key])
            for key in (
                "episode_id",
                "task_name",
                "layout_id",
                "snapshot_id",
                "snapshot_kind",
                "cutoff_native_step",
                "source_manifest_sha256",
                "historical_wire_sha256",
            )
        },
    )
    metadata.update(
        checkpoint=copy.deepcopy(checkpoint),
        diagnostic_only=identity["diagnostic_only"] or diagnostic,
        source_diagnostic_only=identity["diagnostic_only"],
        leaderboard_eligible=not (identity["diagnostic_only"] or diagnostic)
        and checkpoint.get("eligible") is True,
        primary_column_eligible=kind == "decision_boundary"
        and checkpoint.get("eligible") is True,
    )
    _private_write(output / "private/metadata.json", encoded(metadata))
    write_new(
        output / "public/checkpoint.json",
        {
            key: copy.deepcopy(checkpoint[key])
            for key in (
                "snapshot_id",
                "snapshot_kind",
                "cutoff_native_step",
                "historical_wire_sha256",
            )
        },
    )
    seal_directory(output)
    load_snapshot_context(output)
    return dict(
        schema=SCHEMA,
        output=str(output.resolve()),
        snapshot_id=checkpoint["snapshot_id"],
        snapshot_kind=kind,
        historical_wire_sha256=wire_sha,
        model_inference_calls=0,
        physical_control_steps_added=0,
    )


def load_snapshot_context(root):
    """Restore a branch seed without its source episode or later responses."""
    root = Path(root)
    verify_directory(root)
    metadata = read_json(root / "private/metadata.json")
    if metadata.get("schema") != SCHEMA:
        raise SnapshotEvidenceInvalid("snapshot_context_schema_invalid")
    historical = load_controller_context_bundle(root / "private/historical")
    source = historical["source"]
    base = restore_controller_context_payload(root / "private/historical")
    original = read_json(
        root / "private/historical/private/source_evidence_manifest.json"
    )
    entries = {row["path"]: row for row in original["files"]}
    for key in (
        "candidate_identity",
        "rollout_identity",
        "controller_generation",
        "source_manifest_sha256",
        "episode_id",
        "task_name",
        "layout_id",
        "source_diagnostic_only",
    ):
        if source.get(key) != metadata.get(key):
            raise SnapshotEvidenceInvalid(
                "snapshot_context_historical_binding_mismatch"
            )
    checkpoint = metadata.get("checkpoint")
    fields = (
        "episode_id",
        "task_name",
        "layout_id",
        "snapshot_id",
        "snapshot_kind",
        "cutoff_native_step",
        "source_manifest_sha256",
        "historical_wire_sha256",
    )
    if not isinstance(checkpoint, dict) or any(
        checkpoint.get(key) != metadata.get(key) for key in fields
    ):
        raise SnapshotEvidenceInvalid("snapshot_context_checkpoint_projection_mismatch")
    if metadata.get("diagnostic_only") != source["diagnostic_only"] or (
        source["source_diagnostic_only"]
        and checkpoint.get("diagnostic_only") is not True
    ):
        raise SnapshotEvidenceInvalid("snapshot_context_diagnostic_taint_changed")
    if type(checkpoint.get("eligible")) is not bool:
        raise SnapshotEvidenceInvalid("snapshot_checkpoint_eligibility_invalid")
    expected_formal = not metadata["diagnostic_only"] and checkpoint["eligible"]
    expected_primary = (
        metadata["snapshot_kind"] == "decision_boundary" and checkpoint["eligible"]
    )
    if (
        metadata.get("leaderboard_eligible") is not expected_formal
        or metadata.get("primary_column_eligible") is not expected_primary
    ):
        raise SnapshotEvidenceInvalid("snapshot_context_eligibility_projection_changed")
    cutoff = metadata.get("cutoff_native_step")
    event_steps = checkpoint.get("native_event_steps", [])
    event_ids = checkpoint.get("native_event_ids", [])
    if (
        type(cutoff) is not int
        or cutoff < 0
        or not isinstance(event_steps, list)
        or not isinstance(event_ids, list)
        or len(event_steps) != len(event_ids)
        or any(type(step) is not int or not 0 <= step <= cutoff for step in event_steps)
        or any(not isinstance(sid, str) or not sid for sid in event_ids)
        or len(set(event_ids)) != len(event_ids)
        or checkpoint.get("observation_delays", [])
        != [cutoff - step for step in event_steps]
    ):
        raise SnapshotEvidenceInvalid("snapshot_event_cutoff_or_delay_invalid")
    proof = read_json(root / "private/delivery.json")
    if proof.get("source_manifest_sha256") != metadata["source_manifest_sha256"]:
        raise SnapshotEvidenceInvalid("snapshot_delivery_source_seal_mismatch")
    snapshot = verify_context_snapshot(
        root / "private/historical" / ARCHIVE, source["snapshot_id"]
    )["snapshot"]
    proven = verify_copied_delivery(
        proof,
        root / "private/original_delivery",
        entries,
        metadata["candidate_identity"],
        snapshot,
    )
    if metadata["snapshot_kind"] == "decision_boundary":
        payload = base
        if metadata["cutoff_native_step"] != source["native_tick"]:
            raise SnapshotEvidenceInvalid("snapshot_cutoff_not_historical_observation")
        for key in ("historical_wire_sha256", "snapshot_id"):
            if source.get(key) != metadata.get(key):
                raise SnapshotEvidenceInvalid(
                    "snapshot_context_historical_binding_mismatch"
                )
        if metadata["checkpoint"].get("delivery") != proof or (
            metadata["checkpoint"].get("eligible") and not proven
        ):
            raise SnapshotEvidenceInvalid("snapshot_context_delivery_mismatch")
    elif metadata["snapshot_kind"] == "terminal_delivery":
        raw = (root / "private/payload.json").read_bytes()
        payload = json.loads(raw)
        record = read_json(root / "private/terminal.json")
        if (
            record.get("never_transmitted") is not True
            or record.get("historical_wire_sha256") != hashlib.sha256(raw).hexdigest()
        ):
            raise SnapshotEvidenceInvalid("snapshot_terminal_binding_mismatch")
        if (
            not proven
            or record.get("source_request_snapshot_id") != source["snapshot_id"]
            or record.get("snapshot_id") != metadata["snapshot_id"]
        ):
            raise SnapshotEvidenceInvalid("snapshot_terminal_predecessor_mismatch")
        if metadata["cutoff_native_step"] != record["cutoff_native_step"]:
            raise SnapshotEvidenceInvalid("snapshot_cutoff_not_terminal_observation")
        if (
            any(payload.get(k) != v for k, v in base.items() if k != "messages")
            or payload["messages"][: len(base["messages"])] != base["messages"]
        ):
            raise SnapshotEvidenceInvalid("snapshot_terminal_prefix_changed")
        for source_name, copied_name in (
            (f"{TERMINAL}/record.json", "private/terminal.json"),
            (f"{TERMINAL}/payload.json", "private/payload.json"),
        ):
            if (
                entries[source_name]["sha256"] != file_sha(root / copied_name)
                or entries[source_name]["bytes"] != (root / copied_name).stat().st_size
            ):
                raise SnapshotEvidenceInvalid(
                    "snapshot_terminal_not_bound_to_original_seal"
                )
        for descriptor in record["actual_tool_return_proofs"]:
            if entries.get(descriptor["path"]) != descriptor:
                raise SnapshotEvidenceInvalid("snapshot_terminal_return_not_bound")
            bound_path(root / "private/terminal_proofs", descriptor["path"], entries)
    else:
        raise SnapshotEvidenceInvalid("unknown_snapshot_kind")
    if hashlib.sha256(_wire(payload)).hexdigest() != metadata[
        "historical_wire_sha256"
    ] or not _transaction_complete(payload.get("messages")):
        raise SnapshotEvidenceInvalid("snapshot_context_wire_or_transaction_invalid")
    return dict(metadata=metadata, payload=payload)
