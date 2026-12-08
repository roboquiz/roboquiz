"""Causal, provider-neutral native milestone archives; no inference or simulation.

Large rollout media are not scanned wholesale. Every file used by this reader
is checked against the original immutable manifest before it is interpreted.
Current response bytes are used only as delivery evidence, never as task truth
or as the restored request body.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import re
from urllib.parse import urlsplit

import numpy as np

from ..controller_context import restore_payload, verify_context_snapshot
from ..controller_context_export import _boundary
from ..process_evidence import _goal_physical_source
from ..process_semantics import AUDITED_NATIVE_SHA256, _atoms, _canonical_program
from ..snapshot_v3.evidence import (
    SnapshotEvidenceInvalid,
    bound_path,
    decode_original_response,
)
from ..snapshot_v3.selection import registered_entry_events
from ..storage import (
    file_sha,
    fingerprint,
    read_json,
    seal_directory,
    write_bytes_new,
    write_new,
)
from .instruction_contract import verify_instruction

ARCHIVE = "private/controller_context"
CAMERAS = {"cam_head", "cam_left_wrist", "cam_right_wrist"}


def _manifest_path(root):
    # Current v4 rollout episodes seal as manifest.json; older snapshot bundles
    # use EVIDENCE_MANIFEST.json. Neither name implies a weaker verification.
    paths = [
        root / name
        for name in ("manifest.json", "EVIDENCE_MANIFEST.json")
        if (root / name).exists()
    ]
    if len(paths) != 1:
        raise SnapshotEvidenceInvalid("source_manifest_missing_or_ambiguous")
    return paths[0]


def _source(episode):
    original = Path(episode)
    if original.is_symlink():
        raise SnapshotEvidenceInvalid("sealed_episode_required")
    root = original.resolve(strict=True)
    path = _manifest_path(root)
    if path.is_symlink() or not path.is_file():
        raise SnapshotEvidenceInvalid("sealed_episode_required")
    manifest = read_json(path)
    if not isinstance(manifest, dict):
        raise SnapshotEvidenceInvalid("source_manifest_invalid")
    rows = manifest.get("files")
    if manifest.get("schema") != "agentbench.evidence.v1" or not isinstance(rows, list):
        raise SnapshotEvidenceInvalid("source_manifest_invalid")
    entries = {row["path"]: row for row in rows}
    if len(entries) != len(rows):
        raise SnapshotEvidenceInvalid("source_manifest_duplicate_path")
    for name, row in entries.items():
        if (
            not isinstance(name, str)
            or Path(name).is_absolute()
            or ".." in Path(name).parts
            or not re.fullmatch(r"[0-9a-f]{64}", str(row.get("sha256", "")))
            or type(row.get("bytes")) is not int
            or row["bytes"] < 0
        ):
            raise SnapshotEvidenceInvalid("source_manifest_inventory_invalid")
    return root, entries


def _json(root, name, entries):
    return read_json(bound_path(root, name, entries))


def _descriptor(root, descriptor, entries):
    if not isinstance(descriptor, dict) or not isinstance(descriptor.get("path"), str):
        raise SnapshotEvidenceInvalid("causal_descriptor_missing")
    path = bound_path(root, descriptor["path"], entries)
    if descriptor.get("sha256") != file_sha(path):
        raise SnapshotEvidenceInvalid("causal_descriptor_checksum")
    return path


def _identity(result, worker, observed_models=()):
    """Use sealed receipts, including modern generic model profiles."""
    if not isinstance(result, dict) or not isinstance(worker, dict):
        raise SnapshotEvidenceInvalid("source_model_identity_missing")
    profile = worker.get("model_profile") or result.get("model") or {}
    candidate = worker.get("candidate_identity_receipt") or {}
    if not isinstance(profile, dict) or not isinstance(candidate, dict):
        raise SnapshotEvidenceInvalid("source_model_identity_missing")
    model = profile.get("model") or candidate.get("model") or worker.get("model")
    provider = (
        profile.get("provider") or candidate.get("provider") or worker.get("provider")
    )
    endpoint = (
        profile.get("base_url") or candidate.get("endpoint") or worker.get("endpoint")
    )
    if endpoint is None and provider == "codex-app-server":
        endpoint = "codex-app-server"
    if endpoint and endpoint != "codex-app-server":
        parsed = urlsplit(endpoint)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.netloc
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
        ):
            raise SnapshotEvidenceInvalid("source_model_endpoint_invalid")
    if not all(
        isinstance(value, str) and value for value in (model, provider, endpoint)
    ):
        raise SnapshotEvidenceInvalid("source_model_identity_missing")
    if worker.get("model") not in (None, model):
        raise SnapshotEvidenceInvalid("source_model_identity_mismatch")
    if result.get("model", {}).get("model") not in (None, model):
        raise SnapshotEvidenceInvalid("source_model_identity_mismatch")
    aliases = candidate.get("accepted_response_models") or worker.get(
        "accepted_response_models"
    )
    alias_scope = "explicit_sealed_candidate_receipt"
    if aliases is None:
        # Generic model clients archive the actual provider model name in their
        # host transport receipt. An API routing alias often differs from that
        # name (and cannot be guessed from the requested string). The actual
        # response bytes must independently agree in _delivery below.
        aliases = sorted({model, *observed_models})
        alias_scope = "sealed_host_response_metadata_and_request_model"
    if (
        not isinstance(aliases, list)
        or not aliases
        or any(not isinstance(v, str) or not v for v in aliases)
    ):
        raise SnapshotEvidenceInvalid("source_model_aliases_invalid")
    return dict(
        provider=provider,
        model=model,
        endpoint=endpoint,
        reasoning_effort=profile.get(
            "reasoning_effort", worker.get("reasoning_effort")
        ),
        accepted_response_models=sorted(set(aliases)),
        response_alias_scope=alias_scope,
        generation={
            key: copy.deepcopy(profile[key])
            for key in (
                "temperature",
                "max_output_tokens",
                "output_token_field",
                "replay_reasoning",
                "extra_body",
                "transport",
            )
            if key in profile
        },
    )


def _model_identity(root, entries, result, worker):
    observed = set()
    for name in entries:
        if re.fullmatch(
            r"controller/minimax_workspace/model_[0-9]{5}_response\.json", name
        ):
            value = _json(root, name, entries)
            model = value.get("transport", {}).get("response_model")
            if isinstance(model, str) and model:
                observed.add(model)
    return _identity(result, worker, observed)


def _native_frames(root, entries, result):
    names = sorted(
        name
        for name in entries
        if re.fullmatch(r"private/process_trace/step-[0-9]{6}\.json", name)
    )
    if not names:
        raise SnapshotEvidenceInvalid("native_frames_missing")
    frames = []
    for index, name in enumerate(names):
        if name != f"private/process_trace/step-{index:06d}.json":
            raise SnapshotEvidenceInvalid("native_frame_step_gap")
        frame = _json(root, name, entries)
        if not isinstance(frame, dict):
            raise SnapshotEvidenceInvalid("native_frame_identity_mismatch")
        if (
            frame.get("native_step_id") != index
            or frame.get("episode_id") != result["episode_id"]
            or frame.get("task_name") != result["task_name"]
        ):
            raise SnapshotEvidenceInvalid("native_frame_identity_mismatch")
        frames.append(frame)
    declared = result.get("process_evidence", {}).get("native_control_steps")
    if declared is None:
        declared = result.get("recording", {}).get("native_control_steps")
    if declared is None:
        declared = result.get("execution", {}).get("native_control_steps")
    if declared is not None and declared != len(frames) - 1:
        raise SnapshotEvidenceInvalid("native_frame_count_mismatch")
    return frames


def _press_segments(registration):
    original = _canonical_program(registration["check_list"][0])
    blue = []
    for index, program in enumerate(original):
        labels = {args.get("label") for _, args in _atoms(program)}
        if "button2" in labels:
            blue.append(index)
    # Two blue down/up pairs delimit the original expanded queue. No score or
    # prose parser is used to guess nL; 2*nL+2 is the first blue-release index+1.
    if (
        len(blue) != 4
        or blue[1] != blue[0] + 1
        or blue[3] != blue[2] + 1
        or blue[-1] != len(original) - 1
    ):
        raise SnapshotEvidenceInvalid("native_press_segment_registration_invalid")
    left, right = (blue[0] // 2), ((blue[2] - blue[1] - 1) // 2)
    if blue[0] != 2 * left or blue[2] - blue[1] - 1 != 2 * right:
        raise SnapshotEvidenceInvalid("native_press_segment_registration_invalid")
    return [2 * left + 2, 2 * left + 2 * right + 4]


def _formal_outcome(root, entries, result, last_step):
    name = "sim/evaluation_outcome.json"
    if name not in entries:
        return None
    value = _json(root, name, entries)
    if value.get("native_success") is not True:
        return None
    source_id = result.get(
        "source_episode_id", result.get("scene", {}).get("source_episode_id")
    )
    if (
        not isinstance(source_id, str)
        or not source_id
        or value.get("complete") is not True
        or value.get("valid_for_success_rate") is not True
        or value.get("status") != "native_completed"
        or value.get("native_control_steps") != last_step
        or type(last_step) is not int
        or last_step <= 0
        or value.get("evaluation_case", {}).get("source_episode_id") != source_id
    ):
        raise SnapshotEvidenceInvalid("formal_native_outcome_success_not_bound")
    return dict(
        outcome="success",
        verified=True,
        native_step_id=last_step,
        sha256=entries[name]["sha256"],
        path=name,
    )


def _events(task, layout, registration, frames, formal_outcome=None):
    slots = layout["slots"]
    modes = {slot["trigger"]["mode"] for slot in slots}
    if modes == {"native_success"}:
        found = next(
            (
                frame
                for frame in frames
                if frame["native_step_id"] > 0
                and frame["reward_state"].get("environment", {}).get("end_flag")
                == [True]
                and frame["reward_state"].get("environment", {}).get("success")
                == [True]
            ),
            None,
        )
        if found is None and formal_outcome is not None:
            found = frames[formal_outcome["native_step_id"]]
        raw = (
            []
            if found is None
            else [
                dict(
                    native_event_id=f"native_success:{found['native_step_id']:06d}",
                    native_event_step=found["native_step_id"],
                    entry_index=0,
                    collection="native_success",
                    mode="actual_termination",
                    final_slot=True,
                )
            ]
        )
    else:
        segment = modes == {"native_check_segment"}
        raw = registered_entry_events(
            registration,
            frames,
            source_kind="native_check_segment" if segment else "native_score_node",
            segment_ends=_press_segments(registration) if segment else None,
        )
        actual_count = 2 if segment else len(registration["score_list"][0])
        if actual_count != len(slots):
            raise SnapshotEvidenceInvalid("native_registered_slot_count_mismatch")
        if not segment and modes != {registration["score_meta"][0]["mode"]}:
            raise SnapshotEvidenceInvalid("native_registered_slot_mode_mismatch")
    result = []
    for event in raw:
        index = event["entry_index"]
        if not 0 <= index < len(slots):
            raise SnapshotEvidenceInvalid("native_event_slot_out_of_range")
        slot = slots[index]
        declared = slot["trigger"].get("native_score_entry_index", index)
        if declared != index:
            raise SnapshotEvidenceInvalid("native_slot_entry_identity_mismatch")
        result.append(dict(event, stage_id=slot["stage_id"], slot_id=slot["slot_id"]))
    return result


def _context(root, sid, entries):
    receipt = verify_context_snapshot(root / ARCHIVE, sid)
    for row in receipt["inventory"]:
        path = bound_path(root, f"{ARCHIVE}/{row['path']}", entries)
        if row["sha256"] != file_sha(path) or row["bytes"] != path.stat().st_size:
            raise SnapshotEvidenceInvalid("historical_context_not_bound_to_source_seal")
    return receipt, restore_payload(root / ARCHIVE, sid)


def _images_proven(payload, snapshot):
    observation = snapshot.get("current_observation") or {}
    tick = snapshot["anchor"]["native_tick"]
    found = set()
    converted = {
        item.get("source_data_url_sha256"): item.get("transmitted_data_url_sha256")
        for item in (snapshot.get("image_transport") or {}).get("images", [])
    }
    for item in observation.get("images", []):
        camera = item.get("camera", item.get("source_reference", {}).get("camera"))
        camera = "cam_head" if camera == "cam_high" else camera
        digest = item.get("source_reference", {}).get("data_url_sha256")
        digest = converted.get(digest, digest)
        for descriptor in snapshot.get("images", []):
            if descriptor.get("data_url_sha256") == digest and camera in CAMERAS:
                value = payload
                for component in descriptor["payload_path"]:
                    value = value[component]
                if (
                    isinstance(value, str)
                    and hashlib.sha256(value.encode()).hexdigest() == digest
                ):
                    found.add(camera)
    if observation.get("native_tick", tick) != tick:
        return False
    # Older archives identify real cameras in their original public carrier.
    marker = "source steps/tools/paths are exact: "
    for message in payload.get("messages", []):
        blocks = message.get("content")
        if message.get("role") != "user" or not isinstance(blocks, list):
            continue
        images = [b for b in blocks if b.get("type") == "image_url"]
        for block in blocks:
            if block.get("type") != "text" or marker not in block.get("text", ""):
                continue
            try:
                refs = json.loads(block["text"].split(marker, 1)[1])["references"]
            except (ValueError, KeyError, TypeError):
                continue
            if len(refs) != len(images):
                continue
            for ref in refs:
                camera = (
                    "cam_head" if ref.get("camera") == "cam_high" else ref.get("camera")
                )
                if (
                    ref.get("step_id") == tick
                    and ref.get("tool") in {"robodojo_start", "robodojo_act"}
                    and camera in CAMERAS
                ):
                    found.add(camera)
    return found == CAMERAS


def _public_images(payload, snapshot):
    """Bind only images actually carried by this retained historical body."""
    descriptors = {item["data_url_sha256"]: item for item in snapshot.get("images", [])}
    bindings = []
    observation = snapshot.get("current_observation") or {}
    converted = {
        item.get("source_data_url_sha256"): item.get("transmitted_data_url_sha256")
        for item in (snapshot.get("image_transport") or {}).get("images", [])
    }

    def add(camera, step, digest):
        camera = "cam_head" if camera == "cam_high" else camera
        descriptor = descriptors.get(digest)
        if camera in CAMERAS and descriptor and type(step) is int:
            bindings.append(
                dict(
                    camera=camera,
                    native_step_id=step,
                    sha256=descriptor["blob"]["sha256"],
                    image_id="context-image:" + digest,
                )
            )

    for item in observation.get("images", []):
        digest = item.get("source_reference", {}).get("data_url_sha256")
        add(
            item.get("camera", item.get("source_reference", {}).get("camera")),
            observation.get("native_tick"),
            converted.get(digest, digest),
        )
    marker = "source steps/tools/paths are exact: "
    for message in payload.get("messages", []):
        blocks = message.get("content")
        if message.get("role") != "user" or not isinstance(blocks, list):
            continue
        images = [b for b in blocks if b.get("type") == "image_url"]
        for block in blocks:
            if block.get("type") != "text" or marker not in block.get("text", ""):
                continue
            try:
                refs = json.loads(block["text"].split(marker, 1)[1])["references"]
            except (ValueError, KeyError, TypeError):
                continue
            if len(refs) != len(images):
                continue
            for ref, image in zip(refs, images):
                value = image.get("image_url")
                url = value.get("url") if isinstance(value, dict) else value
                if isinstance(url, str) and ref.get("tool") in {
                    "robodojo_act",
                    "robodojo_start",
                }:
                    add(
                        ref.get("camera"),
                        ref.get("step_id"),
                        hashlib.sha256(url.encode()).hexdigest(),
                    )
    return list({fingerprint(row): row for row in bindings}.values())


def _delivery(root, sid, receipt, identity, entries):
    reasons = []
    if receipt["dispatch_status"] != "attempted_uncertain":
        return dict(
            eligible=False,
            reasons=["original_request_not_dispatched"],
            normal_response_proven=False,
        )
    record_name = f"{ARCHIVE}/responses/{sid}.json"
    if f"{ARCHIVE}/errors/{sid}.json" in entries:
        reasons.append("original_request_has_error_record")
    elif record_name not in entries:
        reasons.append("original_provider_receipt_unproven")
    else:
        record = _json(root, record_name, entries)
        snapshot = receipt["snapshot"]
        if (
            record.get("snapshot_id") != sid
            or record.get("wire_sha256") != snapshot["wire_sha256"]
            or record.get("request_sha256")
            != entries[f"{ARCHIVE}/requests/{sid}.json"]["sha256"]
        ):
            raise SnapshotEvidenceInvalid("original_response_binding_mismatch")
        descriptor = record.get("raw", {})
        raw = _descriptor(
            root,
            dict(descriptor, path=f"{ARCHIVE}/{descriptor.get('path', '')}"),
            entries,
        ).read_bytes()
        if len(raw) != descriptor.get("bytes"):
            raise SnapshotEvidenceInvalid("original_response_blob_mismatch")
        status = record.get("http_status")
        if (
            type(status) is not int
            or not 200 <= status < 300
            or record.get("complete") is not True
        ):
            reasons.append("original_response_not_complete_2xx")
        decoded = None
        try:
            decoded = decode_original_response(
                record, raw, accepted_models=identity["accepted_response_models"]
            )
            choices = decoded.get("choices")
            if (
                decoded.get("error")
                or decoded.get("model") not in identity["accepted_response_models"]
                or not isinstance(choices, list)
                or len(choices) != 1
                or not isinstance(choices[0].get("message"), dict)
                or choices[0]["message"].get("role", "assistant") != "assistant"
                or choices[0].get("finish_reason")
                not in {"stop", "tool_calls", "function_call"}
            ):
                reasons.append("original_response_not_normal")
        except (ValueError, TypeError, KeyError):
            reasons.append("original_response_not_normal")
        public_name = f"controller/minimax_workspace/model_{snapshot['anchor']['model_call']:05d}_response.json"
        if public_name not in entries:
            reasons.append("original_response_projection_missing")
        else:
            public = _json(root, public_name, entries)
            meta = public.get("transport", {})
            if meta.get("response_model") not in identity["accepted_response_models"]:
                reasons.append("original_response_projection_model_mismatch")
            elif isinstance(decoded, dict) and meta.get(
                "response_model"
            ) != decoded.get("model"):
                raise SnapshotEvidenceInvalid(
                    "original_response_projection_model_mismatch"
                )
            for key, expected in (
                ("payload_sha256", snapshot["wire_sha256"]),
                ("response_sha256", hashlib.sha256(raw).hexdigest()),
                ("http_status", status),
            ):
                if key in meta and meta[key] != expected:
                    raise SnapshotEvidenceInvalid(
                        "original_response_projection_checksum_mismatch"
                    )
            if "attempts" in meta and (
                not meta["attempts"] or meta["attempts"][-1].get("category") != "ok"
            ):
                reasons.append("original_response_projection_not_accepted")
    return dict(
        eligible=not reasons,
        reasons=sorted(set(reasons)),
        normal_response_proven=not reasons,
    )


def _terminal_context(root, entries, identity):
    """Verify the passive real terminal-return capture without legacy identity gates."""
    prefix = "private/controller_terminal"
    record = _json(root, prefix + "/record.json", entries)
    raw = bound_path(root, prefix + "/payload.json", entries).read_bytes()
    payload = json.loads(raw)
    if (
        record.get("schema") != "agentbench.terminal-delivery.v3"
        or record.get("never_transmitted") is not True
        or record.get("historical_wire_sha256") != hashlib.sha256(raw).hexdigest()
        or record.get("wire_bytes") != len(raw)
    ):
        raise SnapshotEvidenceInvalid("terminal_capture_invalid")
    sid = record["source_request_snapshot_id"]
    receipt, base = _context(root, sid, entries)
    if (
        record.get("episode_id") != receipt["snapshot"]["anchor"].get("episode_id")
        or type(record.get("cutoff_native_step")) is not int
        or record["cutoff_native_step"] < receipt["snapshot"]["anchor"]["native_tick"]
    ):
        raise SnapshotEvidenceInvalid("terminal_anchor_invalid")
    proof = _delivery(root, sid, receipt, identity, entries)
    if not proof["normal_response_proven"]:
        raise SnapshotEvidenceInvalid("terminal_predecessor_delivery_unproven")
    if (
        record.get("source_request_wire_sha256") != receipt["snapshot"]["wire_sha256"]
        or payload.get("messages", [])[: len(base["messages"])] != base["messages"]
        or any(payload.get(k) != v for k, v in base.items() if k != "messages")
    ):
        raise SnapshotEvidenceInvalid("terminal_historical_prefix_changed")
    response = _json(root, f"{ARCHIVE}/responses/{sid}.json", entries)
    descriptor = response["raw"]
    response_raw = _descriptor(
        root, dict(descriptor, path=f"{ARCHIVE}/{descriptor['path']}"), entries
    ).read_bytes()
    decoded = decode_original_response(
        response, response_raw, accepted_models=identity["accepted_response_models"]
    )
    assistant = copy.deepcopy(decoded["choices"][0]["message"])
    assistant["role"] = "assistant"
    assistant.setdefault("content", None)
    suffix = payload["messages"][len(base["messages"]) :]
    if (
        not suffix
        or suffix[0] != assistant
        or record.get("actual_assistant_sha256") != fingerprint(assistant)
        or record.get("source_response_sha256")
        != hashlib.sha256(response_raw).hexdigest()
    ):
        raise SnapshotEvidenceInvalid("terminal_assistant_provenance_mismatch")
    calls = assistant.get("tool_calls") or []
    returns = suffix[1:-1]
    proofs = record.get("actual_tool_return_proofs", [])
    if len(calls) != len(returns) or len(calls) != len(proofs):
        raise SnapshotEvidenceInvalid("terminal_return_proof_incomplete")
    # This is a pure whitelist projection; importing terminal would import its
    # image-transport integration. Its public projection contract is pinned by
    # the capture schema and verified against each original dispatch return.
    packet_keys = {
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
    previous_keys = {
        "decision",
        "start_tick",
        "end_tick",
        "executed_steps",
        "terminal",
        "native_success",
    }
    eef_keys = {
        "position",
        "quaternion_wxyz",
        "frame",
        "link",
        "gripper_opening_command",
        "rpy_degrees",
        "rpy_radians",
    }
    inventory = [prefix + "/record.json", prefix + "/payload.json"]
    for call, message, descriptor in zip(calls, returns, proofs):
        path = _descriptor(root, descriptor, entries)
        if descriptor != entries[descriptor["path"]] or call.get("function", {}).get(
            "name"
        ) not in {"robodojo_act", "robodojo_start"}:
            raise SnapshotEvidenceInvalid("terminal_return_proof_mismatch")
        if message.get("role") != "tool" or message.get("tool_call_id") != call.get(
            "id"
        ):
            raise SnapshotEvidenceInvalid("terminal_return_proof_mismatch")
        original = read_json(path)
        packet = original.get("result", {})
        projected = {
            key: copy.deepcopy(value)
            for key, value in packet.items()
            if key in packet_keys
        }
        if isinstance(projected.get("current_eef"), dict):
            projected["current_eef"] = {
                arm: {k: v for k, v in pose.items() if k in eef_keys}
                for arm, pose in projected["current_eef"].items()
            }
        if isinstance(packet.get("previous_result"), dict):
            projected["previous_result"] = {
                k: v for k, v in packet["previous_result"].items() if k in previous_keys
            }
        if json.loads(message["content"]) != dict(
            success=original.get("success"), result=projected
        ):
            raise SnapshotEvidenceInvalid("terminal_public_projection_changed")
        inventory.append(descriptor["path"])
    from ..controller_context_export import _complete_tools

    if not _complete_tools(payload["messages"]):
        raise SnapshotEvidenceInvalid("terminal_transaction_not_closed")
    last = json.loads(returns[-1]["content"])["result"] if returns else {}
    if (
        last.get("rollout_finished") is not True
        or last.get("step_id") != record.get("cutoff_native_step")
        or last.get("episode_id") != record.get("episode_id")
    ):
        raise SnapshotEvidenceInvalid("terminal_public_cutoff_mismatch")
    images = suffix[-1].get("content") if suffix[-1].get("role") == "user" else None
    if (
        not isinstance(images, list)
        or len(images) != 3
        or any(b.get("type") != "image_url" for b in images)
    ):
        raise SnapshotEvidenceInvalid("terminal_three_original_camera_images_required")
    return dict(metadata=record, payload=payload, receipt=receipt, inventory=inventory)


def inspect_episode(episode, task, layout):
    """Bind native consumed milestones to their first real returned context."""
    root, entries = _source(episode)
    result = _json(root, "result.json", entries)
    name = task.get("task", task.get("task_name"))
    if (
        result.get("task_name") != name
        or result.get("layout_id") != layout["layout_id"]
    ):
        raise SnapshotEvidenceInvalid("episode_frozen_scene_identity_mismatch")
    worker = _json(root, "controller/minimax_workspace/worker.json", entries)
    identity = _model_identity(root, entries, result, worker)
    reasons = []
    if result.get("status") == "infra_error":
        reasons.append("source_episode_infra_error")
    elif (
        result.get("status") not in {"success", "failure"}
        and result.get("schema") != "agentbench.episode-result.v2"
    ):
        reasons.append("source_episode_not_finished")
    if (
        result.get("validation_fixture") is True
        or result.get("diagnostic_only") is True
        or worker.get("diagnostic_only") is True
        or worker.get("pilot_only") is True
        or worker.get("flow_smoke_single_action") is True
        or result.get("execution", {}).get("pilot_native_control_budget") is not None
        or any(
            key in entries
            for key in (
                "controller/pilot_budget_config.json",
                "controller/pilot_control_budget.json",
                "private/native_action_probe_config.json",
            )
        )
    ):
        reasons.append("source_is_diagnostic")
    provenance = _json(root, "private/initial_provenance.json", entries)
    for key, expected in (
        ("source_manifest_sha256", layout["manifest_sha256"]),
        ("layout_sha256", layout["layout_sha256"]),
        ("source_episode_id", layout["source_episode_id"]),
    ):
        if provenance.get(key) != expected:
            raise SnapshotEvidenceInvalid("episode_frozen_scene_hash_mismatch")
    if result.get("scene", {}).get("layout_sha256") not in (
        None,
        layout["layout_sha256"],
    ):
        raise SnapshotEvidenceInvalid("episode_frozen_scene_hash_mismatch")
    native = _json(root, "private/native_sources.json", entries)
    source = task.get("native_source", {})
    expected = {
        **AUDITED_NATIVE_SHA256,
        source.get(
            "relative_path", source.get("path", f"task/RoboDojo/tasks/{name}.py")
        ): source.get("sha256"),
    }
    for filename, digest in expected.items():
        descriptor = native.get("source_archive", {}).get(filename)
        if not digest or not descriptor or descriptor.get("sha256") != digest:
            raise SnapshotEvidenceInvalid("native_selector_source_pin_mismatch")
        _descriptor(root, descriptor, entries)
    contract = _json(root, "private/process_capture_contract.json", entries)
    if contract.get("episode_id") not in (None, result["episode_id"]) or contract.get(
        "task_name"
    ) not in (None, name):
        raise SnapshotEvidenceInvalid("process_capture_contract_identity_invalid")
    registration = contract.get("native_reward_registration")
    if not isinstance(registration, dict):
        raise SnapshotEvidenceInvalid("native_registration_missing")
    frames = _native_frames(root, entries, result)
    instruction_name = "private/instruction_normalization.json"
    instruction_receipt = (
        _json(root, instruction_name, entries) if instruction_name in entries else None
    )
    instruction_objects = {}
    for label, metadata in frames[0].get("object_metadata", {}).items():
        config = (
            metadata.get("declared_config") or metadata.get("instance_config") or {}
        )
        instruction_objects[label] = {
            "category": config.get("category"),
            "category_idx": config.get("category_idx"),
        }
    reasons.extend(
        verify_instruction(result, instruction_receipt, name, instruction_objects)
    )
    formal_outcome = _formal_outcome(root, entries, result, len(frames) - 1)
    events = _events(task, layout, registration, frames, formal_outcome)
    actual = []
    exclusions = []
    boundary_identity = dict(
        episode_id=result["episode_id"], candidate_identity=identity
    )
    request_names = sorted(
        name
        for name in entries
        if re.fullmatch(rf"{ARCHIVE}/requests/[0-9]{{6,}}\.json", name)
    )
    candidates = []
    previous_tick = -1
    for filename in request_names if events else []:
        header = _json(root, filename, entries)
        anchor = header.get("anchor", {})
        tick = anchor.get("native_tick")
        if type(tick) is not int or tick < previous_tick or tick >= len(frames):
            raise SnapshotEvidenceInvalid("context_native_clock_invalid")
        previous_tick = tick
        sid = Path(filename).stem
        if f"{ARCHIVE}/dispatches/{sid}.json" not in entries:
            exclusions.append(
                dict(snapshot_id=sid, reason="prepared_request_is_audit_only")
            )
            continue
        if anchor.get("phase") == "act" and anchor.get("tool_call", 0) >= 1:
            candidates.append((filename, header))
    selected = set()
    for event in events:
        candidate = next(
            (
                item
                for item in candidates
                if item[1]["anchor"]["native_tick"] >= event["native_event_step"]
            ),
            None,
        )
        if candidate is not None:
            selected.add(candidate[0])
    for filename in sorted(selected):
        sid = Path(filename).stem
        receipt, payload = _context(root, sid, entries)
        snapshot = receipt["snapshot"]
        reason = _boundary(snapshot, payload, boundary_identity)
        if receipt["dispatch_status"] == "prepared_not_dispatched":
            exclusions.append(
                dict(snapshot_id=sid, reason="prepared_request_is_audit_only")
            )
            continue
        if reason in {
            "not_a_current_observation_act_boundary",
            "completed_observation_transaction_missing",
        }:
            exclusions.append(dict(snapshot_id=sid, reason=reason))
            continue
        proof = _delivery(root, sid, receipt, identity, entries)
        if reason:
            proof["reasons"] = sorted(set([*proof["reasons"], reason]))
            proof["eligible"] = False
        current_images = _images_proven(payload, snapshot)
        actual.append((snapshot, proof, current_images))
    actual.sort(key=lambda item: int(item[0]["snapshot_id"]))
    grouped = {}
    terminal = None
    if "private/controller_terminal/record.json" in entries:
        terminal = _terminal_context(root, entries, identity)
    for event in events:
        match = next(
            (
                item
                for item in actual
                if item[0]["anchor"]["native_tick"] >= event["native_event_step"]
            ),
            None,
        )
        if match is None:
            if (
                terminal is not None
                and terminal["metadata"]["cutoff_native_step"]
                >= event["native_event_step"]
            ):
                meta = terminal["metadata"]
                sid = meta["snapshot_id"]
                row = grouped.setdefault(
                    sid,
                    dict(
                        snapshot_id=sid,
                        snapshot_kind="terminal_delivery",
                        cutoff_native_step=meta["cutoff_native_step"],
                        historical_wire_sha256=meta["historical_wire_sha256"],
                        native_event_ids=[],
                        native_event_steps=[],
                        event_stage_ids=[],
                        eligible=not reasons,
                        reasons=copy.deepcopy(reasons),
                        delivery=dict(
                            eligible=True,
                            reasons=[],
                            normal_response_proven=False,
                            delivery_status="real_passive_terminal_return",
                        ),
                    ),
                )
                row["native_event_ids"].append(event["native_event_id"])
                row["native_event_steps"].append(event["native_event_step"])
                row["event_stage_ids"].append(event["stage_id"])
                continue
            sid = f"blocked-{event['native_event_id']}"
            row = grouped.setdefault(
                sid,
                dict(
                    snapshot_id=None,
                    snapshot_kind="missing_return",
                    cutoff_native_step=event["native_event_step"],
                    historical_wire_sha256=None,
                    native_event_ids=[],
                    native_event_steps=[],
                    event_stage_ids=[],
                    eligible=False,
                    reasons=sorted(
                        set(
                            [
                                *reasons,
                                "no_subsequent_actual_complete_request",
                                "terminal_capture_required_if_episode_ended",
                            ]
                        )
                    ),
                ),
            )
        else:
            snapshot, proof, images = match
            sid = snapshot["snapshot_id"]
            cutoff = snapshot["anchor"]["native_tick"]
            if cutoff >= len(frames):
                raise SnapshotEvidenceInvalid("context_cutoff_outside_native_frames")
            rs = sorted(
                set(
                    [
                        *reasons,
                        *proof["reasons"],
                        *([] if images else ["current_observation_images_not_proven"]),
                    ]
                )
            )
            row = grouped.setdefault(
                sid,
                dict(
                    snapshot_id=sid,
                    snapshot_kind="decision_boundary",
                    cutoff_native_step=cutoff,
                    historical_wire_sha256=snapshot["wire_sha256"],
                    native_event_ids=[],
                    native_event_steps=[],
                    event_stage_ids=[],
                    eligible=not rs,
                    reasons=rs,
                    delivery=proof,
                ),
            )
        row["native_event_ids"].append(event["native_event_id"])
        row["native_event_steps"].append(event["native_event_step"])
        row["event_stage_ids"].append(event["stage_id"])
    common = dict(
        episode_id=result["episode_id"],
        task_name=name,
        layout_id=layout["layout_id"],
        source_manifest_sha256=file_sha(_manifest_path(root)),
    )
    for row in grouped.values():
        row.update(common)
        row["completed_stage_ids"] = [
            slot["stage_id"]
            for slot in layout["slots"]
            if any(
                e["stage_id"] == slot["stage_id"]
                and e["native_event_step"] <= row["cutoff_native_step"]
                for e in events
            )
        ]
        row["observation_delays"] = [
            row["cutoff_native_step"] - tick for tick in row["native_event_steps"]
        ]
    instruction = result.get("instruction")
    instruction = (
        instruction.get("model_facing")
        if isinstance(instruction, dict)
        else instruction
    )
    return dict(
        schema="agentbench.native16.archive-selection.v1",
        **common,
        source_root=str(root),
        episode=str(root),
        result=result,
        source_identity=dict(
            model_identity=identity,
            episode_id=result["episode_id"],
            source_manifest_sha256=common["source_manifest_sha256"],
        ),
        model_identity=identity,
        instruction=instruction,
        registration=registration,
        native_source_pins=expected,
        formal_outcome=formal_outcome,
        events=events,
        checkpoints=list(grouped.values()),
        reasons=reasons,
        verified=not reasons,
        diagnostic_only="source_is_diagnostic" in reasons,
        exclusions=exclusions,
        native_frame_count=len(frames),
        model_inference_calls=0,
        physical_control_steps_added=0,
    )


def _checkpoint_source(episode, checkpoint):
    root, entries = _source(episode)
    if checkpoint.get("source_manifest_sha256") != file_sha(_manifest_path(root)):
        raise SnapshotEvidenceInvalid("checkpoint_source_seal_mismatch")
    result = _json(root, "result.json", entries)
    if any(
        checkpoint.get(key) != result.get(key)
        for key in ("episode_id", "task_name", "layout_id")
    ):
        raise SnapshotEvidenceInvalid("checkpoint_episode_identity_mismatch")
    return root, entries, result


def load_checkpoint_state(episode, checkpoint, selection):
    """Load private stateless predicate inputs through exactly one cutoff."""
    root, entries, result = _checkpoint_source(episode, checkpoint)
    cutoff = checkpoint["cutoff_native_step"]
    if type(cutoff) is not int or cutoff < 0:
        raise SnapshotEvidenceInvalid("checkpoint_cutoff_invalid")
    frames, truths, particles = [], [], {}
    for step in range(cutoff + 1):
        frame = _json(root, f"private/process_trace/step-{step:06d}.json", entries)
        if (
            frame.get("native_step_id") != step
            or frame.get("episode_id") != result["episode_id"]
        ):
            raise SnapshotEvidenceInvalid("native_frame_identity_mismatch")
        truth = read_json(_descriptor(root, frame["truth"], entries))
        if (
            truth.get("episode_id") != result["episode_id"]
            or truth.get("native_step_id") != step
        ):
            raise SnapshotEvidenceInvalid("process_truth_identity_invalid")
        if "robot_physical_source" in frame:
            _descriptor(root, frame["robot_physical_source"], entries)
            physical = _goal_physical_source(
                root, frame["robot_physical_source"], result["episode_id"], step
            )
            low, high = physical["gripper_scale_m"].T
            frame["_native_gripper_open_normalized"] = (
                (physical["finger_joint_positions_m"].mean(axis=1) - low) / (high - low)
            ).tolist()
        frames.append(frame)
        truths.append(truth)
        for descriptor in frame.get("particles", []):
            if descriptor.get("status") != "captured":
                continue
            path = _descriptor(root, descriptor, entries)
            with np.load(path, allow_pickle=False) as archive:
                value = archive[descriptor["array"]]
            if value.ndim != 2 or value.shape[1] != 3 or not np.isfinite(value).all():
                raise SnapshotEvidenceInvalid("process_particles_invalid")
            particles[(step, descriptor["label"])] = value
    history = []
    if "controller/history.json" in entries:
        for row in _json(root, "controller/history.json", entries):
            start, end = row.get("start_tick"), row.get("end_tick")
            executed = row.get("executed_steps")
            if (
                type(start) is int
                and type(end) is int
                and 0 <= start < end <= cutoff
                and type(executed) is int
                and executed > 0
            ):
                # Executed command and ACK only; no private model response text.
                response = {
                    key: copy.deepcopy(value)
                    for key, value in (row.get("response") or {}).items()
                    if key not in {"reason", "reasoning", "content"}
                }
                history.append(
                    dict(
                        decision=row.get("decision"),
                        start_tick=start,
                        end_tick=end,
                        response=response,
                        arm=response.get(
                            "arm", (row.get("goal_motion") or {}).get("arm")
                        ),
                        mode=response.get(
                            "mode", (row.get("goal_motion") or {}).get("mode")
                        ),
                        executed_steps=row.get("executed_steps"),
                        goal_motion=copy.deepcopy(row.get("goal_motion")),
                    )
                )
    public_images = []
    if checkpoint.get("snapshot_kind") == "decision_boundary":
        receipt, payload = _context(root, checkpoint["snapshot_id"], entries)
        public_images = _public_images(payload, receipt["snapshot"])
    elif checkpoint.get("snapshot_kind") == "terminal_delivery":
        terminal = _terminal_context(root, entries, selection["model_identity"])
        public_images = _public_images(
            terminal["payload"], terminal["receipt"]["snapshot"]
        )
        last = terminal["payload"]["messages"][-1]["content"]
        for camera, image in zip(
            ("cam_head", "cam_left_wrist", "cam_right_wrist"), last
        ):
            url = image["image_url"]["url"]
            public_images.append(
                dict(
                    camera=camera,
                    native_step_id=cutoff,
                    sha256=hashlib.sha256(url.encode()).hexdigest(),
                    image_id="terminal-image:"
                    + hashlib.sha256(url.encode()).hexdigest(),
                )
            )
    public_images = [
        item for item in public_images if 0 <= item["native_step_id"] <= cutoff
    ]
    public_frames = [
        dict(
            step_id=step,
            images=[item for item in public_images if item["native_step_id"] == step],
        )
        for step in sorted({item["native_step_id"] for item in public_images})
    ]
    return dict(
        task_name=result["task_name"],
        layout_id=result["layout_id"],
        episode_id=result["episode_id"],
        instruction=selection["instruction"],
        registration=copy.deepcopy(selection["registration"]),
        frames=frames,
        truths=truths,
        completed_stage_ids=copy.deepcopy(checkpoint["completed_stage_ids"]),
        checkpoint=copy.deepcopy(checkpoint),
        motion_history=history,
        particles=particles,
        public_frames=public_frames,
        public_images=public_images,
        public_initial_snapshot=(
            _json(root, "public/initial_snapshot.json", entries)
            if "public/initial_snapshot.json" in entries
            else None
        ),
        native_source_pins=copy.deepcopy(selection.get("native_source_pins", {})),
        formal_outcome=(
            copy.deepcopy(selection.get("formal_outcome"))
            if (selection.get("formal_outcome") or {}).get("native_step_id") == cutoff
            else None
        ),
        verified_obligation_source_hashes=[],
        bindings={},
        obligations={},
    )


def restore_checkpoint(episode, checkpoint, output):
    """Export independently sealed request-only evidence and an inert QA seed."""
    root, entries, result = _checkpoint_source(episode, checkpoint)
    kind = checkpoint.get("snapshot_kind")
    if kind not in {"decision_boundary", "terminal_delivery"} or not checkpoint.get(
        "snapshot_id"
    ):
        raise SnapshotEvidenceInvalid("checkpoint_context_not_available")
    identity = _model_identity(
        root,
        entries,
        result,
        _json(root, "controller/minimax_workspace/worker.json", entries),
    )
    terminal = (
        _terminal_context(root, entries, identity)
        if kind == "terminal_delivery"
        else None
    )
    if terminal is not None:
        receipt, payload = terminal["receipt"], terminal["payload"]
        snapshot = dict(
            receipt["snapshot"],
            wire_sha256=terminal["metadata"]["historical_wire_sha256"],
            anchor=dict(
                receipt["snapshot"]["anchor"],
                native_tick=terminal["metadata"]["cutoff_native_step"],
            ),
        )
    else:
        receipt, payload = _context(root, checkpoint["snapshot_id"], entries)
        snapshot = receipt["snapshot"]
    if (
        snapshot["anchor"]["native_tick"] != checkpoint["cutoff_native_step"]
        or snapshot["wire_sha256"] != checkpoint["historical_wire_sha256"]
    ):
        raise SnapshotEvidenceInvalid("checkpoint_historical_request_mismatch")
    target = Path(output)
    resolved = target.resolve()
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    if resolved.is_relative_to(root) or root.is_relative_to(resolved):
        raise SnapshotEvidenceInvalid("snapshot_context_output_must_be_outside_source")
    target.mkdir(parents=True, mode=0o700)
    for row in receipt["inventory"]:
        path = bound_path(root, f"{ARCHIVE}/{row['path']}", entries)
        write_bytes_new(target / "historical_archive" / row["path"], path.read_bytes())
    if terminal is not None:
        # The terminal assistant is causal to the real returned tool result.
        # Its source response archive is deliberately absent from this copy.
        for name in terminal["inventory"]:
            if name.endswith("/payload.json"):
                continue
            write_bytes_new(
                target / "terminal_provenance" / name,
                bound_path(root, name, entries).read_bytes(),
            )
    wire = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
    if hashlib.sha256(wire).hexdigest() != checkpoint["historical_wire_sha256"]:
        raise SnapshotEvidenceInvalid("restored_wire_checksum")
    write_bytes_new(target / "historical_payload.json", wire)
    seed = copy.deepcopy(payload)
    seed["tool_choice"] = "none"
    seed["parallel_tool_calls"] = False
    write_new(target / "vqa_seed.json", seed)
    metadata = dict(
        schema="agentbench.native16.context.v1",
        snapshot_id=checkpoint["snapshot_id"],
        snapshot_kind=checkpoint["snapshot_kind"],
        cutoff_native_step=checkpoint["cutoff_native_step"],
        source_manifest_sha256=checkpoint["source_manifest_sha256"],
        historical_wire_sha256=checkpoint["historical_wire_sha256"],
        payload_path="historical_payload.json",
        seed_path="vqa_seed.json",
        model_identity=identity,
        episode_id=result["episode_id"],
        task_name=result["task_name"],
        layout_id=result["layout_id"],
        current_control_response_copied=False,
        future_material_copied=False,
        model_inference_calls=0,
        physical_control_steps_added=0,
    )
    write_new(target / "metadata.json", metadata)
    seal_directory(target)
    for path in target.rglob("*"):
        os.chmod(path, 0o700 if path.is_dir() else 0o600)
    os.chmod(target, 0o700)
    return metadata
