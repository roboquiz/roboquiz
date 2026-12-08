"""Export one causal controller request, with no simulator or model invocation.

The private archive is the historical API body, including already-seen opaque
continuity fields. It is not a saved provider session. Current responses and
future files are deliberately absent from each independently sealed bundle.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
import re

from .controller_context import (
    restore_payload as _restore_payload,
    restore_wire as _restore_wire,
    verify_context_snapshot,
)
from .process_identity import _candidate, resolve_process_rollout_identity
from .storage import (
    encoded,
    file_sha,
    fingerprint,
    read_json,
    seal_directory,
    verify_directory,
    write_bytes_new,
    write_new,
)

SCHEMA = "agentbench.controller-context-bundle.v1"
CHECKPOINT_SCHEMA = "agentbench.controller-context-checkpoint.v1"
SOURCE_SCHEMA = "agentbench.controller-context-source.v1"
ARCHIVE = "private/controller_context"
IDENTITY_PROOFS = {
    "result.json": "private/source_identity/result.json",
    "controller/minimax_workspace/worker.json": "private/source_identity/worker.json",
}
IDENTITY_SCOPE = {
    "request_dependencies": "exact bytes bound to the original source evidence manifest",
    "candidate_and_eligibility": "exact original worker/result bytes; identity-only private proofs",
    "identity_proofs_are_model_context": False,
    "response_body_copied": False,
    "response_identity_independently_proven": False,
    "response_identity_policy": "source hash references only; QA verifies original episode identities before dispatch",
}


class ControllerContextExportInvalid(ValueError):
    category = "controller_context_export_invalid"


def _fail(reason):
    raise ControllerContextExportInvalid(reason)


def _id(value):
    if isinstance(value, str) and re.fullmatch(r"[0-9]{6,}", value):
        return value
    _fail("snapshot_id_must_be_an_explicit_archive_id")


def _path(root, relative):
    if (
        not isinstance(relative, str)
        or Path(relative).is_absolute()
        or ".." in Path(relative).parts
    ):
        _fail("context_dependency_path_escape")
    path = root / relative
    if any(p.is_symlink() for p in [path, *path.parents] if p.is_relative_to(root)):
        _fail("context_dependency_symlink")
    try:
        path = path.resolve(strict=True)
    except OSError:
        _fail("context_dependency_missing")
    if not path.is_relative_to(root) or not path.is_file():
        _fail("context_dependency_path_escape")
    return path


def _sealed(root):
    original = Path(root)
    if original.is_symlink():
        _fail("sealed_directory_symlink_forbidden")
    try:
        root = original.resolve(strict=True)
        if not root.is_dir():
            _fail("sealed_directory_required")
        manifest = verify_directory(root)
        if manifest.get("schema") != "agentbench.evidence.v1":
            _fail("evidence_manifest_schema_invalid")
        for row in manifest["files"]:
            if _path(root, row["path"]).stat().st_size != row.get("bytes"):
                _fail("evidence_manifest_size_mismatch")
        return root, manifest
    except ControllerContextExportInvalid:
        raise
    except (OSError, ValueError, KeyError, TypeError):
        _fail("sealed_evidence_invalid")


def _source(episode, diagnostic):
    if type(diagnostic) is not bool:
        _fail("explicit_diagnostic_boolean_required")
    root, manifest = _sealed(episode)
    identity = resolve_process_rollout_identity(root, verify_seal=False)
    if identity["candidate_identity"] is None:
        _fail("controller_candidate_identity_unavailable")
    worker = read_json(root / identity["controller_worker"]["path"])
    if (
        identity["diagnostic_only"] or worker.get("diagnostic_only") is True
    ) and not diagnostic:
        _fail("diagnostic_source_requires_explicit_diagnostic_mode")
    archive = root / ARCHIVE
    if not (archive / "archive.json").is_file():
        _fail("complete_controller_context_archive_unavailable_for_legacy_episode")
    return root, manifest, identity


def _complete_tools(messages):
    """Require every retained assistant/tool transaction to be closed in order."""
    if not isinstance(messages, list) or not messages:
        return False
    pending, seen = [], set()
    for message in messages:
        if not isinstance(message, dict):
            return False
        role = message.get("role")
        if pending and role != "tool":
            return False
        if role == "tool":
            if not pending or message.get("tool_call_id") != pending.pop(0):
                return False
        elif role == "assistant":
            calls = message.get("tool_calls") or []
            if not isinstance(calls, list):
                return False
            for call in calls:
                cid = call.get("id") if isinstance(call, dict) else None
                if not isinstance(cid, str) or not cid or cid in seen:
                    return False
                pending.append(cid)
                seen.add(cid)
        elif role not in {"system", "developer", "user"}:
            return False
    return not pending


def _boundary(snapshot, payload, identity):
    anchor = snapshot.get("anchor")
    if not isinstance(anchor, dict):
        return "context_anchor_missing"
    for key in ("native_tick", "decision", "model_call", "tool_call"):
        if type(anchor.get(key)) is not int or anchor[key] < 0:
            return "context_anchor_invalid"
    if anchor.get("episode_id") != identity["episode_id"]:
        return "context_episode_identity_mismatch"
    if not isinstance(anchor.get("request_id"), str) or not anchor["request_id"]:
        return "context_request_identity_missing"
    if (
        not isinstance(anchor.get("control_protocol"), str)
        or not anchor["control_protocol"]
    ):
        return "context_control_protocol_missing"
    if anchor.get("phase") != "act":
        return "not_a_current_observation_act_boundary"
    messages = payload.get("messages")
    complete = snapshot.get("transaction_complete") is True
    if not complete or not _complete_tools(messages):
        return "incomplete_tool_transaction"
    if anchor["tool_call"] < 1 or not any(m.get("role") == "tool" for m in messages):
        return "completed_observation_transaction_missing"
    if not snapshot.get("images"):
        return "historical_observation_images_missing"
    if payload.get("model") != identity["candidate_identity"]["model"]:
        return "context_candidate_model_mismatch"
    observation = snapshot.get("current_observation")
    if observation is not None and (
        not isinstance(observation, dict)
        or observation.get("native_tick") != anchor["native_tick"]
        or observation.get("request_id") != anchor["request_id"]
    ):
        return "current_observation_anchor_mismatch"
    return None


def _verified(root, snapshot_id, identity, manifest):
    archive = root / ARCHIVE
    try:
        receipt = verify_context_snapshot(archive, _id(snapshot_id))
        snapshot = receipt["snapshot"]
        archive_config = read_json(archive / "archive.json")
        protocol = snapshot["anchor"].get("control_protocol")
        if (
            archive_config.get("schema") != "agentbench.controller-context-archive.v1"
            or archive_config.get("control_protocol") != protocol
        ):
            _fail("context_archive_protocol_mismatch")
        payload = _restore_payload(archive, snapshot_id)
        inventory = receipt["inventory"]
        # Restrict copy dependencies even if a malformed verifier receipt tries
        # to smuggle a current response or unrelated future file into a bundle.
        allowed = {
            "archive.json",
            f"requests/{snapshot_id}.json",
            snapshot["payload_template"]["path"],
            *(image["blob"]["path"] for image in snapshot["images"]),
        }
        if receipt["dispatch_status"] == "attempted_uncertain":
            allowed.add(f"dispatches/{snapshot_id}.json")
        elif receipt["dispatch_status"] != "prepared_not_dispatched":
            _fail("context_dispatch_status_invalid")
        if {r["path"] for r in inventory} != allowed or len(inventory) != len(allowed):
            _fail("noncausal_context_dependency_inventory")
        sealed = {r["path"]: r for r in manifest["files"]}
        for row in inventory:
            relative = f"{ARCHIVE}/{row['path']}"
            source = _path(root, relative)
            if (
                sealed.get(relative) != dict(row, path=relative)
                or source.stat().st_size != row["bytes"]
                or file_sha(source) != row["sha256"]
            ):
                _fail("context_dependency_changed_or_unsealed")
        reason = _boundary(snapshot, payload, identity)
        return receipt, payload, reason
    except ControllerContextExportInvalid:
        raise
    except (OSError, ValueError, RuntimeError, KeyError, TypeError):
        _fail("controller_context_snapshot_invalid")


def _checkpoint(receipt, identity, *, diagnostic):
    snapshot = receipt["snapshot"]
    anchor = copy.deepcopy(snapshot["anchor"])
    return dict(
        schema=CHECKPOINT_SCHEMA,
        snapshot_id=snapshot["snapshot_id"],
        anchor=anchor,
        native_tick=anchor["native_tick"],
        dispatch_status=receipt["dispatch_status"],
        provider_received_proven=False,
        transaction_complete=True,
        wire_sha256=snapshot["wire_sha256"],
        wire_bytes=snapshot["wire_bytes"],
        message_count=snapshot["message_count"],
        image_count=len(snapshot["images"]),
        diagnostic_only=identity["diagnostic_only"] or diagnostic,
        leaderboard_eligible=not (identity["diagnostic_only"] or diagnostic),
        restored_state="client_visible_api_request_only",
    )


def list_controller_context_snapshots(episode, *, diagnostic=False) -> dict:
    """Index only real historical requests; never synthesize a terminal one."""
    root, manifest, identity = _source(episode, diagnostic)
    checkpoints, exclusions = [], []
    for path in sorted((root / ARCHIVE / "requests").glob("*.json")):
        receipt, _, reason = _verified(root, path.stem, identity, manifest)
        if reason:
            exclusions.append(dict(snapshot_id=path.stem, reason=reason))
        else:
            checkpoints.append(_checkpoint(receipt, identity, diagnostic=diagnostic))
    result = read_json(root / "result.json")
    final_tick = (result.get("execution") or {}).get("native_control_steps")
    summary = root / "sim/summary.json"
    if summary.exists():
        final_tick = read_json(summary).get("step_id", final_tick)
    if (
        type(final_tick) is int
        and final_tick >= 0
        and not any(row["native_tick"] == final_tick for row in checkpoints)
    ):
        exclusions.append(
            dict(
                native_tick=final_tick,
                reason="terminal_or_interrupted_tick_has_no_complete_historical_request",
            )
        )
    return dict(
        schema="agentbench.controller-context-index.v1",
        source_manifest_sha256=identity["source_manifest_sha256"],
        source_diagnostic_only=identity["diagnostic_only"],
        diagnostic_only=identity["diagnostic_only"] or diagnostic,
        checkpoints=checkpoints,
        exclusions=exclusions,
        unrecorded_states="unavailable; no reconstructed terminal or interrupted request",
        model_inference_calls=0,
        physical_control_steps_added=0,
    )


def _private(path, data):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    for parent in (path.parent, *path.parent.parents):
        os.chmod(parent, 0o700)
        if parent.name == "private":
            break
    digest = write_bytes_new(path, data)
    os.chmod(path, 0o600)
    return digest


def _original_entries(root, source):
    path = root / "private/source_evidence_manifest.json"
    if file_sha(path) != source["source_manifest_sha256"]:
        _fail("source_seal_binding_mismatch")
    manifest = read_json(path)
    if manifest.get("schema") != "agentbench.evidence.v1":
        _fail("original_source_manifest_invalid")
    entries = {}
    for row in manifest["files"]:
        relative = row["path"]
        if (
            not isinstance(relative, str)
            or Path(relative).is_absolute()
            or ".." in Path(relative).parts
            or relative in entries
            or type(row.get("bytes")) is not int
            or row["bytes"] < 0
            or not re.fullmatch(r"[a-f0-9]{64}", str(row.get("sha256", "")))
        ):
            _fail("original_source_manifest_invalid")
        entries[relative] = row
    return entries


def _proof_descriptors(entries):
    return [
        dict(
            source_path=relative,
            path=destination,
            sha256=entries[relative]["sha256"],
            bytes=entries[relative]["bytes"],
        )
        for relative, destination in IDENTITY_PROOFS.items()
    ]


def _verify_original_proofs(root, source, inventory):
    """Prove portable route/eligibility and request bytes against the old seal.

    Result/worker bytes are private provenance only, never request dependencies.
    Response bodies are excluded; their projected identity claims still need the
    original episode verifier before paid QA, as declared in IDENTITY_SCOPE.
    """
    entries = _original_entries(root, source)
    for row in inventory:
        relative = f"{ARCHIVE}/{row['path']}"
        if entries.get(relative) != dict(row, path=relative):
            _fail("context_dependency_not_bound_to_original_source_seal")
    descriptors = _proof_descriptors(entries)
    if (
        source.get("identity_proofs") != descriptors
        or source.get("identity_proof_scope") != IDENTITY_SCOPE
    ):
        _fail("source_identity_proof_binding_mismatch")
    for proof in descriptors:
        path = _path(root, proof["path"])
        if file_sha(path) != proof["sha256"] or path.stat().st_size != proof["bytes"]:
            _fail("source_identity_proof_checksum_mismatch")
    result = read_json(root / IDENTITY_PROOFS["result.json"])
    worker = read_json(
        root / IDENTITY_PROOFS["controller/minimax_workspace/worker.json"]
    )
    if (
        worker.get("diagnostic_only") is True
        and source.get("diagnostic_only") is not True
    ):
        _fail("diagnostic_worker_requires_diagnostic_context_bundle")
    identity = source["rollout_identity"]
    candidate = _candidate(worker)
    execution = result.get("execution", {})
    if not isinstance(execution, dict):
        _fail("source_execution_identity_invalid")
    reasons = []
    if (
        result.get("schema") != "agentbench.episode-result.v2"
        or result.get("validation_fixture") is True
    ):
        reasons.append("source_is_not_formal_episode_record")
    if result.get("mode") != "live" or result.get("actual_online_episode") is not True:
        reasons.append("source_is_not_live_candidate_rollout")
    if (
        result.get("diagnostic_only") is True
        or execution.get("diagnostic_only") is True
    ):
        reasons.append("source_is_diagnostic")
    if execution.get("pilot_native_control_budget") is not None:
        reasons.append("source_has_pilot_control_budget")
    markers = {
        "controller/pilot_budget_config.json",
        "controller/pilot_control_budget.json",
        "private/native_action_probe_config.json",
        "private/native_action_probe_outcome.json",
    }
    diagnostic_bindings = [
        dict(path=p, sha256=entries[p]["sha256"])
        for p in sorted(markers & entries.keys())
    ]
    if diagnostic_bindings:
        reasons.append("source_has_diagnostic_controller_marker")
    if (
        worker.get("pilot_only") is True
        or worker.get("flow_smoke_single_action") is True
    ):
        reasons.append("controller_declares_diagnostic")
    response_bindings = [
        dict(path=p, sha256=entries[p]["sha256"])
        for p in sorted(entries)
        if re.fullmatch(
            r"controller/minimax_workspace/model_[0-9]{5}_response\.json", p
        )
    ]
    if not response_bindings:
        reasons.append("source_has_no_candidate_controller_response")
    generation = worker.get("configured_generation_parameters")
    if not isinstance(generation, dict):
        _fail("controller_generation_receipt_missing")
    config_sha = worker.get("candidate_config_sha256")
    expected = dict(
        schema="agentbench.process-rollout-identity.v1",
        task_name=result["task_name"],
        layout_id=result["layout_id"],
        episode_id=result["episode_id"],
        trajectory_kind="diagnostic" if reasons else "live_candidate_rollout",
        mode=result.get("mode"),
        actual_online_episode=result.get("actual_online_episode") is True,
        diagnostic_only=bool(reasons),
        diagnostic_reasons=sorted(set(reasons)),
        source_manifest_sha256=source["source_manifest_sha256"],
        episode_result=dict(
            path="result.json", sha256=entries["result.json"]["sha256"]
        ),
        controller_worker=dict(
            path="controller/minimax_workspace/worker.json",
            sha256=entries["controller/minimax_workspace/worker.json"]["sha256"],
        ),
        diagnostic_bindings=diagnostic_bindings,
        response_bindings=response_bindings,
        candidate_identity=candidate,
        controller_config_sha256=config_sha,
        controller_config_hash_scope=(
            "frozen_candidate_config"
            if config_sha
            else "unavailable_in_legacy_worker; worker_and_generation_bound_separately"
        ),
        controller_generation_sha256=fingerprint(generation),
        immutable_snapshot_verified=False,
    )
    for field in ("observed_response_models", "observed_system_fingerprints"):
        values = identity.get(field)
        if (
            not isinstance(values, list)
            or any(not isinstance(v, str) or not v for v in values)
            or values != sorted(set(values))
        ):
            _fail("source_response_identity_projection_invalid")
        if field == "observed_response_models" and not set(values) <= set(
            candidate["accepted_response_models"]
        ):
            _fail("source_response_identity_projection_invalid")
        expected[field] = values
    if identity != expected:
        _fail("source_identity_not_bound_to_original_proofs")
    return descriptors


def export_controller_context(
    episode, output, snapshot_id, *, diagnostic=False
) -> dict:
    """Make an immutable branch seed from one complete pre-decision request."""
    sid = _id(snapshot_id)
    root, manifest, identity = _source(episode, diagnostic)
    original_output = Path(output)
    output = original_output.resolve()
    if output.is_relative_to(root) or root.is_relative_to(output):
        _fail("context_output_must_be_outside_source_episode")
    if original_output.is_symlink() or output.exists():
        raise FileExistsError(output)
    receipt, payload, reason = _verified(root, sid, identity, manifest)
    if reason:
        _fail(reason)
    snapshot = receipt["snapshot"]
    checkpoint = _checkpoint(receipt, identity, diagnostic=diagnostic)
    source = dict(
        schema=SOURCE_SCHEMA,
        episode=str(root),
        source_manifest_sha256=identity["source_manifest_sha256"],
        snapshot_id=sid,
        native_tick=snapshot["anchor"]["native_tick"],
        rollout_identity=identity,
        candidate_identity=identity["candidate_identity"],
        controller_generation=copy.deepcopy(snapshot["generation"]),
        source_diagnostic_only=identity["diagnostic_only"],
        diagnostic_only=checkpoint["diagnostic_only"],
        leaderboard_eligible=checkpoint["leaderboard_eligible"],
        archive_inventory=receipt["inventory"],
        historical_wire_sha256=snapshot["wire_sha256"],
        dispatch_status=receipt["dispatch_status"],
        image_transport=copy.deepcopy(snapshot.get("image_transport")),
        projection=copy.deepcopy(snapshot.get("projection")),
        current_observation=copy.deepcopy(snapshot.get("current_observation")),
        images=copy.deepcopy(snapshot["images"]),
        identity_proofs=_proof_descriptors({r["path"]: r for r in manifest["files"]}),
        identity_proof_scope=copy.deepcopy(IDENTITY_SCOPE),
        task_name=identity["task_name"],
        layout_id=identity["layout_id"],
        episode_id=identity["episode_id"],
        model_inference_calls=0,
        physical_control_steps_added=0,
    )
    if source["controller_generation"] != {
        k: v for k, v in payload.items() if k not in {"model", "messages", "tools"}
    }:
        _fail("context_generation_receipt_mismatch")
    output.mkdir(parents=True, exist_ok=False)
    (output / "private").mkdir(mode=0o700)
    for row in receipt["inventory"]:
        path = _path(root, f"{ARCHIVE}/{row['path']}")
        digest = _private(output / ARCHIVE / row["path"], path.read_bytes())
        if digest != row["sha256"]:
            _fail("source_changed_during_context_export")
    _private(
        output / "private/source_evidence_manifest.json",
        (root / "EVIDENCE_MANIFEST.json").read_bytes(),
    )
    for proof in source["identity_proofs"]:
        digest = _private(
            output / proof["path"], _path(root, proof["source_path"]).read_bytes()
        )
        if digest != proof["sha256"]:
            _fail("source_identity_changed_during_context_export")
    write_new(output / "public/checkpoint.json", checkpoint)
    _private(output / "private/source.json", encoded(source))
    # Critical source dependencies and the complete original seal must still
    # agree after copying. The source itself is never written.
    _sealed(root)
    if file_sha(root / "EVIDENCE_MANIFEST.json") != identity["source_manifest_sha256"]:
        _fail("source_manifest_changed_during_context_export")
    seal_directory(output)
    load_controller_context_bundle(output)
    return dict(
        schema=SCHEMA,
        output=str(output),
        snapshot_id=sid,
        native_tick=checkpoint["native_tick"],
        checkpoint=str(output / "public/checkpoint.json"),
        dispatch_status=receipt["dispatch_status"],
        diagnostic_only=checkpoint["diagnostic_only"],
        leaderboard_eligible=checkpoint["leaderboard_eligible"],
        model_inference_calls=0,
        physical_control_steps_added=0,
    )


def load_controller_context_bundle(bundle) -> dict:
    """Verify an independent branch seed without reading source/future files."""
    root, manifest = _sealed(bundle)
    try:
        source = read_json(root / "private/source.json")
        checkpoint = read_json(root / "public/checkpoint.json")
        sid = _id(source["snapshot_id"])
        if (
            source.get("schema") != SOURCE_SCHEMA
            or checkpoint.get("schema") != CHECKPOINT_SCHEMA
        ):
            _fail("context_bundle_schema_invalid")
        if (
            file_sha(root / "private/source_evidence_manifest.json")
            != source["source_manifest_sha256"]
        ):
            _fail("source_seal_binding_mismatch")
        identity = source["rollout_identity"]
        if (
            source["source_manifest_sha256"] != identity["source_manifest_sha256"]
            or source["candidate_identity"] != identity["candidate_identity"]
            or source["source_diagnostic_only"] != identity["diagnostic_only"]
            or any(
                type(source[key]) is not bool
                for key in (
                    "source_diagnostic_only",
                    "diagnostic_only",
                    "leaderboard_eligible",
                )
            )
        ):
            _fail("context_source_identity_mismatch")
        receipt, payload, reason = _verified(root, sid, identity, manifest)
        if reason:
            _fail(reason)
        proofs = _verify_original_proofs(root, source, receipt["inventory"])
        expected = _checkpoint(receipt, identity, diagnostic=source["diagnostic_only"])
        if (
            checkpoint != expected
            or source["leaderboard_eligible"] != checkpoint["leaderboard_eligible"]
            or source["diagnostic_only"] != checkpoint["diagnostic_only"]
        ):
            _fail("context_checkpoint_binding_mismatch")
        if (
            source["native_tick"] != checkpoint["native_tick"]
            or source["historical_wire_sha256"] != checkpoint["wire_sha256"]
            or source["dispatch_status"] != checkpoint["dispatch_status"]
            or source["archive_inventory"] != receipt["inventory"]
            or source["controller_generation"] != receipt["snapshot"]["generation"]
            or source["controller_generation"]
            != {
                k: v
                for k, v in payload.items()
                if k not in {"model", "messages", "tools"}
            }
            or any(
                source.get(key) != receipt["snapshot"].get(key)
                for key in (
                    "image_transport",
                    "projection",
                    "current_observation",
                    "images",
                )
            )
            or any(
                source.get(key) != identity[key]
                for key in ("task_name", "layout_id", "episode_id")
            )
        ):
            _fail("context_payload_provenance_mismatch")
        allowed = {
            "public/checkpoint.json",
            "private/source.json",
            "private/source_evidence_manifest.json",
            *(f"{ARCHIVE}/{r['path']}" for r in receipt["inventory"]),
            *(proof["path"] for proof in proofs),
        }
        if {r["path"] for r in manifest["files"]} != allowed:
            _fail("noncausal_bundle_file_inventory")
        return dict(
            schema=SCHEMA, bundle_root=str(root), checkpoint=checkpoint, source=source
        )
    except ControllerContextExportInvalid:
        raise
    except (OSError, ValueError, RuntimeError, KeyError, TypeError):
        _fail("controller_context_bundle_invalid")


def restore_controller_context_payload(bundle) -> dict:
    metadata = load_controller_context_bundle(bundle)
    return _restore_payload(
        Path(metadata["bundle_root"]) / ARCHIVE, metadata["source"]["snapshot_id"]
    )


def restore_controller_context_wire(bundle) -> bytes:
    metadata = load_controller_context_bundle(bundle)
    return _restore_wire(
        Path(metadata["bundle_root"]) / ARCHIVE, metadata["source"]["snapshot_id"]
    )


load_bundle = load_controller_context_bundle
restore_payload = restore_controller_context_payload
restore_wire = restore_controller_context_wire
