"""Private provenance for V3 selection; never model input or native evaluation."""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path

from ..controller_context import verify_context_snapshot
from ..gateway_stream import SSE_FORMATS, StreamFailure, decode_saved_response
from ..process_identity import _candidate
from ..storage import file_sha, fingerprint, read_json, verify_directory

ARCHIVE = "private/controller_context"


class SnapshotEvidenceInvalid(ValueError):
    category = "snapshot_v3_evidence_invalid"


def sealed_episode(episode):
    root = Path(episode).resolve(strict=True)
    if Path(episode).is_symlink() or not root.is_dir():
        raise SnapshotEvidenceInvalid("sealed_episode_required")
    manifest = verify_directory(root)
    entries = {row["path"]: row for row in manifest["files"]}
    for name, row in entries.items():
        path = bound_path(root, name, entries)
        if path.stat().st_size != row["bytes"]:
            raise SnapshotEvidenceInvalid("source_size_mismatch")
    return root, entries


def bound_path(root, name, entries):
    if (
        not isinstance(name, str)
        or Path(name).is_absolute()
        or ".." in Path(name).parts
    ):
        raise SnapshotEvidenceInvalid("evidence_path_escape")
    root = Path(root).resolve()
    path = root / name
    row = entries.get(name)
    if (
        row is None
        or not path.resolve(strict=True).is_relative_to(root)
        or any(p.is_symlink() for p in [path, *path.parents] if p.is_relative_to(root))
        or file_sha(path) != row.get("sha256")
        or path.stat().st_size != row.get("bytes")
    ):
        raise SnapshotEvidenceInvalid("evidence_missing_changed_or_unsealed")
    return path


def decode_original_response(record, raw, *, accepted_models=None):
    """Reconstruct a private saved answer, with explicit stream provenance."""
    response_format = record.get("response_format")
    if response_format is not None and not isinstance(response_format, str):
        raise SnapshotEvidenceInvalid("original_response_invalid_format")
    if response_format in SSE_FORMATS and accepted_models is None:
        model = record.get("response_model")
        if not isinstance(model, str) or not model:
            raise SnapshotEvidenceInvalid("original_stream_model_binding_missing")
        accepted_models = [model]
    try:
        result = decode_saved_response(
            raw,
            response_format=response_format,
            accepted_models=accepted_models,
        )
    except (StreamFailure, ValueError, TypeError) as error:
        category = (
            error.category if isinstance(error, StreamFailure) else "invalid_format"
        )
        raise SnapshotEvidenceInvalid("original_response_" + category) from None
    if response_format in SSE_FORMATS and record.get("response_model") != result.get(
        "model"
    ):
        raise SnapshotEvidenceInvalid("original_stream_model_binding_mismatch")
    return result


def _validate_normal_response(record, raw, public, candidate, snapshot):
    sid = snapshot["snapshot_id"]
    binding = dict(snapshot_id=sid, wire_sha256=snapshot["wire_sha256"])
    if any(record.get(k) != v for k, v in binding.items()):
        raise SnapshotEvidenceInvalid("original_response_binding_mismatch")
    status = record.get("http_status")
    if (
        type(status) is not int
        or not 200 <= status < 300
        or record.get("complete") is not True
    ):
        raise SnapshotEvidenceInvalid("original_response_not_complete_2xx")
    response = decode_original_response(
        record, raw, accepted_models=candidate["accepted_response_models"]
    )
    if not isinstance(response, dict) or response.get("error"):
        raise SnapshotEvidenceInvalid("original_response_not_normal")
    choices = response.get("choices")
    if (
        response.get("model") not in candidate["accepted_response_models"]
        or not isinstance(choices, list)
        or len(choices) != 1
        or not isinstance(choices[0], dict)
        or not isinstance(choices[0].get("message"), dict)
        or choices[0]["message"].get("role", "assistant") != "assistant"
    ):
        raise SnapshotEvidenceInvalid("original_response_identity_or_choice_invalid")
    transport = public.get("transport", {})
    saved = public.get("response", {})
    response_format = record.get("response_format")
    if (
        response_format in SSE_FORMATS
        and transport.get("response_format") != response_format
    ):
        raise SnapshotEvidenceInvalid("original_response_format_binding_mismatch")
    if (
        transport.get("payload_sha256") != snapshot["wire_sha256"]
        or transport.get("response_sha256") != hashlib.sha256(raw).hexdigest()
        or transport.get("http_status") != status
        or transport.get("transport_attempts") != 1
        or transport.get("request_model") != candidate["model"]
        or transport.get("response_model") != response["model"]
        or transport.get("endpoint") != candidate["endpoint"]
        or saved.get("model") != response["model"]
    ):
        raise SnapshotEvidenceInvalid("original_gateway_acceptance_not_bound")
    details = dict(
        http_status=status,
        response_model=response["model"],
        system_fingerprint=response.get("system_fingerprint"),
    )
    if response_format in SSE_FORMATS:
        details["response_format"] = response_format
    return details


def verify_original_delivery(episode, snapshot_id):
    """Prove a normal original response, separately from the restored request.

    A durable dispatch intent proves neither server receipt nor a normal answer.
    Failure is an explicit eligibility result; source integrity failures raise.
    """
    root, entries = sealed_episode(episode)
    receipt = verify_context_snapshot(root / ARCHIVE, snapshot_id)
    snapshot = receipt["snapshot"]
    result = dict(
        schema="agentbench.snapshot-delivery-proof.v3",
        snapshot_id=snapshot_id,
        source_manifest_sha256=file_sha(root / "EVIDENCE_MANIFEST.json"),
        historical_wire_sha256=snapshot["wire_sha256"],
        delivery_status=receipt["dispatch_status"],
        normal_response_proven=False,
        eligible=False,
        reasons=[],
        inventory=[],
    )
    if receipt["dispatch_status"] != "attempted_uncertain":
        result["reasons"] = ["original_request_not_dispatched"]
        result["proof_sha256"] = fingerprint(result)
        return result
    record_name = f"{ARCHIVE}/responses/{snapshot_id}.json"
    error_name = f"{ARCHIVE}/errors/{snapshot_id}.json"
    if error_name in entries:
        result["delivery_status"] = "failed_original_request"
        result["reasons"] = ["original_request_has_error_record"]
    elif record_name not in entries:
        result["reasons"] = ["original_provider_receipt_unproven"]
    else:
        try:
            record = read_json(bound_path(root, record_name, entries))
            raw_ref = record["raw"]
            blob_name = f"{ARCHIVE}/{raw_ref['path']}"
            raw = bound_path(root, blob_name, entries).read_bytes()
            if (
                hashlib.sha256(raw).hexdigest() != raw_ref["sha256"]
                or len(raw) != raw_ref["bytes"]
            ):
                raise SnapshotEvidenceInvalid("original_response_blob_mismatch")
            request_name = f"{ARCHIVE}/requests/{snapshot_id}.json"
            if record.get("request_sha256") != entries[request_name]["sha256"]:
                raise SnapshotEvidenceInvalid("original_response_request_mismatch")
            index = snapshot["anchor"]["model_call"]
            public_name = (
                f"controller/minimax_workspace/model_{index:05d}_response.json"
            )
            candidate = _candidate(
                read_json(
                    bound_path(
                        root, "controller/minimax_workspace/worker.json", entries
                    )
                )
            )
            details = _validate_normal_response(
                record,
                raw,
                read_json(bound_path(root, public_name, entries)),
                candidate,
                snapshot,
            )
            names = [record_name, blob_name, public_name]
            result.update(
                delivery_status="normal_response_proven",
                normal_response_proven=True,
                eligible=True,
                **details,
                response_record_path=record_name,
                response_blob_path=blob_name,
                public_response_path=public_name,
                inventory=[copy.deepcopy(entries[name]) for name in names],
            )
        except (ValueError, KeyError, TypeError, OSError) as error:
            reason = (
                str(error)
                if isinstance(error, SnapshotEvidenceInvalid)
                else "original_response_proof_incomplete"
            )
            result["reasons"] = [reason]
    result["proof_sha256"] = fingerprint(result)
    return result


def verify_copied_delivery(proof, proof_root, original_entries, candidate, snapshot):
    """Validate private copied proof without reading the mutable source episode."""
    if proof.get("proof_sha256") != fingerprint(
        {k: v for k, v in proof.items() if k != "proof_sha256"}
    ):
        raise SnapshotEvidenceInvalid("delivery_proof_checksum")
    if proof.get("historical_wire_sha256") != snapshot["wire_sha256"]:
        raise SnapshotEvidenceInvalid("delivery_wire_mismatch")
    if proof.get("snapshot_id") != snapshot["snapshot_id"]:
        raise SnapshotEvidenceInvalid("delivery_snapshot_identity_mismatch")
    if proof.get("normal_response_proven") is not True:
        return False
    if (
        proof.get("delivery_status") != "normal_response_proven"
        or proof.get("eligible") is not True
        or proof.get("reasons") != []
    ):
        raise SnapshotEvidenceInvalid("delivery_eligibility_projection_mismatch")
    if f"{ARCHIVE}/errors/{snapshot['snapshot_id']}.json" in original_entries:
        raise SnapshotEvidenceInvalid("original_request_has_error_record")
    names = {
        proof[k]
        for k in ("response_record_path", "response_blob_path", "public_response_path")
    }
    if {row["path"] for row in proof.get("inventory", [])} != names:
        raise SnapshotEvidenceInvalid("delivery_inventory_invalid")
    for row in proof["inventory"]:
        if original_entries.get(row["path"]) != row:
            raise SnapshotEvidenceInvalid("delivery_not_bound_to_original_seal")
        bound_path(proof_root, row["path"], {r["path"]: r for r in proof["inventory"]})
    record = read_json(Path(proof_root) / proof["response_record_path"])
    if (
        record.get("request_sha256")
        != original_entries[f"{ARCHIVE}/requests/{snapshot['snapshot_id']}.json"][
            "sha256"
        ]
    ):
        raise SnapshotEvidenceInvalid("delivery_request_mismatch")
    raw = (Path(proof_root) / proof["response_blob_path"]).read_bytes()
    if record.get("raw", {}).get("sha256") != hashlib.sha256(raw).hexdigest() or record[
        "raw"
    ].get("bytes") != len(raw):
        raise SnapshotEvidenceInvalid("delivery_response_blob_mismatch")
    details = _validate_normal_response(
        record,
        raw,
        read_json(Path(proof_root) / proof["public_response_path"]),
        candidate,
        snapshot,
    )
    if any(proof.get(k) != v for k, v in details.items()):
        raise SnapshotEvidenceInvalid("delivery_projection_mismatch")
    return True
