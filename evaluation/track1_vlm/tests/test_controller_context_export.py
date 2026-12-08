"""Causal export fixtures never invoke a provider or simulator."""

import base64
import copy
import io
import json
import shutil
import stat

from PIL import Image
import pytest

from agentbench.controller_context import (
    ControllerContextArchive,
    verify_context_snapshot,
)
from agentbench.controller_context_export import (
    ControllerContextExportInvalid,
    export_controller_context,
    list_controller_context_snapshots,
    load_bundle,
    restore_payload,
    restore_wire,
)
from agentbench.storage import (
    file_sha,
    fingerprint,
    read_json,
    seal_directory,
    verify_directory,
    write_new,
)


def wire(payload):
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()


def image_url():
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), "red").save(buffer, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def payload(*, model="fixture/model", incomplete=False, marker="SEEN_PAST"):
    messages = [
        {"role": "system", "content": "Original full operation manual"},
        {"role": "user", "content": "Operate the same authorized episode"},
        {
            "role": "assistant",
            "content": None,
            "reasoning_content": "SEEN_OPAQUE_CONTINUITY",
            "tool_calls": [
                {
                    "id": "start-1",
                    "type": "function",
                    "function": {"name": "robodojo_start", "arguments": "{}"},
                }
            ],
        },
    ]
    if not incomplete:
        messages.extend(
            [
                {
                    "role": "tool",
                    "tool_call_id": "start-1",
                    "content": '{"success":true}',
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": marker},
                        {"type": "image_url", "image_url": {"url": image_url()}},
                    ],
                },
            ]
        )
    return {
        # Deliberately retain this nonalphabetical insertion order.
        "stream": False,
        "model": model,
        "messages": messages,
        "tools": [
            {
                "type": "function",
                "function": {"name": "robodojo_act", "parameters": {"type": "object"}},
            }
        ],
        "temperature": 0,
        "tool_choice": "required",
        "parallel_tool_calls": False,
    }


def source_episode(
    tmp_path,
    *,
    diagnostic=False,
    archive=True,
    incomplete=False,
    dispatched=True,
    model="fixture/model",
):
    root = tmp_path / "source"
    write_new(
        root / "result.json",
        {
            "schema": "agentbench.episode-result.v2",
            "task_name": "stack_bowls",
            "layout_id": 121,
            "episode_id": "episode-uuid",
            "mode": "live",
            "actual_online_episode": True,
            "diagnostic_only": diagnostic,
            "execution": {"native_control_steps": 2, "status": "interrupted"},
        },
    )
    write_new(root / "sim/summary.json", {"step_id": 2})
    write_new(
        root / "controller/minimax_workspace/worker.json",
        {
            "model": "fixture/model",
            "provider": "gateway-chat-completions",
            "endpoint": "https://fixture.invalid/v1/chat/completions",
            "accepted_response_models": ["fixture/version"],
            "configured_generation_parameters": {
                "temperature": 0,
                "tool_choice": "required",
                "parallel_tool_calls": False,
            },
            "candidate_config_sha256": "b" * 64,
            "pilot_only": diagnostic,
        },
    )
    write_new(
        root / "controller/minimax_workspace/model_00000_response.json",
        {
            "response": {
                "model": "fixture/version",
                "id": "response-0",
                "content": "CURRENT_NEXT_ACTION_NEVER_EXPORT",
            },
            "transport": {
                "request_model": "fixture/model",
                "response_model": "fixture/version",
                "response_sha256": "a" * 64,
                "transport_attempts": 1,
            },
        },
    )
    write_new(root / "private/truth.json", {"answer": "PRIVATE_TRUTH_NEVER_EXPORT"})
    write_new(
        root / "controller/minimax_workspace/NOTES.md",
        {"text": "FUTURE_NOTES_NEVER_EXPORT"},
    )
    original = payload(model=model, incomplete=incomplete)
    requests = []
    if archive:
        capture = ControllerContextArchive(root / "private/controller_context")
        for index, marker in enumerate(("SEEN_PAST", "FUTURE_CONTEXT_NEVER_EXPORT")):
            request_payload = (
                copy.deepcopy(original) if index == 0 else payload(marker=marker)
            )
            request = capture.before_dispatch(
                wire=wire(request_payload),
                anchor={
                    "episode_id": "episode-uuid",
                    "native_tick": 1,
                    "decision": 4,
                    "model_call": 7,
                    "tool_call": 1,
                    "request_id": f"request-{index}",
                    "phase": "act",
                },
                image_audit={"encoding": "jpeg", "quality": 90},
                projection={"compaction": "already_applied"},
            )
            if dispatched:
                capture.mark_dispatched(request)
                capture.after_response(
                    request,
                    raw=b'{"output":"CURRENT_OPAQUE_RESPONSE_NEVER_EXPORT"}',
                    http_status=200,
                )
            requests.append(request)
    seal_directory(root)
    return root, original, requests


def reseal(root):
    (root / "EVIDENCE_MANIFEST.json").unlink()
    seal_directory(root)


def rewrite(path, value):
    path.unlink()
    write_new(path, value)


def test_exact_wire_images_and_prior_opaque_context_survive_independent_export(
    tmp_path,
):
    root, original, requests = source_episode(tmp_path)
    before = file_sha(root / "EVIDENCE_MANIFEST.json")
    output = tmp_path / "branch"
    receipt = export_controller_context(root, output, requests[0]["snapshot_id"])
    assert (
        receipt["model_inference_calls"] == receipt["physical_control_steps_added"] == 0
    )
    assert restore_wire(output) == wire(original)
    assert restore_payload(output) == original
    restored = restore_payload(output)
    assert "max_tokens" not in restored and "max_completion_tokens" not in restored
    assert restored["messages"][2]["reasoning_content"] == "SEEN_OPAQUE_CONTINUITY"
    assert file_sha(root / "EVIDENCE_MANIFEST.json") == before
    verify_directory(root)
    data = load_bundle(output)
    assert data["source"]["candidate_identity"]["accepted_response_models"] == [
        "fixture/version"
    ]
    assert data["source"]["controller_generation"] == {
        k: v for k, v in original.items() if k not in {"messages", "tools", "model"}
    }
    assert data["source"]["image_transport"] == {"encoding": "jpeg", "quality": 90}
    assert data["checkpoint"]["dispatch_status"] == "attempted_uncertain"
    assert data["checkpoint"]["provider_received_proven"] is False
    # It remains independently restorable after the original source is moved.
    root.rename(tmp_path / "moved-source")
    assert restore_wire(output) == wire(original)


def test_only_selected_request_dependencies_are_copied_no_current_or_future_data(
    tmp_path,
):
    root, _, requests = source_episode(tmp_path)
    output = tmp_path / "branch"
    export_controller_context(root, output, requests[0]["snapshot_id"])
    paths = [str(p.relative_to(output)) for p in output.rglob("*") if p.is_file()]
    assert not any("/responses/" in p or "/errors/" in p for p in paths)
    assert (
        f"private/controller_context/requests/{requests[1]['snapshot_id']}.json"
        not in paths
    )
    for path in output.rglob("*"):
        if path.is_file():
            text = path.read_bytes()
            for forbidden in (
                b"CURRENT_NEXT_ACTION_NEVER_EXPORT",
                b"PRIVATE_TRUTH_NEVER_EXPORT",
                b"FUTURE_NOTES_NEVER_EXPORT",
                b"FUTURE_CONTEXT_NEVER_EXPORT",
                b"CURRENT_OPAQUE_RESPONSE_NEVER_EXPORT",
            ):
                assert forbidden not in text
    public = (output / "public/checkpoint.json").read_text()
    assert "SEEN_PAST" not in public and "SEEN_OPAQUE_CONTINUITY" not in public
    for path in (output / "private").rglob("*"):
        assert stat.S_IMODE(path.stat().st_mode) == (0o700 if path.is_dir() else 0o600)


def test_same_native_tick_and_model_call_have_distinct_snapshot_and_request_ids(
    tmp_path,
):
    root, _, requests = source_episode(tmp_path)
    index = list_controller_context_snapshots(root)
    rows = index["checkpoints"]
    assert len(rows) == 2
    assert {r["native_tick"] for r in rows} == {1}
    assert {r["anchor"]["model_call"] for r in rows} == {7}
    assert (
        len({r["snapshot_id"] for r in rows})
        == len({r["anchor"]["request_id"] for r in rows})
        == 2
    )
    assert rows[0]["snapshot_id"] == requests[0]["snapshot_id"]
    assert {
        "native_tick": 2,
        "reason": "terminal_or_interrupted_tick_has_no_complete_historical_request",
    } in index["exclusions"]
    assert "SEEN_OPAQUE_CONTINUITY" not in str(index)


def test_complete_prepared_budget_stopped_snapshot_is_valid_but_not_dispatched(
    tmp_path,
):
    root, original, requests = source_episode(tmp_path, dispatched=False)
    output = tmp_path / "branch"
    export_controller_context(root, output, requests[0]["snapshot_id"])
    metadata = load_bundle(output)
    assert metadata["checkpoint"]["dispatch_status"] == "prepared_not_dispatched"
    assert metadata["checkpoint"]["provider_received_proven"] is False
    assert not (output / "private/controller_context/dispatches").exists()
    assert restore_wire(output) == wire(original)


def test_incomplete_tool_transaction_is_listed_as_excluded_and_never_exported(tmp_path):
    root, _, requests = source_episode(tmp_path, incomplete=True)
    index = list_controller_context_snapshots(root)
    assert index["checkpoints"][0]["snapshot_id"] == requests[1]["snapshot_id"]
    assert {
        "snapshot_id": requests[0]["snapshot_id"],
        "reason": "incomplete_tool_transaction",
    } in index["exclusions"]
    with pytest.raises(
        ControllerContextExportInvalid, match="incomplete_tool_transaction"
    ):
        export_controller_context(root, tmp_path / "branch", requests[0]["snapshot_id"])
    assert not (tmp_path / "branch").exists()


def test_diagnostic_source_requires_explicit_mode_and_can_never_be_upgraded(tmp_path):
    root, _, requests = source_episode(tmp_path, diagnostic=True)
    for action in (
        lambda: list_controller_context_snapshots(root),
        lambda: export_controller_context(
            root, tmp_path / "blocked", requests[0]["snapshot_id"]
        ),
    ):
        with pytest.raises(ControllerContextExportInvalid, match="explicit_diagnostic"):
            action()
    assert not (tmp_path / "blocked").exists()
    output = tmp_path / "diagnostic"
    export_controller_context(root, output, requests[0]["snapshot_id"], diagnostic=True)
    data = load_bundle(output)
    assert data["checkpoint"]["diagnostic_only"] is True
    assert data["checkpoint"]["leaderboard_eligible"] is False
    assert data["source"]["source_diagnostic_only"] is True


def test_explicit_diagnostic_export_of_formal_source_stays_diagnostic(tmp_path):
    root, _, requests = source_episode(tmp_path)
    output = tmp_path / "branch"
    export_controller_context(root, output, requests[0]["snapshot_id"], diagnostic=True)
    data = load_bundle(output)
    assert data["source"]["source_diagnostic_only"] is False
    assert data["checkpoint"]["diagnostic_only"] is True
    assert data["checkpoint"]["leaderboard_eligible"] is False


def test_legacy_hash_only_episode_refuses_claim_of_complete_restore(tmp_path):
    root, _, _ = source_episode(tmp_path, archive=False)
    with pytest.raises(
        ControllerContextExportInvalid, match="archive_unavailable_for_legacy_episode"
    ):
        list_controller_context_snapshots(root)


@pytest.mark.parametrize("where", ["source", "bundle"])
def test_tampered_media_refused_even_if_declared_file_size_is_unchanged(
    tmp_path, where
):
    root, _, requests = source_episode(tmp_path)
    output = tmp_path / "branch"
    export_controller_context(root, output, requests[0]["snapshot_id"])
    target = root if where == "source" else output
    media = (
        target / "private/controller_context" / requests[0]["images"][0]["blob"]["path"]
    )
    original = media.read_bytes()
    media.write_bytes(bytes([original[0] ^ 1]) + original[1:])
    with pytest.raises(ControllerContextExportInvalid, match="sealed_evidence_invalid"):
        (
            (lambda: list_controller_context_snapshots(target))()
            if where == "source"
            else load_bundle(target)
        )


def test_resealed_path_escape_refused_without_writing_output(tmp_path):
    root, _, requests = source_episode(tmp_path)
    request_path = (
        root
        / "private/controller_context/requests"
        / f"{requests[0]['snapshot_id']}.json"
    )
    bad = read_json(request_path)
    bad["payload_template"]["path"] = "../../truth.json"
    bad["record_sha256"] = fingerprint(
        {k: v for k, v in bad.items() if k != "record_sha256"}
    )
    rewrite(request_path, bad)
    reseal(root)
    with pytest.raises(ControllerContextExportInvalid, match="snapshot_invalid"):
        export_controller_context(root, tmp_path / "branch", requests[0]["snapshot_id"])
    assert not (tmp_path / "branch").exists()


def test_symlink_cannot_replace_a_source_dependency_even_with_identical_bytes(tmp_path):
    root, _, requests = source_episode(tmp_path)
    media = (
        root / "private/controller_context" / requests[0]["images"][0]["blob"]["path"]
    )
    external = tmp_path / "external-image.bin"
    external.write_bytes(media.read_bytes())
    media.unlink()
    media.symlink_to(external)
    with pytest.raises(ControllerContextExportInvalid, match="sealed_evidence_invalid"):
        export_controller_context(root, tmp_path / "branch", requests[0]["snapshot_id"])
    assert not (tmp_path / "branch").exists()


def test_unrelated_future_file_cannot_be_added_to_resealed_bundle(tmp_path):
    root, _, requests = source_episode(tmp_path)
    output = tmp_path / "branch"
    export_controller_context(root, output, requests[0]["snapshot_id"])
    write_new(output / "private/current_response.json", {"secret": "future"})
    reseal(output)
    with pytest.raises(
        ControllerContextExportInvalid, match="noncausal_bundle_file_inventory"
    ):
        load_bundle(output)


def test_bound_generation_or_dispatch_metadata_cannot_be_rewritten_in_bundle(tmp_path):
    root, _, requests = source_episode(tmp_path)
    output = tmp_path / "branch"
    export_controller_context(root, output, requests[0]["snapshot_id"])
    path = output / "private/source.json"
    source = read_json(path)
    source["controller_generation"]["max_tokens"] = 1024
    rewrite(path, source)
    reseal(output)
    with pytest.raises(
        ControllerContextExportInvalid, match="payload_provenance_mismatch"
    ):
        load_bundle(output)


@pytest.mark.parametrize("destination", ["inside", "ancestor", "existing"])
def test_output_cannot_overlap_source_or_overwrite_existing_files(
    tmp_path, destination
):
    root, _, requests = source_episode(tmp_path)
    output = root / "new" if destination == "inside" else tmp_path
    if destination == "existing":
        output = tmp_path / "existing"
        write_new(output / "preserve.json", {"user": "work"})
    with pytest.raises((ControllerContextExportInvalid, FileExistsError)):
        export_controller_context(root, output, requests[0]["snapshot_id"])
    if destination == "existing":
        assert read_json(output / "preserve.json") == {"user": "work"}


def test_wrong_candidate_snapshot_never_exports(tmp_path):
    root, _, requests = source_episode(tmp_path, model="other/model")
    with pytest.raises(
        ControllerContextExportInvalid, match="candidate_model_mismatch"
    ):
        export_controller_context(root, tmp_path / "branch", requests[0]["snapshot_id"])


def test_native_step_is_not_treated_as_snapshot_id(tmp_path):
    root, _, _ = source_episode(tmp_path)
    with pytest.raises(ControllerContextExportInvalid, match="explicit_archive_id"):
        export_controller_context(root, tmp_path / "branch", 1)


def test_ordered_tool_boundary_is_required_even_if_capture_has_all_results(tmp_path):
    root, original, _ = source_episode(tmp_path)
    (root / "EVIDENCE_MANIFEST.json").unlink()
    body = copy.deepcopy(original)
    body["messages"][2]["tool_calls"].append(
        {
            "id": "second",
            "type": "function",
            "function": {"name": "read_file", "arguments": "{}"},
        }
    )
    body["messages"].insert(
        3, {"role": "tool", "tool_call_id": "second", "content": "already seen"}
    )
    capture = ControllerContextArchive(root / "private/controller_context")
    request = capture.before_dispatch(
        wire=wire(body),
        anchor={
            "episode_id": "episode-uuid",
            "native_tick": 1,
            "decision": 5,
            "model_call": 8,
            "tool_call": 2,
            "request_id": "reversed-tools",
            "phase": "act",
        },
    )
    assert request["transaction_complete"] is True
    seal_directory(root)
    with pytest.raises(
        ControllerContextExportInvalid, match="incomplete_tool_transaction"
    ):
        export_controller_context(root, tmp_path / "branch", request["snapshot_id"])


def test_current_observation_metadata_must_bind_same_request_and_native_tick(tmp_path):
    root, _, requests = source_episode(tmp_path)
    request_path = (
        root
        / "private/controller_context/requests"
        / f"{requests[0]['snapshot_id']}.json"
    )
    request = read_json(request_path)
    request["current_observation"] = {
        "native_tick": 2,
        "request_id": "future-request",
        "images": [],
    }
    request["record_sha256"] = fingerprint(
        {k: v for k, v in request.items() if k != "record_sha256"}
    )
    rewrite(request_path, request)
    # The previous dispatch still binds the old request; remove it to model a
    # prepared-only malformed checkpoint and exercise the independent boundary.
    (
        root
        / "private/controller_context/dispatches"
        / f"{request['snapshot_id']}.json"
    ).unlink()
    reseal(root)
    with pytest.raises(
        ControllerContextExportInvalid, match="current_observation_anchor_mismatch"
    ):
        export_controller_context(root, tmp_path / "branch", request["snapshot_id"])


def test_resealed_candidate_route_claim_cannot_diverge_from_original_worker(tmp_path):
    root, _, requests = source_episode(tmp_path)
    output = tmp_path / "branch"
    export_controller_context(root, output, requests[0]["snapshot_id"])
    original_seal = file_sha(output / "private/source_evidence_manifest.json")
    path = output / "private/source.json"
    source = read_json(path)
    source["candidate_identity"][
        "endpoint"
    ] = "https://different.invalid/v1/chat/completions"
    source["rollout_identity"]["candidate_identity"]["endpoint"] = source[
        "candidate_identity"
    ]["endpoint"]
    rewrite(path, source)
    reseal(output)
    assert file_sha(output / "private/source_evidence_manifest.json") == original_seal
    with pytest.raises(
        ControllerContextExportInvalid, match="identity_not_bound_to_original_proofs"
    ):
        load_bundle(output)


def test_resealed_new_request_cannot_replace_original_snapshot_dependencies(tmp_path):
    root, original, requests = source_episode(tmp_path, dispatched=False)
    output = tmp_path / "branch"
    export_controller_context(root, output, requests[0]["snapshot_id"])
    original_seal = file_sha(output / "private/source_evidence_manifest.json")
    source_path = output / "private/source.json"
    source = read_json(source_path)
    body = copy.deepcopy(original)
    body["messages"][-1]["content"][0]["text"] = "FUTURE_ANSWER_INJECTED_AFTER_EXPORT"
    forged = ControllerContextArchive(tmp_path / "forged")
    snapshot = forged.before_dispatch(
        wire=wire(body),
        anchor=requests[0]["anchor"],
        image_audit=requests[0]["image_transport"],
        projection=requests[0]["projection"],
    )
    inventory = verify_context_snapshot(forged.root, snapshot["snapshot_id"])[
        "inventory"
    ]
    shutil.rmtree(output / "private/controller_context")
    shutil.copytree(forged.root, output / "private/controller_context")
    checkpoint_path = output / "public/checkpoint.json"
    checkpoint = read_json(checkpoint_path)
    checkpoint.update(
        wire_sha256=snapshot["wire_sha256"], wire_bytes=snapshot["wire_bytes"]
    )
    rewrite(checkpoint_path, checkpoint)
    source.update(
        archive_inventory=inventory,
        historical_wire_sha256=snapshot["wire_sha256"],
        images=snapshot["images"],
    )
    rewrite(source_path, source)
    reseal(output)
    assert file_sha(output / "private/source_evidence_manifest.json") == original_seal
    with pytest.raises(
        ControllerContextExportInvalid,
        match="dependency_not_bound_to_original_source_seal",
    ):
        restore_payload(output)


@pytest.mark.parametrize("proof", ["worker", "result"])
def test_resealed_identity_proof_bytes_still_require_original_source_hash(
    tmp_path, proof
):
    root, _, requests = source_episode(tmp_path)
    output = tmp_path / "branch"
    export_controller_context(root, output, requests[0]["snapshot_id"])
    path = output / f"private/source_identity/{proof}.json"
    value = read_json(path)
    value["model" if proof == "worker" else "task_name"] = "forged-value"
    rewrite(path, value)
    reseal(output)
    with pytest.raises(
        ControllerContextExportInvalid, match="identity_proof_checksum_mismatch"
    ):
        load_bundle(output)


def test_private_identity_outcome_proof_is_excluded_from_restored_request_and_public_index(
    tmp_path,
):
    root, original, requests = source_episode(tmp_path)
    path = root / "result.json"
    result = read_json(path)
    result["execution"]["private_outcome"] = "IDENTITY_ONLY_FUTURE_OUTCOME"
    rewrite(path, result)
    reseal(root)
    output = tmp_path / "branch"
    export_controller_context(root, output, requests[0]["snapshot_id"])
    assert (
        "IDENTITY_ONLY_FUTURE_OUTCOME"
        in (output / "private/source_identity/result.json").read_text()
    )
    assert restore_wire(output) == wire(original)
    assert b"IDENTITY_ONLY_FUTURE_OUTCOME" not in restore_wire(output)
    assert (
        "IDENTITY_ONLY_FUTURE_OUTCOME"
        not in (output / "public/checkpoint.json").read_text()
    )
    assert "IDENTITY_ONLY_FUTURE_OUTCOME" not in str(
        list_controller_context_snapshots(root)
    )
    assert (
        load_bundle(output)["source"]["identity_proof_scope"][
            "identity_proofs_are_model_context"
        ]
        is False
    )


def test_resealed_diagnostic_upgrade_refused_by_original_result_and_worker(tmp_path):
    root, _, requests = source_episode(tmp_path, diagnostic=True)
    output = tmp_path / "branch"
    export_controller_context(root, output, requests[0]["snapshot_id"], diagnostic=True)
    source_path = output / "private/source.json"
    source = read_json(source_path)
    source.update(
        diagnostic_only=False, source_diagnostic_only=False, leaderboard_eligible=True
    )
    source["rollout_identity"].update(
        diagnostic_only=False,
        diagnostic_reasons=[],
        trajectory_kind="live_candidate_rollout",
    )
    rewrite(source_path, source)
    checkpoint_path = output / "public/checkpoint.json"
    checkpoint = read_json(checkpoint_path)
    checkpoint.update(diagnostic_only=False, leaderboard_eligible=True)
    rewrite(checkpoint_path, checkpoint)
    reseal(output)
    with pytest.raises(
        ControllerContextExportInvalid, match="identity_not_bound_to_original_proofs"
    ):
        load_bundle(output)


def test_explicit_worker_diagnostic_flag_requires_diagnostic_export_and_cannot_be_upgraded(
    tmp_path,
):
    # Preserve the old identity resolver's interpretation while applying the
    # stricter new protocol gate to the separately pinned worker diagnostic flag.
    root, _, requests = source_episode(tmp_path)
    worker_path = root / "controller/minimax_workspace/worker.json"
    worker = read_json(worker_path)
    worker["diagnostic_only"] = True
    rewrite(worker_path, worker)
    reseal(root)
    for action in (
        lambda: list_controller_context_snapshots(root),
        lambda: export_controller_context(
            root, tmp_path / "formal", requests[0]["snapshot_id"]
        ),
    ):
        with pytest.raises(
            ControllerContextExportInvalid, match="explicit_diagnostic_mode"
        ):
            action()
    assert not (tmp_path / "formal").exists()
    assert all(
        row["diagnostic_only"]
        for row in list_controller_context_snapshots(root, diagnostic=True)[
            "checkpoints"
        ]
    )
    output = tmp_path / "diagnostic"
    export_controller_context(root, output, requests[0]["snapshot_id"], diagnostic=True)
    metadata = load_bundle(output)
    assert metadata["checkpoint"]["diagnostic_only"] is True
    assert metadata["checkpoint"]["leaderboard_eligible"] is False
    source_path = output / "private/source.json"
    source = read_json(source_path)
    source.update(diagnostic_only=False, leaderboard_eligible=True)
    rewrite(source_path, source)
    checkpoint_path = output / "public/checkpoint.json"
    checkpoint = read_json(checkpoint_path)
    checkpoint.update(diagnostic_only=False, leaderboard_eligible=True)
    rewrite(checkpoint_path, checkpoint)
    reseal(output)
    with pytest.raises(
        ControllerContextExportInvalid,
        match="diagnostic_worker_requires_diagnostic_context_bundle",
    ):
        load_bundle(output)
