"""Recompile sealed ID24 initial captures; no reset, provider, or credentials.

Source evidence is immutable. Draft reviews may be refined in separate files;
the exact-content QualificationStore receives only a complete final review.
"""
from __future__ import annotations

import copy
from collections import Counter
from pathlib import Path

from ..contracts import InitialSnapshot
from ..native16.archive import _source, _json
from ..providers import validate_initial_request_scope
from ..qualification import QualificationStore, fullsnapshot_binding, validate_initial_review
from ..storage import file_sha, fingerprint, read_json, seal_directory, verify_directory, write_new, case_digest
from .asset_geometry import PATH as ASSET_PATH
from .manifest import load_manifest, validate_manifest
from .oracle import ID24SnapshotOracle


def _require(condition, reason):
    if not condition:
        raise ValueError("id24_visual_audit:" + reason)


def _disjoint(a, b):
    return a != b and a not in b.parents and b not in a.parents


def audit_capture(capture, manifest, destination, *, review=None, final_store=None, assets=ASSET_PATH):
    """Write a new sealed audit bundle and return its qualification summary.

    ``manifest`` and ``review`` accept JSON paths or already loaded dictionaries.
    The oracle still checks physical asset bytes on the source host. No source
    capture is rewritten; missing engineering evidence is never a zero score.
    Passing ``final_store`` is explicit final-review publication authorization,
    conditional on every question reaching eligible/ineligible in this build.
    """
    root, entries = _source(capture)
    seal_name = "manifest.json" if (root / "manifest.json").is_file() else "EVIDENCE_MANIFEST.json"
    verify_directory(root, seal_name)
    output = Path(destination).resolve()
    _require(_disjoint(root, output) and not output.exists() and not Path(destination).is_symlink(), "new_separate_output_required")
    store_root = Path(final_store).resolve() if final_store is not None else None
    if store_root is not None:
        _require(_disjoint(store_root, root) and _disjoint(store_root, output), "store_must_be_separate_from_source_and_output")
    manifest_path = Path(manifest) if isinstance(manifest, (str, Path)) else None
    scenes = load_manifest(manifest_path) if manifest_path else copy.deepcopy(manifest)
    validate_manifest(scenes)
    captured = _json(root, "check_result.json", entries)
    _require(captured.get("status") == "initialization_captured" and captured.get("model_calls") == 0,
             "successful_zero_model_capture_required")
    cases = [c for c in scenes["cases"] if c["case_id"] == captured.get("case_id")]
    _require(len(cases) == 1, "capture_case_outside_manifest")
    case = cases[0]
    native = _json(root, "private/native_case.json", entries)
    _require(native.get("source") == "unibench_id24" and native.get("id24_record") == case, "captured_case_changed")
    request = _json(root, "check_request.json", entries)
    _require(request.get("case_id") == case["case_id"] and request.get("model_calls") == 0
             and request.get("purpose") == "zero_model_qualification", "capture_request_changed")
    snapshot = InitialSnapshot(captured["episode_id"], case["task_name"], case["layout_id"], root / "public",
        _json(root, "public/initial_snapshot.json", entries), _json(root, "private/initial_truth.json", entries),
        _json(root, "private/initial_provenance.json", entries))
    original = _json(root, "private/initial_dynamic_truth.json", entries)
    _require(original.get("episode_id") == snapshot.episode_id and original.get("case_id") == case["case_id"]
             and original.get("bindings", {}).get("case_contract_sha256") == case_digest(case), "original_truth_case_mismatch")
    original_items = _json(root, "private/grading_manifest.json", entries)["items"]
    original_questions = _json(root, "public/questions.json", entries)["items"]
    old_review = _json(root, "private/initial_visual_review.json", entries) if "private/initial_visual_review.json" in entries else None
    oracle = ID24SnapshotOracle(scenes, assets, wait_seconds=0)
    baseline_questions, baseline_items = oracle.build(snapshot, qualification=old_review)
    _require(oracle.last_report == original and baseline_items == original_items and baseline_questions == original_questions,
             "original_snapshot_truth_or_compiler_not_reproducible")
    draft_path = Path(review) if isinstance(review, (str, Path)) else None
    selected_review = read_json(draft_path) if draft_path else copy.deepcopy(review) if review is not None else old_review
    questions, items = baseline_questions, baseline_items
    if selected_review is not None:
        selected_review = validate_initial_review(selected_review, snapshot, baseline_items, bindings=original["bindings"])
        questions, items = oracle.build(snapshot, qualification=selected_review)
        _require(oracle.last_report["bindings"] == original["bindings"], "review_changed_snapshot_or_compiler_bindings")
    ready = oracle.last_report["dispatch_ready"] is True
    request_proof = validate_initial_request_scope(
        [q for q, item in zip(questions, items) if item["eligibility"]["status"] == "eligible"], snapshot.public_root)
    store_path, store_status = None, "not_requested"
    if store_root is not None:
        store_status = "not_saved_pending" if not ready else "not_saved_no_review" if selected_review is None else "saved"
        if ready and selected_review is not None:
            store_path = QualificationStore(store_root).path(snapshot.task_name, snapshot.layout_id, selected_review["content_sha256"])
            if store_path.exists():
                _require(read_json(store_path) == selected_review, "final_store_key_already_has_different_review")
                store_status = "already_saved_identical"
    summary = {
        "schema": "agentbench.id24.initial-visual-audit.v1", "case_id": case["case_id"], "episode_id": snapshot.episode_id,
        "status": "qualified" if ready else "pending", "dispatch_ready": ready,
        "model_calls": 0, "candidate_api_calls": 0, "reset_calls": 0, "physical_steps": 0,
        "source_capture": str(root), "source_public_root": str(snapshot.public_root),
        "source_manifest_sha256": file_sha(root / seal_name), "snapshot_sha256": fullsnapshot_binding(snapshot),
        "scene_manifest_sha256": file_sha(manifest_path) if manifest_path else None,
        "scene_manifest_fingerprint": fingerprint(scenes), "review_sha256": fingerprint(selected_review) if selected_review else None,
        "review_source_sha256": file_sha(draft_path) if draft_path else None,
        "counts": dict(Counter(i["eligibility"]["status"] for i in items)),
        "final_review_store": {"status": store_status, "path": str(store_path) if store_path else None},
        "questions": [{"question_id": i["question_id"], "dimension": i["dimension"], "eligibility": i["eligibility"],
                       "requirements": i["requirements"], "truth_error": i.get("truth_error")} for i in items],
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "private").mkdir(mode=0o700)
    for path, value in (("summary.json", summary), ("public/questions.json", {"items": questions}),
                        ("private/grading_manifest.json", {"items": items}), ("private/initial_dynamic_truth.json", oracle.last_report),
                        ("private/initial_request_validation.json", request_proof),
                        ("private/initial_visual_review_template.json", oracle.qualification_template(snapshot, items))):
        write_new(output / path, value)
    if selected_review is not None:
        write_new(output / "private/initial_visual_review.json", selected_review)
    if store_status == "saved":
        QualificationStore(store_root).save_initial_review(selected_review, snapshot, items, bindings=oracle.last_report["bindings"])
    # Check again before sealing the derivative, including no writes by this tool.
    verify_directory(root, seal_name)
    _require(file_sha(root / seal_name) == summary["source_manifest_sha256"], "source_capture_changed_during_audit")
    seal_directory(output)
    return summary
