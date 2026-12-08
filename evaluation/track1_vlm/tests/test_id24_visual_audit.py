"""Offline audit uses the real oracle/qualifier with CPU scene-read fixtures."""
import copy
from pathlib import Path

import pytest

from agentbench.id24 import oracle, visual_audit as subject
from agentbench.id24.asset_geometry import _case
from agentbench.qualification import validate_initial_review
from agentbench.storage import encoded, file_sha, fingerprint, read_json, seal_directory, verify_directory, write_new
from test_id24_oracle import SceneFixture, snapshot
from agentbench import datapaths

pytestmark = pytest.mark.needs_data

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="module")
def manifest():
    return read_json(datapaths.contract("scenes/unibench-id24-v1.json"))


@pytest.fixture
def capture(tmp_path, monkeypatch, manifest):
    case = next(c for c in manifest["cases"] if c["task_name"] == "set_button_colors")
    class ReviewedScene(SceneFixture):
        capability = None
        def __init__(self, *args):
            super().__init__(*args)
            self.visual_review = None
        def machine_visibility(self, label, view="any", trait="visible"):
            return None
        def visibility(self, label, view="any", trait="visible"):
            values = [r["value"] for q in (self.visual_review or {}).get("questions", {}).values()
                      for r in q.get("observations", []) if r["label"] == label and r["trait"] == trait
                      and (view == "any" or r["view"] == view)]
            return True if True in values else None
        def visible_labels(self, labels, view="any"):
            for label in labels:
                self.queried_capabilities.add((label, view, "visible"))
            if not all(self.visibility(label, view) is True for label in labels):
                raise oracle.SceneFactMissing("current_visual_evidence_missing", labels=labels)
            return list(labels)
        def apply_review(self, review, *, items, bindings):
            self.visual_review = validate_initial_review(review, self.snapshot, items, bindings=bindings)
    monkeypatch.setattr(oracle, "ID24SceneFacts", ReviewedScene)
    factory = lambda scenes, assets, **kwargs: oracle.ID24SnapshotOracle(scenes, [], **kwargs)
    monkeypatch.setattr(subject, "ID24SnapshotOracle", factory)
    root = tmp_path / "capture"; root.mkdir()
    snap = snapshot(root, case)
    layout = {}
    for obj in _case(case)["objects"]:
        layout.setdefault(obj["kind"], {}).setdefault(obj["category"], []).append(obj)
    snap.private["layout"] = layout
    adapter = factory(manifest, [])
    questions, items = adapter.build(snap)
    values = {
        "check_result.json": {"status": "initialization_captured", "case_id": case["case_id"], "episode_id": snap.episode_id, "model_calls": 0},
        "check_request.json": {"case_id": case["case_id"], "model_calls": 0, "purpose": "zero_model_qualification"},
        "private/native_case.json": {"source": "unibench_id24", "id24_record": case},
        "public/initial_snapshot.json": snap.public, "private/initial_truth.json": snap.private,
        "private/initial_provenance.json": snap.provenance, "private/initial_dynamic_truth.json": adapter.last_report,
        "private/grading_manifest.json": {"items": items}, "public/questions.json": {"items": questions},
        "private/initial_visual_review_template.json": adapter.qualification_template(snap, items),
    }
    for path, value in values.items(): write_new(root / path, value)
    seal_directory(root)
    return root, snap, case


def complete_review(capture):
    root, snap, _ = capture
    review = read_json(root / "private/initial_visual_review_template.json")
    review["reviewer"] = {"method": "human_review", "identity": "independent synthetic test reviewer",
                          "independent_of_candidate": True, "reviewed_utc": "2026-10-23T12:00:00Z",
                          "evidence": [{"view": row["view"], "sha256": row["sha256"]} for row in snap.public["images"]]}
    observations = [{"label": label, "view": image["view"], "trait": trait, "value": True, "image_sha256": image["sha256"]}
                    for label in ("left_button", "right_button") for trait in ("visible", "color") for image in snap.public["images"]]
    first = next(iter(review["review_requests"]))
    review["questions"] = {first: {"observations": observations}}
    return review


def test_pending_audit_preserves_original_and_never_publishes_partial_review(capture, manifest, tmp_path):
    root, _, _ = capture
    before = file_sha(root / "EVIDENCE_MANIFEST.json")
    store, output = tmp_path / "final-store", tmp_path / "audit-pending"
    summary = subject.audit_capture(root, manifest, output, final_store=store)
    assert summary["status"] == "pending" and summary["counts"]["pending"] > 0
    assert summary["final_review_store"]["status"] == "not_saved_pending" and not store.exists()
    assert summary["source_manifest_sha256"] == before == file_sha(root / "EVIDENCE_MANIFEST.json")
    assert summary["reset_calls"] == summary["model_calls"] == summary["candidate_api_calls"] == summary["physical_steps"] == 0
    assert all("requirements" in row for row in summary["questions"])
    verify_directory(root); verify_directory(output)


def test_complete_review_recompiles_and_publishes_once_after_qualification(capture, manifest, tmp_path):
    root, _, _ = capture
    review = complete_review(capture)
    draft = tmp_path / "draft.json"; write_new(draft, review)
    store, output = tmp_path / "final-store", tmp_path / "qualified"
    summary = subject.audit_capture(root, manifest, output, review=draft, final_store=store)
    assert summary["dispatch_ready"] and summary["status"] == "qualified"
    assert summary["counts"] == {"eligible": 5}
    assert summary["final_review_store"]["status"] == "saved"
    assert read_json(Path(summary["final_review_store"]["path"])) == review
    assert summary["review_source_sha256"] == file_sha(draft)
    assert read_json(output / "private/initial_request_validation.json")["questions"] == 5
    assert not (root / "private/initial_visual_review.json").exists()
    verify_directory(root); verify_directory(output)
    again = subject.audit_capture(root, manifest, tmp_path / "again", review=review, final_store=store)
    assert again["final_review_store"]["status"] == "already_saved_identical"


def test_partial_draft_never_enters_immutable_store(capture, manifest, tmp_path):
    root, _, _ = capture
    draft = complete_review(capture)
    rows = next(iter(draft["questions"].values()))
    rows["observations"] = [r for r in rows["observations"] if r["label"] == "left_button"]
    store = tmp_path / "final-store"
    summary = subject.audit_capture(root, manifest, tmp_path / "partial", review=draft, final_store=store)
    assert not summary["dispatch_ready"] and not store.exists()
    assert summary["final_review_store"]["status"] == "not_saved_pending"
    assert summary["review_sha256"] == fingerprint(draft)


def test_different_snapshot_review_and_direct_gold_are_rejected(capture, manifest, tmp_path):
    root, _, _ = capture
    draft = complete_review(capture); draft["content_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="another snapshot"):
        subject.audit_capture(root, manifest, tmp_path / "wrong-snapshot", review=draft)
    draft = complete_review(capture)
    next(iter(draft["questions"].values()))["reference"] = {"value": 42}
    with pytest.raises(ValueError, match="cannot replace reference"):
        subject.audit_capture(root, manifest, tmp_path / "direct-gold", review=draft)


def test_original_seal_and_source_bindings_must_reproduce(capture, manifest, tmp_path):
    root, _, _ = capture
    report_path = root / "private/initial_dynamic_truth.json"
    original = read_json(report_path)
    report_path.write_bytes(encoded(original | {"dispatch_ready": True}))
    with pytest.raises(ValueError, match="checksum"):
        subject.audit_capture(root, manifest, tmp_path / "bad-hash")
    (root / "EVIDENCE_MANIFEST.json").unlink(); seal_directory(root)
    with pytest.raises(ValueError, match="not_reproducible"):
        subject.audit_capture(root, manifest, tmp_path / "resealed-forgery")


def test_source_output_and_store_cannot_overlap_or_overwrite(capture, manifest, tmp_path):
    root, _, _ = capture
    with pytest.raises(ValueError, match="new_separate_output"):
        subject.audit_capture(root, manifest, root / "derived")
    with pytest.raises(ValueError, match="store_must_be_separate"):
        subject.audit_capture(root, manifest, tmp_path / "outside", final_store=root / "store")
    output = tmp_path / "exists"; output.mkdir()
    with pytest.raises(ValueError, match="new_separate_output"):
        subject.audit_capture(root, manifest, output)


def test_manifest_case_change_is_rejected_before_output(capture, manifest, tmp_path):
    root, _, case = capture
    native_path = root / "private/native_case.json"
    native = read_json(native_path); native["id24_record"]["layout_id"] = 999
    native_path.write_bytes(encoded(native))
    (root / "EVIDENCE_MANIFEST.json").unlink(); seal_directory(root)
    with pytest.raises(ValueError, match="captured_case_changed"):
        subject.audit_capture(root, manifest, tmp_path / "case-changed")
