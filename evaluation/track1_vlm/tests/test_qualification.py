import copy
from dataclasses import replace

import pytest

from agentbench.oracle import SnapshotOracle
from agentbench.qualification import (
    QualificationRequired,
    QualificationStore,
    fullsnapshot_binding,
    qualification_content_binding,
    require_qualified,
    validate_qualification,
)
from test_oracle import fixture


def reviewed(tmp_path):
    pack, snapshot = fixture(tmp_path, instruction=True)
    snapshot.public["images"][0]["sha256"] = "b" * 64
    oracle = SnapshotOracle(pack, truth_mode="legacy")
    _, pending = oracle.build(snapshot)
    qualification = oracle.qualification_template(snapshot, pending)
    qualification["reviewer"] = dict(
        identity="test-reviewer",
        reviewed_utc="2026-10-13T08:00:00+00:00",
        method="human_review",
        evidence=[
            dict(view=row["view"], sha256=row["sha256"])
            for row in snapshot.public["images"]
        ],
    )
    for annotation in qualification["questions"].values():
        annotation["eligibility"] = dict(
            status="eligible", reason="Actual image reviewed"
        )
        annotation["reference_provenance"] = dict(
            method="manual_rgb_review",
            description="Reviewed identity and visibility in all supplied views",
        )
    return oracle, snapshot, pending, qualification


def test_preparation_template_does_not_approve_pending_or_omit_reviewer(tmp_path):
    oracle, snapshot, items, qualification = reviewed(tmp_path)
    template = oracle.qualification_template(snapshot, items)
    with pytest.raises(ValueError, match="reviewer provenance"):
        oracle.build(snapshot, qualification=template)
    template["reviewer"] = qualification["reviewer"]
    with pytest.raises(QualificationRequired, match="still pending"):
        oracle.build(snapshot, qualification=template)
    with pytest.raises(QualificationRequired):
        require_qualified(items)
    require_qualified([dict(eligibility={"status": "ineligible"})])


def test_exact_content_reuses_review_across_episode_path_and_current_xyz(tmp_path):
    oracle, snapshot, _, qualification = reviewed(tmp_path)
    qualification["questions"]["center"]["reference"]["objects"][0]["center_m"] = [
        99,
        99,
        99,
    ]
    public, private = copy.deepcopy(snapshot.public), copy.deepcopy(snapshot.private)
    public["images"][0]["path"] = "different/output/images/head.png"
    private["objects"]["block"]["pose"][:3] = [4, 5, 6]
    new_snapshot = replace(
        snapshot,
        episode_id="different-episode",
        public_root=tmp_path / "other-run",
        public=public,
        private=private,
    )
    pins = oracle._pins(snapshot)
    assert qualification_content_binding(
        snapshot, **pins
    ) == qualification_content_binding(new_snapshot, **pins)
    assert fullsnapshot_binding(snapshot) != fullsnapshot_binding(new_snapshot)
    public_questions, items = oracle.build(new_snapshot, qualification=qualification)
    require_qualified(items)
    assert items[0]["reference"]["objects"][0]["center_m"] == pytest.approx([4.1, 5, 6])
    assert "reference" not in public_questions[0]
    assert "structured_reference" not in public_questions[0]
    assert items[0]["runtime_snapshot_sha256"] == fullsnapshot_binding(new_snapshot)


@pytest.mark.parametrize("change", ["rgb", "instruction", "calibration"])
def test_changed_public_review_input_rejects_reuse(tmp_path, change):
    oracle, snapshot, _, qualification = reviewed(tmp_path)
    if change == "rgb":
        snapshot.public["images"][0]["sha256"] = "c" * 64
    elif change == "instruction":
        snapshot.public["instruction"] = "different instruction"
    else:
        snapshot.public["measurements"]["camera_intrinsics"] = [99]
    with pytest.raises(ValueError, match="another reviewed content"):
        oracle.build(snapshot, qualification=qualification)


@pytest.mark.parametrize(
    "pin",
    ["reference_pack_sha256", "question_contract_sha256", "asset_geometry_sha256"],
)
def test_changed_protocol_assets_or_pack_rejects_reuse(tmp_path, pin):
    oracle, snapshot, items, qualification = reviewed(tmp_path)
    pins = oracle._pins(snapshot)
    pins[pin] = "d" * 64
    with pytest.raises(ValueError, match="another reviewed content"):
        validate_qualification(qualification, snapshot, items, **pins)


def test_reference_coverage_required_exempt_and_sources_are_checked(tmp_path):
    oracle, snapshot, _, qualification = reviewed(tmp_path)
    partial = copy.deepcopy(qualification)
    partial["questions"]["center"]["reference"] = {"objects": []}
    with pytest.raises(ValueError, match="reference is incomplete"):
        oracle.build(snapshot, qualification=partial)
    conflict = copy.deepcopy(qualification)
    conflict["questions"]["center"]["exempt_object_labels"] = ["block"]
    with pytest.raises(ValueError, match="labels overlap"):
        oracle.build(snapshot, qualification=conflict)
    unknown = copy.deepcopy(qualification)
    unknown["questions"]["center"]["required_object_labels"] = ["invisible_unknown"]
    with pytest.raises(ValueError, match="unknown"):
        oracle.build(snapshot, qualification=unknown)
    missing = copy.deepcopy(qualification)
    missing["questions"]["center"].pop("reference_provenance")
    with pytest.raises(ValueError, match="reference provenance"):
        oracle.build(snapshot, qualification=missing)
    scope = copy.deepcopy(qualification)
    scope["questions"]["center"]["reference"]["objects"] = []
    with pytest.raises(ValueError, match="disagrees"):
        oracle.build(snapshot, qualification=scope)
    rule = copy.deepcopy(qualification)
    rule["questions"]["center"]["reference"]["tolerance_m"] = 1.0
    with pytest.raises(ValueError, match="scoring rules"):
        oracle.build(snapshot, qualification=rule)


def test_missing_question_scope_or_review_image_is_rejected(tmp_path):
    oracle, snapshot, _, qualification = reviewed(tmp_path)
    qualification["source"]["question_ids"] = []
    with pytest.raises(ValueError, match="question scope differs"):
        oracle.build(snapshot, qualification=qualification)
    qualification["source"]["question_ids"] = ["center"]
    qualification["reviewer"]["evidence"] = []
    with pytest.raises(ValueError, match="actual images"):
        oracle.build(snapshot, qualification=qualification)


def test_store_is_content_addressed_immutable_and_never_approves_template(tmp_path):
    oracle, snapshot, items, qualification = reviewed(tmp_path)
    store = QualificationStore(tmp_path / "store")
    pins = oracle._pins(snapshot)
    digest = qualification["content_sha256"]
    assert store.load_exact(snapshot.task_name, snapshot.layout_id, digest) is None
    path = store.save_reviewed(qualification, snapshot, items, **pins)
    assert (
        store.load_exact(snapshot.task_name, snapshot.layout_id, digest)
        == qualification
    )
    assert path == store.path("t", 1, digest)
    with pytest.raises(FileExistsError):
        store.save_reviewed(qualification, snapshot, items, **pins)
    with pytest.raises(ValueError, match="reviewer provenance"):
        store.save_reviewed(
            oracle.qualification_template(snapshot, items), snapshot, items, **pins
        )
    questions, scored_items = SnapshotOracle(
        oracle.root, tmp_path / "store", truth_mode="legacy"
    ).build(snapshot)
    require_qualified(scored_items)
    assert len(questions) == 1


def test_legacy_pending_file_is_not_approval(tmp_path):
    oracle, snapshot, items, _ = reviewed(tmp_path)
    from agentbench.qualification import legacy_snapshot_binding

    old = dict(
        schema="agentbench.snapshot-qualification.v1",
        snapshot_sha256=legacy_snapshot_binding(snapshot),
        questions={
            "center": dict(
                eligibility={"status": "pending", "reason": "not reviewed"},
                reference=items[0]["reference"],
            )
        },
    )
    with pytest.raises(QualificationRequired):
        oracle.build(snapshot, qualification=old)


def assistant_reviewed(tmp_path):
    oracle, snapshot, _, _ = reviewed(tmp_path)
    snapshot.public["images"].extend(
        [
            dict(view="cam_left_wrist", path="left.png", sha256="c" * 64),
            dict(view="cam_right_wrist", path="right.png", sha256="d" * 64),
        ]
    )
    _, items = oracle.build(snapshot)
    qualification = oracle.qualification_template(snapshot, items)
    qualification["reviewer"] = dict(
        identity="Independent Codex visual data-preparation reviewer",
        method="assistant_visual_review",
        model_identity="Codex GPT family; exact deployment identifier not exposed",
        source="Independent initial RGB data preparation before candidate inference",
        independent_of_candidate=True,
        reviewed_utc="2026-10-13T08:00:00+00:00",
        evidence=[
            dict(view=row["view"], sha256=row["sha256"])
            for row in snapshot.public["images"]
        ],
    )
    for annotation in qualification["questions"].values():
        annotation["eligibility"] = dict(
            status="eligible", reason="All supplied initial views reviewed"
        )
        annotation["reference_provenance"] = dict(
            method="manual_rgb_review",
            description="Independent assistant data-preparation review; no candidate answer used",
        )
    return oracle, snapshot, qualification


def test_assistant_visual_preparation_has_explicit_provenance_not_judge(tmp_path):
    oracle, snapshot, qualification = assistant_reviewed(tmp_path)
    questions, items = oracle.build(snapshot, qualification=qualification)
    require_qualified(items)
    source = items[0]["annotation_evidence"]["qualification_source"]
    assert source["method"] == "assistant_visual_review"
    assert source["model_identity"] == qualification["reviewer"]["model_identity"]
    assert source["role"] == "initial_visibility_and_semantic_data_preparation"
    assert "qualification_source" not in questions[0]


@pytest.mark.parametrize(
    "change", ["model_identity", "source", "independence", "evidence"]
)
def test_assistant_review_without_identity_source_independence_or_full_images_is_rejected(
    tmp_path, change
):
    oracle, snapshot, qualification = assistant_reviewed(tmp_path)
    if change in ("model_identity", "source"):
        qualification["reviewer"].pop(change)
    elif change == "independence":
        qualification["reviewer"]["independent_of_candidate"] = False
    else:
        qualification["reviewer"]["evidence"].pop()
    with pytest.raises(ValueError):
        oracle.build(snapshot, qualification=qualification)
