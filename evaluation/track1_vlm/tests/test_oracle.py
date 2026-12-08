import copy
import pytest
from agentbench.contracts import InitialSnapshot
from agentbench.oracle import SnapshotOracle
from agentbench.storage import file_sha, fingerprint, write_new


def fixture(tmp_path, *, instruction=False):
    sha = "a" * 64
    item = dict(
        instance_id="t/1/center",
        task_name="t",
        layout_id=1,
        question_id="center",
        dimension="A",
        input_kind="images_and_public_calibration",
        question_en="Where is the block center?",
        aggregation_group="A2",
        scoring_type="point3d_2cm",
        eligibility={"status": "eligible", "reason": ""},
        reference={
            "objects": [{"id": "block", "aliases": ["block"], "center_m": [0, 0, 0]}],
            "exempt_objects": [],
            "frame": "environment_origin",
            "tolerance_m": 0.02,
        },
        annotation_evidence={
            "layout_sha256": "layout",
            "view_sha256": {"cam_head": sha},
        },
    )
    public = {
        k: item[k]
        for k in [
            "instance_id",
            "task_name",
            "layout_id",
            "question_id",
            "dimension",
            "input_kind",
            "question_en",
        ]
    }
    public.update(images=[], public_measurements={})
    if instruction:
        public["public_instruction_en"] = "place block"
    asset = dict(
        kind="Rigid",
        category="tile",
        category_idx=0,
        status="verified_composed_mesh_bounds",
        local_bbox_min=[0, -0.1, -0.1],
        local_bbox_max=[0.2, 0.1, 0.1],
    )
    pack = tmp_path / "pack"
    pack.mkdir()
    for name, data in [
        ("grading_manifest.json", {"items": [item]}),
        ("inputs.json", {"items": [public]}),
        ("asset_geometry.json", {"assets": [asset]}),
    ]:
        write_new(pack / name, data)
    write_new(
        pack / "pack.json",
        dict(files=[dict(path=p.name, sha256=file_sha(p)) for p in pack.iterdir()]),
    )
    layout = {
        "Rigid": {
            "tile": [
                dict(
                    label="block",
                    category="tile",
                    category_idx=0,
                    scale=[1, 1, 1],
                    default_pos=[0, 0, 0],
                    default_ori=[1, 0, 0, 0],
                )
            ]
        }
    }
    snapshot = InitialSnapshot(
        "e",
        "t",
        1,
        tmp_path / "public",
        dict(
            instruction="place block",
            images=[dict(view="cam_head", path="x.png", sha256=sha)],
            measurements={"coordinate_frame": "environment_origin"},
        ),
        dict(
            layout=layout,
            objects={"block": dict(exists=True, pose=[1, 2, 3, 1, 0, 0, 0])},
        ),
        dict(layout_sha256="layout"),
    )
    return pack, snapshot


def test_runtime_center_replaces_old_reference_and_truth_is_not_public(tmp_path):
    pack, snapshot = fixture(tmp_path)
    questions, items = SnapshotOracle(pack, truth_mode="legacy").build(snapshot)
    assert items[0]["reference"]["objects"][0]["center_m"] == pytest.approx([1.1, 2, 3])
    assert "reference" not in questions[0]
    assert "block" not in str(questions[0]["public_measurements"])
    assert items[0]["eligibility"]["status"] == "eligible"


def test_changed_image_cannot_inherit_old_occlusion_qualification(tmp_path):
    pack, snapshot = fixture(tmp_path)
    snapshot.public["images"][0]["sha256"] = "b" * 64
    _, items = SnapshotOracle(pack, truth_mode="legacy").build(snapshot)
    assert items[0]["eligibility"]["status"] == "pending"


def test_qualification_bound_to_another_snapshot_is_rejected(tmp_path):
    pack, snapshot = fixture(tmp_path)
    qualification = tmp_path / "qualification"
    write_new(
        qualification / "t/1.json",
        dict(
            schema="agentbench.snapshot-qualification.v1",
            snapshot_sha256="wrong",
            questions={},
        ),
    )
    with pytest.raises(ValueError, match="another initial snapshot"):
        SnapshotOracle(pack, qualification, truth_mode="legacy").build(snapshot)


def test_post_run_qualification_updates_eligibility_but_recomputes_coordinates(
    tmp_path,
):
    pack, snapshot = fixture(tmp_path)
    snapshot.public["images"][0]["sha256"] = "b" * 64
    oracle = SnapshotOracle(pack, truth_mode="legacy")
    questions, items = oracle.build(snapshot)
    qualification = dict(
        schema="agentbench.snapshot-qualification.v1",
        snapshot_sha256=fingerprint(
            dict(
                public=snapshot.public,
                private=snapshot.private,
                provenance=snapshot.provenance,
            )
        ),
        questions={
            "center": dict(
                eligibility={"status": "eligible", "reason": "actual RGB reviewed"},
                reference=copy.deepcopy(items[0]["reference"]),
            )
        },
    )
    qualification["questions"]["center"]["reference"]["objects"][0]["center_m"] = [
        99,
        99,
        99,
    ]
    original_private = copy.deepcopy(snapshot.private)
    new_questions, qualified = oracle.build(snapshot, qualification=qualification)
    assert new_questions == questions
    assert qualified[0]["eligibility"]["status"] == "eligible"
    assert qualified[0]["reference"]["objects"][0]["center_m"] == pytest.approx(
        [1.1, 2, 3]
    )
    assert snapshot.private == original_private


def test_changed_instruction_is_preserved_and_semantic_grading_is_pending(tmp_path):
    pack, snapshot = fixture(tmp_path, instruction=True)
    snapshot.public["instruction"] = "throw block"
    questions, items = SnapshotOracle(pack, truth_mode="legacy").build(snapshot)
    assert questions[0]["public_instruction_en"] == "throw block"
    assert items[0]["eligibility"]["status"] == "pending"
    assert items[0]["annotation_evidence"]["approved_instruction_matches"] is False


def test_smoke_question_selection_keeps_approved_contract_and_rejects_unknown(tmp_path):
    pack, snapshot = fixture(tmp_path)
    approved = SnapshotOracle(pack, truth_mode="legacy").build(snapshot)
    assert (
        SnapshotOracle(pack, question_ids=["center"], truth_mode="legacy").build(
            snapshot
        )
        == approved
    )
    with pytest.raises(ValueError, match="absent"):
        SnapshotOracle(pack, question_ids=["unknown"], truth_mode="legacy").build(
            snapshot
        )


def test_structured_public_fields_preserved_and_current_xyz_recompiled(
    tmp_path, monkeypatch
):
    from agentbench.storage import read_json
    from agentbench.structured_reference import POINT_KINDS

    monkeypatch.setitem(POINT_KINDS, "t", "block")

    pack, snapshot = fixture(tmp_path)
    public = read_json(pack / "inputs.json")
    public["items"][0].update(
        answer_protocol_version="agentbench.structured-vqa.v1",
        answer_schema_id="objects.v1",
        answer_schema={"type": "object"},
        response_contract={"version": "agentbench.structured-vqa.v1"},
    )
    source = read_json(pack / "grading_manifest.json")
    source["items"][0]["structured_reference"] = {
        "source_reference_sha256": "old-canonical-answer"
    }
    for name, value in (("inputs.json", public), ("grading_manifest.json", source)):
        (pack / name).unlink()
        write_new(pack / name, value)
    pack_manifest = read_json(pack / "pack.json")
    for entry in pack_manifest["files"]:
        entry["sha256"] = file_sha(pack / entry["path"])
    (pack / "pack.json").unlink()
    write_new(pack / "pack.json", pack_manifest)
    questions, items = SnapshotOracle(pack, truth_mode="legacy").build(snapshot)
    assert questions[0]["answer_schema_id"] == "objects.v1"
    assert questions[0]["response_contract"] == public["items"][0]["response_contract"]
    assert "structured_reference" not in questions[0]
    assert items[0]["reference"]["objects"][0]["center_m"] == pytest.approx([1.1, 2, 3])
    assert items[0]["structured_reference"]["source_reference_sha256"] == fingerprint(
        items[0]["reference"]
    )


def update_pack_header(pack, **fields):
    from agentbench.storage import read_json

    data = read_json(pack / "pack.json")
    data.update(fields)
    for entry in data["files"]:
        entry["sha256"] = file_sha(pack / entry["path"])
    (pack / "pack.json").unlink()
    write_new(pack / "pack.json", data)


def test_pack_implementation_bytes_are_checked_before_compilation(
    tmp_path, monkeypatch
):
    from agentbench import oracle

    pack, _ = fixture(tmp_path)
    implementation = tmp_path / "implementation"
    source = implementation / "src/agentbench/structured_reference.py"
    source.parent.mkdir(parents=True)
    source.write_text("verified compiler bytes")
    monkeypatch.setattr(oracle, "project_root", lambda: implementation)
    update_pack_header(
        pack,
        implementation_files=[
            dict(path="src/agentbench/structured_reference.py", sha256=file_sha(source))
        ],
    )
    SnapshotOracle(pack, truth_mode="legacy")
    source.write_text("changed compiler bytes")
    with pytest.raises(ValueError, match="implementation changed"):
        SnapshotOracle(pack, truth_mode="legacy")


@pytest.mark.parametrize(
    "path",
    ["/absolute.py", "../outside.py", "src/agentbench/oracle.py", "scripts/other.py"],
)
def test_pack_implementation_scope_rejects_absolute_escape_and_unrelated_paths(
    tmp_path, path
):
    pack, _ = fixture(tmp_path)
    update_pack_header(pack, implementation_files=[dict(path=path, sha256="a" * 64)])
    with pytest.raises(ValueError, match="approved scope"):
        SnapshotOracle(pack, truth_mode="legacy")


def test_pack_implementation_symlinks_cannot_bypass_ownership(tmp_path, monkeypatch):
    from agentbench import oracle

    pack, _ = fixture(tmp_path)
    implementation = tmp_path / "implementation"
    source = implementation / "src/agentbench/structured_reference.py"
    source.parent.mkdir(parents=True)
    target = tmp_path / "outside.py"
    target.write_text("same bytes")
    source.symlink_to(target)
    monkeypatch.setattr(oracle, "project_root", lambda: implementation)
    update_pack_header(
        pack,
        implementation_files=[
            dict(path="src/agentbench/structured_reference.py", sha256=file_sha(source))
        ],
    )
    with pytest.raises(ValueError, match="symlinks"):
        SnapshotOracle(pack, truth_mode="legacy")


def test_public_protocol_header_must_match_pack_and_legacy_remains_valid(tmp_path):
    from agentbench.storage import read_json

    pack, _ = fixture(tmp_path)
    SnapshotOracle(
        pack, truth_mode="legacy"
    )  # Header-free historic pack remains supported.
    update_pack_header(
        pack,
        answer_protocol_version="agentbench.structured-vqa.v1",
        answer_protocol_sha256="f" * 64,
    )
    with pytest.raises(ValueError, match="protocol differs"):
        SnapshotOracle(pack, truth_mode="legacy")
    public = read_json(pack / "inputs.json")
    public["items"][0].update(
        answer_protocol_version="agentbench.structured-vqa.v1",
        answer_protocol_sha256="f" * 64,
    )
    (pack / "inputs.json").unlink()
    write_new(pack / "inputs.json", public)
    update_pack_header(pack)
    SnapshotOracle(pack, truth_mode="legacy")


def approve_review(template, snapshot):
    qualification = copy.deepcopy(template)
    qualification["reviewer"] = dict(
        identity="test independent data reviewer",
        method="human_review",
        reviewed_utc="2026-10-13T08:00:00+00:00",
        evidence=[
            dict(view=row["view"], sha256=row["sha256"])
            for row in snapshot.public["images"]
        ],
    )
    for question in qualification["questions"].values():
        question["eligibility"] = dict(
            status="eligible", reason="Current RGB and instruction reviewed"
        )
        question["reference_provenance"] = dict(
            method="manual_rgb_review",
            description="Test-fixture visual data preparation",
        )
    return qualification


@pytest.mark.parametrize("has_instruction", [False, True])
def test_exact_reviewed_initial_input_never_waits_for_a_new_qualification(
    tmp_path, monkeypatch, has_instruction
):
    from agentbench import oracle

    pack, snapshot = fixture(tmp_path, instruction=has_instruction)
    reviewed = SnapshotOracle(
        pack,
        tmp_path / "qualification",
        qualification_wait_seconds=7200,
        truth_mode="legacy",
    )

    def no_wait(*args):
        pytest.fail("Already-reviewed RGB/instruction entered a qualification wait")

    monkeypatch.setattr(oracle.time, "monotonic", no_wait)
    monkeypatch.setattr(oracle.time, "sleep", no_wait)
    _, items = reviewed.build(snapshot)
    assert items[0]["eligibility"]["status"] == "eligible"
    assert not (tmp_path / "private/qualification_request.json").exists()


def test_existing_explicit_review_is_read_even_for_exact_rgb_without_wait(
    tmp_path, monkeypatch
):
    from agentbench import oracle
    from agentbench.qualification import QualificationStore

    pack, snapshot = fixture(tmp_path, instruction=True)
    reviewed = SnapshotOracle(
        pack,
        tmp_path / "qualification",
        qualification_wait_seconds=7200,
        truth_mode="legacy",
    )
    _, original = SnapshotOracle(pack, truth_mode="legacy").build(snapshot)
    qualification = approve_review(
        reviewed.qualification_template(snapshot, original), snapshot
    )
    qualification["questions"]["center"]["eligibility"] = dict(
        status="ineligible", reason="Explicit reviewed exclusion"
    )
    QualificationStore(tmp_path / "qualification").save_reviewed(
        qualification, snapshot, original, **reviewed._pins(snapshot)
    )
    monkeypatch.setattr(
        oracle.time,
        "sleep",
        lambda *_: pytest.fail("Explicit existing review entered wait"),
    )
    _, items = reviewed.build(snapshot)
    assert items[0]["eligibility"]["status"] == "ineligible"
    assert items[0]["annotation_evidence"]["qualification_supplied"] is True


@pytest.mark.parametrize("change", ["rgb", "instruction"])
def test_changed_input_waits_with_request_and_metadata_heartbeat_before_approval(
    tmp_path, monkeypatch, change
):
    from agentbench import oracle
    from agentbench.storage import read_json

    pack, snapshot = fixture(tmp_path, instruction=True)
    if change == "rgb":
        snapshot.public["images"][0]["sha256"] = "b" * 64
    else:
        snapshot.public["instruction"] = "new task instruction"
    _, pending = SnapshotOracle(pack, truth_mode="legacy").build(snapshot)
    assert pending[0]["eligibility"]["status"] == "pending"
    reviewed = SnapshotOracle(
        pack,
        tmp_path / "qualification",
        qualification_wait_seconds=7200,
        truth_mode="legacy",
    )
    heartbeats, sleeps = [], []
    reviewed.heartbeat = lambda: heartbeats.append("metadata only")
    monkeypatch.setattr(oracle.time, "monotonic", lambda: 31.0)

    def supply_review_after_request(duration):
        sleeps.append(duration)
        request = read_json(tmp_path / "private/qualification_request.json")
        assert request["review_before_candidate_answers"] is True
        assert (
            request["qualification"]["questions"]["center"]["eligibility"]["status"]
            == "pending"
        )
        write_new(
            Path(request["output_path"]),
            approve_review(request["qualification"], snapshot),
        )

    from pathlib import Path

    monkeypatch.setattr(oracle.time, "sleep", supply_review_after_request)
    _, items = reviewed.build(snapshot)
    assert heartbeats == ["metadata only"] and sleeps == [0.25]
    assert items[0]["eligibility"]["status"] == "eligible"


def test_changed_instruction_without_qualification_still_blocks_formal_gate(tmp_path):
    from agentbench.qualification import QualificationRequired, require_qualified

    pack, snapshot = fixture(tmp_path, instruction=True)
    snapshot.public["instruction"] = "different task instruction"
    _, items = SnapshotOracle(pack, truth_mode="legacy").build(snapshot)
    with pytest.raises(QualificationRequired):
        require_qualified(items)
