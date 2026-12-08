import copy
from pathlib import Path

import pytest

from agentbench.oracle import InitialTruthInvalid, SnapshotOracle
from agentbench.qualification import QualificationRequired, require_qualified
from agentbench.storage import fingerprint, read_json, write_new
from test_initial_eligibility import observation, review_for
from test_oracle import fixture, update_pack_header


def native_fixture(tmp_path):
    pack, snapshot = fixture(tmp_path)
    snapshot.provenance.update(simulator_initialized=True, mode="live_simulator")
    return pack, snapshot


def install_compiler(monkeypatch, *, pending=False, truth_unknown=False):
    from agentbench import initial_truth

    calls = []

    def compile_snapshot(
        snapshot, headers, public, assets, *, visual_review=None, fallback_items=None
    ):
        calls.append(
            dict(
                headers=copy.deepcopy(headers),
                review=copy.deepcopy(visual_review),
                fallback=copy.deepcopy(fallback_items),
            )
        )
        assert all(
            not set(row)
            & {
                "reference",
                "structured_reference",
                "required_object_labels",
                "exempt_object_labels",
                "eligibility",
                "annotation_evidence",
            }
            for row in headers
        )
        bindings = {
            "compiler_sha256": "new-current-compiler",
            "source_bindings": {"source_sha256": "actual-source"},
            "scene_facts_sha256": fingerprint(snapshot.private),
            "question_contract_sha256": fingerprint(headers),
        }
        questions = []
        items = []
        for header in headers:
            question = copy.deepcopy(public[header["instance_id"]])
            question.update(
                images=copy.deepcopy(snapshot.public["images"]),
                public_instruction_en=snapshot.public["instruction"],
            )
            question.pop("reference", None)
            item = copy.deepcopy(header)
            reference = {
                "current_center": snapshot.private["objects"]["block"]["pose"][:3],
                "current_instruction": snapshot.public["instruction"],
            }
            reviewed = (
                (visual_review or {})
                .get("questions", {})
                .get(header["question_id"], {})
            )
            status = "pending" if pending else "eligible"
            if any(o.get("value") is True for o in reviewed.get("observations", [])):
                status = "eligible"
            if reviewed.get("eligibility", {}).get("status") == "ineligible":
                status = "ineligible"
            item.update(
                reference=reference,
                structured_reference={"fresh_source_sha256": fingerprint(reference)},
                truth_status="unknown" if truth_unknown else "verified",
                eligibility={"status": status, "reason": "current capability"},
                requirements={"visible": [{"label": "block"}]},
                initial_truth_provenance={"generator": {"method": "native-facts"}},
            )
            items.append(item)
            questions.append(question)
        return (
            questions,
            items,
            dict(
                schema="agentbench.initial-dynamic-truth.v1",
                task_name=snapshot.task_name,
                layout_id=snapshot.layout_id,
                bindings=bindings,
                legacy_reference_used=False,
            ),
        )

    monkeypatch.setattr(initial_truth, "compile_initial_snapshot", compile_snapshot)
    return calls


def test_default_runtime_rejects_replay_no_silent_old_gold(tmp_path):
    pack, snapshot = fixture(tmp_path)
    with pytest.raises(InitialTruthInvalid, match="native reset evidence"):
        SnapshotOracle(pack).build(snapshot)
    assert SnapshotOracle(pack, truth_mode="legacy").build(snapshot)[1][0]["reference"][
        "objects"
    ][0]["center_m"] == pytest.approx([1.1, 2, 3])


def test_runtime_rebuilds_answer_and_proof_from_current_reset_not_legacy_gold(
    tmp_path, monkeypatch
):
    pack, snapshot = native_fixture(tmp_path)
    calls = install_compiler(monkeypatch)
    oracle = SnapshotOracle(pack)
    questions, items = oracle.build(snapshot)
    assert len(calls) == 1
    assert items[0]["reference"]["current_center"] == [1, 2, 3]
    assert items[0]["initial_truth_provenance"]["generator"]["method"] == "native-facts"
    assert items[0]["initial_truth_provenance"]["reference_sha256"] == fingerprint(
        items[0]["reference"]
    )
    assert "reference" not in questions[0] and "current_center" not in str(questions[0])
    snapshot.private["objects"]["block"]["pose"][:3] = [9, 8, 7]
    snapshot.public["instruction"] = "new actual task"
    _, changed = oracle.build(snapshot)
    assert changed[0]["reference"] == {
        "current_center": [9, 8, 7],
        "current_instruction": "new actual task",
    }
    assert changed[0]["structured_reference"] != items[0]["structured_reference"]
    assert (
        changed[0]["initial_truth_provenance"]["snapshot_sha256"]
        != items[0]["initial_truth_provenance"]["snapshot_sha256"]
    )


def test_runtime_data_pack_hash_still_checked_but_new_compiler_has_separate_pin(
    tmp_path, monkeypatch
):
    pack, snapshot = native_fixture(tmp_path)
    install_compiler(monkeypatch)
    update_pack_header(
        pack,
        implementation_files=[
            dict(path="src/agentbench/structured_reference.py", sha256="f" * 64)
        ],
    )
    assert SnapshotOracle(pack).build(snapshot)[1][0]["truth_status"] == "verified"
    with pytest.raises(ValueError, match="implementation changed"):
        SnapshotOracle(pack, truth_mode="legacy")
    (pack / "asset_geometry.json").write_text('{"assets":[]}')
    with pytest.raises(ValueError, match="pack changed"):
        SnapshotOracle(pack)


def test_runtime_review_never_replaces_fresh_reference_and_explicit_exclusion_wins(
    tmp_path, monkeypatch
):
    pack, snapshot = native_fixture(tmp_path)
    install_compiler(monkeypatch, pending=True)
    oracle = SnapshotOracle(pack)
    questions, items = oracle.build(snapshot)
    assert oracle.last_visual_review is None
    with pytest.raises(QualificationRequired):
        require_qualified(items)
    review = review_for(snapshot, items, oracle.last_report["bindings"])
    review["questions"]["center"] = {"observations": [observation(snapshot, True)]}
    new_questions, qualified = oracle.build(snapshot, qualification=review)
    assert (
        oracle.last_visual_review == review and oracle.last_visual_review is not review
    )
    assert (
        questions == new_questions
        and qualified[0]["eligibility"]["status"] == "eligible"
    )
    assert qualified[0]["reference"] == items[0]["reference"]
    review["questions"]["center"]["eligibility"] = dict(
        status="ineligible", reason="Independent exclusion"
    )
    assert (
        oracle.build(snapshot, qualification=review)[1][0]["eligibility"]["status"]
        == "ineligible"
    )
    review["questions"]["center"]["reference"] = {"fake": "replacement"}
    with pytest.raises(InitialTruthInvalid) as caught:
        oracle.build(snapshot, qualification=review)
    assert "cannot replace" in str(caught.value.__cause__)
    assert oracle.last_visual_review is None


def test_unknown_truth_cannot_be_released_by_eligible_stamp(tmp_path, monkeypatch):
    pack, snapshot = native_fixture(tmp_path)
    install_compiler(monkeypatch, truth_unknown=True)
    with pytest.raises(InitialTruthInvalid, match="verified structured truth"):
        SnapshotOracle(pack).build(snapshot)


def test_legacy_review_path_is_not_runtime_fallback(tmp_path, monkeypatch):
    pack, snapshot = native_fixture(tmp_path)
    install_compiler(monkeypatch, pending=True)
    write_new(
        tmp_path / "qual/t/1.json",
        dict(
            schema="agentbench.snapshot-qualification.v1",
            questions={
                "center": {
                    "reference": {"old": "gold"},
                    "eligibility": {"status": "eligible"},
                }
            },
        ),
    )
    oracle = SnapshotOracle(pack, tmp_path / "qual")
    _, items = oracle.build(snapshot)
    assert items[0]["eligibility"]["status"] == "pending"
    with pytest.raises(InitialTruthInvalid) as caught:
        oracle.build(snapshot, qualification=read_json(tmp_path / "qual/t/1.json"))
    assert "v3 is required" in str(caught.value.__cause__)


def test_only_actual_requested_scope_waits_and_wait_is_pre_answer(
    tmp_path, monkeypatch
):
    from agentbench import oracle as module

    pack, snapshot = native_fixture(tmp_path)
    source = read_json(pack / "grading_manifest.json")
    second = copy.deepcopy(source["items"][0])
    second.update(question_id="unrequested", instance_id="t/1/unrequested")
    source["items"].append(second)
    inputs = read_json(pack / "inputs.json")
    public = copy.deepcopy(inputs["items"][0])
    public.update(question_id="unrequested", instance_id="t/1/unrequested")
    inputs["items"].append(public)
    for name, value in [("grading_manifest.json", source), ("inputs.json", inputs)]:
        (pack / name).unlink()
        write_new(pack / name, value)
    update_pack_header(pack)
    calls = install_compiler(monkeypatch, pending=True)
    oracle = SnapshotOracle(
        pack, tmp_path / "qual", question_ids=["center"], qualification_wait_seconds=60
    )
    heartbeats = []
    oracle.heartbeat = lambda: heartbeats.append("metadata-only")
    monkeypatch.setattr(module.time, "monotonic", lambda: 31.0)

    def supply(_):
        request = read_json(tmp_path / "private/qualification_request.json")
        assert request["review_before_candidate_answers"] is True
        assert set(request["qualification"]["review_requests"]) == {"center"}
        review = review_for(
            snapshot, [{"question_id": "center"}], oracle.last_report["bindings"]
        )
        review["questions"]["center"] = {"observations": [observation(snapshot, True)]}
        write_new(Path(request["output_path"]), review)

    monkeypatch.setattr(module.time, "sleep", supply)
    questions, items = oracle.build(snapshot)
    assert [q["question_id"] for q in questions] == ["center"]
    assert items[0]["eligibility"]["status"] == "eligible" and heartbeats == [
        "metadata-only"
    ]
    assert all([i["question_id"] for i in c["headers"]] == ["center"] for c in calls)


def test_machine_qualified_question_does_not_wait(tmp_path, monkeypatch):
    from agentbench import oracle as module

    pack, snapshot = native_fixture(tmp_path)
    install_compiler(monkeypatch)
    monkeypatch.setattr(
        module.time, "sleep", lambda *_: pytest.fail("machine qualified item waited")
    )
    questions, items = SnapshotOracle(
        pack, tmp_path / "qual", qualification_wait_seconds=60
    ).build(snapshot)
    assert len(questions) == 1 and items[0]["eligibility"]["status"] == "eligible"
    assert not (tmp_path / "private/qualification_request.json").exists()


def test_pending_review_timeout_uses_global_qualification_gate_category(
    tmp_path, monkeypatch
):
    from agentbench import oracle as module

    pack, snapshot = native_fixture(tmp_path)
    install_compiler(monkeypatch, pending=True)
    times = iter([0.0, 61.0])
    monkeypatch.setattr(module.time, "monotonic", lambda: next(times))
    with pytest.raises(QualificationRequired) as caught:
        SnapshotOracle(pack, tmp_path / "qual", qualification_wait_seconds=60).build(
            snapshot
        )
    assert caught.value.category == "initial_qualification_required"
    request = read_json(tmp_path / "private/qualification_request.json")
    assert request["review_before_candidate_answers"] is True


def test_corrupt_runtime_review_uses_global_truth_failure_category(
    tmp_path, monkeypatch
):
    pack, snapshot = native_fixture(tmp_path)
    install_compiler(monkeypatch, pending=True)
    oracle = SnapshotOracle(pack)
    with pytest.raises(InitialTruthInvalid) as caught:
        oracle.build(snapshot, qualification={"schema": "unknown"})
    assert caught.value.category == "initial_truth_invalid"


def test_unreadable_stored_review_stops_with_truth_failure_category(
    tmp_path, monkeypatch
):
    pack, snapshot = native_fixture(tmp_path)
    install_compiler(monkeypatch, pending=True)
    oracle = SnapshotOracle(pack, tmp_path / "qual")
    path = oracle.qualification_path(snapshot)
    path.parent.mkdir(parents=True)
    path.write_text("{broken JSON")
    with pytest.raises(InitialTruthInvalid) as caught:
        oracle.build(snapshot)
    assert caught.value.category == "initial_truth_invalid"
    assert oracle.last_visual_review is None


def test_corrupt_native_source_compiler_exception_has_global_no_api_category(
    tmp_path, monkeypatch
):
    from agentbench import initial_truth

    pack, snapshot = native_fixture(tmp_path)

    def corrupt(*args, **kwargs):
        raise KeyError("required source receipt")

    monkeypatch.setattr(initial_truth, "compile_initial_snapshot", corrupt)
    with pytest.raises(InitialTruthInvalid) as caught:
        SnapshotOracle(pack).build(snapshot)
    assert caught.value.category == "initial_truth_invalid"


def test_qualification_path_recompiles_for_different_reset(tmp_path, monkeypatch):
    pack, snapshot = native_fixture(tmp_path)
    calls = install_compiler(monkeypatch)
    oracle = SnapshotOracle(pack, tmp_path / "qual")
    first = oracle.qualification_path(snapshot)
    snapshot.private["objects"]["block"]["pose"][0] = 12
    second = oracle.qualification_path(snapshot)
    assert first != second and len(calls) == 2


def test_runtime_review_template_uses_new_dependencies_not_legacy_manifest(
    tmp_path, monkeypatch
):
    pack, snapshot = native_fixture(tmp_path)
    install_compiler(monkeypatch, pending=True)
    oracle = SnapshotOracle(pack)
    template = oracle.qualification_template(snapshot, oracle.manifest["items"])
    assert template["review_requests"] == {"center": {"visible": [{"label": "block"}]}}
    assert "center_m" not in str(template)
