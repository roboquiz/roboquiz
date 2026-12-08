"""Verified transport boundary is mocked; every test makes zero model calls."""

import copy
import csv
import json
import shutil

import pytest
import test_native16_pipeline as fixture_module

from agentbench.native16 import Native16Invalid
from agentbench.native16 import live_scoring as subject
from agentbench.native16.pipeline import build_run, score_bundle
from agentbench.native16.protocol import load_catalogue, task_spec
from agentbench.storage import (
    file_sha,
    fingerprint,
    read_json,
    seal_directory,
    write_new,
)

source = fixture_module.source


@pytest.fixture
def captured(source, tmp_path, monkeypatch, request):
    from agentbench.native16 import archive

    inspect = archive.inspect_episode
    catalogue = load_catalogue()
    complete_coverage = getattr(request, "param", {}).get("complete_coverage", False)
    arrange = task_spec(catalogue, "arrange_largest_number")
    template = inspect(None, arrange, arrange["layouts"][0])["checkpoints"][0]
    selected_cases = {
        (name, layout["layout_id"])
        for name in ("arrange_largest_number", "classify_objects_by_language")
        for layout in task_spec(catalogue, name)["layouts"][:4]
    }

    def eight_questions(path, task, layout):
        result = copy.deepcopy(inspect(path, task, layout))
        result.update(diagnostic_only=False, events=[], checkpoints=[])
        case = (task["task"], layout["layout_id"])
        if case in selected_cases:
            stages = layout["public_stage_ids"][:2]
            result["events"] = [{"stage_id": stage} for stage in stages]
            result["checkpoints"] = [
                {
                    **template,
                    "event_stage_ids": stages,
                    "completed_stage_ids": stages,
                    "native_event_ids": [f"{case}/{index}" for index in range(2)],
                }
            ]
        elif case == ("pack_objects_into_box", 100000) and not complete_coverage:
            stage = layout["public_stage_ids"][0]
            result["events"] = [{"stage_id": stage}]
            result["checkpoints"] = [
                {
                    **template,
                    "eligible": False,
                    "event_stage_ids": [stage],
                    "completed_stage_ids": [stage],
                    "native_event_ids": ["blocked-release"],
                    "reasons": ["release_unknown"],
                }
            ]
        return result

    monkeypatch.setattr(archive, "inspect_episode", eight_questions)
    for path in source.glob("episodes/*/*/attempt_01/result.json"):
        result = read_json(path)
        result["diagnostic_only"] = False
        path.write_text(json.dumps(result))
    # Five two-slot cases model missing source coverage without shrinking K.
    if not complete_coverage:
        shutil.rmtree(source / "episodes/fold_clothes")
    bundle = tmp_path / "bundle"
    build_run(source, bundle)
    frozen = read_json(bundle / "bundle.json")
    campaign = tmp_path / "campaign"
    write_new(campaign / "campaign.json", {"frozen_plan": "eight eligible questions"})
    records = []
    for question in frozen["questions"]:
        if not question["eligible"]:
            continue
        compiled = read_json(bundle / question["compilation_path"])
        answer = json.dumps(
            {
                "completed_subtasks": compiled["reference"]["completed_subtasks"],
                "next_action": compiled["reference"]["legal_next_actions"][0],
            }
        )
        records.append(
            {
                "question_id": question["question_id"],
                "request_sha256": question["request_sha256"],
                "answer_text": answer,
                "response_status": "normal",
                "response_violation": None,
                "response_evidence_sha256": fingerprint(
                    {"question": question["question_id"], "answer": answer}
                ),
            }
        )
    state = {"records": records, "capture_hash": "c" * 64, "extra_dispatches": 0}

    def verified(bundle_path, campaign_path):
        assert str(bundle_path) == str(bundle)
        assert str(campaign_path) == str(campaign)
        return {
            "records": copy.deepcopy(state["records"]),
            "metadata": {
                "bundle_sha256": file_sha(bundle / "bundle.json"),
                "model_id": frozen["model_id"],
                "capture_implementation_sha256": state["capture_hash"],
                "campaign_sha256": fingerprint(state["records"]),
                "campaign_plan_sha256": file_sha(campaign / "campaign.json"),
                "campaign_path": str(campaign),
                "diagnostic_only": False,
                "qa_dispatch_count": len(state["records"]) + state["extra_dispatches"],
                "status": "complete",
            },
        }

    monkeypatch.setattr(subject, "_verify_campaign", verified)
    return {"bundle": bundle, "campaign": campaign, "state": state, "frozen": frozen}


def score(captured, tmp_path, name="scores"):
    root = tmp_path / name
    summary = subject.score_campaign(captured["bundle"], captured["campaign"], root)
    return root, summary


def reseal(root):
    (root / "EVIDENCE_MANIFEST.json").unlink()
    seal_directory(root)


def test_eight_verified_question_results_keep_237_slots_and_no_partial_rank(
    captured, tmp_path
):
    root, summary = score(captured, tmp_path)
    assert summary["status"] == "incomplete"
    assert summary["metrics"] == {"C2_score": None, "C3_score": None}
    assert (
        summary["verified_scored_questions"]
        == summary["official_scored_questions"]
        == 8
    )
    assert summary["qa_dispatch_count"] == 8
    assert summary["scoring_model_calls"] == 0
    assert summary["coverage"]["planned_slots"] == 237
    assert summary["coverage"]["scored_slots"] == 16  # two events share each answer
    assert summary["coverage"]["status_counts"]["missing_episode"] == 10
    assert summary["coverage"]["status_counts"]["reached_reference_blocked"] == 1
    assert summary["question_conditional"]["question_count"] == 8
    assert summary["question_conditional"]["metrics"] == {"C2_score": 1, "C3_score": 1}
    assert not summary["leaderboard_eligible"]
    grades = read_json(root / "answers-scored.json")["records"]
    assert len(grades) == 8 and all(
        row["source_verified"] and row["official_question_result"] for row in grades
    )
    report = subject.write_verified_leaderboard([root], tmp_path / "report")
    row = report["rows"][0]
    assert row["C2"] is row["C3"] is row["C2_rank"] is row["C3_rank"] is None
    assert row["conditional_C2"] == row["conditional_C3"] == 1
    assert row["conditional_question_count"] == 8
    assert row["verified_scored_questions"] == 8 and row["planned_slots"] == 237
    with (tmp_path / "report/leaderboard.csv").open() as stream:
        csv_row = next(csv.DictReader(stream))
    assert csv_row["C2"] == csv_row["C2_rank"] == ""
    assert csv_row["conditional_question_count"] == "8"


@pytest.mark.parametrize("captured", [{"complete_coverage": True}], indirect=True)
def test_only_complete_verified_nondiagnostic_scores_obtain_a_rank(captured, tmp_path):
    root, summary = score(captured, tmp_path)
    assert summary["status"] == "complete"
    assert summary["answer_provenance_verified"] is True
    assert summary["verified_scored_questions"] == 8
    assert summary["leaderboard_eligible"] is True
    assert summary["metrics"]["C2_score"] < 1  # unreached fixed slots still count zero
    report = subject.write_verified_leaderboard([root], tmp_path / "report")
    row = report["rows"][0]
    assert row["C2_rank"] == row["C3_rank"] == 1
    assert row["conditional_C2"] == row["conditional_C3"] == 1
    assert row["C2"] == summary["metrics"]["C2_score"]
    assert row["C2"] != row["conditional_C2"]


def test_tool_call_violation_zeroes_joint_score_and_retains_original_answer(
    captured, tmp_path
):
    first = captured["state"]["records"][0]
    original = first["answer_text"]
    first["response_violation"] = "tools_returned_while_disabled"
    root, summary = score(captured, tmp_path)
    grade = read_json(root / "answers-scored.json")["records"][0]
    assert grade["answer_text"] == original
    assert grade["source_verified"] is True
    assert grade["C2_score"] == grade["C3_score"] == grade["JointAccuracy"] == 0
    assert grade["parse_error"] == "response_protocol_violation"
    assert grade["response_violation"] == "tools_returned_while_disabled"
    assert summary["verified_scored_questions"] == 8


@pytest.mark.parametrize("text", [None, "", "not json", "```json\n{}\n```"])
def test_bad_first_answer_is_a_verified_zero_and_is_never_replaced(
    captured, tmp_path, text
):
    captured["state"]["records"][0]["answer_text"] = text
    root, summary = score(captured, tmp_path)
    grades = read_json(root / "answers-scored.json")["records"]
    assert grades[0]["answer_text"] == text
    assert grades[0]["C2_score"] == grades[0]["C3_score"] == 0
    assert grades[0]["source_verified"]
    assert summary["verified_scored_questions"] == 8


@pytest.mark.parametrize("status", ["infra_error", "uncertain", "pending"])
def test_no_normal_response_keeps_corresponding_slots_pending(
    captured, tmp_path, status
):
    captured["state"]["records"][0]["response_status"] = status
    root, summary = score(captured, tmp_path)
    assert summary["verified_scored_questions"] == 7
    assert summary["coverage"]["status_counts"]["pending"] == 2
    assert summary["metrics"]["C2_score"] is None
    assert len(read_json(root / "answers-scored.json")["records"]) == 7


@pytest.mark.parametrize(
    "mutation",
    [
        lambda records: records.append(copy.deepcopy(records[0])),
        lambda records: records[0].update(question_id="unknown"),
        lambda records: records[0].update(request_sha256="0" * 64),
        lambda records: records[0].pop("response_evidence_sha256"),
        lambda records: records[0].update(response_violation={"self_claim": True}),
    ],
)
def test_verifier_contract_corruption_is_rejected_before_output(
    captured, tmp_path, mutation
):
    mutation(captured["state"]["records"])
    with pytest.raises(Native16Invalid):
        score(captured, tmp_path)
    assert not (tmp_path / "scores").exists()


def test_answer_verification_failure_cannot_fall_back_to_manual_import(
    captured, tmp_path, monkeypatch
):
    def rejected(*args):
        raise Native16Invalid("raw_response_changed")

    monkeypatch.setattr(subject, "_verify_campaign", rejected)
    with pytest.raises(Native16Invalid, match="raw_response_changed"):
        score(captured, tmp_path)


@pytest.mark.parametrize(
    "key,value",
    [
        ("bundle_sha256", "0" * 64),
        ("model_id", "another-model"),
        ("campaign_path", "/another-campaign"),
        ("capture_implementation_sha256", "not-a-hash"),
        ("campaign_plan_sha256", "not-a-hash"),
        ("qa_dispatch_count", True),
        ("diagnostic_only", "false"),
    ],
)
def test_verifier_metadata_must_bind_the_same_source_and_candidate(
    captured, tmp_path, monkeypatch, key, value
):
    verified = subject._verify_campaign

    def changed(*args):
        result = verified(*args)
        result["metadata"][key] = value
        return result

    monkeypatch.setattr(subject, "_verify_campaign", changed)
    with pytest.raises(Native16Invalid, match="identity_or_version_invalid"):
        score(captured, tmp_path)


def test_live_score_malformed_source_schema_is_rejected(captured, tmp_path):
    root, _ = score(captured, tmp_path)
    (root / "provenance.json").write_text("[]")
    reseal(root)
    with pytest.raises(Native16Invalid, match="source_or_scorer_version_invalid"):
        subject.write_verified_leaderboard([root], tmp_path / "report")


def test_unsealed_score_mutation_is_rejected(captured, tmp_path):
    root, _ = score(captured, tmp_path)
    (root / "summary.json").write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        subject.write_verified_leaderboard([root], tmp_path / "report")


def test_resealed_score_cannot_change_content_or_main_eligibility(captured, tmp_path):
    root, _ = score(captured, tmp_path)
    summary = read_json(root / "summary.json")
    summary["leaderboard_eligible"] = True
    (root / "summary.json").write_text(json.dumps(summary))
    reseal(root)
    with pytest.raises(Native16Invalid, match="recomputation_mismatch"):
        subject.write_verified_leaderboard([root], tmp_path / "report")


def test_first_response_cannot_change_after_the_scored_snapshot(captured, tmp_path):
    root, _ = score(captured, tmp_path)
    captured["state"]["records"][0]["answer_text"] = "replacement answer"
    with pytest.raises(Native16Invalid, match="first_answer_changed"):
        subject.write_verified_leaderboard([root], tmp_path / "report")


def test_old_partial_snapshot_survives_new_answers_but_does_not_gain_them(
    captured, tmp_path
):
    all_records = captured["state"]["records"]
    captured["state"]["records"] = all_records[:3]
    root, summary = score(captured, tmp_path)
    assert summary["verified_scored_questions"] == 3
    captured["state"]["records"] = all_records
    report = subject.write_verified_leaderboard([root], tmp_path / "report")
    assert report["rows"][0]["verified_scored_questions"] == 3
    assert report["rows"][0]["conditional_question_count"] == 3
    assert report["rows"][0]["qa_dispatch_count"] == 3


def test_capture_or_scorer_version_drift_cannot_revalidate_old_score(
    captured, tmp_path, monkeypatch
):
    root, _ = score(captured, tmp_path)
    captured["state"]["capture_hash"] = "d" * 64
    with pytest.raises(Native16Invalid, match="campaign_identity_changed"):
        subject.write_verified_leaderboard([root], tmp_path / "report-capture")
    captured["state"]["capture_hash"] = "c" * 64
    monkeypatch.setattr(subject, "_scorer_hash", lambda: "e" * 64)
    with pytest.raises(Native16Invalid, match="scorer_version_invalid"):
        subject.write_verified_leaderboard([root], tmp_path / "report-scorer")


def test_repeat_scoring_is_deterministic_and_duplicate_model_rows_are_rejected(
    captured, tmp_path
):
    first, a = score(captured, tmp_path, "first")
    second, b = score(captured, tmp_path, "second")
    assert a == b
    assert read_json(first / "answers-scored.json") == read_json(
        second / "answers-scored.json"
    )
    with pytest.raises(Native16Invalid, match="duplicate_or_invalid_leaderboard_model"):
        subject.write_verified_leaderboard([first, second], tmp_path / "report")


def test_legacy_handwritten_import_cannot_upgrade_itself_to_verified(
    captured, tmp_path
):
    bundle = captured["bundle"]
    packet = read_json(bundle / "answers-template.json")
    packet["records"] = [
        {key: value for key, value in row.items() if key != "response_evidence_sha256"}
        for row in captured["state"]["records"]
    ]
    imported = tmp_path / "imported.json"
    write_new(imported, packet)
    legacy = tmp_path / "legacy"
    score_bundle(bundle, legacy, answers=imported)
    summary = read_json(legacy / "summary.json")
    summary.update(answer_provenance_verified=True, leaderboard_eligible=True)
    (legacy / "summary.json").write_text(json.dumps(summary))
    reseal(legacy)
    result = subject.write_verified_leaderboard([legacy], tmp_path / "report")
    assert result["rows"][0]["verified_scored_questions"] == 0
    assert result["rows"][0]["leaderboard_eligible"] is False
    assert result["rows"][0]["C2_rank"] is None


def test_output_never_overlaps_captured_or_original_sources(captured):
    with pytest.raises(Native16Invalid, match="output_overlaps_source"):
        subject.score_campaign(
            captured["bundle"], captured["campaign"], captured["campaign"] / "scores"
        )
