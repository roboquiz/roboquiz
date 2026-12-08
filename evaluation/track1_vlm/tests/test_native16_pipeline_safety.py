"""Integration boundaries that must not silently become candidate results."""

import copy
import json

import pytest

import test_native16_pipeline as fixture_module

from agentbench.native16 import Native16Invalid
from agentbench.native16.pipeline import build_run, score_bundle, write_leaderboard
from agentbench.native16.protocol import load_catalogue
from agentbench.storage import read_json, write_new

source = fixture_module.source


def test_separate_missing_returns_retain_every_event_without_question_collision(
    source, tmp_path, monkeypatch
):
    from agentbench.native16 import archive

    inspect = archive.inspect_episode

    def missing_returns(path, task, layout):
        selected = copy.deepcopy(inspect(path, task, layout))
        if selected["checkpoints"]:
            original = selected["checkpoints"][0]
            selected["checkpoints"] = []
            for index, stage in enumerate(original["event_stage_ids"]):
                # The cutoff can be the same: native event identity must still
                # distinguish two separately retained missing observations.
                selected["checkpoints"].append(
                    {
                        **original,
                        "snapshot_id": None,
                        "snapshot_kind": "missing_return",
                        "event_stage_ids": [stage],
                        "native_event_ids": [f"lost-return-event-{index}"],
                        "eligible": False,
                        "reasons": ["no_subsequent_actual_complete_request"],
                    }
                )
        return selected

    monkeypatch.setattr(archive, "inspect_episode", missing_returns)
    bundle = tmp_path / "bundle"
    result = build_run(source, bundle)
    frozen = read_json(bundle / "bundle.json")
    assert result["valid"] is True
    assert result["planned_slots"] == 237
    assert result["ready_questions"] == 0
    assert len(frozen["questions"]) == 2
    assert len({row["question_id"] for row in frozen["questions"]}) == 2
    blocked = [
        row for row in frozen["slots"] if row["status"] == "reached_reference_blocked"
    ]
    assert len(blocked) == 2
    assert all(row["C2_score"] is row["C3_score"] is None for row in blocked)
    assert (
        len([row for row in frozen["slots"] if row["status"] == "not_reached"]) == 235
    )
    assert result["summary"]["status"] == "incomplete"


def test_nominal_eligibility_cannot_dispatch_an_incomplete_legal_reference(
    source, tmp_path, monkeypatch
):
    from agentbench.native16 import archive, compiler

    compile_ = compiler.compile_checkpoint

    def incomplete_reference(*args, **kwargs):
        compiled = compile_(*args, **kwargs)
        assert all(compiled["eligibility"][key]["eligible"] for key in ("C2", "C3"))
        compiled["evidence"]["legal_actions_complete"] = False
        return compiled

    monkeypatch.setattr(compiler, "compile_checkpoint", incomplete_reference)
    monkeypatch.setattr(
        archive,
        "restore_checkpoint",
        lambda *args, **kwargs: pytest.fail(
            "an unqualified reference must not prepare a request"
        ),
    )
    bundle = tmp_path / "bundle"
    result = build_run(source, bundle)
    assert result["ready_questions"] == 0
    frozen = read_json(bundle / "bundle.json")
    assert frozen["questions"][0]["eligible"] is False
    assert "request_path" not in frozen["questions"][0]
    blocked = [
        row for row in frozen["slots"] if row["status"] == "reached_reference_blocked"
    ]
    assert len(blocked) == 2
    assert all(
        any("not_fully_qualified" in reason for reason in row["reasons"])
        for row in blocked
    )


def test_automatic_attempt_selection_rejects_a_linked_scene_ancestor(source, tmp_path):
    scene = source / "episodes/arrange_largest_number/100000"
    outside = tmp_path / "outside-run-scene"
    scene.rename(outside)
    scene.symlink_to(outside, target_is_directory=True)
    with pytest.raises(Native16Invalid, match="symlink"):
        build_run(source, tmp_path / "bundle")
    assert (outside / "attempt_01/result.json").is_file()






def test_unverified_answers_never_rank_even_when_source_and_scores_are_complete(
    source, tmp_path, monkeypatch
):
    from agentbench.native16 import archive

    inspect = archive.inspect_episode

    def nondiagnostic(*args, **kwargs):
        selected = inspect(*args, **kwargs)
        selected["diagnostic_only"] = False
        return selected

    monkeypatch.setattr(archive, "inspect_episode", nondiagnostic)
    for path in source.glob("episodes/*/*/attempt_01/result.json"):
        value = read_json(path)
        value["diagnostic_only"] = False
        path.write_text(json.dumps(value))
    bundle, score = tmp_path / "bundle", tmp_path / "scored"
    build_run(source, bundle)
    result = score_bundle(
        bundle, score, answers=fixture_module.answers(bundle, tmp_path)
    )
    assert result["diagnostic_only"] is False
    assert result["status"] == "complete"
    assert result["metrics"]["C2_score"] > 0
    assert result["answer_provenance"] == "unverified_import"
    assert result["answer_provenance_verified"] is False
    assert result["leaderboard_eligible"] is False
    leaderboard = write_leaderboard([score], tmp_path / "report")
    assert leaderboard["rows"][0]["C2_rank"] is None
    assert leaderboard["rows"][0]["C3_rank"] is None


def test_same_candidate_cannot_occupy_two_leaderboard_rows(source, tmp_path):
    bundle, score = tmp_path / "bundle", tmp_path / "scored"
    build_run(source, bundle)
    score_bundle(bundle, score)
    with pytest.raises(Native16Invalid, match="duplicate_leaderboard_model"):
        write_leaderboard([score, score], tmp_path / "report")
    assert not (tmp_path / "report").exists()


def test_different_candidate_models_still_require_the_same_catalogue_version(
    source, tmp_path, monkeypatch
):
    from agentbench.native16 import archive

    first_bundle, first_score = tmp_path / "first-bundle", tmp_path / "first-score"
    build_run(source, first_bundle)
    score_bundle(first_bundle, first_score)
    inspect = archive.inspect_episode

    def second_candidate(*args, **kwargs):
        selected = copy.deepcopy(inspect(*args, **kwargs))
        selected["model_identity"]["model"] = "fixture/different-model"
        return selected

    monkeypatch.setattr(archive, "inspect_episode", second_candidate)
    catalogue = load_catalogue()
    catalogue["question"]["text"] += " A different question version."
    catalogue_path = tmp_path / "different-catalogue.json"
    write_new(catalogue_path, catalogue)
    second_bundle, second_score = tmp_path / "second-bundle", tmp_path / "second-score"
    build_run(source, second_bundle, catalogue=catalogue_path)
    score_bundle(second_bundle, second_score)
    with pytest.raises(Native16Invalid, match="leaderboard_mixed_catalogue_versions"):
        write_leaderboard([first_score, second_score], tmp_path / "report")
    assert not (tmp_path / "report").exists()


def test_a_run_cannot_merge_multiple_model_versions(source, tmp_path, monkeypatch):
    from agentbench.native16 import archive

    inspect = archive.inspect_episode

    def changed_model(path, task, layout):
        selected = copy.deepcopy(inspect(path, task, layout))
        if task["task"] == "push_T":
            selected["model_identity"]["model"] = "fixture/model-new-version"
        return selected

    monkeypatch.setattr(archive, "inspect_episode", changed_model)
    with pytest.raises(
        Native16Invalid, match="run_contains_multiple_candidate_identities"
    ):
        build_run(source, tmp_path / "bundle")


def test_observed_routing_alias_variation_does_not_split_one_candidate(
    source, tmp_path, monkeypatch
):
    from agentbench.native16 import archive

    inspect = archive.inspect_episode

    def varying_observed_aliases(path, task, layout):
        selected = copy.deepcopy(inspect(path, task, layout))
        identity = selected["model_identity"]
        identity["response_alias_scope"] = (
            "sealed_host_response_metadata_and_request_model"
        )
        alias = "fixture/routing-a" if layout["layout_id"] % 2 else "fixture/routing-b"
        identity["accepted_response_models"] = [identity["model"], alias]
        return selected

    monkeypatch.setattr(archive, "inspect_episode", varying_observed_aliases)
    bundle = tmp_path / "bundle"
    result = build_run(source, bundle)
    frozen = read_json(bundle / "bundle.json")
    assert result["valid"] is True
    assert frozen["model_identity"]["accepted_response_models"] == [
        "fixture/model",
        "fixture/routing-a",
        "fixture/routing-b",
    ]
    assert {row["model_identity_sha256"] for row in frozen["episodes"]} == {
        frozen["model_id"]
    }


def test_explicit_sealed_alias_contract_changes_remain_candidate_changes(
    source, tmp_path, monkeypatch
):
    from agentbench.native16 import archive

    inspect = archive.inspect_episode

    def varying_explicit_receipts(path, task, layout):
        selected = copy.deepcopy(inspect(path, task, layout))
        identity = selected["model_identity"]
        identity["response_alias_scope"] = "explicit_sealed_candidate_receipt"
        alias = "fixture/version-a" if layout["layout_id"] % 2 else "fixture/version-b"
        identity["accepted_response_models"] = [identity["model"], alias]
        return selected

    monkeypatch.setattr(archive, "inspect_episode", varying_explicit_receipts)
    with pytest.raises(
        Native16Invalid, match="run_contains_multiple_candidate_identities"
    ):
        build_run(source, tmp_path / "bundle")
