"""Zero-network orchestration tests; archive/rule semantics have separate suites."""

import copy
import json
import socket

import pytest

from agentbench.native16 import Native16Invalid
from agentbench.native16.pipeline import (
    build_run,
    score_bundle,
    validate_bundle,
    write_leaderboard,
)
from agentbench.native16.protocol import load_catalogue
from agentbench.storage import read_json, write_new


@pytest.fixture
def source(tmp_path, monkeypatch):
    from agentbench.native16 import archive, compiler

    run = tmp_path / "run"
    cat = load_catalogue()
    for task in cat["tasks"]:
        for layout in task["layouts"]:
            write_new(
                run
                / "episodes"
                / task["task"]
                / str(layout["layout_id"])
                / "attempt_01/result.json",
                {
                    "episode_id": f"{task['task']}/{layout['layout_id']}",
                    "task_name": task["task"],
                    "layout_id": layout["layout_id"],
                    "status": "failure",
                    "diagnostic_only": True,
                },
            )
    identity = {
        "provider": "future-provider",
        "model": "fixture/model",
        "reasoning_effort": "high",
    }

    def inspect(path, task, layout):
        event = (
            task["task"] == "arrange_largest_number" and layout["layout_id"] == 100000
        )
        stages = layout["public_stage_ids"][:2] if event else []
        return {
            "model_identity": identity,
            "source_manifest_sha256": "a" * 64,
            "diagnostic_only": True,
            "reasons": [],
            "events": [{"stage_id": s} for s in stages],
            "checkpoints": (
                [
                    {
                        "snapshot_id": "000004",
                        "snapshot_kind": "decision_boundary",
                        "cutoff_native_step": 100,
                        "completed_stage_ids": stages,
                        "native_event_ids": ["e1", "e2"],
                        "event_stage_ids": stages,
                        "eligible": True,
                        "reasons": [],
                        "historical_wire_sha256": "b" * 64,
                    }
                ]
                if event
                else []
            ),
        }

    def state(path, cp, selection):
        return {"instruction": "Arrange descending", "checkpoint": cp}

    def restore(path, cp, output):
        output.mkdir(parents=True)
        write_new(
            output / "payload.json",
            {
                "model": "fixture/model",
                "messages": [
                    {"role": "system", "content": "ORIGINAL_MANUAL"},
                    {"role": "user", "content": "ORIGINAL_OBSERVATION"},
                ],
            },
        )
        return {
            "payload_path": "payload.json",
            "historical_wire_sha256": "b" * 64,
            "model_identity": identity,
        }

    def compile_(view, task, layout):
        return {
            "public": {
                "subtasks": [{"subtask_id": s} for s in layout["public_stage_ids"]],
                "objects": [
                    {
                        "object_id": f"DIGIT_{i}",
                        "anchor": {
                            "image": "ORIGINAL_OBSERVATION",
                            "bbox": [i, 0, i + 1, 1],
                        },
                    }
                    for i in range(4)
                ],
                "targets": [{"target_id": f"PAD_{i}"} for i in range(4)],
                "operators": [
                    {
                        "skill": "PLACE_DIGIT_ON_PAD",
                        "object_domain": {"enum": [f"DIGIT_{i}" for i in range(4)]},
                        "parameter_schema": {
                            "type": "object",
                            "properties": {
                                "target": {
                                    "type": "string",
                                    "enum": [f"PAD_{i}" for i in range(4)],
                                }
                            },
                            "required": ["target"],
                            "additionalProperties": False,
                        },
                    }
                ],
            },
            "reference": {
                "completed_subtasks": layout["public_stage_ids"][:2],
                "legal_next_actions": [
                    {
                        "skill": "PLACE_DIGIT_ON_PAD",
                        "object": "DIGIT_1",
                        "parameter": {"target": "PAD_0"},
                    }
                ],
            },
            "eligibility": {
                "C2": {"eligible": True, "reasons": []},
                "C3": {"eligible": True, "reasons": []},
            },
            "evidence": {"legal_actions_complete": True},
        }

    monkeypatch.setattr(archive, "inspect_episode", inspect)
    monkeypatch.setattr(archive, "load_checkpoint_state", state)
    monkeypatch.setattr(archive, "restore_checkpoint", restore)
    monkeypatch.setattr(compiler, "compile_checkpoint", compile_)
    monkeypatch.setattr(
        socket, "create_connection", lambda *a, **k: pytest.fail("network is forbidden")
    )
    return run


def answers(bundle, tmp_path, *, answer=None):
    frozen = read_json(bundle / "bundle.json")
    question = frozen["questions"][0]
    value = read_json(bundle / "answers-template.json")
    value["records"] = [
        {
            "question_id": question["question_id"],
            "request_sha256": question["request_sha256"],
            "answer_text": answer
            or json.dumps(
                {
                    "completed_subtasks": ["ONE_DIGIT_PLACED", "TWO_DIGITS_PLACED"],
                    "next_action": {
                        "skill": "PLACE_DIGIT_ON_PAD",
                        "object": "DIGIT_1",
                        "parameter": {"target": "PAD_0"},
                    },
                }
            ),
        }
    ]
    path = tmp_path / "answers.json"
    write_new(path, value)
    return path


def test_generic_zero_call_build_and_score_two_events_one_question(source, tmp_path):
    bundle = tmp_path / "bundle"
    result = build_run(source, bundle)
    assert result["valid"] and result["planned_slots"] == 237
    assert result["ready_questions"] == 1 and result["model_calls"] == 0
    frozen = read_json(bundle / "bundle.json")
    assert len([r for r in frozen["slots"] if r["status"] == "ready"]) == 2
    question = frozen["questions"][0]
    payload = read_json(bundle / question["request_path"])
    assert payload["messages"][:2] == [
        {"role": "system", "content": "ORIGINAL_MANUAL"},
        {"role": "user", "content": "ORIGINAL_OBSERVATION"},
    ]
    assert payload["tool_choice"] == "none"
    prompt = payload["messages"][-1]["content"]
    assert "legal_next_actions" not in prompt and "native_event_ids" not in prompt
    public = json.loads(prompt)
    assert set(public["answer_template"]) == {"completed_subtasks", "next_action"}
    assert public["answer_template"]["completed_subtasks"] == ["PUBLIC_STAGE_ID"]
    assert "zero for both" in public["format_rules"]
    assert all("definition_en" in item for item in public["public_operators"])
    pending = score_bundle(bundle, tmp_path / "pending")
    assert pending["status"] == "incomplete" and pending["metrics"]["C2_score"] is None
    scored = score_bundle(
        bundle, tmp_path / "scored", answers=answers(bundle, tmp_path)
    )
    assert scored["status"] == "complete"
    assert scored["metrics"]["C2_score"] == pytest.approx(2 / 4 / 5 / 16)
    assert scored["metrics"]["C3_score"] == pytest.approx(2 / 4 / 5 / 16)
    assert scored["leaderboard_eligible"] is False  # diagnostic fixtures never rank
    report = write_leaderboard([tmp_path / "scored"], tmp_path / "report")
    assert report["rows"][0]["C2_rank"] is None
    assert report["rows"][0]["model"] == "fixture/model"


def test_missing_scene_is_incomplete_not_zero(source, tmp_path):
    import shutil

    shutil.rmtree(source / "episodes" / "push_T" / "100000")
    result = build_run(source, tmp_path / "bundle")
    frozen = read_json(tmp_path / "bundle/bundle.json")
    row = next(
        r
        for r in frozen["slots"]
        if r["task_name"] == "push_T" and r["layout_id"] == 100000
    )
    assert row["status"] == "missing_episode" and row["C2_score"] is None
    assert result["summary"]["status"] == "incomplete"


def test_latest_infra_attempt_is_not_replaced_by_older_success(source, tmp_path):
    path = source / "episodes/arrange_largest_number/100000/attempt_02/result.json"
    write_new(
        path,
        {
            "task_name": "arrange_largest_number",
            "layout_id": 100000,
            "episode_id": "infra",
            "status": "infra_error",
        },
    )
    build_run(source, tmp_path / "bundle")
    rows = read_json(tmp_path / "bundle/bundle.json")["slots"]
    local = [
        r
        for r in rows
        if r["task_name"] == "arrange_largest_number" and r["layout_id"] == 100000
    ]
    assert all(r["status"] == "source_infra_error" for r in local)
    assert all(r["attempt"].endswith("attempt_02") for r in local)


def test_reject_duplicate_mismatched_or_unknown_answer(source, tmp_path):
    bundle = tmp_path / "bundle"
    build_run(source, bundle)
    path = answers(bundle, tmp_path)
    packet = read_json(path)
    packet["records"].append(copy.deepcopy(packet["records"][0]))
    duplicate = tmp_path / "duplicate.json"
    write_new(duplicate, packet)
    with pytest.raises(Native16Invalid, match="duplicate_answer"):
        score_bundle(bundle, tmp_path / "score1", answers=duplicate)
    packet["records"] = packet["records"][:1]
    packet["records"][0]["request_sha256"] = "0" * 64
    wrong = tmp_path / "wrong.json"
    write_new(wrong, packet)
    with pytest.raises(Native16Invalid, match="answer_request_mismatch"):
        score_bundle(bundle, tmp_path / "score2", answers=wrong)


def test_sealed_bundle_rejects_mutation(source, tmp_path):
    bundle = tmp_path / "bundle"
    build_run(source, bundle)
    path = bundle / "bundle.json"
    path.write_text(path.read_text() + " ")
    with pytest.raises((ValueError, RuntimeError)):
        validate_bundle(bundle)


def test_source_overlap_rejected(source):
    with pytest.raises(Native16Invalid, match="output_overlaps_source"):
        build_run(source, source / "derived")


