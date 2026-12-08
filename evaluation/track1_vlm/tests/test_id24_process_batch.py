import json
from pathlib import Path

import pytest

from agentbench.id24 import process_batch as subject
from agentbench.id24.manifest import load_manifest
from agentbench import datapaths

pytestmark = pytest.mark.needs_data

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="module")
def manifest():
    return load_manifest(datapaths.contract("scenes/unibench-id24-v1.json"))


def make_run(tmp_path, cases, episodes):
    run = tmp_path / "run"
    run.mkdir()
    (run / "run.json").write_text(json.dumps({"config": {"cases": [
        {"task_name": t, "layout_id": l} for t, l in cases]}}))
    for (task, layout), status in episodes.items():
        attempt = run / "episodes" / task / str(layout) / "attempt_01"
        attempt.mkdir(parents=True)
        if status is not None:
            (attempt / "result.json").write_text(json.dumps({"status": status}))
            (attempt / "manifest.json").write_text("{}")
    return run


@pytest.fixture
def steps(monkeypatch):
    calls = {"build": [], "ask": [], "score": [], "verify": []}

    def build(attempt, case, bundle, source_run):
        calls["build"].append(case["case_id"])
        bundle.mkdir()
        (bundle / "bundle.json").write_text(json.dumps({"source_episode": str(attempt)}))

    def ask(bundle, campaign, resume, max_calls):
        calls["ask"].append((bundle.name, resume, max_calls))
        campaign.mkdir(exist_ok=True)
        if max_calls == 0:
            return {"status": "pending", "pending_questions": 1, "model_calls_this_invocation": 0}
        return {"status": "complete", "pending_questions": 0, "model_calls_this_invocation": 1}

    def score(bundle, campaign, scores):
        calls["score"].append(bundle.name)
        scores.mkdir()
        (scores / "summary.json").write_text("{}")
        return {"episode_id": "e-" + bundle.name}

    def verify(scores):
        calls["verify"].append(scores.name)
        return {"episode_id": "e-" + scores.name}

    monkeypatch.setattr(subject, "build_id24_episode", build)
    monkeypatch.setattr(subject, "validate_id24_bundle", lambda bundle: None)
    monkeypatch.setattr(subject, "run_id24_campaign", ask)
    monkeypatch.setattr(subject, "score_id24_campaign", score)
    monkeypatch.setattr(subject, "verify_id24_scores", verify)
    return calls


def test_run_level_batch_covers_every_case_status_and_resumes(manifest, tmp_path, steps):
    cases = [("stack_bowls", 0), ("stack_bowls", 1), ("stack_bowls", 2), ("stack_bowls", 3),
             ("set_button_colors", 0)]
    run = make_run(tmp_path, cases, {("stack_bowls", 0): "failure", ("stack_bowls", 1): "success",
                                     ("stack_bowls", 2): "infra_error", ("set_button_colors", 0): "failure"})
    out = tmp_path / "process"
    index = subject.process_run(run, out, manifest=manifest)
    status = {(r["task_name"], r["layout_id"]): r["status"] for r in index["cases"]}
    assert status == {("stack_bowls", 0): "scored", ("stack_bowls", 1): "scored",
                      ("stack_bowls", 2): "episode_pending", ("stack_bowls", 3): "episode_not_run",
                      ("set_button_colors", 0): "not_applicable"}
    assert index["complete"] is False and index["model_calls_this_invocation"] == 2
    assert json.loads((out / "index.json").read_text()) == index
    assert [p.relative_to(out).as_posix() for p in subject.process_scores_dirs(out)] == [
        "scores/stack_bowls/0", "scores/stack_bowls/1"]

    # A second invocation verifies sealed scores and never rebuilds or re-asks.
    before = {k: list(v) for k, v in steps.items()}
    again = subject.process_run(run, out, manifest=manifest)
    assert again["model_calls_this_invocation"] == 0
    assert steps["build"] == before["build"] and steps["ask"] == before["ask"]
    assert steps["score"] == before["score"] and steps["verify"] == ["0", "1"]


def test_pending_answers_are_not_scored_and_resume_the_same_campaign(manifest, tmp_path, steps):
    run = make_run(tmp_path, [("stack_bowls", 0)], {("stack_bowls", 0): "failure"})
    out = tmp_path / "process"
    index = subject.process_run(run, out, manifest=manifest, max_calls=0)
    assert index["cases"][0]["status"] == "answers_pending" and steps["score"] == []
    index = subject.process_run(run, out, manifest=manifest)
    assert index["cases"][0]["status"] == "scored" and index["complete"] is True
    assert steps["build"] == ["unibench-id24-v1/stack_bowls/ID1"]
    assert steps["ask"] == [("0", False, 0), ("0", True, None)]


def test_bundle_for_a_different_attempt_is_an_error_not_reused(manifest, tmp_path, steps):
    run = make_run(tmp_path, [("stack_bowls", 0)], {("stack_bowls", 0): "failure"})
    out = tmp_path / "process"
    bundle = out / "bundles/stack_bowls/0"
    bundle.mkdir(parents=True)
    (bundle / "bundle.json").write_text(json.dumps({"source_episode": str(tmp_path / "elsewhere")}))
    index = subject.process_run(run, out, manifest=manifest)
    assert index["cases"][0]["status"] == "error" and "different attempt" in index["cases"][0]["reason"]
    assert steps["ask"] == []


def test_output_inside_source_run_is_refused(manifest, tmp_path, steps):
    run = make_run(tmp_path, [("stack_bowls", 0)], {})
    with pytest.raises(ValueError, match="outside the source run"):
        subject.process_run(run, run / "process", manifest=manifest)
