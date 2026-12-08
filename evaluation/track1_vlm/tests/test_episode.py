import json
from pathlib import Path

from agentbench.config import Budgets, ModelProfile
from agentbench.contracts import Case, InitialSnapshot
from agentbench.episode import classify, run_episode, vqa_summary
from agentbench.models import ScriptedClient
from agentbench.sim import SimUnavailable
from test_harness_agent import ACT, GOAL, START, FakeRollout
from test_providers import public_question
from test_vqa_ask import make_items

CASE = Case("stack_bowls", 121, "src-121", 7, Path("/data/121"), "m" * 64, "l" * 64)


class FakeOracle:
    def __init__(self, statuses=("eligible", "eligible")):
        self.statuses = statuses
        self.last_report = dict(schema="fixture")
        self.heartbeat = None

    def build(self, snapshot):
        question = public_question(snapshot.public_root)
        questions, items = make_items(question, list(self.statuses))
        for item, q in zip(items, questions):
            item.update(dimension="A", aggregation_group="A1")
        return questions, items


class FakeSim:
    def __init__(
        self, *, outcome=None, init_error=None, rollout=None, instruction_receipt=None
    ):
        self.outcome = outcome or dict(
            native_success=True,
            native_status="native_completed",
            native_control_steps=20,
            native_step_limit=800,
        )
        self.init_error, self.rollout = init_error, rollout
        self.instruction_receipt = instruction_receipt
        self.closed = self.beats = 0

    def initialize(self, case, root):
        if self.init_error:
            raise self.init_error
        public = Path(root) / "public"
        public.mkdir(parents=True)
        if self.instruction_receipt is not None:
            (Path(root) / "private/instruction_normalization.json").write_text(
                json.dumps(self.instruction_receipt)
            )
        return InitialSnapshot(
            "episode-1",
            case.task_name,
            case.layout_id,
            public,
            dict(instruction="Stack the bowls."),
            dict(objects={}),
            {},
        )

    def heartbeat(self):
        self.beats += 1

    def validate_process_capture(self, snapshot, root):
        return dict(verified=True)

    def run_control(self, snapshot, root, make_agent):
        output = Path(root) / "controller"
        output.mkdir()
        rollout = self.rollout or FakeRollout()
        with make_agent(output, GOAL) as agent:
            reason = agent.run(rollout)
        # The pinned goal tools write this decision history in real runs.
        (output / "history.json").write_text(json.dumps(rollout.history))
        return dict(
            end_reason=reason,
            agent=agent.summary(),
            goal_config=GOAL,
            native_progress_score=0.5,
            **self.outcome,
        )

    def close(self):
        self.closed += 1

    def verify_recording(self, root):
        return dict(verified=True)

    def verify_process_capture(self, root):
        return dict(verified=True)


def profile(script):
    return ModelProfile(
        name="s", model="scripted-model", provider="scripted", script=tuple(script)
    )


VQA = dict(vqa=True, content='{"color": "white"}')


def run(tmp_path, sim, script, statuses=("eligible", "eligible")):
    model = profile(script)
    return run_episode(
        CASE,
        tmp_path / "attempt_01",
        sim=sim,
        client=ScriptedClient(model),
        profile=model,
        budgets=Budgets(),
        reference_root=tmp_path,
        oracle_factory=lambda: FakeOracle(statuses),
    )


def test_success_episode_writes_results_in_order(tmp_path):
    sim = FakeSim()
    result = run(tmp_path, sim, [VQA, START, ACT, ACT])
    assert result["status"] == "success" and result["end_reason"] == "native_success"
    assert result["success"] is True and sim.closed == 1
    root = tmp_path / "attempt_01"
    events = [
        json.loads(line)["event"]
        for line in (root / "events.jsonl").read_text().splitlines()
    ]
    assert events == [
        "episode_started",
        "initialized",
        "truth_saved",
        "initial_vqa_saved",
        "control_finished",
        "episode_finished",
    ]
    assert (root / "private/grading_manifest.json").is_file()
    assert (
        len(json.loads((root / "initial/predictions.json").read_text())["predictions"])
        == 2
    )
    assert result["vqa"]["status_counts"]
    assert result["agent"]["end_reason"] == "native_terminal"
    motions = result["motion_snapshots"]
    assert (motions["motions"], motions["sent_request"]) == (2, 1)
    index = json.loads((root / "private/motion_snapshots.json").read_text())
    assert index["rows"][0]["context"]["kind"] == "sent_request"
    assert (root / "manifest.json").is_file()
    assert json.loads((root / "result.json").read_text())["status"] == "success"


def test_step_limit_failure(tmp_path):
    sim = FakeSim(
        outcome=dict(
            native_success=False,
            native_status="native_completed",
            native_control_steps=800,
            native_step_limit=800,
        )
    )
    result = run(tmp_path, sim, [VQA, START, ACT, ACT])
    assert (result["status"], result["end_reason"]) == ("failure", "step_limit")
    assert result["success"] is False and result["progress_score"] == 0.5


def test_budget_failure_reason_from_agent(tmp_path):
    sim = FakeSim(
        outcome=dict(
            native_success=None,
            native_status="budget_censored",
            native_control_steps=10,
            native_step_limit=800,
        ),
        rollout=FakeRollout(done_after=9),
    )
    text = dict(content="no tool")
    result = run(tmp_path, sim, [VQA, START, text, text, text])
    assert (result["status"], result["end_reason"]) == ("failure", "model_no_tool_call")


def test_model_unavailable_in_control_is_infra_error(tmp_path):
    sim = FakeSim(rollout=FakeRollout(done_after=9))
    result = run(tmp_path, sim, [VQA, START])
    assert result["status"] == "infra_error"
    assert result["end_reason"] == "model_unavailable:script_exhausted"
    assert result["success"] is None and sim.closed == 1
    assert result["vqa"] is not None and result["motion_snapshots"] is None


def test_initialization_failure_is_infra_error_without_vqa(tmp_path):
    sim = FakeSim(init_error=SimUnavailable("simulator_startup_timeout"))
    result = run(tmp_path, sim, [VQA])
    assert result["status"] == "infra_error"
    assert result["end_reason"] == "sim:simulator_startup_timeout"
    assert result["vqa"] is None and sim.closed == 1


def test_missing_vqa_answers_do_not_stop_execution(tmp_path):
    sim = FakeSim()
    result = run(tmp_path, sim, [START, ACT, ACT])
    assert result["status"] == "success"
    assert result["vqa"]["status_counts"] == {"infrastructure_missing": 2}


def test_classify_and_vqa_summary_helpers():
    assert classify(None) == ("infra_error", "control_not_run")
    assert classify(dict(native_status="invalid_native_layout"))[0] == "infra_error"
    assert classify(dict(end_reason="turn_budget")) == ("failure", "turn_budget")
    items = [
        dict(instance_id="a", dimension="A", aggregation_group="A1"),
        dict(instance_id="b", dimension="A", aggregation_group="A1"),
        dict(instance_id="c", dimension="A", aggregation_group="A2"),
        dict(instance_id="d", dimension="B"),
        dict(instance_id="e", dimension="C"),
    ]
    graded = [
        dict(instance_id="a", status="scored", score=1.0, format_compliant=True),
        dict(instance_id="b", status="scored", score=0.0, format_compliant=False),
        dict(instance_id="c", status="scored", score=1.0, format_compliant=True),
        dict(instance_id="d", status="scored", score=0.5, format_compliant=True),
        dict(instance_id="e", status="infrastructure_missing", score=None),
    ]
    summary = vqa_summary(items, graded)
    assert summary["A"] == 0.75 and summary["B"] == 0.5 and summary["C"] is None
    assert summary["composite"] is None and summary["format_valid_rate"] == 0.75


def receipt(model_instruction="Stack the bowls."):
    return dict(
        model_instruction=model_instruction,
        original_instruction="Stack the three bowls together.",
        changed=True,
        rule="fixed",
        parameters={},
        table_version="task-instructions-v2.0.0",
        table_sha256="t" * 64,
    )


def test_result_records_the_instruction_the_model_received(tmp_path):
    result = run(tmp_path / "plain", FakeSim(), [VQA, START, ACT, ACT])
    assert result["instruction"] == dict(registered=False, model_facing="Stack the bowls.")
    result = run(
        tmp_path / "registered",
        FakeSim(instruction_receipt=receipt()),
        [VQA, START, ACT, ACT],
    )
    assert result["schema"] == "agentbench.episode-result.v4"
    assert result["instruction"]["registered"] is True
    assert result["instruction"]["native"] == "Stack the three bowls together."
    assert result["instruction"]["model_facing"] == "Stack the bowls."


def test_receipt_that_disagrees_with_the_public_instruction_is_infra_error(tmp_path):
    sim = FakeSim(instruction_receipt=receipt("Something else."))
    result = run(tmp_path, sim, [VQA, START, ACT, ACT])
    assert result["status"] == "infra_error"
    assert result["end_reason"] == "sim:instruction_receipt_mismatch"
    assert result["vqa"] is None and sim.closed == 1


def test_initial_vqa_can_be_skipped_for_rsi_runs(tmp_path):
    model = profile([START, ACT, ACT])
    result = run_episode(
        CASE,
        tmp_path / "attempt_01",
        sim=FakeSim(),
        client=ScriptedClient(model),
        profile=model,
        budgets=Budgets(),
        reference_root=tmp_path,
        oracle_factory=lambda: FakeOracle(("eligible", "eligible")),
        initial_vqa=False,
    )
    assert result["status"] == "success" and result["vqa"] is None
    events = [json.loads(line)["event"] for line in (tmp_path / "attempt_01/events.jsonl").read_text().splitlines()]
    assert "initial_vqa_skipped" in events and "initial_vqa_saved" not in events
    assert not (tmp_path / "attempt_01/initial/predictions.json").exists()
