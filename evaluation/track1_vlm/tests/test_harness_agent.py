import json
from pathlib import Path

import pytest

from agentbench.compat import load
from agentbench.config import Budgets, ModelProfile
from agentbench.controller_context import restore_wire
from agentbench.harness import budget_paragraph, harness_agent
from agentbench.models import ModelUnavailable, ScriptedClient

GOLDEN = Path(__file__).parent / "fixtures/harness_golden"
GOLDEN_AGENT = (
    "/runs/mimo/"
    "campaigns/134/episodes/stack_bowls/episode_134/controller/minimax_workspace/agent"
)
GOAL = json.loads((GOLDEN / "worker.json").read_text())["control_protocol"][
    "goal_config"
]


class FakeRollout:
    """Enough of GPTOnlyTools for the pinned dispatcher and context window."""

    def __init__(self, *, done_after=2, act_error=None):
        self.phase, self.tick, self.episode, self.sim = "start", 0, None, None
        self.request, self.history, self.task = {}, [], "stack_bowls"
        self.observation_path = ""
        self.done_after, self.act_error = done_after, act_error
        self.finished = None
        self.acts = []

    def next_call(self):
        if self.phase == "start":
            return dict(tool="robodojo_start", task="stack_bowls")
        return dict(
            tool="robodojo_act",
            observation_path=f"obs/{self.tick}",
            response=dict(request_id=f"r{len(self.history)}"),
        )

    def start(self, task):
        self.phase, self.episode, self.sim = "act", "episode-1", object()
        self.request = dict(request_id="r0", images=[], observation_path="obs/0")
        return dict(
            episode_id="episode-1", step_id=0, images=[], next_call=self.next_call()
        )

    def act(self, observation_path, response):
        if self.act_error is not None:
            raise self.act_error
        self.acts.append(response)
        self.tick += 10
        self.history.append(
            dict(
                decision=len(self.history),
                start_tick=self.tick - 10,
                end_tick=self.tick,
                executed_steps=10,
                response=response,
            )
        )
        done = len(self.history) >= self.done_after
        if done:
            self.phase = "done"
        self.request = dict(
            request_id=f"r{len(self.history)}",
            images=[],
            observation_path=f"obs/{self.tick}",
        )
        return dict(step_id=self.tick, images=[], done=done, next_call=self.next_call())

    def finish(self, reason):
        self.finished = reason
        self.phase = "done"
        return dict(reason=reason)


def call(name, arguments="$NEXT_CALL"):
    return dict(tool_calls=[dict(function=dict(name=name, arguments=arguments))])


START = call("robodojo_start")
ACT = call("robodojo_act")


def run_agent(
    tmp_path,
    script,
    *,
    budgets=Budgets(),
    rollout=None,
    clock=None,
    goal=GOAL,
    model="example-vlm-pro",
    client_class=ScriptedClient,
):
    profile = ModelProfile(
        name="s", model=model, provider="scripted", script=tuple(script)
    )
    client = client_class(profile)
    output = tmp_path / "controller"
    output.mkdir(parents=True, exist_ok=True)
    rollout = rollout or FakeRollout()
    kwargs = {} if clock is None else dict(clock=clock)
    with harness_agent(output, client, profile, goal, budgets, **kwargs) as agent:
        reason = agent.run(rollout)
    return agent, rollout, reason


def test_prompt_and_tools_match_v1_golden_except_budget(tmp_path):
    profile = ModelProfile(
        name="s", model="example-vlm-pro", provider="scripted", script=(START,)
    )
    output = tmp_path / "controller"
    output.mkdir()
    budgets = Budgets()
    with harness_agent(
        output, ScriptedClient(profile), profile, GOAL, budgets
    ) as agent:
        ours = agent.prompt.replace(str(agent.agent), "<AGENT>").split("\n")
        specs = agent.specs
        saved = (agent.audit / "PROMPT.md").read_text()
        assert saved == agent.prompt and agent.messages[0]["content"] == agent.prompt
    golden = (
        (GOLDEN / "PROMPT.md").read_text().replace(GOLDEN_AGENT, "<AGENT>").split("\n")
    )
    assert ours[:-1] == golden[:-1]
    assert ours[-1] == budget_paragraph(budgets).strip()
    assert (
        "max_model_requests=200" in ours[-1] and "max_elapsed_seconds=14400" in ours[-1]
    )
    assert specs == json.loads((GOLDEN / "tools.json").read_text())


def test_identity_line_and_reasoning_effort_text(tmp_path):
    profile = ModelProfile(
        name="s",
        model="relay/gpt-6-astra",
        provider="scripted",
        script=(START,),
        reasoning_effort="high",
    )
    output = tmp_path / "controller"
    output.mkdir()
    with harness_agent(
        output, ScriptedClient(profile), profile, GOAL, Budgets()
    ) as agent:
        assert (
            "You are relay/gpt-6-astra, using the declared provider generation settings"
            in agent.prompt
        )
    module = load("hybrid_rollout.robodojo.minimax_backend")
    assert module.MODEL != "relay/gpt-6-astra"  # identity scope restored


def test_native_terminal_and_archive(tmp_path):
    agent, rollout, reason = run_agent(tmp_path, [START, ACT, ACT])
    assert reason == "native_terminal"
    assert agent.model_calls == 3 and len(rollout.acts) == 2
    archive = tmp_path / "private/controller_context"
    requests = sorted((archive / "requests").glob("*.json"))
    responses = sorted((archive / "responses").glob("*.json"))
    assert len(requests) == len(responses) == 3
    first = json.loads(restore_wire(archive, requests[0].stem))
    assert first["tool_choice"] == "auto"
    assert first["messages"][0]["content"] == agent.prompt
    status = json.loads((tmp_path / "controller/minimax_status.json").read_text())
    assert status["end_reason"] == "native_terminal"


def test_truncated_reply_is_not_executed_and_retried(tmp_path):
    truncated = dict(ACT, finish_reason="length")
    agent, rollout, reason = run_agent(tmp_path, [START, truncated, ACT, ACT])
    assert reason == "native_terminal" and len(rollout.acts) == 2
    assert agent.model_calls == 4


def test_repeated_truncation_ends_episode(tmp_path):
    truncated = dict(content="partial", finish_reason="length")
    agent, rollout, reason = run_agent(
        tmp_path, [START, truncated, truncated, truncated]
    )
    assert reason == "output_truncated" and rollout.finished == "decision_budget"


def test_no_tool_call_three_times_fails(tmp_path):
    text = dict(content="I think the bowl is red.")
    _, rollout, reason = run_agent(tmp_path, [START, text, text, text])
    assert reason == "model_no_tool_call" and rollout.finished == "decision_budget"


def test_turn_budget(tmp_path):
    agent, rollout, reason = run_agent(
        tmp_path,
        [START, ACT, ACT],
        budgets=Budgets(max_model_turns=2),
        rollout=FakeRollout(done_after=5),
    )
    assert reason == "turn_budget" and agent.model_calls == 2
    assert rollout.finished == "decision_budget"


def test_wall_budget(tmp_path):
    times = iter([0.0, 0.0, 100.0, 100.0, 100.0])
    _, _, reason = run_agent(
        tmp_path,
        [START, ACT, ACT],
        budgets=Budgets(max_wall_seconds=50),
        rollout=FakeRollout(done_after=5),
        clock=lambda: next(times),
    )
    assert reason == "wall_budget"


def test_wall_budget_leaves_out_waiting_for_a_usage_reset(tmp_path):
    now = [0.0]

    def waiting_client(waits):
        class WaitingClient(ScriptedClient):
            """The second request waits 100 s, as for a Codex usage reset."""

            quota_wait_seconds = 0.0
            requests = 0

            def send(self, prepared, observer=None):
                self.requests += 1
                if self.requests == 2:
                    now[0] += 100.0
                    if waits:
                        self.quota_wait_seconds += 100.0
                return super().send(prepared, observer)

        return WaitingClient

    for waits, expected in ((True, "native_terminal"), (False, "wall_budget")):
        now[0] = 0.0
        agent, _, reason = run_agent(
            tmp_path / str(waits),
            [START, ACT, ACT],
            budgets=Budgets(max_wall_seconds=50),
            rollout=FakeRollout(done_after=2),
            clock=lambda: now[0],
            client_class=waiting_client(waits),
        )
        assert reason == expected
        assert agent.summary()["quota_wait_seconds"] == (100.0 if waits else 0.0)


def test_invalid_arguments_are_rejected_and_loop_continues(tmp_path):
    bad = call("robodojo_act", "{not json")
    agent, rollout, reason = run_agent(tmp_path, [START, bad, ACT, ACT])
    assert reason == "native_terminal" and agent.errors == 1 and len(rollout.acts) == 2


def test_policy_abandonment_and_guard_stops_map_to_reasons(tmp_path):
    stop = load("hybrid_rollout.robodojo.early_stop").EarlyStopReached
    _, _, reason = run_agent(
        tmp_path / "a",
        [START, ACT],
        rollout=FakeRollout(act_error=stop("model_irreversible_scene")),
    )
    assert reason == "model_abandoned:irreversible_scene"
    _, _, reason = run_agent(
        tmp_path / "b",
        [START, ACT],
        rollout=FakeRollout(act_error=stop("stationary_executed_actions")),
    )
    assert reason == "early_stop:stationary_executed_actions"


def test_model_unavailable_propagates_for_infra_classification(tmp_path):
    with pytest.raises(ModelUnavailable, match="script_exhausted"):
        run_agent(tmp_path, [START], rollout=FakeRollout(done_after=5))
    errors = list((tmp_path / "private/controller_context/errors").glob("*.json"))
    assert len(errors) == 1


def test_budget_stop_archives_the_next_request_without_sending(tmp_path):
    from agentbench.controller_context import verify_context_snapshot

    agent, _, reason = run_agent(
        tmp_path,
        [START, ACT, ACT],
        budgets=Budgets(max_model_turns=2),
        rollout=FakeRollout(done_after=5),
    )
    assert reason == "turn_budget" and agent.model_calls == 2
    unsent = agent.unsent_request
    assert unsent["archived"] is True
    archive = tmp_path / "private/controller_context"
    receipt = verify_context_snapshot(archive, unsent["snapshot_id"])
    assert receipt["dispatch_status"] == "prepared_not_dispatched"
    anchor = receipt["snapshot"]["anchor"]
    assert (anchor["decision"], anchor["native_tick"]) == (1, 10)
    assert len(list((archive / "requests").glob("*.json"))) == 3
    assert len(list((archive / "dispatches").glob("*.json"))) == 2
    assert agent.summary()["unsent_request"] == unsent


def test_native_end_and_model_abandonment_archive_nothing_extra(tmp_path):
    agent, _, reason = run_agent(tmp_path / "a", [START, ACT, ACT])
    assert reason == "native_terminal" and agent.unsent_request is None
    stop = load("hybrid_rollout.robodojo.early_stop").EarlyStopReached
    agent, _, reason = run_agent(
        tmp_path / "b",
        [START, ACT],
        rollout=FakeRollout(act_error=stop("model_irreversible_scene")),
    )
    assert reason.startswith("model_abandoned") and agent.unsent_request is None


def test_stall_guard_and_prompt_use_thirty_requests(tmp_path):
    """User rule (2026-10-18): 30 requests without native progress, not 20."""
    profile = ModelProfile(name="s", model="m", provider="scripted", script=(START,))
    output = tmp_path / "controller"
    output.mkdir()
    with harness_agent(
        output, ScriptedClient(profile), profile, GOAL, Budgets()
    ) as agent:
        assert "stop 30 requests without native-step progress" in agent.prompt
        assert "20 requests without native-step progress" not in agent.prompt
    early_stop = load("hybrid_rollout.robodojo.early_stop")
    assert early_stop.THRESHOLDS["requests_without_native_progress"] == 30


def test_goal_budgets_end_as_task_failures_not_infra(tmp_path):
    from agentbench.episode import classify
    from agentbench.resources import BudgetExceeded

    for reason in (
        "goal_remaining_native_step_budget",
        "goal_planner_calls_per_episode",
        "goal_planner_calls_per_command",
    ):
        rollout = FakeRollout(act_error=BudgetExceeded(reason))
        _, _, end = run_agent(tmp_path / reason, [START, ACT], rollout=rollout)
        assert end == "goal_budget:" + reason[len("goal_") :]
        assert rollout.finished == "decision_budget"
        assert classify(dict(end_reason=end)) == ("failure", end)
    # Other resource limits are not task budgets and still surface as errors.
    with pytest.raises(BudgetExceeded):
        run_agent(
            tmp_path / "other",
            [START, ACT],
            rollout=FakeRollout(act_error=BudgetExceeded("max_requests")),
        )


def test_final_allowed_response_is_executed_before_turn_budget(tmp_path):
    agent, rollout, reason = run_agent(
        tmp_path, [START, ACT], budgets=Budgets(max_model_turns=2),
        rollout=FakeRollout(done_after=1),
    )
    assert reason == "native_terminal" and agent.model_calls == 2
    assert len(rollout.acts) == 1


def test_complete_response_past_wall_budget_is_never_dispatched(tmp_path):
    now = [0.0]

    class LateClient(ScriptedClient):
        def send(self, prepared, observer=None):
            completion = super().send(prepared, observer)
            if self.calls == 2:
                now[0] = 100.0
            return completion

    agent, rollout, reason = run_agent(
        tmp_path, [START, ACT], budgets=Budgets(max_wall_seconds=50),
        rollout=FakeRollout(done_after=1), clock=lambda: now[0], client_class=LateClient,
    )
    assert reason == "wall_budget" and agent.model_calls == 2
    assert rollout.acts == [] and rollout.finished == "decision_budget"


def test_openai_inflight_expiry_closes_as_wall_failure_then_next_case_runs(tmp_path):
    import time

    from agentbench.episode import classify
    from agentbench.models.client import ChatClient, compact_wire

    profile = ModelProfile(
        name="synthetic", model="synthetic-mimo", base_url="http://127.0.0.1:1/v1",
        transport="sse", timeout_seconds=3600, retries=3,
        max_output_tokens=131072, reasoning_effort="high",
    )
    client = ChatClient(profile, None)
    public = profile.public()
    calls = []

    def synthetic_send(prepared):
        calls.append(1)
        if len(calls) == 2:
            time.sleep(5)
        name = "robodojo_start" if len(calls) in (1, 3) else "robodojo_act"
        arguments = dict(task="stack_bowls") if name == "robodojo_start" else dict(
            observation_path="obs/0", response=dict(request_id="r0")
        )
        value = dict(
            model=profile.model,
            choices=[dict(
                message=dict(role="assistant", tool_calls=[dict(
                    id=f"synthetic-{len(calls)}", type="function",
                    function=dict(name=name, arguments=json.dumps(arguments)),
                )]), finish_reason="tool_calls",
            )],
        )
        return value, compact_wire(value), 200

    client._send = synthetic_send
    output = tmp_path / "first/controller"
    output.mkdir(parents=True)
    rollout = FakeRollout(done_after=1)
    with harness_agent(output, client, profile, GOAL, Budgets(max_wall_seconds=0.5)) as agent:
        reason = agent.run(rollout)
    assert reason == "wall_budget" and rollout.acts == []
    assert rollout.finished == "decision_budget" and len(calls) == 2
    assert classify(dict(end_reason=reason, native_success=False)) == ("failure", "wall_budget")
    receipt = json.loads((output / "control_deadline.json").read_text())
    assert receipt["schema"] == "agentbench.control-deadline.v1"
    assert receipt["deadline_monotonic"] - receipt["started_monotonic"] == 0.5
    errors = list((tmp_path / "first/private/controller_context/errors").glob("*.json"))
    assert len(errors) == 1
    assert json.loads(errors[0].read_text())["category"] == "wall_budget"
    assert len(list((tmp_path / "first/private/controller_context/responses").glob("*.json"))) == 1
    output = tmp_path / "next/controller"
    output.mkdir(parents=True)
    next_rollout = FakeRollout(done_after=1)
    with harness_agent(output, client, profile, GOAL, Budgets(max_model_turns=2)) as next_agent:
        next_reason = next_agent.run(next_rollout)
    assert next_reason == "native_terminal" and len(next_rollout.acts) == 1
    assert profile.public() == public and len(calls) == 4
