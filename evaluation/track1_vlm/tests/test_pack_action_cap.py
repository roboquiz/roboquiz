"""Future Pack caps use real GoalTools ACK guards, without native/model calls."""
import contextlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from agentbench.episode import classify
from agentbench.sim.session import SimSession, SimUnavailable, control_goal_config, load_harness
from test_goal_tools import GoalRPC, command

PACK = "pack_mixed_objects_into_box_v1"


def test_only_exact_pack_task_gets_the_1500_effective_limit():
    goal = load_harness()["goal_control"]
    metadata = {"task": PACK, "max_episode_steps": 1_000_000}
    before = dict(metadata)
    assert control_goal_config(goal, metadata)["native_control_step_limit"] == 1500
    assert metadata == before
    for task in ["stack_bowls", PACK + "_other", None]:
        assert control_goal_config(goal, {"task": task, "max_episode_steps": 1_000_000})["native_control_step_limit"] == 1_000_000
    assert control_goal_config(goal, {"task": PACK, "max_episode_steps": 800})["native_control_step_limit"] == 800
    assert control_goal_config(goal, {"task": PACK, "max_episode_steps": 150})["max_command_steps"] == 150


@pytest.mark.parametrize("value", [None, 0, -1, True, 1500.0, "1500"])
def test_invalid_native_metadata_is_rejected_before_selecting_cap(value):
    with pytest.raises(SimUnavailable, match="native_step_limit_missing"):
        control_goal_config(load_harness()["goal_control"], {"task": PACK, "max_episode_steps": value})


class PackRPC(GoalRPC):
    def __init__(self, *, terminal_tick=None):
        super().__init__(terminal_tick=terminal_tick)
        self.closed = False

    def observation(self):
        value = super().observation()
        value["remaining_steps"] = 1_000_000 - self.tick
        return value

    def request(self, op, **arguments):
        if op == "metadata":
            return {"task": PACK, "instruction": "Pack objects.", "max_episode_steps": 1_000_000, "control_dt": 0.04}
        result = super().request(op, **arguments)
        if op == "goal_capabilities":
            result["remaining_steps"] = 1_000_000 - self.tick
        return result

    def close(self):
        self.closed = True


def execute_future_pack(tmp_path, *, terminal_tick=None):
    pytest.importorskip("scipy")
    pytest.importorskip("msgpack")
    rpc = PackRPC(terminal_tick=terminal_tick)
    session = SimSession.__new__(SimSession)
    session.runtime_purpose = "policy"
    session.harness = load_harness()
    session.metadata = rpc.request("metadata")
    session.case = SimpleNamespace(task_name=PACK, reset_seed=0)
    session.reset = {"episode_id": "robot", "step_id": 0, "metadata": {}, "initial_state_hash": "state"}
    session.client = rpc
    session.port = 12345
    captured = {}

    class Agent:
        prompt_sha256 = "test-no-model"

        def run(self, rollout):
            rollout.start(task=PACK)
            packet = None
            for _ in range(8):
                packet = rollout.act(**command(rollout, "hold", steps=200))
                if packet.get("rollout_finished"):
                    break
            captured["packet"] = packet
            native_success = rpc.tick == terminal_tick
            native = {
                "complete": native_success,
                "native_success": True if native_success else None,
                "native_score": 1.0 if native_success else None,
                "status": "native_completed" if native_success else "budget_censored",
                "native_control_steps": rpc.tick,
                "native_step_limit": 1_000_000,
                "reason": "terminal" if native_success else "decision_budget",
            }
            (tmp_path / "sim").mkdir()
            (tmp_path / "sim/evaluation_outcome.json").write_text(json.dumps(native))
            return "native_terminal" if native_success else "decision_budget"

        def summary(self):
            return {"model_calls": 0}

        def persist_rejection_statistics(self):
            pass

    def make_agent(output, goal):
        captured["goal"] = goal
        return contextlib.nullcontext(Agent())

    result = session.run_control(None, tmp_path, make_agent)
    return result, rpc, captured


def test_future_pack_stops_at_1500_single_native_acks_and_seals_as_failure(tmp_path):
    result, rpc, captured = execute_future_pack(tmp_path)
    actions = [arguments for op, arguments in rpc.calls if op == "chunk_step"]
    assert rpc.tick == len(actions) == 1500
    assert [x["step_id"] for x in actions] == list(range(1500))
    assert all(np.asarray(x["actions"]).shape == (1, 14) for x in actions)
    assert captured["packet"]["rollout_finished"]
    assert result["end_reason"] == "action_budget"
    assert classify(result) == ("failure", "action_budget")
    assert result["native_success"] is None and result["native_complete"] is False
    assert result["native_step_limit"] == result["native_original_step_limit"] == 1_000_000
    assert result["user_action_step_limit"] == 1500
    assert result["goal_config"]["native_control_step_limit"] == 1500
    receipt = json.loads((tmp_path / "controller/user_action_step_limit.json").read_text())
    assert receipt["user_action_step_limit"] == 1500
    assert receipt["native_original_step_limit"] == 1_000_000
    assert receipt["effective_action_step_limit"] == 1500
    assert receipt["counts_as_episode_failure_on_exhaustion"] is True
    budget = json.loads((tmp_path / "controller/goal_native_budget.json").read_text())
    assert budget["acknowledged_native_control_steps"] == 1500
    assert budget["counts_as_native_task_failure"] is False
    assert rpc.closed


def test_native_success_at_exactly_1500_precedes_operator_budget_failure(tmp_path):
    result, rpc, captured = execute_future_pack(tmp_path, terminal_tick=1500)
    assert rpc.tick == 1500 and captured["packet"]["rollout_finished"]
    assert result["native_success"] is True and result["native_complete"] is True
    assert result["end_reason"] == "native_terminal"
    assert classify(result) == ("success", "native_success")
    assert not (tmp_path / "controller/goal_native_budget.json").exists()
