import json

import pytest

from agentbench.sim import (
    SimUnavailable,
    control_goal_config,
    gpu_check,
    read_native_outcome,
)
from agentbench.sim.session import PreparedRPC, load_harness

LISTING = "0, GPU-a\n1, GPU-b\n"
APPS = "GPU-b, 1234\n"


def test_gpu_check_free_occupied_shared_missing():
    assert gpu_check(0, LISTING, APPS)["shared"] is False
    with pytest.raises(SimUnavailable, match="gpu_occupied"):
        gpu_check(1, LISTING, APPS)
    assert gpu_check(1, LISTING, APPS, allow_shared=True)["other_pids"] == ["1234"]
    with pytest.raises(SimUnavailable, match="gpu_missing"):
        gpu_check(7, LISTING, APPS)


def test_goal_limit_comes_from_robodojo_step_limit():
    harness = load_harness()
    goal = control_goal_config(harness["goal_control"], dict(max_episode_steps=800))
    assert goal["native_control_step_limit"] == 800 and goal["max_command_steps"] == 200
    short = control_goal_config(harness["goal_control"], dict(max_episode_steps=150))
    assert short["max_command_steps"] == 150
    with pytest.raises(SimUnavailable, match="native_step_limit_missing"):
        control_goal_config(harness["goal_control"], {})


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def test_native_outcome_success_and_budget_stop(tmp_path):
    write(
        tmp_path / "a/sim/evaluation_outcome.json",
        dict(
            complete=True,
            native_success=True,
            native_score=1.0,
            status="native_completed",
            native_control_steps=412,
            native_step_limit=800,
            reason="terminal",
        ),
    )
    result = read_native_outcome(tmp_path / "a")
    assert result["native_success"] is True and result["native_progress_score"] == 1.0
    write(
        tmp_path / "b/sim/evaluation_outcome.json",
        dict(
            complete=False,
            native_success=None,
            native_score=None,
            status="budget_censored",
            native_control_steps=37,
            native_step_limit=800,
            reason="decision_budget",
        ),
    )
    write(
        tmp_path / "b/private/sim_trace/step-000037.json",
        dict(native_progress_score=0.4),
    )
    result = read_native_outcome(tmp_path / "b")
    assert result["native_success"] is None and result["native_progress_score"] == 0.4
    assert read_native_outcome(tmp_path / "missing")["native_outcome_present"] is False


def test_prepared_rpc_adopts_once():
    class Client:
        closed = False

        def request(self, op, **arguments):
            return ("forwarded", op)

        def close(self):
            self.closed = True

    client = Client()
    rpc = PreparedRPC(
        client, dict(max_episode_steps=800), dict(episode_id="e"), seed=121
    )
    assert rpc.request("metadata") == dict(max_episode_steps=800)
    assert rpc.request(
        "reset", seed=121, source="gpt_eef", policy_version="gpt_only"
    ) == dict(episode_id="e")
    with pytest.raises(ValueError, match="exactly once"):
        rpc.request("reset", seed=121, source="gpt_eef", policy_version="gpt_only")
    assert rpc.request("act") == ("forwarded", "act")
    rpc.close()
    assert client.closed
    with pytest.raises(RuntimeError, match="closed"):
        rpc.request("metadata")


def test_wait_for_free_gpu_waits_while_busy_and_never_shares():
    from agentbench.sim.session import SimUnavailable, wait_for_free_gpu

    tables = iter([(LISTING, APPS), (LISTING, APPS), (LISTING, "")])
    sleeps, logs, now = [], [], iter([0, 75])
    waited = wait_for_free_gpu(
        1,
        reader=lambda: next(tables),
        sleep=sleeps.append,
        clock=lambda: next(now),
        poll_seconds=30,
        log=logs.append,
    )
    assert sleeps == [30, 30] and waited == 75
    assert "gpu_occupied" in logs[0] and logs[-1] == "    GPU 1 free after 75s"
    # A free card returns at once; a missing card is still an error.
    assert wait_for_free_gpu(0, reader=lambda: (LISTING, APPS), sleep=sleeps.append) >= 0
    with pytest.raises(SimUnavailable, match="gpu_missing"):
        wait_for_free_gpu(7, reader=lambda: (LISTING, APPS), sleep=sleeps.append)
