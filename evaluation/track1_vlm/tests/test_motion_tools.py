"""Exercise the real tool lifecycle against a deterministic one-ACK robot RPC."""

import copy
import json
from collections import Counter

import numpy as np
import pytest

from agentbench.compat import load
from agentbench.motion_tools import (
    DEFAULT_MOTION_CONFIG,
    MOTION_VERSION,
    QUATERNION_ADAPTER_VERSION,
    motion_config,
    motion_prompt,
    motion_tool_spec,
    motion_tools_class,
)
from agentbench.resources import BudgetExceeded


class RobotRPC:
    """A measured robot servo; no scene objects, task planner or reward service."""

    def __init__(self, *, speed=1.0, terminal_tick=None):
        self.positions = np.array([[0.0, 0.0, 0.0], [0.0, 0.2, 0.0]])
        self.quaternions = np.array([[1.0, 0.0, 0.0, 0.0]] * 2)
        self.states = np.zeros(14, np.float32)
        self.states[[6, 13]] = 1
        self.speed = speed
        self.tick = 0
        self.terminal_tick = terminal_tick
        self.calls = []
        self.targets = []
        self.reads_at_tick = Counter()
        self.on_observe = None

    def observation(self):
        self.reads_at_tick[self.tick] += 1
        if self.on_observe:
            self.on_observe(self)
        return dict(
            states=self.states.copy(),
            eef_positions=self.positions.copy(),
            eef_quaternions_wxyz=self.quaternions.copy(),
            instruction="Stack bowls using observed RGB.",
            remaining_steps=1000 - self.tick,
            **{
                camera: np.zeros((4, 6, 3), np.uint8)
                for camera in ("cam_high", "cam_left_wrist", "cam_right_wrist")
            },
        )

    def request(self, op, **arguments):
        self.calls.append((op, copy.deepcopy(arguments)))
        if op == "metadata":
            return dict(
                task="stack_bowls",
                instruction="Stack bowls.",
                max_episode_steps=1000,
                control_dt=0.04,
            )
        if op == "reset":
            return dict(
                episode_id="robot", step_id=0, metadata={}, initial_state_hash="state"
            )
        if op in ("begin_combination", "switch_control_source"):
            return dict(physical_steps=0)
        assert arguments["episode_id"] == "robot"
        assert arguments["step_id"] == self.tick
        if op == "teacher_observation":
            return self.observation()
        if op == "record_codex_decision":
            # Match the pinned server's old-mode compatibility restriction.
            assert arguments["response"]["mode"] == "eef"
            return dict(decision=arguments["decision"], physical_steps=0)
        if op == "eef_joint_target":
            self.pending_target = copy.deepcopy(arguments["targets"])
            self.targets.append(self.pending_target)
            action = self.states.copy()
            for index, arm in enumerate(("left", "right")):
                action[index * 7 + 6] = float(
                    not self.pending_target[arm]["gripper_closed"]
                )
            return dict(action=action, diagnostics={"method": "test_robot_servo"})
        if op == "chunk_step":
            actions = np.asarray(arguments["actions"])
            assert actions.shape == (1, 14)
            self.states = actions[0].copy()
            for index, arm in enumerate(("left", "right")):
                target = self.pending_target[arm]
                delta = np.asarray(target["position"]) - self.positions[index]
                distance = np.linalg.norm(delta)
                self.positions[index] += delta * min(
                    1, self.speed / max(distance, 1e-12)
                )
                self.quaternions[index] = target["quaternion_wxyz"]
            self.tick += 1
            terminal = self.terminal_tick == self.tick
            return dict(
                step_id=self.tick,
                steps=[
                    dict(
                        valid=True,
                        step_id=self.tick,
                        executed_action=self.states.copy(),
                        obs=dict(states=self.states.copy()),
                        terminated=terminal,
                        truncated=False,
                        success=terminal,
                    )
                ],
            )
        if op == "finish_pilot":
            return dict(
                episode_id="robot",
                step_id=self.tick,
                terminated=self.tick == self.terminal_tick,
                truncated=False,
                success=self.tick == self.terminal_tick,
                reason=arguments["reason"],
            )
        raise AssertionError(op)


@pytest.fixture
def native_tools():
    pytest.importorskip("scipy")
    pytest.importorskip("msgpack")
    return load("hybrid_rollout.robodojo.robodojo_server.gpt_only_client").GPTOnlyTools


def rollout(tmp_path, native_tools, *, rpc=None, guard=None, config=None):
    rpc = rpc or RobotRPC()
    cls = motion_tools_class(native_tools, config or {}, resource_guard=guard)
    tools = cls(
        tmp_path,
        "stack_bowls",
        host_managed_output_dir=True,
        max_decisions=0,
        rpc_factory=lambda *args, **kwargs: rpc,
    )
    tools.start(task="stack_bowls")
    return tools, rpc


def target(x=0.0, *, right_x=0.0, closed=False):
    return dict(
        left=dict(
            position=[x, 0.0, 0.0], quaternion_wxyz=[1, 0, 0, 0], gripper_closed=closed
        ),
        right=dict(
            position=[right_x, 0.2, 0.0],
            quaternion_wxyz=[1, 0, 0, 0],
            gripper_closed=False,
        ),
    )


def command(tools, mode="eef", *, steps=50, route=None):
    route = route or [target(0.04)]
    response = dict(
        request_id=tools.request["request_id"],
        mode=mode,
        steps=steps,
        reason="Move above the visible bowl using a short explicit route.",
    )
    response["waypoints" if mode == "waypoints" else "target"] = (
        route if mode == "waypoints" else route[0]
    )
    return dict(observation_path=str(tools.observation_path), response=response)


def read(tmp_path, name):
    return json.loads((tmp_path / name).read_text())


def test_shared_schema_prompt_and_start_metadata_match_config(tmp_path, native_tools):
    cfg = dict(max_command_steps=25, max_waypoints=3)
    spec = motion_tool_spec(cfg)
    response = spec["inputSchema"]["properties"]["response"]["properties"]
    assert response["steps"]["maximum"] == 25
    assert response["waypoints"]["maxItems"] == 3
    assert "output_dir" not in spec["inputSchema"]["properties"]
    assert "output_dir" in motion_tool_spec(cfg, False)["inputSchema"]["properties"]
    assert "1..25" in motion_prompt(cfg) and "grasp or task success" in motion_prompt(
        cfg
    )
    tools, _ = rollout(tmp_path, native_tools, config=cfg)
    run = read(tmp_path, "run.json")
    assert run["action_horizon"] == 25 and run["motion_protocol"] == MOTION_VERSION
    assert tools.request["motion_configuration"] == motion_config(cfg)
    assert "waypoints" in tools.next_call()["response"]


@pytest.mark.parametrize(
    "cfg",
    [
        dict(unknown=2),
        dict(max_waypoints=0),
        dict(settle_steps=0),
        dict(max_command_steps=True),
        dict(position_tolerance_m=0.1),
        dict(rotation_tolerance_rad=float("nan")),
    ],
)
def test_invalid_motion_configuration_fails_before_lifecycle(cfg):
    with pytest.raises(ValueError):
        motion_config(cfg)


def test_reached_requires_two_measured_acks_and_stops_early(tmp_path, native_tools):
    tools, rpc = rollout(tmp_path, native_tools, rpc=RobotRPC(speed=0.01))
    packet = tools.act(**command(tools, route=[target(0.025)]))
    assert rpc.tick == 4  # Enter tolerance after control3, confirm at control4.
    tracking = read(tmp_path, "tracking_000.json")
    assert tracking["stop_reason"] == "reached"
    assert tracking["segments"][0]["settled_controls"] == 2
    assert tracking["grasp_success_inferred"] is False
    assert packet["step_id"] == 4
    with np.load(tmp_path / "execution_000.npz", allow_pickle=False) as execution:
        assert execution["actions"].shape == execution["states"].shape == (4, 14)
    assert len(rpc.targets) == 4  # Recompute robot-only proposal every ACK.


def test_both_arms_must_reach_before_return(tmp_path, native_tools):
    tools, rpc = rollout(tmp_path, native_tools, rpc=RobotRPC(speed=0.01))
    tools.act(**command(tools, route=[target(0.0, right_x=0.04)]))
    assert rpc.tick == 5
    assert read(tmp_path, "tracking_000.json")["stop_reason"] == "reached"


def test_waypoints_are_ordered_and_share_one_command_budget(tmp_path, native_tools):
    tools, rpc = rollout(tmp_path, native_tools)
    tools.act(
        **command(
            tools,
            "waypoints",
            steps=5,
            route=[target(0.04), target(0.08), target(0.12)],
        )
    )
    assert rpc.tick == 5
    assert [row["left"]["position"][0] for row in rpc.targets] == [
        0.04,
        0.04,
        0.08,
        0.08,
        0.12,
    ]
    tracking = read(tmp_path, "tracking_000.json")
    assert [row["executed_steps"] for row in tracking["segments"]] == [2, 2, 1]
    assert tracking["stop_reason"] == "command_budget"
    envelope = next(
        args["response"] for op, args in rpc.calls if op == "record_codex_decision"
    )
    assert envelope["motion_mode"] == "waypoints"
    assert len(envelope["motion_response"]["waypoints"]) == 3


@pytest.mark.parametrize(
    "change",
    [
        "stale",
        "far_final",
        "bad_quaternion",
        "missing_arm",
        "early_gripper",
        "too_many",
        "bad_steps",
        "wrong_field",
    ],
)
def test_entire_invalid_route_executes_nothing(tmp_path, native_tools, change):
    tools, rpc = rollout(tmp_path, native_tools)
    arguments = command(tools, "waypoints", route=[target(0.04), target(0.08)])
    response = arguments["response"]
    if change == "stale":
        response["request_id"] = "old"
    elif change == "far_final":
        response["waypoints"][-1]["left"]["position"][0] = 0.12
    elif change == "bad_quaternion":
        response["waypoints"][-1]["right"]["quaternion_wxyz"] = [2, 0, 0, 0]
    elif change == "missing_arm":
        response["waypoints"][-1].pop("right")
    elif change == "early_gripper":
        response["waypoints"][0]["left"]["gripper_closed"] = True
    elif change == "too_many":
        response["waypoints"] = [target()] * 5
    elif change == "bad_steps":
        response["steps"] = 51
    else:
        response["target"] = target()
    with pytest.raises(load("hybrid_rollout.robodojo.io").InputError):
        tools.act(**arguments)
    assert rpc.tick == 0
    assert not any(
        op in ("chunk_step", "record_codex_decision", "eef_joint_target")
        for op, _ in rpc.calls
    )
    assert tools.history == []
    assert not (tmp_path / "response_000.json").exists()


def test_activation_drift_stops_without_repair_and_preserves_prior_acks(
    tmp_path, native_tools
):
    rpc = RobotRPC()

    def drift(state):
        if state.tick == 2 and state.reads_at_tick[2] == 2:
            state.positions[0, 0] = 0

    rpc.on_observe = drift
    tools, rpc = rollout(tmp_path, native_tools, rpc=rpc)
    packet = tools.act(
        **command(tools, "waypoints", route=[target(0.04), target(0.08)])
    )
    assert rpc.tick == 2 and len(rpc.targets) == 2
    tracking = read(tmp_path, "tracking_000.json")
    assert tracking["stop_reason"] == "segment_boundary"
    assert tracking["segments"][-1]["executed_steps"] == 0
    assert read(tmp_path, "history.json")[0]["executed_steps"] == 2
    assert read(tmp_path, "observations/001/observation.json")["step_id"] == 2
    assert packet["rollout_finished"] is False


def test_arrival_tolerance_does_not_repair_next_segment_or_abort_episode(
    tmp_path, native_tools
):
    rpc = RobotRPC()

    def stop_short(state):
        # The measured first pose is inside3mm arrival tolerance, but leaves the
        # next declared5cm segment2mm outside its actual activation bound.
        if state.tick in (1, 2):
            state.positions[0, 0] = 0.048

    rpc.on_observe = stop_short
    tools, rpc = rollout(tmp_path, native_tools, rpc=rpc)
    packet = tools.act(
        **command(tools, "waypoints", route=[target(0.05), target(0.10)])
    )
    tracking = read(tmp_path, "tracking_000.json")
    assert rpc.tick == 2 and len(rpc.targets) == 2
    assert tracking["stop_reason"] == "segment_boundary"
    assert tracking["segments"][0]["reached"]
    assert tracking["segments"][1]["activation_errors"]["left"][
        "position_error_m"
    ] == pytest.approx(0.052)
    assert not packet["rollout_finished"]


@pytest.mark.parametrize("mode", ["eef", "waypoints"])
@pytest.mark.parametrize("rounding_m", [57e-9, 67e-9, 1e-6])
def test_micrometer_segment_rounding_keeps_exact_model_coordinates(
    mode, rounding_m, tmp_path, native_tools
):
    tools, rpc = rollout(tmp_path, native_tools)
    route = (
        [target(0.05 + rounding_m)]
        if mode == "eef"
        else [target(0.04), target(0.09 + rounding_m)]
    )
    arguments = command(tools, mode, route=route)
    original = copy.deepcopy(arguments)
    tools.act(**arguments)
    assert arguments == original
    assert rpc.tick == (2 if mode == "eef" else 4)
    assert rpc.targets[-1]["left"]["position"] == route[-1]["left"]["position"]
    saved = read(tmp_path, "response_000.json")
    assert saved["waypoints" if mode == "waypoints" else "target"] == (
        original["response"]["waypoints" if mode == "waypoints" else "target"]
    )
    policy = read(tmp_path, "tracking_000.json")["segment_bound_rounding"]
    assert policy["translation_tolerance_m"] == 1e-6
    assert policy["rotation_tolerance_rad"] == 1e-9
    assert policy["targets_changed"] is False
    assert tools.request["segment_bound_rounding"] == policy


@pytest.mark.parametrize("mode", ["eef", "waypoints"])
@pytest.mark.parametrize("excess_m", [1.0001e-6, 5e-6, 0.001])
def test_segment_beyond_micrometer_rounding_is_rejected_before_any_execution(
    mode, excess_m, tmp_path, native_tools
):
    tools, rpc = rollout(tmp_path, native_tools)
    route = (
        [target(0.05 + excess_m)]
        if mode == "eef"
        else [target(0.04), target(0.09 + excess_m)]
    )
    with pytest.raises(load("hybrid_rollout.robodojo.io").PhysicalActionInputError):
        tools.act(**command(tools, mode, route=route))
    assert rpc.tick == 0
    assert tools.history == [] and not rpc.targets
    assert not any(op == "record_codex_decision" for op, _ in rpc.calls)


@pytest.mark.parametrize("activation_drift_m,executed", [(67e-9, 4), (2e-6, 2)])
def test_same_rounding_policy_rechecks_actual_waypoint_activation_pose(
    activation_drift_m, executed, tmp_path, native_tools
):
    rpc = RobotRPC()

    def stop_short(state):
        if state.tick == 2 and state.reads_at_tick[2] == 2:
            state.positions[0, 0] = 0.04 - activation_drift_m

    rpc.on_observe = stop_short
    tools, rpc = rollout(tmp_path, native_tools, rpc=rpc)
    tools.act(**command(tools, "waypoints", route=[target(0.04), target(0.09)]))
    assert rpc.tick == executed
    tracking = read(tmp_path, "tracking_000.json")
    assert tracking["stop_reason"] == (
        "reached" if executed == 4 else "segment_boundary"
    )
    assert tracking["segments"][1]["target"]["left"]["position"] == [0.09, 0.0, 0.0]


@pytest.mark.parametrize("angular_excess,accepted", [(5e-10, True), (2e-9, False)])
def test_translation_rounding_does_not_expand_rotation_bounds(
    angular_excess, accepted, tmp_path, native_tools
):
    tools, rpc = rollout(tmp_path, native_tools)
    goal = target()
    angle = DEFAULT_MOTION_CONFIG["max_segment_rotation_rad"] + angular_excess
    goal["left"]["quaternion_wxyz"] = [np.cos(angle / 2), np.sin(angle / 2), 0, 0]
    if accepted:
        tools.act(**command(tools, route=[goal]))
        assert rpc.tick == 2
    else:
        with pytest.raises(load("hybrid_rollout.robodojo.io").PhysicalActionInputError):
            tools.act(**command(tools, route=[goal]))
        assert rpc.tick == 0


def test_gripper_change_requires_feedback_within_five_acks(tmp_path, native_tools):
    tools, rpc = rollout(tmp_path, native_tools)
    tools.act(**command(tools, route=[target(0.04, closed=True)]))
    assert rpc.tick == 5
    assert read(tmp_path, "tracking_000.json")["stop_reason"] == "gripper_boundary"
    assert read(tmp_path, "history.json")[0]["native_success"] is False


def test_final_waypoint_can_change_gripper_but_cannot_continue(tmp_path, native_tools):
    tools, rpc = rollout(tmp_path, native_tools)
    tools.act(
        **command(tools, "waypoints", route=[target(0.04), target(0.08, closed=True)])
    )
    tracking = read(tmp_path, "tracking_000.json")
    assert rpc.tick == 7
    assert [row["executed_steps"] for row in tracking["segments"]] == [2, 5]
    assert tracking["stop_reason"] == "gripper_boundary"


def test_hold_preserves_duration_even_at_target(tmp_path, native_tools):
    tools, rpc = rollout(tmp_path, native_tools)
    tools.act(**command(tools, "hold", steps=12, route=[target()]))
    assert rpc.tick == 12
    assert read(tmp_path, "tracking_000.json")["stop_reason"] == "hold_complete"


def test_long_gripper_changing_hold_is_rejected_before_any_acks(tmp_path, native_tools):
    tools, rpc = rollout(tmp_path, native_tools)
    with pytest.raises(load("hybrid_rollout.robodojo.io").PhysicalActionInputError):
        tools.act(**command(tools, "hold", steps=12, route=[target(closed=True)]))
    assert rpc.tick == 0


@pytest.mark.parametrize("mode", ["eef", "waypoints", "hold"])
def test_native_terminal_precedes_resource_expiry(tmp_path, native_tools, mode):
    rpc = RobotRPC(terminal_tick=3)

    class Guard:
        def check_execution(self):
            if rpc.tick >= 3:
                raise BudgetExceeded("wall_time")

    tools, rpc = rollout(tmp_path, native_tools, rpc=rpc, guard=Guard())
    packet = tools.act(
        **command(tools, mode, steps=3, route=[target(0.04, closed=True)])
    )
    assert rpc.tick == 3 and packet["rollout_finished"]
    assert packet["result"]["success"]
    assert read(tmp_path, "tracking_000.json")["stop_reason"] == "native_terminal"


def test_resource_expiry_keeps_partial_acks_and_reraises(tmp_path, native_tools):
    rpc = RobotRPC(speed=0.001)

    class Guard:
        def check_execution(self):
            if rpc.tick >= 3:
                raise BudgetExceeded("wall_time")

    tools, rpc = rollout(tmp_path, native_tools, rpc=rpc, guard=Guard())
    with pytest.raises(BudgetExceeded, match="wall_time"):
        tools.act(**command(tools))
    assert rpc.tick == 3
    assert read(tmp_path, "tracking_000.json")["stop_reason"] == "resource_budget"
    assert read(tmp_path, "history.json")[0]["executed_steps"] == 3
    assert read(tmp_path, "progress.json")["step_id"] == 3
    with np.load(tmp_path / "execution_000.npz", allow_pickle=False) as execution:
        assert execution["actions"].shape == (3, 14)
    assert tools.request["step_id"] == 3


def test_expired_before_execution_does_not_issue_even_one_physical_ack(
    tmp_path, native_tools
):
    class Guard:
        def check_execution(self):
            raise BudgetExceeded("wall_time")

    tools, rpc = rollout(tmp_path, native_tools, guard=Guard())
    with pytest.raises(BudgetExceeded):
        tools.act(**command(tools))
    assert rpc.tick == 0 and not rpc.targets
    assert read(tmp_path, "tracking_000.json")["executed_steps"] == 0
    with np.load(tmp_path / "execution_000.npz", allow_pickle=False) as execution:
        assert execution["actions"].shape == (0, 14)


def test_malformed_measured_pose_is_not_an_action_rejection(tmp_path, native_tools):
    tools, rpc = rollout(tmp_path, native_tools)
    rpc.quaternions[0] = [0, 0, 0, 0]
    with pytest.raises(RuntimeError, match="Malformed measured"):
        tools.act(**command(tools))
    assert rpc.tick == 0 and tools.history == []


def test_default_configuration_is_not_mutated_by_callers():
    cfg = motion_config()
    cfg["max_waypoints"] = 1
    assert motion_config() == DEFAULT_MOTION_CONFIG


@pytest.mark.parametrize("mode", ["eef", "waypoints", "hold"])
def test_near_unit_rounding_is_normalized_and_original_response_is_retained(
    tmp_path, native_tools, mode
):
    tools, rpc = rollout(tmp_path, native_tools)
    rpc.quaternions[:] = [2**-0.5, 0, 0, 2**-0.5]
    route = [target(0.01)]
    for arm in ("left", "right"):
        route[0][arm]["quaternion_wxyz"] = [0.707, 0, 0, 0.707]
    arguments = command(tools, mode, steps=3, route=route)
    original = copy.deepcopy(arguments)
    tools.act(**arguments)
    assert arguments == original  # Never mutate the model's supplied command.
    assert rpc.tick > 0
    for executed in rpc.targets:
        for arm in ("left", "right"):
            assert np.linalg.norm(executed[arm]["quaternion_wxyz"]) == pytest.approx(
                1.0
            )
            assert executed[arm]["position"] == route[0][arm]["position"]
            assert executed[arm]["gripper_closed"] == route[0][arm]["gripper_closed"]
    response = read(tmp_path, "response_000.json")
    raw = response["waypoints"][0] if mode == "waypoints" else response["target"]
    assert raw["left"]["quaternion_wxyz"] == [0.707, 0, 0, 0.707]
    receipt = read(tmp_path, "tracking_000.json")["quaternion_adapter"]
    assert receipt["version"] == QUATERNION_ADAPTER_VERSION
    assert receipt["position_route_gripper_changed"] is False
    assert receipt["targets"][0]["original_norm"] == pytest.approx(0.9998489885977782)
    assert np.linalg.norm(
        receipt["targets"][0]["executed_quaternion_wxyz"]
    ) == pytest.approx(1.0)
    assert (
        read(tmp_path, "run.json")["quaternion_adapter"]["version"]
        == QUATERNION_ADAPTER_VERSION
    )


@pytest.mark.parametrize(
    "quaternion", [[1.01, 0, 0, 0], [0, 0, 0, 0], [float("nan"), 0, 0, 0]]
)
def test_invalid_nonunit_or_zero_quaternions_still_execute_nothing(
    tmp_path, native_tools, quaternion
):
    tools, rpc = rollout(tmp_path, native_tools)
    waypoint = target(0.01)
    waypoint["left"]["quaternion_wxyz"] = quaternion
    with pytest.raises(load("hybrid_rollout.robodojo.io").InputError):
        tools.act(**command(tools, route=[waypoint]))
    assert rpc.tick == 0 and not rpc.targets
    assert not (tmp_path / "response_000.json").exists()


@pytest.mark.parametrize("violation", ["translation", "rotation"])
def test_quaternion_adapter_never_repairs_segment_bounds(
    tmp_path, native_tools, violation
):
    tools, rpc = rollout(tmp_path, native_tools)
    waypoint = target(0.06 if violation == "translation" else 0.01)
    if violation == "translation":
        # Same orientation as the measured identity, with near-unit norm.
        waypoint["left"]["quaternion_wxyz"] = [0.9995, 0, 0, 0]
    else:
        # Near-unit representation of a0.4rad rotation, above the unchanged.35cap.
        waypoint["left"]["quaternion_wxyz"] = (
            np.array([np.cos(0.2), np.sin(0.2), 0, 0]) * 0.9995
        ).tolist()
    with pytest.raises(load("hybrid_rollout.robodojo.io").PhysicalActionInputError):
        tools.act(**command(tools, route=[waypoint]))
    assert rpc.tick == 0 and not rpc.targets


def test_public_observation_only_exposes_whitelisted_resource_counters(
    tmp_path, native_tools
):
    class Guard:
        config = dict(max_requests=40, private_rate_path="must-not-leak")

        def summary(self):
            return dict(
                requests_dispatched=5,
                responses_received=5,
                elapsed_seconds=12,
                remaining_seconds=1788,
                accounted_input_tokens=1000,
                accounted_output_tokens=100,
                cost_status="unknown",
                config_path="private/secret",
                snapshots_path="private/snapshots",
                provider_private_fact="do-not-expose",
            )

    tools, _ = rollout(tmp_path, native_tools, guard=Guard())
    public = read(tmp_path, "observations/000/observation.json")["episode_resources"]
    assert public["max_requests"] == 40 and public["remaining_requests"] == 35
    assert set(public) == {
        "requests_dispatched",
        "responses_received",
        "elapsed_seconds",
        "remaining_seconds",
        "accounted_input_tokens",
        "accounted_output_tokens",
        "cost_status",
        "max_requests",
        "remaining_requests",
    }
    assert tools.request["episode_resources"] == public
