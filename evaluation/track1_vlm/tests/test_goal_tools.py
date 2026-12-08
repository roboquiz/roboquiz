"""Exercise shared goal execution against a deterministic single-owner robot."""

import copy
import json

import numpy as np
import pytest

from agentbench.compat import load
from agentbench.goal_tools import (
    DEFAULT_GOAL_CONFIG,
    GOAL_VERSION,
    goal_config,
    goal_prompt,
    goal_tool_spec,
    goal_tools_class,
)
from agentbench.resources import BudgetExceeded


class GoalRPC:
    """Plans are robot-only data; exactly one physical tick per chunk ACK."""

    def __init__(
        self,
        *,
        outcomes=(),
        terminal_tick=None,
        lost_ack_tick=None,
        tcp_offset=None,
        gripper_response_fraction=1.0,
        physical_gripper_response_fraction=None,
    ):
        self.states = np.zeros(14, np.float32)
        self.states[[6, 13]] = 1
        self.states[8] = 0.2
        self.positions = np.array([[0.0, 0.0, 0.0], [0.0, 0.2, 0.0]])
        self.quaternions = np.array([[1.0, 0.0, 0.0, 0.0]] * 2)
        self.tick = 0
        self.calls = []
        self.plans = []
        self.outcomes = list(outcomes)
        self.terminal_tick = terminal_tick
        self.lost_ack_tick = lost_ack_tick
        self.pose_map = {}
        self.tcp_offset = tcp_offset
        self.gripper_response_fraction = gripper_response_fraction
        self.physical_gripper_response_fraction = (
            gripper_response_fraction
            if physical_gripper_response_fraction is None
            else physical_gripper_response_fraction
        )
        self.gripper_commands = np.ones(2)
        self.measured_openings = np.ones(2)
        self.gripper_sources = {
            arm: dict(source="initial_native_joint_pos_target", step_id=0)
            for arm in ("left", "right")
        }

    def observation(self):
        return dict(
            states=self.states.copy(),
            eef_positions=self.positions.copy(),
            eef_quaternions_wxyz=self.quaternions.copy(),
            instruction="Stack bowls.",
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
        assert arguments["episode_id"] == "robot"
        assert arguments["step_id"] == self.tick
        if op in ("begin_combination", "switch_control_source"):
            return dict(physical_steps=0)
        if op == "teacher_observation":
            return self.observation()
        if op == "goal_capabilities":
            return dict(
                schema="agentbench.goal-capabilities.v1",
                pose_frame="tcp" if self.tcp_offset is not None else "link6",
                supported_pose_frames=(
                    ["link6", "tcp"] if self.tcp_offset is not None else ["link6"]
                ),
                arms={
                    arm: dict(
                        calibration=(
                            dict(
                                available=True,
                                position_in_link6=list(self.tcp_offset),
                                quaternion_wxyz_in_link6=[1, 0, 0, 0],
                            )
                            if self.tcp_offset is not None
                            else dict(available=False)
                        ),
                        measured_gripper_opening_normalized=float(
                            self.measured_openings[index]
                        ),
                        actual_finger_joints_m=[
                            float(self.measured_openings[index] * 0.04)
                        ]
                        * 2,
                        native_drive_target_finger_joints_m=[
                            float(self.states[index * 7 + 6] * 0.04)
                        ]
                        * 2,
                    )
                    for index, arm in enumerate(("left", "right"))
                },
                last_gripper_opening_commands={
                    arm: float(self.gripper_commands[i])
                    for i, arm in enumerate(("left", "right"))
                },
                last_gripper_command_sources=copy.deepcopy(self.gripper_sources),
                control_dt=0.04,
                remaining_steps=1000 - self.tick,
                collision_coverage=dict(dynamic_objects=False),
            )
        if op == "goal_public_observation":
            return dict(
                schema="agentbench.goal-public-observation.v1",
                observation_id=f"robot:{self.tick}",
                episode_id="robot",
                step_id=self.tick,
                coordinate_frame="environment_origin",
                position_unit="m",
                quaternion_order="wxyz",
                cameras={
                    "cam_head": dict(
                        intrinsic_matrix=np.eye(3).tolist(),
                        T_environment_camera_opencv=np.eye(4).tolist(),
                        image_shape_hwc=[4, 6, 3],
                    )
                },
                robot_measured_state={},
                table_plane=dict(offset_m=0),
                embodiment=dict(pose_frame="link6", measured_only=True),
            )
        if op == "record_codex_decision":
            assert arguments["response"]["mode"] == "eef"
            return dict(decision=arguments["decision"], physical_steps=0)
        if op == "goal_plan":
            index = len(self.plans)
            self.plans.append(copy.deepcopy(arguments))
            outcome = self.outcomes.pop(0) if self.outcomes else {}
            if outcome.get("raise"):
                raise outcome["raise"]
            if outcome.get("status") == "rejected":
                return dict(
                    status="rejected",
                    plan_id=None,
                    actions=[],
                    physical_steps=0,
                    start_step_id=self.tick,
                    diagnostics=dict(reason="test_rejection"),
                    **(
                        {"failure_category": outcome["failure_category"]}
                        if "failure_category" in outcome
                        else {}
                    ),
                )
            arm_index = ("left", "right").index(arguments["arm"])
            offset = arm_index * 7
            target = np.asarray(arguments["target_position"], float)
            if arguments["pose_frame"] == "tcp":
                from agentbench.geometry import rotate

                target -= rotate(arguments["quaternion_wxyz"], self.tcp_offset)
            endpoint = self.positions[arm_index] + outcome.get("fraction", 1.0) * (
                target - self.positions[arm_index]
            )
            if outcome.get("stationary"):
                endpoint = self.positions[arm_index].copy()
            actions = []
            for number in range(outcome.get("length", 3)):
                row = self.states.copy()
                row[[6, 13]] = self.gripper_commands
                fraction = (
                    1.0
                    if outcome.get("immediate")
                    else (number + 1) / outcome.get("length", 3)
                )
                row[offset : offset + 3] = self.positions[arm_index] + fraction * (
                    endpoint - self.positions[arm_index]
                )
                if outcome.get("move_unused"):
                    row[7 if arm_index == 0 else 0] += 0.01
                if outcome.get("move_gripper"):
                    row[6] = 0
                q = self.quaternions.copy()
                q[arm_index] = arguments["quaternion_wxyz"]
                self.pose_map[tuple(row.tolist())] = q
                actions.append(row.tolist())
            return dict(
                status="planned",
                plan_id=f"plan-{index}",
                actions=actions,
                physical_steps=0,
                start_step_id=self.tick,
                control_dt=0.04,
                source_dt=0.02,
                diagnostics=dict(method="robot_plan_fixture"),
                collision_coverage=dict(self_collision=True, dynamic_objects=False),
            )
        if op == "eef_joint_target":
            action = self.states.copy()
            quaternions = self.quaternions.copy()
            for index, arm in enumerate(("left", "right")):
                goal = arguments["targets"][arm]
                delta = np.asarray(goal["position"]) - self.positions[index]
                action[index * 7 : index * 7 + 3] = self.positions[index] + delta * min(
                    1, 0.01 / max(np.linalg.norm(delta), 1e-12)
                )
                quaternions[index] = goal["quaternion_wxyz"]
                action[index * 7 + 6] = goal.get(
                    "gripper_opening", float(not goal["gripper_closed"])
                )
            self.pose_map[tuple(action.tolist())] = quaternions
            return dict(action=action, diagnostics=dict(method="robot_dls_fixture"))
        if op == "chunk_step":
            actions = np.asarray(arguments["actions"])
            assert actions.shape == (1, 14)
            issued = actions[0].copy()
            previous_drive = self.states[[6, 13]].copy()
            self.states = issued.copy()
            self.states[[6, 13]] = previous_drive + self.gripper_response_fraction * (
                issued[[6, 13]] - previous_drive
            )
            self.measured_openings += self.physical_gripper_response_fraction * (
                issued[[6, 13]] - self.measured_openings
            )
            self.positions = np.asarray([self.states[:3], self.states[7:10]], float)
            self.quaternions = self.pose_map.get(
                tuple(issued.tolist()), self.quaternions
            ).copy()
            self.tick += 1
            if self.lost_ack_tick == self.tick:
                raise TimeoutError("ACK lost after actual execution")
            self.gripper_commands = issued[[6, 13]].copy()
            self.gripper_sources = {
                arm: dict(source="ack_executed_action", step_id=self.tick)
                for arm in ("left", "right")
            }
            terminal = self.tick == self.terminal_tick
            return dict(
                step_id=self.tick,
                steps=[
                    dict(
                        valid=True,
                        step_id=self.tick,
                        executed_action=issued.copy(),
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


def rollout(tmp_path, native_tools, *, rpc=None, config=None, guard=None):
    rpc = rpc or GoalRPC()
    cls = goal_tools_class(native_tools, config, resource_guard=guard)
    tools = cls(
        tmp_path,
        "stack_bowls",
        host_managed_output_dir=True,
        max_decisions=0,
        rpc_factory=lambda *args, **kwargs: rpc,
    )
    tools.start(task="stack_bowls")
    return tools, rpc


def command(tools, mode="reach", *, position=None, steps=100, arm="left", **extra):
    response = dict(
        request_id=tools.request["request_id"],
        mode=mode,
        arm=arm,
        steps=steps,
        reason="Execute the selected pose from current RGB.",
    )
    if mode in ("reach", "fine"):
        response["position"] = [0.2, 0, 0] if position is None else position
    response.update(extra)
    return dict(observation_path=str(tools.observation_path), response=response)


def read(tmp_path, name):
    return json.loads((tmp_path / name).read_text())


def test_config_schema_and_public_observation_are_consistent(tmp_path, native_tools):
    tools, rpc = rollout(tmp_path, native_tools)
    spec = goal_tool_spec()
    assert (
        spec["inputSchema"]["properties"]["response"]["properties"]["steps"]["maximum"]
        == 200
    )
    assert "output_dir" not in spec["inputSchema"]["properties"]
    assert "output_dir" in goal_tool_spec({}, False)["inputSchema"]["properties"]
    assert "500" in goal_prompt() and "link6" in goal_prompt()
    assert read(tmp_path, "run.json")["goal_protocol"] == GOAL_VERSION
    assert tools.request["goal_configuration"] == DEFAULT_GOAL_CONFIG
    assert tools.public_observations["robot:0"]["table_plane"] == {"offset_m": 0}
    assert tools.embodiment["pose_frame"] == "link6"
    assert not any(op in ("goal_plan", "chunk_step") for op, _ in rpc.calls)


@pytest.mark.parametrize(
    "config",
    [
        dict(unknown=1),
        dict(max_corrections=3),
        dict(max_command_steps=True),
        dict(max_fine_steps=6),
        dict(max_gripper_steps=6),
        dict(settle_steps=0),
        dict(position_tolerance_m=float("nan")),
        dict(max_command_steps=501),
        dict(max_planner_calls_per_episode=2),
    ],
)
def test_invalid_configuration_rejected(config):
    with pytest.raises(ValueError):
        goal_config(config)


def test_reach_allows_far_goal_preserves_other_arm_and_completes_plan_before_settle(
    tmp_path, native_tools
):
    rpc = GoalRPC(outcomes=[dict(length=10, immediate=True)])
    tools, rpc = rollout(tmp_path, native_tools, rpc=rpc)
    original = command(tools, position=[0.4, 0, 0])
    saved = copy.deepcopy(original)
    packet = tools.act(**original)
    assert original == saved
    assert rpc.tick == 12 and tools.tick == 12 and len(rpc.plans) == 1
    tracking = read(tmp_path, "goal_000.json")
    assert tracking["stop_reason"] == "reached"
    assert tracking["settled_controls"] == 2
    assert tracking["resolved_target"]["left"]["quaternion_wxyz"] == [1, 0, 0, 0]
    assert packet["planner_calls_used"] == 1
    with np.load(tmp_path / "execution_000.npz", allow_pickle=False) as data:
        assert data["actions"].shape == data["states"].shape == (12, 14)
        np.testing.assert_array_equal(
            data["actions"][:, 7:],
            np.tile([0, 0.2, 0, 0, 0, 0, 1], (12, 1)).astype(np.float32),
        )
        np.testing.assert_array_equal(data["actions"][:, [6, 13]], 1)
    assert "actions" not in json.dumps(
        packet["previous_result"]["goal_motion"]["plans"]
    )
    assert read(tmp_path, "goal_plans/0000.json")["response"]["actions"]
    assert "robot:12" in tools.public_observations


def test_fallback_stays_on_original_line_and_shares_command_budget(
    tmp_path, native_tools
):
    tools, rpc = rollout(
        tmp_path, native_tools, rpc=GoalRPC(outcomes=[dict(status="rejected")])
    )
    tools.act(**command(tools, position=[0.25, 0, 0]))
    assert len(rpc.plans) == 4
    assert [p["target_position"][0] for p in rpc.plans] == pytest.approx(
        [0.25, 1 / 12, 1 / 6, 0.25]
    )
    assert all(p["target_position"][1:] == [0, 0] for p in rpc.plans)
    tracking = read(tmp_path, "goal_000.json")
    assert tracking["fallback_segments"] == 3
    assert tracking["corrections"] == 0
    assert [p["stage"] for p in tracking["plans"]] == [
        "primary",
        "fallback",
        "fallback",
        "fallback",
    ]
    assert tracking["stop_reason"] == "reached"


def test_fallback_segment_limit_never_clips_or_moves_goal(tmp_path, native_tools):
    tools, rpc = rollout(
        tmp_path, native_tools, rpc=GoalRPC(outcomes=[dict(status="rejected")])
    )
    tools.act(**command(tools, position=[0.9, 0, 0]))
    assert len(rpc.plans) == 1 and rpc.tick == 0
    assert read(tmp_path, "goal_000.json")["stop_reason"] == "fallback_segment_limit"
    assert rpc.plans[0]["target_position"] == [0.9, 0, 0]


def test_two_corrections_keep_exact_same_final_target(tmp_path, native_tools):
    tools, rpc = rollout(
        tmp_path, native_tools, rpc=GoalRPC(outcomes=[dict(fraction=0.5)] * 3)
    )
    tools.act(**command(tools, position=[0.4, 0, 0]))
    tracking = read(tmp_path, "goal_000.json")
    assert tracking["corrections"] == 2 and len(rpc.plans) == 3
    assert [p["target_position"] for p in rpc.plans] == [[0.4, 0, 0]] * 3
    assert tracking["stop_reason"] == "not_reached" and rpc.tick == 9
    assert tracking["last_errors"]["position_error_m"] == pytest.approx(0.05, abs=1e-6)


def test_command_ceiling_covers_primary_and_corrections_without_extra_planning(
    tmp_path, native_tools
):
    tools, rpc = rollout(
        tmp_path, native_tools, rpc=GoalRPC(outcomes=[dict(fraction=0.5)] * 3)
    )
    tools.act(**command(tools, steps=4))
    assert rpc.tick == 4 and len(rpc.plans) == 2
    assert read(tmp_path, "goal_000.json")["stop_reason"] == "command_budget"


def test_native_budget_counts_settle_and_stops_mid_command(tmp_path, native_tools):
    cfg = dict(native_control_step_limit=5, max_command_steps=5)
    tools, rpc = rollout(tmp_path, native_tools, config=cfg)
    tools.act(**command(tools, "hold", steps=3))
    packet = tools.act(**command(tools, "hold", steps=5))
    assert rpc.tick == 5 and packet["rollout_finished"]
    assert read(tmp_path, "goal_001.json")["stop_reason"] == "native_control_budget"
    assert (
        read(tmp_path, "goal_native_budget.json")["counts_as_native_task_failure"]
        is False
    )
    assert "success" not in packet["result"]


def test_preview_counts_shared_planner_budget_but_never_executes(
    tmp_path, native_tools
):
    cfg = dict(max_planner_calls_per_episode=2, max_planner_calls_per_command=2)
    tools, rpc = rollout(tmp_path, native_tools, config=cfg)
    preview = tools.check_reachability("left", [0.4, 0, 0])
    assert preview["preview_only"] and "actions" not in preview
    assert rpc.tick == 0 and tools.goal_planner_calls == 1
    tools.check_reachability("right", [0.1, 0.2, 0])
    with pytest.raises(BudgetExceeded, match="goal_planner_calls_per_episode"):
        tools.check_reachability("left", [0.5, 0, 0])
    assert len(rpc.plans) == 2 and rpc.tick == 0


def test_planner_command_budget_preserves_completed_segments(tmp_path, native_tools):
    cfg = dict(max_planner_calls_per_command=2)
    tools, rpc = rollout(
        tmp_path,
        native_tools,
        config=cfg,
        rpc=GoalRPC(outcomes=[dict(status="rejected")]),
    )
    with pytest.raises(BudgetExceeded, match="goal_planner_calls_per_command"):
        tools.act(**command(tools, position=[0.25, 0, 0]))
    assert rpc.tick > 0 and len(rpc.plans) == 2
    tracking = read(tmp_path, "goal_000.json")
    assert tracking["stop_reason"] == "resource_budget"
    assert tracking["executed_steps"] == rpc.tick


def test_stationary_feedback_stops_without_replanning(tmp_path, native_tools):
    tools, rpc = rollout(
        tmp_path, native_tools, rpc=GoalRPC(outcomes=[dict(length=30, stationary=True)])
    )
    tools.act(**command(tools))
    assert rpc.tick == 12 and len(rpc.plans) == 1
    assert read(tmp_path, "goal_000.json")["stop_reason"] == "stall"


@pytest.mark.parametrize("arm", ["left", "right"])
def test_gripper_changes_only_selected_command_and_holds_measured_joints(
    tmp_path, native_tools, arm
):
    tools, rpc = rollout(tmp_path, native_tools)
    initial = rpc.states.copy()
    packet = tools.act(
        **command(tools, "gripper", steps=3, arm=arm, gripper_closed=True)
    )
    expected = initial.copy()
    expected[6 if arm == "left" else 13] = 0
    np.testing.assert_array_equal(rpc.states, expected)
    assert rpc.tick == 3 and not rpc.plans
    assert packet["previous_result"]["goal_motion"]["stop_reason"] == "gripper_complete"


def test_hold_preserves_exact_requested_dwell_and_opening(tmp_path, native_tools):
    tools, rpc = rollout(tmp_path, native_tools)
    initial = rpc.states.copy()
    tools.act(**command(tools, "hold", steps=12))
    assert rpc.tick == 12 and not rpc.plans
    np.testing.assert_array_equal(rpc.states, initial)
    assert read(tmp_path, "goal_000.json")["stop_reason"] == "hold_complete"


def test_fine_uses_local_dls_and_keeps_original_five_step_behavior(
    tmp_path, native_tools
):
    tools, rpc = rollout(tmp_path, native_tools)
    tools.act(**command(tools, "fine", position=[0.04, 0, 0], steps=5))
    assert rpc.tick == 5 and not rpc.plans
    assert sum(op == "eef_joint_target" for op, _ in rpc.calls) == 5
    assert read(tmp_path, "goal_000.json")["stop_reason"] == "fine_complete"


@pytest.mark.parametrize(
    "change",
    [
        "stale",
        "wrong_arm",
        "far_fine",
        "fine_steps",
        "extra_position",
        "extra_gripper",
        "quaternion",
        "bool_steps",
    ],
)
def test_invalid_commands_rejected_before_decision_or_physics(
    tmp_path, native_tools, change
):
    tools, rpc = rollout(tmp_path, native_tools)
    kwargs = command(tools)
    response = kwargs["response"]
    if change == "stale":
        response["request_id"] = "stale"
    elif change == "wrong_arm":
        response["arm"] = "both"
    elif change == "far_fine":
        response.update(mode="fine", steps=5)
    elif change == "fine_steps":
        response.update(mode="fine", position=[0.01, 0, 0], steps=6)
    elif change == "extra_position":
        response["mode"] = "hold"
    elif change == "extra_gripper":
        response["gripper_closed"] = True
    elif change == "quaternion":
        response["quaternion_wxyz"] = [2, 0, 0, 0]
    else:
        response["steps"] = True
    with pytest.raises(load("hybrid_rollout.robodojo.io").InputError):
        tools.act(**kwargs)
    assert rpc.tick == 0 and not rpc.plans and tools.history == []
    assert not any(op == "record_codex_decision" for op, _ in rpc.calls)


@pytest.mark.parametrize("outcome", [dict(move_unused=True), dict(move_gripper=True)])
def test_backend_violation_rejected_before_any_physical_execution(
    tmp_path, native_tools, outcome
):
    tools, rpc = rollout(tmp_path, native_tools, rpc=GoalRPC(outcomes=[outcome]))
    with pytest.raises(RuntimeError, match="unselected arm or gripper"):
        tools.act(**command(tools))
    assert rpc.tick == 0
    assert read(tmp_path, "goal_000.json")["stop_reason"] == "execution_error"


def test_resource_expiry_preserves_every_ack_and_reraises_original_reason(
    tmp_path, native_tools
):
    rpc = GoalRPC()

    class Guard:
        def check_execution(self):
            if rpc.tick >= 2:
                raise BudgetExceeded("wall_time")

    tools, rpc = rollout(tmp_path, native_tools, rpc=rpc, guard=Guard())
    with pytest.raises(BudgetExceeded, match="wall_time"):
        tools.act(**command(tools))
    assert rpc.tick == tools.tick == 2
    assert read(tmp_path, "goal_000.json")["executed_steps"] == 2
    assert len(read(tmp_path, "goal_trace_000.json")) == 2
    with np.load(tmp_path / "execution_000.npz", allow_pickle=False) as data:
        assert data["actions"].shape == (2, 14)


def test_native_terminal_precedes_same_ack_resource_expiry_and_hides_score(
    tmp_path, native_tools
):
    rpc = GoalRPC(terminal_tick=2)

    class Guard:
        def check_execution(self):
            if rpc.tick >= 2:
                raise BudgetExceeded("wall_time")

    tools, rpc = rollout(tmp_path, native_tools, rpc=rpc, guard=Guard())
    packet = tools.act(**command(tools))
    assert packet["rollout_finished"] and rpc.tick == 2
    assert read(tmp_path, "goal_000.json")["stop_reason"] == "native_terminal"
    assert "native_success" not in json.dumps(packet) and '"success"' not in json.dumps(
        packet
    )


def test_lost_ack_retains_confirmed_prefix_and_never_replays_or_probes(
    tmp_path, native_tools
):
    tools, rpc = rollout(tmp_path, native_tools, rpc=GoalRPC(lost_ack_tick=2))
    with pytest.raises(TimeoutError, match="ACK lost"):
        tools.act(**command(tools))
    assert rpc.tick == 2 and tools.tick == 1
    tracking = read(tmp_path, "goal_000.json")
    assert tracking["state_uncertain"] and tracking["executed_steps"] == 1
    assert tracking["pending_control"]["step_id"] == 1
    calls = len(rpc.calls)
    with pytest.raises(RuntimeError, match="Uncertain physical state"):
        tools.act(**command(tools))
    assert len(rpc.calls) == calls
    assert rpc.calls[-1][0] == "chunk_step"


def test_execution_rows_bind_original_request_command_plan_and_stage(
    tmp_path, native_tools
):
    tools, rpc = rollout(tmp_path, native_tools)
    request_id = tools.request["request_id"]
    tools.act(**command(tools))
    chunks = [args for op, args in rpc.calls if op == "chunk_step"]
    assert all(row["teacher_request_id"] == request_id for row in chunks)
    assert {row["goal_command_id"] for row in chunks} == {"robot:0"}
    assert {row["goal_plan_id"] for row in chunks} == {"plan-0"}
    assert {row["goal_stage"] for row in chunks} == {"primary"}
    assert all("success" not in row for row in read(tmp_path, "goal_trace_000.json"))


def test_quaternion_adapter_records_original_and_normalized_target(
    tmp_path, native_tools
):
    tools, rpc = rollout(tmp_path, native_tools)
    q = [0.707, 0, 0, 0.707]
    tools.act(**command(tools, quaternion_wxyz=q))
    tracking = read(tmp_path, "goal_000.json")
    assert tracking["original_response"]["quaternion_wxyz"] == q
    assert np.linalg.norm(
        tracking["resolved_target"]["left"]["quaternion_wxyz"]
    ) == pytest.approx(1)
    assert (
        rpc.plans[0]["quaternion_wxyz"]
        == tracking["resolved_target"]["left"]["quaternion_wxyz"]
    )


@pytest.mark.parametrize(
    "category",
    [
        "planner_timeout",
        "planner_quarantined_after_timeout",
        "planner_unavailable",
        "invalid_goal_or_trajectory",
    ],
)
def test_backend_failure_does_not_trigger_fallback_or_physical_work(
    tmp_path, native_tools, category
):
    from agentbench.goal_tools import GoalPlannerFailure

    tools, rpc = rollout(
        tmp_path,
        native_tools,
        rpc=GoalRPC(outcomes=[dict(status="rejected", failure_category=category)]),
    )
    with pytest.raises(GoalPlannerFailure) as raised:
        tools.act(**command(tools))
    assert raised.value.category == f"goal_{category}"
    assert rpc.tick == 0 and len(rpc.plans) == 1
    assert (
        read(tmp_path, "goal_plans/0000.json")["response"]["failure_category"]
        == category
    )


@pytest.mark.parametrize(
    "category", ["planner_call_budget", "remaining_native_step_budget"]
)
def test_backend_resource_rejection_remains_resource_censored(
    tmp_path, native_tools, category
):
    tools, rpc = rollout(
        tmp_path,
        native_tools,
        rpc=GoalRPC(outcomes=[dict(status="rejected", failure_category=category)]),
    )
    with pytest.raises(BudgetExceeded, match=category):
        tools.act(**command(tools))
    assert rpc.tick == 0 and len(rpc.plans) == 1
    assert read(tmp_path, "goal_000.json")["stop_reason"] == "resource_budget"


def test_native_terminal_snapshot_uses_actual_terminal_pose(tmp_path, native_tools):
    tools, rpc = rollout(tmp_path, native_tools, rpc=GoalRPC(terminal_tick=2))
    tools.act(**command(tools))
    tracking = read(tmp_path, "goal_000.json")
    assert tracking["actual_eef"]["left"]["position"][0] == pytest.approx(
        rpc.positions[0, 0]
    )
    assert (
        read(tmp_path, "goal_trace_000.json")[-1]["measured_eef"]
        == tracking["actual_eef"]
    )


def test_nominal_tcp_goal_is_transformed_and_measured_in_the_public_goal_frame(
    tmp_path, native_tools
):
    tools, rpc = rollout(tmp_path, native_tools, rpc=GoalRPC(tcp_offset=[0.15, 0, 0]))
    quaternion = [2**-0.5, 0, 0, 2**-0.5]
    tools.act(**command(tools, position=[0.3, 0.1, 0.2], quaternion_wxyz=quaternion))
    plan = rpc.plans[0]
    assert plan["pose_frame"] == "tcp"
    assert plan["target_position"] == pytest.approx([0.3, 0.1, 0.2])
    tracking = read(tmp_path, "goal_000.json")
    assert tracking["resolved_target"]["left"]["position"] == pytest.approx(
        [0.3, -0.05, 0.2]
    )
    assert tracking["actual_goal_pose"]["left"]["position"] == pytest.approx(
        [0.3, 0.1, 0.2], abs=1e-7
    )
    assert tracking["last_errors"]["position_error_m"] < 1e-7
    assert tracking["stop_reason"] == "reached"


def test_nominal_tcp_fine_and_omitted_orientation_use_same_calibration(
    tmp_path, native_tools
):
    tools, rpc = rollout(tmp_path, native_tools, rpc=GoalRPC(tcp_offset=[0.15, 0, 0]))
    tools.act(**command(tools, "fine", position=[0.18, 0, 0], steps=5))
    tracking = read(tmp_path, "goal_000.json")
    assert tracking["resolved_target"]["left"]["position"] == pytest.approx(
        [0.03, 0, 0]
    )
    assert tracking["actual_goal_pose"]["left"]["position"] == pytest.approx(
        [0.18, 0, 0], abs=1e-7
    )
    assert rpc.tick == 5 and not rpc.plans
    assert tracking["pose_frame"] == "tcp"


def test_nominal_tcp_fallback_interpolates_tcp_line_and_orientation(
    tmp_path, native_tools
):
    rpc = GoalRPC(tcp_offset=[0.15, 0, 0], outcomes=[dict(status="rejected")])
    tools, rpc = rollout(tmp_path, native_tools, rpc=rpc)
    quaternion = [2**-0.5, 0, 0, 2**-0.5]
    tools.act(**command(tools, position=[0.4, 0, 0], quaternion_wxyz=quaternion))
    assert [p["target_position"][0] for p in rpc.plans] == pytest.approx(
        [0.4, 0.15 + 0.25 / 3, 0.15 + 0.5 / 3, 0.4]
    )
    assert all(
        p["target_position"][1:] == pytest.approx([0, 0], abs=1e-10) for p in rpc.plans
    )
    assert read(tmp_path, "goal_000.json")["stop_reason"] == "reached"


def test_terminal_observation_with_real_backend_finished_dispatch_policy(
    tmp_path, native_tools
):
    from types import SimpleNamespace
    from agentbench.runtime.goal_planner import install_goal_planner

    rpc = GoalRPC(terminal_tick=2)
    robots = [
        SimpleNamespace(
            type="target",
            arm_name=f"{arm}_arm",
            ee_link_name="link6",
            base_link="base_link",
            arm_joint_indices=list(range(6)),
            gripper_joint_indices=[6, 7],
            gripper_scale=[0.0, 0.04],
            gripper_move={"sign": 1},
        )
        for arm in ("left", "right")
    ]
    manager = SimpleNamespace(
        robot_list=robots,
        robot_key=[
            SimpleNamespace(
                data=SimpleNamespace(
                    soft_joint_pos_limits=np.array([[[-2, 2]] * 6]),
                    joint_pos_target=np.array([[0, 0, 0, 0, 0, 0, 0.04, 0.04]]),
                )
            )
            for _ in robots
        ],
        get_link_pose=lambda *a, **kw: {0: np.array([0, 0, 0, 1, 0, 0, 0])},
        get_end_effector_real_val=lambda *a, **kw: {0: np.array([0.04, 0.04])},
        get_joint=lambda r: {
            0: rpc.states[(0 if r is robots[0] else 7) : (6 if r is robots[0] else 13)]
        },
        get_real_endpose=lambda r, **kw: {
            0: np.r_[
                rpc.positions[0 if r is robots[0] else 1],
                rpc.quaternions[0 if r is robots[0] else 1],
            ]
        },
    )

    class Session:
        def dispatch(self, op, arguments):
            result = original(op, **arguments)
            self.step_id = rpc.tick
            self.obs = rpc.observation()
            self.terminated = rpc.tick == rpc.terminal_tick
            if op == "finish_pilot":
                self.finished = True
            return result

        def _check_identity(self, episode_id, step_id):
            assert episode_id == self.episode_id and step_id == self.step_id

    install_goal_planner(Session, dict(enable_nominal_tcp=False))
    session = Session()
    session.env = SimpleNamespace(robot_manager=manager)
    session.output, session.episode_root = tmp_path / "sim", tmp_path
    session.episode_id, session.step_id = "robot", 0
    session.metadata = dict(control_dt=0.04, max_episode_steps=1000)
    session.finished = session.terminated = session.truncated = False
    original = rpc.request

    def request(op, **arguments):
        session.step_id = rpc.tick
        session.obs = dict(states=rpc.states)
        return session.dispatch(op, arguments)

    rpc.request = request
    tools, rpc = rollout(tmp_path, native_tools, rpc=rpc)
    packet = tools.act(**command(tools, "hold", steps=5))
    assert packet["rollout_finished"] and session.finished
    assert packet["goal_capabilities"]["remaining_steps"] == 998
    with pytest.raises(ValueError, match="episode end"):
        rpc.request(
            "goal_plan",
            episode_id="robot",
            step_id=2,
            arm="left",
            target_position=[0.1, 0, 0],
        )


@pytest.mark.parametrize("mode", ["reach", "fine", "hold"])
@pytest.mark.parametrize("closed", [True, False])
def test_slow_native_gripper_feedback_never_replaces_ack_command(
    tmp_path, native_tools, mode, closed
):
    rpc = GoalRPC(gripper_response_fraction=0.2, physical_gripper_response_fraction=0.1)
    initial = 1.0 if closed else 0.0
    rpc.states[[6, 13]] = initial
    rpc.gripper_commands[:] = initial
    rpc.measured_openings[:] = initial
    tools, rpc = rollout(tmp_path, native_tools, rpc=rpc)
    packet = tools.act(**command(tools, "gripper", steps=5, gripper_closed=closed))
    desired = float(not closed)
    pose = packet["current_eef"]["left"]
    assert pose["gripper_opening_command"] == desired
    assert pose["normalized_gripper_opening_measurement"] != desired
    assert pose["legacy_native_control_opening_normalized"] != desired
    assert (
        pose["normalized_gripper_opening_measurement"]
        != pose["legacy_native_control_opening_normalized"]
    )
    kwargs = command(
        tools,
        mode,
        steps=5 if mode != "reach" else 100,
        position=[0.005, 0, 0] if mode == "fine" else None,
    )
    tools.act(**kwargs)
    with np.load(tmp_path / "execution_001.npz", allow_pickle=False) as execution:
        np.testing.assert_array_equal(execution["actions"][:, 6], desired)
        np.testing.assert_array_equal(execution["actions"][:, 13], initial)
    latest = read(tmp_path, "observations/002/observation.json")
    assert latest["current_eef"]["left"]["gripper_opening_command"] == desired
    assert latest["last_gripper_opening_commands"]["left"] == desired
    assert latest["last_gripper_command_sources"]["left"] == dict(
        source="ack_executed_action", step_id=tools.tick
    )


@pytest.mark.parametrize("closed", [True, False])
def test_close_or_open_then_reach_hold_fine_preserves_one_acknowledged_command(
    tmp_path, native_tools, closed
):
    rpc = GoalRPC(
        gripper_response_fraction=0.05, physical_gripper_response_fraction=0.025
    )
    initial = 1.0 if closed else 0.0
    rpc.states[[6, 13]] = initial
    rpc.gripper_commands[:] = initial
    rpc.measured_openings[:] = initial
    tools, rpc = rollout(tmp_path, native_tools, rpc=rpc)
    tools.act(**command(tools, "gripper", steps=5, gripper_closed=closed))
    tools.act(**command(tools, "reach", position=[0.02, 0, 0]))
    tools.act(**command(tools, "hold", steps=3))
    packet = tools.act(**command(tools, "fine", position=[0.025, 0, 0], steps=5))
    desired = float(not closed)
    for decision in (1, 2, 3):
        with np.load(
            tmp_path / f"execution_{decision:03d}.npz", allow_pickle=False
        ) as data:
            np.testing.assert_array_equal(data["actions"][:, 6], desired)
    assert (
        packet["current_eef"]["left"]["normalized_gripper_opening_measurement"]
        != desired
    )
    assert packet["current_eef"]["left"]["gripper_opening_command"] == desired


def test_missing_native_command_ledger_fails_before_any_execution(
    tmp_path, native_tools
):
    class MissingLedger(GoalRPC):
        def request(self, op, **arguments):
            result = super().request(op, **arguments)
            if op == "goal_capabilities":
                result.pop("last_gripper_opening_commands")
            return result

    rpc = MissingLedger()
    with pytest.raises(RuntimeError, match="command ledger is missing"):
        rollout(tmp_path, native_tools, rpc=rpc)
    assert rpc.tick == 0 and not rpc.plans
