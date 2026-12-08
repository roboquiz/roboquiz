import pytest

from pyrualean_full.decision_replay.legacy.replay_action_step_v1 import (
    first_lift,
    third_reply_allowed,
)


@pytest.mark.parametrize(
    "reply, valid, attempted, terminal, allowed",
    [
        (1, True, False, False, False),
        (2, True, False, False, True),
        (2, False, False, False, False),
        (2, True, True, False, False),
        (2, True, None, False, False),
        (2, True, False, True, False),
        (3, True, False, False, False),
    ],
)
def test_third_reply_requires_second_reply_forecast_before_execution(reply, valid, attempted, terminal, allowed):
    assert third_reply_allowed(reply, valid_new_prediction=valid, attempted=attempted, terminal=terminal) is allowed


def test_lift_stops_at_first_supported_measurement_of_success():
    goal = {
        "kind": "grasp_and_lift",
        "target": "cup",
        "center_local": [0, 0, 0],
        "initial_center_z_m": 0.61,
        "table_z_m": 0.60,
        "bbox_vertices": [[0, 0, -0.01]],
        "minimum_rise_m": 0.08,
    }

    def frame(index, z, hand, support=None):
        return {
            "time": index * 0.004,
            "poses": {"cup": [0, 0, z, 1, 0, 0, 0]},
            "derived": {"held_by": {"cup": hand}, "supported": {"cup": support}},
        }

    trace = [frame(i, 0.61, "right") for i in range(10)]
    trace.extend((frame(10, 0.71, None), frame(11, 0.71, "right", "table"), frame(12, 0.691, "right")))
    result = first_lift(goal, trace)
    assert (result["physics_row"], result["control"]) == (13, 2)
    assert result["held_by"] == "right"
    assert result["rise_m"] == pytest.approx(0.081)


def test_recovery_inherits_parent_action_protocol(tmp_path):
    from pyrualean_full.decision_replay.backend import agent_closed_loop_path
    from pyrualean_full.decision_replay.common import ReplayError

    stage = tmp_path / "0005"
    recovery = stage / "continuation_001"
    recovery.mkdir(parents=True)
    source = stage / "source_case.json"
    protocol = stage / "local_closed_loop_protocol.json"
    protocol.write_text('{"execution_protocol": "action_step_v1_two_plus_one"}')

    assert agent_closed_loop_path(stage, source) == protocol
    assert agent_closed_loop_path(recovery, source) == protocol

    (recovery / protocol.name).write_text('{"execution_protocol": "local_closed_loop_v2_five_replies"}')
    with pytest.raises(ReplayError, match="Recovery changes the frozen parent protocol"):
        agent_closed_loop_path(recovery, source)


def test_closed_preposition_and_failed_expansion_are_distinct():
    from pyrualean_full.decision_replay.legacy.replay_action_step_v1 import (
        failed_lift_completion,
        lift_attempted,
        real_call_prefix,
    )

    goal = {
        "target": "cup",
        "target_asset": "Rigid/mug/00000",
        "bbox_vertices": [[-0.05, -0.05, -0.04], [0.05, 0.05, 0.04]],
        "minimum_rise_m": 0.08,
    }
    frame = {"poses": {"cup": [0, 0, 0.80, 1, 0, 0, 0]}, "derived": {"held_by": {}}}

    def move(z, gripper):
        return {
            "tool": "move_pose",
            "env_steps": 1,
            "ok": True,
            "kwargs": {"xyz": [0, 0, z], "gripper": gripper, "path": "line"},
            "summary": {"final_xyz": [0, 0, z]},
        }

    high = real_call_prefix([move(0.90, 1)], 1)
    assert lift_attempted([frame] * 10, high, goal) is False
    attempt = real_call_prefix(
        [move(0.80, 1), {"tool": "grip", "env_steps": 1, "ok": True, "kwargs": {"gripper": -1}}, move(0.96, 0)],
        3,
    )
    assert lift_attempted([frame] * 30, attempt, goal) is True
    assert failed_lift_completion(goal, [frame] * 30, attempt) == 3


@pytest.mark.parametrize("pressed_button, expected", [("right_button", True), ("left_button", False)])
def test_first_button_cycle_ends_on_measured_release(pressed_button, expected):
    from pyrualean_full.decision_replay.legacy.replay_action_step_v1 import first_button_cycle

    poses = {"left_button": [-0.15, -0.17, 0.77, 1, 0, 0, 0], "right_button": [0.15, -0.17, 0.77, 1, 0, 0, 0]}
    goal = {
        "target": "right_button",
        "anchor_poses": poses,
        "press_ratio": 0.5,
        "release_ratio": 0.9,
        "base_motion_limit_m": 0.005,
        "base_tilt_limit_deg": 5,
    }
    press = {key: 0.45 if key == pressed_button else 1.0 for key in poses}
    rows = [
        {
            "poses": poses,
            "time": 0.004,
            "derived": {"button_ratios": press, "released": {key: key != pressed_button for key in poses}},
        },
        {
            "poses": poses,
            "time": 0.008,
            "derived": {"button_ratios": {key: 0.96 for key in poses}, "released": {key: True for key in poses}},
        },
    ]
    assert first_button_cycle(goal, rows[:1]) is None
    result = first_button_cycle(goal, rows)
    assert result["success"] is expected
    assert (result["physics_row"], result["control"]) == (2, 1)


def test_pack_release_samples_contact_on_control_without_camera_observation():
    from types import SimpleNamespace

    from pyrualean_full.decision_replay.legacy.replay_pack_release_v1 import observe_at_control

    manager = SimpleNamespace(process_name=lambda name: name, control_manager=SimpleNamespace(
        prev_control=[{"left": {"position": [0.03]}, "right": {"position": [0.01]}}],
    ))
    observer = SimpleNamespace(
        env=SimpleNamespace(robot_manager=manager),
        robots={name: SimpleNamespace(gripper_name=name, gripper_scale=(0.0, 0.04),
            gripper_move={"sign": sign}) for name, sign in (("left", 1), ("right", -1))},
        last_tick={0: 100},
        cached={0: {"action_step": 25}},
    )
    samples = []

    def sample(observations):
        samples.append(observations[0]["action"])
        observer.last_tick[0] = 110
        observer.cached[0] = {"action_step": 26}

    observer.sample = sample
    assert observe_at_control(observer, 110, 26)["action_step"] == 26
    assert observe_at_control(observer, 110, 26)["action_step"] == 26
    assert samples == [{"left": [0.75], "right": [0.75]}]



def test_sorting_anchor_pose_accepts_equivalent_quaternion_sign_only():
    from pyrualean_full.decision_replay.legacy.replay_pack_release_v1 import anchor_pose_equivalent

    expected = [-0.3436943, -0.1637238, 0.91683114, 0.42869952, -0.41701096, -0.55917531, 0.57414418]
    captured = expected[:3] + [-value for value in expected[3:]]
    assert anchor_pose_equivalent(captured, expected) == (True, -1)
    assert anchor_pose_equivalent(expected, expected) == (True, 1)
    drifted = [captured[0] + 1e-5, *captured[1:]]
    assert anchor_pose_equivalent(drifted, expected) == (False, None)
    rotated = [*captured[:6], captured[6] + 1e-5]
    assert anchor_pose_equivalent(rotated, expected) == (False, None)
