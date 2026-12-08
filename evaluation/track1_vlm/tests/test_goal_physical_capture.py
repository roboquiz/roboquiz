from types import SimpleNamespace

import numpy as np
import pytest

from agentbench.runtime.process_capture import (
    GOAL_PHYSICAL_SCHEMA,
    ProcessCaptureInvalid,
)
from agentbench.storage import file_sha, read_json
from test_process_capture import record_frame, scene


def prepare(tmp_path, *, drives=True):
    recorder, env, session, measurements = scene(tmp_path)
    robots = [
        SimpleNamespace(
            type="target",
            arm_name=arm + "_arm",
            gripper_scale=[0.0, 0.044],
            gripper_move={"sign": sign},
            gripper_joint_indices=[6, 7],
        )
        for arm, sign in (("left", 1), ("right", -1))
    ]
    env.robot_manager = SimpleNamespace(
        robot_list=robots,
        robot_key=[
            SimpleNamespace(
                data=SimpleNamespace(
                    joint_pos_target=(
                        np.array([[0.0] * 6 + [0.00198, 0.00198]]) if drives else None
                    )
                )
            )
            for _ in robots
        ],
        get_joint=lambda robot: np.array([[0.1] * 6]),
        get_end_effector_real_val=lambda robot: np.array([[0.00352, 0.00351]]),
    )
    session.agentbench_goal_interface = True
    return recorder, env, session, measurements


@pytest.mark.parametrize("drives", [False, True])
def test_goal_capture_binds_raw_getters_in_a_separate_immutable_source(
    tmp_path, drives
):
    recorder, env, session, measured = prepare(tmp_path, drives=drives)
    row = record_frame(recorder, session, measured)
    descriptor = row["robot_physical_source"]
    assert descriptor["schema"] == GOAL_PHYSICAL_SCHEMA
    assert descriptor["sha256"] == file_sha(tmp_path / descriptor["path"])
    with np.load(tmp_path / descriptor["path"], allow_pickle=False) as source:
        assert source["schema"].item() == GOAL_PHYSICAL_SCHEMA
        assert source["episode_id"].item() == session.episode_id
        assert source["native_step_id"].item() == 0
        assert source["arm_joint_positions_rad"].tolist() == [[0.1] * 6] * 2
        assert source["finger_joint_positions_m"].tolist() == [[0.00352, 0.00351]] * 2
        assert source["gripper_move_sign"].tolist() == [1, -1]
        assert source["drive_target_available"].tolist() == [drives, drives]
        assert source["eef_poses_environment_wxyz"].shape == (2, 7)
        assert source["finger_joint_drive_targets_m"].tolist() == (
            [[0.00198, 0.00198]] * 2 if drives else [[0, 0]] * 2
        )
    # Capture does not manufacture source arrays from the calibration JSON.
    assert measured["robot_measured_state"]["left_arm_joint_state"] == [0.0] * 6
    contract = read_json(tmp_path / "private/process_capture_contract.json")
    assert contract["robot_measurement_protocol"] == GOAL_PHYSICAL_SCHEMA
    assert env.take_action_cnt == [0]
    assert env.reward_manager.calls == 0


def test_legacy_capture_adds_no_goal_physical_contract_or_artifact(tmp_path):
    recorder, _, session, measured = scene(tmp_path)
    row = record_frame(recorder, session, measured)
    assert "robot_physical_source" not in row
    contract = read_json(tmp_path / "private/process_capture_contract.json")
    assert "robot_measurement_protocol" not in contract
    assert not (tmp_path / "private/process_robot_state").exists()


def test_goal_capture_rejects_unknown_gripper_mapping(tmp_path):
    recorder, env, session, measured = prepare(tmp_path)
    env.robot_manager.robot_list[0].gripper_move["sign"] = 0
    with pytest.raises(
        ProcessCaptureInvalid, match="goal_physical_robot_values_invalid"
    ):
        record_frame(recorder, session, measured)
