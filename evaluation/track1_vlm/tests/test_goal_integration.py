"""Goal profile integration without providers, GPU allocation, or simulator IO."""

import copy
from types import SimpleNamespace

import numpy as np
import pytest

from agentbench.runtime.goal_observation import (
    bind_actual_robot_measurements,
    capture_actual_robot_measurements,
    public_measurements,
    resolve_public_table,
)


def measurements():
    return dict(
        coordinate_frame="environment_origin",
        position_unit="m",
        quaternion_order="wxyz",
        axis_convention="XYZ Z up",
        camera_convention="OpenCV",
        cameras={
            "cam_head": dict(
                intrinsic_matrix=[[100, 0, 2], [0, 100, 1], [0, 0, 1]],
                T_environment_camera_opencv=np.eye(4).tolist(),
                image_shape_hwc=[2, 4, 3],
            )
        },
        robot_measured_state={},
        table_plane=dict(
            normal_environment=[0, 0, 1],
            point_environment_m=[0, 0, 0.72],
            offset_m=-0.72,
        ),
    )


def test_public_observation_uses_capture_cache_without_private_reads():
    class PublicOnly(dict):
        def __getitem__(self, key):
            assert key not in ("objects", "truth", "reward", "score")
            return super().__getitem__(key)

    cached = PublicOnly(measurements(), objects="private-canary")
    session = SimpleNamespace(
        step_id=7,
        agentbench_public_measurements_tick=7,
        agentbench_public_measurements=cached,
        obs={"cam_high": np.zeros((2, 4, 3), np.uint8)},
    )
    result = public_measurements(session)
    assert "objects" not in result
    assert len(result["cameras"]["cam_head"]["rgb_array_sha256"]) == 64
    assert "rgb_array_sha256" not in cached["cameras"]["cam_head"]
    session.step_id = 8
    with pytest.raises(RuntimeError, match="tick"):
        public_measurements(session)


def test_static_collision_table_uses_public_plane_and_rejects_disagreement():
    value = resolve_public_table({}, measurements())
    assert value["table_plane_z_m"] == 0.72
    with pytest.raises(ValueError, match="differs"):
        resolve_public_table({"table_plane_z_m": 0.74}, measurements())
    bad = measurements()
    bad["table_plane"]["normal_environment"] = [0, 1, 0]
    with pytest.raises(ValueError, match="horizontal"):
        resolve_public_table({}, bad)


def test_physical_measurements_remain_distinct_from_native_feedback_and_intent():
    measured = measurements()
    measured["robot_measured_state"] = {
        "left_ee_joint_state": [0.045],
        "right_ee_joint_state": [1.0],
    }
    capabilities = dict(
        arms={
            arm: dict(
                joint_positions=[0.1] * 6,
                measured_gripper_opening_normalized=0.08,
                actual_finger_joints_m=[0.00352, 0.00351],
                native_drive_target_finger_joints_m=[0.00198, 0.00198],
            )
            for arm in ("left", "right")
        },
        last_gripper_opening_commands=dict(left=0.0, right=1.0),
    )
    actual = bind_actual_robot_measurements(measured, capabilities)[
        "robot_measured_state"
    ]
    assert actual["left_ee_joint_state"] == [0.08]
    assert actual["left_gripper_opening_command"] == 0.0
    assert actual["legacy_native_gripper_control_feedback"]["left"] == [0.045]
    assert measured["robot_measured_state"]["left_ee_joint_state"] == [0.045]


def physical_robot_fixture():
    robots = [
        SimpleNamespace(
            type="target",
            arm_name=arm + "_arm",
            gripper_scale=[0, 0.044],
            gripper_move=dict(sign=1),
            gripper_joint_indices=[6, 7],
        )
        for arm in ("left", "right")
    ]
    manager = SimpleNamespace(
        robot_list=robots,
        robot_key=[
            SimpleNamespace(
                data=SimpleNamespace(
                    joint_pos_target=np.array([[0.0] * 6 + [0.00198, 0.00198]])
                )
            )
            for _ in robots
        ],
        get_joint=lambda robot: np.array([[0.1] * 6]),
        get_end_effector_real_val=lambda robot: np.array([[0.00352, 0.00351]]),
    )
    measured = measurements()
    measured["robot_measured_state"] = {
        arm + "_ee_joint_state": [0.045] for arm in ("left", "right")
    }
    session = SimpleNamespace(env=SimpleNamespace(robot_manager=manager))
    return session, measured


def test_per_ack_capture_reads_physical_fingers_without_advancing_intent():
    session, measured = physical_robot_fixture()
    result = capture_actual_robot_measurements(session, measured)
    state = result["robot_measured_state"]
    assert state["left_ee_joint_state"] == pytest.approx([0.08])
    assert state["legacy_native_gripper_control_feedback"]["left"] == [0.045]
    assert "left_gripper_opening_command" not in state
    assert measured["robot_measured_state"]["left_ee_joint_state"] == [0.045]


@pytest.mark.parametrize("goal_interface", [False, True])
def test_initial_vqa_goal_capture_uses_physical_measurements_only_in_new_profile(
    tmp_path, monkeypatch, goal_interface
):
    from agentbench.runtime import capture

    session, measured = physical_robot_fixture()
    for camera in ("cam_left_wrist", "cam_right_wrist"):
        measured["cameras"][camera] = copy.deepcopy(measured["cameras"]["cam_head"])
    session.agentbench_goal_interface = goal_interface
    session.agentbench_layout = {}
    session.episode_id, session.step_id = "robot", 0
    session.obs = {
        camera: np.zeros((2, 4, 3), np.uint8)
        for camera in ("cam_high", "cam_left_wrist", "cam_right_wrist")
    }
    session.obs["instruction"] = "Stack the bowls."
    calls = []

    def dispatch(operation, arguments):
        calls.append((operation, arguments))
        assert operation == "goal_capabilities"
        return dict(
            arms={
                arm: dict(
                    joint_positions=[0.1] * 6,
                    measured_gripper_opening_normalized=0.08,
                    actual_finger_joints_m=[0.00352, 0.00351],
                    native_drive_target_finger_joints_m=[0.00198, 0.00198],
                )
                for arm in ("left", "right")
            },
            last_gripper_opening_commands=dict(left=0.0, right=1.0),
        )

    session.dispatch = dispatch
    monkeypatch.setattr(
        capture,
        "measured_scene",
        lambda *a: dict(environment_origin_world=[0, 0, 0], objects={}),
    )
    monkeypatch.setattr(capture, "calibration", lambda *a: copy.deepcopy(measured))
    case = dict(
        layout_sha256="layout",
        manifest_sha256="manifest",
        source_episode_id="source",
        scene_seed=1,
    )
    result = capture.initial_payload(session, case, tmp_path)
    state = result["public"]["measurements"]["robot_measured_state"]
    assert state["left_ee_joint_state"] == pytest.approx(
        [0.08 if goal_interface else 0.045]
    )
    assert len(calls) == int(goal_interface)
    if goal_interface:
        assert state["left_gripper_opening_command"] == 0.0
        assert state["legacy_native_gripper_control_feedback"]["left"] == [0.045]


def test_owner_rpc_bounds_planner_wait_restores_socket_and_never_retries():
    from agentbench.goal_rpc import GoalDeadlineRPC

    class Socket:
        timeout = 600

        def gettimeout(self):
            return self.timeout

        def settimeout(self, value):
            self.timeout = value

    class Client:
        def __init__(self):
            self.sock = Socket()
            self.calls = []

        def request(self, operation, **arguments):
            self.calls.append((operation, self.sock.timeout))
            if arguments.get("fail"):
                self.sock = None  # The pinned RPC poisons/closes itself on failure.
                raise TimeoutError("simulated native hang")
            return {}

        def close(self):
            self.sock = None

    client = Client()
    wrapped = GoalDeadlineRPC(client, {})
    wrapped.request("metadata")
    wrapped.request("goal_plan")
    assert client.calls == [("metadata", 600), ("goal_plan", 225)]
    assert client.sock.timeout == 600
    with pytest.raises(TimeoutError):
        wrapped.request("goal_plan", fail=True)
    assert len(client.calls) == 3
    with pytest.raises(RuntimeError, match="uncertain"):
        wrapped.request("goal_plan")
    assert len(client.calls) == 3
