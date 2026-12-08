"""Goal planning never advances physics, and retains explicit robot-only limits."""

import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from agentbench.runtime.goal_frames import (
    matrix_pose,
    fixed_mount_table_contacts,
    nominal_tcp_calibration,
    pose_matrix,
    partition_native_joint_locks,
    prove_finger_collision_independence,
    static_table_world,
)
from agentbench.runtime.goal_planner import (
    GoalPlannerHost,
    GripperCommandLedger,
    NativeCuroboGoalPlanner,
    PlanningDeadline,
    install_goal_planner,
    retime_trajectory,
    install_fixed_mount_world_filter,
    observe_solver_results,
    normalized_gripper_joint_position,
    validate_goal_planner_config,
)


class RobotManager:
    def __init__(self):
        self.robot_list = [
            SimpleNamespace(
                type="target",
                arm_name=f"{arm}_arm",
                base_link="base_link",
                ee_link_name="link6",
                arm_joints_name=[f"joint{i}" for i in range(1, 7)],
                arm_joint_indices=list(range(6)),
                gripper_joint_indices=[6, 7],
                gripper_scale=[-0.01, 0.044],
                gripper_move={"sign": 1},
                urdf_path="not-read-with-tcp-disabled",
            )
            for arm in ("left", "right")
        ]
        self.robot_key = [
            SimpleNamespace(
                data=SimpleNamespace(
                    soft_joint_pos_limits=np.array([[[-2.0, 2.0]] * 6]),
                    joint_pos_target=np.array(
                        [[0.0] * 6 + [-0.01 + opening * 0.054] * 2]
                    ),
                )
            )
            for opening in (1.0, 0.3)
        ]
        self.current = {"left_arm": np.zeros(6), "right_arm": np.ones(6) * 0.2}

    def get_link_pose(self, robot, link_name, is_relative):
        assert link_name == "base_link" and is_relative
        return {0: np.array([0, 0, 0.74, 1, 0, 0, 0])}

    def get_real_endpose(self, robot, is_relative):
        assert is_relative
        return {0: np.array([0.3, 0.1, 0.95, 1, 0, 0, 0])}

    def get_joint(self, robot):
        return {0: self.current[robot.arm_name].copy()}

    def get_end_effector_real_val(self, robot):
        return {0: np.array([0.04, 0.04])}


class FakePlanner:
    instances = []

    def __init__(self, robot, base_pose, fingers, dt, config):
        self.calls = []
        self.instances.append(self)
        self.dt, self.robot = dt, robot

    def plan(self, current, eef_target, base_pose):
        self.calls.append((current.copy(), eef_target, base_pose))
        return dict(
            status="planned",
            position=[current, current + 0.09],
            source_dt=self.dt,
            diagnostics={"backend": "fixture"},
        )


@pytest.fixture
def session(tmp_path):
    manager = RobotManager()
    return SimpleNamespace(
        env=SimpleNamespace(robot_manager=manager),
        output=tmp_path / "sim",
        episode_root=tmp_path,
        episode_id="ep",
        step_id=4,
        metadata=dict(control_dt=0.04, max_episode_steps=500),
        obs=dict(states=np.r_[np.zeros(6), 1, np.ones(6) * 0.2, 0.3]),
        finished=False,
        terminated=False,
        truncated=False,
    )


def request(**changes):
    return dict(
        episode_id="ep",
        step_id=4,
        arm="left",
        target_position=[0.4, 0.2, 0.95],
        pose_frame="link6",
        **changes,
    )


def test_capabilities_never_construct_planner_or_read_scene(session):
    def forbidden(*_):
        raise AssertionError("Capabilities must be CUDA-free")

    host = GoalPlannerHost(session, {}, planner_factory=forbidden)
    result = host.capabilities()
    assert result["supported_pose_frames"] == ["link6"]
    assert result["physical_steps"] == 0
    assert result["collision_coverage"] == dict(
        robot_self=True,
        table=False,
        scene_objects=False,
        other_arm=False,
        attached_object=False,
        table_source="not_configured_no_silent_native_table_assumption",
        robot_geometry="installed_robot_collision_spheres_with_native_ignore_pairs",
        fixed_mount_table_policy="agentbench.fixed-root-table-pairs.v1",
    )
    assert result["arms"]["left"]["calibration"]["available"] is False
    assert host.calls == 0


def test_planned_actions_hold_other_arm_both_grippers_and_save_private(session):
    host = GoalPlannerHost(session, {}, planner_factory=FakePlanner)
    original = copy.deepcopy(session.obs)
    result = host.plan(request())
    assert result["status"] == "planned"
    actions = np.asarray(result["actions"])
    assert actions.shape[1] == 14 and len(actions) == 4
    assert np.allclose(
        actions[:, 6:], np.repeat(session.obs["states"][None, 6:], 4, axis=0)
    )
    assert np.allclose(actions[-1, :6], 0.09)
    assert result["physical_steps"] == 0 and session.step_id == 4
    assert np.array_equal(session.obs["states"], original["states"])
    assert (
        session.episode_root / "private/goal_plans" / (result["plan_id"] + ".json")
    ).is_file()
    archive = json.loads(
        (
            session.episode_root / "private/goal_plans" / (result["plan_id"] + ".json")
        ).read_text()
    )
    source = archive["private_trace"]["native_joint_trajectory"]
    assert len(source["positions"]) == 2
    assert len(result["actions"]) == 4
    import hashlib

    assert (
        result["source_trajectory_sha256"]
        == hashlib.sha256(
            json.dumps(source, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
    )
    assert result["resolved_eef_target"][3:] == [1, 0, 0, 0]


def test_right_arm_only(session):
    host = GoalPlannerHost(session, {}, planner_factory=FakePlanner)
    arguments = request()
    arguments["arm"] = "right"
    result = host.plan(arguments)
    actions = np.asarray(result["actions"])
    assert np.allclose(actions[:, :7], session.obs["states"][:7])
    assert np.allclose(actions[-1, 7:13], 0.29)
    assert np.allclose(actions[:, 13], 0.3)


def test_gripper_commands_measurements_and_native_applied_targets_are_distinct(session):
    session.obs["states"][[6, 13]] = [0.04503809, 0.06]
    host = GoalPlannerHost(session, {}, planner_factory=FakePlanner)
    capabilities = host.capabilities()
    assert capabilities["last_gripper_opening_commands"] == pytest.approx(
        {"left": 1, "right": 0.3}
    )
    assert capabilities["gripper_command_ledger"] == dict(
        commands=capabilities["last_gripper_opening_commands"],
        sources=capabilities["last_gripper_command_sources"],
    )
    assert capabilities["last_gripper_command_sources"]["left"] == dict(
        source="initial_native_joint_pos_target", step_id=4
    )
    left = capabilities["arms"]["left"]
    assert left["actual_finger_joints_m"] == [0.04, 0.04]
    assert left["measured_gripper_opening_normalized"] == pytest.approx(0.05 / 0.054)
    assert left["native_drive_target_finger_joints_m"] == pytest.approx([0.044] * 2)
    assert (
        "neither_measured_finger_q"
        in capabilities["legacy_observation_gripper_state_semantics"]
    )
    assert capabilities["legacy_observation_arm_state_semantics"] == (
        "measured_native_arm_joint_positions_rad"
    )


def test_goal_plan_holds_fresh_measured_other_arm_and_acked_gripper_commands(session):
    host = GoalPlannerHost(session, {}, planner_factory=FakePlanner)
    action = np.r_[np.zeros(6), 0, np.ones(6) * 0.2, 0.3]
    host.gripper_ledger.record_ack(
        dict(steps=[dict(valid=True, step_id=5, executed_action=action)])
    )
    # Legacy EE state is an applied internal target, and can remain nonzero
    # after the model submitted a close command. It must never reopen a grasp.
    session.obs["states"][[6, 13]] = [0.04503809, 0.07]
    session.obs["states"][7:13] = -0.5
    session.env.robot_manager.current["right_arm"][:] = 0.21
    result = host.plan(request())
    assert result["status"] == "planned"
    actions = np.asarray(result["actions"])
    assert np.all(actions[:, 6] == 0)
    assert np.allclose(actions[:, 13], 0.3)
    assert np.allclose(actions[:, 7:13], 0.21)
    assert result["held_gripper_opening_commands"] == pytest.approx(
        {"left": 0, "right": 0.3}
    )
    assert result["held_joint_positions"]["right"] == pytest.approx([0.21] * 6)
    assert host.capabilities()["last_gripper_command_sources"]["left"] == dict(
        source="ack_executed_action", step_id=5
    )


def test_initial_gripper_command_fallback_is_explicit_and_not_reinferred(session):
    for key in session.env.robot_manager.robot_key:
        del key.data.joint_pos_target
    ledger = GripperCommandLedger(session)
    assert ledger.commands == dict(left=1, right=0.3)
    assert ledger.sources["left"]["source"] == (
        "initial_legacy_prev_control_assumption_drive_target_unavailable"
    )
    ledger.record_ack(
        dict(steps=[dict(valid=True, step_id=5, executed_action=np.zeros(14))])
    )
    session.obs["states"][[6, 13]] = 1
    assert ledger.commands == dict(left=0, right=0)


@pytest.mark.parametrize(
    "sign, position, expected", [(1, 0.044, 1), (-1, 0.044, 0), (-1, -0.01, 1)]
)
def test_native_gripper_normalization_preserves_sign_mapping(sign, position, expected):
    robot = SimpleNamespace(gripper_scale=[-0.01, 0.044], gripper_move={"sign": sign})
    assert normalized_gripper_joint_position(robot, position) == pytest.approx(expected)


def test_gripper_ledger_updates_only_successful_returned_ack_actions(session):
    class Session:
        def dispatch(self, operation, arguments):
            if operation == "reset":
                return dict(episode_id=self.episode_id, step_id=self.step_id)
            if operation == "chunk_step":
                if arguments.get("fail"):
                    raise RuntimeError("native ACK unavailable")
                self.step_id = arguments["result"]["step_id"]
                return arguments["result"]
            raise AssertionError(operation)

        def _check_identity(self, episode_id, step_id):
            assert (episode_id, step_id) == (self.episode_id, self.step_id)

    install_goal_planner(Session, {}, planner_factory=FakePlanner)
    instance = Session()
    instance.__dict__.update(session.__dict__)
    initial = instance.dispatch("reset", {})
    assert initial == dict(episode_id="ep", step_id=4)
    initial_ledger = instance._agentbench_goal_gripper_commands
    assert initial_ledger.commands == pytest.approx(dict(left=1, right=0.3))
    with pytest.raises(RuntimeError, match="ACK unavailable"):
        instance.dispatch("chunk_step", dict(fail=True, actions=np.zeros((1, 14))))
    assert initial_ledger.commands == pytest.approx(dict(left=1, right=0.3))
    closed = np.r_[np.zeros(6), 0, np.ones(6) * 0.2, 0.7]
    result = dict(
        step_id=5,
        steps=[
            dict(
                valid=True,
                step_id=5,
                executed_action=closed,
                goal_plan_id="plan",
                goal_command_id="command",
                goal_stage="primary",
            ),
        ],
    )
    # The caller's proposed action is deliberately different: only the actual
    # native ACK, after execution, may change the ledger.
    assert (
        instance.dispatch("chunk_step", dict(result=result, actions=np.zeros((1, 14))))
        is result
    )
    capabilities = instance.dispatch(
        "goal_capabilities", dict(episode_id="ep", step_id=5)
    )
    assert capabilities["last_gripper_opening_commands"] == dict(left=0, right=0.7)
    entries = [
        json.loads(line) for line in initial_ledger.path.read_text().splitlines()
    ]
    assert [row["event"] for row in entries] == ["initialized", "acknowledged_command"]
    assert entries[-1]["sources"]["left"] == dict(
        source="ack_executed_action", step_id=5
    )
    snapshot = json.loads(
        (session.episode_root / "private/goal_robot_state/step-000005.json").read_text()
    )
    assert snapshot["episode_id"] == "ep" and snapshot["step_id"] == 5
    assert snapshot["goal_plan_id"] == "plan"
    assert snapshot["goal_command_id"] == "command"
    assert snapshot["physical_steps_added"] == 0
    assert snapshot["issued_action"] == closed.tolist()
    assert snapshot["last_gripper_opening_commands"] == dict(left=0, right=0.7)
    left = snapshot["arms"]["left"]
    assert left["joint_positions"] == [0] * 6
    assert left["actual_finger_joints_m"] == [0.04, 0.04]
    assert left["measured_gripper_opening_normalized"] == pytest.approx(0.05 / 0.054)
    assert left["native_drive_target_finger_joints_m"] == pytest.approx([0.044] * 2)


def test_goal_mode_refuses_multirow_rpc_before_any_native_dispatch(session):
    class Session:
        def dispatch(self, operation, arguments):
            raise AssertionError("Must reject before any native dispatch")

    install_goal_planner(Session, {}, planner_factory=FakePlanner)
    instance = Session()
    instance.__dict__.update(session.__dict__)
    with pytest.raises(ValueError, match="exactly one 14D"):
        instance.dispatch("chunk_step", dict(actions=np.zeros((2, 14))))
    assert not hasattr(instance, "_agentbench_goal_gripper_commands")


def test_gripper_ledger_ignores_invalid_ack_and_refuses_multirow_result(session):
    ledger = GripperCommandLedger(session)
    invalid = dict(valid=False, step_id=5, executed_action=np.zeros(14))
    ledger.record_ack(dict(steps=[invalid]))
    assert ledger.commands == pytest.approx(dict(left=1, right=0.3))
    with pytest.raises(RuntimeError, match="one physical ACK"):
        ledger.record_ack(dict(steps=[invalid, invalid]))
    assert not (session.episode_root / "private/goal_robot_state").exists()


def test_gripper_ledger_rejects_malformed_ack_without_changing_command(session):
    ledger = GripperCommandLedger(session)
    with pytest.raises(RuntimeError, match="executed-action ACK"):
        ledger.record_ack(
            dict(steps=[dict(valid=True, step_id=5, executed_action=[0] * 13)])
        )
    assert ledger.commands == pytest.approx(dict(left=1, right=0.3))


@pytest.mark.parametrize(
    "change",
    [
        {"pose_frame": "tcp"},
        {"arm": "support"},
        {"extra": True},
        {"target_position": [float("nan"), 0, 0]},
        {"quaternion_wxyz": [0, 0, 0, 0]},
        {"quaternion_wxyz": [0.707, 0, 0, 0.1]},
    ],
)
def test_invalid_goal_never_initializes_planner(session, change):
    def forbidden(*_):
        raise AssertionError("Invalid goal initialized the planner")

    host = GoalPlannerHost(session, {}, planner_factory=forbidden)
    arguments = request()
    arguments.update(change)
    result = host.plan(arguments)
    assert result["status"] == "rejected"
    assert result["failure_category"] == "invalid_goal_or_trajectory"
    assert result["actions"] == [] and host.calls == 0


def test_quaternion_normalization_keeps_direction(session):
    host = GoalPlannerHost(session, {}, planner_factory=FakePlanner)
    result = host.plan(request(quaternion_wxyz=[0.707, 0, 0, 0.707]))
    assert result["status"] == "planned"
    assert np.allclose(result["resolved_eef_target"][3:], [2**-0.5, 0, 0, 2**-0.5])


def test_enabled_nominal_tcp_uses_public_geometric_offset(session, monkeypatch):
    import agentbench.runtime.goal_planner as module

    monkeypatch.setattr(
        module,
        "nominal_tcp_calibration",
        lambda _: dict(
            definition="fixture_public_URDF_geometry",
            exact_physical_contact_point=False,
            position_in_link6=[0.15, 0, 0],
            quaternion_wxyz_in_link6=[1, 0, 0, 0],
        ),
    )
    host = GoalPlannerHost(
        session, {"enable_nominal_tcp": True}, planner_factory=FakePlanner
    )
    assert host.capabilities()["supported_pose_frames"] == ["link6", "tcp"]
    assert host.capabilities()["pose_frame"] == "tcp"
    assert np.allclose(
        host.capabilities()["arms"]["left"]["tcp_pose"][:3], [0.45, 0.1, 0.95]
    )
    arguments = request(quaternion_wxyz=[2**-0.5, 0, 0, 2**-0.5])
    arguments["pose_frame"] = "tcp"
    result = host.plan(arguments)
    assert result["status"] == "planned"
    assert np.allclose(result["resolved_eef_target"][:3], [0.4, 0.05, 0.95])


def test_nominal_tcp_stays_fixed_when_contact_deflects_fingers(session, monkeypatch):
    import agentbench.runtime.goal_planner as module

    monkeypatch.setattr(
        module,
        "nominal_tcp_calibration",
        lambda _: dict(
            definition="fixture_symmetric_reference_TCP",
            exact_physical_contact_point=False,
            position_in_link6=[0.15, 0, 0],
            quaternion_wxyz_in_link6=[1, 0, 0, 0],
        ),
    )
    session.env.robot_manager.get_end_effector_real_val = lambda _: {0: [0.04, 0.03]}
    host = GoalPlannerHost(
        session, {"enable_nominal_tcp": True}, planner_factory=FakePlanner
    )
    capabilities = host.capabilities()
    assert capabilities["supported_pose_frames"] == ["link6", "tcp"]
    assert capabilities["pose_frame"] == "tcp"
    calibration = capabilities["arms"]["left"]["calibration"]
    assert calibration["actual_finger_joint_symmetry_error_m"] == pytest.approx(0.01)
    assert calibration["exact_physical_contact_point"] is False
    assert np.allclose(capabilities["arms"]["left"]["tcp_pose"][:3], [0.45, 0.1, 0.95])
    arguments = request()
    arguments["pose_frame"] = "tcp"
    assert host.plan(arguments)["status"] == "planned"


def test_request_budget_does_not_initialize_or_replan_again(session):
    host = GoalPlannerHost(
        session, {"max_planner_calls": 1}, planner_factory=FakePlanner
    )
    first = host.plan(request())
    second = host.plan(request())
    assert first["status"] == "planned"
    assert second["failure_category"] == "planner_call_budget"
    assert len(host.planners["left"].calls) == 1


def test_changed_fingers_rebuild_unknown_collision_geometry(session):
    constructed = []

    class RecordingPlanner(FakePlanner):
        def __init__(self, robot, base, fingers, dt, config):
            constructed.append(fingers.copy())
            super().__init__(robot, base, fingers, dt, config)

    host = GoalPlannerHost(session, {}, planner_factory=RecordingPlanner)
    assert host.plan(request())["status"] == "planned"
    session.env.robot_manager.get_end_effector_real_val = lambda _: {0: [0.01, 0.01]}
    second = host.plan(request())
    assert second["status"] == "planned"
    assert len(constructed) == 2
    assert np.array_equal(constructed[1], [0.01, 0.01])
    assert second["diagnostics"]["planner_reused"] is False


def test_proved_finger_independent_geometry_can_reuse_planner(session):
    constructed = []

    class IndependentPlanner(FakePlanner):
        finger_collision_independent = True

        def __init__(self, *args):
            constructed.append(1)
            super().__init__(*args)

    host = GoalPlannerHost(session, {}, planner_factory=IndependentPlanner)
    host.plan(request())
    session.env.robot_manager.get_end_effector_real_val = lambda _: {0: [0.01, 0.01]}
    second = host.plan(request())
    assert len(constructed) == 1 and second["diagnostics"]["planner_reused"]
    assert second["diagnostics"]["measured_finger_joints_m"] == [0.01, 0.01]
    assert second["diagnostics"]["cached_locked_finger_joints_m"] == [0.04, 0.04]


def test_base_change_rebuilds_even_finger_independent_geometry(session):
    constructed = []

    class IndependentPlanner(FakePlanner):
        finger_collision_independent = True

        def __init__(self, *args):
            constructed.append(args[1])
            super().__init__(*args)

    host = GoalPlannerHost(session, {}, planner_factory=IndependentPlanner)
    host.plan(request())
    session.env.robot_manager.get_link_pose = lambda *_args, **_kwargs: {
        0: [0, 0.01, 0.74, 1, 0, 0, 0]
    }
    second = host.plan(request())
    assert len(constructed) == 2 and not second["diagnostics"]["planner_reused"]


def test_native_step_budget_rejects_whole_plan_not_truncates(session):
    session.metadata["max_episode_steps"] = 6
    host = GoalPlannerHost(session, {}, planner_factory=FakePlanner)
    result = host.plan(request())
    assert result["failure_category"] == "remaining_native_step_budget"
    assert result["actions"] == []


def test_timeout_quarantines_no_second_planning_call(session):
    class TimeoutPlanner(FakePlanner):
        def plan(self, *_):
            raise PlanningDeadline("fixture deadline")

    host = GoalPlannerHost(session, {}, planner_factory=TimeoutPlanner)
    first = host.plan(request())
    second = host.plan(request())
    assert first["failure_category"] == "planner_timeout"
    assert second["failure_category"] == "planner_quarantined_after_timeout"
    assert host.calls == 1


def test_native_refusal_diagnostics_preserved(session):
    class Refusal(FakePlanner):
        def plan(self, *_):
            return dict(
                status="rejected",
                failure_category="planner_refused",
                diagnostics=dict(raw_status="IK_FAIL", status_detail_available=True),
            )

    result = GoalPlannerHost(session, {}, planner_factory=Refusal).plan(request())
    assert result["status"] == "rejected" and result["actions"] == []
    assert result["diagnostics"]["raw_status"] == "IK_FAIL"


def test_native_planner_exception_is_explicit(session):
    def unavailable(*_):
        raise ImportError("cuRobo unavailable")

    result = GoalPlannerHost(session, {}, planner_factory=unavailable).plan(request())
    assert result["failure_category"] == "planner_unavailable"
    assert result["error_type"] == "ImportError"


def test_trajectory_start_must_match_measured_robot(session):
    class WrongStart(FakePlanner):
        def plan(self, *_):
            return dict(
                status="planned",
                position=np.ones((2, 6)) * 0.5,
                source_dt=0.04,
                diagnostics={},
            )

    result = GoalPlannerHost(session, {}, planner_factory=WrongStart).plan(request())
    assert result["status"] == "rejected"
    assert "does not start" in result["message"]
    assert result["actions"] == []


def test_minimal_native_factory_uses_only_single_planner_and_base_transform(
    tmp_path, monkeypatch
):
    """Exercise our cuRobo2 adaptation without importing torch, Isaac or CUDA."""
    import agentbench.runtime.goal_planner as module

    names = [f"joint{i}" for i in range(1, 7)]
    urdf = tmp_path / "robot.urdf"
    links = '<link name="base_link"/>' + "".join(
        f'<link name="link{i}"/>' for i in range(1, 9)
    )
    joints = "".join(
        f'<joint name="joint{i}" type="revolute"><parent link="{("base_link" if i == 1 else "link" + str(i - 1))}"/><child link="link{i}"/></joint>'
        for i in range(1, 7)
    )
    joints += "".join(
        f'<joint name="joint{i}" type="prismatic"><parent link="link6"/><child link="link{i}"/></joint>'
        for i in (7, 8)
    )
    urdf.write_text(f"<robot>{links}{joints}</robot>")
    source = tmp_path / "curobo.yml"
    source.write_text(
        json.dumps(
            dict(
                robot_cfg=dict(
                    kinematics=dict(
                        base_link="base_link",
                        tool_frames=["link6"],
                        collision_link_names=["link6"],
                        mesh_link_names=["link6"],
                        collision_spheres={"link6": []},
                        cspace=dict(
                            joint_names=names + ["joint8", "joint7"],
                            default_joint_position=[0] * 8,
                            velocity_scale=[1] * 8,
                        ),
                    )
                ),
                planner=dict(frame_bias=[0, 0, 0]),
            )
        )
    )
    captured = {}

    class Adapter:
        def _build_robot_and_scene_cfg(self, yml, _):
            return {"robot_cfg": yml["robot_cfg"]}, None

        def _build_motion_planner_cfg(self, size):
            assert size == 1
            captured["configuration"] = copy.deepcopy(self.robot_cfg)
            captured["scene"] = copy.deepcopy(self.scene_model)
            return self

        def _build_goal_pose(self, position, quat):
            return list(position) + list(quat)

        def _build_joint_state(self, current):
            return current

        def _is_success(self, value):
            return bool(value)

        def _extract_trajectory(self, points, **kwargs):
            assert kwargs["traj_joint_names"] == names
            return points

    class MotionPlanner:
        def __init__(self, cfg):
            # Mirror actual cuRobo2 loader: only tool/collision chains are built.
            # Explicitly locking absent joint7 therefore raises KeyError before
            # initialize_tensors' later extra-cspace-lock path can run.
            kin = cfg.robot_cfg["robot_cfg"]["kinematics"]
            for name in dict(kin.get("lock_joints") or {}):
                if name not in names:
                    raise KeyError(name)
            cspace = kin["cspace"]
            extras = [name for name in cspace["joint_names"] if name not in names]
            locked = SimpleNamespace(
                joint_names=extras,
                position=np.array(
                    [
                        cspace["default_joint_position"][
                            cspace["joint_names"].index(name)
                        ]
                        for name in extras
                    ]
                ),
            )
            self.kinematics = SimpleNamespace(lock_jointstate=locked)
            self.ik_solver = SimpleNamespace(
                kinematics=SimpleNamespace(lock_jointstate=copy.deepcopy(locked))
            )
            self.joint_names, self.tool_frames = names, ["link6"]

        def warmup(self, **kwargs):
            captured["warmup"] = kwargs

        def plan_pose(self, **kwargs):
            captured["plan"] = kwargs
            return SimpleNamespace(
                success=True,
                status="fixture success",
                solve_time=0.02,
                get_interpolated_plan=lambda: SimpleNamespace(
                    position=np.zeros((2, 6)), joint_names=names
                ),
            )

    native = SimpleNamespace(
        CuroboPlanner=Adapter, MotionPlanner=MotionPlanner, DeviceCfg=lambda: None
    )
    original_import = module.import_module
    monkeypatch.setattr(
        module,
        "import_module",
        lambda name: (
            native
            if name == "env.planner_manager.curobo_planner"
            else original_import(name)
        ),
    )
    robot = SimpleNamespace(
        curobo_yml_path=str(source),
        urdf_path=str(urdf),
        arm_joints_name=names,
        gripper_joints_name=["joint7", "joint8"],
        ee_link_name="link6",
    )
    base = [0.25, -0.25, 0.74, 2**-0.5, 0, 0, 2**-0.5]
    config = validate_goal_planner_config({"table_plane_z_m": 0.74})
    planner = NativeCuroboGoalPlanner(robot, base, [0.04, 0.03], 0.04, config)
    result = planner.plan(np.zeros(6), [0.25, 0.05, 0.94, 1, 0, 0, 0], base)
    assert result["status"] == "planned"
    kinematics = captured["configuration"]["robot_cfg"]["kinematics"]
    assert kinematics["cspace"]["joint_names"] == names + ["joint8", "joint7"]
    assert kinematics["cspace"]["default_joint_position"][-2:] == [0.03, 0.04]
    assert kinematics["lock_joints"] is None
    assert planner.adapter.cspace_joint_names == names
    assert planner.verified_finger_locks == dict(
        trajopt=dict(joint7=0.04, joint8=0.03), ik=dict(joint7=0.04, joint8=0.03)
    )
    bad_cfg = copy.deepcopy(captured["configuration"])
    bad_cfg["robot_cfg"]["kinematics"]["lock_joints"] = dict(joint7=0.04, joint8=0.03)
    with pytest.raises(KeyError, match="joint7"):
        MotionPlanner(SimpleNamespace(robot_cfg=bad_cfg))
    assert captured["warmup"] == dict(enable_graph=False, num_warmup_iterations=1)
    assert captured["plan"]["max_attempts"] == config["planner_attempts"]
    assert captured["plan"]["enable_graph_attempt"] > config["planner_attempts"]
    assert np.allclose(captured["plan"]["goal_tool_poses"][:3], [0.3, 0, 0.2])
    assert captured["scene"]["cuboid"]["declared_static_table"]["dims"] == [3, 3, 0.05]
    changed = json.loads(source.read_text())
    changed["planner"]["frame_bias"] = [0.01, 0, 0]
    source.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="Nonzero native frame_bias"):
        NativeCuroboGoalPlanner(robot, base, [0.04, 0.04], 0.04, config)


def test_retiming_preserves_knots_endpoint_and_velocity():
    config = validate_goal_planner_config()
    points = np.array([[0.2] * 6, [-0.1] * 6, [0.35] * 6])
    output, receipt = retime_trajectory(
        points,
        np.zeros(6),
        [[-2, 2]] * 6,
        source_dt=0.001,
        control_dt=0.04,
        config=config,
    )
    assert (
        np.max(np.abs(np.diff(np.r_[np.zeros((1, 6)), output], axis=0))) <= 0.04 + 1e-12
    )
    assert all(any(np.array_equal(point, row) for row in output) for point in points)
    assert np.array_equal(output[-1], points[-1])
    assert receipt["planner_endpoint_changed"] is False


@pytest.mark.parametrize(
    "position,source_dt",
    [
        ([[3] * 6], 0.04),
        ([[float("nan")] * 6], 0.04),
        ([[0] * 7], 0.04),
        ([], 0.04),
        ([[0] * 6], 0),
    ],
)
def test_malformed_trajectories_refused(position, source_dt):
    with pytest.raises(ValueError):
        retime_trajectory(
            position,
            np.zeros(6),
            [[-2, 2]] * 6,
            source_dt=source_dt,
            control_dt=0.04,
            config=validate_goal_planner_config(),
        )


def test_retiming_budget_never_clips_target():
    with pytest.raises(ValueError, match="max_trajectory_steps"):
        retime_trajectory(
            [[1] * 6],
            np.zeros(6),
            [[-2, 2]] * 6,
            source_dt=0.04,
            control_dt=0.04,
            config=validate_goal_planner_config({"max_trajectory_steps": 2}),
        )


def test_declared_table_is_transformed_into_actual_base():
    base = [0.25, -0.25, 0.74, 2**-0.5, 0, 0, 2**-0.5]
    world = static_table_world(base, plane_z_m=0.74, dimensions_m=[3, 3, 0.05])
    table = world["cuboid"]["declared_static_table"]
    environment_pose = pose_matrix(base[:3], base[3:]) @ pose_matrix(
        table["pose"][:3], table["pose"][3:]
    )
    assert np.allclose(environment_pose[:3, 3], [0, 0, 0.715])
    assert np.allclose(environment_pose[:3, :3], np.eye(3))


def test_table_coverage_only_when_explicitly_configured(session):
    host = GoalPlannerHost(session, {"table_plane_z_m": 0.74})
    assert host.capabilities()["collision_coverage"]["table"] is True


def test_install_preserves_existing_dispatch_and_identity(session):
    class Session:
        def dispatch(self, operation, arguments):
            return (operation, arguments)

        def _check_identity(self, episode_id, step_id):
            assert episode_id == self.episode_id and step_id == self.step_id

    install_goal_planner(Session, {}, planner_factory=FakePlanner)
    instance = Session()
    instance.__dict__.update(session.__dict__)
    assert instance.dispatch("old", {"x": 1}) == ("old", {"x": 1})
    assert instance.dispatch("goal_plan", request())["status"] == "planned"
    with pytest.raises(AssertionError):
        instance.dispatch("goal_capabilities", dict(episode_id="ep", step_id=3))
    instance.finished = True
    assert (
        instance.dispatch("goal_capabilities", dict(episode_id="ep", step_id=4))[
            "physical_steps"
        ]
        == 0
    )
    with pytest.raises(ValueError, match="episode end"):
        instance.dispatch("goal_plan", request())


@pytest.mark.parametrize(
    "value",
    [
        {"planner_attempts": 0},
        {"max_plan_seconds": float("inf")},
        {"max_joint_step_rad": -1},
        {"enable_nominal_tcp": "yes"},
        {"unknown": 1},
        {"table_plane_z_m": float("nan")},
    ],
)
def test_bad_config_fails(value):
    with pytest.raises(ValueError):
        validate_goal_planner_config(value)


def test_nominal_tcp_fails_closed_on_unknown_robot(tmp_path):
    path = tmp_path / "robot.urdf"
    path.write_text("<robot/>")
    with pytest.raises(ValueError, match="finger attachment"):
        nominal_tcp_calibration(path)


def test_collision_independence_requires_complete_explicit_ancestor_proof(tmp_path):
    urdf = tmp_path / "robot.urdf"
    urdf.write_text(
        """<robot>
        <link name="base_link"/><link name="link6"/><link name="finger"/>
        <joint name="arm" type="revolute"><parent link="base_link"/><child link="link6"/></joint>
        <joint name="joint7" type="prismatic"><parent link="link6"/><child link="finger"/></joint>
        </robot>"""
    )
    config = dict(
        collision_spheres={"link6": []},
        collision_link_names=["link6"],
        mesh_link_names=["link6"],
        extra_links={},
    )
    proof = prove_finger_collision_independence(urdf, config, ["joint7"])
    assert proof["proved"] and proof["finger_links_covered"] is False
    config["collision_link_names"].append("finger")
    proof = prove_finger_collision_independence(urdf, config, ["joint7"])
    assert not proof["proved"] and proof["reason"] == "finger_dependent_collision_link"
    config["collision_spheres"] = "external.yml"
    assert not prove_finger_collision_independence(urdf, config, ["joint7"])["proved"]


def test_inactive_finger_locks_use_full_cspace_defaults_and_in_tree_locks_remain_explicit(
    tmp_path,
):
    urdf = tmp_path / "robot.urdf"
    urdf.write_text(
        """<robot><link name="base_link"/><link name="link6"/><link name="finger"/>
        <joint name="arm" type="revolute"><parent link="base_link"/><child link="link6"/></joint>
        <joint name="joint7" type="prismatic"><parent link="link6"/><child link="finger"/></joint>
        </robot>"""
    )
    config = dict(
        tool_frames=["link6"],
        collision_link_names=["link6"],
        cspace=dict(joint_names=["arm", "joint7"], default_joint_position=[0, 0.02]),
    )
    strategy = partition_native_joint_locks(urdf, config, dict(joint7=0.04))
    assert strategy["inactive_cspace_locks"] == dict(joint7=0.04)
    assert config["lock_joints"] is None
    assert config["cspace"]["default_joint_position"] == [0, 0.04]
    config["collision_link_names"].append("finger")
    strategy = partition_native_joint_locks(urdf, config, dict(joint7=0.03))
    assert strategy["explicit_tree_locks"] == dict(joint7=0.03)
    assert config["lock_joints"] == dict(joint7=0.03)
    assert not strategy["inactive_cspace_locks"]


def test_initialization_keyerror_is_infrastructure_with_private_traceback(session):
    def broken_native(*_):
        raise KeyError("joint7")

    result = GoalPlannerHost(session, {}, planner_factory=broken_native).plan(request())
    assert result["failure_category"] == "planner_unavailable"
    assert result["failure_stage"] == "planner_initialization"
    assert "failure_traceback" not in result
    files = list((session.episode_root / "private/goal_plans").glob("*.json"))
    trace = json.loads(files[0].read_text())["private_trace"]["failure_traceback"]
    assert "KeyError: 'joint7'" in trace


def test_pose_round_trip():
    value = [0.2, -0.1, 0.9, 0.707, 0, 0, 0.707]
    matrix = pose_matrix(value[:3], value[3:])
    actual = matrix_pose(matrix)
    assert np.allclose(actual[:3], value[:3])
    assert np.allclose(pose_matrix(actual[:3], actual[3:]), matrix)


def test_world_only_mount_pair_filter_keeps_self_and_moving_arm_geometry():
    original = np.array(
        [[[[0, 0, 0.03, 0.04], [0, 0, 0.1, 0.03], [0.1, 0, 0.2, 0.03]]]]
    )
    state = SimpleNamespace(robot_spheres=original, other="unchanged")

    class Checker:
        def get_sphere_distance(self, candidate):
            return candidate.robot_spheres.copy()

        def get_swept_sphere_distance_raw(self, candidate):
            return candidate.copy()

    checker = Checker()
    install_fixed_mount_world_filter(checker, [0])
    world = checker.get_sphere_distance(state)
    assert world[0, 0, 0, 3] == -1
    assert np.array_equal(world[..., 1:, :], original[..., 1:, :])
    assert (
        state.robot_spheres[0, 0, 0, 3] == 0.04
    )  # Self-cost still sees the original radius.
    assert checker.get_swept_sphere_distance_raw(original)[0, 0, 0, 3] == -1
    assert original[0, 0, 0, 3] == 0.04


def test_only_proven_root_mount_spheres_can_be_table_exempt(tmp_path):
    urdf = tmp_path / "robot.urdf"
    urdf.write_text(
        """<robot><link name="base_link"/><link name="link6"/>
        <joint name="moving" type="revolute"><parent link="base_link"/><child link="link6"/></joint></robot>"""
    )
    kinematics = dict(
        base_link="base_link",
        collision_spheres={
            "base_link": [
                dict(center=[0, 0, 0.03], radius=0.04),
                dict(center=[0, 0, 0.1], radius=0.01),
            ],
            "link6": [dict(center=[0, 0, 0.03], radius=0.04)],
        },
    )
    contacts = fixed_mount_table_contacts(
        urdf,
        kinematics,
        [0, 0, 0.765, 1, 0, 0, 0],
        plane_z_m=0.765,
        dimensions_m=[3, 3, 0.05],
    )
    assert len(contacts) == 1 and contacts[0]["link"] == "base_link"
    assert contacts[0]["penetration_m"] == pytest.approx(0.01)
    assert contacts[0]["robot_self_collision_geometry_changed"] is False


def test_solver_observer_reports_actual_calls_without_adding_attempts():
    calls = []

    class Solver:
        def solve_pose(self, goal):
            calls.append(goal)
            return SimpleNamespace(
                success=np.array([[False, False]]),
                feasible=np.array([[False, False]]),
                position_error=np.array([[0.000001, 0.000002]]),
                total_time=0.05,
            )

    solver = Solver()
    planner = SimpleNamespace(ik_solver=solver)
    receipts = []
    with observe_solver_results(planner, receipts):
        solver.solve_pose("one original query")
    assert calls == ["one original query"]
    assert len(receipts) == 1 and receipts[0]["success_count"] == 0
    assert receipts[0]["feasible_count"] == 0
    assert receipts[0]["position_error"]["minimum"] == pytest.approx(1e-6)
    assert "solve_pose" not in vars(solver)
