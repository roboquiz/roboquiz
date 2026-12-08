"""New physical gripper evidence is independently bound; legacy stays strict."""

from copy import deepcopy

import numpy as np
import pytest

from agentbench.process_evidence import (
    GOAL_PHYSICAL_SCHEMA,
    ProcessEvidenceInvalid,
    _goal_physical_source,
    _public_measurements,
    open_process_prefix,
    verify_initial_process_capture,
    verify_process_evidence,
)
from agentbench.process_questions import (
    LEGACY_GRIPPER_FEEDBACK_SEMANTICS,
    PHYSICAL_GRIPPER_MEASUREMENT_SEMANTICS,
    ProcessContractError,
    _measurements,
)
from agentbench.storage import file_sha, read_json, seal_directory, write_new
from test_process_evidence import descriptor, frame, replace_json, sample_recording


def goal_recording(root, *, steps=2, drives=True):
    sample_recording(root, steps=steps)
    replace_json(
        root / "private/process_capture_contract.json",
        lambda value: value.update(robot_measurement_protocol=GOAL_PHYSICAL_SCHEMA),
    )
    for step in range(steps + 1):
        obs_path = root / f"sim/episode-a/observations/{step:06d}.npz"
        with np.load(obs_path, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        arrays["states"] = np.array(([0.1] * 6 + [0.045]) * 2)
        np.savez_compressed(obs_path, **arrays)
        relative = f"private/process_robot_state/step-{step:06d}.npz"
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            root / relative,
            schema=np.array(GOAL_PHYSICAL_SCHEMA),
            episode_id=np.array("episode-a"),
            native_step_id=np.array(step, dtype=np.int64),
            arm_joint_positions_rad=np.array([[0.1] * 6] * 2),
            finger_joint_positions_m=np.array([[0.00352, 0.00351]] * 2),
            eef_poses_environment_wxyz=np.array([[0, 0, 0, 1, 0, 0, 0]] * 2),
            gripper_scale_m=np.array([[0.0, 0.044]] * 2),
            gripper_move_sign=np.array([1, -1], dtype=np.int64),
            finger_joint_drive_targets_m=np.array(
                [[0.00198, 0.00197]] * 2 if drives else [[0.0, 0.0]] * 2
            ),
            drive_target_available=np.array([drives, drives], dtype=bool),
        )

        def update(row):
            row["observation"] = descriptor(root, str(obs_path.relative_to(root)))
            row["robot_physical_source"] = {
                "schema": GOAL_PHYSICAL_SCHEMA,
                **descriptor(root, relative),
            }
            robot = row["measurements"]["robot_measured_state"]
            for arm, normalized in (("left", 0.08), ("right", 0.92)):
                robot[f"{arm}_arm_joint_state"] = [0.1] * 6
                robot[f"{arm}_ee_joint_state"] = [normalized]
                robot[f"{arm}_actual_finger_joints_m"] = [0.00352, 0.00351]
                robot[f"{arm}_native_drive_target_finger_joints_m"] = (
                    [0.00198, 0.00197] if drives else None
                )
            robot["legacy_native_gripper_control_feedback"] = {
                "left": [0.045],
                "right": [0.045],
            }
            robot["legacy_gripper_feedback_semantics"] = (
                LEGACY_GRIPPER_FEEDBACK_SEMANTICS
            )

        replace_json(frame(root, step), update)
        if step:
            replace_json(
                root / f"sim/episode-a/action_{step - 1:06d}.json",
                lambda row: row["obs"].update(states=arrays["states"].tolist()),
            )
    return root


def change_source(root, change, *, step=0):
    row_path = frame(root, step)
    source_path = root / read_json(row_path)["robot_physical_source"]["path"]
    with np.load(source_path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    change(arrays)
    np.savez_compressed(source_path, **arrays)
    replace_json(
        row_path,
        lambda row: row["robot_physical_source"].update(sha256=file_sha(source_path)),
    )


@pytest.mark.parametrize("drives", [True, False])
def test_goal_physical_state_legacy_feedback_and_intent_are_distinct(tmp_path, drives):
    initial_root = goal_recording(tmp_path / "initial", steps=0, drives=drives)
    initial = verify_initial_process_capture(initial_root, "episode-a")
    assert initial["robot_measurement_protocol"] == GOAL_PHYSICAL_SCHEMA
    assert initial["robot_physical_source"]["sha256"] == file_sha(
        initial_root / "private/process_robot_state/step-000000.npz"
    )
    root = goal_recording(tmp_path / "complete", drives=drives)
    receipt = verify_process_evidence(root)
    assert receipt["verified"]
    assert receipt["frames"][1]["robot_physical_source"]["path"].endswith("000001.npz")
    seal_directory(root)
    prefix = open_process_prefix(root, 1)
    assert "robot_physical_source" not in prefix["frames"][1]
    measured = prefix["frames"][1]["measurements"]
    robot = measured["robot_measured_state"]
    assert robot["left_ee_joint_state"] == [0.08]
    assert robot["right_ee_joint_state"] == [0.92]
    assert robot["legacy_native_gripper_control_feedback"]["left"] == [0.045]
    _measurements(measured)
    public = deepcopy(measured)
    public["robot_measured_state"].update(
        left_gripper_opening_command=0.0,
        right_gripper_opening_command=1.0,
        physical_gripper_measurement_semantics=PHYSICAL_GRIPPER_MEASUREMENT_SEMANTICS,
    )
    assert _public_measurements(public) == public
    _measurements(public)


@pytest.mark.parametrize(
    "change,reason",
    [
        (lambda arrays: arrays.update(native_step_id=np.array(1)), "identity"),
        (lambda arrays: arrays.update(native_step_id=np.array(True)), "identity"),
        (lambda arrays: arrays.update(episode_id=np.array("other")), "identity"),
        (lambda arrays: arrays.update(schema=np.array("future")), "identity"),
        (
            lambda arrays: arrays.update(gripper_move_sign=np.array([0, 1])),
            "source_invalid",
        ),
        (
            lambda arrays: arrays.update(gripper_move_sign=np.array([1.0, -1.0])),
            "source_invalid",
        ),
        (
            lambda arrays: arrays.update(gripper_scale_m=np.zeros((2, 2))),
            "source_invalid",
        ),
        (
            lambda arrays: arrays.update(drive_target_available=np.array([1, 1])),
            "source_invalid",
        ),
        (
            lambda arrays: arrays.update(
                arm_joint_positions_rad=np.full((2, 6), np.nan)
            ),
            "source_invalid",
        ),
        (
            lambda arrays: arrays.update(finger_joint_positions_m=np.zeros((2, 1))),
            "source_invalid",
        ),
        (
            lambda arrays: arrays.update(secret_object_pose=np.zeros(7)),
            "source_invalid",
        ),
        (lambda arrays: arrays.pop("gripper_scale_m"), "source_invalid"),
        (
            lambda arrays: arrays.update(arm_joint_positions_rad=np.ones((2, 6))),
            "physical_binding",
        ),
        (
            lambda arrays: arrays.update(
                eef_poses_environment_wxyz=np.tile([1, 0, 0, 1, 0, 0, 0], (2, 1))
            ),
            "physical_binding",
        ),
    ],
)
def test_goal_raw_source_is_strict_and_bound_to_native_arrays(tmp_path, change, reason):
    root = goal_recording(tmp_path, steps=0)
    change_source(root, change)
    with pytest.raises(ProcessEvidenceInvalid, match=reason):
        verify_initial_process_capture(root, "episode-a")


@pytest.mark.parametrize(
    "change",
    [
        lambda robot: robot.update(left_ee_joint_state=[0.045]),
        lambda robot: robot.update(left_actual_finger_joints_m=[0.01, 0.01]),
        lambda robot: robot.update(
            left_native_drive_target_finger_joints_m=[0.01, 0.01]
        ),
        lambda robot: robot.update(left_native_drive_target_finger_joints_m=None),
        lambda robot: robot["legacy_native_gripper_control_feedback"].update(
            left=[0.08]
        ),
    ],
)
def test_goal_json_self_consistency_cannot_replace_independent_source(tmp_path, change):
    root = goal_recording(tmp_path, steps=0)
    replace_json(
        frame(root, 0), lambda row: change(row["measurements"]["robot_measured_state"])
    )
    with pytest.raises(ProcessEvidenceInvalid, match="physical_binding"):
        verify_initial_process_capture(root, "episode-a")


def test_missing_drive_is_none_never_a_zero_measurement(tmp_path):
    root = goal_recording(tmp_path, steps=0, drives=False)
    replace_json(
        frame(root, 0),
        lambda row: row["measurements"]["robot_measured_state"].update(
            left_native_drive_target_finger_joints_m=[0.0, 0.0]
        ),
    )
    with pytest.raises(ProcessEvidenceInvalid, match="physical_binding"):
        verify_initial_process_capture(root, "episode-a")


@pytest.mark.parametrize(
    "mutation",
    ["missing_marker", "unknown_marker", "missing_source", "bad_hash", "wrong_path"],
)
def test_goal_physical_source_requires_explicit_bound_protocol(tmp_path, mutation):
    root = goal_recording(tmp_path, steps=0)
    contract = root / "private/process_capture_contract.json"
    if mutation == "missing_marker":
        replace_json(contract, lambda row: row.pop("robot_measurement_protocol"))
    elif mutation == "unknown_marker":
        replace_json(
            contract, lambda row: row.update(robot_measurement_protocol="unknown")
        )
    elif mutation == "missing_source":
        replace_json(frame(root, 0), lambda row: row.pop("robot_physical_source"))
    elif mutation == "bad_hash":
        replace_json(
            frame(root, 0),
            lambda row: row["robot_physical_source"].update(sha256="0" * 64),
        )
    else:
        original = root / "private/process_robot_state/step-000000.npz"
        other = original.with_name("step-000001.npz")
        other.write_bytes(original.read_bytes())
        replace_json(
            frame(root, 0),
            lambda row: row["robot_physical_source"].update(
                path=str(other.relative_to(root))
            ),
        )
    with pytest.raises(ProcessEvidenceInvalid):
        verify_initial_process_capture(root, "episode-a")


@pytest.mark.parametrize(
    "change",
    [
        lambda robot: robot.update(hidden_truth=[0, 0, 0]),
        lambda robot: robot.pop("right_actual_finger_joints_m"),
        lambda robot: robot.update(left_actual_finger_joints_m=[True, False]),
        lambda robot: robot.update(left_native_drive_target_finger_joints_m=[0.0]),
        lambda robot: robot.update(legacy_gripper_feedback_semantics="physical gap"),
        lambda robot: robot["legacy_native_gripper_control_feedback"].update(
            left=[0.0, 1.0]
        ),
        lambda robot: robot.update(left_gripper_opening_command=0.0),
        lambda robot: robot.update(
            left_gripper_opening_command=2.0,
            right_gripper_opening_command=0.0,
            physical_gripper_measurement_semantics=PHYSICAL_GRIPPER_MEASUREMENT_SEMANTICS,
        ),
    ],
)
def test_public_goal_schema_rejects_unknown_incomplete_or_mislabeled_fields(
    tmp_path, change
):
    root = goal_recording(tmp_path, steps=0)
    measured = read_json(frame(root, 0))["measurements"]
    change(measured["robot_measured_state"])
    with pytest.raises(ProcessContractError):
        _measurements(measured)
    with pytest.raises(ProcessEvidenceInvalid):
        _public_measurements(measured)


def test_legacy_calibration_cannot_silently_change_to_physical_gripper(tmp_path):
    root = sample_recording(tmp_path, steps=0)
    replace_json(
        frame(root, 0),
        lambda row: row["measurements"]["robot_measured_state"].update(
            left_ee_joint_state=[0.08]
        ),
    )
    with pytest.raises(ProcessEvidenceInvalid, match="robot_binding"):
        verify_initial_process_capture(root, "episode-a")


def test_raw_helper_checks_unavailable_drive_placeholder(tmp_path):
    root = goal_recording(tmp_path, steps=0, drives=False)
    change_source(
        root, lambda arrays: arrays.update(finger_joint_drive_targets_m=np.ones((2, 2)))
    )
    with pytest.raises(ProcessEvidenceInvalid, match="source_invalid"):
        _goal_physical_source(
            root, read_json(frame(root, 0))["robot_physical_source"], "episode-a", 0
        )


@pytest.mark.parametrize("drives", [True, False])
def test_actual_goal_recorder_to_initial_validator_round_trip(tmp_path, drives):
    from agentbench.runtime.goal_observation import capture_actual_robot_measurements
    from test_goal_physical_capture import prepare
    from test_process_capture import record_frame

    recorder, env, session, measured = prepare(tmp_path, drives=drives)
    session.env = env
    session.obs["states"] = np.array(([0.1] * 6 + [0.045]) * 2)
    for arm in ("left", "right"):
        measured["robot_measured_state"][f"{arm}_arm_joint_state"] = [0.1] * 6
        measured["robot_measured_state"][f"{arm}_ee_joint_state"] = [0.045]
    physical = capture_actual_robot_measurements(session, measured)
    write_new(
        tmp_path / "sim/reset.json",
        {
            "episode_id": session.episode_id,
            "step_id": 0,
            "metadata": {"control_dt": 0.04},
        },
    )
    record_frame(recorder, session, physical)
    receipt = verify_initial_process_capture(tmp_path, session.episode_id)
    assert receipt["verified"]
    assert receipt["robot_measurement_protocol"] == GOAL_PHYSICAL_SCHEMA
    assert env.take_action_cnt == [0]
    assert env.reward_manager.calls == 0
