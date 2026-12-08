"""Exact native gripper interpretation from independently bound goal sensors."""

from copy import deepcopy

import numpy as np
import pytest

from agentbench.process_evidence import GOAL_PHYSICAL_SCHEMA, ProcessEvidenceInvalid
from agentbench.process_semantics import PredicateInterpreter, SemanticSession
from agentbench.storage import file_sha, read_json, write_new


def frame(*, goal=False, openings=(1.0, 1.0)):
    result = dict(
        episode_id="goal-semantics-fixture",
        native_step_id=0,
        measurements=dict(
            robot_measured_state={
                f"{arm}_ee_joint_state": [value]
                for arm, value in zip(("left", "right"), openings)
            }
        ),
        events=[],
    )
    if goal:
        result["robot_physical_source"] = {"schema": GOAL_PHYSICAL_SCHEMA}
    return result


def opened(value, threshold=0.8):
    return PredicateInterpreter(value, {}).evaluate(
        "is_all_gripper_open", {"open_threshold": threshold}
    )


@pytest.mark.parametrize(
    "values,expected", [((0.8, 0.8), True), ((1, 0.79), False), ((0, 0), False)]
)
def test_legacy_recording_keeps_its_original_interpretation(values, expected):
    value = frame(openings=values)
    original = deepcopy(value)
    assert opened(value).value is expected
    assert value == original


@pytest.mark.parametrize(
    "native,public,expected",
    [([0.5, 1.0], (1, 1), False), ([0.8, 0.8], (0, 0), True)],
)
def test_goal_uses_private_native_mean_instead_of_public_primary_or_intent(
    native, public, expected
):
    value = frame(goal=True, openings=public)
    value["_native_gripper_open_normalized"] = native
    robot = value["measurements"]["robot_measured_state"]
    robot["legacy_native_gripper_control_feedback"] = {"left": [1], "right": [1]}
    robot["left_gripper_opening_command"] = 1
    robot["right_gripper_opening_command"] = 1
    assert opened(value).value is expected


@pytest.mark.parametrize("native", [None, [1], [1, float("nan")], [1, 1, 1]])
def test_goal_never_substitutes_public_values_for_missing_or_invalid_native_inputs(
    native,
):
    value = frame(goal=True)
    if native is not None:
        value["_native_gripper_open_normalized"] = native
    assert opened(value).value is None


def test_exact_native_event_can_resolve_missing_raw_interpretation_at_cutoff():
    value = frame(goal=True)
    value["events"] = [
        dict(
            kind="predicate",
            status="returned",
            native_control_step=0,
            predicate_name="is_all_gripper_open",
            observed_via="parser_method",
            arguments={"positional": [{"open_threshold": 0.8}]},
            sequence=0,
            return_value=0.0,
        )
    ]
    assert opened(value).value is False
    value["native_step_id"] = 1
    assert opened(value).value is None


def reader_fixture(tmp_path, *, fingers, scales, signs):
    """Exercise the real private reader without bypassing source hash checks."""
    source_path = tmp_path / "private/process_robot_state/step-000000.npz"
    source_path.parent.mkdir(parents=True)
    np.savez_compressed(
        source_path,
        schema=np.array(GOAL_PHYSICAL_SCHEMA),
        episode_id=np.array("goal-semantics-fixture"),
        native_step_id=np.array(0, dtype=np.int64),
        arm_joint_positions_rad=np.zeros((2, 6)),
        finger_joint_positions_m=np.asarray(fingers, dtype=float),
        eef_poses_environment_wxyz=np.array([[0, 0, 0, 1, 0, 0, 0]] * 2),
        gripper_scale_m=np.asarray(scales, dtype=float),
        gripper_move_sign=np.asarray(signs, dtype=np.int64),
        finger_joint_drive_targets_m=np.zeros((2, 2)),
        drive_target_available=np.array([False, False]),
    )
    truth_path = tmp_path / "private/sim_trace/step-000000.json"
    write_new(truth_path, {"private_truth_marker": True})
    value = frame(goal=True)
    value["robot_physical_source"] = dict(
        schema=GOAL_PHYSICAL_SCHEMA,
        path=source_path.relative_to(tmp_path).as_posix(),
        sha256=file_sha(source_path),
    )
    value["truth"] = dict(
        path=truth_path.relative_to(tmp_path).as_posix(), sha256=file_sha(truth_path)
    )
    frame_path = tmp_path / "private/process_trace/step-000000.json"
    write_new(frame_path, value)
    session = SemanticSession.__new__(SemanticSession)
    session.root = tmp_path
    session.receipt = dict(
        episode_id=value["episode_id"],
        frames=[
            dict(
                step_id=0,
                frame_sha256=file_sha(frame_path),
                truth=value["truth"],
                robot_physical_source=value["robot_physical_source"],
            )
        ],
    )
    return session, source_path, frame_path


@pytest.mark.parametrize("signs", [[1, 1], [-1, -1], [1, -1]])
def test_reader_replays_both_fingers_mean_with_scale_without_drive_sign_or_clipping(
    tmp_path, signs
):
    session, _, frame_path = reader_fixture(
        tmp_path,
        fingers=[[0.05, 0.01], [0.1, 0.12]],
        scales=[[0.01, 0.05], [0.02, 0.1]],
        signs=signs,
    )
    before = frame_path.read_bytes()
    value, truth = session._read_frame(0)
    np.testing.assert_allclose(value["_native_gripper_open_normalized"], [0.5, 1.125])
    assert truth == {"private_truth_marker": True}
    assert opened(value).value is False
    assert opened(value, threshold=0.5).value is True
    assert frame_path.read_bytes() == before
    assert "_native_gripper_open_normalized" not in read_json(frame_path)


def test_reader_rejects_changed_raw_fingers_instead_of_using_public_measurements(
    tmp_path,
):
    session, source_path, _ = reader_fixture(
        tmp_path,
        fingers=[[0, 0], [0, 0]],
        scales=[[0, 0.044], [0, 0.044]],
        signs=[1, 1],
    )
    source_path.write_bytes(source_path.read_bytes() + b"changed")
    with pytest.raises(ProcessEvidenceInvalid, match="checksum_mismatch"):
        session._read_frame(0)


def test_legacy_reader_does_not_add_or_require_a_physical_source(tmp_path):
    value = frame()
    truth = tmp_path / "private/truth.json"
    write_new(truth, {})
    value["truth"] = dict(path="private/truth.json", sha256=file_sha(truth))
    path = tmp_path / "private/process_trace/step-000000.json"
    write_new(path, value)
    session = SemanticSession.__new__(SemanticSession)
    session.root = tmp_path
    session.receipt = dict(frames=[dict(frame_sha256=file_sha(path))])
    loaded, _ = session._read_frame(0)
    assert loaded == value
    assert opened(loaded).value is True


def test_derived_source_binding_includes_only_cutoff_raw_source(tmp_path, monkeypatch):
    import agentbench.process_semantics as semantics

    session, source_path, _ = reader_fixture(
        tmp_path,
        fingers=[[0.044, 0], [0.044, 0.044]],
        scales=[[0, 0.044], [0, 0.044]],
        signs=[1, -1],
    )
    seal = tmp_path / "EVIDENCE_MANIFEST.json"
    write_new(seal, {})
    session.source_seal = file_sha(seal)
    session.receipt.update(task_name="fixture", native_control_steps=0)
    session.spec = {}
    session.contract = {"native_reward_registration": {}}
    session.contract_path = tmp_path / "private/process_capture_contract.json"
    write_new(session.contract_path, {})
    session.native_sources_path = tmp_path / "private/native_sources.json"
    write_new(session.native_sources_path, {})
    session.source_refs = []
    session.initial, session.initial_truth = session._read_frame(0)
    session._history = lambda cutoff: {"steps": [], "status": "not_required"}
    private = "_native_gripper_open_normalized"

    def evaluate(spec, frames, truths, **kwargs):
        assert frames[-1][private] == [0.5, 1]
        return {"private": {}}

    monkeypatch.setattr(semantics, "evaluate_semantics", evaluate)
    result = session.at(0)
    assert (
        dict(
            path="private/process_robot_state/step-000000.npz",
            sha256=file_sha(source_path),
        )
        in result["source_bindings"]["evidence"]
    )
    assert private not in str(result)
