"""Sampling and answer choices remain causal, bounded and unambiguous."""

import copy

import numpy as np
import pytest

from agentbench.process_probes import (
    _action_valid,
    select_candidates,
    select_checkpoints,
    select_history,
    _sampled_source,
    _materialize_prefix,
)
from agentbench.process_questions import (
    SAMPLED_HISTORY_POLICY,
    ProcessContractError,
    build_c3a_question,
    validate_public_prefix,
)
from agentbench.process_grounding import _project
from agentbench.storage import read_json, file_sha
from test_process_evidence import sample_recording
from test_process_questions import public_prefix, candidates


def test_default_checkpoints_do_not_depend_on_rewards_or_model_answers():
    assert select_checkpoints(0) == []
    assert select_checkpoints(1) == [1]
    assert select_checkpoints(5000) == [1, 1000, 2000, 3000, 4000, 5000]
    assert len(select_checkpoints(7)) == 6


def test_history_is_causal_bounded_and_preserves_demonstration_anchors():
    assert select_history(0) == [0]
    assert select_history(10, [2, 4, 6, 8, 9, 100]) == [0, 2, 4, 6, 8, 9, 10]
    assert max(select_history(100, range(200))) == 100
    assert len(select_history(5000)) == 7


def test_sampled_public_prefix_has_nine_image_limit_and_no_actions():
    prefix = public_prefix(6)
    prefix["history_policy"] = SAMPLED_HISTORY_POLICY
    prefix["actions"] = []
    for frame in prefix["frames"][:-1]:
        frame["images"] = frame["images"][:1]
    assert validate_public_prefix(prefix) == prefix
    assert sum(len(f["images"]) for f in prefix["frames"]) == 9
    invalid = copy.deepcopy(prefix)
    invalid["actions"] = [{"step_id": 1, "executed_action": [0] * 14}]
    with pytest.raises(ProcessContractError, match="budget"):
        validate_public_prefix(invalid)
    invalid = copy.deepcopy(prefix)
    invalid["frames"][0]["images"][0]["camera"] = "cam_left_wrist"
    with pytest.raises(ProcessContractError):
        validate_public_prefix(invalid)


def test_all_displayed_legal_choices_accepted_and_no_always_a_position():
    legal = [dict(skill="MOVE", object=f"obj_{i}", parameter=None) for i in range(4)]
    space = legal + [dict(skill="WAIT", object=None, parameter=None)]
    candidate, correct = select_candidates(legal, space, "frozen")
    assert len(candidate) == 4 and len(correct) == 3
    assert [c["action_id"] for c in candidate] == list("ABCD")
    assert select_candidates(legal, space, "frozen") == (candidate, correct)
    positions = {
        tuple(select_candidates(legal[:1], space, str(i))[1]) for i in range(30)
    }
    assert len(positions) > 1
    assert select_candidates(legal, legal, "no-wrong") == (None, [])


def test_c3a_exposes_same_identity_catalogue_without_private_target_labels():
    catalogue = [
        {"object_id": "obj_01", "description": "Projected instance centre at (5, 8)."}
    ]
    question = build_c3a_question(
        public_prefix(), "cp", candidates(), public_objects=catalogue
    )
    assert question["public_objects"] == catalogue
    assert "reference" not in question


def test_project_rejects_points_behind_camera_or_outside_frame():
    calibration = dict(
        T_environment_camera_opencv=np.eye(4).tolist(),
        intrinsic_matrix=[[10, 0, 50], [0, 10, 50], [0, 0, 1]],
        image_shape_hwc=[100, 100, 3],
    )
    assert _project([0, 0, 1], calibration) == [50, 50]
    assert _project([0, 0, -1], calibration) is None
    assert _project([10, 0, 1], calibration) is None


def test_unanchored_target_cannot_be_a_reference_or_distractor():
    operators = [
        dict(
            skill="PLACE",
            description="Place",
            object_mode="required",
            parameter_schema={
                "type": "object",
                "properties": {
                    "target": {"type": "string", "enum": ["obj_a", "obj_b"]}
                },
                "required": ["target"],
                "additionalProperties": False,
            },
        )
    ]
    assert _action_valid(
        dict(skill="PLACE", object="obj_a", parameter={"target": "obj_b"}),
        operators,
        {"obj_a", "obj_b"},
    )
    assert not _action_valid(
        dict(skill="PLACE", object="obj_a", parameter={"target": "secret_target"}),
        operators,
        {"obj_a", "obj_b"},
    )


def test_sampled_export_does_not_reopen_unsampled_rgb_or_actions(tmp_path):
    root = sample_recording(tmp_path / "source", steps=9)
    opened = []

    class Session:
        def __init__(self):
            self.root = root
            self.receipt = {
                "task_name": "store_tools_in_toolbox",
                "episode_id": "episode-a",
            }

        def _read_frame(self, step):
            opened.append(step)
            return read_json(root / f"private/process_trace/step-{step:06d}.json"), {}

    session = Session()
    prefix = _sampled_source(session, 8, [0, 4, 8])
    assert opened == [0, 4, 8]
    assert prefix["actions"] == []
    assert [len(f["images"]) for f in prefix["frames"]] == [1, 1, 3]
    public = _materialize_prefix(root, tmp_path / "public", prefix, [0, 4, 8])
    validate_public_prefix(public)
    assert "reward_state" not in str(public) and "native_success" not in str(public)
    path = root / "sim/episode-a/observations/000004.npz"
    before = file_sha(path)
    path.write_bytes(path.read_bytes() + b"concurrent change")
    assert file_sha(path) != before
    with pytest.raises(ValueError, match="changed"):
        _sampled_source(session, 8, [0, 4, 8])
