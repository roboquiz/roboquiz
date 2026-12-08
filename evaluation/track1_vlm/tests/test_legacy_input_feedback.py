"""Constraint diagnostics reveal precision requirements without repairing actions."""

import copy
import json
import math

import pytest

from agentbench.compat import load
from agentbench.legacy_input_feedback import (
    LEGACY_INPUT_FEEDBACK_PROMPT,
    LEGACY_INPUT_FEEDBACK_REVISION,
    rejected_input_with_feedback,
)


ERROR = "Unit quaternion and explicit boolean gripper required"


def arguments():
    return dict(
        observation_path="/episode/controller/observations/000/observation.json",
        response=dict(
            request_id="request-0",
            mode="eef",
            steps=5,
            reason="Model-authored command",
            target={
                side: dict(
                    position=[0.1, 0.2, 0.3],
                    quaternion_wxyz=[0.707, 0, 0, 0.707],
                    gripper_closed=False,
                )
                for side in ("left", "right")
            },
        ),
    )


def rollout():
    class Rollout:
        tick = 0
        phase = "act"
        observation_path = "/episode/controller/observations/000/observation.json"
        request = dict(
            request_id="request-0",
            current_eef={
                side: dict(
                    position=[0.1, 0.2, 0.3],
                    quaternion_wxyz=[1.0, 0, 0, 0],
                    gripper_closed=False,
                )
                for side in ("left", "right")
            },
        )

        def __init__(self):
            self.next_calls = 0

        def next_call(self):
            self.next_calls += 1
            return dict(tool="robodojo_act", observation_path=self.observation_path)

        def act(self, **kwargs):
            raise AssertionError("Feedback must never execute or replay an action")

        def reset(self, **kwargs):
            raise AssertionError("Feedback must never reset an episode")

    return Rollout()


def test_actual_pinned_feedback_enhanced_once_with_rounded_model_quaternion():
    original = load("hybrid_rollout.robodojo.skill.run").rejected_input
    args, state = arguments(), rollout()
    before = copy.deepcopy(args)
    calls, original_packets = [], []

    def recorded(error, passed_rollout, passed_arguments, count):
        calls.append((error, passed_rollout, passed_arguments, count))
        packet = original(error, passed_rollout, passed_arguments, count)
        original_packets.append(copy.deepcopy(packet))
        return packet

    error = ValueError(ERROR)
    packet = rejected_input_with_feedback(recorded, error, state, args, 2)

    assert calls == [(error, state, args, 2)]
    assert state.next_calls == 1
    assert args == before
    assert packet["no_execution"] is True
    assert packet["retryable"] is True
    assert packet["rejected_calls"] == 2
    assert packet["step_id"] == 0
    assert packet["error"] == ERROR
    diagnostic = packet.pop("legacy_input_validation")
    assert packet == original_packets[0]
    assert diagnostic["revision"] == LEGACY_INPUT_FEEDBACK_REVISION
    for side in ("left", "right"):
        arm = diagnostic["arms"][side]
        assert arm["quaternion_norm"] == pytest.approx(math.sqrt(2 * 0.707**2))
        assert arm["abs_norm_error"] == pytest.approx(0.00015101140222184561)
        assert arm["max_abs_norm_error"] == 0.0001
        assert arm["gripper_is_bool"] is True
        assert set(arm) == {
            "quaternion_norm",
            "abs_norm_error",
            "max_abs_norm_error",
            "gripper_is_bool",
        }
    assert "normalized" not in json.dumps(diagnostic)
    assert "position" not in json.dumps(diagnostic)
    assert "request-0" not in json.dumps(diagnostic)


def test_original_feedback_packet_is_not_mutated():
    base = dict(error=ERROR, next_call=dict(tool="robodojo_act"), no_execution=True)
    before = copy.deepcopy(base)
    result = rejected_input_with_feedback(
        lambda *args: base, ValueError(ERROR), rollout(), arguments(), 1
    )
    assert base == before
    assert result is not base
    assert result["error"] == base["error"]


@pytest.mark.parametrize(
    "value,expected",
    [
        (True, True),
        (False, True),
        (1, False),
        (0, False),
        ("true", False),
        (None, False),
        ({}, False),
    ],
)
def test_only_json_boolean_gripper_type_is_reported(value, expected):
    args = arguments()
    args["response"]["target"]["right"]["gripper_closed"] = value
    base = dict(error=ERROR, next_call=dict(tool="robodojo_act"))
    packet = rejected_input_with_feedback(
        lambda *args: base, ValueError(ERROR), rollout(), args, 1
    )
    assert (
        packet["legacy_input_validation"]["arms"]["right"]["gripper_is_bool"]
        is expected
    )


@pytest.mark.parametrize(
    "q",
    [
        None,
        [],
        [1, 0, 0],
        [1, 0, 0, 0, 0],
        "PRIVATE_DO_NOT_ECHO",
        {"private": "PRIVATE_DO_NOT_ECHO"},
        ["PRIVATE_DO_NOT_ECHO", 0, 0, 0],
        [True, False, False, False],
        [float("nan"), 0, 0, 0],
        [float("inf"), 0, 0, 0],
        pytest.param([10**10000, 0, 0, 0], id="huge-integer"),
    ],
)
def test_malformed_quaternion_has_bounded_null_diagnostics_without_echo(q):
    args = arguments()
    args["response"]["target"]["left"]["quaternion_wxyz"] = q
    base = dict(error=ERROR, next_call=dict(tool="robodojo_act"))
    packet = rejected_input_with_feedback(
        lambda *args: base, ValueError(ERROR), rollout(), args, 1
    )
    diagnostic = packet["legacy_input_validation"]
    assert diagnostic["arms"]["left"]["quaternion_norm"] is None
    assert diagnostic["arms"]["left"]["abs_norm_error"] is None
    encoded = json.dumps(diagnostic, allow_nan=False)
    assert len(encoded) < 1000
    assert "PRIVATE_DO_NOT_ECHO" not in encoded


@pytest.mark.parametrize(
    "target",
    [
        None,
        [],
        "PRIVATE_DO_NOT_ECHO",
        {},
        {"left": "PRIVATE_DO_NOT_ECHO", "right": None},
    ],
)
def test_missing_or_malformed_arms_do_not_change_original_rejection(target):
    args = arguments()
    args["response"]["target"] = target
    base = dict(error=ERROR, next_call=dict(tool="robodojo_act"), no_execution=True)
    packet = rejected_input_with_feedback(
        lambda *args: base, ValueError(ERROR), rollout(), args, 1
    )
    assert packet["error"] == ERROR
    assert packet["no_execution"] is True
    for arm in packet["legacy_input_validation"]["arms"].values():
        assert arm["quaternion_norm"] is None
        assert arm["abs_norm_error"] is None
        assert arm["gripper_is_bool"] is False
    assert "PRIVATE_DO_NOT_ECHO" not in json.dumps(packet)


@pytest.mark.parametrize(
    "error",
    [
        "Recovery EEF target exceeds 5 cm",
        "Recovery EEF target exceeds 0.35 rad",
        "Finite EEF position/quaternion required",
        "Unit quaternion and explicit boolean gripper required extra",
        "unrelated failure",
    ],
)
def test_other_errors_keep_original_feedback_object_and_semantics(error):
    base = dict(error=error, next_call=dict(tool="robodojo_act"), no_execution=True)
    assert (
        rejected_input_with_feedback(
            lambda *args: base, ValueError(error), rollout(), arguments(), 1
        )
        is base
    )


@pytest.mark.parametrize(
    "tool", ["robodojo_start", "robodojo_stop", "execute_python", "view_image", None]
)
def test_non_act_tool_rejections_do_not_receive_action_diagnostics(tool):
    base = dict(error=ERROR, next_call=dict(tool=tool))
    assert (
        rejected_input_with_feedback(
            lambda *args: base, ValueError(ERROR), rollout(), arguments(), 1
        )
        is base
    )


@pytest.mark.parametrize(
    "args",
    [
        None,
        [],
        "PRIVATE_DO_NOT_ECHO",
        {},
        {"response": None},
        {"response": []},
        {"response": {"mode": "waypoints"}},
        {"response": {"mode": "hold"}},
    ],
)
def test_non_eef_arguments_keep_original_feedback(args):
    base = dict(error=ERROR, next_call=dict(tool="robodojo_act"))
    assert (
        rejected_input_with_feedback(
            lambda *args: base, ValueError(ERROR), rollout(), args, 1
        )
        is base
    )


def test_extra_argument_and_rollout_private_values_are_not_read_or_returned():
    args = arguments()
    args["private_truth"] = {"secret": "PRIVATE_DO_NOT_ECHO"}
    args["response"]["target"]["left"]["private"] = "PRIVATE_DO_NOT_ECHO"
    state = rollout()
    state.private_truth = "PRIVATE_DO_NOT_ECHO"
    base = dict(error=ERROR, next_call=dict(tool="robodojo_act"))
    packet = rejected_input_with_feedback(
        lambda *args: base, ValueError(ERROR), state, args, 1
    )
    assert "PRIVATE_DO_NOT_ECHO" not in json.dumps(packet)
    assert state.next_calls == 0


def test_original_exception_propagates_once_without_fallback_or_repair():
    calls = []

    def original(*args):
        calls.append(args)
        raise RuntimeError("original feedback failed")

    with pytest.raises(RuntimeError, match="original feedback failed"):
        rejected_input_with_feedback(
            original, ValueError(ERROR), rollout(), arguments(), 1
        )
    assert len(calls) == 1


def test_prompt_discloses_existing_constraints_without_target_or_repair_example():
    assert "1e-4" in LEGACY_INPUT_FEEDBACK_PROMPT
    assert "JSON boolean" in LEGACY_INPUT_FEEDBACK_PROMPT
    assert "0.707" not in LEGACY_INPUT_FEEDBACK_PROMPT
    assert "does not normalize" in LEGACY_INPUT_FEEDBACK_PROMPT
    assert "position" not in LEGACY_INPUT_FEEDBACK_PROMPT
