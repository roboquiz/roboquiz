"""Public numeric diagnostics for unchanged legacy EEF input validation.

No action is repaired or executed here. The pinned validator and its original
rejection remain authoritative; every model receives the same diagnostic fields.
"""

from __future__ import annotations

import math


LEGACY_INPUT_FEEDBACK_REVISION = "agentbench.legacy-input-feedback.v1"
LEGACY_INPUT_FEEDBACK_PROMPT = (
    "Legacy EEF input validation is unchanged: each arm's quaternion_wxyz must "
    "contain four finite numbers with abs(norm(q)-1) <= 1e-4. Preserve sufficient "
    "numeric precision. gripper_closed must be an actual JSON boolean, true or "
    "false, rather than a number or string. Invalid input executes no action; "
    "the host does not normalize or repair your command."
)
_UNIT_INPUT_ERROR = "Unit quaternion and explicit boolean gripper required"
_NORM_TOLERANCE = 1e-4


def _arm_diagnostic(target):
    norm = None
    arm = target if isinstance(target, dict) else {}
    quaternion = arm.get("quaternion_wxyz")
    if isinstance(quaternion, (list, tuple)) and len(quaternion) == 4:
        try:
            if all(
                type(value) in (int, float) and math.isfinite(value)
                for value in quaternion
            ):
                value = math.hypot(*quaternion)
                if math.isfinite(value):
                    norm = value
        except (ValueError, TypeError, OverflowError):
            # Unavailable diagnostics never replace the original rejection.
            pass
    return dict(
        quaternion_norm=norm,
        abs_norm_error=abs(norm - 1) if norm is not None else None,
        max_abs_norm_error=_NORM_TOLERANCE,
        gripper_is_bool=type(arm.get("gripper_closed")) is bool,
    )


def rejected_input_with_feedback(
    original_rejected_input, error, rollout, arguments, count
):
    """Invoke original feedback once, then add bounded diagnostics if relevant.

    ``original_rejected_input`` has the pinned ``(error, rollout, arguments,
    count)`` signature. Tool identity comes from its already-produced next_call;
    this wrapper does not query the rollout again, invoke a handler, examine
    scene truth, or change counters. Other errors return the original object.
    """
    packet = original_rejected_input(error, rollout, arguments, count)
    if not isinstance(packet, dict) or str(error) != _UNIT_INPUT_ERROR:
        return packet
    next_call = packet.get("next_call")
    response = arguments.get("response") if isinstance(arguments, dict) else None
    if (
        not isinstance(next_call, dict)
        or next_call.get("tool") != "robodojo_act"
        or not isinstance(response, dict)
        or response.get("mode") != "eef"
    ):
        return packet
    target = response.get("target")
    target = target if isinstance(target, dict) else {}
    diagnostic = dict(
        revision=LEGACY_INPUT_FEEDBACK_REVISION,
        arms={side: _arm_diagnostic(target.get(side)) for side in ("left", "right")},
    )
    return dict(packet, legacy_input_validation=diagnostic)
