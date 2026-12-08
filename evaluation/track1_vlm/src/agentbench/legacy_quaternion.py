"""Narrow quaternion representation repair around the original legacy servo.

Only finite, nonzero model-authored quaternions just outside the native unit
tolerance are divided by their own norm. All other action values and the
original validation, step loop, solver, rejection and failure paths remain owned
by the wrapped tools. No object state, route or future physics is read here.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np

from .storage import fingerprint, write_new


LEGACY_QUATERNION_REVISION = "agentbench.legacy-rounded-quaternion.v1"
NATIVE_NORM_TOLERANCE = 1e-4
NEAR_UNIT_NORM_TOLERANCE = 1e-3
LEGACY_QUATERNION_CONFIG = dict(
    revision=LEGACY_QUATERNION_REVISION,
    max_abs_norm_error=NEAR_UNIT_NORM_TOLERANCE,
    native_norm_tolerance=NATIVE_NORM_TOLERANCE,
)
LEGACY_QUATERNION_PROMPT = (
    "The common legacy numeric adapter keeps quaternions already within the "
    "native 1e-4 unit-norm tolerance unchanged. For four finite numeric components "
    "forming a nonzero quaternion "
    "whose norm error is greater than 1e-4 and at most 0.001, it divides by "
    "the original norm, preserving quaternion direction and sign. Larger errors "
    "remain invalid. Positions, gripper commands, action order and the original "
    "1–5 steps are unchanged; gripper_closed must still be an actual JSON boolean. "
    "The model chooses every action. Original and handler quaternion inputs and "
    "response hashes are recorded before dispatch; an input intent is not an ACK."
)
_ARMS = ("left", "right")


def validate_legacy_quaternion_config(value):
    """Accept only the fixed explicit adapter contract, or disable with None."""
    if value is None:
        return None
    canonical = dict(
        revision=LEGACY_QUATERNION_REVISION,
        max_abs_norm_error=NEAR_UNIT_NORM_TOLERANCE,
        native_norm_tolerance=NATIVE_NORM_TOLERANCE,
    )
    if (
        not isinstance(value, dict)
        or set(value) != set(canonical)
        or type(value["revision"]) is not str
        or type(value["max_abs_norm_error"]) not in (int, float)
        or type(value["native_norm_tolerance"]) not in (int, float)
        or value != canonical
    ):
        raise ValueError("Unsupported legacy quaternion adapter configuration")
    return copy.deepcopy(canonical)


def _adapt_arguments(arguments):
    """Return the original inputs on every unsupported or invalid envelope."""
    response = arguments.get("response")
    if not isinstance(response, dict) or response.get("mode") != "eef":
        return arguments, None
    target = response.get("target")
    if not isinstance(target, dict) or set(target) != set(_ARMS):
        return arguments, None
    inspected = {}
    try:
        for arm in _ARMS:
            item = target[arm]
            if not isinstance(item, dict):
                return arguments, None
            raw = item.get("quaternion_wxyz")
            if (
                not isinstance(raw, (list, tuple))
                or len(raw) != 4
                or any(type(value) not in (int, float) for value in raw)
            ):
                return arguments, None
            vector = np.asarray(raw, dtype=float)
            with np.errstate(over="ignore", invalid="ignore"):
                norm = float(np.linalg.norm(vector))
            error = abs(norm - 1)
            if (
                not np.isfinite(vector).all()
                or not np.isfinite(norm)
                or norm == 0
                or error > NEAR_UNIT_NORM_TOLERANCE
            ):
                return arguments, None
            inspected[arm] = dict(
                candidate_quaternion_wxyz=copy.deepcopy(raw),
                candidate_norm=norm,
                normalized=error > NATIVE_NORM_TOLERANCE,
            )
        if not any(item["normalized"] for item in inspected.values()):
            return arguments, None

        adapted_response = copy.deepcopy(response)
        for arm, item in inspected.items():
            if item["normalized"]:
                adapted_response["target"][arm]["quaternion_wxyz"] = (
                    np.asarray(item["candidate_quaternion_wxyz"], dtype=float)
                    / item["candidate_norm"]
                ).tolist()
            item["handler_quaternion_wxyz"] = copy.deepcopy(
                adapted_response["target"][arm]["quaternion_wxyz"]
            )
        receipt = dict(
            schema="agentbench.legacy-quaternion-input.v1",
            revision=LEGACY_QUATERNION_REVISION,
            receipt_kind="handler_input_intent_not_execution_ack",
            native_norm_tolerance=NATIVE_NORM_TOLERANCE,
            near_unit_norm_tolerance=NEAR_UNIT_NORM_TOLERANCE,
            candidate_response_sha256=fingerprint(response),
            raw_response_sha256=fingerprint(response),
            handler_response_sha256=fingerprint(adapted_response),
            arms=inspected,
        )
    except (TypeError, ValueError, OverflowError, RecursionError, UnicodeError):
        # Malformed inputs retain the original handler's rejection, rather than
        # acquiring an adapter exception or partially modified target.
        return arguments, None
    return dict(arguments, response=adapted_response), receipt


def _receipt_path(output, index):
    root = Path(output).resolve(strict=True)
    directory = root / "observations/_legacy_quaternion"
    for path in (directory, directory.parent):
        if path.is_symlink():
            raise ValueError("Quaternion receipt directory must not be a symlink")
    if not directory.resolve().is_relative_to(root):
        raise ValueError("Quaternion receipt directory escaped the controller output")
    return directory / f"call-{index:06d}.json"


def legacy_quaternion_tools_class(base_class, config=None):
    """Wrap ``act`` once; all other methods and native action semantics inherit.

    Install outside resource/control-budget wrappers if they also validate input.
    A normalization intent is published immutably before the one original
    handler invocation. Publication failure prevents dispatch. A handler error
    propagates without replay; the intent receipt never claims an actual ACK.
    """

    if validate_legacy_quaternion_config(config) is None:
        return base_class

    class LegacyQuaternionTools(base_class):
        def act(self, **arguments):
            index = getattr(self, "_legacy_quaternion_call_index", 0)
            self._legacy_quaternion_call_index = index + 1
            adapted, receipt = _adapt_arguments(arguments)
            if receipt is not None:
                history = getattr(self, "history", None)
                tick = getattr(self, "tick", None)
                write_new(
                    _receipt_path(self.output, index),
                    dict(
                        receipt,
                        call_index=index,
                        decision=len(history) if isinstance(history, list) else None,
                        start_tick=tick if type(tick) is int else None,
                    ),
                )
            return super().act(**adapted)

    return LegacyQuaternionTools
