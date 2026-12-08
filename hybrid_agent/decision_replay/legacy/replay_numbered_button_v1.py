"""One numbered spring-button cycle from native joint and robot measurements."""

import math

import numpy as np
from scipy.spatial.transform import Rotation

KIND = "numbered_button_press_release"
ARMS = ("left", "right")


def tcp(pose, offset):
    pose = np.asarray(pose, dtype=float)
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError("Missing measured end-effector pose")
    direction = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()[:, 0]
    return (pose[:3] + direction * offset).tolist()


def ratios(goal, positions):
    if set(positions) != set(goal["joints"]):
        raise ValueError("Missing native spring body")
    result = {}
    for label, binding in goal["joints"].items():
        value = float(positions[label])
        if not math.isfinite(value):
            raise ValueError("Non-finite native spring position")
        result[label] = (value - binding["lower"]) / (binding["upper"] - binding["lower"])
    return result


def positions(goal, arrays):
    result = {}
    for label, binding in goal["joints"].items():
        q = np.asarray(arrays[f"object/{binding['sim_name']}/joint_positions"])
        if q.shape != (1,):
            raise ValueError("Native spring has a different joint count")
        result[label] = float(q[0])
    return result


def initial_progress(goal):
    return dict(pressed=[], attempted=False, descent_arms=[],
                previous_tcp={arm: tcp(goal["anchor_eef"][arm], goal["tcp_offset_m"]) for arm in ARMS})


def advance(goal, progress, frame, control):
    measured = ratios(goal, frame["joint_positions"])
    tips = {arm: tcp(frame["eef"][arm], goal["tcp_offset_m"]) for arm in ARMS}
    pressed = progress["pressed"]
    for label in goal["joints"]:
        if measured[label] < goal["press_ratio"] and label not in pressed:
            pressed.append(label)
    original_down, original_up = (call["kwargs"]["xyz"] for call in goal["original_action_calls"])
    tolerance = goal["tcp_reach_tolerance_m"]
    previous = progress["previous_tcp"]
    descent = progress["descent_arms"]
    for arm in ARMS:
        p = tips[arm]
        if arm not in descent and p[2] < previous[arm][2] and math.dist(p, original_down) <= tolerance:
            descent.append(arm)
    progress["previous_tcp"] = tips
    progress["attempted"] |= bool(descent) or any(value < goal["release_ratio"] for value in measured.values())
    if pressed:
        if not all(measured[label] > goal["release_ratio"] for label in pressed):
            return None
        return dict(control=control, success=pressed == [goal["target"]], pressed=list(pressed),
                    joint_ratios=measured, completion="spring_released")
    # Missing the spring only ends the action once the physically measured
    # fingertip has visited the original press location and withdrawn again.
    if any(tips[arm][2] >= original_up[2] - tolerance for arm in descent):
        return dict(control=control, success=False, pressed=[], joint_ratios=measured,
                    completion="retracted_after_descent_without_depression")
    return None


def readback(goal, frames):
    progress = initial_progress(goal)
    for i, frame in enumerate(frames, 1):
        terminal = advance(goal, progress, frame, i)
        if terminal is not None:
            return terminal, progress["attempted"]
    return None, progress["attempted"]

