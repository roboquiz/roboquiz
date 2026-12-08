"""Pure EE20 position/rotation interpolation for local chunk playback.

Each arm is ``[xyz metres, rot6d(first two matrix columns), gripper]``.
Positions interpolate linearly; orientations follow shortest-path quaternion
SLERP. Grippers are always held until their original model waypoint, including
the chunk-boundary bridge. No ROS, motor controls, IK, reachability checks,
physical limits or velocity limits are implemented here.

Rot6d inputs are orthonormalized using the same column-wise Gram-Schmidt
convention as the existing EEF-to-Piper conversion. Degenerate rotations fail
before any trajectory is returned. Canonical endpoints preserve SE(3) poses,
not potentially non-orthonormal raw six-vectors; raw model actions are retained
separately for trace provenance. Gripper values are not clipped by this module.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np

from .trajectory import TrajectoryPoint


GRIPPER_INDICES = (9, 19)
ROTATION_EPSILON = 1e-8


@dataclass(frozen=True)
class EefTrajectoryPlan:
    points: tuple[TrajectoryPoint, ...]
    model_steps: int
    duration: float
    action_dt: float
    interp_factor: int
    blend_steps: int
    smooth_gripper: bool
    raw_actions: tuple[tuple[float, ...], ...]
    canonical_actions: tuple[tuple[float, ...], ...]


def _numeric_array(value, shape, label):
    try:
        values = np.asarray(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f'{label} must contain finite EE20 numbers') from exc
    if values.dtype.kind not in 'fiu' or values.ndim != len(shape):
        raise ValueError(f'{label} must contain finite EE20 numbers')
    if any(size is not None and values.shape[i] != size for i, size in enumerate(shape)):
        raise ValueError(f'{label} has invalid shape {values.shape}; expected {shape}')
    # A mixed Python list can coerce bool to a float before dtype inspection.
    if any(isinstance(item, (bool, np.bool_)) for item in np.asarray(value, dtype=object).flat):
        raise ValueError(f'{label} must not contain booleans')
    if not values.size or not np.isfinite(values).all():
        raise ValueError(f'{label} must be nonempty and finite')
    result = values.astype(np.float64, copy=True)
    if not np.isfinite(result).all():
        raise ValueError(f'{label} is not representable as finite float64')
    return result


def _unit_vector(vector, label, *, epsilon=ROTATION_EPSILON):
    # Scaling avoids overflow when finite model vectors have a large norm.
    scale = float(np.max(np.abs(vector)))
    if scale == 0:
        raise ValueError(f'{label} is a degenerate rotation vector')
    scaled = vector / scale
    norm = float(np.linalg.norm(scaled))
    if not math.isfinite(norm) or scale < epsilon / norm:
        raise ValueError(f'{label} is a degenerate rotation vector')
    return scaled / norm


def rot6d_to_matrix(rot6d):
    """Strict float64 column-wise Gram-Schmidt, rejecting zero/parallel axes."""
    raw = _numeric_array(rot6d, (6,), 'rot6d')
    first = _unit_vector(raw[:3], 'rot6d first column')
    second = _unit_vector(raw[3:], 'rot6d second column')
    residual = second - float(np.dot(first, second)) * first
    second = _unit_vector(residual, 'rot6d orthogonal second column')
    third = np.cross(first, second)
    return np.column_stack((first, second, third))


def _matrix_to_quaternion(matrix):
    # Scalar-last quaternion; dominant-diagonal branches remain stable at pi.
    trace = float(np.trace(matrix))
    if trace > 0:
        scale = 2.0 * math.sqrt(max(0.0, trace + 1.0))
        quaternion = np.array([(matrix[2, 1] - matrix[1, 2]) / scale,
                               (matrix[0, 2] - matrix[2, 0]) / scale,
                               (matrix[1, 0] - matrix[0, 1]) / scale, scale / 4.0])
    else:
        index = int(np.argmax(np.diag(matrix)))
        following, last = (index + 1) % 3, (index + 2) % 3
        scale = 2.0 * math.sqrt(max(0.0, 1.0 + matrix[index, index]
                                   - matrix[following, following] - matrix[last, last]))
        quaternion = np.empty(4, dtype=np.float64)
        quaternion[index] = scale / 4.0
        quaternion[following] = (matrix[index, following] + matrix[following, index]) / scale
        quaternion[last] = (matrix[index, last] + matrix[last, index]) / scale
        quaternion[3] = (matrix[last, following] - matrix[following, last]) / scale
    return quaternion / np.linalg.norm(quaternion)


def _quaternion_to_rot6d(quaternion):
    x, y, z, w = quaternion / np.linalg.norm(quaternion)
    return np.array([1 - 2 * (y*y + z*z), 2 * (x*y + w*z), 2 * (x*z - w*y),
                     2 * (x*y - w*z), 1 - 2 * (x*x + z*z), 2 * (y*z + w*x)],
                    dtype=np.float64)


def _slerp(start, target, fraction):
    # Unit quaternions q and -q denote the same orientation. Flip to the
    # nearer representative before computing the angular interpolation.
    dot = float(np.clip(np.dot(start, target), -1.0, 1.0))
    if dot < 0:
        target, dot = -target, -dot
    theta = math.acos(dot)
    # sinc avoids a singular sin(theta) denominator for identical/nearly
    # identical orientations, while retaining SLERP rather than nlerp.
    denominator = float(np.sinc(theta / math.pi))
    left = (1.0 - fraction) * float(np.sinc((1.0 - fraction) * theta / math.pi)) / denominator
    right = fraction * float(np.sinc(fraction * theta / math.pi)) / denominator
    result = left * start + right * target
    return result / np.linalg.norm(result)


def canonicalize_eef20(action):
    """Copy one finite EE20 target, replacing rot6d with orthonormal columns."""
    result = _numeric_array(action, (20,), 'EEF target')
    for offset in (0, 10):
        matrix = rot6d_to_matrix(result[offset + 3:offset + 9])
        result[offset + 3:offset + 9] = np.concatenate((matrix[:, 0], matrix[:, 1]))
    return result


def plan_eef_chunk(actions, start_target, *, action_dt=.1, interp_factor=5,
                   blend_steps=20) -> EefTrajectoryPlan:
    """Plan EE20 subtargets with the same timing/counts as Piper joint interp.

    ``start_target`` is the caller's last fully published EE20 target (or the
    initial measured EE20 pose). Fifty model actions with default arguments
    produce 265 subtargets over 5.3 seconds; the first target arrives after a
    .4-second bridge, then the original .1-second model intervals are retained.
    Disabling the bridge places the first model target at ``action_dt``.
    Planning a straight Cartesian path does not establish robot reachability.
    """
    raw = _numeric_array(actions, (None, 20), 'actions')
    previous = canonicalize_eef20(start_target)
    values = np.stack([canonicalize_eef20(row) for row in raw])
    if isinstance(interp_factor, bool) or not isinstance(interp_factor, Integral) or interp_factor < 1:
        raise ValueError('interp_factor must be an integer >= 1')
    if isinstance(blend_steps, bool) or not isinstance(blend_steps, Integral) or blend_steps < 0:
        raise ValueError('blend_steps must be an integer >= 0')
    factor, blend = int(interp_factor), int(blend_steps)
    if isinstance(action_dt, bool) or not isinstance(action_dt, Real):
        raise ValueError('action_dt must be positive and finite')
    dt = float(action_dt)
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError('action_dt must be positive and finite')
    substep_dt = dt / factor
    first_arrival = blend * substep_dt if blend else dt
    duration = first_arrival + (len(values) - 1) * dt
    if substep_dt <= 0 or not math.isfinite(duration) or duration <= 0:
        raise ValueError('trajectory timing must be finite and strictly increasing')
    points = []

    def segment(start, target, model_step, count, interval_start, interval_duration, boundary):
        start_quaternions = [_matrix_to_quaternion(rot6d_to_matrix(start[i + 3:i + 9])) for i in (0, 10)]
        target_quaternions = [_matrix_to_quaternion(rot6d_to_matrix(target[i + 3:i + 9])) for i in (0, 10)]
        for sample in range(1, count + 1):
            fraction = sample / count
            complete = sample == count
            output = target.copy() if complete else start.copy()
            if not complete:
                for arm, offset in enumerate((0, 10)):
                    output[offset:offset + 3] = ((1.0 - fraction) * start[offset:offset + 3]
                                                + fraction * target[offset:offset + 3])
                    output[offset + 3:offset + 9] = _quaternion_to_rot6d(
                        _slerp(start_quaternions[arm], target_quaternions[arm], fraction))
            arrival = interval_start + fraction * interval_duration
            if (not np.isfinite(output).all() or not math.isfinite(arrival)
                    or arrival <= (points[-1].time_from_start if points else 0.0)):
                raise ValueError('interpolated EE target/timing must be finite and strictly increasing')
            points.append(TrajectoryPoint(tuple(float(v) for v in output), float(arrival),
                                          model_step, fraction, complete,
                                          fraction if boundary else None))

    segment(previous, values[0], 0, blend if blend else 1, 0.0, first_arrival, bool(blend))
    for model_step in range(1, len(values)):
        segment(values[model_step - 1], values[model_step], model_step, factor,
                first_arrival + (model_step - 1) * dt, dt, False)
    return EefTrajectoryPlan(tuple(points), len(values), points[-1].time_from_start,
                             dt, factor, blend, False,
                             tuple(tuple(float(v) for v in row) for row in raw),
                             tuple(tuple(float(v) for v in row) for row in values))
