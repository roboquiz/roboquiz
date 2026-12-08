"""Pure joint14 timing/interpolation matching Piper's chunk executor.

No ROS, threads, sleeps, hardware calls, position limits or velocity limits.
The caller owns interruptible playback, driver-health checks, and the last
actually published target used to seed the next chunk.

With action_dt=.1, interp_factor=5 and blend_steps=20, the initial boundary
bridge lasts 20*.02=.4 seconds. It replaces the original first arrival at .1s,
so a 50-model-step chunk lasts .4+49*.1=5.3s, with 265 publication points.
Interior interpolation preserves every original interval. As in the reference
Piper ``interp`` mode, blending is linear; it is separate from the reference
server's optional SpeedAdapter/TemporalSmoother ``smooth`` mode.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real
from typing import Optional

import numpy as np


GRIPPER_INDICES = (6, 13)


@dataclass(frozen=True)
class TrajectoryPoint:
    positions: tuple[float, ...]
    time_from_start: float
    model_step: int
    fraction: float
    completes_model_step: bool
    blend_weight: Optional[float]

    @property
    def target(self):
        return self.positions

    @property
    def source_base_index(self):
        return self.model_step

    @property
    def boundary_alpha(self):
        return self.blend_weight


@dataclass(frozen=True)
class JointTrajectoryPlan:
    points: tuple[TrajectoryPoint, ...]
    model_steps: int
    duration: float
    action_dt: float
    interp_factor: int
    blend_steps: int
    smooth_gripper: bool


def _numeric_array(value, shape, label):
    try:
        values = np.asarray(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f'{label} must contain finite joint14 numbers') from exc
    if values.dtype.kind not in 'fiu' or values.ndim != len(shape):
        raise ValueError(f'{label} must contain finite joint14 numbers')
    if any(size is not None and values.shape[i] != size for i, size in enumerate(shape)):
        raise ValueError(f'{label} has invalid shape {values.shape}; expected {shape}')
    if not values.size or not np.isfinite(values).all():
        raise ValueError(f'{label} must be nonempty and finite')
    result = values.astype(np.float64, copy=True)
    if not np.isfinite(result).all():
        raise ValueError(f'{label} is not representable as finite float64')
    return result


def _integer(value, label, minimum):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f'{label} must be an integer >= {minimum}')
    return int(value)


def _interpolate(start, target, fraction, *, complete, smooth_gripper):
    # Weighted endpoints avoid overflow in target-start for large but finite
    # inputs. Endpoints remain exact, and no joint range is silently imposed.
    positions = target.copy() if complete else (1.0 - fraction) * start + fraction * target
    if not smooth_gripper and not complete:
        positions[list(GRIPPER_INDICES)] = start[list(GRIPPER_INDICES)]
    if not np.isfinite(positions).all():
        raise ValueError('interpolation produced a non-finite target')
    return tuple(float(value) for value in positions)


def plan_joint_chunk(actions, start_target, *, action_dt=.1, interp_factor=5,
                     blend_steps=20, smooth_gripper=False) -> JointTrajectoryPlan:
    """Plan absolute joint14 targets without counting substeps as model steps.

    ``start_target`` must be the caller's last published target (or its explicit
    verified initial target). ``blend_steps`` counts post-interpolation substeps,
    including a single-model-step chunk. Each original target is reached once
    with ``completes_model_step=True``. Grippers default to zero-order hold until
    that exact original target, including the end of the boundary bridge.

    With blend_steps=0, the first model target is published at action_dt without
    an initial bridge, matching the reference's explicitly disabled blending.
    """
    values = _numeric_array(actions, (None, 14), 'actions')
    previous = _numeric_array(start_target, (14,), 'start_target')
    factor = _integer(interp_factor, 'interp_factor', 1)
    blend = _integer(blend_steps, 'blend_steps', 0)
    if isinstance(action_dt, bool) or not isinstance(action_dt, Real):
        raise ValueError('action_dt must be positive and finite')
    dt = float(action_dt)
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError('action_dt must be positive and finite')
    if not isinstance(smooth_gripper, bool):
        raise ValueError('smooth_gripper must be boolean')
    substep_dt = dt / factor
    first_arrival = blend * substep_dt if blend else dt
    duration = first_arrival + (len(values) - 1) * dt
    if substep_dt <= 0 or not math.isfinite(duration) or duration <= 0:
        raise ValueError('trajectory timing must be finite and strictly increasing')
    points = []

    def append(start, target, fraction, arrival, model_step, complete, boundary_alpha):
        if not math.isfinite(arrival) or arrival <= (points[-1].time_from_start if points else 0.0):
            raise ValueError('trajectory timing must be finite and strictly increasing')
        points.append(TrajectoryPoint(
            positions=_interpolate(start, target, fraction, complete=complete, smooth_gripper=smooth_gripper),
            time_from_start=float(arrival), model_step=model_step, fraction=fraction,
            completes_model_step=complete, blend_weight=boundary_alpha))

    if blend:
        for substep in range(1, blend + 1):
            fraction = substep / blend
            append(previous, values[0], fraction, substep * substep_dt,
                   0, substep == blend, fraction)
    else:
        append(previous, values[0], 1.0, dt, 0, True, None)

    for model_step in range(1, len(values)):
        interval_start = first_arrival + (model_step - 1) * dt
        for substep in range(1, factor + 1):
            fraction = substep / factor
            append(values[model_step - 1], values[model_step], fraction,
                   interval_start + fraction * dt, model_step, substep == factor, None)

    return JointTrajectoryPlan(tuple(points), len(values), points[-1].time_from_start,
                               dt, factor, blend, smooth_gripper)
