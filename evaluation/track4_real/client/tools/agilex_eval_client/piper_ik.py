"""Offline bounded Piper pose IK; this module never opens a robot interface.

The modified-DH model matches Piper SDK 0.6.1 ``piper_fk.py`` with its
``dh_is_offset=1`` geometry.  Units here are metres and radians.  Matching FK
to live feedback is the caller's responsibility before enabling a bridge.
Joint bounds and residual caps are independent: an approximate pose can be
returned only when both physical joint bounds and the declared pose-error
caps are met.  A successful solve is not a collision or dynamics check.
"""

from dataclasses import asdict, dataclass, replace
import math
import time

import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.spatial.transform import Rotation


PIPER_DEFAULT_LOWER = (-2.6179, 0.0, -2.967, -1.745, -1.22, -2.09439)
PIPER_DEFAULT_UPPER = (2.6179, 3.14, 0.0, 1.745, 1.22, 2.09439)


class PiperIKError(ValueError):
    """Invalid inputs or no accepted bounded solution; no motion was sent."""

    def __init__(self, message, *, diagnostics=None):
        super().__init__(message)
        self.diagnostics = {} if diagnostics is None else diagnostics


class _ConstrainedBudgetExceeded(Exception):
    """Internal bounded-computation stop; never authorizes a target."""


def _array(value, shape, label):
    try:
        raw = np.asarray(value)
        if raw.shape != shape or raw.dtype.kind not in 'fiu':
            raise ValueError()
        result = raw.astype(np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise PiperIKError(f'{label} must have shape {shape} and real numeric values') from exc
    if not np.isfinite(result).all():
        raise PiperIKError(f'{label} must contain only finite values')
    return result


def _positive(value, label, *, allow_zero=False):
    if isinstance(value, (bool, np.bool_)):
        raise PiperIKError(f'{label} must be a finite number')
    try:
        number = float(value)
    except (ValueError, TypeError) as exc:
        raise PiperIKError(f'{label} must be a finite number') from exc
    if not math.isfinite(number) or (number < 0 if allow_zero else number <= 0):
        raise PiperIKError(f'{label} must be finite and {"nonnegative" if allow_zero else "positive"}')
    return number


@dataclass(frozen=True)
class PiperIKResult:
    joints: tuple
    achieved_xyz: tuple
    achieved_rotation: tuple
    position_error_m: float
    rotation_error_rad: float
    projected: bool
    seed_distance_rad: float
    max_joint_delta_rad: float
    evaluations: int
    solver_method: str = 'least_squares'
    constrained_fallback: bool = False
    constrained_start: str = ''
    optimizer_success: bool = True
    constrained_iterations: int = 0
    constrained_runtime_sec: float = 0.
    constrained_timed_out: bool = False
    weighted_objective: float = 0.
    pose_objective: float = 0.
    joint_objective: float = 0.
    joint_regularization: float = 10.
    solve_runtime_sec: float = 0.

    def as_dict(self):
        return asdict(self)


class PiperIK:
    """Locally regularized pose solver inside explicit physical bounds.

    The objective is squared position error / (1 mm)^2 plus squared rotation
    error / (0.01 rad)^2 plus ``joint_regularization**2 * ||q-seed||**2``.
    At the default weight 10, a 0.1 rad joint-displacement norm has the same
    objective cost as 1 mm position error or 0.01 rad orientation error. This
    soft tradeoff discourages wrist branch changes near singularities; it is
    not a speed limit or a proof of path continuity/collision clearance.

    The same nonzero pose-and-joint objective is retained in the constrained
    fallback. Never switch to a pose-only fit (which can undo regularization)
    or return a within-cap seed without optimization (which creates a deadzone).
    Both physical bounds and pose caps are independently checked after solving.
    Projection is explicit; the SDK bounds may be narrowed, never widened.
    """

    def __init__(self, lower_bounds, upper_bounds, *, max_position_error_m=.005,
                 max_rotation_error_rad=math.radians(3), dh_offset=1,
                 joint_regularization=10., max_nfev=200):
        self.lower_bounds = _array(lower_bounds, (6,), 'lower bounds')
        self.upper_bounds = _array(upper_bounds, (6,), 'upper bounds')
        if np.any(self.lower_bounds >= self.upper_bounds):
            raise PiperIKError('each lower bound must be strictly below its upper bound')
        if (np.any(self.lower_bounds < np.asarray(PIPER_DEFAULT_LOWER)) or
                np.any(self.upper_bounds > np.asarray(PIPER_DEFAULT_UPPER))):
            raise PiperIKError('joint bounds cannot widen the SDK documented physical ranges')
        if isinstance(dh_offset, (bool, np.bool_)) or dh_offset not in (0, 1):
            raise PiperIKError('dh_offset must be explicitly 0 or 1')
        if isinstance(max_nfev, (bool, np.bool_)) or not isinstance(max_nfev, (int, np.integer)) or max_nfev < 1:
            raise PiperIKError('max_nfev must be a positive integer')
        self.max_position_error_m = _positive(max_position_error_m, 'max_position_error_m')
        self.max_rotation_error_rad = _positive(max_rotation_error_rad, 'max_rotation_error_rad')
        self.joint_regularization = _positive(joint_regularization, 'joint_regularization', allow_zero=True)
        self.max_nfev = int(max_nfev)
        self.dh_offset = int(dh_offset)
        self._alpha = np.array([0, -math.pi/2, 0, math.pi/2, -math.pi/2, math.pi/2])
        self._a = np.array([0, 0, .28503, -.02198, 0, 0])
        self._d = np.array([.123, 0, 0, .25075, 0, .091])
        self._theta = np.deg2rad([0, -172.22 if dh_offset else -174.22,
                                 -102.78 if dh_offset else -100.78, 0, 0, 0])
        self._cos_alpha, self._sin_alpha = np.cos(self._alpha), np.sin(self._alpha)

    @property
    def provenance(self):
        return {
            'model': 'piper_sdk_0.6.1_modified_dh', 'dhOffset': self.dh_offset,
            'positionUnit': 'metres', 'angleUnit': 'radians',
            'frame': 'per_arm_base', 'toolOffsetM': .091,
            'lowerBounds': self.lower_bounds.tolist(), 'upperBounds': self.upper_bounds.tolist(),
            'maxPositionErrorM': self.max_position_error_m,
            'maxRotationErrorRad': self.max_rotation_error_rad,
            'jointRegularization': self.joint_regularization,
            'positionResidualScaleM': .001, 'rotationResidualScaleRad': .01,
            'objective': 'squared_scaled_pose_error_plus_squared_regularized_joint_displacement',
            'poseOnlyFallback': False, 'withinCapSeedShortcut': False,
            'continuityGuaranteed': False,
            'constrainedFallback': {
                'method': 'SLSQP', 'objective': 'same_weighted_pose_and_joint_objective_as_least_squares',
                'optimizerObjectiveScale': .01,
                'localStarts': ['previous_seed', 'weighted_least_squares'],
                'maximumIterationsPerStart': 100, 'poseCapInteriorScale': .9999,
                'wallTimeBudgetSec': .5,
                'physicalBoundsChanged': False, 'randomBranchSearch': False,
                'acceptance': 'independently recomputed FK within original pose caps and joint bounds',
            },
            'boundsSource': 'explicit arguments within SDK documented defaults; not a live firmware query',
        }

    def _forward(self, joints):
        result = np.eye(4)
        for i, angle in enumerate(joints + self._theta):
            c, s = math.cos(angle), math.sin(angle)
            ca, sa = self._cos_alpha[i], self._sin_alpha[i]
            link = np.array([[c, -s, 0, self._a[i]],
                             [s*ca, c*ca, -sa, -sa*self._d[i]],
                             [s*sa, c*sa, ca, ca*self._d[i]],
                             [0, 0, 0, 1]])
            result = result @ link
        return result[:3, 3], result[:3, :3]

    def forward(self, joints):
        """Return (xyz metres, rotation matrix), also for measured feedback.

        FK does not enforce joint bounds, so callers can compare measured
        feedback to the model without silently clipping measurement values.
        """
        return self._forward(_array(joints, (6,), 'joints'))

    def link_positions(self, joints):
        """Return base and successive Piper link-frame origins for collision checks."""
        joints = _array(joints, (6,), 'joints')
        result = np.eye(4)
        points = [result[:3, 3].copy()]
        for i, angle in enumerate(joints + self._theta):
            c, s = math.cos(angle), math.sin(angle)
            ca, sa = self._cos_alpha[i], self._sin_alpha[i]
            link = np.array([[c, -s, 0, self._a[i]],
                             [s*ca, c*ca, -sa, -sa*self._d[i]],
                             [s*sa, c*sa, ca, ca*self._d[i]],
                             [0, 0, 0, 1]])
            result = result @ link
            points.append(result[:3, 3].copy())
        return np.asarray(points, dtype=np.float64)

    def solve(self, target_xyz, target_rotation, seed):
        solve_started = time.monotonic()
        target_xyz = _array(target_xyz, (3,), 'target xyz')
        target_rotation = _array(target_rotation, (3, 3), 'target rotation')
        if (not np.allclose(target_rotation.T @ target_rotation, np.eye(3), atol=1e-7, rtol=0) or
                not math.isclose(float(np.linalg.det(target_rotation)), 1.0, abs_tol=1e-7)):
            raise PiperIKError('target rotation must be an orthonormal right-handed SO(3) matrix')
        seed = _array(seed, (6,), 'seed')
        if np.any(seed < self.lower_bounds) or np.any(seed > self.upper_bounds):
            raise PiperIKError('seed is outside the explicit joint bounds; feedback was not clipped')
        target_r = Rotation.from_matrix(target_rotation)

        def residual(joints):
            xyz, rotation = self._forward(joints)
            delta = (Rotation.from_matrix(rotation).inv() * target_r).as_rotvec()
            value = np.r_[(xyz-target_xyz)/.001, delta/.01]
            return np.r_[value, self.joint_regularization*(joints-seed)]

        def result_for(joints, evaluations, *, method='least_squares',
                       constrained_start='', optimizer_success=True, iterations=0):
            xyz, rotation = self._forward(joints)
            position_error = float(np.linalg.norm(xyz-target_xyz))
            rotation_error = float((Rotation.from_matrix(rotation).inv()*target_r).magnitude())
            difference = joints-seed
            pose_cost = (position_error/.001)**2 + (rotation_error/.01)**2
            joint_cost = self.joint_regularization**2 * float(np.dot(difference, difference))
            return PiperIKResult(
                tuple(map(float, joints)), tuple(map(float, xyz)),
                tuple(tuple(map(float, row)) for row in rotation), position_error, rotation_error,
                position_error > 1e-5 or rotation_error > 1e-4,
                float(np.linalg.norm(difference)), float(np.max(np.abs(difference))), evaluations,
                method, method == 'local_constrained_slsqp', constrained_start,
                bool(optimizer_success), int(iterations),
                weighted_objective=pose_cost+joint_cost, pose_objective=pose_cost,
                joint_objective=joint_cost, joint_regularization=self.joint_regularization)

        def acceptable(candidate):
            return (candidate.position_error_m <= self.max_position_error_m and
                    candidate.rotation_error_rad <= self.max_rotation_error_rad)

        optimized = least_squares(residual, seed,
                                  bounds=(self.lower_bounds, self.upper_bounds),
                                  ftol=1e-10, xtol=1e-10, gtol=1e-10,
                                  max_nfev=self.max_nfev)
        evaluations = int(optimized.nfev)
        if not np.isfinite(optimized.x).all():
            raise PiperIKError('IK returned nonfinite joints')
        if np.any(optimized.x < self.lower_bounds) or np.any(optimized.x > self.upper_bounds):
            raise PiperIKError('IK returned joints outside the explicit bounds')
        candidates = [result_for(optimized.x, evaluations,
                                 optimizer_success=optimized.success)]

        accepted = [candidate for candidate in candidates if acceptable(candidate)]
        if not accepted:
            # A weighted fit may trade away too much of one pose component.
            # Enforce both caps while keeping exactly the same soft objective;
            # dropping the joint term here reintroduces unnecessary branch jumps.
            # Slightly inset optimization caps avoid relying on a floating-point
            # tolerance that would silently widen the original acceptance caps.
            position_cap = self.max_position_error_m * .9999
            rotation_cap = self.max_rotation_error_rad * .9999
            fallback_started = time.monotonic()
            fallback_deadline = fallback_started + .5
            fallback_timed_out = False

            def check_budget():
                if time.monotonic() >= fallback_deadline:
                    raise _ConstrainedBudgetExceeded()

            def pose_errors(joints):
                check_budget()
                xyz, rotation = self._forward(joints)
                return (float(np.linalg.norm(xyz-target_xyz)),
                        float((Rotation.from_matrix(rotation).inv()*target_r).magnitude()))

            # Scale the physical slack like the least-squares residual.
            # Dividing by squared caps produces ill-conditioned gradients
            # for strict pose tolerances.
            constraints = [
                {'type': 'ineq', 'fun': lambda q: (position_cap-pose_errors(q)[0])/.001},
                {'type': 'ineq', 'fun': lambda q: (rotation_cap-pose_errors(q)[1])/.01},
            ]
            for label, local_start in (('previous_seed', seed),
                                       ('weighted_least_squares', np.asarray(candidates[0].joints))):
                objective_evaluations = 0

                def objective(q):
                    nonlocal objective_evaluations
                    check_budget()
                    objective_evaluations += 1
                    value = residual(q)
                    # Numerical objective scaling only; unchanged minimizer and
                    # unchanged physical units/acceptance constraints.
                    return float(np.dot(value, value)) / 100.

                try:
                    check_budget()
                    optimized = minimize(
                        objective, local_start, method='SLSQP',
                        bounds=list(zip(self.lower_bounds, self.upper_bounds)),
                        constraints=constraints, callback=lambda q: check_budget(),
                        options={'maxiter': 100, 'ftol': 1e-12})
                except _ConstrainedBudgetExceeded:
                    evaluations += objective_evaluations
                    fallback_timed_out = True
                    break
                evaluations += max(objective_evaluations, int(optimized.nfev))
                joints = np.asarray(optimized.x)
                if (joints.shape != (6,) or not np.isfinite(joints).all()
                        or np.any(joints < self.lower_bounds)
                        or np.any(joints > self.upper_bounds)):
                    continue
                # Optimizer success, reported constraints and its objective do
                # not establish validity. Recompute FK and compare original caps.
                candidate = result_for(
                    joints, evaluations, method='local_constrained_slsqp',
                    constrained_start=label, optimizer_success=optimized.success,
                    iterations=getattr(optimized, 'nit', 0))
                candidates.append(candidate)
                if (math.isfinite(candidate.position_error_m)
                        and math.isfinite(candidate.rotation_error_rad)
                        and acceptable(candidate)):
                    accepted.append(candidate)
            if accepted:
                return replace(min(accepted, key=lambda c: c.weighted_objective),
                               evaluations=evaluations,
                               constrained_runtime_sec=time.monotonic()-fallback_started,
                               constrained_timed_out=fallback_timed_out,
                               solve_runtime_sec=time.monotonic()-solve_started)
        if not accepted:
            best = min(candidates, key=lambda c: c.position_error_m/.001 + c.rotation_error_rad/.01)
            # Preserve the rejected local result for diagnosis. A bound touched
            # by this numerical candidate is not a firmware fault, and failure
            # of these local starts does not establish global unreachability.
            bound_tolerance = 1e-6
            active_bounds = []
            for index, value in enumerate(best.joints):
                for side, bound in (('lower', self.lower_bounds[index]),
                                    ('upper', self.upper_bounds[index])):
                    if abs(value - bound) <= bound_tolerance:
                        active_bounds.append({
                            'joint': index + 1, 'side': side, 'valueRad': float(value),
                            'boundRad': float(bound), 'toleranceRad': bound_tolerance,
                        })
            failure = {
                'failureKind': 'local_pose_residual_caps',
                'localSearchOnly': True, 'globalReachabilityDetermined': False,
                'targetXyzM': target_xyz.tolist(), 'targetRotation': target_rotation.tolist(),
                'seedJointsRad': seed.tolist(),
                'maxPositionErrorM': self.max_position_error_m,
                'maxRotationErrorRad': self.max_rotation_error_rad,
                'bestCandidate': {
                    'jointsRad': list(best.joints), 'achievedXyzM': list(best.achieved_xyz),
                    'achievedRotation': [list(row) for row in best.achieved_rotation],
                    'signedPositionErrorM': (np.asarray(best.achieved_xyz) - target_xyz).tolist(),
                    'signedPositionErrorConvention': 'achieved_minus_target',
                    'positionErrorM': best.position_error_m,
                    'rotationErrorRad': best.rotation_error_rad,
                    'seedDistanceRad': best.seed_distance_rad,
                    'maxJointDeltaRad': best.max_joint_delta_rad,
                    'solverMethod': best.solver_method,
                    'optimizerSuccess': best.optimizer_success,
                },
                'activePhysicalBounds': active_bounds,
                'candidateCount': len(candidates),
                'constrainedTimedOut': fallback_timed_out,
                'boundsSource': self.provenance['boundsSource'],
            }
            bounds_summary = ','.join(f'J{bound["joint"]}:{bound["side"]}'
                                      for bound in active_bounds) or 'none'
            raise PiperIKError(
                'bounded Piper IK exceeds pose residual caps: '
                f'position={best.position_error_m:.6f} m (cap={self.max_position_error_m:.6f}), '
                f'rotation={math.degrees(best.rotation_error_rad):.4f} deg '
                f'(cap={math.degrees(self.max_rotation_error_rad):.4f}); no accepted target'
                + f'; active_bounds={bounds_summary}; local search only'
                + ('; local constrained fallback reached 0.5 s budget' if fallback_timed_out else ''),
                diagnostics=failure)
        return replace(min(accepted, key=lambda candidate: candidate.weighted_objective),
                       solve_runtime_sec=time.monotonic()-solve_started)
