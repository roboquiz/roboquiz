"""Plan native Piper joint waypoints from an absolute per-arm-base EEF20 chunk.

This module never imports ROS or publishes actions. It validates the complete
chunk before returning any waypoints. IK may approximate a requested pose only
within explicit residual caps; every approximation is retained in diagnostics.
Interpolation and command publication belong to the caller. Grippers retain
their original model waypoint values, converted from normalized opening to m.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import math
import json
from pathlib import Path

import numpy as np

from .eef_trajectory import _numeric_array, canonicalize_eef20, rot6d_to_matrix
from tools.songling_eval_orchestrator.piper_driver_runtime import measured_gripper_metres


class EefJointBridgeError(ValueError):
    def __init__(self, message, *, diagnostics=None):
        super().__init__(message)
        self.diagnostics = diagnostics or {}


@dataclass(frozen=True)
class EefJointBridgePlan:
    joint_actions: tuple[tuple[float, ...], ...]
    start_joints: tuple[float, ...]
    source_eef_actions: tuple[tuple[float, ...], ...]
    diagnostics: dict
    provenance: dict

    def as_dict(self):
        return {
            'jointActions': self.joint_actions,
            'startJoints': self.start_joints,
            'sourceEefActions': self.source_eef_actions,
            'diagnostics': self.diagnostics,
            'provenance': self.provenance,
        }


def _rotation_error(actual, requested):
    cosine = (np.trace(np.asarray(actual).T @ requested) - 1.) / 2.
    return float(math.acos(float(np.clip(cosine, -1., 1.))))


class PiperEefJointBridge:
    """Use current measured joints to establish the native pose convention.

    The 3 mm / 1 degree frame-check allowances accommodate asynchronous native
    joint and EEF feedback. They are not a calibration or tool-frame transform.
    Per-target approximation defaults to 5 mm / 3 degrees. A caller can set an
    explicit position budget; it is checked independently and recorded. No model normalizer,
    Cartesian range, physical joint bound, or gripper range is changed here.
    """
    frame_position_tolerance_m = .003
    frame_rotation_tolerance_rad = math.radians(1.)
    max_position_error_m = .005
    max_rotation_error_rad = math.radians(3.)

    def __init__(self, solver=None, *, max_position_error_m=None, max_joint_delta_rad=None,
                 calibration_bundle=None, min_cross_arm_clearance_m=0.08,
                 min_link_clearance_m=0.15, urdf_path=None):
        # Delay the SDK-dependent solver import until this optional mode is used.
        from .piper_ik import PiperIK, PIPER_DEFAULT_LOWER, PIPER_DEFAULT_UPPER

        # Preserve subclass defaults used by offline diagnostics when there is
        # no explicit override. Never change the class/global default budget.
        cap = self.max_position_error_m if max_position_error_m is None else max_position_error_m
        try:
            if isinstance(cap, (bool, np.bool_)):
                raise ValueError()
            cap = float(cap)
            if not math.isfinite(cap) or cap <= 0:
                raise ValueError()
        except (TypeError, ValueError) as exc:
            raise EefJointBridgeError('max_position_error_m must be positive and finite') from exc
        self.max_position_error_m = cap
        self.min_cross_arm_clearance_m = float(min_cross_arm_clearance_m)
        if self.min_cross_arm_clearance_m < 0 or not math.isfinite(self.min_cross_arm_clearance_m):
            raise EefJointBridgeError('min_cross_arm_clearance_m must be finite and non-negative')
        self.min_link_clearance_m = float(min_link_clearance_m)
        if self.min_link_clearance_m < 0 or not math.isfinite(self.min_link_clearance_m):
            raise EefJointBridgeError('min_link_clearance_m must be finite and non-negative')
        self._arm_to_common = None
        self.collision_model = None
        if urdf_path:
            from .piper_urdf_collision import PiperUrdfCollisionModel
            self.collision_model = PiperUrdfCollisionModel(urdf_path)
        if calibration_bundle:
            bundle = json.loads(Path(calibration_bundle).read_text(encoding='utf-8'))
            extrinsics = bundle.get('extrinsics', {})
            transforms = []
            for arm in ('left', 'right'):
                matrix = np.asarray(
                    extrinsics['camera_front_to_arm_' + arm]['matrix'], dtype=np.float64)
                if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
                    raise EefJointBridgeError('invalid front-camera calibration for ' + arm)
                transforms.append(np.linalg.inv(matrix))
            self._arm_to_common = tuple(transforms)
        if max_joint_delta_rad is None:
            self.max_joint_delta_rad = None
        else:
            try:
                delta_cap = float(max_joint_delta_rad)
                if not math.isfinite(delta_cap) or delta_cap <= 0:
                    raise ValueError()
            except (TypeError, ValueError) as exc:
                raise EefJointBridgeError('max_joint_delta_rad must be positive and finite') from exc
            self.max_joint_delta_rad = delta_cap

        self._lower6 = _numeric_array(PIPER_DEFAULT_LOWER, (6,), 'Piper lower bounds')
        self._upper6 = _numeric_array(PIPER_DEFAULT_UPPER, (6,), 'Piper upper bounds')
        self.lower14 = tuple(np.r_[self._lower6, 0., self._lower6, 0.].tolist())
        self.upper14 = tuple(np.r_[self._upper6, .08, self._upper6, .08].tolist())
        self.solver = solver if solver is not None else PiperIK(
            self._lower6, self._upper6,
            max_position_error_m=self.max_position_error_m,
            max_rotation_error_rad=self.max_rotation_error_rad,
        )

    def _joint14(self, value, label):
        joints = _numeric_array(value, (14,), label)
        if (np.any(joints < self.lower14) or np.any(joints > self.upper14)):
            raise EefJointBridgeError(f'{label} exceeds Piper physical joint/gripper bounds')
        return joints

    @staticmethod
    def _eef(value, label):
        try:
            action = canonicalize_eef20(value)
        except (TypeError, ValueError) as exc:
            raise EefJointBridgeError(f'{label}: {exc}') from exc
        if np.any(action[[9, 19]] < 0.) or np.any(action[[9, 19]] > 1.):
            raise EefJointBridgeError(f'{label} grippers must be normalized openings in [0, 1]')
        return action

    def prepare(self, actions, observed_eef, measured_joints, start_joints=None):
        """Return all joint waypoints, or raise without returning a partial plan.

        ``start_joints`` may be the last fully published pair from the preceding
        chunk. Current measured joints always independently verify the observed
        EEF frame; a planned command is never substituted for that check.
        """
        raw = _numeric_array(actions, (None, 20), 'EEF actions')
        canonical = [self._eef(row, f'EEF action {index}')
                     for index, row in enumerate(raw)]
        observed = self._eef(observed_eef, 'observed EEF')
        measured_raw = _numeric_array(measured_joints, (14,), 'measured joints').copy()
        measured = measured_raw.copy()
        for index in (6, 13):
            try:
                measured[index] = measured_gripper_metres(float(measured[index]))
            except ValueError as exc:
                raise EefJointBridgeError(f'measured joints: {exc}') from exc
        measured = self._joint14(measured, 'measured joints')
        start = measured.copy() if start_joints is None else self._joint14(start_joints, 'start joints')
        diagnostics = {'frameChecks': {}, 'waypoints': [], 'projectedArmTargets': 0,
                       'projectedWaypoints': 0, 'maxPositionErrorM': 0.,
                       'maxRotationErrorRad': 0., 'maxJointDeltaRad': 0.}
        diagnostics['measuredJointsRaw'] = measured_raw.tolist()
        diagnostics['measuredGripperZeroCorrectionsMetres'] = {
            side: float(measured[index] - measured_raw[index])
            for side, index in (('left', 6), ('right', 13))}
        for arm, eef_offset, joint_offset in (('left', 0, 0), ('right', 10, 7)):
            xyz, rotation = self.solver.forward(measured[joint_offset:joint_offset + 6])
            xyz = _numeric_array(xyz, (3,), f'{arm} forward xyz')
            rotation = _numeric_array(rotation, (3, 3), f'{arm} forward rotation')
            position_error = float(np.linalg.norm(xyz - observed[eef_offset:eef_offset + 3]))
            rotation_error = _rotation_error(rotation, rot6d_to_matrix(observed[eef_offset + 3:eef_offset + 9]))
            check = {'positionErrorM': position_error, 'rotationErrorRad': rotation_error,
                     'positionToleranceM': self.frame_position_tolerance_m,
                     'rotationToleranceRad': self.frame_rotation_tolerance_rad}
            diagnostics['frameChecks'][arm] = check
            if (position_error > self.frame_position_tolerance_m
                    or rotation_error > self.frame_rotation_tolerance_rad):
                raise EefJointBridgeError(
                    f'{arm} measured EEF does not match Piper FK: '
                    f'{position_error:.6f} m, {math.degrees(rotation_error):.3f} deg; '
                    'check pose frame/tool convention and feedback synchronization',
                    diagnostics=diagnostics)

        previous = start.copy()
        current_eef = observed.copy()
        joint_actions = []
        for index, action in enumerate(canonical):
            target_eef = action
            waypoint = previous.copy()
            detail = {'modelStep': index, 'arms': {}}
            projected_waypoint = False
            for arm, eef_offset, joint_offset in (('left', 0, 0), ('right', 10, 7)):
                target_xyz = action[eef_offset:eef_offset + 3]
                target_rotation = rot6d_to_matrix(action[eef_offset + 3:eef_offset + 9])
                seed = previous[joint_offset:joint_offset + 6].copy()
                try:
                    result = self.solver.solve(target_xyz, target_rotation, seed)
                    joints = _numeric_array(result.joints, (6,), f'{arm} IK joints')
                    if np.any(joints < self._lower6) or np.any(joints > self._upper6):
                        raise ValueError('IK result exceeds Piper physical joint bounds')
                    xyz, rotation = self.solver.forward(joints)
                    xyz = _numeric_array(xyz, (3,), f'{arm} solved xyz')
                    rotation = _numeric_array(rotation, (3, 3), f'{arm} solved rotation')
                    position_error = float(np.linalg.norm(xyz - target_xyz))
                    rotation_error = _rotation_error(rotation, target_rotation)
                    if (position_error > self.max_position_error_m
                            or rotation_error > self.max_rotation_error_rad):
                        raise ValueError(f'IK residual exceeds caps: {position_error:.6f} m, '
                                         f'{math.degrees(rotation_error):.3f} deg')
                except (ValueError, TypeError, RuntimeError) as exc:
                    diagnostics['failedModelStep'] = index
                    diagnostics['failedArm'] = arm
                    solver_failure = getattr(exc, 'diagnostics', None)
                    if isinstance(solver_failure, dict) and solver_failure:
                        diagnostics['solverFailure'] = copy.deepcopy(solver_failure)
                    raise EefJointBridgeError(f'EE waypoint {index} {arm}: {exc}',
                                              diagnostics=diagnostics) from exc
                waypoint[joint_offset:joint_offset + 6] = joints
                waypoint[joint_offset + 6] = action[eef_offset + 9] * .08
                delta = float(np.max(np.abs(joints - seed)))
                if self.max_joint_delta_rad is not None and delta > self.max_joint_delta_rad:
                    diagnostics['failedModelStep'] = index
                    diagnostics['failedArm'] = arm
                    diagnostics['maxJointDeltaRad'] = max(diagnostics['maxJointDeltaRad'], delta)
                    raise EefJointBridgeError(
                        f'{arm} IK joint branch jump {delta:.6f} rad exceeds continuity cap '
                        f'{self.max_joint_delta_rad:.6f} rad', diagnostics=diagnostics)
                # Independently flag nonzero residuals even if a solver incorrectly
                # reports projected=False; thresholds only suppress numeric noise.
                projected = bool(getattr(result, 'projected', False)
                                 or position_error > 1e-6 or rotation_error > 1e-5)
                solved = result.as_dict() if hasattr(result, 'as_dict') else {}
                solved.update({'positionErrorM': position_error, 'rotationErrorRad': rotation_error,
                               'maxJointDeltaRad': delta, 'projected': projected,
                               'targetXyzM': target_xyz.tolist(), 'achievedXyzM': xyz.tolist(),
                               'jointsRad': joints.tolist()})
                detail['arms'][arm] = solved
                diagnostics['projectedArmTargets'] += int(projected)
                projected_waypoint = projected_waypoint or projected
                diagnostics['maxPositionErrorM'] = max(diagnostics['maxPositionErrorM'], position_error)
                diagnostics['maxRotationErrorRad'] = max(diagnostics['maxRotationErrorRad'], rotation_error)
                diagnostics['maxJointDeltaRad'] = max(diagnostics['maxJointDeltaRad'], delta)
            diagnostics['projectedWaypoints'] += int(projected_waypoint)
            diagnostics['waypoints'].append(detail)
            if self._arm_to_common is not None and self.min_cross_arm_clearance_m > 0:
                min_clearance = float('inf')
                min_fraction = 0.0
                # Validate the swept synchronized segment, not only its endpoint.
                for fraction in np.linspace(0.0, 1.0, 11):
                    left = current_eef[0:3] + fraction * (target_eef[0:3] - current_eef[0:3])
                    right = current_eef[10:13] + fraction * (target_eef[10:13] - current_eef[10:13])
                    left_common = (self._arm_to_common[0] @ np.r_[left, 1.0])[:3]
                    right_common = (self._arm_to_common[1] @ np.r_[right, 1.0])[:3]
                    clearance = float(np.linalg.norm(left_common - right_common))
                    if clearance < min_clearance:
                        min_clearance, min_fraction = clearance, fraction
                diagnostics['minCrossArmClearanceM'] = min_clearance
                diagnostics['minCrossArmClearanceFraction'] = min_fraction
                if min_clearance < self.min_cross_arm_clearance_m:
                    diagnostics['failedModelStep'] = index
                    diagnostics['failedConstraint'] = 'cross_arm_clearance'
                    raise EefJointBridgeError(
                        'cross_arm_clearance %.4f m below minimum %.4f m at path fraction %.2f' %
                        (min_clearance, self.min_cross_arm_clearance_m, min_fraction),
                        diagnostics=diagnostics)
                if self.min_link_clearance_m > 0 and (self.collision_model is not None or
                                                      hasattr(self.solver, 'link_positions')):
                    min_link_clearance = float('inf')
                    min_link_fraction = 0.0
                    previous_left = previous[0:6]
                    previous_right = previous[7:13]
                    target_left = waypoint[0:6]
                    target_right = waypoint[7:13]
                    for fraction in np.linspace(0.0, 1.0, 101):
                        left_q = previous_left + fraction * (target_left - previous_left)
                        right_q = previous_right + fraction * (target_right - previous_right)
                        if self.collision_model is not None:
                            left_spheres = self.collision_model.link_spheres(left_q)
                            right_spheres = self.collision_model.link_spheres(right_q)
                            clearance = min(
                                float(np.linalg.norm(
                                    (self._arm_to_common[0] @ np.r_[left_center, 1.0])[:3] -
                                    (self._arm_to_common[1] @ np.r_[right_center, 1.0])[:3]
                                ) - left_radius - right_radius)
                                for left_center, left_radius in left_spheres
                                for right_center, right_radius in right_spheres
                            )
                        else:
                            left_points = self.solver.link_positions(left_q)
                            right_points = self.solver.link_positions(right_q)
                            left_points = np.asarray([
                                (self._arm_to_common[0] @ np.r_[point, 1.0])[:3]
                                for point in left_points])
                            right_points = np.asarray([
                                (self._arm_to_common[1] @ np.r_[point, 1.0])[:3]
                                for point in right_points])
                            clearance = float(np.min(np.linalg.norm(
                                left_points[:, None, :] - right_points[None, :, :], axis=2)))
                        if clearance < min_link_clearance:
                            min_link_clearance, min_link_fraction = clearance, fraction
                    diagnostics['minLinkClearanceM'] = min_link_clearance
                    diagnostics['minLinkClearanceFraction'] = min_link_fraction
                    if min_link_clearance < self.min_link_clearance_m:
                        diagnostics['failedModelStep'] = index
                        diagnostics['failedConstraint'] = 'cross_arm_link_clearance'
                        raise EefJointBridgeError(
                            'cross_arm_link_clearance %.4f m below minimum %.4f m at path fraction %.2f' %
                            (min_link_clearance, self.min_link_clearance_m, min_link_fraction),
                            diagnostics=diagnostics)
            joint_actions.append(tuple(float(v) for v in waypoint))
            previous = waypoint
            current_eef = target_eef.copy()

        provenance = {
            'sourceInterface': 'eef', 'commandInterface': 'joint',
            'bridge': 'piper_bounded_ik_v1', 'actionFrame': 'per_arm_base',
            'sourceActionSpace': 'absolute', 'sourceActionsPreserved': True,
            'modelNormalizerChanged': False, 'physicalBoundsRelaxed': False,
            'maxPositionErrorM': self.max_position_error_m,
            'maxRotationErrorRad': self.max_rotation_error_rad,
            'maxJointDeltaRad': self.max_joint_delta_rad,
            'minCrossArmClearanceM': self.min_cross_arm_clearance_m,
            'minLinkClearanceM': self.min_link_clearance_m,
            'collisionModel': ('piper_urdf_collision_spheres' if self.collision_model is not None
                               else 'piper_fk_link_origins'),
            'framePositionToleranceM': self.frame_position_tolerance_m,
            'frameRotationToleranceRad': self.frame_rotation_tolerance_rad,
            'gripperConversion': 'normalized_opening * 0.08 metres; no interpolation',
            'lowerJoint14': self.lower14, 'upperJoint14': self.upper14,
            'solver': dict(getattr(self.solver, 'provenance', {})),
            'hardwareExecutionValidated': False,
        }
        return EefJointBridgePlan(tuple(joint_actions), tuple(float(v) for v in start),
                                 tuple(tuple(float(v) for v in row) for row in raw),
                                 diagnostics, provenance)
