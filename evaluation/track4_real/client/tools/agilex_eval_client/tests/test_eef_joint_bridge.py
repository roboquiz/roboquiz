import json
import math
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from tools.agilex_eval_client.eef_joint_bridge import EefJointBridgeError, PiperEefJointBridge
from tools.agilex_eval_client.piper_ik import PiperIK, PiperIKError, PIPER_DEFAULT_LOWER, PIPER_DEFAULT_UPPER


class FixedSolver:
    """Misbehaving/fixed solver used to test bridge validation independently."""
    def __init__(self, joints):
        self.joints = np.array(joints, dtype=float)
        self.fk = PiperIK(PIPER_DEFAULT_LOWER, PIPER_DEFAULT_UPPER)
        self.calls = []
        self.provenance = {'model': 'test-fixed-solver'}

    def forward(self, joints):
        return self.fk.forward(joints)

    def solve(self, xyz, rotation, seed):
        self.calls.append(np.array(seed))
        return SimpleNamespace(joints=tuple(self.joints), projected=False)


class EefJointBridgeTests(unittest.TestCase):
    def setUp(self):
        self.q = np.array([0., .5, -.8, .1, .4, -.1])
        self.fk = PiperIK(PIPER_DEFAULT_LOWER, PIPER_DEFAULT_UPPER)
        self.measured = np.r_[self.q, .02, self.q, .04]
        self.observed = self.pose(self.q, self.q, (.25, .5))

    def pose(self, left, right, grips=(.25, .5)):
        result = []
        for joints, grip in zip((left, right), grips):
            xyz, rotation = self.fk.forward(joints)
            result.extend(np.r_[xyz, rotation[:, 0], rotation[:, 1], grip])
        return np.array(result)

    def test_real_solver_maps_two_arm_chunk_and_preserves_source_and_grippers(self):
        bridge = PiperEefJointBridge()
        left = self.q.copy(); left[0] += .02
        right = self.q.copy(); right[1] += .015
        actions = [self.pose(left, right, (1., 0.)), self.pose(self.q, self.q, (.1, .9))]
        original = np.array(actions)
        plan = bridge.prepare(actions, self.observed, self.measured)
        self.assertEqual(len(plan.joint_actions), 2)
        np.testing.assert_array_equal(plan.source_eef_actions, original)
        np.testing.assert_array_equal(plan.start_joints, self.measured)
        np.testing.assert_allclose(np.array(plan.joint_actions)[:, [6,13]], [[.08,0.],[.008,.072]])
        self.assertEqual(plan.provenance['commandInterface'], 'joint')
        self.assertFalse(plan.provenance['physicalBoundsRelaxed'])
        self.assertFalse(plan.provenance['modelNormalizerChanged'])
        self.assertFalse(plan.provenance['hardwareExecutionValidated'])
        self.assertLess(plan.diagnostics['maxPositionErrorM'], .0001)
        json.dumps(plan.as_dict())
        actions[0][:] = 0
        np.testing.assert_array_equal(plan.source_eef_actions, original)

    def test_frame_mismatch_rejected_before_solver_runs(self):
        for arm_offset in (0,10):
            solver = FixedSolver(self.q)
            bridge = PiperEefJointBridge(solver)
            observed = self.observed.copy(); observed[arm_offset] += .0031
            with self.assertRaisesRegex(EefJointBridgeError, 'does not match Piper FK'):
                bridge.prepare([self.observed], observed, self.measured)
            self.assertEqual(solver.calls, [])

    def test_orientation_frame_mismatch_rejected(self):
        solver = FixedSolver(self.q)
        observed = self.observed.copy()
        _, rotation = self.fk.forward(self.q)
        rotation = Rotation.from_euler('z', 1.01, degrees=True).as_matrix() @ rotation
        observed[3:9] = np.r_[rotation[:,0],rotation[:,1]]
        with self.assertRaisesRegex(EefJointBridgeError, 'does not match Piper FK'):
            PiperEefJointBridge(solver).prepare([self.observed], observed, self.measured)
        self.assertEqual(solver.calls, [])

    def test_actual_measurement_validates_frame_when_start_is_last_published(self):
        solver = FixedSolver(self.q)
        start = self.measured.copy(); start[0] += .2; start[7] -= .1
        plan = PiperEefJointBridge(solver).prepare([self.observed], self.observed,
                                                self.measured, start_joints=start)
        np.testing.assert_array_equal(plan.start_joints, start)
        np.testing.assert_array_equal(solver.calls[0], start[:6])
        np.testing.assert_array_equal(solver.calls[1], start[7:13])
        self.assertLess(plan.diagnostics['frameChecks']['left']['positionErrorM'], 1e-12)

    def test_projection_is_explicit_even_if_solver_falsely_reports_exact(self):
        target = self.observed.copy(); target[0] += .004
        plan = PiperEefJointBridge(FixedSolver(self.q)).prepare([target], self.observed, self.measured)
        self.assertEqual(plan.diagnostics['projectedArmTargets'], 1)
        self.assertEqual(plan.diagnostics['projectedWaypoints'], 1)
        self.assertAlmostEqual(plan.diagnostics['maxPositionErrorM'], .004)
        np.testing.assert_array_equal(plan.source_eef_actions[0], target)

    def test_late_bad_pose_fails_complete_chunk_with_failure_location(self):
        bad = self.observed.copy(); bad[10] += .006
        with self.assertRaises(EefJointBridgeError) as caught:
            PiperEefJointBridge(FixedSolver(self.q)).prepare(
                [self.observed, bad], self.observed, self.measured)
        self.assertIn('residual exceeds caps', str(caught.exception))
        self.assertEqual(caught.exception.diagnostics['failedModelStep'], 1)
        self.assertEqual(caught.exception.diagnostics['failedArm'], 'right')
        self.assertNotIn('solverFailure', caught.exception.diagnostics)

    def test_explicit_position_budget_accepts_7_5mm_only_when_enabled_and_records_it(self):
        target = self.observed.copy(); target[0] += .0075
        with self.assertRaisesRegex(EefJointBridgeError, 'residual exceeds caps'):
            PiperEefJointBridge(FixedSolver(self.q)).prepare([target], self.observed, self.measured)
        bridge = PiperEefJointBridge(FixedSolver(self.q), max_position_error_m=.008)
        plan = bridge.prepare([target], self.observed, self.measured)
        self.assertAlmostEqual(plan.diagnostics['maxPositionErrorM'], .0075)
        self.assertEqual(plan.provenance['maxPositionErrorM'], .008)
        self.assertEqual(plan.provenance['maxRotationErrorRad'], math.radians(3))
        self.assertFalse(plan.provenance['physicalBoundsRelaxed'])
        np.testing.assert_array_equal(plan.source_eef_actions[0], target)
        target[0] = self.observed[0] + .0081
        with self.assertRaisesRegex(EefJointBridgeError, 'residual exceeds caps'):
            bridge.prepare([target], self.observed, self.measured)
        configured = PiperEefJointBridge(max_position_error_m=.008)
        self.assertEqual(configured.solver.max_position_error_m, .008)
        self.assertEqual(configured.solver.provenance['maxPositionErrorM'], .008)
        self.assertEqual(PiperEefJointBridge().solver.max_position_error_m, .005)

    def test_position_budget_override_keeps_frame_rotation_and_joint_checks(self):
        bridge = PiperEefJointBridge(FixedSolver(self.q), max_position_error_m=.008)
        wrong_frame = self.observed.copy(); wrong_frame[0] += .0031
        with self.assertRaisesRegex(EefJointBridgeError, 'does not match Piper FK'):
            bridge.prepare([self.observed], wrong_frame, self.measured)
        target = self.observed.copy()
        _, rotation = self.fk.forward(self.q)
        rotation = Rotation.from_euler('x', 3.1, degrees=True).as_matrix() @ rotation
        target[3:9] = np.r_[rotation[:,0], rotation[:,1]]
        with self.assertRaisesRegex(EefJointBridgeError, 'residual exceeds caps'):
            bridge.prepare([target], self.observed, self.measured)
        q = self.q.copy(); q[1] = -.001
        with self.assertRaisesRegex(EefJointBridgeError, 'physical joint bounds'):
            PiperEefJointBridge(FixedSolver(q), max_position_error_m=.008).prepare(
                [self.observed], self.observed, self.measured)

    def test_position_budget_validation_and_subclass_default_compatibility(self):
        for cap in (0, -1, float('nan'), float('inf'), True, 'bad'):
            with self.subTest(cap=cap), self.assertRaisesRegex(EefJointBridgeError, 'positive and finite'):
                PiperEefJointBridge(max_position_error_m=cap)
        class DiagnosticBridge(PiperEefJointBridge):
            max_position_error_m = .008
        self.assertEqual(DiagnosticBridge().solver.max_position_error_m, .008)
        self.assertEqual(DiagnosticBridge(max_position_error_m=.006).solver.max_position_error_m, .006)

    def test_solver_failure_diagnostics_survive_bridge_with_arm_and_waypoint(self):
        failure = {'localSearchOnly': True, 'globalReachabilityDetermined': False,
                   'activePhysicalBounds': [{'joint': 5, 'side': 'upper'}],
                   'bestCandidate': {'jointsRad': self.q.tolist()}}

        class FailingSolver(FixedSolver):
            def solve(self, xyz, rotation, seed):
                result = super().solve(xyz, rotation, seed)
                if len(self.calls) == 4:
                    raise PiperIKError('active_bounds=J5:upper; local search only',
                                       diagnostics=failure)
                return result

        solver = FailingSolver(self.q)
        with self.assertRaises(EefJointBridgeError) as caught:
            PiperEefJointBridge(solver).prepare([self.observed] * 2, self.observed, self.measured)
        diagnostic = caught.exception.diagnostics
        self.assertEqual(diagnostic['failedModelStep'], 1)
        self.assertEqual(diagnostic['failedArm'], 'right')
        self.assertEqual(diagnostic['solverFailure'], failure)
        self.assertIn('EE waypoint 1 right', str(caught.exception))
        self.assertIn('active_bounds=J5:upper', str(caught.exception))
        self.assertEqual(len(solver.calls), 4)
        # Subsequent mutation of a solver's retained state must not alter the
        # diagnostic that the caller serializes into a failed chunk trace.
        failure['bestCandidate']['jointsRad'][0] = 99.
        self.assertNotEqual(diagnostic['solverFailure']['bestCandidate']['jointsRad'][0], 99.)
        json.dumps(diagnostic, allow_nan=False)

    def test_rotation_projection_cap_independently_rechecked(self):
        target = self.observed.copy()
        _, rotation = self.fk.forward(self.q)
        rotation = Rotation.from_euler('x', 3.1, degrees=True).as_matrix() @ rotation
        target[3:9] = np.r_[rotation[:,0],rotation[:,1]]
        with self.assertRaisesRegex(EefJointBridgeError, 'residual exceeds caps'):
            PiperEefJointBridge(FixedSolver(self.q)).prepare([target], self.observed, self.measured)

    def test_all_source_values_validated_before_any_ik(self):
        for kind in ('nan', 'bool', 'gripper', 'degenerate'):
            with self.subTest(kind=kind):
                solver = FixedSolver(self.q)
                bad = self.observed.tolist()
                if kind == 'nan': bad[1] = float('nan')
                if kind == 'bool': bad[2] = True
                if kind == 'gripper': bad[19] = 1.01
                if kind == 'degenerate': bad[13:19] = [0.]*6
                with self.assertRaises(ValueError):
                    PiperEefJointBridge(solver).prepare([self.observed, bad], self.observed, self.measured)
                self.assertEqual(solver.calls, [])

    def test_measured_and_start_bounds_do_not_clip(self):
        bridge = PiperEefJointBridge(FixedSolver(self.q))
        for index, value in ((1,-.0001),(2,.0001),(6,-.001001),(13,.0801)):
            for argument in ('measured', 'start'):
                with self.subTest(index=index,argument=argument):
                    bad = self.measured.copy(); bad[index] = value
                    with self.assertRaisesRegex(EefJointBridgeError, 'physical joint/gripper bounds|gripper feedback outside accepted range'):
                        bridge.prepare([self.observed], self.observed,
                                       bad if argument == 'measured' else self.measured,
                                       start_joints=bad if argument == 'start' else None)

    def test_measured_closed_offset_records_raw_and_does_not_relax_start_commands(self):
        bridge = PiperEefJointBridge(FixedSolver(self.q))
        for value in (-.0003, -.001):
            with self.subTest(value=value):
                measured = self.measured.copy()
                measured[[6, 13]] = value
                plan = bridge.prepare([self.observed], self.observed, measured)
                np.testing.assert_array_equal(np.array(plan.start_joints)[[6, 13]], [0., 0.])
                np.testing.assert_array_equal(plan.diagnostics['measuredJointsRaw'], measured)
                self.assertEqual(plan.diagnostics['measuredGripperZeroCorrectionsMetres'],
                                 {'left': -value, 'right': -value})
                self.assertFalse(plan.provenance['physicalBoundsRelaxed'])
                np.testing.assert_array_equal(measured[[6, 13]], [value, value])
                with self.assertRaisesRegex(EefJointBridgeError, 'start joints exceeds Piper physical'):
                    bridge.prepare([self.observed], self.observed, self.measured, start_joints=measured)
        for value in (-.001001, -.0072, .080001, float('nan')):
            measured = self.measured.copy(); measured[6] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                bridge.prepare([self.observed], self.observed, measured)

    def test_invalid_solver_joint_result_rejected(self):
        q = self.q.copy(); q[1] = -.001
        with self.assertRaisesRegex(EefJointBridgeError, 'physical joint bounds'):
            PiperEefJointBridge(FixedSolver(q)).prepare([self.observed], self.observed, self.measured)

    def test_each_model_waypoint_uses_previous_joint_solution_seed(self):
        solver = FixedSolver(self.q)
        start = self.measured.copy(); start[0] += .1
        PiperEefJointBridge(solver).prepare([self.observed]*2, self.observed, self.measured, start)
        np.testing.assert_array_equal(solver.calls[0], start[:6])
        np.testing.assert_array_equal(solver.calls[2], self.q)
        np.testing.assert_array_equal(solver.calls[3], self.q)


if __name__ == '__main__':
    unittest.main()
