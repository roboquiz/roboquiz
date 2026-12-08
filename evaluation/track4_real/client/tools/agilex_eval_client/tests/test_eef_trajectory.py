from dataclasses import FrozenInstanceError
import math
import unittest

import numpy as np

from tools.agilex_eval_client.eef_trajectory import (
    _slerp, canonicalize_eef20, plan_eef_chunk, rot6d_to_matrix,
)


def axis_rotation(axis, angle):
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(angle) * cross + (1 - math.cos(angle)) * (cross @ cross)


def pose(left_rotation=None, right_rotation=None, xyz=(0., 0., 0.), grips=(0., 0.)):
    rotations = [np.eye(3) if r is None else r for r in (left_rotation, right_rotation)]
    return np.concatenate([np.r_[xyz, r[:, 0], r[:, 1], grip]
                           for r, grip in zip(rotations, grips)])


class EefTrajectoryTests(unittest.TestCase):
    def test_fifty_model_steps_have_265_samples_and_original_time_intervals(self):
        actions = np.stack([pose(xyz=(i / 100, 0, .2)) for i in range(50)])
        plan = plan_eef_chunk(actions, pose())
        self.assertEqual(plan.model_steps, 50)
        self.assertEqual(len(plan.points), 265)
        self.assertEqual(plan.smooth_gripper, False)
        self.assertAlmostEqual(plan.duration, 5.3)
        np.testing.assert_allclose(np.diff([0.] + [p.time_from_start for p in plan.points]), .02)
        endpoints = [p for p in plan.points if p.completes_model_step]
        self.assertEqual([p.model_step for p in endpoints], list(range(50)))
        np.testing.assert_allclose([p.positions for p in endpoints], actions)
        np.testing.assert_allclose([p.time_from_start for p in endpoints], .4 + np.arange(50) * .1)

    def test_xyz_linear_and_grippers_stepwise_in_both_bridge_and_chunk(self):
        start = pose(xyz=(0, 0, 0), grips=(.1, .2))
        actions = [pose(xyz=(1, 2, 3), grips=(.3, .4)),
                   pose(xyz=(2, 4, 6), grips=(.5, .6))]
        plan = plan_eef_chunk(actions, start)
        for index, point in enumerate(plan.points):
            value = np.asarray(point.positions)
            xyz = np.array((1, 2, 3)) * ((index + 1) / 20 if index < 20 else 1 + (index - 19) / 5)
            np.testing.assert_allclose(value[:3], xyz)
            np.testing.assert_allclose(value[10:13], xyz)
            expected = (.1, .2) if index < 19 else (.3, .4) if index < 24 else (.5, .6)
            self.assertEqual((value[9], value[19]), expected)
        self.assertEqual(plan.points[0].boundary_alpha, .05)
        self.assertTrue(all(point.blend_weight is None for point in plan.points[20:]))

    def test_rotations_follow_shortest_path_across_plus_minus_pi(self):
        start = pose(axis_rotation((0, 0, 1), math.radians(179)))
        target = pose(axis_rotation((0, 0, 1), math.radians(-179)))
        plan = plan_eef_chunk([target], start, blend_steps=20)
        for point in plan.points:
            expected = axis_rotation((0, 0, 1), math.radians(179 + 2 * point.fraction))
            actual = rot6d_to_matrix(np.asarray(point.positions)[3:9])
            np.testing.assert_allclose(actual, expected, atol=1e-12)
        np.testing.assert_allclose(rot6d_to_matrix(np.asarray(plan.points[9].positions)[3:9]),
                                   axis_rotation((0, 0, 1), math.pi), atol=1e-12)

    def test_half_turns_around_all_axes_and_arbitrary_axis_are_finite_so3(self):
        for axis in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, -2, 3)):
            with self.subTest(axis=axis):
                target = pose(axis_rotation(axis, math.pi), axis_rotation(axis, math.pi - 1e-10))
                plan = plan_eef_chunk([target], pose(), blend_steps=2)
                for point in plan.points:
                    for offset in (3, 13):
                        matrix = rot6d_to_matrix(np.asarray(point.positions)[offset:offset + 6])
                        np.testing.assert_allclose(matrix.T @ matrix, np.eye(3), atol=1e-12)
                        self.assertAlmostEqual(np.linalg.det(matrix), 1., places=12)
                midpoint = rot6d_to_matrix(np.asarray(plan.points[0].positions)[3:9])
                # Exact pi permits either equally short axis sign. Squaring the
                # halfway rotation must still equal the requested endpoint.
                np.testing.assert_allclose(midpoint @ midpoint, axis_rotation(axis, math.pi), atol=1e-12)

    def test_antipodal_quaternions_and_identical_or_near_identical_rotations(self):
        q = np.array([.2, -.4, .1, .7]); q /= np.linalg.norm(q)
        for fraction in (.01, .5, .99):
            np.testing.assert_allclose(_slerp(q, -q, fraction), q, atol=1e-14)
        for angle in (0., 1e-12, 1e-7, 1e-4):
            target = pose(axis_rotation((1, 2, -3), angle))
            plan = plan_eef_chunk([target], pose(), blend_steps=2)
            midpoint = rot6d_to_matrix(np.asarray(plan.points[0].positions)[3:9])
            np.testing.assert_allclose(midpoint, axis_rotation((1, 2, -3), angle / 2), atol=1e-12)

    def test_canonical_endpoint_preserves_pose_and_raw_actions_without_mutation(self):
        action = pose(xyz=(.2, -.3, .4), grips=(.2, .8))
        action[3:9] = [2., 0., 0., .5, 3., 0.]
        original = action.copy()
        canonical = canonicalize_eef20(action)
        np.testing.assert_array_equal(action, original)
        np.testing.assert_allclose(canonical, pose(xyz=(.2, -.3, .4), grips=(.2, .8)))
        plan = plan_eef_chunk([action], pose())
        np.testing.assert_array_equal(plan.raw_actions[0], original)
        np.testing.assert_allclose(plan.points[-1].positions, canonical)
        action[:] = 0
        np.testing.assert_array_equal(plan.raw_actions[0], original)
        with self.assertRaises(FrozenInstanceError):
            plan.points[0].model_step = 3

    def test_boundary_after_interruption_uses_last_published_pose(self):
        first = plan_eef_chunk([pose(axis_rotation((0, 0, 1), 1.), xyz=(1, 0, 0), grips=(1, 1))], pose())
        last = first.points[7].positions
        second = plan_eef_chunk([pose(axis_rotation((0, 0, 1), 2.), xyz=(2, 0, 0))], last)
        expected_x = last[0] * .95 + .05 * 2
        self.assertAlmostEqual(second.points[0].positions[0], expected_x)
        self.assertEqual(second.points[0].positions[9], last[9])
        np.testing.assert_allclose(rot6d_to_matrix(np.asarray(second.points[0].positions)[3:9]),
                                   axis_rotation((0, 0, 1), .4 * .95 + 2 * .05), atol=1e-12)

    def test_single_step_no_bridge_and_one_factor_have_consistent_timing(self):
        action = pose(xyz=(100, -100, 100))
        single = plan_eef_chunk([action], pose())
        self.assertEqual(len(single.points), 20)
        self.assertAlmostEqual(single.duration, .4)
        no_bridge = plan_eef_chunk([action, pose()], pose(), blend_steps=0)
        self.assertEqual(len(no_bridge.points), 6)
        self.assertAlmostEqual(no_bridge.points[0].time_from_start, .1)
        self.assertAlmostEqual(no_bridge.duration, .2)
        np.testing.assert_array_equal(no_bridge.points[0].positions, action)
        unit = plan_eef_chunk([action, pose()], pose(), interp_factor=1, blend_steps=0)
        self.assertEqual(len(unit.points), 2)
        self.assertAlmostEqual(unit.duration, .2)

    def test_degenerate_rotations_in_either_arm_or_late_waypoint_fail_before_return(self):
        for offset in (3, 13):
            for bad in ([0.] * 6, [1, 0, 0, 2, 0, 0], [1, 0, 0, -2, 0, 0],
                        [1, 0, 0, 1, 1e-12, 0], [1e-12, 0, 0, 0, 1, 0]):
                value = pose(); value[offset:offset + 6] = bad
                with self.subTest(offset=offset, bad=bad):
                    with self.assertRaises(ValueError): canonicalize_eef20(value)
                    with self.assertRaises(ValueError): plan_eef_chunk([pose(), value], pose())
                    with self.assertRaises(ValueError): plan_eef_chunk([pose()], value)

    def test_invalid_shape_values_and_timing_fail(self):
        invalid = [[], np.zeros(20), np.zeros((1, 14)), np.zeros((1, 2, 10)),
                   np.full((1, 20), np.nan), np.full((1, 20), np.inf),
                   np.ones((1, 20), dtype=bool), np.ones((1, 20), dtype=complex)]
        for value in invalid:
            with self.subTest(shape=np.shape(value)), self.assertRaises(ValueError):
                plan_eef_chunk(value, pose())
        for value in (None, np.zeros(14), np.zeros((1, 20)), [True] + pose().tolist()[1:]):
            with self.subTest(value=value), self.assertRaises(ValueError): canonicalize_eef20(value)
        for kwargs in ([{'action_dt': v} for v in (0, -1, True, '0.1', np.nan, np.inf)]
                       + [{'interp_factor': v} for v in (0, -1, True, 1.5)]
                       + [{'blend_steps': v} for v in (-1, True, 1.5)]
                       + [{'action_dt': 1e308}]):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                plan_eef_chunk([pose(), pose(), pose()], pose(), **kwargs)

    def test_against_independent_scipy_slerp_for_random_rotations(self):
        try:
            from scipy.spatial.transform import Rotation, Slerp
        except ImportError:
            self.skipTest('optional independent scipy reference is not installed')
        random = np.random.RandomState(1717)
        for _ in range(20):
            rotations = Rotation.random(4, random_state=random)
            matrices = rotations.as_matrix()
            plan = plan_eef_chunk([pose(matrices[1], matrices[3])], pose(matrices[0], matrices[2]))
            fractions = np.array([p.fraction for p in plan.points])
            for arm in (0, 1):
                expected = Slerp([0, 1], rotations[2 * arm:2 * arm + 2])(fractions).as_matrix()
                actual = np.stack([rot6d_to_matrix(np.asarray(p.positions)[10 * arm + 3:10 * arm + 9])
                                   for p in plan.points])
                np.testing.assert_allclose(actual, expected, atol=2e-12)


if __name__ == '__main__':
    unittest.main()
