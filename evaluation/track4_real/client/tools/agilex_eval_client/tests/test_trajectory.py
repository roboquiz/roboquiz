import ast
from dataclasses import FrozenInstanceError
import os
from pathlib import Path
import unittest
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from tools.agilex_eval_client.trajectory import plan_joint_chunk


class JointTrajectoryTests(unittest.TestCase):
    def test_fifty_steps_remain_about_five_seconds_not_fifty_hz_fast_forward(self):
        actions = np.linspace(np.zeros(14), np.ones(14), 50)
        plan = plan_joint_chunk(actions, np.zeros(14))
        self.assertEqual(plan.model_steps, 50)
        self.assertEqual(len(plan.points), 265)
        self.assertAlmostEqual(plan.duration, 5.3)
        np.testing.assert_allclose(np.diff([0.] + [p.time_from_start for p in plan.points]), .02)
        endpoints = [p for p in plan.points if p.completes_model_step]
        self.assertEqual([p.model_step for p in endpoints], list(range(50)))
        np.testing.assert_array_equal([p.positions for p in endpoints], actions)
        np.testing.assert_allclose([p.time_from_start for p in endpoints], .4 + np.arange(50) * .1)

    def test_boundary_starts_from_last_published_target_and_is_twenty_substeps(self):
        old = np.ones(14)
        plan = plan_joint_chunk(np.zeros((2, 14)), old)
        first, last_bridge = plan.points[0], plan.points[19]
        self.assertAlmostEqual(first.positions[0], .95)
        self.assertAlmostEqual(first.time_from_start, .02)
        self.assertEqual(first.source_base_index, 0)
        self.assertEqual(first.boundary_alpha, .05)
        self.assertFalse(first.completes_model_step)
        self.assertEqual(last_bridge.positions, (0.,) * 14)
        self.assertAlmostEqual(last_bridge.time_from_start, .4)
        self.assertTrue(last_bridge.completes_model_step)
        self.assertTrue(all(point.blend_weight is None for point in plan.points[20:]))

    def test_grippers_stay_stepwise_across_boundary_and_internal_interpolation(self):
        old = np.zeros(14)
        old[[6, 13]] = [.01, .02]
        actions = np.zeros((2, 14))
        actions[0, [6, 13]] = [.03, .04]
        actions[1, [6, 13]] = [.05, .06]
        plan = plan_joint_chunk(actions, old)
        for point in plan.points[:19]:
            self.assertEqual((point.positions[6], point.positions[13]), (.01, .02))
        for point in plan.points[19:24]:
            self.assertEqual((point.positions[6], point.positions[13]), (.03, .04))
        self.assertEqual((plan.points[24].positions[6], plan.points[24].positions[13]), (.05, .06))

    def test_gripper_smoothing_requires_explicit_true(self):
        plan = plan_joint_chunk(np.ones((1, 14)), np.zeros(14), smooth_gripper=True)
        self.assertAlmostEqual(plan.points[0].positions[6], .05)
        self.assertAlmostEqual(plan.points[0].positions[13], .05)

    def test_no_blend_retains_original_duration_and_model_targets(self):
        actions = np.arange(42, dtype=float).reshape(3, 14)
        plan = plan_joint_chunk(actions, np.zeros(14), blend_steps=0)
        self.assertEqual(len(plan.points), 11)
        self.assertAlmostEqual(plan.points[0].time_from_start, .1)
        self.assertAlmostEqual(plan.duration, .3)
        self.assertEqual(plan.points[0].positions, tuple(actions[0]))
        np.testing.assert_array_equal([p.positions for p in plan.points if p.completes_model_step], actions)

    def test_single_model_step_uses_substep_dt_not_a_two_second_bridge(self):
        plan = plan_joint_chunk(np.ones((1, 14)), np.zeros(14))
        self.assertEqual(len(plan.points), 20)
        self.assertEqual(plan.model_steps, 1)
        self.assertAlmostEqual(plan.duration, .4)
        self.assertEqual(sum(p.completes_model_step for p in plan.points), 1)

    def test_next_chunk_can_start_from_an_interrupted_last_publication(self):
        first = plan_joint_chunk(np.ones((3, 14)), np.zeros(14))
        last_published = first.points[7].positions
        following = plan_joint_chunk(np.full((2, 14), 2.), last_published)
        self.assertAlmostEqual(following.points[0].positions[0], .95 * last_published[0] + .05 * 2.)
        self.assertEqual(following.model_steps, 2)
        self.assertEqual(sum(p.completes_model_step for p in following.points), 2)

    def test_interpolated_points_do_not_add_limits_or_modify_input(self):
        actions = np.full((2, 14), 100.)
        old = np.full(14, 99.)
        plan = plan_joint_chunk(actions, old)
        self.assertEqual(plan.points[-1].positions, (100.,) * 14)
        actions[:] = 0
        old[:] = 0
        self.assertEqual(plan.points[-1].positions, (100.,) * 14)
        with self.assertRaises(FrozenInstanceError):
            plan.points[0].model_step = 20

    def test_invalid_actions_and_start_target_are_rejected_without_reshaping(self):
        bad = [[], np.zeros(14), np.zeros((2, 16)), np.zeros((2, 2, 7)),
               np.full((2, 14), np.nan), np.full((2, 14), np.inf),
               np.ones((2, 14), dtype=bool), np.ones((2, 14), dtype=complex)]
        for value in bad:
            with self.subTest(shape=np.shape(value)), self.assertRaises(ValueError):
                plan_joint_chunk(value, np.zeros(14))
        for start in (None, np.zeros(16), np.zeros((1, 14)), [float('nan')] * 14, [True] * 14):
            with self.subTest(start=start), self.assertRaises(ValueError):
                plan_joint_chunk(np.zeros((2, 14)), start)

    def test_invalid_timing_and_factors_are_rejected(self):
        cases = [{'action_dt': v} for v in (0, -1, True, '0.1', np.nan, np.inf)]
        cases += [{'interp_factor': v} for v in (0, -1, True, 1.5)]
        cases += [{'blend_steps': v} for v in (-1, True, 1.5)]
        cases += [{'smooth_gripper': 1}, {'action_dt': 1e308}]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                plan_joint_chunk(np.zeros((50, 14)), np.zeros(14), **kwargs)

    def test_default_plan_matches_reference_piper_interp5_blend20_numerically(self):
        reference = Path(os.environ.get("PIPER_REFERENCE_CLIENT",
                                        str(Path.home() / "reference_repos/piper-openpi-real-robot-LAW_real/scripts/websocket_policy_client.py")))
        if not reference.is_file():
            self.skipTest('reference checkout not available')
        # Compile selected pure helpers only: never import/run its ROS client.
        names = {'_normalize_numeric_vector', '_normalize_vector_chunk', '_normalize_scalar_chunk',
                 '_build_time_list', '_lerp', '_embedded_gripper_index', '_lerp_joints',
                 '_interpolate_waypoints', '_validate_interp_factor', 'parse_chunked_action',
                 '_validate_blend_steps', '_merged_chunk_waypoint', '_chunk_step_dt',
                 'blend_action_chunks', 'prepare_executed_chunk'}
        tree = ast.parse(reference.read_text())
        pure = ast.Module(body=[node for node in tree.body if isinstance(node, ast.FunctionDef)
                                and node.name in names], type_ignores=[])
        namespace = dict(Any=Any, Dict=Dict, List=List, Optional=Optional, Sequence=Sequence, Tuple=Tuple)
        exec(compile(pure, str(reference), 'exec'), namespace)
        actions = np.arange(70, dtype=float).reshape(5, 14) / 100
        start = np.linspace(-.1, .1, 14)
        expected = namespace['prepare_executed_chunk'](
            {'left_arm': actions[:, :7].tolist(), 'right_arm': actions[:, 7:].tolist()},
            default_dt=.1, left_arm_dim=7, right_arm_dim=7, interp_factor=5, blend_steps=20,
            previous_left=start[:7], previous_right=start[7:])
        actual = plan_joint_chunk(actions, start)
        np.testing.assert_allclose([p.time_from_start for p in actual.points], expected['time_list'], atol=1e-14)
        np.testing.assert_allclose([p.positions for p in actual.points],
                                   np.concatenate([expected['left_arm'], expected['right_arm']], axis=1), atol=1e-14)


if __name__ == '__main__':
    unittest.main()
