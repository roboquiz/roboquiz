"""Offline invariants for the right-arm diagnostic planner and CLI.

The tiny Cartesian solver below is deliberately not Piper kinematics. It lets
these tests isolate timing, ownership of targets and fail-before-execution
semantics without any ROS import, CAN traffic or real hardware.
"""
import copy
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from tools.agilex_eval_client import ee_tracking_test as subject


ORIGIN = np.array([.15, .02, .25])
BASE_JOINTS = np.array([0., .6, -.6, 0., 0., 0.])
NOW = 1000.


def snapshot():
    left = np.r_[BASE_JOINTS, .012]
    right = np.r_[BASE_JOINTS, .027]
    identity_columns = [1., 0., 0., 0., 1., 0.]
    return {'joint14': np.r_[left, right].tolist(),
            'eef20': ORIGIN.tolist() + identity_columns + [.012 / .08] +
                     ORIGIN.tolist() + identity_columns + [.027 / .08],
            'capturedAt': NOW, 'poseStamps': {'left': NOW, 'right': NOW}}


class CartesianSolver:
    """Exact and bounded for the compact test path: 0.1 metres per radian."""

    def __init__(self, *args, **kwargs):
        self.calls = 0

    def forward(self, q):
        return ORIGIN + .1 * (np.asarray(q[:3]) - BASE_JOINTS[:3]), np.eye(3)

    def solve(self, xyz, rotation, seed):
        self.calls += 1
        q = BASE_JOINTS.copy()
        q[:3] += (np.asarray(xyz) - ORIGIN) / .1
        return SimpleNamespace(joints=q)


SHORT_OPTIONS = dict(center_offset=(.01, 0., .01), amplitude_m=.005,
                     speeds_m_s=(.05,), approach_s=4., dwell_s=.5)


class EETrackingPlannerTests(unittest.TestCase):
    def test_same_axis_geometry_at_three_speeds_with_holds_and_exact_return(self):
        speeds = (.02, .05, .1)
        offset = np.array([.01, 0., .01])
        rows = subject.generate_reference(ORIGIN, center_offset=offset,
                                          amplitude_m=.02, speeds_m_s=speeds)
        np.testing.assert_array_equal(rows[0]['rightXyzM'], ORIGIN)
        np.testing.assert_array_equal(rows[-1]['rightXyzM'], ORIGIN)
        np.testing.assert_allclose(np.diff([0.] + [r['timeSec'] for r in rows]), .1, atol=1e-12)
        self.assertEqual([r['index'] for r in rows], list(range(len(rows))))
        for speed in speeds:
            for axis, name in enumerate('xyz'):
                for leg, displacement in enumerate((.02, 0., -.02, 0.)):
                    matching = [r for r in rows if r.get('axis') == name and
                                r.get('requestedPeakSpeedMsec') == speed and r.get('leg') == leg]
                    move = [r for r in matching if r['phase'] == 'move']
                    hold = [r for r in matching if r['phase'] == 'hold']
                    expected = ORIGIN + offset; expected[axis] += displacement
                    self.assertGreaterEqual(len(move), 4)
                    self.assertEqual(len(hold), 6)
                    np.testing.assert_allclose(move[-1]['rightXyzM'], expected, atol=1e-12)
                    np.testing.assert_allclose([r['rightXyzM'] for r in hold],
                                               np.repeat(expected[None], 6, axis=0), atol=1e-12)

    def test_quintic_reference_sampled_speed_respects_requested_peak(self):
        rows = subject.generate_reference(ORIGIN, center_offset=(0., 0., 0.))
        previous = ORIGIN
        for row in rows:
            xyz = np.asarray(row['rightXyzM'])
            if row.get('requestedPeakSpeedMsec') is not None:
                speed = np.linalg.norm(xyz - previous) / .1
                self.assertLessEqual(speed, row['requestedPeakSpeedMsec'] + 1e-12)
            previous = xyz

    def test_reference_rejects_invalid_geometry_and_timing(self):
        cases = [{'amplitude_m': 0.}, {'amplitude_m': .04}, {'amplitude_m': float('nan')},
                 {'center_offset': (.2, 0., 0.)}, {'center_offset': (float('nan'), 0., 0.)},
                 {'speeds_m_s': ()}, {'speeds_m_s': (.2,)}, {'speeds_m_s': (.02, float('nan'))},
                 {'dt': .02}, {'approach_s': 3.}, {'approach_s': float('inf')}, {'dwell_s': .1}]
        for options in cases:
            with self.subTest(options=options), self.assertRaises(ValueError):
                subject.generate_reference(ORIGIN, **options)

    def test_full_plan_preserves_left_and_grippers_and_50hz_endpoints(self):
        initial = snapshot(); original = copy.deepcopy(initial)
        with mock.patch.object(subject, 'PiperIK', CartesianSolver), \
                mock.patch.object(subject, 'plan_joint_chunk', wraps=subject.plan_joint_chunk) as interpolation:
            plan = subject.build_plan(initial, **SHORT_OPTIONS)
        all_targets = np.asarray(interpolation.call_args.args[0])
        np.testing.assert_array_equal(all_targets[:, :7],
                                      np.repeat(np.asarray(initial['joint14'][:7])[None], len(all_targets), axis=0))
        np.testing.assert_array_equal(all_targets[:, 13], np.repeat(initial['joint14'][13], len(all_targets)))
        commands = plan['commands']
        np.testing.assert_allclose(np.diff([0.] + [c['time_from_start'] for c in commands]), .02, atol=1e-12)
        endpoints = [c for c in commands if c['completesWaypoint']]
        self.assertEqual(len(endpoints), len(plan['waypoints']))
        self.assertEqual([c['waypointIndex'] for c in endpoints], list(range(len(endpoints))))
        np.testing.assert_allclose([c['rightJoint7'] for c in endpoints], all_targets[:, 7:], atol=1e-15)
        self.assertTrue(all(c['rightJoint7'][-1] == initial['joint14'][-1] for c in commands))
        np.testing.assert_array_equal(commands[-1]['rightJoint7'], initial['joint14'][7:])
        self.assertEqual(initial, original)
        self.assertFalse(plan['summary']['hardwareExecutionValidated'])
        self.assertFalse(plan['summary']['physicalBoundsRelaxed'])

    def test_late_ik_failure_never_returns_partial_command_plan(self):
        class FailingSolver(CartesianSolver):
            def solve(self, *args):
                if self.calls == 35:
                    raise ValueError('deliberate later waypoint failure')
                return super().solve(*args)
        with mock.patch.object(subject, 'PiperIK', FailingSolver), \
                mock.patch.object(subject, 'plan_joint_chunk') as interpolation:
            with self.assertRaisesRegex(ValueError, 'later waypoint failure'):
                subject.build_plan(snapshot(), **SHORT_OPTIONS)
            interpolation.assert_not_called()

    def test_joint_speed_budget_rejects_whole_plan(self):
        with mock.patch.object(subject, 'PiperIK', CartesianSolver):
            with self.assertRaisesRegex(ValueError, 'joint speed.*exceeds diagnostic budget'):
                subject.build_plan(snapshot(), max_joint_speed_rad_s=.001, **SHORT_OPTIONS)

    def test_start_check_rejects_same_pose_if_its_timestamp_is_stale(self):
        old = snapshot(); plan = {'initialSnapshot': old}
        with self.assertRaisesRegex(ValueError, 'stale|fresh|age|timestamp'):
            subject.validate_start(plan, old, now=NOW + 1.)
        fresh = snapshot()
        subject.validate_start(plan, fresh, now=NOW)
        fresh['poseStamps']['right'] = NOW - 1.
        with self.assertRaisesRegex(ValueError, 'stale|fresh|age|timestamp'):
            subject.validate_start(plan, fresh, now=NOW)

    def test_start_check_rejects_moved_arm_and_changed_gripper(self):
        initial = snapshot(); plan = {'initialSnapshot': initial}
        for kind in ('joint', 'eef', 'gripper'):
            current = copy.deepcopy(initial)
            if kind == 'joint': current['joint14'][7] += .03
            elif kind == 'eef': current['eef20'][10] += .003
            else: current['joint14'][13] += .002
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                subject.validate_start(plan, current, now=NOW)

    def test_default_cli_offline_dry_run_never_constructs_or_calls_runtime(self):
        fake_runtime = SimpleNamespace(PassiveFeedback=mock.Mock(), execute_plan=mock.Mock())
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); source = root / 'snapshot.json'; out = root / 'dry_run'
            source.write_text(json.dumps(snapshot()))
            with mock.patch.dict('sys.modules', {'tools.agilex_eval_client.ee_tracking_runtime': fake_runtime}), \
                    mock.patch.object(subject, 'PiperIK', CartesianSolver):
                rc = subject.main(['--snapshot-file', str(source), '--output-dir', str(out),
                                   '--center-offset-m', '.01', '0', '.01', '--amplitude-m', '.005',
                                   '--speeds-mm-s', '50'])
            self.assertEqual(rc, 0)
            result = json.loads((out / 'ee_tracking_result.json').read_text())
            self.assertEqual(result['status'], 'dry_run_ready')
            self.assertEqual(result['hardwareCommandsPublished'], 0)
            self.assertIsNone(result['measuredTrackingMetrics'])
            fake_runtime.PassiveFeedback.assert_not_called()
            fake_runtime.execute_plan.assert_not_called()
            self.assertTrue((out / 'ee_tracking_plan.json').exists())

    def test_execute_with_offline_snapshot_is_rejected_before_any_runtime(self):
        fake_runtime = SimpleNamespace(PassiveFeedback=mock.Mock(), execute_plan=mock.Mock())
        with mock.patch.dict('sys.modules', {'tools.agilex_eval_client.ee_tracking_runtime': fake_runtime}):
            with self.assertRaises(SystemExit) as result:
                subject.main(['--output-dir', '/tmp/unused-ee-test', '--execute-actions',
                              '--snapshot-file', 'offline.json', '--plan-file', 'plan.json'])
        self.assertEqual(result.exception.code, 2)
        fake_runtime.PassiveFeedback.assert_not_called()
        fake_runtime.execute_plan.assert_not_called()

    def test_report_separates_reference_ik_and_command_from_native_feedback(self):
        rotation = np.eye(3).tolist()
        row = dict(segment='x_move', rightXyzM=[0., 0., 0.], rightRotation=rotation,
                   ikXyzM=[.001, 0., 0.], ikRotation=rotation)
        command = dict(row, ts=10., waypointIndex=0, completesWaypoint=True,
                       rightXyzM=[.002, 0., 0.])
        feedback = SimpleNamespace(poses={'right': [
            dict(ts=10., xyz=[.003, 0., 0.], rotation=rotation)]})
        report = subject.compute_results({'waypoints': [row]}, [command], feedback)
        for kind, expected in [('original_model_target', 3.), ('ik_target', 2.), ('command_fk', 1.)]:
            self.assertAlmostEqual(report['comparisons'][kind]['overall']['position_mm']['mean'], expected)

    def test_cli_preserves_failed_executor_outcome_and_reports_zero_motion(self):
        initial = snapshot()
        plan = {'initialSnapshot': initial, 'options': {}, 'commands': [], 'waypoints': [], 'summary': {}}
        feedback = SimpleNamespace(wait_ready=mock.Mock(), check_feedback=mock.Mock(),
                                   snapshot=lambda: initial, close=mock.Mock(), poses={'right': []})
        runtime = SimpleNamespace(PassiveFeedback=mock.Mock(return_value=feedback),
            execute_plan=mock.Mock(return_value={'status': 'failed', 'success': False,
                                                'publishedCommands': [], 'error': 'ownership refused'}))
        startup = mock.Mock()
        startup.attach_mock(runtime.PassiveFeedback, 'subscribe')
        planner = mock.Mock(return_value=plan)
        startup.attach_mock(planner, 'rebuild')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); source = root/'plan.json'; source.write_text(json.dumps(plan))
            with mock.patch.dict('sys.modules', {'tools.agilex_eval_client.ee_tracking_runtime': runtime}), \
                    mock.patch.object(subject, 'build_plan', planner), \
                    mock.patch.object(subject.time, 'time', return_value=NOW), \
                    mock.patch.object(subject.time, 'monotonic', side_effect=[0., 1.]):
                rc = subject.main(['--output-dir', str(root/'run'), '--execute-actions',
                                   '--plan-file', str(source), '--capture-seconds', '.5'])
            self.assertEqual(rc, 1)
            result = json.loads((root/'run'/'ee_tracking_result.json').read_text())
            self.assertEqual(result['status'], 'failed')
            self.assertEqual(result['hardwareCommandsPublished'], 0)
            self.assertEqual(result['error'], 'ownership refused')
            self.assertEqual(startup.mock_calls[0], mock.call.rebuild(initial))
            self.assertEqual(startup.mock_calls[1][0], 'subscribe')


if __name__ == '__main__':
    unittest.main()
