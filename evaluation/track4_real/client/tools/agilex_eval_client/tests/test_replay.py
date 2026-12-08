"""Dataset replay regression tests: no ROS or physical commands."""
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from tools.agilex_eval_client.client import DriverHealthError
from tools.agilex_eval_client.eef_joint_bridge import EefJointBridgeError, PiperEefJointBridge
from tools.agilex_eval_client.eef_trajectory import rot6d_to_matrix
from tools.agilex_eval_client.replay import (
    build_replay_plan, execute_plan, fk_eef20, main, pose_to_rot6d,
    recorded_eef20, run_replay,
)
from tools.agilex_eval_client.tests.test_chunk_playback import FakeClock, FakePublisher


def joints(first=0., grip=.01):
    return [first, .2, -.2, 0., .1, 0., grip] * 2


def document():
    return {'episode': 49, 'source': 'offline-fixture', 'rows': [
        {'frame': frame, 'timeSec': stamp, 'joint14': joints(frame * .02, .01 + frame * .01),
         'leftPoseXyzXyzw': [.05, 0., .2, 0., 0., 0., 1.],
         'rightPoseXyzXyzw': [.05, 0., .2, 0., 0., 0., 1.]}
        for frame, stamp in enumerate([2., 2.1, 2.35])
    ]}


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.document = document()
        self.start = joints(-.02, .005)
        self.clock = FakeClock()
        self.publisher = FakePublisher(self.clock)
        self.trace, self.commands = io.StringIO(), io.StringIO()

    def plan(self, **options):
        return build_replay_plan(self.document, end_frame=2, measured_joints=self.start,
                                 time_scale=2., control_frequency=20., initial_transition_seconds=.1,
                                 **options)

    def test_nonuniform_timestamps_and_gripper_zero_order_hold(self):
        plan = self.plan()
        endpoints = [p for p in plan.points if p.completes_source_frame]
        np.testing.assert_allclose([p.time_from_start for p in endpoints], [.1, .3, .8])
        for point in plan.points:
            expected = self.document['rows'][point.source_index]['joint14'][6]
            if not point.completes_source_frame:
                expected = self.start[6] if point.source_index == 0 else self.document['rows'][point.source_index - 1]['joint14'][6]
            self.assertEqual(point.positions[6], expected)
            self.assertEqual(point.positions[13], expected)
        self.assertEqual(plan.points[-1].positions, tuple(self.document['rows'][-1]['joint14']))

    def test_xyzw_rot6d_columns_and_gripper_units(self):
        pose = [1., 2., 3., 0., 0., np.sqrt(.5), np.sqrt(.5)]
        converted = pose_to_rot6d(pose)
        np.testing.assert_allclose(converted[:3], [1., 2., 3.])
        np.testing.assert_allclose(rot6d_to_matrix(converted[3:]), [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]], atol=1e-12)
        self.assertAlmostEqual(recorded_eef20(self.document['rows'][0])[9], .01 / .08)
        with self.assertRaisesRegex(ValueError, 'zero quaternion'):
            pose_to_rot6d([0.] * 7)

    def test_late_invalid_waypoint_rejects_before_publication(self):
        for bad in (float('nan'), 4.):
            with self.subTest(bad=bad):
                self.document['rows'][-1]['joint14'][0] = bad
                with self.assertRaises(ValueError):
                    self.plan()
                self.assertEqual(self.publisher.arm_commands, [])

    def test_duplicate_timestamp_is_not_silently_resampled(self):
        self.document['rows'][-1]['timeSec'] = self.document['rows'][-2]['timeSec']
        with self.assertRaisesRegex(ValueError, 'strictly increasing'):
            self.plan()

    def test_delayed_scheduler_never_bursts_to_catch_up(self):
        plan = self.plan()
        self.clock.oversleep_once = .4
        execute_plan(plan, self.publisher, self.trace, self.commands,
                     clock=self.clock, wall=self.clock, sleep=self.clock.sleep)
        stamps = [stamp for stamp, _ in self.publisher.pairs]
        self.assertTrue(all(np.diff(stamps) >= .05 - 1e-9))
        self.assertGreater(stamps[-1], plan.points[-1].time_from_start + .35)
        self.assertEqual(len(self.trace.getvalue().splitlines()), 3)

    def test_health_failure_between_arm_publications_stops_immediately(self):
        self.publisher.after_left = lambda: setattr(self.publisher.health, 'failure', 'injected right arm fault')
        with self.assertRaises(DriverHealthError):
            execute_plan(self.plan(), self.publisher, self.trace, self.commands,
                         clock=self.clock, wall=self.clock, sleep=self.clock.sleep)
        self.assertEqual(len(self.publisher.arm_commands), 1)
        stopped = json.loads(self.trace.getvalue().splitlines()[-1])
        self.assertEqual(stopped['reason'], 'driver_health_interlock')
        self.assertFalse(stopped['commandPairPublished'])

    def test_failed_ik_saves_failure_and_never_publishes(self):
        bridge = Mock()
        bridge.prepare.side_effect = EefJointBridgeError('last target unreachable', diagnostics={'failedModelStep': 2})
        reader = SimpleNamespace(read_joint_state=lambda: self.start,
                                 _eef_state=lambda: recorded_eef20(self.document['rows'][0]).tolist())
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'source.json'
            source.write_text(json.dumps(self.document))
            with self.assertRaisesRegex(EefJointBridgeError, 'last target unreachable'):
                run_replay(self.document, trajectory_path=source, output_dir=directory,
                           reader=reader, publisher=self.publisher, source='recorded-eef', bridge=bridge,
                           end_frame=2, clock=self.clock, wall=self.clock, sleep=self.clock.sleep)
            self.assertFalse((Path(directory) / 'replay_plan.json').exists())
            result = json.loads((Path(directory) / 'replay_result.json').read_text())
            self.assertEqual(result['bridgeDiagnostics']['failedModelStep'], 2)
            self.assertFalse(result['policyInferenceUsed'])
        self.assertEqual(self.publisher.arm_commands, [])

    def test_fk_eef_bridge_roundtrip_and_observed_frame_check(self):
        bridge = PiperEefJointBridge()
        observed = fk_eef20(self.start, bridge.solver)
        plan = self.plan(source='fk-eef', observed_eef=observed, bridge=bridge)
        self.assertLess(plan.diagnostics['maxDeviationFromRecordedJointRad'], .01)
        observed[0] += .1
        with self.assertRaisesRegex(EefJointBridgeError, 'measured EEF does not match'):
            self.plan(source='fk-eef', observed_eef=observed, bridge=bridge)

    def test_plan_saved_before_first_command_and_endpoint_feedback_recorded(self):
        reader = SimpleNamespace(read_joint_state=lambda: self.start,
                                 _eef_state=lambda: recorded_eef20(self.document['rows'][0]).tolist())
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'source.json'
            source.write_text(json.dumps(self.document))
            self.publisher.after_left = lambda: self.assertTrue((Path(directory) / 'replay_plan.json').exists())
            result = run_replay(self.document, trajectory_path=source, output_dir=directory,
                                reader=reader, publisher=self.publisher, end_frame=2,
                                initial_transition_seconds=.1, control_frequency=20., time_scale=2.,
                                clock=self.clock, wall=self.clock, sleep=self.clock.sleep)
            self.assertEqual(result['status'], 'completed')
            self.assertGreater(result['endpointFeedback']['maxJointErrorFromLastCommandRad'], 0.)
            self.assertFalse(result['hardwareArrivalVerified'])
            self.assertGreaterEqual(self.clock(), 1.3 - 1e-9)
            saved = json.loads((Path(directory) / 'replay_plan.json').read_text())
            self.assertEqual(saved['sourceMetadata']['episode'], 49)
            self.assertEqual(len(saved['trajectoryFileSha256']), 64)

    def test_default_dry_run_never_constructs_a_publisher(self):
        reader = SimpleNamespace(read_joint_state=lambda: self.start,
                                 _eef_state=lambda: recorded_eef20(self.document['rows'][0]).tolist(),
                                 rospy=SimpleNamespace(init_node=Mock()))
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'source.json'
            source.write_text(json.dumps(self.document))
            with patch('tools.agilex_eval_client.run.RosObservationReader', return_value=reader), \
                 patch('tools.agilex_eval_client.client.RosActionPublisher') as publisher, \
                 patch('tools.agilex_eval_client.replay.signal.signal'):
                self.assertEqual(main(['--trajectory-file', str(source), '--end-frame', '2', '--output-dir', directory]), 0)
                publisher.assert_not_called()
            result = json.loads((Path(directory) / 'replay_result.json').read_text())
            self.assertEqual(result['status'], 'dry_run_planned')
            self.assertEqual(result['publishedCommandPairs'], 0)


if __name__ == '__main__':
    unittest.main()
