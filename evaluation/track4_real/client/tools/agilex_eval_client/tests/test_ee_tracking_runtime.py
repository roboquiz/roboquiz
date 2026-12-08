"""No ROS/hardware: ownership, passive capture and command-stop invariants."""
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tools.agilex_eval_client.ee_tracking_runtime import (
    PassiveFeedback, assert_managed_owner, execute_plan,
)


Q = [.1, .4, -.5, .1, .2, .1, .01]
IDENTITY = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]


class Clock:
    def __init__(self):
        self.t = 100.
        self.delay = 0.

    def __call__(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds + self.delay
        self.delay = 0.


class JointMessage:
    def __init__(self):
        self.header = SimpleNamespace(stamp=None, frame_id='')
        self.position = []
        self.name = []


def owner(package):
    return {'client': {'owned': True, 'running': True, 'pid': os.getpid()},
            'current': {'id': 'test-session', 'status': 'running', 'packagePath': str(package)},
            'motion': {'controller': {'holding': False, 'homing': False, 'available': True},
                       'inhibited': False, 'emergencyStopLatched': False, 'stopInProgress': False,
                       'beforeRollout': False, 'afterRollout': False}}


def plan():
    return {'startRightJoint7': Q[:],
            'waypoints': [{'rightXyzM': [.2, 0., .2], 'rightRotation': IDENTITY,
                           'ikXyzM': [.2, 0., .2], 'ikRotation': IDENTITY}],
            'commands': [{'time_from_start': .02 * (i + 1), 'rightJoint7': Q[:],
                          'rightXyzM': [.2, 0., .2], 'rightRotation': IDENTITY,
                          'waypointIndex': 0, 'completesWaypoint': i == 2,
                          'segment': 'hold'} for i in range(3)]}


class RuntimeTests(unittest.TestCase):
    def test_owner_identity_and_conflicting_hold_fail_closed(self):
        with tempfile.TemporaryDirectory() as package:
            good = owner(package)
            assert_managed_owner(good, os.getpid(), 'test-session', package)
            for key, bad in [('owned', False), ('running', False), ('pid', -1)]:
                state = copy.deepcopy(good); state['client'][key] = bad
                with self.subTest(key=key), self.assertRaises(RuntimeError):
                    assert_managed_owner(state, os.getpid(), 'test-session', package)
            for key, bad in [('id', 'other'), ('status', 'stopping'), ('packagePath', '/wrong')]:
                state = copy.deepcopy(good); state['current'][key] = bad
                with self.subTest(key=key), self.assertRaises(RuntimeError):
                    assert_managed_owner(state, os.getpid(), 'test-session', package)
            for key in ['holding', 'homing']:
                state = copy.deepcopy(good); state['motion']['controller'][key] = True
                with self.subTest(key=key), self.assertRaises(RuntimeError):
                    assert_managed_owner(state, os.getpid(), 'test-session', package)
            for key in ['inhibited', 'emergencyStopLatched', 'stopInProgress', 'beforeRollout', 'afterRollout']:
                state = copy.deepcopy(good); state['motion'][key] = True
                with self.subTest(key=key), self.assertRaises(RuntimeError):
                    assert_managed_owner(state, os.getpid(), 'test-session', package)

    def test_passive_capture_has_no_publishers_and_uses_exact_health_joints(self):
        clock = Clock()
        ros = SimpleNamespace(core=SimpleNamespace(is_initialized=lambda: False), init_node=Mock(),
                              Subscriber=Mock(side_effect=lambda *a, **k: Mock()), Publisher=Mock())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'feedback.jsonl'
            reader = PassiveFeedback(path, ros=ros,
                message_types={'joint': JointMessage, 'pose': object, 'health': object}, clock=clock, wall=clock)
            for side in ('left', 'right'):
                header = SimpleNamespace(stamp=SimpleNamespace(to_sec=clock), frame_id='native')
                pose = SimpleNamespace(header=header, pose=SimpleNamespace(
                    position=SimpleNamespace(x=.2, y=0., z=.2),
                    orientation=SimpleNamespace(x=0., y=0., z=0., w=1.)))
                joint = SimpleNamespace(header=header, position=[0.] * 7, name=[])
                health = {'schemaVersion': 1, 'observedAt': clock(), 'positionModeRecoveryRequired': False,
                          'faults': [], 'motorFaults': [], 'feedbackReady': True, 'allMotorFeedbackFresh': True,
                          'allMotorsEnabled': True, 'driverEnableFlag': True,
                          'joints': {'radians': Q[:6]}, 'gripper': {'metres': -.0002}}
                reader._receive('pose', side, pose)
                reader._receive('joint', side, joint)
                reader._receive('health', side, SimpleNamespace(data=json.dumps(health)))
            reader.wait_ready()
            snapshot = reader.snapshot()
            self.assertEqual(snapshot['joint14'][:6], Q[:6])
            self.assertEqual(snapshot['joint14'][6], 0.)
            self.assertEqual(snapshot['driverFeedback']['right']['gripperMetres'], -.0002)
            self.assertEqual(len(reader.poses['right']), 1)
            self.assertEqual(len(snapshot['eef20']), 20)
            ros.Publisher.assert_not_called()
            self.assertEqual(ros.Subscriber.call_count, 6)
            clock.t += .3
            with self.assertRaisesRegex(RuntimeError, 'stale'):
                reader.check_feedback()
            reader.close()
            self.assertEqual(len(path.read_text().splitlines()), 6)

    def runtime(self, package, clock, *, actual=None, after_publish=None):
        published = []
        publisher = Mock()
        publisher.get_num_connections.return_value = 1
        def send(message):
            published.append((clock(), list(message.position)))
            if after_publish:
                after_publish()
        publisher.publish.side_effect = send
        ros = SimpleNamespace(Publisher=Mock(return_value=publisher),
                              Time=SimpleNamespace(now=clock), is_shutdown=lambda: False)
        feedback = SimpleNamespace(rospy=ros, message_types={'joint': JointMessage},
            check_feedback=Mock(), snapshot=lambda: {'joint14': Q[:] + (actual or Q[:])})
        return feedback, publisher, published

    def test_unmanaged_execute_fails_before_publisher_creation(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            clock = Clock(); feedback, publisher, published = self.runtime(directory, clock)
            result = execute_plan(plan(), feedback, directory, clock=clock, wall=clock, sleep=clock.sleep)
            self.assertFalse(result['success'])
            self.assertEqual(result['publishedCommandCount'], 0)
            feedback.rospy.Publisher.assert_not_called()

    def test_late_invalid_command_and_fixed_gripper_reject_before_publish(self):
        for field, value in [('rightJoint7', Q[:6] + [.02]), ('time_from_start', .041)]:
            with self.subTest(field=field), tempfile.TemporaryDirectory() as directory:
                clock = Clock(); feedback, _, _ = self.runtime(directory, clock)
                doc = plan(); doc['commands'][-1][field] = value
                with patch.dict(os.environ, {'ROBOT_EVAL_SESSION_ID': 'test-session', 'ROBOT_EVAL_PACKAGE': directory}):
                    result = execute_plan(doc, feedback, directory, clock=clock, wall=clock, sleep=clock.sleep,
                                          status_reader=lambda: owner(directory))
                self.assertFalse(result['success'])
                feedback.rospy.Publisher.assert_not_called()

    def test_changed_start_rejects_before_publisher(self):
        with tempfile.TemporaryDirectory() as directory:
            clock = Clock(); actual = Q[:]; actual[0] += .021
            feedback, _, _ = self.runtime(directory, clock, actual=actual)
            with patch.dict(os.environ, {'ROBOT_EVAL_SESSION_ID': 'test-session', 'ROBOT_EVAL_PACKAGE': directory}):
                result = execute_plan(plan(), feedback, directory, clock=clock, wall=clock, sleep=clock.sleep,
                                      status_reader=lambda: owner(directory))
            self.assertIn('moved since', result['error'])
            feedback.rospy.Publisher.assert_not_called()

    def test_execution_only_right_and_late_scheduler_never_bursts(self):
        with tempfile.TemporaryDirectory() as directory:
            clock = Clock(); clock.delay = .13
            feedback, publisher, published = self.runtime(directory, clock)
            with patch.dict(os.environ, {'ROBOT_EVAL_SESSION_ID': 'test-session', 'ROBOT_EVAL_PACKAGE': directory}):
                result = execute_plan(plan(), feedback, directory, clock=clock, wall=clock, sleep=clock.sleep,
                                      status_reader=lambda: owner(directory))
            self.assertTrue(result['success'], result)
            self.assertEqual(result['publishedCommandCount'], 3)
            self.assertEqual(result['completedWaypointCount'], 1)
            self.assertEqual(feedback.rospy.Publisher.call_count, 1)
            self.assertEqual(feedback.rospy.Publisher.call_args.args[0], '/master/joint_right')
            self.assertTrue(all(b[0] - a[0] >= .02 - 1e-9 for a, b in zip(published, published[1:])))
            self.assertEqual(result['publishedArms'], ['right'])
            publisher.unregister.assert_called_once()

    def test_stop_file_prevents_next_command(self):
        with tempfile.TemporaryDirectory() as directory:
            clock = Clock()
            feedback, _, published = self.runtime(directory, clock,
                after_publish=lambda: (Path(directory) / 'STOP').touch())
            with patch.dict(os.environ, {'ROBOT_EVAL_SESSION_ID': 'test-session', 'ROBOT_EVAL_PACKAGE': directory}):
                result = execute_plan(plan(), feedback, directory, clock=clock, wall=clock, sleep=clock.sleep,
                                      status_reader=lambda: owner(directory))
            self.assertEqual(result['status'], 'stopped')
            self.assertEqual(len(published), 1)
            self.assertEqual(result['publishedCommandCount'], 1)


if __name__ == '__main__':
    unittest.main()
