"""TCPROS readiness and cleanup contracts; no ROS process or motion is used."""
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tools.agilex_eval_client.client import (
    ActionContractError, DriverHealthError, RosActionPublisher, empty_publication,
)


def publisher():
    value = RosActionPublisher.__new__(RosActionPublisher)
    value.health = Mock()
    value.publication = empty_publication()
    value._closed = False
    value._last_published = None
    value._publish_period = .02
    value._JointState = value._RosPosCmd = SimpleNamespace
    for attr, topic in [('_joint_left', '/master/joint_left'),
                        ('_joint_right', '/master/joint_right'),
                        ('_eef_left', '/puppet/pos_cmd_left'),
                        ('_eef_right', '/puppet/pos_cmd_right')]:
        handle = Mock()
        handle.name = topic
        handle.get_num_connections.return_value = 1
        setattr(value, attr, handle)
    value._health_subscribers = [Mock(), Mock()]
    return value


class Clock:
    def __init__(self): self.now = 10.
    def monotonic(self): return self.now
    def sleep(self, seconds): self.now += seconds


class CommandConnectionTests(unittest.TestCase):
    def test_delayed_joint_readiness_checks_both_arms_without_waiting_for_unused_eef(self):
        p, clock = publisher(), Clock()
        p._joint_left.get_num_connections.side_effect = lambda: int(clock.now >= 10.10)
        p._joint_right.get_num_connections.side_effect = lambda: int(clock.now >= 10.15)
        p._eef_left.get_num_connections.side_effect = AssertionError('unused EEF interface')
        p._eef_right.get_num_connections.side_effect = AssertionError('unused EEF interface')
        with patch('tools.agilex_eval_client.client.time.monotonic', clock.monotonic), \
                patch('tools.agilex_eval_client.client.time.sleep', clock.sleep):
            result = p.wait_for_connections('joint')
        self.assertEqual(result['topics'], ['/master/joint_left', '/master/joint_right'])
        self.assertEqual(result['counts'], {'/master/joint_left': 1, '/master/joint_right': 1})
        self.assertGreaterEqual(result['waitedSec'], .15)
        self.assertGreater(p.health.check.call_count, 1)
        for name in ('_joint_left', '_joint_right', '_eef_left', '_eef_right'):
            getattr(p, name).publish.assert_not_called()

    def test_eef_wait_ignores_unused_joint_connections(self):
        p = publisher()
        p._joint_left.get_num_connections.side_effect = AssertionError('unused joint interface')
        result = p.wait_for_connections('eef')
        self.assertEqual(result['counts'], {'/puppet/pos_cmd_left': 1, '/puppet/pos_cmd_right': 1})

    def test_timeout_diagnoses_transport_without_claiming_a_driver_mode(self):
        p, clock = publisher(), Clock()
        p._joint_right.get_num_connections.return_value = 0
        with patch('tools.agilex_eval_client.client.time.monotonic', clock.monotonic), \
                patch('tools.agilex_eval_client.client.time.sleep', clock.sleep):
            with self.assertRaisesRegex(RuntimeError, 'TCPROS.*joint_right') as caught:
                p.wait_for_connections('joint', timeout=.1)
        self.assertNotIn('mode=1', str(caught.exception))
        p._joint_left.publish.assert_not_called()
        p._joint_right.publish.assert_not_called()

    def test_first_publication_still_rejects_lost_connection_after_initial_readiness(self):
        p, clock = publisher(), Clock()
        p.wait_for_connections('joint')
        p._joint_right.get_num_connections.return_value = 0
        with patch('tools.agilex_eval_client.client.time.monotonic', clock.monotonic), \
                patch('tools.agilex_eval_client.client.time.sleep', clock.sleep):
            with self.assertRaisesRegex(RuntimeError, 'within 2s'):
                p.publish([0.] * 14, 'joint')
        p._joint_left.publish.assert_not_called()
        p._joint_right.publish.assert_not_called()

    def test_driver_fault_during_wait_stops_immediately_without_publication(self):
        p, clock = publisher(), Clock()
        p._joint_right.get_num_connections.return_value = 0
        p.health.check.side_effect = [None, DriverHealthError('right motor fault')]
        with patch('tools.agilex_eval_client.client.time.monotonic', clock.monotonic), \
                patch('tools.agilex_eval_client.client.time.sleep', clock.sleep):
            with self.assertRaisesRegex(DriverHealthError, 'right motor fault'):
                p.wait_for_connections('joint')
        self.assertLess(clock.now - 10, .1)
        p._joint_left.publish.assert_not_called()
        p._joint_right.publish.assert_not_called()

    def test_close_releases_every_handle_once_even_when_one_cleanup_fails(self):
        p = publisher()
        handles = [p._joint_left, p._joint_right, p._eef_left, p._eef_right, *p._health_subscribers]
        p._joint_left.unregister.side_effect = RuntimeError('cleanup transport failure')
        p.close(); p.close()
        for handle in handles: handle.unregister.assert_called_once()
        with self.assertRaisesRegex(RuntimeError, 'publisher is closed'):
            p.publish([0.] * 14, 'joint')
        p._joint_left.publish.assert_not_called()

    def test_constructor_failure_releases_already_created_handles(self):
        handles = [Mock(), Mock(), Mock(), Mock()]
        ros = SimpleNamespace(Subscriber=Mock(side_effect=handles[:2]),
                              Publisher=Mock(side_effect=[handles[2], handles[3], RuntimeError('constructor failed')]))
        joint, piper, std = (SimpleNamespace(JointState=SimpleNamespace),
                             SimpleNamespace(PosCmd=SimpleNamespace), SimpleNamespace(String=SimpleNamespace))
        with patch.dict(sys.modules, {'rospy': ros, 'sensor_msgs.msg': joint,
                                     'piper_msgs.msg': piper, 'std_msgs.msg': std}):
            with self.assertRaisesRegex(RuntimeError, 'constructor failed'):
                RosActionPublisher()
        for handle in handles:handle.unregister.assert_called_once()

    def test_constructor_health_failure_releases_all_handles(self):
        handles = [Mock() for _ in range(6)]
        ros = SimpleNamespace(Subscriber=Mock(side_effect=handles[:2]), Publisher=Mock(side_effect=handles[2:]))
        joint, piper, std = (SimpleNamespace(JointState=SimpleNamespace),
                             SimpleNamespace(PosCmd=SimpleNamespace), SimpleNamespace(String=SimpleNamespace))
        health = Mock(); health.wait_ready.side_effect = DriverHealthError('unready driver')
        with patch.dict(sys.modules, {'rospy': ros, 'sensor_msgs.msg': joint,
                                     'piper_msgs.msg': piper, 'std_msgs.msg': std}), \
                patch('tools.agilex_eval_client.client.DriverHealthInterlock', return_value=health):
            with self.assertRaisesRegex(DriverHealthError, 'unready driver'):
                RosActionPublisher()
        for handle in handles:handle.unregister.assert_called_once()

    def test_invalid_mode_and_timeout_never_publish(self):
        p = publisher()
        with self.assertRaises(ActionContractError): p.wait_for_connections('auto')
        for timeout in [0, -1, float('nan'), float('inf'), True]:
            with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                p.wait_for_connections('joint', timeout=timeout)
        p._joint_left.publish.assert_not_called()


if __name__ == '__main__':
    unittest.main()
