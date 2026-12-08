import json
import tempfile
import threading
import time
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tools.agilex_eval_client.client import (
    DriverHealthError, DriverHealthInterlock, OpenWAMAgilexClient,
    RosActionPublisher, empty_publication,
)
from tools.agilex_eval_client import run


def healthy(now=None, **changes):
    return dict(schemaVersion=1, observedAt=time.time() if now is None else now,
                feedbackReady=True, allMotorFeedbackFresh=True, allMotorsEnabled=True,
                driverEnableFlag=True, positionModeRecoveryRequired=False,
                faults=[], motorFaults=[], **changes)


def make_publisher(health=None):
    publisher = RosActionPublisher.__new__(RosActionPublisher)
    publisher.health = health or DriverHealthInterlock()
    if health is None:
        for side in ('left', 'right'):
            publisher.health.update(side, healthy())
    publisher.publication = empty_publication()
    publisher._publish_period = 0.1
    publisher._last_published = None
    publisher._JointState = publisher._RosPosCmd = SimpleNamespace
    for name in ('_joint_left', '_joint_right', '_eef_left', '_eef_right'):
        setattr(publisher, name, Mock(get_num_connections=Mock(return_value=1)))
    return publisher


def make_client(publisher=None, action=None):
    client = OpenWAMAgilexClient.__new__(OpenWAMAgilexClient)
    client.publisher = publisher
    client.execute_actions = publisher is not None
    client.interface = None
    client.requested_interface = 'auto'
    client.last_action = None
    client.transport = Mock()
    client.transport.ping.return_value = {'type': 'pong', 'representation': 'joint'}
    client.transport.predict.return_value = {'action': [0.] * 14 if action is None else action}
    return client


class HealthInterlockTests(unittest.TestCase):
    def test_corrected_feedback_evidence_keeps_raw_and_error_reports_true_cause(self):
        health = DriverHealthInterlock(clock=lambda: 10., wall=lambda: 10.)
        for side in ('left', 'right'):
            value = healthy(10., gripper={'fresh': True, 'metres': -.0003,
                'controlMetres': 0., 'zeroCorrectionMetres': .0003}, joints={'fresh': True, 'radians': [0.] * 6},
                armStatus={'fresh': True})
            health.update(side, value)
        health.check()
        evidence = health.feedback_snapshot()
        self.assertEqual(evidence['right']['gripperMetres'], -.0003)
        self.assertEqual(evidence['right']['gripperControlMetres'], 0.)
        self.assertEqual(evidence['right']['gripperZeroCorrectionMetres'], .0003)
        evidence['right']['joints'][0] = 123.
        self.assertEqual(health.feedback_snapshot()['right']['joints'][0], 0.)
        value['feedbackReady'] = False
        value['gripper']['metres'] = -.0072
        health.update('right', value)
        with self.assertRaisesRegex(DriverHealthError, 'right Piper gripper feedback outside accepted range') as caught:
            health.check()
        self.assertNotIn('stale', str(caught.exception))

    def test_real_publisher_constructor_subscribes_to_both_health_topics(self):
        subscriptions = {}
        def subscribe(topic, _message_type, callback, **_kwargs):
            subscriptions[topic] = callback
            callback(SimpleNamespace(data=json.dumps(healthy())))
            return object()
        fake_ros = SimpleNamespace(Subscriber=subscribe, Publisher=Mock(
            side_effect=lambda *_args, **_kwargs: Mock(get_num_connections=Mock(return_value=1))))
        joint_msgs = SimpleNamespace(JointState=SimpleNamespace)
        piper_msgs = SimpleNamespace(PosCmd=SimpleNamespace)
        std_msgs = SimpleNamespace(String=SimpleNamespace)
        with patch.dict(sys.modules, {
            'rospy': fake_ros, 'sensor_msgs': SimpleNamespace(msg=joint_msgs), 'sensor_msgs.msg': joint_msgs,
            'piper_msgs': SimpleNamespace(msg=piper_msgs), 'piper_msgs.msg': piper_msgs,
            'std_msgs': SimpleNamespace(msg=std_msgs), 'std_msgs.msg': std_msgs,
        }):
            publisher = RosActionPublisher()
        self.assertEqual(set(subscriptions), {'/can_left/health_status', '/can_right/health_status'})
        publisher.check_health()
        value = healthy()
        value['faults'] = ['arm_status:4']
        subscriptions['/can_left/health_status'](SimpleNamespace(data=json.dumps(value)))
        with self.assertRaises(DriverHealthError):
            publisher.publish([0.] * 14, 'joint')
        publisher._joint_left.publish.assert_not_called()

    def test_missing_either_arm_fails_closed_without_publish(self):
        health = DriverHealthInterlock()
        health.update('left', healthy())
        publisher = make_publisher(health)
        with self.assertRaisesRegex(DriverHealthError, 'right.*not been received'):
            publisher.publish([0.] * 14, 'joint')
        publisher._joint_left.publish.assert_not_called()
        publisher._joint_right.publish.assert_not_called()

    def test_every_health_gate_blocks_both_interfaces(self):
        cases = [dict(faults=['arm_status:4']), dict(motorFaults=['motor_1:driver_error']),
                 dict(feedbackReady=False), dict(allMotorFeedbackFresh=False),
                 dict(allMotorsEnabled=False), dict(driverEnableFlag=False),
                 dict(positionModeRecoveryRequired=True), dict(schemaVersion=0)]
        eef = [0., 0., .2, 1., 0., 0., 0., 1., 0., .5] * 2
        for changes in cases:
            for mode, action in [('joint', [0.] * 14), ('eef', eef)]:
                with self.subTest(changes=changes, mode=mode):
                    publisher = make_publisher()
                    value = healthy()
                    value.update(changes)
                    publisher.health.update('left', value)
                    with self.assertRaises(DriverHealthError):
                        publisher.publish(action, mode)
                    for name in ('_joint_left', '_joint_right', '_eef_left', '_eef_right'):
                        getattr(publisher, name).publish.assert_not_called()

    def test_stale_delivery_and_old_source_time_are_rejected(self):
        now = [10.]
        health = DriverHealthInterlock(clock=lambda: now[0], wall=lambda: now[0])
        for side in ('left', 'right'):
            health.update(side, healthy(10.))
        health.check()
        now[0] += .51
        with self.assertRaisesRegex(DriverHealthError, 'stale'):
            health.check()
        for side in ('left', 'right'):
            health.update(side, healthy(now[0]))
        with self.assertRaises(DriverHealthError):
            health.check()  # A later good sample cannot resume this run.
        delayed = DriverHealthInterlock(clock=lambda: 10., wall=lambda: 10.)
        delayed.update('left', healthy(9.))
        with self.assertRaisesRegex(DriverHealthError, 'stale'):
            delayed.check()

    def test_malformed_health_is_latched_even_after_good_updates(self):
        publisher = make_publisher()
        publisher.health.update('right', '{bad json')
        publisher.health.update('right', healthy())
        with self.assertRaisesRegex(DriverHealthError, 'malformed'):
            publisher.publish([0.] * 14, 'joint')

    def test_fault_between_arm_publications_records_partial_publish(self):
        publisher = make_publisher()
        def fail_after_left(_message):
            value = healthy()
            value['faults'] = ['arm_status:4']
            publisher.health.update('left', value)
        publisher._joint_left.publish.side_effect = fail_after_left
        with self.assertRaises(DriverHealthError):
            publisher.publish([0.] * 14, 'joint')
        publisher._joint_right.publish.assert_not_called()
        self.assertTrue(publisher.publication['commandPublished'])
        self.assertFalse(publisher.publication['commandPairPublished'])
        self.assertEqual(publisher.publication['publishedArms'], ['left'])
        self.assertIsNone(publisher.publication['feedbackAcknowledged'])

    def test_fault_during_inference_exits_without_waiting_or_late_publish(self):
        publisher = make_publisher()
        client = make_client(publisher)
        client.interface = 'joint'
        started, release, finished = threading.Event(), threading.Event(), threading.Event()
        def inference(_payload):
            started.set()
            release.wait(2.)
            finished.set()
            return {'action': [0.] * 14}
        client.transport.predict.side_effect = inference
        def fault():
            started.wait(1.)
            value = healthy()
            value['faults'] = ['arm_status:4']
            publisher.health.update('left', value)
        fault_thread = threading.Thread(target=fault, daemon=True)
        fault_thread.start()
        before = time.monotonic()
        try:
            with self.assertRaisesRegex(DriverHealthError, 'arm_status:4'):
                client.predict({})
            self.assertLess(time.monotonic() - before, .5)
            self.assertFalse(finished.is_set())
        finally:
            release.set()
            fault_thread.join(1.)
            finished.wait(1.)
        publisher._joint_left.publish.assert_not_called()
        publisher._joint_right.publish.assert_not_called()

    def test_fault_after_rate_wait_prevents_publish(self):
        publisher = make_publisher()
        def fail_wait():
            value = healthy()
            value['driverEnableFlag'] = False
            publisher.health.update('right', value)
        publisher._wait_for_publish_slot = fail_wait
        with self.assertRaises(DriverHealthError):
            publisher.publish([0.] * 14, 'joint')
        publisher._joint_left.publish.assert_not_called()

    def test_dry_run_needs_no_health_or_publisher(self):
        client = make_client()
        self.assertEqual(client.open(), 'joint')
        self.assertEqual(len(client.predict({})['action']), 14)
        self.assertFalse(run._execution_record(None)['executed'])
        self.assertIsNone(run._execution_record(None)['feedbackAcknowledged'])

    def test_cli_stops_after_fault_and_trace_does_not_claim_hardware_ack(self):
        publisher = make_publisher()
        client = make_client(publisher)
        def fault_after_pair(_message):
            value = healthy()
            value['faults'] = ['arm_status:4']
            publisher.health.update('left', value)
        publisher._joint_right.publish.side_effect = fault_after_pair
        reader = SimpleNamespace(rospy=SimpleNamespace(init_node=Mock()),
                                 feedback_evidence=lambda: None,
                                 read=Mock(return_value=({'head': '', 'left_wrist': '', 'right_wrist': ''}, [0.] * 14)))
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(run, 'RosObservationReader', return_value=reader), \
                patch.object(run, 'RosActionPublisher', return_value=publisher), \
                patch.object(run, 'OpenWAMAgilexClient', return_value=client), \
                patch.object(run, '_trace_path', return_value=Path(folder) / 'trace.jsonl'):
            result = run.main(['--uri', 'ws://unused', '--instruction', 'Fold the towel in half twice.',
                               '--execute-actions', '--execution-horizon', '100'])
            rows = [json.loads(line) for line in (Path(folder) / 'trace.jsonl').read_text().splitlines()]
        self.assertEqual(result, 2)
        self.assertEqual(client.transport.predict.call_count, 1)
        self.assertEqual(publisher._joint_left.publish.call_count, 1)
        self.assertEqual(publisher._joint_right.publish.call_count, 1)
        self.assertTrue(rows[0]['commandPublished'])
        self.assertTrue(rows[0]['executed'])
        self.assertIsNone(rows[0]['feedbackAcknowledged'])
        self.assertIn('not acknowledged', rows[0]['executedMeaning'])
        self.assertEqual(rows[-1]['event'], 'client_stopped')
        self.assertFalse(rows[-1]['commandPublished'])
        self.assertFalse(rows[-1]['executed'])

    def test_startup_health_failure_writes_failure_trace_without_opening_policy(self):
        reader = SimpleNamespace(rospy=SimpleNamespace(init_node=Mock()))
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(run, 'RosObservationReader', return_value=reader), \
                patch.object(run, 'RosActionPublisher', side_effect=DriverHealthError('left gate disabled')), \
                patch.object(run, 'OpenWAMAgilexClient') as policy, \
                patch.object(run, '_trace_path', return_value=Path(folder) / 'trace.jsonl'):
            result = run.main(['--uri', 'ws://unused', '--instruction', 'Fold the towel.', '--execute-actions'])
            row = json.loads((Path(folder) / 'trace.jsonl').read_text())
        self.assertEqual(result, 2)
        policy.assert_not_called()
        self.assertEqual(row['reason'], 'driver_health_interlock')
        self.assertFalse(row['executed'])
        self.assertFalse(row['commandPublished'])
        self.assertIsNone(row['feedbackAcknowledged'])


if __name__ == '__main__':
    unittest.main()
