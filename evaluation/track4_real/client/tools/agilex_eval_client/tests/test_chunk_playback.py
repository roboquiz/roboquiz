"""Offline integration tests for chunk playback; no ROS or hardware imports."""
import copy
import io
import json
import threading
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from tools.agilex_eval_client.chunk_playback import execute_chunked_rollout
from tools.agilex_eval_client.client import (
    ActionContractError, DriverHealthError, DriverHealthInterlock, OpenWAMAgilexClient,
    RosActionPublisher, empty_publication,
)


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.sleep_calls = 0
        self.oversleep_once = 0.0

    def __call__(self):
        return self.now

    def sleep(self, duration):
        self.sleep_calls += 1
        self.now += duration + self.oversleep_once
        self.oversleep_once = 0.0


def vector(joint=0.0, grip=.03):
    return ([joint] * 6 + [grip]) * 2


def chunk(start=.2, grip=.04, length=50):
    return [vector(start + index * .001, grip) for index in range(length)]


def metadata():
    return {'type': 'pong', 'representation': 'joint', 'action_dim': 14,
            'action_chunk_protocol': 'joint14_chunk_v1', 'action_dt': .1,
            'action_space': 'absolute',
            'action_units': {'joints': 'radians', 'gripper': 'metres'},
            'clipLower': ([-3.] * 6 + [0.]) * 2,
            'clipUpper': ([3.] * 6 + [.08]) * 2}


def response(actions, index=1):
    return {**metadata(), 'type': 'action_chunk', 'actions': copy.deepcopy(actions),
            'chunkLength': len(actions), 'inferenceIndex': index,
            'episodeId': 1, 'chunkIndex': 0, 'chunkRemaining': 0,
            'inferenceMetadata': {'inputPrompt': 'Fold the towel.'}}


def rows(stream):
    return [json.loads(line) for line in stream.getvalue().splitlines()]


class FakeHealth:
    def __init__(self):
        self.failure = None
        self.before_check = None
        self.check_count = 0

    def check(self):
        self.check_count += 1
        if self.before_check:
            self.before_check()
        if self.failure:
            raise DriverHealthError(self.failure)

    def feedback_snapshot(self):
        return {'left': {'joints': [0.] * 6}, 'right': {'joints': [0.] * 6}}

    def run_checked(self, function):
        self.check()
        value = function()
        self.check()
        return value


class FakePublisher(RosActionPublisher):
    """Run the real per-arm publishing gates against in-memory ROS stand-ins."""
    def __init__(self, clock, health=None):
        self.clock = clock
        self.health = health or FakeHealth()
        self.publication = empty_publication()
        self._publish_period = .1
        self._last_published = None
        self._JointState = SimpleNamespace
        self.arm_commands = []
        self.pairs = []
        self.after_left = None
        self._joint_left = Mock(get_num_connections=Mock(return_value=1))
        self._joint_right = Mock(get_num_connections=Mock(return_value=1))
        self._joint_left.publish.side_effect = self._left
        self._joint_right.publish.side_effect = self._right
        # Playback's fake-clock scheduler owns the timing in these tests.
        self._wait_for_publish_slot = self.check_health

    def _left(self, message):
        self.arm_commands.append(('left', self.clock(), list(message.position)))
        if self.after_left:
            self.after_left()

    def _right(self, message):
        self.arm_commands.append(('right', self.clock(), list(message.position)))
        left = self.arm_commands[-2][2]
        self.pairs.append((self.clock(), left + list(message.position)))


class FakeReader:
    def __init__(self, states=None):
        self.calls = []
        self.states = states or [vector()]

    def read(self, mode):
        index = len(self.calls)
        self.calls.append(mode)
        return ({'head': 'head', 'left_wrist': 'left', 'right_wrist': 'right'},
                copy.deepcopy(self.states[min(index, len(self.states) - 1)]))


class FakeClient:
    def __init__(self, chunks, clock):
        self.server_metadata = metadata()
        self.server_url = 'ws://offline.invalid'
        self.last_action = self.last_response = None
        self.requests = []
        self.chunks = chunks
        self.clock = clock
        self.request_delay = 0.0

    def predict_chunk(self, payload):
        self.requests.append(copy.deepcopy(payload))
        self.clock.now += self.request_delay
        self.last_response = response(self.chunks[len(self.requests) - 1], len(self.requests))
        return self.last_response


class ChunkPlaybackTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.reader = FakeReader()
        self.publisher = FakePublisher(self.clock)
        self.client = FakeClient([chunk(), chunk(.8, .06)], self.clock)
        self.trace, self.command_trace = io.StringIO(), io.StringIO()

    def execute(self, count=50):
        with redirect_stdout(io.StringIO()):
            return execute_chunked_rollout(
                self.client, self.reader, self.publisher, self.trace, self.command_trace,
                instruction='Fold the towel.', max_steps=count, control_frequency=10,
                clock=self.clock, wall=self.clock, sleep=self.clock.sleep)

    def test_fifty_model_steps_are_265_commands_in_5_3_seconds(self):
        self.assertEqual(self.execute(), 50)
        records, commands = rows(self.trace), rows(self.command_trace)
        self.assertEqual(len(records), 50)
        self.assertEqual(len(commands), 265)
        self.assertEqual(len(self.publisher.pairs), 265)
        self.assertAlmostEqual(self.clock(), 5.3, places=8)
        self.assertAlmostEqual(self.publisher._publish_period, .02)
        self.assertEqual(self.reader.calls, ['joint'])
        self.assertEqual(len(self.client.requests), 1)
        self.assertEqual([row['step'] for row in records], list(range(50)))
        self.assertEqual([row['commandTraceIndex'] for row in [r['trajectory'] for r in records]],
                         [19 + 5 * index for index in range(50)])
        self.assertEqual(sum(row['completesModelStep'] for row in commands), 50)
        self.assertTrue(all(row['commandPairPublished'] for row in commands))
        self.assertTrue(all(row['feedbackAcknowledged'] is None for row in records))
        self.assertEqual(commands[-1]['action'], self.client.chunks[0][-1])

    def test_cross_chunk_uses_last_published_target_and_caps_at_51(self):
        self.reader.states = [vector(), vector(2., .01)]
        self.assertEqual(self.execute(51), 51)
        records, commands = rows(self.trace), rows(self.command_trace)
        self.assertEqual(len(records), 51)
        self.assertEqual(len(commands), 285)  # 265 + a 20-point one-step bridge.
        self.assertAlmostEqual(self.clock(), 5.7, places=8)
        self.assertEqual(self.reader.calls, ['joint', 'joint'])
        self.assertEqual(len(self.client.requests), 2)
        self.assertEqual(self.client.requests[1]['state'], vector(2., .01))
        last = self.client.chunks[0][-1]
        target = self.client.chunks[1][0]
        expected = .95 * np.asarray(last) + .05 * np.asarray(target)
        expected[[6, 13]] = np.asarray(last)[[6, 13]]
        np.testing.assert_allclose(commands[265]['action'], expected)
        self.assertEqual(records[-1]['trajectory']['startTarget'], last)
        self.assertEqual(commands[-1]['action'], target)
        self.assertEqual(records[-1]['rawAction'], target)
        self.assertEqual(records[-1]['state'], vector(2., .01))
        self.assertTrue(all(row['state'] == vector() for row in records[:50]))
        self.assertEqual([row['modelStep'] for row in commands[-20:]], [50] * 20)
        self.assertNotIn(self.client.chunks[1][1], [row['action'] for row in commands])

    def test_grippers_switch_only_at_original_endpoints(self):
        self.client.chunks[0] = [vector(.2, .04), vector(.3, .06)]
        self.execute(2)
        commands = rows(self.command_trace)
        self.assertEqual([r['action'][6] for r in commands[:19]], [.03] * 19)
        self.assertEqual(commands[19]['action'][6], .04)
        self.assertEqual([r['action'][13] for r in commands[20:24]], [.04] * 4)
        self.assertEqual(commands[24]['action'][13], .06)

    def test_sleep_overrun_extends_schedule_without_catchup_burst(self):
        self.clock.oversleep_once = .8
        self.execute(3)
        times = np.asarray([t for t, _ in self.publisher.pairs])
        self.assertGreater(times[0], .8)
        self.assertTrue(np.all(np.diff(times) >= .02 - 1e-10))
        self.assertGreater(self.clock(), 1.3)
        self.assertGreater(rows(self.trace)[-1]['trajectory']['maxScheduleLatenessSec'], .7)

    def test_network_latency_does_not_generate_publishing_debt(self):
        self.client.request_delay = .7
        self.execute(51)
        times = [t for t, _ in self.publisher.pairs]
        self.assertAlmostEqual(times[0], .72, places=8)
        self.assertAlmostEqual(times[265] - times[264], .72, places=8)
        self.assertTrue(all(b - a >= .02 - 1e-10 for a, b in zip(times, times[1:])))
        self.assertAlmostEqual(rows(self.trace)[-1]['trajectory']['requestDurationSec'], .7)

    def test_health_failure_while_waiting_reports_no_new_publication(self):
        def fault():
            if len(self.publisher.pairs) >= 4:
                self.publisher.health.failure = 'left stale during interpolation'
        self.publisher.health.before_check = fault
        with self.assertRaisesRegex(DriverHealthError, 'stale') as raised:
            self.execute()
        terminal = rows(self.trace)[-1]
        self.assertTrue(raised.exception.trace_recorded)
        self.assertEqual(len(self.publisher.pairs), 4)
        self.assertEqual(len(rows(self.command_trace)), 4)
        self.assertEqual(terminal['reason'], 'driver_health_interlock')
        self.assertEqual(terminal['completedModelSteps'], 0)
        self.assertEqual(terminal['completedCommandSamples'], 4)
        self.assertFalse(terminal['commandPublished'])
        self.assertFalse(terminal['commandPairPublished'])
        self.assertFalse(terminal['executed'])
        self.assertEqual(terminal['publishedArms'], [])
        self.assertEqual(terminal['lastPublishedTarget'], rows(self.command_trace)[-1]['action'])
        self.assertNotEqual(terminal['action'], terminal['lastPublishedTarget'])

    def test_fault_after_left_publish_stops_right_and_preserves_partial_trace(self):
        def fault():
            if len(self.publisher.pairs) == 22:
                self.publisher.health.failure = 'right motor fault after left publish'
        self.publisher.after_left = fault
        with self.assertRaisesRegex(DriverHealthError, 'motor fault'):
            self.execute()
        records, commands = rows(self.trace), rows(self.command_trace)
        terminal = records[-1]
        self.assertEqual(len(self.publisher.pairs), 22)
        self.assertEqual(len(self.publisher.arm_commands), 45)
        self.assertEqual(len(commands), 22)
        self.assertEqual(terminal['completedModelSteps'], 1)
        self.assertEqual(terminal['completedCommandSamples'], 22)
        self.assertEqual(terminal['chunkModelStep'], 1)
        self.assertTrue(terminal['commandPublished'])
        self.assertFalse(terminal['commandPairPublished'])
        self.assertFalse(terminal['executed'])
        self.assertEqual(terminal['publishedArms'], ['left'])
        self.assertEqual(terminal['action'][:7], self.publisher.arm_commands[-1][2])
        self.assertIsNone(terminal['feedbackAcknowledged'])

    def real_client(self):
        client = OpenWAMAgilexClient.__new__(OpenWAMAgilexClient)
        client.publisher, client.execute_actions = self.publisher, True
        client.interface, client.supports_action_chunks = 'joint', True
        client.server_metadata, client.server_url = metadata(), 'ws://offline.invalid'
        client.last_action = client.last_response = None
        client._chunk_episode, client._next_chunk_inference = 1, 1
        return client

    def test_malformed_response_still_preserves_terminal_protocol_error(self):
        self.client = self.real_client()
        self.client.transport = SimpleNamespace(predict=lambda _payload: ['not', 'an', 'object'])
        with self.assertRaisesRegex(ActionContractError, 'chunk response') as raised:
            self.execute()
        self.assertTrue(raised.exception.trace_recorded)
        terminal = rows(self.trace)[-1]
        self.assertEqual(terminal['reason'], 'chunk_playback_error')
        self.assertEqual(terminal['completedCommandSamples'], 0)
        self.assertFalse(terminal['commandPublished'])
        self.assertEqual(self.publisher.arm_commands, [])

    def test_late_bulk_response_after_health_fault_never_publishes(self):
        health = DriverHealthInterlock(clock=self.clock, wall=self.clock)
        healthy = dict(schemaVersion=1, observedAt=0., feedbackReady=True,
                       allMotorFeedbackFresh=True, allMotorsEnabled=True,
                       driverEnableFlag=True, positionModeRecoveryRequired=False,
                       faults=[], motorFaults=[])
        for side in ('left', 'right'):
            health.update(side, healthy)
        self.publisher = FakePublisher(self.clock, health)
        real_client = self.real_client()
        real_client.transport = SimpleNamespace(predict=None)
        started, release, finished = threading.Event(), threading.Event(), threading.Event()
        def inference(_payload):
            started.set()
            release.wait(2.)
            finished.set()
            return response(chunk())
        real_client.transport.predict = inference
        def fault():
            started.wait(1.)
            health.update('left', {**healthy, 'faults': ['arm_status:4']})
        fault_thread = threading.Thread(target=fault, daemon=True)
        fault_thread.start()
        self.client = real_client
        try:
            with self.assertRaisesRegex(DriverHealthError, 'arm_status:4'):
                self.execute()
            self.assertFalse(finished.is_set())
            self.assertEqual(self.publisher.arm_commands, [])
            self.assertEqual(rows(self.trace)[-1]['completedCommandSamples'], 0)
        finally:
            release.set()
            fault_thread.join(1.)
            self.assertTrue(finished.wait(1.))
        self.assertEqual(self.publisher.arm_commands, [])
        self.assertEqual(rows(self.command_trace), [])


if __name__ == '__main__':
    unittest.main()
