"""EE bulk contract/playback checks with real publisher methods and fake ROS."""
import copy
import io
import json
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from tools.agilex_eval_client.client import ActionContractError, DriverHealthError
from tools.agilex_eval_client.chunk_playback import execute_chunked_rollout
from tools.agilex_eval_client.tests.test_chunk_contract import make_client, OnceCapableTransport
from tools.agilex_eval_client.tests.test_chunk_playback import (
    FakeClient, FakeClock, FakePublisher, FakeReader, rows,
)


def pose(x=.2, grip=.3):
    return [x, .0, .3, 1., 0., 0., 0., 1., 0., grip] * 2


def metadata():
    return {'type': 'pong', 'representation': 'eef', 'action_dim': 20,
            'action_frame': 'per_arm_base',
            'action_space': 'absolute', 'action_dt': .1,
            'action_chunk_protocol': 'eef20_chunk_v1',
            'action_units': {'position': 'metres', 'rotation': 'rot6d', 'gripper': 'normalized'}}


def response(actions=None, index=1, episode=8):
    actions = actions if actions is not None else [pose(.21, .4)] * 32
    return {**metadata(), 'type': 'action_chunk', 'actions': actions,
            'chunkLength': len(actions), 'chunkIndex': 0, 'chunkRemaining': 0,
            'episodeId': episode, 'inferenceIndex': index}


class EefChunkContractTests(unittest.TestCase):
    def make(self, actions=None):
        return make_client(OnceCapableTransport(metadata=metadata(), response=response(actions)), requested='eef')

    def test_bulk_accepts_eef20_but_never_publishes_during_inference(self):
        client, transport, publisher = self.make()
        self.assertEqual(client.open(), 'eef')
        client.reset()
        result = client.predict_chunk({'state': pose(), 'prompt': 'Fold.'})
        self.assertEqual(len(result['actions']), 32)
        publisher.publish.assert_not_called()
        self.assertTrue(transport.predict_once.call_args.args[0]['return_action_chunk'])

    def test_invalid_ee_units_and_mixed_protocol_reject_before_any_action(self):
        for changes in ({'action_space': 'delta'}, {'action_dim': 14},
                        {'action_frame': 'world'}, {'action_frame': None},
                        {'action_units': {'position': 'millimetres', 'rotation': 'euler', 'gripper': 'normalized'}},
                        {'action_chunk_protocol': 'joint14_chunk_v1'}):
            client, transport, publisher = self.make()
            transport.metadata.update(changes)
            with self.subTest(changes=changes), self.assertRaises(ActionContractError):
                client.open()
            self.assertFalse(client.supports_action_chunks)
            publisher.publish.assert_not_called()

    def test_whole_ee_block_validated_including_late_invalid_rotation_and_gripper(self):
        for index, value in ((3, 0.), (9, 1.2), (19, -.1), (1, float('nan')), (2, True)):
            actions = [pose(), pose(.3)]
            actions[-1][index] = value
            client, _, publisher = self.make(actions)
            client.open(); client.reset()
            with self.subTest(index=index), self.assertRaises(ActionContractError):
                client.predict_chunk({})
            publisher.publish.assert_not_called()

    def test_stale_ee_epoch_cannot_authorize_playback(self):
        client, transport, publisher = self.make()
        client.open(); client.reset()
        transport.response['episodeId'] = 7
        with self.assertRaisesRegex(ActionContractError, 'episode or sequence'):
            client.predict_chunk({})
        publisher.publish.assert_not_called()

    def test_ee_response_cannot_change_or_omit_coordinate_frame(self):
        for frame in ('world', None):
            client, transport, publisher = self.make()
            client.open(); client.reset()
            transport.response['action_frame'] = frame
            with self.subTest(frame=frame), self.assertRaises(ActionContractError):
                client.predict_chunk({})
            publisher.publish.assert_not_called()


class EefPublisher(FakePublisher):
    def __init__(self, clock):
        super().__init__(clock)
        self._RosPosCmd = SimpleNamespace
        self._eef_left = Mock(get_num_connections=Mock(return_value=1))
        self._eef_right = Mock(get_num_connections=Mock(return_value=1))
        def publish(side, message):
            self.arm_commands.append((side, self.clock(), vars(message).copy()))
            if side == 'left' and self.after_left:
                self.after_left()
        self._eef_left.publish.side_effect = lambda message: publish('left', message)
        self._eef_right.publish.side_effect = lambda message: publish('right', message)


class EefClient(FakeClient):
    def __init__(self, chunks, clock):
        super().__init__(chunks, clock)
        self.server_metadata = metadata()

    def predict_chunk(self, payload):
        self.requests.append(copy.deepcopy(payload))
        self.last_response = response(self.chunks[len(self.requests) - 1], index=len(self.requests))
        return self.last_response


class EefChunkPlaybackTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.reader = FakeReader([pose(), pose(.8, .9)])
        self.publisher = EefPublisher(self.clock)
        self.client = EefClient([[pose(.21 + i*.001, .4) for i in range(32)],
                                 [pose(.3, .6) for _ in range(32)]], self.clock)
        self.trace, self.commands, self.chunks = io.StringIO(), io.StringIO(), io.StringIO()

    def execute(self, steps=32):
        with redirect_stdout(io.StringIO()):
            return execute_chunked_rollout(self.client, self.reader, self.publisher,
                self.trace, self.commands, instruction='Fold.', max_steps=steps, control_frequency=10,
                chunk_trace=self.chunks,
                clock=self.clock, wall=self.clock, sleep=self.clock.sleep)

    def test_real_eef_publish_path_32_steps_175_samples_and_no_joint_publications(self):
        self.assertEqual(self.execute(), 32)
        commands, trace = rows(self.commands), rows(self.trace)
        self.assertEqual(len(commands), 175)
        self.assertAlmostEqual(self.clock(), 3.5)
        self.assertEqual(self.reader.calls, ['eef'])
        self.assertEqual(len(self.publisher.arm_commands), 350)
        self.publisher._joint_left.publish.assert_not_called()
        self.publisher._joint_right.publish.assert_not_called()
        self.assertEqual(trace[-1]['interface'], 'eef')
        self.assertEqual(trace[-1]['actionDim'], 20)
        self.assertEqual(trace[-1]['trajectory']['mode'], 'eef_slerp')
        self.assertEqual(trace[-1]['rawAction'], self.client.chunks[0][-1])
        for row in commands[:19]:
            self.assertEqual(row['action'][9], .3)
        self.assertEqual(commands[19]['action'][9], .4)
        self.assertAlmostEqual(self.publisher.arm_commands[0][2]['gripper'], .3*.08)
        self.assertAlmostEqual(self.publisher.arm_commands[38][2]['gripper'], .4*.08)

    def test_cross_chunk_bridge_anchors_last_sent_pose_and_raw_step_cap(self):
        self.assertEqual(self.execute(33), 33)
        commands, trace = rows(self.commands), rows(self.trace)
        self.assertEqual(len(commands), 195)
        self.assertEqual(self.reader.calls, ['eef', 'eef'])
        last = self.client.chunks[0][-1]
        self.assertEqual(trace[-1]['trajectory']['startTarget'], last)
        self.assertAlmostEqual(commands[175]['action'][0], .95*last[0] + .05*.3)
        self.assertEqual(commands[175]['action'][9], .4)
        self.assertEqual(commands[-1]['action'][9], .6)
        self.assertTrue(all(row['modelStep'] == 32 for row in commands[-20:]))

    def test_failure_between_eef_arms_preserves_partial_publication_and_stops(self):
        def fail(): self.publisher.health.failure = 'right motor fault'
        self.publisher.after_left = fail
        with self.assertRaises(DriverHealthError): self.execute()
        self.assertEqual(len(self.publisher.arm_commands), 1)
        terminal = rows(self.trace)[-1]
        self.assertEqual(terminal['interface'], 'eef')
        self.assertEqual(terminal['publishedArms'], ['left'])
        self.assertFalse(terminal['commandPairPublished'])
        self.assertEqual(terminal['completedModelSteps'], 0)
        received = rows(self.chunks)
        self.assertEqual(len(received), 1)
        self.assertEqual(received[0]['rawActions'], self.client.chunks[0])
        self.assertEqual(received[0]['state'], pose())
        self.assertFalse(received[0]['executed'])
        self.assertIn('driverFeedback', terminal)

    def test_complete_chunk_is_saved_before_first_publish_even_with_step_truncation(self):
        def before_publish():
            received = rows(self.chunks)
            self.assertEqual(len(received), 1)
            self.assertEqual(len(received[0]['rawActions']), 32)
            self.assertEqual(received[0]['selectedModelStepCount'], 1)
            self.assertFalse(received[0]['commandPublished'])
        self.publisher.after_left = before_publish
        self.assertEqual(self.execute(1), 1)

    def test_late_schedule_has_no_burst_and_invalid_initial_rotation_never_publishes(self):
        self.clock.oversleep_once = .5
        self.execute(2)
        times = [entry[1] for entry in self.publisher.arm_commands if entry[0] == 'left']
        self.assertTrue(np.all(np.diff(times) >= .02 - 1e-9))
        self.setUp()
        self.reader.states[0][3:9] = [0.] * 6
        with self.assertRaises(ValueError): self.execute()
        self.assertEqual(self.publisher.arm_commands, [])


class EefJointBridgePlaybackTests(EefChunkPlaybackTests):
    """Exercise EEF observations with the real joint publisher branch."""

    def setUp(self):
        super().setUp()
        self.reader.read_joint_state = Mock(return_value=([0.] * 6 + [.024]) * 2)
        self.bridge_calls = []
        self.bridge = SimpleNamespace(prepare=self.prepare)

    def prepare(self, actions, observed, measured, start_joints=None):
        self.bridge_calls.append(copy.deepcopy((actions, observed, measured, start_joints)))
        joint_actions = [([.01] * 6 + [a[9] * .08] + [.02] * 6 + [a[19] * .08]) for a in actions]
        diagnostics = {'waypoints': [{'modelStep': i, 'projected': True} for i in range(len(actions))]}
        return SimpleNamespace(joint_actions=joint_actions, start_joints=start_joints or measured,
                               diagnostics=diagnostics,
                               as_dict=lambda: {'jointActions': joint_actions, 'diagnostics': diagnostics})

    def execute_bridge(self, steps=32, publisher=True, **timing):
        with redirect_stdout(io.StringIO()):
            return execute_chunked_rollout(self.client, self.reader, self.publisher if publisher else None,
                self.trace, self.commands, instruction='Fold.', max_steps=steps, control_frequency=10,
                chunk_trace=self.chunks, eef_joint_bridge=self.bridge,
                clock=self.clock, wall=self.clock, sleep=self.clock.sleep, **timing)

    def test_bridge_preserves_eef_policy_state_but_only_publishes_joint_targets(self):
        self.assertEqual(self.execute_bridge(33), 33)
        self.assertEqual(self.reader.calls, ['eef', 'eef'])
        self.assertEqual(self.reader.read_joint_state.call_count, 2)
        self.publisher._eef_left.publish.assert_not_called()
        self.publisher._eef_right.publish.assert_not_called()
        self.assertEqual(len(self.publisher.arm_commands), 390)
        trace, commands = rows(self.trace), rows(self.commands)
        self.assertEqual(trace[-1]['stateInterface'], 'eef')
        self.assertEqual(trace[-1]['rawActionDim'], 20)
        self.assertEqual(trace[-1]['actionDim'], 14)
        self.assertEqual(trace[-1]['trajectory']['mode'], 'eef_joint_ik_piper_interp')
        self.assertEqual(trace[-1]['rawAction'], self.client.chunks[1][0])
        self.assertEqual(self.bridge_calls[1][3], commands[174]['action'])
        self.assertTrue(all(c['commandInterface'] == 'joint' and c['policyInterface'] == 'eef' for c in commands))
        self.assertEqual([c['action'][6] for c in commands[:19]], [.024] * 19)
        self.assertEqual(commands[19]['action'][6], .4 * .08)

    def test_bridge_rejection_keeps_raw_chunk_without_publishing_any_waypoint(self):
        def reject(*args, **kwargs): raise ValueError('EE target exceeds correction budget')
        self.bridge.prepare = reject
        with self.assertRaisesRegex(ValueError, 'correction budget'):
            self.execute_bridge()
        self.assertEqual(self.publisher.arm_commands, [])
        self.assertEqual(rows(self.chunks)[0]['rawActions'], self.client.chunks[0])
        self.assertFalse(rows(self.trace)[-1]['executed'])

    def test_waypoints_execute_two_whole_ik_chunks_at_model_rate_without_inserted_targets(self):
        self.assertEqual(self.execute_bridge(64, interp_factor=1, blend_steps=0,
                                             initial_blend_steps=0, time_scale=1.), 64)
        commands, trace = rows(self.commands), rows(self.trace)
        plans = [r for r in rows(self.chunks) if r['event'] == 'eef_joint_bridge_planned']
        expected = [target for plan in plans for target in plan['bridge']['jointActions']]
        self.assertEqual(len(self.client.requests), 2)
        self.assertEqual(len(commands), 64)
        self.assertEqual([c['action'] for c in commands], expected)
        self.assertEqual([r['rawAction'] for r in trace], self.client.chunks[0] + self.client.chunks[1])
        self.assertEqual([c['modelStep'] for c in commands], list(range(64)))
        self.assertTrue(all(c['fraction'] == 1 and c['completesModelStep']
                            and c['boundaryBlendWeight'] is None for c in commands))
        self.assertTrue(all(r['trajectory']['mode'] == 'eef_joint_ik_waypoints' for r in trace))
        self.assertTrue(all(r['trajectory']['discardedModelStepCount'] == 0 for r in trace))
        np.testing.assert_allclose([c['ts'] for c in commands], np.arange(1, 65) * .1)
        self.assertAlmostEqual(self.clock(), 6.4)
        self.assertAlmostEqual(self.publisher._publish_period, .1)
        self.assertEqual(self.bridge_calls[1][3], commands[31]['action'])
        self.publisher._eef_left.publish.assert_not_called()
        self.publisher._eef_right.publish.assert_not_called()

    def test_waypoints_health_fault_stops_before_next_original_target(self):
        def fail_after_two_targets():
            if self.clock() >= .25:
                self.publisher.health.failure = 'left driver fault between original waypoints'
        self.publisher.health.before_check = fail_after_two_targets
        with self.assertRaises(DriverHealthError):
            self.execute_bridge(64, interp_factor=1, blend_steps=0,
                                initial_blend_steps=0, time_scale=1.)
        terminal = rows(self.trace)[-1]
        self.assertEqual(len(self.publisher.pairs), 2)
        self.assertEqual(len(self.client.requests), 1)
        self.assertEqual(terminal['completedModelSteps'], 2)
        self.assertEqual(terminal['completedCommandSamples'], 2)
        self.assertEqual(terminal['reason'], 'driver_health_interlock')

    def test_fault_during_planning_is_checked_before_joint_publication(self):
        original = self.bridge.prepare
        def fault(*args, **kwargs):
            result = original(*args, **kwargs)
            self.publisher.health.failure = 'right motor fault during IK'
            return result
        self.bridge.prepare = fault
        with self.assertRaises(DriverHealthError): self.execute_bridge()
        self.assertEqual(self.publisher.arm_commands, [])

    def test_bridge_dry_run_preserves_no_publication_semantics(self):
        self.assertEqual(self.execute_bridge(1, publisher=False), 1)
        self.assertEqual(self.publisher.arm_commands, [])
        self.assertTrue(all(not c['executed'] for c in rows(self.commands)))

    def test_slow_playback_preserves_model_clock_step_count_and_gripper_waypoints(self):
        self.assertEqual(self.execute_bridge(3, time_scale=4., interp_factor=20, blend_steps=400), 3)
        commands, trace = rows(self.commands), rows(self.trace)
        self.assertEqual(len(commands), 440)
        self.assertAlmostEqual(self.clock(), 8.8)
        self.assertAlmostEqual(self.publisher._publish_period, .02)
        self.assertEqual([c['action'][6] for c in commands[:399]], [.024] * 399)
        self.assertEqual(commands[399]['action'][6], .4 * .08)
        self.assertEqual(trace[-1]['trajectory']['actionDtSec'], .1)
        self.assertEqual(trace[-1]['trajectory']['playbackWaypointDtSec'], .4)
        self.assertEqual(trace[-1]['trajectory']['playbackTimeScale'], 4.)

    def test_time_scaling_cannot_silently_speed_up_hardware(self):
        with self.assertRaises(ActionContractError): self.execute_bridge(time_scale=.5)
        self.assertEqual(self.publisher.arm_commands, [])


if __name__ == '__main__':
    unittest.main()
