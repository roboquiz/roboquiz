"""Prefix replanning contracts; fake transport/ROS only, no hardware calls."""
import io
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from tools.agilex_eval_client import run
from tools.agilex_eval_client.client import ActionContractError, DriverHealthError
from tools.agilex_eval_client.tests.test_chunk_contract import make_client, OnceCapableTransport
from tools.agilex_eval_client.tests.test_chunk_playback import rows
from tools.agilex_eval_client.tests import test_eef_chunk_playback as eef_fixtures
from tools.agilex_eval_client.tests.test_eef_chunk_playback import metadata, pose, response


class RecedingChunkTests(unittest.TestCase):
    def setUp(self):
        self.f = eef_fixtures.EefJointBridgePlaybackTests()
        self.f.setUp()

    def test_prefixes_reobserve_discard_suffix_and_preserve_global_budget(self):
        f = self.f
        f.reader.states = [pose(.2), pose(.8, .9), pose(.6, .2)]
        measured = [([value] * 6 + [.024]) * 2 for value in (0., .001, .002)]
        f.reader.read_joint_state.side_effect = measured
        original_read = f.reader.read
        def read(mode):
            images, state = original_read(mode)
            return {key: f'{value}{len(f.reader.calls)}' for key, value in images.items()}, state
        f.reader.read = read
        f.client.chunks = [[pose(.21 + index*.01, .4 + index*.1)] * 3 + [pose(99.)] * 29
                           for index in range(3)]
        original_prepare = f.bridge.prepare
        def checked_prepare(actions, *args, **kwargs):
            # A far-away but wire-valid suffix must never become an IK request.
            self.assertTrue(all(action[0] < 1 for action in actions))
            return original_prepare(actions, *args, **kwargs)
        f.bridge.prepare = checked_prepare
        self.assertEqual(f.execute_bridge(8, execution_steps=3, initial_blend_steps=400,
                                         blend_steps=20, interp_factor=20, time_scale=4.), 8)
        self.assertEqual(f.reader.calls, ['eef'] * 3)
        self.assertEqual([request['state'] for request in f.client.requests], f.reader.states)
        self.assertEqual([request['images']['head_camera'] for request in f.client.requests],
                         ['head1', 'head2', 'head3'])
        self.assertEqual([call[2] for call in f.bridge_calls], measured)
        commands, trace = rows(f.commands), rows(f.trace)
        received = [record for record in rows(f.chunks) if record['event'] == 'inference_chunk_received']
        self.assertEqual([len(record['rawActions']) for record in received], [32] * 3)
        self.assertEqual([record['selectedModelStepCount'] for record in received], [3, 3, 2])
        self.assertEqual([record['discardedModelStepCount'] for record in received], [29, 29, 30])
        self.assertEqual([record['replanAfterSelectedPrefix'] for record in received], [True, True, False])
        self.assertEqual([record['boundaryBlendSteps'] for record in received], [400, 20, 20])
        self.assertEqual([record['step'] for record in trace], list(range(8)))
        self.assertEqual([record['policyResponse']['inferenceIndex'] for record in trace], [1]*3 + [2]*3 + [3]*2)
        self.assertEqual(len(commands), 440 + 60 + 40)
        self.assertAlmostEqual(f.clock(), 10.8)
        self.assertEqual([sum(command['chunk'] == chunk for command in commands) for chunk in (1, 2, 3)],
                         [440, 60, 40])
        self.assertEqual(f.bridge_calls[1][3], commands[439]['action'])
        self.assertEqual(f.bridge_calls[2][3], commands[499]['action'])
        self.assertEqual([record['trajectory']['boundaryBlendSteps'] for record in trace],
                         [400]*3 + [20]*5)
        f.publisher._eef_left.publish.assert_not_called()

    def test_real_wire_validation_still_rejects_malformed_unused_suffix(self):
        f = self.f
        actions = [pose()] * 31 + [pose()]
        actions[-1][3:9] = [0.] * 6
        f.client, transport, _ = make_client(OnceCapableTransport(
            metadata=metadata(), response=response(actions)), requested='eef')
        f.client.open(); f.client.reset()
        with self.assertRaises(ActionContractError):
            f.execute_bridge(10, execution_steps=3)
        self.assertEqual(f.publisher.arm_commands, [])
        self.assertEqual(f.bridge_calls, [])
        self.assertEqual(rows(f.trace)[-1]['completedModelSteps'], 0)
        self.assertEqual(transport.predict_once.call_count, 1)

    def test_selected_prefix_is_atomic_even_if_late_selected_ik_target_fails(self):
        f = self.f
        def reject(actions, *args, **kwargs):
            self.assertEqual(len(actions), 3)
            raise ValueError('selected waypoint 2 is unreachable')
        f.bridge.prepare = reject
        with self.assertRaisesRegex(ValueError, 'waypoint 2'):
            f.execute_bridge(30, execution_steps=3)
        self.assertEqual(f.publisher.arm_commands, [])
        self.assertEqual(rows(f.chunks)[0]['selectedModelStepCount'], 3)
        self.assertEqual(rows(f.chunks)[0]['discardedModelStepCount'], 29)
        self.assertEqual(rows(f.trace)[-1]['completedCommandSamples'], 0)

    def test_failure_during_first_prefix_never_requests_a_new_chunk(self):
        f = self.f
        def fault(): f.publisher.health.failure = 'right driver fault'
        f.publisher.after_left = fault
        with self.assertRaises(DriverHealthError):
            f.execute_bridge(12, execution_steps=3, initial_blend_steps=400)
        self.assertEqual(len(f.client.requests), 1)
        self.assertEqual(len(f.publisher.arm_commands), 1)
        self.assertEqual(rows(f.trace)[-1]['publishedArms'], ['left'])

    def test_short_response_and_final_budget_are_both_respected(self):
        f = self.f
        f.client.chunks = [[pose(.21)] * 2, [pose(.22)] * 2]
        self.assertEqual(f.execute_bridge(3, execution_steps=5), 3)
        received = [record for record in rows(f.chunks) if record['event'] == 'inference_chunk_received']
        self.assertEqual([record['selectedModelStepCount'] for record in received], [2, 1])
        self.assertEqual([record['discardedModelStepCount'] for record in received], [0, 1])

    def test_invalid_prefix_or_initial_blend_fails_before_reading_and_publishing(self):
        for options in ({'execution_steps': value} for value in (0, -1, True, 1.5)):
            with self.subTest(options=options), self.assertRaises(ActionContractError):
                self.f.execute_bridge(**options)
        for value in (-1, True, 1.5):
            with self.subTest(initial_blend_steps=value), self.assertRaises(ActionContractError):
                self.f.execute_bridge(initial_blend_steps=value)
        self.assertEqual(self.f.reader.calls, [])
        self.assertEqual(self.f.publisher.arm_commands, [])


class RecedingChunkCliTests(unittest.TestCase):
    args = ['--uri', 'ws://offline.invalid', '--instruction', 'Fold.']

    def test_defaults_keep_whole_chunk_and_existing_boundary_behavior(self):
        arguments = run.build_parser().parse_args(self.args)
        self.assertIsNone(arguments.chunk_execution_steps)
        self.assertIsNone(arguments.chunk_initial_blend_steps)
        self.assertEqual(arguments.eef_ik_max_position_error_m, .005)

    def test_position_budget_validation_precedes_ros(self):
        for value in ('0', '-0.001', 'nan', 'inf', '-inf'):
            with self.subTest(value=value), patch.object(run, 'RosObservationReader') as reader:
                with self.assertRaises(SystemExit):
                    run.main(self.args + ['--eef-ik-max-position-error-m='+value])
                reader.assert_not_called()

    def test_position_budget_reaches_chunk_bridge_and_startup_log(self):
        reader, client = Mock(), Mock()
        client.open.return_value = 'eef'
        client.supports_action_chunks = True
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(run, 'RosObservationReader', return_value=reader), \
                patch.object(run, 'OpenWAMAgilexClient', return_value=client), \
                patch.object(run, 'RosActionPublisher') as publisher, \
                patch.object(run, '_trace_path', return_value=Path(folder)/'trace.jsonl'), \
                patch('tools.agilex_eval_client.chunk_playback.execute_chunked_rollout', return_value=1) as execute, \
                redirect_stdout(output):
            self.assertEqual(run.main(self.args + ['--eef-command-mode', 'joint-ik',
                '--eef-ik-max-position-error-m', '0.008']), 0)
            bridge = execute.call_args.kwargs['eef_joint_bridge']
            self.assertEqual(bridge.max_position_error_m, .008)
            self.assertEqual(bridge.solver.max_position_error_m, .008)
            self.assertEqual(bridge.max_rotation_error_rad, math.radians(3))
            publisher.assert_not_called()
        self.assertIn('position_error_cap=8mm; rotation_error_cap=3deg', output.getvalue())

    def test_bad_new_cli_options_fail_before_ros(self):
        cases = [('--chunk-execution-steps', '0'), ('--chunk-execution-steps', '-1'),
                 ('--chunk-initial-blend-steps', '-1'),
                 ('--chunk-playback', 'step', '--chunk-execution-steps', '3'),
                 ('--chunk-playback', 'step', '--chunk-initial-blend-steps', '0')]
        for options in cases:
            with self.subTest(options=options), patch.object(run, 'RosObservationReader') as reader:
                with self.assertRaises(SystemExit): run.main(self.args + list(options))
                reader.assert_not_called()

    def test_waypoints_rejects_any_interpolation_before_ros(self):
        for options in ([], ['--chunk-interp-factor', '1'],
                        ['--chunk-interp-factor', '2', '--chunk-blend-steps', '0'],
                        ['--chunk-interp-factor', '1', '--chunk-blend-steps', '0',
                         '--chunk-initial-blend-steps', '1']):
            with self.subTest(options=options), patch.object(run, 'RosObservationReader') as reader:
                with self.assertRaisesRegex(SystemExit, 'waypoints playback requires'):
                    run.main(self.args + ['--chunk-playback', 'waypoints'] + options)
                reader.assert_not_called()

    def test_waypoints_cli_keeps_ee_ik_complete_chunk_path_and_explicit_timing(self):
        for scale, initial in (('1', []), ('2', ['--chunk-initial-blend-steps', '0'])):
            reader, client = Mock(), Mock()
            client.open.return_value = 'eef'
            client.supports_action_chunks = True
            output = io.StringIO()
            with self.subTest(scale=scale), tempfile.TemporaryDirectory() as folder, \
                    patch.object(run, 'RosObservationReader', return_value=reader), \
                    patch.object(run, 'OpenWAMAgilexClient', return_value=client), \
                    patch.object(run, 'RosActionPublisher') as publisher, \
                    patch.object(run, '_trace_path', return_value=Path(folder)/'trace.jsonl'), \
                    patch('tools.agilex_eval_client.chunk_playback.execute_chunked_rollout', return_value=64) as execute, \
                    redirect_stdout(output):
                self.assertEqual(run.main(self.args + ['--eef-command-mode', 'joint-ik',
                    '--chunk-playback', 'waypoints', '--chunk-interp-factor', '1',
                    '--chunk-blend-steps', '0', '--playback-time-scale', scale,
                    '--execution-horizon', '64'] + initial), 0)
                options = execute.call_args.kwargs
                self.assertIsNotNone(options['eef_joint_bridge'])
                self.assertEqual(options['interp_factor'], 1)
                self.assertEqual(options['blend_steps'], 0)
                self.assertEqual(options['initial_blend_steps'], 0 if initial else None)
                self.assertEqual(options['time_scale'], float(scale))
                self.assertEqual(options['control_frequency'], 10)
                self.assertEqual(options['max_steps'], 64)
                self.assertIsNone(options['execution_steps'])
                client.predict.assert_not_called()
                publisher.assert_not_called()
            self.assertIn('joint waypoints without interpolation', output.getvalue())
            self.assertIn('local chunk waypoints (no interpolation)', output.getvalue())
            self.assertIn('command_rate=' + str(10 / float(scale)) + 'Hz', output.getvalue())

    def test_legacy_server_cannot_silently_ignore_prefix_or_initial_blend(self):
        for options in (['--chunk-execution-steps', '3'], ['--chunk-initial-blend-steps', '400']):
            reader, client = Mock(), Mock()
            client.open.return_value = 'eef'
            client.supports_action_chunks = False
            with self.subTest(options=options), tempfile.TemporaryDirectory() as folder, \
                    patch.object(run, 'RosObservationReader', return_value=reader), \
                    patch.object(run, 'OpenWAMAgilexClient', return_value=client), \
                    patch.object(run, 'RosActionPublisher') as publisher, \
                    patch.object(run, '_trace_path', return_value=Path(folder)/'trace.jsonl'), \
                    redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, 'complete chunk protocol'):
                    run.main(self.args + options)
                publisher.assert_not_called()
                client.predict.assert_not_called()
                client.predict_chunk.assert_not_called()
                client.close.assert_called_once()


if __name__ == '__main__':
    unittest.main()
