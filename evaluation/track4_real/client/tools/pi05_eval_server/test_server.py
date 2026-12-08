import asyncio
import copy
import importlib.util
import json
import sys
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tools.pi05_eval_server.server import Pi05JSONServer, build_parser


def observation(prompt='Fold the towel in half twice.', state_value=0.0):
    return {'type': 'obs', 'prompt': prompt, 'state': [state_value] * 14,
            'images': {'head_camera': 'head', 'left_wrist_camera': 'left', 'right_wrist_camera': 'right'}}


class FakeAdapter:
    """Test-only model; production CLI always constructs Pi05Adapter."""

    def __init__(self):
        self.metadata = {'model_name': 'pi05', 'checkpoint': '/test/checkpoint/29999',
                         'config_name': 'pi05_robomind_real3_full', 'num_inference_steps': 10,
                         'representation': 'joint', 'action_dim': 14}
        self.calls = []
        self.resets = 0
        self.chunk = np.arange(42, dtype=np.float64).reshape(3, 14) / 1000
        self.last_prediction_metadata = {}

    def predict(self, payload):
        self.calls.append(payload)
        self.last_prediction_metadata = {'inputPrompt': payload['prompt'],
                                         'modelPrompt': 'Agilex: ' + payload['prompt'],
                                         'generationState': list(payload['state']), 'clipping': {'count': 0}}
        return self.chunk

    def reset(self):
        self.resets += 1
        self.last_prediction_metadata = {}


class FakeConnection:
    def __init__(self, messages):
        self.messages = iter(messages)
        self.sent = []

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return next(self.messages)
        except StopIteration:
            raise StopAsyncIteration

    async def send(self, payload):
        self.sent.append(json.loads(payload))


class ServerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        # The robot's client-only Python environment has no websockets server
        # package. Fake connections still exercise handling offline; the A800
        # server environment uses its installed, real exception classes.
        if importlib.util.find_spec('websockets') is None:
            class OfflineConnectionClosed(Exception):
                pass
            class OfflineConnectionClosedError(OfflineConnectionClosed):
                pass
            package = types.ModuleType('websockets')
            exceptions = types.ModuleType('websockets.exceptions')
            exceptions.ConnectionClosed = OfflineConnectionClosed
            exceptions.ConnectionClosedError = OfflineConnectionClosedError
            package.exceptions = exceptions
            stub = patch.dict(sys.modules, {'websockets': package, 'websockets.exceptions': exceptions})
            stub.start()
            self.addCleanup(stub.stop)
        self.adapter = FakeAdapter()
        self.server = Pi05JSONServer(self.adapter)

    async def test_ping_exposes_checkpoint_joint_units_and_never_infers(self):
        result = await self.server.handle_message({'type': 'ping'})
        self.assertEqual(result['type'], 'pong')
        self.assertEqual(result['representation'], 'joint')
        self.assertEqual(result['action_dim'], 14)
        self.assertEqual(result['checkpoint'], self.adapter.metadata['checkpoint'])
        self.assertEqual(result['config_name'], 'pi05_robomind_real3_full')
        self.assertEqual(result['action_units'], {'joints': 'radians', 'gripper': 'metres'})
        self.assertEqual(result['action_chunk_protocol'], 'joint14_chunk_v1')
        self.assertEqual(result['action_dt'], .1)
        self.assertEqual(self.adapter.calls, [])

    async def test_bulk_response_transfers_full_chunk_with_contract_and_no_remainder(self):
        payload = {**observation(state_value=.2), 'return_action_chunk': True}
        result = await self.server.handle_message(payload)
        self.assertEqual(result['type'], 'action_chunk')
        self.assertNotIn('action', result)
        np.testing.assert_array_equal(result['actions'], self.adapter.chunk)
        self.assertEqual(result['chunkLength'], 3)
        self.assertEqual(result['chunkIndex'], 0)
        self.assertEqual(result['chunkRemaining'], 0)
        self.assertEqual(result['representation'], 'joint')
        self.assertEqual(result['action_dim'], 14)
        self.assertEqual(result['action_space'], 'absolute')
        self.assertEqual(result['action_units'], {'joints': 'radians', 'gripper': 'metres'})
        self.assertEqual(result['action_chunk_protocol'], 'joint14_chunk_v1')
        self.assertEqual(result['action_dt'], .1)
        self.assertEqual(result['inferenceMetadata']['generationState'], [.2] * 14)
        self.assertIsNone(self.server._chunk)
        self.assertEqual(self.server._chunk_metadata, {})

    async def test_bulk_every_observation_infers_a_new_chunk_and_metadata(self):
        first = await self.server.handle_message({**observation(), 'return_action_chunk': True})
        second = await self.server.handle_message({**observation(state_value=.4), 'return_action_chunk': True})
        self.assertEqual(len(self.adapter.calls), 2)
        self.assertEqual([first['inferenceIndex'], second['inferenceIndex']], [1, 2])
        self.assertEqual(first['episodeId'], second['episodeId'])
        self.assertEqual(second['inferenceMetadata']['generationState'], [.4] * 14)
        self.adapter.chunk[:] = 9
        self.adapter.last_prediction_metadata['clipping']['count'] = 9
        self.assertEqual(first['actions'][0][0], 0.)
        self.assertEqual(second['inferenceMetadata']['clipping']['count'], 0)
        self.assertIsNone(self.server._chunk)

    async def test_single_to_bulk_rejected_without_consuming_cached_action(self):
        await self.server.handle_message(observation())
        error = await self.server.handle_message({**observation(), 'return_action_chunk': True})
        self.assertEqual(error['code'], 'action_mode_change_requires_reset')
        self.assertIn('reset', error['message'])
        self.assertEqual(len(self.adapter.calls), 1)
        result = await self.server.handle_message(observation())
        self.assertEqual(result['chunkIndex'], 1)

    async def test_single_mode_remains_locked_after_chunk_exhausted(self):
        for _ in range(3):
            await self.server.handle_message(observation())
        error = await self.server.handle_message({**observation(), 'return_action_chunk': True})
        self.assertEqual(error['code'], 'action_mode_change_requires_reset')
        self.assertEqual(len(self.adapter.calls), 1)

    async def test_bulk_to_single_requires_reset_and_reset_allows_new_mode(self):
        await self.server.handle_message({**observation(), 'return_action_chunk': True})
        for payload in (observation(), {**observation(), 'return_action_chunk': False}):
            result = await self.server.handle_message(payload)
            self.assertEqual(result['code'], 'action_mode_change_requires_reset')
        await self.server.handle_message({'type': 'reset'})
        self.assertIsNone(self.server._episode_action_mode)
        result = await self.server.handle_message(observation())
        self.assertEqual(result['type'], 'action')
        self.assertEqual(result['episodeId'], 1)
        self.assertEqual(result['inferenceIndex'], 1)
        await self.server.handle_message({'type': 'reset'})
        result = await self.server.handle_message({**observation(), 'return_action_chunk': True})
        self.assertEqual(result['type'], 'action_chunk')
        self.assertEqual(result['episodeId'], 2)

    async def test_chunk_flag_requires_boolean_and_invalid_flag_does_not_select_mode(self):
        for value in ('true', 'false', 1, 0, None, []):
            with self.subTest(value=value):
                result = await self.server.handle_message({**observation(), 'return_action_chunk': value})
                self.assertEqual(result['code'], 'obs_validation_error')
                self.assertIsNone(self.server._episode_action_mode)
        self.assertEqual(self.adapter.calls, [])
        result = await self.server.handle_message({**observation(), 'return_action_chunk': False})
        self.assertEqual(result['type'], 'action')

    async def test_bulk_invalid_output_has_no_actions_or_cached_remainder(self):
        self.adapter.chunk = np.full((3, 14), np.nan)
        with self.assertLogs('tools.pi05_eval_server.server', level='ERROR'):
            result = await self.server.handle_message({**observation(), 'return_action_chunk': True})
        self.assertEqual(result['code'], 'internal_error')
        self.assertNotIn('actions', result)
        self.assertIsNone(self.server._chunk)
        self.adapter.chunk = np.zeros((2, 14))
        result = await self.server.handle_message({**observation(), 'return_action_chunk': True})
        self.assertEqual(result['chunkLength'], 2)
        self.assertEqual(result['inferenceIndex'], 1)

    async def test_concurrent_bulk_observations_each_infer_one_ordered_chunk(self):
        results = await asyncio.gather(*(self.server.handle_message(
            {**observation(state_value=i / 10), 'return_action_chunk': True}) for i in range(3)))
        self.assertEqual([r['inferenceIndex'] for r in results], [1, 2, 3])
        self.assertEqual(len(self.adapter.calls), 3)
        self.assertIsNone(self.server._chunk)

    async def test_original_payload_and_prompt_pass_through_without_reconstruction(self):
        payload = observation(prompt='  Fold exactly this towel.  ', state_value=.2)
        result = await self.server.handle_message(payload)
        self.assertIs(self.adapter.calls[0], payload)
        self.assertEqual(result['inferenceMetadata']['inputPrompt'], payload['prompt'])
        np.testing.assert_array_equal(result['action'], self.adapter.chunk[0])
        self.assertEqual(len(result['action']), 14)

    async def test_chunk_consumed_once_then_new_observation_drives_next_inference(self):
        results = [await self.server.handle_message(observation(state_value=i / 10)) for i in range(4)]
        self.assertEqual(len(self.adapter.calls), 2)
        self.assertEqual([item['chunkIndex'] for item in results], [0, 1, 2, 0])
        self.assertEqual([item['chunkRemaining'] for item in results], [2, 1, 0, 2])
        self.assertEqual([item['inferenceIndex'] for item in results], [1, 1, 1, 2])
        self.assertEqual(self.adapter.calls[1]['state'], [.3] * 14)
        for item in results[:3]:
            self.assertEqual(item['inferenceMetadata']['generationState'], [0.] * 14)
        self.assertEqual(results[3]['inferenceMetadata']['generationState'], [.3] * 14)

    async def test_cache_and_metadata_are_independent_of_adapter_mutation(self):
        first = await self.server.handle_message(observation())
        self.adapter.chunk[:] = 99
        self.adapter.last_prediction_metadata['clipping']['count'] = 100
        first['inferenceMetadata']['clipping']['count'] = 200
        result = await self.server.handle_message(observation(state_value=.5))
        self.assertEqual(result['action'][0], .014)
        self.assertEqual(result['inferenceMetadata']['clipping']['count'], 0)

    async def test_reset_discards_remaining_actions_and_starts_new_episode(self):
        await self.server.handle_message(observation())
        response = await self.server.handle_message({'type': 'reset'})
        self.assertEqual(response, {'type': 'reset_ack', 'episodeId': 1})
        self.assertEqual(self.adapter.resets, 1)
        result = await self.server.handle_message(observation(prompt='New task', state_value=.4))
        self.assertEqual(len(self.adapter.calls), 2)
        self.assertEqual(result['chunkIndex'], 0)
        self.assertEqual(result['inferenceIndex'], 1)
        self.assertEqual(result['episodeId'], 1)
        self.assertEqual(result['inferenceMetadata']['generationState'], [.4] * 14)

    async def test_prompt_change_without_reset_rejected_without_consuming_cache(self):
        await self.server.handle_message(observation())
        result = await self.server.handle_message(observation(prompt='Different task'))
        self.assertEqual(result['code'], 'obs_validation_error')
        result = await self.server.handle_message(observation())
        self.assertEqual(result['chunkIndex'], 1)

    async def test_invalid_observation_is_rejected_even_when_chunk_cached(self):
        await self.server.handle_message(observation())
        changes = [{'state': [0.] * 20}, {'state': [float('nan')] * 14}, {'state': [True] * 14},
                   {'images': {'head_camera': 'image'}}, {'prompt': ''}]
        for change in changes:
            with self.subTest(change=change):
                payload = observation()
                payload.update(change)
                result = await self.server.handle_message(payload)
                self.assertEqual(result['code'], 'obs_validation_error')
        result = await self.server.handle_message(observation())
        self.assertEqual(result['chunkIndex'], 1)
        self.assertEqual(len(self.adapter.calls), 1)

    async def test_invalid_model_output_returns_error_without_fallback_or_stale_action(self):
        chunks = [np.zeros(14), np.zeros((1, 20)), np.zeros((0, 14)),
                  np.full((2, 14), np.nan), np.full((2, 14), np.inf), np.zeros((1, 14), dtype=bool),
                  [[0.] * 14]]
        for chunk in chunks:
            with self.subTest(shape=getattr(chunk, 'shape', 'list')):
                self.adapter.chunk = chunk
                with self.assertLogs('tools.pi05_eval_server.server', level='ERROR'):
                    result = await self.server.handle_message(observation())
                self.assertEqual(result['code'], 'internal_error')
                self.assertNotIn('action', result)
        self.adapter.chunk = np.full((1, 14), .03)
        result = await self.server.handle_message(observation())
        self.assertEqual(result['action'], [.03] * 14)

    async def test_model_exception_never_substitutes_a_dummy_command(self):
        def fail(_payload):
            raise RuntimeError('checkpoint model failure')
        self.adapter.predict = fail
        with self.assertLogs('tools.pi05_eval_server.server', level='ERROR'):
            result = await self.server.handle_message(observation())
        self.assertEqual(result['type'], 'error')
        self.assertIn('checkpoint model failure', result['message'])
        self.assertNotIn('action', result)

    async def test_connection_handles_json_protocol_and_keeps_connection_after_bad_message(self):
        connection = FakeConnection(['not JSON', '[]', '{"type":"obs","state":[NaN]}',
                                     '{"type":"unknown"}', '{"type":"ping"}', '{"type":"reset"}',
                                     json.dumps(observation())])
        await self.server.handle_connection(connection)
        self.assertEqual([x['type'] for x in connection.sent],
                         ['error', 'error', 'error', 'error', 'pong', 'reset_ack', 'action'])
        self.assertEqual(connection.sent[3]['code'], 'unknown_message_type')
        self.assertEqual(len(connection.sent[-1]['action']), 14)

    async def test_connection_closed_on_receive_or_send_is_debug_only(self):
        from websockets.exceptions import ConnectionClosedError

        class ClosedReceive(FakeConnection):
            async def __anext__(self):
                raise ConnectionClosedError(None, None)

        class ClosedSend(FakeConnection):
            async def send(self, payload):
                raise ConnectionClosedError(None, None)

        for connection in (ClosedReceive([]), ClosedSend(['{"type":"ping"}'])):
            with self.subTest(connection=type(connection).__name__):
                with self.assertLogs('tools.pi05_eval_server.server', level='DEBUG') as logs:
                    await self.server.handle_connection(connection)
                self.assertEqual([record.levelname for record in logs.records], ['DEBUG'])

    async def test_connection_programming_error_is_not_hidden_as_disconnect(self):
        class BrokenSend(FakeConnection):
            async def send(self, payload):
                raise RuntimeError('real send implementation bug')

        with self.assertRaisesRegex(RuntimeError, 'real send implementation bug'):
            await self.server.handle_connection(BrokenSend(['{"type":"ping"}']))

    async def test_concurrent_observations_share_one_ordered_chunk(self):
        responses = await asyncio.gather(*(self.server.handle_message(observation()) for _ in range(6)))
        self.assertEqual([r['chunkIndex'] for r in responses], [0, 1, 2, 0, 1, 2])
        self.assertEqual(len(self.adapter.calls), 2)

    async def test_reset_waits_for_model_and_ping_stays_responsive(self):
        started, release = threading.Event(), threading.Event()
        original = self.adapter.predict
        def blocked(payload):
            started.set()
            release.wait(2)
            return original(payload)
        self.adapter.predict = blocked
        inference = asyncio.create_task(self.server.handle_message(observation()))
        while not started.is_set():
            await asyncio.sleep(.001)
        reset = asyncio.create_task(self.server.handle_message({'type': 'reset'}))
        try:
            pong = await asyncio.wait_for(self.server.handle_message({'type': 'ping'}), timeout=.2)
            self.assertEqual(pong['type'], 'pong')
            await asyncio.sleep(.01)
            self.assertEqual(self.adapter.resets, 0)
            self.assertFalse(reset.done())
        finally:
            release.set()
        await inference
        self.assertEqual((await reset)['type'], 'reset_ack')
        self.assertIsNone(self.server._chunk)

    async def test_cancellation_keeps_model_lock_until_worker_finishes(self):
        started, release = threading.Event(), threading.Event()
        original = self.adapter.predict
        def blocked(payload):
            started.set()
            release.wait(2)
            return original(payload)
        self.adapter.predict = blocked
        inference = asyncio.create_task(self.server.handle_message(observation()))
        while not started.is_set():
            await asyncio.sleep(.001)
        inference.cancel()
        reset = asyncio.create_task(self.server.handle_message({'type': 'reset'}))
        try:
            await asyncio.sleep(.01)
            self.assertFalse(reset.done())
            self.assertEqual(self.adapter.resets, 0)
        finally:
            release.set()
        with self.assertRaises(asyncio.CancelledError):
            await inference
        await reset
        self.assertIsNone(self.server._chunk)


class ImportAndCLITests(unittest.TestCase):
    def test_import_has_no_adapter_or_websocket_dependency(self):
        path = Path(__file__).with_name('server.py')
        spec = importlib.util.spec_from_file_location('isolated_pi05_server', path)
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {'websockets': None, 'tools.pi05_eval_server.adapter': None}):
            spec.loader.exec_module(module)
        self.assertTrue(callable(module.Pi05JSONServer))

    def test_cli_requires_real_checkpoint_and_offers_no_mock_mode(self):
        parser = build_parser()
        args = parser.parse_args(['--openpi-root', '/openpi', '--checkpoint', '/checkpoint'])
        self.assertEqual(args.port, 8849)
        self.assertEqual(args.config_name, 'pi05_robomind_real3_full')
        self.assertEqual(args.num_inference_steps, 10)
        self.assertIsNone(args.asset_id)
        self.assertNotIn('--mock', parser.format_help())

    def test_cli_explicit_songling_normalization_asset(self):
        args = build_parser().parse_args(['--openpi-root', '/openpi', '--checkpoint', '/checkpoint',
                                          '--asset-id', 'robomind_songling3'])
        self.assertEqual(args.asset_id, 'robomind_songling3')


if __name__ == '__main__':
    unittest.main()
