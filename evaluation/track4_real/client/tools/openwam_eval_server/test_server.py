import asyncio
import copy
from collections import deque
import threading
import unittest
from types import SimpleNamespace

import numpy as np

from .adapter import OpenWAMChunkAdapter
from .server import OpenWAMEEJSONServer, ACTION_UNITS


def actions(length=32):
    value = np.zeros((length, 20), dtype=float)
    for offset in (0, 10):
        value[:, offset] = np.arange(length) / 100
        value[:, offset + 3:offset + 9] = [1, 0, 0, 0, 1, 0]
        value[:, offset + 9] = .5
    return value


def observation(**extra):
    return {'type': 'obs', 'prompt': 'Fold the towel.', 'state': actions(1)[0].tolist(),
            'images': {'head_camera': 'mock-image'}, **extra}


class FakeAdapter:
    def __init__(self, chunk=None):
        self.metadata = {'representation': 'eef', 'action_dim': 20, 'action_frame': 'per_arm_base',
                         'checkpoint': '/mock/openwam', 'action_horizon': 32}
        self.chunk = actions() if chunk is None else chunk
        self.last_prediction_metadata = {}
        self.predictions = self.resets = 0
        self.entered = threading.Event()
        self.release = None

    def predict(self, payload):
        self.predictions += 1
        self.entered.set()
        if self.release is not None:
            if not self.release.wait(3):
                raise RuntimeError('test worker timed out')
        self.last_prediction_metadata = {'inputPrompt': payload['prompt']}
        return self.chunk

    def reset(self):
        self.resets += 1


class EEJSONServerTests(unittest.IsolatedAsyncioTestCase):
    async def test_ping_declares_exact_units_frames_and_playback_time(self):
        server = OpenWAMEEJSONServer(FakeAdapter())
        ping = await server.handle_message({'type': 'ping'})
        self.assertEqual(ping['action_chunk_protocol'], 'eef20_chunk_v1')
        self.assertEqual(ping['action_units'], ACTION_UNITS)
        self.assertEqual(ping['action_frame'], 'per_arm_base')
        self.assertEqual(ping['action_space'], 'absolute')
        self.assertEqual(ping['action_dt'], .1)
        self.assertEqual(ping['action_horizon'], 32)

    async def test_bulk_one_inference_per_full_chunk_and_epoch_sequence(self):
        adapter = FakeAdapter()
        server = OpenWAMEEJSONServer(adapter)
        reset = await server.handle_message({'type': 'reset'})
        first = await server.handle_message(observation(return_action_chunk=True))
        second = await server.handle_message(observation(return_action_chunk=True))
        self.assertEqual(adapter.predictions, 2)
        self.assertEqual(first['episodeId'], reset['episodeId'])
        self.assertEqual((first['inferenceIndex'], second['inferenceIndex']), (1, 2))
        self.assertEqual(first['chunkIndex'], 0)
        self.assertEqual(first['chunkLength'], 32)
        self.assertEqual(first['chunkRemaining'], 0)
        np.testing.assert_array_equal(first['actions'], actions())
        third_reset = await server.handle_message({'type': 'reset'})
        third = await server.handle_message(observation(return_action_chunk=True))
        self.assertEqual(third['episodeId'], third_reset['episodeId'])
        self.assertNotEqual(third['episodeId'], first['episodeId'])
        self.assertEqual(third['inferenceIndex'], 1)

    async def test_legacy_single_actions_keep_buffer_timing_and_raw_grippers(self):
        raw = actions(2)
        raw[0, 9] = -.2
        raw[1, 19] = 1.1
        adapter = FakeAdapter(raw)
        server = OpenWAMEEJSONServer(adapter)
        results = [await server.handle_message(observation()) for _ in range(3)]
        self.assertEqual(adapter.predictions, 2)
        self.assertEqual([r['chunkIndex'] for r in results], [0, 1, 0])
        self.assertEqual([r['step'] for r in results], [1, 2, 3])
        self.assertEqual(results[0]['action'][9], -.2)
        self.assertEqual(results[1]['action'][19], 1.1)
        self.assertEqual(results[0]['type'], 'action')

    async def test_bulk_clips_only_gripper_and_audits_exact_original_values(self):
        raw = actions(2)
        raw[0, 0] = 100.0  # No invented workspace clipping.
        raw[0, 9] = -.2
        raw[1, 19] = 1.1
        adapter = FakeAdapter(raw)
        result = await OpenWAMEEJSONServer(adapter).handle_message(observation(return_action_chunk=True))
        self.assertEqual(result['actions'][0][0], 100.0)
        self.assertEqual(result['actions'][0][9], 0.0)
        self.assertEqual(result['actions'][1][19], 1.0)
        report = result['inferenceMetadata']['gripperClipping']
        self.assertEqual(report['valueCount'], 2)
        self.assertEqual(report['entries'][0], {'step': 0, 'index': 9, 'name': 'left_gripper', 'raw': -.2, 'clipped': 0.})
        self.assertFalse(report['cartesianClipping'])
        self.assertEqual(raw[0, 9], -.2)

    async def test_delivery_mode_cannot_change_even_when_buffer_empty(self):
        for bulk_first in (False, True):
            with self.subTest(bulk_first=bulk_first):
                server = OpenWAMEEJSONServer(FakeAdapter(actions(1)))
                await server.handle_message(observation(return_action_chunk=bulk_first))
                bad = await server.handle_message(observation(return_action_chunk=not bulk_first))
                self.assertEqual(bad['code'], 'action_mode_change_requires_reset')
                await server.handle_message({'type': 'reset'})
                good = await server.handle_message(observation(return_action_chunk=not bulk_first))
                self.assertNotEqual(good['type'], 'error')

    async def test_changed_prompt_requires_reset(self):
        server = OpenWAMEEJSONServer(FakeAdapter())
        await server.handle_message(observation(return_action_chunk=True))
        bad = await server.handle_message(observation(prompt='Another task', return_action_chunk=True))
        self.assertEqual(bad['code'], 'obs_validation_error')

    async def test_invalid_input_does_not_reach_model(self):
        adapter = FakeAdapter()
        server = OpenWAMEEJSONServer(adapter)
        for bad in ([], observation(prompt=''), observation(state=[0.] * 14),
                    observation(state=[True] * 20), observation(state=[float('nan')] * 20),
                    observation(images={}), observation(return_action_chunk='true')):
            with self.subTest(bad=bad):
                result = await server.handle_message(bad)
                self.assertEqual(result['type'], 'error')
        self.assertEqual(adapter.predictions, 0)

    async def test_invalid_model_chunks_are_rejected_and_require_reset(self):
        degenerate = actions(2)
        degenerate[1, 6:9] = [1., 0., 0.]
        for bad in (np.zeros((2, 14)), np.zeros((0, 20)), np.ones((2, 20), dtype=bool),
                    np.full((2, 20), np.nan), np.full((2, 20), np.inf),
                    actions(1).tolist(), np.zeros((2, 20)), degenerate):
            with self.subTest(shape=np.shape(bad)):
                adapter = FakeAdapter(bad)
                server = OpenWAMEEJSONServer(adapter)
                result = await server.handle_message(observation(return_action_chunk=True))
                self.assertEqual(result['code'], 'internal_error')
                again = await server.handle_message(observation(return_action_chunk=True))
                self.assertEqual(again['code'], 'reset_required')
                adapter.chunk = actions(1)
                await server.handle_message({'type': 'reset'})
                good = await server.handle_message(observation(return_action_chunk=True))
                self.assertEqual(good['type'], 'action_chunk')

    async def test_ping_stays_responsive_and_reset_serializes_with_prediction(self):
        adapter = FakeAdapter()
        adapter.release = threading.Event()
        server = OpenWAMEEJSONServer(adapter)
        pending = asyncio.create_task(server.handle_message(observation(return_action_chunk=True)))
        while not adapter.entered.is_set():
            await asyncio.sleep(.001)
        reset = asyncio.create_task(server.handle_message({'type': 'reset'}))
        ping = await asyncio.wait_for(server.handle_message({'type': 'ping'}), .1)
        self.assertEqual(ping['type'], 'pong')
        await asyncio.sleep(.01)
        self.assertEqual(adapter.resets, 0)
        adapter.release.set()
        self.assertEqual((await pending)['type'], 'action_chunk')
        self.assertEqual((await reset)['type'], 'reset_ack')
        self.assertEqual(adapter.resets, 1)

    async def test_cancelled_request_keeps_model_lock_until_worker_finishes(self):
        adapter = FakeAdapter()
        adapter.release = threading.Event()
        server = OpenWAMEEJSONServer(adapter)
        pending = asyncio.create_task(server.handle_message(observation(return_action_chunk=True)))
        while not adapter.entered.is_set():
            await asyncio.sleep(.001)
        pending.cancel()
        reset = asyncio.create_task(server.handle_message({'type': 'reset'}))
        await asyncio.sleep(.01)
        self.assertEqual(adapter.resets, 0)
        adapter.release.set()
        with self.assertRaises(asyncio.CancelledError):
            await pending
        self.assertEqual((await reset)['type'], 'reset_ack')

    async def test_metadata_response_is_a_snapshot(self):
        adapter = FakeAdapter()
        server = OpenWAMEEJSONServer(adapter)
        first = await server.handle_message(observation(return_action_chunk=True))
        adapter.last_prediction_metadata['inputPrompt'] = 'mutated'
        self.assertEqual(first['inferenceMetadata']['inputPrompt'], 'Fold the towel.')


class FakeNative:
    def __init__(self, horizon=None, binary=False):
        self.cfg = SimpleNamespace(inference=SimpleNamespace(num_frames=33, denoise_steps=10))
        self.preprocess_calls = self.generate_calls = self.policy_calls = 0
        self.resets = self.shutdowns = 0
        self.raw = actions()
        self.raw[:, 9] = np.linspace(-.2, .8, len(self.raw))
        self._policy = SimpleNamespace(_async=False)
        self._policy._executor = SimpleNamespace(_action_buffer=deque(), inference_horizon=horizon)
        def preprocess(obs):
            self.preprocess_calls += 1
            obs['image'] = 'processed'
            return obs
        self._obs_preprocessor = SimpleNamespace(preprocess=preprocess)
        def predict(obs):
            self.policy_calls += 1
            self.assert_processed = obs['image'] == 'processed'
            buffer = self._policy._executor._action_buffer
            if not buffer:
                self.generate_calls += 1
                buffer.extend(self.raw[:horizon])
            row = np.array(buffer.popleft(), copy=True)
            if binary:
                row[9] = 1.0 if row[9] > .5 else -1.0
            return row
        self._policy.predict_action = predict

    def _init_policy(self):
        pass

    def _ckpt_contract(self):
        return {'representation': 'eef'}

    def reset(self):
        self.resets += 1
        self._policy._executor._action_buffer.clear()

    def shutdown(self):
        self.shutdowns += 1


class NativeAdapterTests(unittest.TestCase):
    def test_full_native_buffer_is_drained_with_one_observation_and_one_inference(self):
        native = FakeNative()
        adapter = OpenWAMChunkAdapter(native, '/mock/ckpt')
        payload = observation()
        before = copy.deepcopy(payload)
        first = adapter.predict(payload)
        np.testing.assert_array_equal(first, native.raw)
        self.assertEqual(payload, before)
        self.assertEqual(native.preprocess_calls, 1)
        self.assertEqual(native.generate_calls, 1)
        self.assertEqual(native.policy_calls, 32)
        self.assertFalse(native._policy._executor._action_buffer)
        adapter.predict(payload)
        self.assertEqual(native.generate_calls, 2)
        self.assertEqual(adapter.metadata['action_horizon'], 32)
        self.assertEqual(adapter.last_prediction_metadata['modelPrompt'], payload['prompt'])

    def test_native_short_horizon_and_final_binary_projection_are_preserved(self):
        native = FakeNative(horizon=3, binary=True)
        result = OpenWAMChunkAdapter(native, '/mock/ckpt').predict(observation())
        self.assertEqual(result.shape, (3, 20))
        self.assertTrue((result[:, 9] == -1.).all())
        self.assertEqual(native.generate_calls, 1)
        self.assertEqual(native.policy_calls, 3)

    def test_async_and_non_eef_native_models_are_rejected(self):
        native = FakeNative()
        native._policy._async = True
        with self.assertRaisesRegex(ValueError, 'synchronous'):
            OpenWAMChunkAdapter(native, '/mock/ckpt')
        native._policy._async = False
        native._ckpt_contract = lambda: {'representation': 'joint'}
        with self.assertRaisesRegex(ValueError, 'eef'):
            OpenWAMChunkAdapter(native, '/mock/ckpt')

    def test_existing_native_buffer_requires_explicit_reset(self):
        native = FakeNative()
        adapter = OpenWAMChunkAdapter(native, '/mock/ckpt')
        native._policy._executor._action_buffer.append(actions(1)[0])
        with self.assertRaisesRegex(RuntimeError, 'empty'):
            adapter.predict(observation())
        adapter.reset()
        adapter.predict(observation())
        self.assertEqual(native.resets, 1)
        adapter.shutdown()
        self.assertEqual(native.shutdowns, 1)


if __name__ == '__main__':
    unittest.main()
