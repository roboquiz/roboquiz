"""FastWAM metadata -> JSON service -> real Client playback, without robot IO.

Only heavyweight weight loading and inference are stubbed. Metadata is built by
the production adapter constructor, then crosses the production server and
Client contract checks before the actual interpolator consumes it.
"""
import asyncio
import copy
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from contextlib import redirect_stdout

import numpy as np

from tools.agilex_eval_client.chunk_playback import execute_chunked_rollout
from tools.agilex_eval_client.client import ActionContractError, OpenWAMAgilexClient
from tools.fastwam_eval_server.adapter import FastWAMAdapter, convert_actions
from tools.pi05_eval_server.adapter import WIRE_INDICES
from tools.pi05_eval_server.server import Pi05JSONServer


class LoopbackTransport:
    """JSON round-trips through the real server without opening any socket."""

    def __init__(self, adapter):
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        self.server = Pi05JSONServer(adapter)

    def request(self, payload):
        result = self.loop.run_until_complete(
            self.server.handle_message(json.loads(json.dumps(payload))))
        return json.loads(json.dumps(result, allow_nan=False))

    def ping(self):
        return self.request({'type': 'ping'})

    def reset(self):
        return self.request({'type': 'reset'})

    def predict(self, payload):
        return self.request({**payload, 'type': 'obs'})

    def close(self):
        if not self.loop.is_closed():
            self.loop.run_until_complete(self.loop.shutdown_asyncgens())
            self.loop.close()
            asyncio.set_event_loop(None)


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class FastWAMClientContractTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        for name in ('checkpoint.pt', 'config.yaml', 'vae_full_state.pt'):
            (root / name).write_bytes(b'test-only weight loader fixture')
        stats = {name: ([1.] if name.endswith('std') else [0.]) * 16
                 for name in ('state_mean', 'state_std', 'action_mean', 'action_std')}
        (root / 'stats.json').write_text(json.dumps(stats))
        config = SimpleNamespace(
            model=SimpleNamespace(proprio_dim=16, tokenizer_max_len=128,
                                  action_dit_config=SimpleNamespace(action_dim=16)),
            data=SimpleNamespace(train=SimpleNamespace(video_size=[384, 320])))
        torch = ModuleType('torch')
        torch.bfloat16 = 'test-bfloat16'
        torch.load = Mock(side_effect=[{'mot': {}, 'proprio_encoder': {}, 'step': 1000}, {}])
        hydra = ModuleType('hydra')
        hydra.utils = ModuleType('hydra.utils')
        hydra.utils.instantiate = Mock(return_value=Mock())
        omegaconf = ModuleType('omegaconf')
        omegaconf.OmegaConf = SimpleNamespace(load=Mock(return_value=config))
        modules = {'torch': torch, 'hydra': hydra, 'hydra.utils': hydra.utils,
                   'omegaconf': omegaconf}
        # Keep the constructor's source-path/environment adjustments local to
        # this test; no actual torch model, training assets or ROS are loaded.
        with patch.dict(sys.modules, modules), patch.dict(os.environ), patch.object(sys, 'path', list(sys.path)):
            self.adapter = FastWAMAdapter(
                source=root, checkpoint=root / 'checkpoint.pt', config=root / 'config.yaml',
                stats=root / 'stats.json', pretrained_base=root, fastwam_assets=root)
        self.state = ([.1, -.0005, -.5, 0., .1, 0., .03]
                      + [.1, .2, -.5, 0., .1, 0., .03])
        self.native = np.zeros((32, 16), dtype=np.float32)
        self.native[:, WIRE_INDICES] = np.asarray(self.state, np.float32)
        self.native[:, 0] += np.arange(32) * .002
        self.native[:, 1] = -.002  # Real conversion clips this to Piper J2=0.
        self.native[16:, 7] = .04

        def infer(_payload):
            actions, diagnostics = convert_actions(self.native, self.adapter.statistics)
            self.adapter.last_prediction_metadata = diagnostics
            return actions

        self.adapter.predict = Mock(side_effect=infer)
        self.reader = SimpleNamespace(read=lambda mode: (
            {'head': 'head', 'left_wrist': 'left', 'right_wrist': 'right'}, copy.deepcopy(self.state)))

    def client(self):
        client = OpenWAMAgilexClient('ws://offline.invalid', action_interface='joint')
        client.transport = LoopbackTransport(self.adapter)
        self.addCleanup(client.close)
        client.open()
        client.reset()
        return client

    def execute(self, client, trace, commands):
        clock = Clock()
        with redirect_stdout(io.StringIO()):
            completed = execute_chunked_rollout(
                client, self.reader, None, trace, commands,
                instruction='Fold the towel in half twice.', max_steps=32,
                control_frequency=10, interp_factor=5, blend_steps=20,
                initial_blend_steps=100, clock=clock, wall=clock, sleep=clock.sleep)
        return completed, clock.now

    def test_adapter_ping_supports_complete_interpolated_client_chunk(self):
        client = self.client()
        # Saturate the actual conversion in both directions. Its physical
        # clipping and the advertised handshake must describe the same range.
        extremes, _ = convert_actions(np.array([[-100.] * 16, [100.] * 16]), self.adapter.statistics)
        np.testing.assert_allclose(client.server_metadata['clipLower'], extremes[0], atol=1e-7)
        np.testing.assert_allclose(client.server_metadata['clipUpper'], extremes[1], atol=1e-7)
        self.assertTrue(client.server_metadata['clipSource'])
        trace, commands = io.StringIO(), io.StringIO()
        completed, elapsed = self.execute(client, trace, commands)
        records = [json.loads(line) for line in trace.getvalue().splitlines()]
        command_rows = [json.loads(line) for line in commands.getvalue().splitlines()]
        self.assertEqual(completed, 32)
        self.assertEqual(len(records), 32)
        self.assertEqual(len(command_rows), 255)
        self.assertAlmostEqual(elapsed, 5.1)
        self.assertEqual(records[0]['trajectory']['startTarget'][1], 0.)
        self.assertEqual(self.adapter.predict.call_count, 1)
        self.assertEqual(client.last_response['chunkRemaining'], 0)
        expected, _ = convert_actions(self.native, self.adapter.statistics)
        np.testing.assert_array_equal(command_rows[-1]['action'], expected[-1])
        self.assertTrue(all(not row['commandPairPublished'] for row in command_rows))

    def test_missing_advertised_bound_fails_before_first_command_sample(self):
        for missing in ('clipLower', 'clipUpper'):
            with self.subTest(missing=missing):
                original = self.adapter.metadata.pop(missing)
                client = None
                try:
                    client = self.client()
                    trace, commands = io.StringIO(), io.StringIO()
                    with self.assertRaisesRegex(ActionContractError, 'requires explicit physical joint bounds'):
                        self.execute(client, trace, commands)
                    failure = json.loads(trace.getvalue().splitlines()[-1])
                    self.assertEqual(failure['completedCommandSamples'], 0)
                    self.assertEqual(failure['completedModelSteps'], 0)
                    self.assertEqual(commands.getvalue(), '')
                finally:
                    self.adapter.metadata[missing] = original
                    if client is not None:
                        client.close()


if __name__ == '__main__':
    unittest.main()
