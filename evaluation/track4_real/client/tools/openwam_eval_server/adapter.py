"""Reuse OpenWAM's native preprocessing, engine and synchronous executor.

The native policy already generates a complete trajectory and buffers it.
This adapter drains that executable trajectory through ``predict_action`` so
the policy's final binary projection is preserved. No second model is loaded,
no action coordinate is remapped, and no robot command is published here.
"""
from __future__ import annotations

from collections import deque
import copy
import hashlib
from pathlib import Path

import numpy as np


def _select(value, key, default=None):
    for part in key.split('.'):
        value = value.get(part, default) if isinstance(value, dict) else getattr(value, part, default)
        if value is None:
            return default
    return value


class OpenWAMChunkAdapter:
    def __init__(self, native_server, checkpoint: str):
        self.native = native_server
        native_server._init_policy()
        self.policy = native_server._policy
        self.executor = self.policy._executor
        if getattr(self.policy, '_async', True) is not False:
            raise ValueError('EE chunk delivery requires the native synchronous executor')
        if not isinstance(getattr(self.executor, '_action_buffer', None), deque):
            raise ValueError('native synchronous action deque is unavailable')
        contract = native_server._ckpt_contract()
        if contract.get('representation') != 'eef':
            raise ValueError('OpenWAM checkpoint must explicitly advertise eef representation')
        frames = _select(native_server.cfg, 'inference.num_frames')
        horizon = getattr(self.executor, 'inference_horizon', None)
        self.metadata = {
            **copy.deepcopy(contract), 'model_name': 'openwam',
            'checkpoint': str(Path(checkpoint).resolve()),
            'representation': 'eef', 'action_dim': 20,
            'action_frame': 'per_arm_base',
            'action_frame_source': 'Agilex native per-arm EEF state/action contract; no world-frame conversion',
            'inference_mode': 'sync', 'inference_horizon': horizon,
            'action_horizon': int(frames) - 1 if frames is not None else None,
            'num_inference_steps': _select(native_server.cfg, 'inference.denoise_steps'),
            'promptPrefix': '',
            'gripperSemantics': 'normalized_opening_0_to_1; Piper opening = clip(value,0,1)*0.08m',
        }
        self.last_prediction_metadata = {}

    def predict(self, payload):
        if self.executor._action_buffer:
            raise RuntimeError('native action buffer must be empty before a new chunk; reset required')
        # Native preprocess mutates obs. Preserve the caller's JSON and the
        # exact prompt/state used for trace metadata.
        obs = self.native._obs_preprocessor.preprocess(copy.deepcopy(payload))
        first = self.policy.predict_action(obs)
        remaining = len(self.executor._action_buffer)
        if remaining > 999:
            self.reset()
            raise ValueError('native executable chunk exceeds 1000 actions')
        rows = [first]
        # Remaining rows are read from this same generated buffer, with the
        # same conditions. Never make the extra empty-buffer call that would
        # infer a second chunk from stale images.
        for _ in range(remaining):
            if not self.executor._action_buffer:
                raise RuntimeError('native buffer changed while draining a chunk')
            rows.append(self.policy.predict_action(obs))
        if self.executor._action_buffer:
            raise RuntimeError('native buffer was not fully drained')
        actions = np.asarray(rows)
        self.last_prediction_metadata = {
            'inputPrompt': payload['prompt'], 'modelPrompt': payload['prompt'],
            'instructionSha256': hashlib.sha256(payload['prompt'].encode()).hexdigest(),
            'wireActionShape': list(actions.shape),
            'executableChunkLength': len(rows),
            'inferenceHorizon': getattr(self.executor, 'inference_horizon', None),
            'nativePolicyProjectionPreserved': True,
            'observationPreprocessedOnce': True,
            'actionFrame': 'per_arm_base',
            'cartesianClipping': False,
        }
        return actions

    def reset(self):
        self.native.reset()
        self.last_prediction_metadata = {}

    def shutdown(self):
        self.native.shutdown()
