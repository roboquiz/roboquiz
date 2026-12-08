"""Strict single-step / full EE20 chunk WebSocket delivery for OpenWAM.

No ROS imports or actuator access. ``action_dt`` is client waypoint timing,
not an assertion about the checkpoint training FPS. Raw legacy single-step
gripper values are retained; bulk delivery clips gripper only to the same
normalized bounds used by the existing Piper adapter and records the changes.
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import json
import logging
import math
from pathlib import Path
import sys
import time
from typing import Mapping

import numpy as np


LOGGER = logging.getLogger(__name__)
ACTION_CHUNK_PROTOCOL = 'eef20_chunk_v1'
ACTION_UNITS = {'position': 'metres', 'rotation': 'rot6d', 'gripper': 'normalized'}
MAX_MESSAGE_BYTES = 32 * 1024 * 1024


def _metadata(value):
    if not isinstance(value, Mapping):
        raise ValueError('adapter metadata must be a JSON object')
    return json.loads(json.dumps(dict(value), allow_nan=False))


def _validate_observation(payload):
    if not isinstance(payload.get('prompt'), str) or not payload['prompt'].strip():
        raise ValueError('prompt must be a nonempty string')
    state = payload.get('state')
    if (not isinstance(state, list) or len(state) != 20
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in state)):
        raise ValueError('state must contain 20 numeric EEF values')
    if not np.isfinite(np.asarray(state, dtype=np.float64)).all():
        raise ValueError('state must contain 20 finite EEF values')
    images = payload.get('images')
    if not isinstance(images, dict) or not isinstance(images.get('head_camera'), str) or not images['head_camera']:
        raise ValueError('images.head_camera must be a nonempty base64 image string')
    if not isinstance(payload.get('return_action_chunk', False), bool):
        raise ValueError('return_action_chunk must be boolean')


def _validated_chunk(value):
    if (not isinstance(value, np.ndarray) or value.ndim != 2 or not 1 <= len(value) <= 1000
            or value.shape[1] != 20 or value.dtype.kind not in 'fiu'):
        raise ValueError('adapter must return a nonempty numeric ndarray [T,20], T <= 1000')
    chunk = value.astype(np.float64, copy=True)
    if not np.isfinite(chunk).all():
        raise ValueError('adapter returned non-finite EEF actions')
    # Rot6d need not be orthonormal: the established conversion normalizes its
    # two columns. But zero or parallel columns cannot define a rotation.
    for offset in (0, 10):
        a = chunk[:, offset + 3:offset + 6]
        b = chunk[:, offset + 6:offset + 9]
        a_scale = np.max(np.abs(a), axis=1)
        b_scale = np.max(np.abs(b), axis=1)
        if np.any(a_scale < 1e-8) or np.any(b_scale < 1e-8):
            raise ValueError('adapter returned degenerate rot6d columns')
        an = a / a_scale[:, None]
        bn = b / b_scale[:, None]
        an /= np.linalg.norm(an, axis=1)[:, None]
        bn /= np.linalg.norm(bn, axis=1)[:, None]
        residual = bn - np.sum(an * bn, axis=1)[:, None] * an
        if np.any(np.linalg.norm(residual, axis=1) < 1e-8):
            raise ValueError('adapter returned parallel rot6d columns')
    return chunk


def _bulk_grippers(chunk):
    bounded = chunk.copy()
    entries = []
    for index, name in ((9, 'left_gripper'), (19, 'right_gripper')):
        bounded[:, index] = np.clip(chunk[:, index], 0.0, 1.0)
        for step in np.flatnonzero(bounded[:, index] != chunk[:, index]):
            entries.append({'step': int(step), 'index': index, 'name': name,
                            'raw': float(chunk[step, index]), 'clipped': float(bounded[step, index])})
    return bounded, {'applied': bool(entries), 'valueCount': len(entries), 'entries': entries,
                     'source': 'existing eef20_to_poscmd normalized gripper bounds [0,1]',
                     'cartesianClipping': False}


def _error(code, message):
    return {'type': 'error', 'code': code, 'message': str(message)}


class OpenWAMEEJSONServer:
    def __init__(self, adapter, action_dt=.1):
        self.adapter = adapter
        self.metadata = _metadata(adapter.metadata)
        if (self.metadata.get('representation') != 'eef' or self.metadata.get('action_dim') != 20
                or self.metadata.get('action_frame') != 'per_arm_base'):
            raise ValueError('adapter must advertise EEF20 in per_arm_base coordinates')
        if isinstance(action_dt, bool) or not isinstance(action_dt, (int, float)) or not math.isfinite(action_dt) or action_dt <= 0:
            raise ValueError('action_dt must be positive and finite')
        self.action_dt = float(action_dt)
        self._lock = asyncio.Lock()
        self._episode_id = 0
        self._episode_prompt = None
        self._episode_mode = None
        self._inference_index = 0
        self._request_count = 0
        self._reset_required = False
        self._clear_chunk()

    def _clear_chunk(self):
        self._chunk = None
        self._chunk_index = 0
        self._chunk_metadata = {}

    def _contract(self):
        return {'representation': 'eef', 'action_dim': 20, 'action_space': 'absolute',
                'action_chunk_protocol': ACTION_CHUNK_PROTOCOL, 'action_dt': self.action_dt,
                'action_frame': 'per_arm_base', 'action_units': copy.deepcopy(ACTION_UNITS)}

    async def _adapter_call(self, function, *args):
        future = asyncio.get_running_loop().run_in_executor(None, function, *args)
        try:
            return await asyncio.shield(future)
        except asyncio.CancelledError:
            # An in-flight model worker must finish before reset or another
            # model request acquires the enclosing lock.
            try:
                await asyncio.shield(future)
            except Exception:
                pass
            raise

    async def handle_message(self, payload):
        if not isinstance(payload, dict):
            return _error('obs_validation_error', 'message must be a JSON object')
        kind = payload.get('type', 'obs')
        if kind == 'ping':
            return {**copy.deepcopy(self.metadata), **self._contract(), 'type': 'pong'}
        if kind not in ('reset', 'obs'):
            return _error('unknown_message_type', f'unsupported message type: {kind!r}')
        async with self._lock:
            if kind == 'reset':
                self._clear_chunk()
                self._episode_prompt = self._episode_mode = None
                self._inference_index = self._request_count = 0
                self._reset_required = True
                try:
                    await self._adapter_call(self.adapter.reset)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    LOGGER.exception('OpenWAM reset failed')
                    return _error('internal_error', exc)
                self._episode_id += 1
                self._reset_required = False
                return {'type': 'reset_ack', 'episodeId': self._episode_id}
            try:
                _validate_observation(payload)
                if self._episode_prompt is not None and payload['prompt'] != self._episode_prompt:
                    raise ValueError('prompt changed within episode; reset first')
            except (ValueError, TypeError, OverflowError) as exc:
                return _error('obs_validation_error', exc)
            if self._reset_required:
                return _error('reset_required', 'previous inference failed or was cancelled; reset first')
            mode = 'chunk' if payload.get('return_action_chunk', False) else 'single'
            if self._episode_mode is not None and mode != self._episode_mode:
                return _error('action_mode_change_requires_reset', 'reset before switching single/chunk delivery')
            self._episode_mode = mode
            t0 = time.monotonic()
            if self._chunk is None or self._chunk_index >= len(self._chunk):
                self._clear_chunk()
                self._reset_required = True
                try:
                    chunk = _validated_chunk(await self._adapter_call(self.adapter.predict, payload))
                    metadata = _metadata(self.adapter.last_prediction_metadata)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    LOGGER.exception('OpenWAM inference failed')
                    return _error('internal_error', exc)
                self._reset_required = False
                self._chunk, self._chunk_metadata = chunk, metadata
                self._episode_prompt = payload['prompt']
                self._inference_index += 1
            self._request_count += 1
            common = {'episodeId': self._episode_id, 'inferenceIndex': self._inference_index,
                      'step': self._request_count, 'latency_ms': round((time.monotonic() - t0) * 1000, 2)}
            if mode == 'chunk':
                bounded, clipping = _bulk_grippers(self._chunk)
                metadata = {**copy.deepcopy(self._chunk_metadata), 'gripperClipping': clipping}
                result = {**common, **self._contract(), 'type': 'action_chunk', 'actions': bounded.tolist(),
                          'chunkIndex': 0, 'chunkLength': len(bounded), 'chunkRemaining': 0,
                          'inferenceMetadata': metadata}
                self._clear_chunk()
                return result
            index = self._chunk_index
            self._chunk_index += 1
            # Preserve legacy raw EEF values. The old client applies its same
            # clip-to-open-range conversion immediately before PosCmd.
            return {**common, 'type': 'action', 'action': self._chunk[index].tolist(),
                    'representation': 'eef', 'action_dim': 20,
                    'chunkIndex': index, 'chunkLength': len(self._chunk),
                    'chunkRemaining': len(self._chunk) - self._chunk_index,
                    'inferenceMetadata': copy.deepcopy(self._chunk_metadata)}

    async def handle_connection(self, websocket, *_legacy_path):
        from websockets.exceptions import ConnectionClosed
        try:
            async for raw in websocket:
                try:
                    payload = json.loads(raw, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
                except (ValueError, TypeError, UnicodeDecodeError) as exc:
                    result = _error('obs_validation_error', f'invalid JSON: {exc}')
                else:
                    result = await self.handle_message(payload)
                await websocket.send(json.dumps(result, ensure_ascii=False, allow_nan=False))
        except ConnectionClosed:
            LOGGER.debug('OpenWAM client connection closed')


async def serve(adapter, host, port, action_dt=.1):
    import websockets
    server = OpenWAMEEJSONServer(adapter, action_dt)
    async with websockets.serve(server.handle_connection, host, port, max_size=MAX_MESSAGE_BYTES,
                                max_queue=1, compression=None, ping_interval=None):
        LOGGER.info('OpenWAM EE chunk server listening %s:%s metadata=%s', host, port, server.metadata)
        await asyncio.Future()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--openwam-root', required=True)
    parser.add_argument('--ckpt-dir', required=True)
    parser.add_argument('--ckpt-name')
    parser.add_argument('--config')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8848)
    parser.add_argument('--action-dt', type=float, default=.1)
    args = parser.parse_args(argv)
    if not math.isfinite(args.action_dt) or args.action_dt <= 0:
        parser.error('--action-dt must be positive and finite')
    source = Path(args.openwam_root).resolve()
    sys.path[:0] = [str(source), str(source / 'third_party')]
    from openwam.deploy.server import _load_deploy_yaml, build_server_from_config
    from .adapter import OpenWAMChunkAdapter
    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(name)s: %(message)s')
    cfg = _load_deploy_yaml(args.config)
    native = build_server_from_config(cfg, args.ckpt_dir, args.device, args.ckpt_name)
    adapter = OpenWAMChunkAdapter(native, args.ckpt_dir)
    # A model-menu selection identifies one exact weight file. Directory-only
    # metadata cannot distinguish checkpoints from the same training run.
    if args.ckpt_name:
        selected_checkpoint = str((Path(args.ckpt_dir) / args.ckpt_name).resolve())
        adapter.metadata['checkpoint_dir'] = adapter.metadata['checkpoint']
        adapter.metadata['checkpoint'] = selected_checkpoint
        adapter.metadata['checkpoint_file'] = selected_checkpoint
    try:
        asyncio.run(serve(adapter, args.host, args.port, args.action_dt))
    finally:
        adapter.shutdown()


if __name__ == '__main__':
    main()
