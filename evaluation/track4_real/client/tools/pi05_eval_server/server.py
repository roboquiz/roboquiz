"""Serve one pi0.5 checkpoint through the benchmark JSON WebSocket protocol.

The adapter owns model loading, observation transforms and physical action
conversion. This wrapper serializes inference/reset and returns either single
steps or complete validated chunks. An episode must use one delivery mode.
Importing it loads no model and opens no sockets.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import logging
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np


LOGGER = logging.getLogger(__name__)
CAMERAS = ('head_camera', 'left_wrist_camera', 'right_wrist_camera')
ACTION_CHUNK_PROTOCOL = 'joint14_chunk_v1'
ACTION_DT = 0.1  # Client playback waypoint spacing, not a model-training FPS assertion.


class ObservationError(ValueError):
    pass


def _json_metadata(value: Any) -> dict:
    if not isinstance(value, Mapping):
        raise TypeError('adapter metadata must be an object')
    # A copy also prevents adapter diagnostics changing a previously cached
    # chunk. NaN, numpy objects and other non-JSON metadata are rejected.
    return json.loads(json.dumps(dict(value), allow_nan=False))


def _validate_observation(payload: dict) -> None:
    if not isinstance(payload.get('prompt'), str) or not payload['prompt'].strip():
        raise ObservationError('prompt must be a nonempty string')
    state = payload.get('state')
    if (not isinstance(state, list) or len(state) != 14
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in state)):
        raise ObservationError('state must contain 14 joint/gripper numbers')
    try:
        finite = np.isfinite(np.asarray(state, dtype=np.float64)).all()
    except (ValueError, TypeError, OverflowError) as exc:
        raise ObservationError('state must contain 14 finite numbers') from exc
    if not finite:
        raise ObservationError('state must contain 14 finite numbers')
    images = payload.get('images')
    if not isinstance(images, dict) or any(
            not isinstance(images.get(camera), str) or not images[camera] for camera in CAMERAS):
        raise ObservationError('images must include base64 strings for head_camera and both wrist cameras')


def _validated_chunk(value: Any) -> np.ndarray:
    if (not isinstance(value, np.ndarray) or value.ndim != 2 or value.shape[0] < 1
            or value.shape[1] != 14 or value.dtype.kind not in 'fiu'):
        raise ValueError('adapter must return a nonempty numeric ndarray with shape [T, 14]')
    if not np.isfinite(value).all():
        raise ValueError('adapter returned non-finite joint actions')
    return value.astype(np.float64, copy=True)


def _error(code: str, message: str) -> dict:
    return {'type': 'error', 'code': code, 'message': message}


class Pi05JSONServer:
    def __init__(self, adapter: Any):
        self.adapter = adapter
        self.metadata = _json_metadata(adapter.metadata)
        if self.metadata.get('representation', 'joint') != 'joint' or self.metadata.get('action_dim', 14) != 14:
            raise ValueError('pi0.5 adapter must advertise joint representation and action_dim=14')
        self._lock = asyncio.Lock()
        self._chunk = None
        self._chunk_index = 0
        self._chunk_metadata = {}
        self._episode_prompt = None
        self._episode_action_mode = None
        self._episode_id = 0
        self._inference_index = 0

    def _clear_chunk(self):
        self._chunk = None
        self._chunk_index = 0
        self._chunk_metadata = {}

    async def _adapter_call(self, function, *args):
        future = asyncio.get_running_loop().run_in_executor(None, function, *args)
        try:
            return await asyncio.shield(future)
        except asyncio.CancelledError:
            # Keep the enclosing model lock until an in-flight inference ends.
            # Disconnect/cancellation must not permit reset or a second model
            # call to overlap a still-running worker.
            try:
                await asyncio.shield(future)
            except Exception:
                pass
            raise

    async def handle_message(self, payload: Any) -> dict:
        if not isinstance(payload, dict):
            return _error('obs_validation_error', 'message must be a JSON object')
        message_type = payload.get('type')
        if message_type == 'ping':
            return {**copy.deepcopy(self.metadata), 'type': 'pong', 'representation': 'joint',
                    'action_dim': 14, 'action_space': 'absolute',
                    'action_chunk_protocol': ACTION_CHUNK_PROTOCOL, 'action_dt': ACTION_DT,
                    'action_units': {'joints': 'radians', 'gripper': 'metres'}}
        if message_type not in ('reset', 'obs'):
            return _error('unknown_message_type', f'unsupported message type: {message_type!r}')
        async with self._lock:
            if message_type == 'reset':
                self._clear_chunk()
                self._episode_prompt = None
                self._episode_action_mode = None
                self._inference_index = 0
                try:
                    reset = getattr(self.adapter, 'reset', None)
                    if reset is not None:
                        await self._adapter_call(reset)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    LOGGER.exception('pi0.5 adapter reset failed')
                    return _error('internal_error', str(exc))
                self._episode_id += 1
                return {'type': 'reset_ack', 'episodeId': self._episode_id}
            try:
                _validate_observation(payload)
                return_chunk = payload.get('return_action_chunk', False)
                if not isinstance(return_chunk, bool):
                    raise ObservationError('return_action_chunk must be a boolean')
                if self._episode_prompt is not None and payload['prompt'] != self._episode_prompt:
                    raise ObservationError('prompt changed within an episode; reset before starting another task')
            except ObservationError as exc:
                return _error('obs_validation_error', str(exc))
            mode = 'chunk' if return_chunk else 'single'
            if self._episode_action_mode is not None and mode != self._episode_action_mode:
                return _error('action_mode_change_requires_reset',
                              'action delivery mode changed within an episode; reset before switching single/chunk mode')
            self._episode_action_mode = mode
            if self._chunk is None or self._chunk_index >= len(self._chunk):
                self._clear_chunk()
                try:
                    prediction = await self._adapter_call(self.adapter.predict, payload)
                    chunk = _validated_chunk(prediction)
                    metadata = _json_metadata(self.adapter.last_prediction_metadata)
                except asyncio.CancelledError:
                    self._clear_chunk()
                    raise
                except Exception as exc:
                    self._clear_chunk()
                    LOGGER.exception('pi0.5 inference failed')
                    return _error('internal_error', str(exc))
                self._chunk = chunk
                self._chunk_metadata = metadata
                self._episode_prompt = payload['prompt']
                self._inference_index += 1
            if return_chunk:
                # Delivery transfers the entire chunk to the client. There is
                # no server-side remainder, and the next obs always infers
                # from that new observation. This is not hardware execution
                # acknowledgement; the client owns playback and accounting.
                response = {
                    'type': 'action_chunk', 'actions': self._chunk.tolist(),
                    'representation': 'joint', 'action_dim': 14, 'action_space': 'absolute',
                    'action_units': {'joints': 'radians', 'gripper': 'metres'},
                    'action_chunk_protocol': ACTION_CHUNK_PROTOCOL, 'action_dt': ACTION_DT,
                    'episodeId': self._episode_id, 'inferenceIndex': self._inference_index,
                    'chunkIndex': 0, 'chunkLength': len(self._chunk), 'chunkRemaining': 0,
                    'inferenceMetadata': copy.deepcopy(self._chunk_metadata),
                }
                self._clear_chunk()
                return response
            index = self._chunk_index
            action = self._chunk[index].tolist()
            self._chunk_index += 1
            return {'type': 'action', 'action': action, 'representation': 'joint', 'action_dim': 14,
                    'episodeId': self._episode_id, 'inferenceIndex': self._inference_index,
                    'chunkIndex': index, 'chunkLength': len(self._chunk),
                    'chunkRemaining': len(self._chunk) - self._chunk_index,
                    'inferenceMetadata': copy.deepcopy(self._chunk_metadata)}

    async def handle_connection(self, websocket, *_legacy_path):
        from websockets.exceptions import ConnectionClosed

        try:
            async for raw in websocket:
                try:
                    payload = json.loads(raw, parse_constant=lambda value: (_ for _ in ()).throw(
                        ValueError(f'non-finite JSON constant {value}')))
                except (TypeError, ValueError, UnicodeDecodeError) as exc:
                    response = _error('obs_validation_error', f'invalid JSON: {exc}')
                else:
                    response = await self.handle_message(payload)
                await websocket.send(json.dumps(response, ensure_ascii=False, allow_nan=False))
        except ConnectionClosed as exc:
            # Legacy clients close their TCP connection after each response.
            # Only websocket closure is quiet; model and programming errors
            # retain their existing reporting/propagation paths.
            LOGGER.debug('pi0.5 websocket connection closed: %s', exc)


async def serve(adapter, host: str, port: int):
    import websockets

    server = Pi05JSONServer(adapter)
    async with websockets.serve(server.handle_connection, host, port, max_size=None,
                                max_queue=1, compression=None, ping_interval=None):
        LOGGER.info('pi0.5 JSON server listening on %s:%s metadata=%s', host, port, server.metadata)
        await asyncio.Future()


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=8849)
    parser.add_argument('--openpi-root', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--config-name', default='pi05_robomind_real3_full')
    parser.add_argument('--asset-id', choices=('robomind_real3_train1500', 'robomind_songling3'),
                        help='checkpoint-local normalization asset ID used by training')
    parser.add_argument('--num-inference-steps', type=int, default=10)
    parser.add_argument('--protocol', choices=('json', 'xpolicylab'), default='json')
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.protocol == 'xpolicylab' and args.host not in {'127.0.0.1', '::1', 'localhost'}:
        parser.error('XPolicyLab transport requires a loopback --host')
    if not 1 <= args.port <= 65535:
        parser.error('--port must be between 1 and 65535')
    if args.num_inference_steps <= 0:
        parser.error('--num-inference-steps must be positive')
    if __package__ in (None, ''):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    # No model/dependency import occurs before CLI validation (including help).
    from tools.pi05_eval_server.adapter import Pi05Adapter

    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    adapter = Pi05Adapter(openpi_root=args.openpi_root, checkpoint=args.checkpoint,
                          config_name=args.config_name, num_inference_steps=args.num_inference_steps,
                          asset_id=args.asset_id)
    try:
        if args.protocol == 'xpolicylab':
            from tools.pi05_eval_server.xpolicylab import serve_xpolicylab

            asyncio.run(serve_xpolicylab(adapter, args.host, args.port))
        else:
            asyncio.run(serve(adapter, args.host, args.port))
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
