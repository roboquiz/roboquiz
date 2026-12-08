"""HyVLA six-frame real-camera history validation and native forward pass."""
import base64
import io
import math
import numpy as np
from PIL import Image
from .audit import CAMERAS, initial_batch
from .adapter import relative_to_absolute, posquat16_to_wire

HISTORY_REQUIREMENT = {'protocol': 'rgb_time_history_v1', 'frames': 6,
    'interval_sec': 20/30, 'max_sample_error_sec': .2, 'freshness_sec': .5,
    'camera_order': list(CAMERAS), 'time_basis': 'physical_client_monotonic_time',
    'initial_padding': 'repeat first observed frame only before episode observation begins'}


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'invalid history {name}')
    return float(value)


def validate_history(observation, expected_episode):
    history = observation.get('observation_history')
    if not isinstance(history, dict) or history.get('protocol') != HISTORY_REQUIREMENT['protocol']:
        raise ValueError('HyVLA requires actual timestamped six-frame observation_history')
    if type(history.get('episodeId')) is not int or history['episodeId'] != expected_episode:
        raise ValueError('camera history belongs to another reset episode')
    if history.get('clock') != 'client_monotonic_elapsed_seconds':
        raise ValueError('unsupported history clock')
    reference = _number(history.get('referenceTimeSec'), 'referenceTimeSec')
    interval = _number(history.get('intervalSec'), 'intervalSec')
    if reference < 0 or not math.isclose(interval, 20/30, abs_tol=1e-8):
        raise ValueError('history needs six real frames spaced20/30 physical seconds')
    frames, firsts = history.get('frames'), history.get('firstFrameTimeSec')
    if not isinstance(frames, dict) or set(frames) != set(CAMERAS) or not isinstance(firsts, dict):
        raise ValueError('history requires the three trained cameras')
    for camera in CAMERAS:
        rows = frames[camera]
        if not isinstance(rows, list) or len(rows) != 6:
            raise ValueError(f'{camera} history requires exactly six frames')
        first = _number(firsts.get(camera), 'firstFrameTimeSec')
        if not 0 <= first <= reference+.2:
            raise ValueError('invalid first camera timestamp')
        previous = -math.inf
        for i, row in enumerate(rows):
            if not isinstance(row, dict) or not isinstance(row.get('image'), str) or not row['image']:
                raise ValueError('history frame image is missing')
            captured = _number(row.get('capturedTimeSec'), 'capturedTimeSec')
            target = _number(row.get('targetTimeSec'), 'targetTimeSec')
            if abs(target-(reference-(5-i)*interval)) > 1e-6:
                raise ValueError('history target timestamps do not match trained sampling order')
            padding = row.get('firstFramePadding')
            if type(padding) is not bool or captured < previous or captured < first-1e-8:
                raise ValueError('history is not chronological')
            if padding:
                if target >= first or abs(captured-first) > 1e-6:
                    raise ValueError('history repetition is allowed only before first observed frame')
            elif captured > target+1e-8 or target-captured > .2+1e-8:
                raise ValueError('missing or future camera history frame')
            previous = captured
        if observation['images'].get(camera) != rows[-1]['image']:
            raise ValueError('current camera image must equal final history frame')
    # Metadata contains timing/provenance only, never duplicates base64 in traces.
    result = {key: value for key, value in history.items() if key != 'frames'}
    result['frames'] = {camera: [{k:v for k,v in row.items() if k != 'image'} for row in rows]
                       for camera, rows in frames.items()}
    return result


def predict_online(policy, observation, stats, device):
    import time
    import torch
    from torchvision import transforms
    feed, initial, sizes = initial_batch(observation, stats)
    for camera, key in CAMERAS.items():
        tensors = []
        cache = {}
        for row in observation['observation_history']['frames'][camera]:
            blob = row['image']
            if blob not in cache:
                with Image.open(io.BytesIO(base64.b64decode(blob, validate=True))) as im:
                    rgb = transforms.Resize(224)(im.convert('RGB'))
                    cache[blob] = torch.from_numpy(np.array(rgb)).permute(2,0,1).float()/255.
            tensors.append(cache[blob])
        feed[key] = torch.stack(tensors).unsqueeze(0)
    feed = {k:v.to(device,dtype=torch.bfloat16) if torch.is_tensor(v) else v for k,v in feed.items()}
    # Full observed history is supplied every request. Empty the action queue
    # before native select_action so an unused previous suffix cannot be reused.
    policy._action_queue.clear()
    started = time.monotonic()
    with torch.inference_mode():
        first = policy.select_action(feed)
        rows = [first]+list(policy._action_queue)
        policy._action_queue.clear()
        normalized = torch.cat(rows,dim=0).float().cpu().numpy()
    if normalized.shape != (25,20) or not np.isfinite(normalized).all():
        raise ValueError(f'invalid native HyVLA action chunk {normalized.shape}')
    relative = normalized*(stats['action_std']+1e-8)+stats['action_mean']
    native = relative_to_absolute(relative,initial)
    return {'wire':posquat16_to_wire(native), 'inferenceSec':time.monotonic()-started,
            'inputCameraSizes':sizes}
