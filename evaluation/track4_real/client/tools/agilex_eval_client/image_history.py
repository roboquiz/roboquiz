"""Timestamped camera history for policies that explicitly request it.

No ROS imports or image synthesis. Frames are sampled at or before the requested
physical monotonic time. Only times before the first observed frame may repeat
that first frame, matching an episode-start history boundary.
"""
from collections import deque
import math
import threading
import time

PROTOCOL = 'rgb_time_history_v1'
CAMERAS = {'head': 'head_camera', 'left_wrist': 'left_wrist_camera',
           'right_wrist': 'right_wrist_camera'}


class CameraHistory:
    def __init__(self, *, episode_id, frames=6, interval=20/30, max_error=.2,
                 freshness=.5, clock=time.monotonic):
        if type(episode_id) is not int or episode_id < 1:
            raise ValueError('image history requires a positive reset episode ID')
        if frames != 6 or not math.isclose(interval, 20/30):
            raise ValueError('only the audited six-frame HyVLA history is supported')
        self.episode_id = episode_id
        self.frames, self.interval = frames, float(interval)
        self.max_error, self.freshness, self.clock = max_error, freshness, clock
        self.origin = clock()
        self.retention = (frames-1)*interval + max_error + 1.
        self.rows = {name: deque() for name in CAMERAS}
        self.first = {}
        self.condition = threading.Condition()
        self.error = None

    def append(self, camera, data, *, captured=None, source_stamp=None):
        captured = self.clock() if captured is None else float(captured)
        if camera not in self.rows or not math.isfinite(captured) or not data:
            raise ValueError('invalid camera history frame')
        row = {'time': captured-self.origin, 'data': bytes(data), 'sourceStampSec': source_stamp}
        with self.condition:
            if row['time'] < 0 or (self.rows[camera] and row['time'] <= self.rows[camera][-1]['time']):
                return  # Never reorder repeated/out-of-order callback arrival times.
            self.first.setdefault(camera, row)
            self.rows[camera].append(row)
            cutoff = row['time']-self.retention
            while len(self.rows[camera]) > 1 and self.rows[camera][1]['time'] < cutoff:
                self.rows[camera].popleft()
            self.condition.notify_all()

    def snapshot(self, encoder, timeout=2.):
        deadline = self.clock()+timeout
        with self.condition:
            while not all(self.rows.values()):
                remaining = deadline-self.clock()
                if remaining <= 0:
                    raise RuntimeError('timed out waiting for all three history camera streams')
                self.condition.wait(min(.1, remaining))
            now = self.clock()-self.origin
            if any(now-rows[-1]['time'] > self.freshness for rows in self.rows.values()):
                raise RuntimeError('camera history current frame is stale')
            reference = min(rows[-1]['time'] for rows in self.rows.values())
            selected = {}
            first_times = {}
            for camera, rows in self.rows.items():
                first = self.first[camera]
                first_times[CAMERAS[camera]] = first['time']
                chosen = []
                for index in range(self.frames):
                    target = reference-(self.frames-1-index)*self.interval
                    padding = target < first['time']
                    if padding:
                        row = first
                    else:
                        row = next((r for r in reversed(rows) if r['time'] <= target+1e-9), None)
                        if row is None or target-row['time'] > self.max_error:
                            raise RuntimeError(f'{camera} history has a missing frame near {target:.3f}s')
                    chosen.append((row.copy(), target, padding))
                selected[camera] = chosen
        # Encode outside the callback lock. Repeated startup frames share data.
        encoded = {}
        history = {'protocol': PROTOCOL, 'episodeId': self.episode_id,
                   'clock': 'client_monotonic_elapsed_seconds', 'referenceTimeSec': reference,
                   'intervalSec': self.interval, 'firstFrameTimeSec': first_times, 'frames': {}}
        current = {}
        for camera, chosen in selected.items():
            wire_camera = CAMERAS[camera]
            history['frames'][wire_camera] = []
            for row, target, padding in chosen:
                key = (camera, row['time'])
                if key not in encoded:
                    encoded[key] = encoder(row['data'], camera)
                history['frames'][wire_camera].append({
                    'image': encoded[key], 'capturedTimeSec': row['time'],
                    'targetTimeSec': target, 'firstFramePadding': padding,
                    'sourceStampSec': row['sourceStampSec']})
            current[camera] = history['frames'][wire_camera][-1]['image']
        return current, history


def augment_policy_payload(reader, payload):
    """Opt in only when a real reader has a handshake-configured history."""
    attach = getattr(reader, 'attach_policy_history', None)
    return attach(payload) if callable(attach) else payload
