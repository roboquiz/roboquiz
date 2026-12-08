"""Preserve extra sensor arrays from the existing single observation read."""

from __future__ import annotations

from functools import wraps
import io
import math
from pathlib import Path

import numpy as np

from ..storage import write_bytes_new


CHANNELS = frozenset(
    (
        "depth",
        "distance_to_camera",
        "distance_to_image_plane",
        "instance_segmentation",
        "instance_id_segmentation",
        "instance_segmentation_fast",
        "instance_id_segmentation_fast",
        "semantic_segmentation",
        "normals",
        "motion_vectors",
    )
)
_ABSENT = object()


def _metadata(value, depth=0):
    if depth > 20:
        raise TypeError("Sensor metadata nesting exceeds its capture contract")
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if isinstance(value, dict) and all(type(k) in (str, int) for k in value):
        return {str(k): _metadata(v, depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_metadata(v, depth + 1) for v in value]
    raise TypeError("Sensor metadata must contain explicit JSON values")


class RawObservationTap:
    """A scoped instance wrapper; no additional sensor, render or physics call.

    RGB is already stored by the pinned native session. Extra channels are
    captured only when they were actually present in that same native packet;
    this does not enable or fabricate depth/segmentation channels.
    """

    def __init__(self, env):
        self.env = env
        self.calls = 0
        self.channels = []

    def __enter__(self):
        self.original = self.env.get_obs
        self.override = vars(self.env).get("get_obs", _ABSENT)

        @wraps(self.original)
        def observed(*args, **kwargs):
            self.calls += 1
            raw = self.original(*args, **kwargs)
            self._capture(raw)
            return raw

        self.env.get_obs = observed
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if self.override is _ABSENT:
            del self.env.get_obs
        else:
            self.env.get_obs = self.override
        if exc_type is None and self.calls != 1:
            raise ValueError("Native observation capture requires exactly one read")
        return False

    def _capture(self, raw):
        vision = raw.get("vision", {})
        if not isinstance(vision, dict):
            raise ValueError("Native vision packet must be a mapping")
        for camera, sensors in sorted(vision.items()):
            if not isinstance(camera, str) or not isinstance(sensors, dict):
                continue
            for channel in sorted(CHANNELS.intersection(sensors)):
                value = sensors[channel]
                info, info_status = None, "absent"
                if isinstance(value, dict):
                    if "info" in value:
                        try:
                            info = _metadata(value["info"])
                            info_status = "captured"
                        except TypeError:
                            info_status = "unsupported_metadata_type"
                    value = value.get("data")
                if hasattr(value, "detach"):
                    value = value.detach().cpu().numpy()
                data = np.array(value, copy=True)
                if data.dtype.kind not in "buif" or not data.size:
                    raise ValueError("Extra sensor channel must be a numeric array")
                self.channels.append(
                    (camera, channel, data, dict(info=info, info_status=info_status))
                )

    def save(self, root, episode_id, step_id):
        if not self.channels:
            return []
        if type(step_id) is not int or step_id < 0:
            raise ValueError("Invalid native sensor step")
        payload = io.BytesIO()
        np.savez_compressed(
            payload,
            **{f"sensor_{i:03d}": row[2] for i, row in enumerate(self.channels)},
        )
        path = f"private/sensor_trace/step-{step_id:06d}.npz"
        digest = write_bytes_new(Path(root) / path, payload.getvalue())
        refs = []
        for i, (camera, channel, data, info) in enumerate(self.channels):
            finite = int(np.isfinite(data).sum())
            refs.append(
                dict(
                    path=path,
                    sha256=digest,
                    array_key=f"sensor_{i:03d}",
                    episode_id=episode_id,
                    native_step_id=step_id,
                    camera=camera,
                    channel=channel,
                    shape=list(data.shape),
                    dtype=str(data.dtype),
                    finite_elements=finite,
                    nonfinite_elements=int(data.size) - finite,
                    source="existing_native_get_obs_packet",
                    **info,
                )
            )
        return refs
