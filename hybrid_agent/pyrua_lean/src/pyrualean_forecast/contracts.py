"""Observation-bound prediction data. No execution or simulator dependencies."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np

CAMS = ("cam_head", "cam_left_wrist", "cam_right_wrist")


def plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    return value


def digest(value):
    return hashlib.sha256(json.dumps(plain(value), sort_keys=True,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def measured_ee20(state, _unused=None):
    values = []
    for arm in ("left", "right"):
        pose = np.asarray(state[arm + "_ee_pose"], dtype=float)
        if pose.shape != (7,) or not np.isfinite(pose).all():
            raise ValueError("Expected measured xyz+wxyz link6 pose")
        q = pose[3:]
        if abs(np.linalg.norm(q) - 1) > .005:
            raise ValueError("Measured quaternion must be normalized")
        w, x, y, z = q / np.linalg.norm(q)
        rot = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
        values.extend(pose[:3]); values.extend(rot[:, 0]); values.extend(rot[:, 1])
        values.append(float(np.asarray(state[arm + "_ee_joint_state"]).reshape(-1)[0]))
    return np.asarray(values, dtype=np.float32)


def nominal_ee20(row):
    from pyrualean.hosts import robodojo_kinematics as kin
    values = []
    for arm, offset in (("left", 0), ("right", 7)):
        pose = kin.fk(arm, row[offset:offset+6])
        values.extend(pose[:3, 3]); values.extend(pose[:3, 0]); values.extend(pose[:3, 1])
        values.append(float(row[offset+6]))
    return np.asarray(values, dtype=np.float32)


@dataclass(frozen=True)
class Snapshot:
    state: dict
    status: dict
    grips: dict
    instruction: str
    images: dict
    fingerprint: str
    command_targets: list | None = None

    @classmethod
    def capture(cls, env, grips,command_targets=None):
        obs = env.get_obs(); status = dict(env.get_status())
        state = plain(obs["state"])
        images = {c: np.array(obs["vision"][c]["color"], dtype=np.uint8, copy=True)
                  for c in CAMS}
        instruction = str(obs.get("instruction") or obs.get("instructions") or "")
        identity = digest(dict(state=state, step=status["step"], instruction=instruction,
                               grips=grips,command_targets=command_targets, images={c: hashlib.sha256(x.tobytes()).hexdigest()
                                                     for c, x in images.items()}))
        return cls(state, status, dict(grips), instruction, images, identity,plain(command_targets))
