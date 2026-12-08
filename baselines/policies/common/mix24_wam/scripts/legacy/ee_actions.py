"""Official RoboDojo absolute EE (wxyz) <-> model xyz/rotation6D/gripper.

No camera-frame change, TCP offset, axis redefinition or delta integration.
rotation6D stores the first two rotation-matrix COLUMNS, concatenated.
"""
import numpy as np
from scipy.spatial.transform import Rotation

EE_CONTRACT = "robodojo_arx_x5_ee_abs_rot6d25_v1"
EE_REPRESENTATION = "absolute_ee_rot6d"
EE_SOURCE_DIM = 16
EE_MODEL_DIM = 20
EE_NAMES = [f"{side}_{name}" for side in ("l", "r")
            for name in ("x", "y", "z", "w", "wx", "wy", "wz", "g")]


def ee16_to_ee20(values):
    x = np.asarray(values, dtype=np.float32)
    if x.shape[-1] != EE_SOURCE_DIM or not np.isfinite(x).all():
        raise ValueError("Expected finite official 16D EE values")
    parts = []
    for offset in (0, 8):
        arm = x[..., offset:offset+8]
        q = arm[..., 3:7].astype(np.float64)
        norm = np.linalg.norm(q, axis=-1, keepdims=True)
        if np.any(norm < 1e-8) or np.any(np.abs(norm-1) > .05):
            raise ValueError("Invalid source EE quaternion: expected a unit wxyz quaternion")
        q = q / norm
        matrix = Rotation.from_quat(q[..., [1, 2, 3, 0]].reshape(-1, 4)).as_matrix()
        matrix = matrix.reshape(*q.shape[:-1], 3, 3)
        parts.append(np.concatenate([arm[..., :3], matrix[..., :, 0],
                                     matrix[..., :, 1], arm[..., 7:8]], axis=-1))
    return np.concatenate(parts, axis=-1).astype(np.float32)


def ee20_to_ee16(values):
    """Project a predicted 6D rotation onto SO(3), then emit unit wxyz."""
    x = np.asarray(values, dtype=np.float32)
    if x.shape[-1] != EE_MODEL_DIM or not np.isfinite(x).all():
        raise ValueError("Expected finite 20D EE predictions")
    parts = []
    for offset in (0, 10):
        arm = x[..., offset:offset+10]
        first = arm[..., 3:6].astype(np.float64)
        first_norm = np.linalg.norm(first, axis=-1, keepdims=True)
        first = np.where(first_norm > 1e-8, first / np.maximum(first_norm, 1e-8),
                         np.array([1., 0., 0.]))
        second = arm[..., 6:9].astype(np.float64)
        second -= np.sum(first*second, axis=-1, keepdims=True)*first
        second_norm = np.linalg.norm(second, axis=-1, keepdims=True)
        # Degenerate predictions still produce a finite proper rotation.
        basis = np.eye(3)[np.argmin(np.abs(first), axis=-1)]
        fallback = basis - np.sum(first*basis, axis=-1, keepdims=True)*first
        fallback /= np.linalg.norm(fallback, axis=-1, keepdims=True)
        second = np.where(second_norm > 1e-8, second / np.maximum(second_norm, 1e-8), fallback)
        matrix = np.stack([first, second, np.cross(first, second)], axis=-1)
        quat = Rotation.from_matrix(matrix.reshape(-1, 3, 3)).as_quat()
        quat = quat.reshape(*matrix.shape[:-2], 4)[..., [3, 0, 1, 2]]
        quat *= np.where(quat[..., :1] < 0, -1., 1.)
        parts.append(np.concatenate([arm[..., :3], quat, np.clip(arm[..., 9:10], 0, 1)], axis=-1))
    return np.concatenate(parts, axis=-1).astype(np.float32)


def ee_commands(values):
    x = ee20_to_ee16(values)
    if x.ndim != 2:
        raise ValueError("Expected an EE action chunk [horizon,20]")
    return [dict(left_ee_pose=row[:7].copy(), left_ee_joint_state=row[7:8].copy(),
                 right_ee_pose=row[8:15].copy(), right_ee_joint_state=row[15:16].copy()) for row in x]
