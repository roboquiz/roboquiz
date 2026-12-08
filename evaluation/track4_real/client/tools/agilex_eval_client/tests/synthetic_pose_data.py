"""Deterministic synthetic vision-policy contract poses with no captured data."""
import numpy as np
from scipy.spatial.transform import Rotation


def pose_rows():
    rows = []
    for frame in range(10):
        left_xyz = [0.3 + .003 * frame, .12 - .002 * frame, .25]
        right_xyz = [.21, -.14, .37 - .003 * frame]
        left_quat = Rotation.from_euler('xyz', [.24 + .02 * frame, -.31, .18]).as_quat()
        right_quat = Rotation.from_euler('xyz', [-.13, .42, -.23 + .03 * frame]).as_quat()
        joint14 = np.zeros(14).tolist()
        joint14[6] = .006 * frame
        joint14[13] = .07 - .004 * frame
        rows.append({
            'leftPoseXyzXyzw': left_xyz + left_quat.tolist(),
            'rightPoseXyzXyzw': right_xyz + right_quat.tolist(),
            'joint14': joint14,
        })
    return rows
