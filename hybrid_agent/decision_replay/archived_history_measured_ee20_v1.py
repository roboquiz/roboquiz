import numpy as np


def measured_ee20(state, _unused=None):
    values = []
    for arm in ("left", "right"):
        pose = np.asarray(state[arm + "_ee_pose"], dtype=float)
        if pose.shape != (7,) or not np.isfinite(pose).all():
            raise ValueError("Expected measured xyz+wxyz link6 pose")
        q = pose[3:]
        if abs(np.linalg.norm(q) - 1) > 0.005:
            raise ValueError("Measured quaternion must be normalized")
        w, x, y, z = q / np.linalg.norm(q)
        rot = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )
        values.extend(pose[:3])
        values.extend(rot[:, 0])
        values.extend(rot[:, 1])
        values.append(float(np.asarray(state[arm + "_ee_joint_state"]).reshape(-1)[0]))
    return np.asarray(values, dtype=np.float32)
