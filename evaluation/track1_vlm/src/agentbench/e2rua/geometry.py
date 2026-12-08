"""Small numpy geometry used by the e²RUA progress and VQA builders.

Poses are ``[x, y, z, qw, qx, qy, qz]`` in the shared environment frame, the
convention of the recorded traces. ``object_center``, ``footprint``,
``inside_polygon``, ``polygon_clearance``, ``axis_error_deg`` and
``stable_since`` follow the scene owners' New7 helpers (same formulas and
tolerances) so a progress milestone means what the owners' rule means.
"""

from __future__ import annotations

import math

import numpy as np


def rotation_matrix(q):
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if not math.isfinite(n) or abs(n - 1) > 1e-3:
        raise ValueError("pose quaternion must be normalized wxyz")
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def transform(points, pose):
    return np.asarray(points, float) @ rotation_matrix(pose[3:]).T + np.asarray(pose[:3], float)


def object_center(obj, pose=None):
    """Owner semantics: the frozen local bbox center carried by the pose."""
    p = obj["pose"] if pose is None else pose
    local = obj.get("center_local")
    if local is None:
        vertices = np.asarray(obj["bbox_vertices"], float)
        local = (vertices.min(0) + vertices.max(0)) / 2
    return transform([local], p)[0]


def _hull(points):
    pts = sorted({(round(float(x), 12), round(float(y), 12)) for x, y in points})
    if len(pts) < 3:
        return np.asarray(pts, float)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.asarray(lower[:-1] + upper[:-1], float)


def footprint(vertices, pose):
    return _hull(transform(vertices, pose)[:, :2])


def inside_polygon(point, polygon, tolerance=1e-9):
    p = np.asarray(polygon, float)
    edges = np.roll(p, -1, axis=0) - p
    d = np.asarray(point, float)[:2] - p
    cross = edges[:, 0] * d[:, 1] - edges[:, 1] * d[:, 0]
    return bool(np.all(cross >= -tolerance) or np.all(cross <= tolerance))


def _point_segment(point, a, b):
    p, a, b = (np.asarray(v, float) for v in (point, a, b))
    v = b - a
    t = 0.0 if not v.any() else float(np.clip(np.dot(p - a, v) / np.dot(v, v), 0, 1))
    return float(np.linalg.norm(p - (a + t * v)))


def _separated(a, b):
    for poly in (a, b):
        for i in range(len(poly)):
            edge = poly[(i + 1) % len(poly)] - poly[i]
            normal = np.array([-edge[1], edge[0]])
            pa, pb = a @ normal, b @ normal
            if pa.max() < pb.min() or pb.max() < pa.min():
                return True
    return False


def polygon_clearance(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if not _separated(a, b):
        return 0.0
    return min(_point_segment(p, poly[i], poly[(i + 1) % len(poly)])
               for points, poly in ((a, b), (b, a)) for p in points for i in range(len(poly)))


def axis_error_deg(a, b):
    return abs((float(a) - float(b) + 90) % 180 - 90)


def yaw_deg(pose, axis=(1.0, 0.0, 0.0)):
    d = rotation_matrix(pose[3:]) @ np.asarray(axis, float)
    return math.degrees(math.atan2(d[1], d[0]))


def tilt_deg(pose, axis=(0.0, 0.0, 1.0)):
    """Angle between the object's local ``axis`` and world up."""
    d = rotation_matrix(pose[3:]) @ np.asarray(axis, float)
    return math.degrees(math.acos(max(-1.0, min(1.0, float(d[2]) / float(np.linalg.norm(d))))))


def pose_angle_deg(a, b):
    r = rotation_matrix(a[3:]).T @ rotation_matrix(b[3:])
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(r) - 1) / 2))))


def stable_since(times, flags, duration):
    """First time a predicate has held continuously for ``duration`` seconds.

    ``times`` strictly increase; returns the time at which the window closes,
    or ``None``. A single True tick satisfies ``duration == 0``.
    """
    start = None
    for t, flag in zip(times, flags):
        if not flag:
            start = None
            continue
        if start is None:
            start = t
        if t - start >= duration - 1e-9:
            return t
    return None


def first_true(times, flags):
    for t, flag in zip(times, flags):
        if flag:
            return t
    return None
