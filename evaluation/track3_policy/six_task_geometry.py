# Derived from benchmark2027 capture commit f0e56acade267f9f8aeeb6ba3f51daa0f8dca423: new_scenes/geometry.py
"""Conservative whole-bounding-box geometry in metres and wxyz quaternions."""
from __future__ import annotations

import math
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


def rotation(q):
    q = np.asarray(q, float)
    if q.shape != (4,) or not np.all(np.isfinite(q)) or abs(np.linalg.norm(q)-1) > 1e-3:
        raise ValueError("pose quaternion must be normalized wxyz")
    return Rotation.from_quat(q[[1, 2, 3, 0]])


def yaw_quaternion(deg):
    return Rotation.from_euler("z", deg, degrees=True).as_quat()[[3, 0, 1, 2]].tolist()


def transform_vertices(vertices, pose):
    pose = np.asarray(pose, float)
    if pose.shape != (7,) or not np.all(np.isfinite(pose)):
        raise ValueError("invalid pose")
    return rotation(pose[3:]).apply(np.asarray(vertices, float)) + pose[:3]


def footprint(vertices, pose):
    points = np.unique(transform_vertices(vertices, pose)[:, :2], axis=0)
    return points[ConvexHull(points).vertices]


def inside_polygon(point, polygon, tolerance=1e-9):
    p = np.asarray(polygon, float)
    edges = np.roll(p, -1, axis=0)-p
    d = np.asarray(point, float)-p
    cross = edges[:, 0]*d[:, 1]-edges[:, 1]*d[:, 0]
    return bool(np.all(cross >= -tolerance) or np.all(cross <= tolerance))


def point_segment_distance(point, a, b):
    p, a, b = map(lambda x: np.asarray(x, float), (point, a, b))
    v = b-a
    alpha = np.clip(np.dot(p-a, v)/max(np.dot(v, v), 1e-30), 0, 1)
    return float(np.linalg.norm(p-(a+alpha*v)))


def polygons_separated(a, b):
    for poly in (a, b):
        for edge in np.roll(poly, -1, axis=0)-poly:
            axis = np.array([-edge[1], edge[0]])
            x, y = a @ axis, b @ axis
            if x.max() < y.min()-1e-9 or y.max() < x.min()-1e-9:
                return True
    return False


def polygon_clearance(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if not polygons_separated(a, b):
        return 0.0
    return min(point_segment_distance(p, poly[i], poly[(i+1) % len(poly)])
               for points, poly in ((a, b), (b, a)) for p in points
               for i in range(len(poly)))


def reflect_point(point, center, axis):
    p, c, u = (np.asarray(x, float)[:2] for x in (point, center, axis))
    u = u/np.linalg.norm(u)
    normal = np.array([-u[1], u[0]])
    return p-2*normal*np.dot(normal, p-c)


def reflect_yaw(yaw_deg, axis_deg):
    return (2*axis_deg-yaw_deg) % 180


def axis_error_deg(a, b):
    return abs((float(a)-float(b)+90) % 180-90)


def pose_angle_deg(a, b):
    return float((rotation(a[3:]).inv()*rotation(b[3:])).magnitude()*180/math.pi)


def stable_window(rows, labels, duration, position_limit=.005, angle_limit=5):
    if not rows or rows[-1]["time"]-rows[0]["time"] < duration-1e-9:
        return False
    first = rows[0]["poses"]
    return all(np.linalg.norm(np.asarray(row["poses"][label][:3])-first[label][:3]) <= position_limit+1e-9
               and pose_angle_deg(row["poses"][label], first[label]) <= angle_limit+1e-9
               for row in rows for label in labels)
