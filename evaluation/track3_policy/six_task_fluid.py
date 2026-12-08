# Adapted from benchmark2027 capture commit a2916ec67b85d19d05e9b244e5f09dfa0e79a3fd
"""Cup-local water initialization and the native pouring droplet tolerance."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .six_task_geometry import rotation


def cylinder_particles(profile):
    spacing = float(profile["spacing_m"])
    radius = float(profile["radius_m"])
    bottom, top = float(profile["bottom_m"]), float(profile["top_m"])
    center = np.asarray(profile["center_xy_m"], dtype=float)
    if not (center.shape == (2,) and np.isfinite(center).all()
            and .001 <= spacing <= .01 and 0 < radius <= .07 and 0 < top-bottom <= .08):
        raise ValueError("invalid water fill volume")
    xy = np.arange(-radius, radius + spacing*.01, spacing)
    z = np.arange(bottom, top + spacing*.01, spacing)
    points = np.stack(np.meshgrid(xy, xy, z, indexing="ij"), axis=-1).reshape(-1, 3)
    points = points[np.sum(points[:, :2]**2, axis=1) <= radius**2 + 1e-12]
    points[:, :2] += center
    if not 100 <= len(points) <= 50000:
        raise ValueError("water particle count outside bounded construction support")
    return points.astype(np.float32)


def cup_tilt_deg(pose):
    axis = rotation(pose[3:]).apply([0., 0., 1.])
    return float(np.degrees(np.arccos(np.clip(axis[2], -1., 1.))))


def liquid_retention(points_world, cup_pose, interior, expected_count, tolerance):
    points = np.asarray(points_world, dtype=float)
    if (points.shape != (expected_count, 3) or expected_count <= 0
            or not np.isfinite(points).all()):
        raise ValueError("water particle readback lost identity/count or contains invalid points")
    local = rotation(cup_pose[3:]).inv().apply(points - np.asarray(cup_pose[:3]))
    center = np.asarray(interior["center_xy_m"])
    radius = np.interp(local[:, 2], interior["z_m"], interior["radius_m"])
    margin = float(interior.get("tolerance_m", .002))
    inside = ((local[:, 2] >= interior["bottom_m"] - margin)
              & (local[:, 2] <= interior["rim_m"] + margin)
              & (np.linalg.norm(local[:, :2]-center, axis=1) <= radius + margin))
    outside = points[~inside]
    # Pour By Language groups outside particles in XY and ignores components
    # smaller than 12. A spatial tree preserves that rule without an NxN array.
    ignored = 0
    if len(outside) and tolerance["ignore_scattered"]:
        parent = np.arange(len(outside))
        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        for a, b in cKDTree(outside[:, :2]).query_pairs(tolerance["scatter_connect_radius_m"]):
            a, b = find(a), find(b)
            if a != b:
                parent[b] = a
        roots = np.array([find(i) for i in range(len(parent))])
        _, counts = np.unique(roots, return_counts=True)
        ignored = int(counts[counts < tolerance["scatter_min_component_size"]].sum())
    effective = expected_count - ignored
    inside_count = int(inside.sum())
    ratio = inside_count / effective if effective else 0.
    passed = (ignored / expected_count <= tolerance["max_ignore_ratio"] + 1e-9
              and ratio >= tolerance["percentage_threshold"] - 1e-9)
    return {"passed": bool(passed), "total_count": expected_count, "inside_count": inside_count,
            "outside_count": len(outside), "ignored_scattered_count": ignored,
            "effective_total": effective, "retained_ratio": ratio,
            "world_centroid_m": points.mean(axis=0).tolist(),
            "cup_local_min_m": local.min(axis=0).tolist(), "cup_local_max_m": local.max(axis=0).tolist(),
            "below_floor_count": int((local[:, 2] < interior["bottom_m"] - margin).sum()),
            "above_rim_count": int((local[:, 2] > interior["rim_m"] + margin).sum()),
            "radial_outside_count": int((np.linalg.norm(local[:, :2]-center, axis=1) > radius + margin).sum()),
            "tolerance": dict(tolerance)}
