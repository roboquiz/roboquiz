"""Actual-pose geometric centers; pure math with no simulator dependency."""

from __future__ import annotations

import math
from pathlib import Path

from .datapaths import contract


def vector(value, length):
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError("Invalid geometry vector shape")
    if any(
        isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
        for v in value
    ):
        raise ValueError("Geometry must contain finite numbers")
    return [float(v) for v in value]


def rotate(q, point):
    w, x, y, z = vector(q, 4)
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm < 1e-8:
        raise ValueError("Zero quaternion")
    w, x, y, z = [v / norm for v in (w, x, y, z)]
    a, b, c = vector(point, 3)
    return [
        (1 - 2 * (y * y + z * z)) * a
        + 2 * (x * y - z * w) * b
        + 2 * (x * z + y * w) * c,
        2 * (x * y + z * w) * a
        + (1 - 2 * (x * x + z * z)) * b
        + 2 * (y * z - x * w) * c,
        2 * (x * z - y * w) * a
        + 2 * (y * z + x * w) * b
        + (1 - 2 * (x * x + y * y)) * c,
    ]


SUPPLEMENT = contract("asset_geometry_supplement.v1.json")
# e²RUA RSI: boxes for assets of further RoboDojo tasks (same official-metadata rule). Only fills
# unknown keys and stays out of asset_geometry_sha256, so benchmark pins are unchanged.
SUPPLEMENT_RSI = contract("asset_geometry_supplement.e2rua-rsi.v1.json")
TRUSTED_BOUNDS = ("verified_composed_mesh_bounds", "official_metadata_aligned_bbox")


def load_asset_geometry(path) -> list[dict]:
    """The reference pack's table plus boxes for RoboDojo eval-scene assets."""
    from .storage import read_json

    assets = list(read_json(Path(path))["assets"])
    if SUPPLEMENT.is_file():
        known = {(a["kind"], a["category"], a["category_idx"]) for a in assets}
        assets += [
            a
            for a in read_json(SUPPLEMENT)["assets"]
            if (a["kind"], a["category"], a["category_idx"]) not in known
        ]
    if SUPPLEMENT_RSI.is_file():
        known = {(a["kind"], a["category"], a["category_idx"]) for a in assets}
        assets += [
            a
            for a in read_json(SUPPLEMENT_RSI)["assets"]
            if (a["kind"], a["category"], a["category_idx"]) not in known
        ]
    return assets


def asset_geometry_sha256(path) -> str:
    from .storage import file_sha, fingerprint

    parts = [file_sha(Path(path))]
    if SUPPLEMENT.is_file():
        parts.append(file_sha(SUPPLEMENT))
    return parts[0] if len(parts) == 1 else fingerprint(parts)


def center(asset, scale, pose):
    if asset.get("status") not in TRUSTED_BOUNDS:
        raise ValueError("Asset geometry is not verified")
    lo, hi, scale, pose = (
        vector(asset["local_bbox_min"], 3),
        vector(asset["local_bbox_max"], 3),
        vector(scale, 3),
        vector(pose, 7),
    )
    if any(v == 0 for v in scale) or any(a > b for a, b in zip(lo, hi)):
        raise ValueError("Invalid asset bounds or scale")
    local = [(a + b) / 2 * s for a, b, s in zip(lo, hi, scale)]
    offset = rotate(pose[3:], local)
    return [p + d for p, d in zip(pose[:3], offset)]


def actual_centers(layout: dict, states: dict, assets: list[dict]) -> dict:
    registry = {(a["kind"], a["category"], a["category_idx"]): a for a in assets}
    objects = {}
    for kind in ("Rigid", "Geometry"):
        for group in layout.get(kind, {}).values():
            for obj in group:
                label = obj["label"]
                if label in objects:
                    raise ValueError("Duplicate object label")
                actual = states.get(label)
                if actual is not None and not actual.get("exists"):
                    objects[label] = {"exists": False}
                    continue
                if actual is None and kind == "Rigid":
                    raise ValueError(f"Actual rigid-body pose missing: {label}")
                pose = (
                    actual["pose"]
                    if actual is not None
                    else obj["default_pos"] + obj["default_ori"]
                )
                asset = registry[(kind, obj["category"], obj["category_idx"])]
                objects[label] = dict(
                    exists=True,
                    center_m=center(asset, obj["scale"], pose),
                    pose=pose,
                    category=obj["category"],
                    category_idx=obj["category_idx"],
                    source="measured_pose" if actual is not None else "static_layout",
                )
    return objects


def verify_asset_files(
    layout: dict, assets: list[dict], native_root: Path
) -> list[dict]:
    """Bind the bbox registry to the actual USD assets the SDK will load."""
    from .storage import file_sha

    registry = {(a["kind"], a["category"], a["category_idx"]): a for a in assets}
    rows = {}
    for kind in ("Rigid", "Geometry"):
        for group in layout.get(kind, {}).values():
            for obj in group:
                key = (kind, obj["category"], obj["category_idx"])
                if key in rows:
                    continue
                asset = registry[key]
                folder = (
                    Path(native_root)
                    / "Assets/Object/RoboDojo"
                    / kind
                    / key[1]
                    / f"{key[2]:05d}"
                )
                path = folder / Path(asset["asset_path"]).name
                if (
                    file_sha(path) != asset["asset_sha256"]
                    or file_sha(folder / "metadata.json") != asset["metadata_sha256"]
                ):
                    raise ValueError(
                        "Native asset differs from the verified geometric reference"
                    )
                rows[key] = dict(
                    kind=kind,
                    category=key[1],
                    category_idx=key[2],
                    path=str(path),
                    asset_sha256=asset["asset_sha256"],
                    metadata_sha256=asset["metadata_sha256"],
                )
    return list(rows.values())
