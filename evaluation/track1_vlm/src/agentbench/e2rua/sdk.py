"""Helpers for e²RUA harness plugins: public geometry, image utilities and a Python sandbox.

Geometry follows the public observation conventions: environment_origin frame
(metres, Z up), cameras as OpenCV pinhole models with ``intrinsic_matrix`` K and
``T_environment_camera_opencv`` (4x4, camera->environment), quaternions wxyz. Calibration
names cameras ``cam_head``/``cam_left_wrist``/``cam_right_wrist``; observation images call
the head camera ``cam_high``.

``run_python`` executes code in a child interpreter whose file access is limited
by an audit hook to public episode evidence (``controller/observations``) and the
agent workspace; process creation and sockets are blocked. Images the code saves
in ``OUT`` are returned so a plugin tool can attach them.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

CHILD = Path(__file__).with_name("sandbox_child.py")


# -- geometry -----------------------------------------------------------------
def camera_matrices(camera: dict):
    """(K 3x3, T 4x4 camera->environment) from a public camera record."""
    K = np.asarray(camera["intrinsic_matrix"], float)
    T = (camera.get("T_environment_camera_opencv") or camera.get("extrinsics_matrix")
         or camera.get("T_environment_camera") or camera.get("extrinsics"))
    T = np.asarray(T, float)
    if T.shape != (4, 4):
        raise ValueError("camera record lacks a 4x4 camera->environment transform")
    return K, T


def pixel_ray(camera: dict, u: float, v: float):
    """Ray (origin, unit direction) in environment_origin through pixel (u, v)."""
    K, T = camera_matrices(camera)
    d = np.linalg.inv(K) @ np.array([u, v, 1.0])
    d = T[:3, :3] @ d
    return T[:3, 3].copy(), d / np.linalg.norm(d)


def intersect_plane(origin, direction, point=(0.0, 0.0, 0.765), normal=(0.0, 0.0, 1.0)):
    """Point where a ray meets a plane (default: the public table plane z=0.765), or None."""
    origin, direction = np.asarray(origin, float), np.asarray(direction, float)
    normal, point = np.asarray(normal, float), np.asarray(point, float)
    denom = direction @ normal
    if abs(denom) < 1e-9:
        return None
    t = ((point - origin) @ normal) / denom
    return None if t <= 0 else origin + t * direction


def pixel_to_height(camera: dict, u: float, v: float, z: float):
    """Environment point seen at pixel (u, v) assuming it lies at height z."""
    o, d = pixel_ray(camera, u, v)
    return intersect_plane(o, d, point=(0.0, 0.0, z))


def project(camera: dict, point):
    """Pixel (u, v) and depth of an environment point, or None behind the camera."""
    K, T = camera_matrices(camera)
    inv = np.linalg.inv(T)
    p = inv[:3, :3] @ np.asarray(point, float) + inv[:3, 3]
    if p[2] <= 1e-6:
        return None
    uv = K @ (p / p[2])
    return float(uv[0]), float(uv[1]), float(p[2])


def triangulate(camera_a: dict, uv_a, camera_b: dict, uv_b):
    """Midpoint of closest approach of two pixel rays (caller-chosen correspondences)."""
    oa, da = pixel_ray(camera_a, *uv_a)
    ob, db = pixel_ray(camera_b, *uv_b)
    w = oa - ob
    a, b, c, d, e = da @ da, da @ db, db @ db, da @ w, db @ w
    denom = a * c - b * b
    if abs(denom) < 1e-12:
        return None
    s, t = (b * e - c * d) / denom, (a * e - b * d) / denom
    return (oa + s * da + ob + t * db) / 2


def quat_multiply(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]


def quat_from_axis_angle(axis, angle):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    s = math.sin(angle / 2)
    return [math.cos(angle / 2), *(axis * s)]


def quat_to_matrix(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rotate(q, vector):
    return quat_to_matrix(q) @ np.asarray(vector, float)


# -- images -------------------------------------------------------------------
def save_image(array, path):
    from PIL import Image

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(array, dtype=np.uint8)).save(path)
    return str(path)


def crop_zoom(array, center_uv, half_size=60, scale=4):
    """Square crop around a pixel, upscaled (nearest) for close inspection."""
    from PIL import Image

    h, w = array.shape[:2]
    u, v = int(round(center_uv[0])), int(round(center_uv[1]))
    x0, y0 = max(0, u - half_size), max(0, v - half_size)
    x1, y1 = min(w, u + half_size), min(h, v + half_size)
    crop = Image.fromarray(np.asarray(array[y0:y1, x0:x1], dtype=np.uint8))
    return np.asarray(crop.resize((crop.width * scale, crop.height * scale), Image.NEAREST)), (x0, y0)


def annotate(array, points=(), labels=(), boxes=(), color=(255, 0, 0)):
    """Draw labelled markers/boxes (pixel coordinates) on a copy of an image."""
    from PIL import Image, ImageDraw

    image = Image.fromarray(np.asarray(array, dtype=np.uint8)).copy()
    draw = ImageDraw.Draw(image)
    for i, (u, v) in enumerate(points):
        draw.ellipse([u - 4, v - 4, u + 4, v + 4], outline=color, width=2)
        if i < len(labels):
            draw.text((u + 6, v - 6), str(labels[i]), fill=color)
    for box in boxes:
        draw.rectangle(list(box), outline=color, width=2)
    return np.asarray(image)


def grid(array, step=40, color=(255, 255, 0)):
    """Overlay a labelled pixel grid so a VLM can name pixel coordinates precisely."""
    from PIL import Image, ImageDraw

    image = Image.fromarray(np.asarray(array, dtype=np.uint8)).copy()
    draw = ImageDraw.Draw(image)
    w, h = image.size
    for x in range(0, w, step):
        draw.line([(x, 0), (x, h)], fill=color, width=1)
        draw.text((x + 2, 2), str(x), fill=color)
    for y in range(0, h, step):
        draw.line([(0, y), (w, y)], fill=color, width=1)
        draw.text((2, y + 2), str(y), fill=color)
    return np.asarray(image)


# -- sandboxed Python ---------------------------------------------------------
def run_python(code: str, *, controller, workspace, index: int, timeout=60, globals_=None) -> dict:
    """Run code with numpy/PIL/cv2 on public evidence; returns stdout, stderr and saved images.

    Globals in the code: OBS (latest observation dict), IMAGES (camera -> PNG path), CAMERAS
    (public calibration), OUT (directory for output images), np.
    """
    controller, workspace = Path(controller).resolve(), Path(workspace).resolve()
    run_dir = workspace / "scratch" / "python" / f"{index:04d}"
    out_dir = run_dir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "code.py").write_text(code)
    spec = dict(code=code, out=str(out_dir), read=[str(controller / "observations"), str(workspace)],
                write=[str(workspace / "scratch"), str(workspace / "NOTES.md")], globals=globals_ or {})
    (run_dir / "spec.json").write_text(json.dumps(spec, default=str))

    def limits():
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (6 << 30, 6 << 30))

    env = {k: v for k, v in os.environ.items() if k in ("PATH", "LANG", "LC_ALL", "HOME")}
    env.update(OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1")
    try:
        result = subprocess.run([sys.executable, "-I", str(CHILD), str(run_dir / "spec.json")], cwd=run_dir,
                                env=env, capture_output=True, text=True, timeout=timeout, preexec_fn=limits)
        code_, stdout, stderr = result.returncode, result.stdout, result.stderr
    except subprocess.TimeoutExpired as error:
        code_, stdout, stderr = -9, error.stdout or "", f"timeout after {timeout}s"
    images = sorted(p for p in out_dir.glob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg"))[:3]
    clip = lambda text, n: text if len(text) <= n else text[:n] + f"\n...[{len(text) - n} chars clipped]"
    return dict(returncode=code_, stdout=clip(stdout or "", 8000), stderr=clip(stderr or "", 3000),
                images=[dict(path=str(p), camera="python_output") for p in images], run_dir=str(run_dir))
