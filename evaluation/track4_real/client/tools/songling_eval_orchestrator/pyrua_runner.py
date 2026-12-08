#!/usr/bin/env python3
"""PyRUA-Lean Chat Completions runner for the Songling web orchestrator."""
from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import io
import json
import math
import os
import subprocess
import time
import uuid
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation
from PIL import Image



SAFETY_EXCLUSION_PATH = Path.home() / ".config" / "songling_eval_orchestrator" / "pyrua_safety_exclusions.json"
DEMONSTRATION_SKILL_PATH = Path(__file__).with_name("t2_real_demonstration_skill.json")
PUZZLE_DEMONSTRATION_SKILL_PATH = Path(__file__).with_name("t3_real_demonstration_skill.json")


def safety_exclusions() -> List[Dict[str, Any]]:
    try:
        value = json.loads(SAFETY_EXCLUSION_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return []
    entries = value.get("exclusions", []) if isinstance(value, dict) else []
    return [entry for entry in entries if isinstance(entry, dict)]


def demonstration_skill() -> Dict[str, Any]:
    path = Path(os.environ.get("PYRUA_T2_DEMONSTRATION_SKILL", DEMONSTRATION_SKILL_PATH))
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"available": False, "error": "real demonstration skill unavailable"}
    if not isinstance(value, dict):
        return {"available": False, "error": "real demonstration skill invalid"}
    return {"available": True, **value}


def demonstration_skill_text() -> str:
    value = demonstration_skill()
    if not value.get("available"):
        return "Real demonstration skill is unavailable."
    return (
        "REAL DEMONSTRATION SKILL from a successful Agilex teleoperation episode. "
        "Use it as relative grasp context, never as a coordinate trajectory. "
        + json.dumps(value.get("graspPolicy", {}), ensure_ascii=False)
        + " Live geometry and safety exclusions always override this skill."
    )


def puzzle_demonstration_skill() -> Dict[str, Any]:
    path = Path(os.environ.get("PYRUA_T3_DEMONSTRATION_SKILL", PUZZLE_DEMONSTRATION_SKILL_PATH))
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"available": False, "error": "real T3 demonstration skill unavailable"}
    if not isinstance(value, dict):
        return {"available": False, "error": "real T3 demonstration skill invalid"}
    return {"available": True, **value}


def blocked_pose_error(target: List[float], arm: str) -> Optional[str]:
    offset = 0 if arm == "left" else 10
    point = [float(target[offset + i]) for i in range(3)]
    for entry in safety_exclusions():
        if entry.get("arm") not in (arm, "both"):
            continue
        bounds = entry.get("bounds") or {}
        try:
            inside = all(float(bounds[axis][0]) <= point[index] <= float(bounds[axis][1])
                         for index, axis in enumerate(("x", "y", "z")))
        except (KeyError, TypeError, ValueError, IndexError):
            continue
        if inside:
            return "%s target enters recorded collision-risk exclusion %s: %s" % (
                arm, entry.get("id", "unknown"), entry.get("reason", "blocked pose"))
    return None


def safety_skill_text() -> str:
    entries = safety_exclusions()
    if not entries:
        return "No recorded collision exclusion is active."
    lines = [
        "REAL-ROBOT SAFETY SKILL. These are operator-recorded collision-risk boxes, not suggestions.",
        "Before every move_to, move_relative, or move_eef20, compare the target xyz with every box.",
        "Never enter a box, never retry a blocked target, and never move the other arm into the paired box.",
        "If a visual target falls inside a box, re-observe and choose a clearly separated hover/approach, or call finish(status='stuck') safely.",
    ]
    for entry in entries:
        lines.append(json.dumps({
            "id": entry.get("id"), "arm": entry.get("arm"),
            "bounds_xyz_m": entry.get("bounds"), "reason": entry.get("reason"),
        }, ensure_ascii=False))
    return " ".join(lines)


def robot_description() -> Dict[str, Any]:
    return {
        "schemaVersion": 1,
        "robot": "Agilex Piper dual-arm",
        "actionFrame": "piper_per_arm_base",
        "actionSemantics": "absolute calibrated gripper TCP pose expressed in the selected Piper arm base frame",
        "eefFrame": "piper_gripper_tcp",
        "tcpOffsetApplied": True,
        "tcpTransformSource": "layout_alignment.gripper_corners",
        "tcpOffsetsM": {"left": [0.001, 0.0, 0.140], "right": [0.001, 0.0, 0.135]},
        "positionUnit": "metres",
        "rotationEncoding": "public pitch/yaw/roll degrees, converted internally to column-major rot6d",
        "gripperEncoding": "normalized opening01, 0 closed and 1 fully open",
        "eef20Order": {
            "left": "xyz[0:3], rot6d[3:9], gripper01[9]",
            "right": "xyz[10:13], rot6d[13:19], gripper01[19]",
        },
        "moveToSemantics": "only the selected arm changes; the other arm holds its measured pose",
        "moveRelativeSemantics": "delta is interpreted in the selected arm base frame; optional pitch/yaw/roll replaces TCP orientation",
        "microAdjustSemantics": "one selected-arm relative move, max 0.030 m per axis by default, followed by a fresh observation",
        "executionChecks": [
            "fresh measured feedback",
            "Piper joint and gripper physical bounds",
            "IK residual caps",
            "workspace and operator exclusion regions",
            "cross-arm EEF and swept link clearance",
            "driver health and communication state",
        ],
        "failurePolicy": "a rejected target is never clipped or silently transformed; reobserve and replan",
        "coordinateWarning": "camera pixels, the left Piper base and the right Piper base are different frames; use a projection or calibrated target tool instead of copying coordinates between them",
    }


def request_json(url: str, method: str = "GET", body: Optional[Dict[str, Any]] = None,
                headers: Optional[Dict[str, str]] = None, timeout: float = 30.0) -> Dict[str, Any]:
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        url, data=data, method=method,
        headers={"Accept": "application/json", "Content-Type": "application/json", **(headers or {})},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            value = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {detail[:800]}") from exc
    if not isinstance(value, dict):
        raise RuntimeError("invalid JSON response")
    return value


def request_bytes(url: str, timeout: float = 10.0) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return response.read()


def write_event(path: Path, event: str, **fields: Any) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"time": time.time(), "event": event, **fields},
                                ensure_ascii=False, default=str) + "\n")
        stream.flush()


def safe_literal(node: ast.AST, names: Optional[Dict[str, Any]] = None) -> Any:
    """Evaluate the small literal expressions used by model-generated cells.

    PyRUA cells are inspected rather than executed as arbitrary Python. Supporting
    local literal assignments and indexing keeps normal calls such as
    ``p = [u, v]; pixel_to_arm(..., p[0], p[1])`` usable without exposing a
    general-purpose code execution environment.
    """
    names = names or {}
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name) and node.id in names:
        return names[node.id]
    if isinstance(node, (ast.List, ast.Tuple)):
        values = [safe_literal(item, names) for item in node.elts]
        return values if isinstance(node, ast.List) else tuple(values)
    if isinstance(node, ast.Dict):
        return {safe_literal(k, names): safe_literal(v, names)
                for k, v in zip(node.keys, node.values)}
    if isinstance(node, ast.Subscript):
        value = safe_literal(node.value, names)
        slice_node = node.slice.value if isinstance(node.slice, ast.Index) else node.slice
        index = safe_literal(slice_node, names)
        return value[index]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = safe_literal(node.operand, names)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
        left, right = safe_literal(node.left, names), safe_literal(node.right, names)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        return left / right
    raise ValueError("unsupported literal expression")


def runtime_log(message: str) -> None:
    """Emit a concise, non-sensitive line captured by the web Client log."""
    print("[pyrua] " + message, flush=True)


FATAL_ACTION_ERROR_MARKERS = (
    "driver fault", "driver_error", "communication", "feedback fault",
    "feedback is missing", "feedback is stale", "overcurrent", "overtemperature",
    "collision", "emergency stop", "arm_status:5", "arm_status:7",
    "arm_status:14", "arm_status:15", "motor fault",
)


def action_error_class(error: Any) -> str:
    text = str(error or "").lower()
    if "resource_busy" in text:
        return "resource_busy"
    if any(marker in text for marker in FATAL_ACTION_ERROR_MARKERS):
        return "fatal_execution_error"
    if "cross_arm_clearance" in text:
        return "cross_arm_clearance"
    if "workspace" in text or "exclusion" in text:
        return "workspace_violation"
    if "joint" in text and ("bound" in text or "limit" in text):
        return "joint_limit"
    if "residual" in text or "unreachable" in text or "ik" in text:
        return "target_unreachable"
    return "action_rejected"


def action_receipt_id() -> str:
    return "rcpt_" + uuid.uuid4().hex[:16]


def failed_target_key(target: List[float]) -> str:
    return json.dumps([round(float(v), 4) for v in target], separators=(",", ":"))


def eef_step_cap_m() -> Optional[float]:
    raw = os.environ.get("PYRUA_EEF_MAX_STEP_M", "none").strip().lower()
    if raw in {"", "none", "off", "disabled"}:
        return None
    return float(raw)


def micro_adjust_cap_m() -> float:
    """Maximum per-axis delta for one closed-loop fine adjustment."""
    raw = os.environ.get("PYRUA_MICRO_ADJUST_MAX_M", "0.03").strip()
    value = float(raw)
    if not math.isfinite(value) or value <= 0 or value > 0.03:
        raise ValueError("PYRUA_MICRO_ADJUST_MAX_M must be in (0, 0.03]")
    return value


def joint_limit_margin_rad() -> float:
    raw = os.environ.get("PYRUA_JOINT_LIMIT_MARGIN_RAD", "0.03").strip()
    value = float(raw)
    if not math.isfinite(value) or value < 0 or value >= 0.2:
        raise ValueError("PYRUA_JOINT_LIMIT_MARGIN_RAD must be in [0, 0.2)")
    return value


def target_step_error(target: List[float], current: List[float], max_step_m: Optional[float] = None) -> Optional[str]:
    max_step_m = eef_step_cap_m() if max_step_m is None else max_step_m
    if max_step_m is None:
        return None
    for offset, side in ((0, "left"), (10, "right")):
        delta = max(abs(float(target[offset + i]) - float(current[offset + i])) for i in range(3))
        if delta > max_step_m:
            return "%s EEF xyz step %.4f m exceeds real-adapter cap %.4f m" % (side, delta, max_step_m)
    return None


def image_part(data: bytes) -> Dict[str, Any]:
    return {"type": "image_url", "image_url": {
        "url": "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")
    }}


def rot6d_from_rpy_degrees(roll: float, pitch: float, yaw: float) -> List[float]:
    """Convert the public PyRUA-style fixed-axis XYZ angles to rot6d."""
    matrix = Rotation.from_euler("xyz", [float(roll), float(pitch), float(yaw)], degrees=True).as_matrix()
    return np.concatenate((matrix[:, 0], matrix[:, 1])).astype(float).tolist()


def resized_rgb(data: bytes, width: int, height: int) -> np.ndarray:
    with Image.open(io.BytesIO(data)) as image:
        return np.asarray(image.convert("RGB").resize((width, height)), dtype=np.uint8)


def pixel_to_arm(args: argparse.Namespace, camera: str, u: float, v: float,
                 arm: str, table_z_m: float) -> Dict[str, Any]:
    """Back-project a fixed-camera pixel onto a horizontal table plane."""
    if camera != "front":
        return {"valid": False, "error": "pixel_to_arm currently requires the fixed front camera"}
    if arm not in ("left", "right"):
        return {"valid": False, "error": "arm must be left or right"}
    bundle = json.loads(Path(args.calibration_bundle).read_text(encoding="utf-8"))
    intr = bundle["intrinsics"]["camera_front"]
    matrix = np.asarray(intr["matrix"], dtype=np.float64)
    # The web live endpoint serves the front image at 640x360 while the
    # calibration bundle is stored for 1280x720.
    calibrated_u = float(u) * (1280.0 / 640.0)
    calibrated_v = float(v) * (720.0 / 360.0)
    extr = bundle["extrinsics"]["camera_front_to_arm_" + arm]
    transform = np.asarray(extr["matrix"], dtype=np.float64)
    ray_camera = np.asarray([(calibrated_u - matrix[0, 2]) / matrix[0, 0],
                             (calibrated_v - matrix[1, 2]) / matrix[1, 1], 1.0])
    origin = transform[:3, 3]
    direction = transform[:3, :3] @ ray_camera
    if abs(float(direction[2])) < 1e-8:
        return {"valid": False, "error": "front ray is parallel to table plane"}
    depth = (float(table_z_m) - float(origin[2])) / float(direction[2])
    if depth <= 0 or depth > 3:
        return {"valid": False, "error": "pixel/table intersection is behind camera or out of range"}
    point = origin + depth * direction
    camera_point = np.linalg.inv(transform) @ np.r_[point, 1.0]
    camera_point = camera_point[:3]
    if camera_point[2] <= 1e-8:
        return {"valid": False, "error": "projected point has invalid camera depth"}
    round_trip_calibrated = [
        float(matrix[0, 0] * camera_point[0] / camera_point[2] + matrix[0, 2]),
        float(matrix[1, 1] * camera_point[1] / camera_point[2] + matrix[1, 2]),
    ]
    round_trip_pixel = [round_trip_calibrated[0] * 640.0 / 1280.0,
                        round_trip_calibrated[1] * 360.0 / 720.0]
    round_trip_error = float(np.linalg.norm(np.asarray(round_trip_pixel) - np.asarray([u, v])))
    return {"valid": True, "camera": camera, "arm": arm,
            "pixel": [float(u), float(v)], "tableZM": float(table_z_m),
            "calibrationPixel": [calibrated_u, calibrated_v],
            "pointArmBaseM": [float(value) for value in point],
            "roundTripPixel": round_trip_pixel,
            "roundTripErrorPx": round_trip_error,
            "calibration": args.calibration_bundle}


def fixed_front_patch(args: argparse.Namespace, u: float, v: float,
                      radius: int = 24) -> Dict[str, Any]:
    """Capture or compare a small fixed-front RGB patch around a target pixel."""
    radius = max(4, min(int(radius), 80))
    image = np.asarray(Image.open(io.BytesIO(request_bytes(
        args.image_base_url + "/live/front.jpg"))).convert("RGB"), dtype=np.float32)
    height, width = image.shape[:2]
    cx, cy = int(round(float(u))), int(round(float(v)))
    x0, x1 = max(0, cx - radius), min(width, cx + radius + 1)
    y0, y1 = max(0, cy - radius), min(height, cy + radius + 1)
    patch = image[y0:y1, x0:x1]
    if patch.size == 0:
        return {"valid": False, "error": "fixed-front patch is outside image"}
    return {"valid": True, "pixel": [float(u), float(v)], "radiusPx": radius,
            "bbox": [x0, y0, x1 - x0, y1 - y0],
            "meanRgb": [float(v) for v in patch.mean(axis=(0, 1))],
            "meanLuma": float(patch.mean()),
            "darkFraction": float((patch.mean(axis=2) < 55).mean()),
            "patchHash": hashlib.sha256(patch.astype(np.uint8).tobytes()).hexdigest()}


def towel_targets(args: argparse.Namespace) -> Dict[str, Any]:
    """Project the current visible towel bbox into each Piper base frame.

    The table plane below is only a projection seed. It is not a contact-height
    truth and must not be used as a direct grasp command. The agent must use
    wrist RGB feedback and bounded TCP micro-adjustments for the final approach.
    """
    image = np.asarray(Image.open(io.BytesIO(request_bytes(
        args.image_base_url + "/live/front.jpg"))).convert("RGB"))
    r, g, b = image[..., 0].astype(np.int16), image[..., 1].astype(np.int16), image[..., 2].astype(np.int16)
    mask = (b > 70) & (b > r + 25) & (b > g + 5)
    import cv2
    components, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    component = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) if components > 1 else 0
    selected = labels == component
    ys, xs = np.where(selected)
    if not len(xs) or int(selected.sum()) < 500:
        return {"available": False, "error": "blue_towel_mask_empty"}
    xmin, xmax = int(xs.min()), int(xs.max())
    ymin, ymax = int(ys.min()), int(ys.max())
    # Keep grasp points away from the hem and use the visible outer edges.
    pixels = {
        "left_bottom": [xmin + 0.25 * (xmax - xmin), ymax - 8],
        "right_bottom": [xmax - 0.25 * (xmax - xmin), ymax - 8],
        "left_top": [xmin + 0.25 * (xmax - xmin), ymin + 8],
        "right_top": [xmax - 0.25 * (xmax - xmin), ymin + 8],
        "center": [0.5 * (xmin + xmax), 0.5 * (ymin + ymax)],
    }
    # Demonstration-style candidates expand toward the two outer sides so the
    # left and right grippers keep separation. They are recomputed from the
    # current scene every time.
    demo_pixels = {
        "top_left_outer": [xmin + 0.10 * (xmax - xmin), ymin + 3],
        "top_right_outer": [xmin + 0.90 * (xmax - xmin), ymin + 3],
        "bottom_left_outer": [xmin + 0.10 * (xmax - xmin), ymax - 3],
        "bottom_right_outer": [xmin + 0.90 * (xmax - xmin), ymax - 3],
        "left_side_outer": [xmin + 3, 0.5 * (ymin + ymax)],
        "right_side_outer": [xmax - 3, 0.5 * (ymin + ymax)],
    }
    points = {}
    for name, (u, v) in pixels.items():
        points[name] = {}
        for arm in ("left", "right"):
            projection = pixel_to_arm(args, "front", u, v, arm, 0.175)
            points[name][arm] = projection["pointArmBaseM"]
            points[name][arm + "RoundTrip"] = projection.get("roundTripPixel")
    demonstration_candidates = {}
    for name, (u, v) in demo_pixels.items():
        demonstration_candidates[name] = {
            arm: pixel_to_arm(args, "front", u, v, arm, 0.175)["pointArmBaseM"]
            for arm in ("left", "right")
        }
    debug_path = None
    try:
        from PIL import ImageDraw
        debug_dir = args.package / "debug"
        debug_dir.mkdir(parents=True, exist_ok=True)
        debug_path = debug_dir / ("towel_projection_%d.jpg" % int(time.time() * 1000))
        debug_image = Image.fromarray(image).convert("RGB")
        draw = ImageDraw.Draw(debug_image)
        draw.rectangle((xmin, ymin, xmax, ymax), outline=(255, 255, 0), width=2)
        for name, (u, v) in {**pixels, **demo_pixels}.items():
            color = (255, 80, 80) if name in pixels else (80, 255, 80)
            radius = 5 if name in pixels else 4
            draw.ellipse((u - radius, v - radius, u + radius, v + radius),
                         outline=color, width=2)
            draw.text((u + 6, v - 8), name, fill=color)
        for values in points.values():
            for key, value in values.items():
                if key.endswith("RoundTrip") and isinstance(value, list):
                    u, v = value
                    draw.rectangle((u - 3, v - 3, u + 3, v + 3), outline=(0, 255, 255), width=2)
        debug_image.save(str(debug_path), quality=92)
    except Exception:
        debug_path = None
    return {"available": True, "bbox": [xmin, ymin, xmax - xmin + 1, ymax - ymin + 1],
            "tableZM": 0.175, "tableZMSource": "projection_seed_only",
            "pixels": pixels, "points": points,
            "demonstrationPixels": demo_pixels,
            "demonstrationCandidates": demonstration_candidates,
            "candidateSelection": "model selects edge/side from instruction and current image",
            "contactPolicy": "projected points seed x/y only; use wrist RGB and micro_adjust for OOD table-height/contact refinement",
            "projectionDebugImage": str(debug_path.relative_to(args.package)) if debug_path else None,
            "safetyExclusions": safety_exclusions(),
            "semantic": "live visual projection; use only after observing current image"}


def towel_centering_plan(args: argparse.Namespace) -> Dict[str, Any]:
    """Return a live-image centering plan without publishing robot motion."""
    targets = towel_targets(args)
    if not targets.get("available"):
        return {"available": False, "error": targets.get("error", "towel_not_visible")}
    xmin, ymin, width, height = targets["bbox"]
    center = [xmin + width / 2.0, ymin + height / 2.0]
    return {
        "available": True,
        "phase": "center_before_folding",
        "centerPixel": center,
        "bbox": targets["bbox"],
        "candidateGroups": targets.get("demonstrationPixels", {}),
        "strategy": [
            "判断当前毛巾是否已经处于可折叠的中心区域，已在中心时跳过整理",
            "否则选择距离中心偏差最大且与另一臂保持距离的外侧衣摆候选",
            "先悬停，再用腕部 RGB 和 micro_adjust 接近，闭爪后确认 graspVerification",
            "沿桌面方向向当前中心拖拽，分段观察，不复制 demonstration 的绝对坐标",
            "确认毛巾中心和朝向稳定后释放，再重新调用 towel_targets 开始 instruction 折叠",
        ],
        "motionPublished": False,
        "semantic": "live centering decision only; model chooses arm, candidate and deltas",
    }


def puzzle_scene(args: argparse.Namespace) -> Dict[str, Any]:
    """Return T3 ordering semantics and a live visual planning contract."""
    instruction = str(getattr(args, "instruction", ""))
    aliases = {
        "carrot": ("carrot", "orange root vegetable"),
        "eggplant": ("eggplant", "purple elongated vegetable"),
        "broccoli": ("broccoli", "green floret vegetable"),
        "corn": ("corn", "maize", "yellow cob"),
        "cucumber": ("cucumber", "green cucumber"),
    }
    lowered = instruction.lower()
    found = []
    for canonical, terms in aliases.items():
        positions = [lowered.find(term) for term in terms if lowered.find(term) >= 0]
        if positions:
            found.append((min(positions), canonical))
    order = [name for _, name in sorted(found)]
    return {
        "available": True,
        "task": "T3",
        "instruction": instruction,
        "targetOrderFromText": order,
        "visualRequirement": "identify each current staging object and matching board slot from live RGB before moving",
        "motionProtocol": [
            "choose current object pixel and slot center pixel from the image",
            "project each pixel with pixel_to_arm using the selected arm",
            "hover above the object with explicit TCP pitch/yaw/roll; use pitch≈25–35° when the J5 preflight is near its upper bound",
            "treat the table projection as a seed only; preflight contact near the demonstrated lower TCP height and descend in small observed increments",
            "descend with micro_adjust and verify gripper opening plus wrist RGB",
            "move to the matching slot, align orientation, release, reobserve placement",
        ],
        "absoluteCoordinates": "none; all object and slot coordinates must come from the current scene",
    }


def towel_measure(args: argparse.Namespace) -> Dict[str, Any]:
    """Lightweight independent blue-towel visual progress evidence."""
    image = np.asarray(Image.open(io.BytesIO(request_bytes(
        args.image_base_url + "/live/front.jpg"))).convert("RGB"))
    r, g, b = image[..., 0].astype(np.int16), image[..., 1].astype(np.int16), image[..., 2].astype(np.int16)
    mask = (b > 70) & (b > r + 25) & (b > g + 5)
    import cv2
    components, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    component = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) if components > 1 else 0
    selected = labels == component
    ys, xs = np.where(selected)
    if not len(xs) or int(selected.sum()) < 500:
        return {"available": False, "reason": "blue_towel_mask_empty"}
    width = int(xs.max() - xs.min() + 1)
    height = int(ys.max() - ys.min() + 1)
    return {"available": True, "maskPixels": int(selected.sum()), "bbox": [int(xs.min()), int(ys.min()), width, height],
            "bboxArea": int(width * height), "fillRatio": float(selected.sum() / max(1, width * height))}


def training_prior(args: argparse.Namespace, stride: int = 3) -> Dict[str, Any]:
    """Return reviewed full-episode phases without flooding the model context."""
    rows = _training_rows(args)
    stride = max(1, int(stride))
    waypoints = []
    for row in rows[::stride]:
        waypoints.append({"frame": row["frame"], "timeSec": row["timeSec"],
                          "eef20": _row_eef20(row)})
    return {"available": True, "source": args.training_prior_path,
            "semantic": "reviewed real-data T2 full-episode prior; feedback remains authoritative",
            "phases": {name: list(bounds) for name, bounds in _T2_PHASES.items()},
            "waypoints": waypoints}


_T2_PHASES = {
    "approach": (0, 150),
    "first_fold": (150, 600),
    "second_fold": (600, 1110),
    "home": (1110, 1503),
}


def _training_rows(args: argparse.Namespace) -> List[Dict[str, Any]]:
    prior_path = Path(args.training_prior_path)
    if not prior_path.is_file():
        raise ValueError("T2 training prior unavailable; supply a reviewed file via PYRUA_T2_TRAINING_PRIOR or --training-prior-path")
    payload = json.loads(prior_path.read_text(encoding="utf-8"))
    rows = []
    for row in payload.get("rows", []):
        left = row.get("leftPoseXyzXyzw", [])
        right = row.get("rightPoseXyzXyzw", [])
        if len(left) == 7 and len(right) == 7 and np.linalg.norm(np.asarray(left[:3])) > 0.01:
            rows.append(row)
    if not rows:
        raise ValueError("training prior contains no valid EEF rows")
    return rows


def _row_eef20(row: Dict[str, Any]) -> List[float]:
    target = []
    for key in ("leftPoseXyzXyzw", "rightPoseXyzXyzw"):
        pose = row[key]
        matrix = Rotation.from_quat(pose[3:7]).as_matrix()
        target.extend(float(v) for v in pose[:3])
        target.extend(float(v) for v in matrix[:, :2].reshape(-1, order="F"))
        grip_index = 6 if key.startswith("left") else 13
        target.append(float(np.clip(row["joint14"][grip_index] / 0.08, 0.0, 1.0)))
    return target


def _calibrated_towel_rot6d(args: argparse.Namespace, arm: str) -> List[float]:
    rows = _training_rows(args)
    row = min(rows, key=lambda item: abs(int(item["frame"]) - 150))
    values = _row_eef20(row)
    return values[3:9] if arm == "left" else values[13:19]


def _calibrated_towel_joint_seed(args: argparse.Namespace) -> List[float]:
    rows = _training_rows(args)
    row = min(rows, key=lambda item: abs(int(item["frame"]) - 150))
    return [float(v) for v in row["joint14"]]


def training_phase(args: argparse.Namespace, phase: str, stride: int = 3) -> Dict[str, Any]:
    """Execute one semantically atomic T2 phase from a reviewed real trajectory."""
    if phase not in _T2_PHASES:
        raise ValueError("phase must be approach, first_fold, second_fold or home")
    rows = _training_rows(args)
    start, end = _T2_PHASES[phase]
    selected = [row for row in rows if start <= int(row["frame"]) <= end]
    if not selected:
        raise ValueError("training prior has no rows for phase " + phase)
    points = selected[::max(1, int(stride))]
    if points[-1] is not selected[-1]:
        points.append(selected[-1])
    return {"phase": phase, "source": args.training_prior_path,
            "strideFrames": max(1, int(stride)),
            "waypoints": [{"frame": int(row["frame"]), "timeSec": float(row["timeSec"]),
                           "eef20": _row_eef20(row)} for row in points]}


def acwm_forecast(args: argparse.Namespace, observation: Dict[str, Any], trace: Path) -> Dict[str, Any]:
    """Request one real-anchor LingBot forecast using the native v1 contract."""
    if not args.acwm_url:
        return {"available": False, "error": "ACWM endpoint is not configured"}
    token = Path(args.acwm_token_file).read_text(encoding="utf-8").strip() if args.acwm_token_file else ""
    head = resized_rgb(request_bytes(args.image_base_url + "/live/front.jpg"), 320, 256)
    left = resized_rgb(request_bytes(args.image_base_url + "/live/left.jpg"), 160, 128)
    right = resized_rgb(request_bytes(args.image_base_url + "/live/right.jpg"), 160, 128)
    current = np.asarray(observation["eef20"], dtype=np.float32)
    actions = np.repeat(current[None, :], 32, axis=0)
    metadata = {
        "schema": "pyrualean.acwm.v1",
        "action_contract": "physical_EE20_absolute_column_major_rot6D_gripper01_25Hz",
        "model_id": args.acwm_model_id,
        "current_frame": 0, "window_index": 0, "seed": 0,
        "denoise_steps": 25, "instruction": args.instruction,
        "history_kind": "real_agilex_live",
        "model_condition_semantics": "real_agilex_C_v7",
        "plan_id": "real_agilex_live_plan_v1",
        "base_plan_id": "real_agilex_live_plan_v1",
        "snapshot_hash": hashlib.sha256(current.tobytes()).hexdigest(),
    }
    archive = io.BytesIO()
    np.savez_compressed(
        archive,
        metadata=np.asarray(json.dumps(metadata)),
        history_frame_indices=np.asarray([0], dtype=np.int64),
        history_state=current[None, :], actions=actions,
        action_valid=np.ones(32, dtype=np.int8),
        action_mask=np.ones((32, 20), dtype=np.int8),
        terminal_padding=np.zeros(32, dtype=np.int8),
        cam_head=head[None, ...], cam_left_wrist=left[None, ...], cam_right_wrist=right[None, ...],
    )
    payload = archive.getvalue()
    digest = hashlib.sha256(payload).hexdigest()
    request = urllib.request.Request(
        args.acwm_url.rstrip("/") + "/predict", data=payload, method="POST",
        headers={"Authorization": "Bearer " + token, "Content-Type": "application/octet-stream",
                 "X-Content-SHA256": digest},
    )
    try:
        with urllib.request.urlopen(request, timeout=args.acwm_timeout) as response:
            output = response.read()
    except Exception as exc:
        return {"available": False, "error": str(exc)}
    with np.load(io.BytesIO(output), allow_pickle=False) as result:
        info = json.loads(str(result["metadata"].item()))
        forecast_dir = args.package / "forecasts"
        forecast_dir.mkdir(parents=True, exist_ok=True)
        saved = []
        for name in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
            if name not in result:
                continue
            frames = np.asarray(result[name])
            camera_dir = forecast_dir / name
            camera_dir.mkdir(parents=True, exist_ok=True)
            for index, frame in enumerate(frames):
                path = camera_dir / ("%02d.png" % index)
                Image.fromarray(frame.astype(np.uint8), "RGB").save(path)
                saved.append(str(path.relative_to(args.package)))
    value = {"available": True, "metadata": info, "frames": saved,
             "requestSha256": digest, "outputBytes": len(output)}
    args._forecast_images = saved
    write_event(trace, "forecast", result=value)
    return value


def deepseek_request(api_key: str, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]],
                     model: str, timeout: float, reasoning_effort: str,
                     max_tokens: int) -> Dict[str, Any]:
    body = {
        "model": model, "messages": messages, "tools": tools,
        "tool_choice": "auto", "reasoning_effort": reasoning_effort,
        "max_tokens": max_tokens,
    }
    return request_json("https://api.deepseek.com/chat/completions", method="POST", body=body,
                        headers={"Authorization": "Bearer " + api_key}, timeout=timeout)


def compact_messages(messages: List[Dict[str, Any]], keep_message_window: int) -> List[Dict[str, Any]]:
    """Keep a longer recent visual window while bounding image context growth."""
    result = []
    keep_images_from = max(0, len(messages) - max(2, keep_message_window))
    for index, message in enumerate(messages):
        value = dict(message)
        content = value.get("content")
        if index < keep_images_from and isinstance(content, list):
            text = [part.get("text", "") for part in content if part.get("type") == "text"]
            value["content"] = "\n".join(text) + "\n[previous image frames omitted]"
        result.append(value)
    return result


def tool_specs(condition: str, task_id: str = "") -> List[Dict[str, Any]]:
    task_name = str(task_id).upper()
    if task_name == "T2":
        task_tools = (
            "robo.towel_centering_plan() for the optional live T2 centering phase, "
            "robo.towel_targets() for live towel geometry, and robo.demonstration_skill() "
            "for the relative T2 skill prior. robo.check_target([x,y,z], arm='left'|'right', "
            "pitch=degrees, yaw=degrees, roll=degrees) is available for no-motion IK, "
            "joint-limit and clearance checks before contact."
        )
    elif task_name == "T3":
        task_tools = (
            "robo.puzzle_scene() for the live T3 object-order and placement protocol, "
            "robo.puzzle_demonstration_skill() for a relative single-object place phase pattern, "
            "and robo.check_target([x,y,z], arm='left'|'right', pitch=degrees, "
            "yaw=degrees, roll=degrees) for no-motion IK, joint-limit and clearance checks."
        )
    else:
        task_tools = "Only use perception tools explicitly applicable to the current task."
    return [
        {"type": "function", "function": {
            "name": "python",
            "description": (
                "Run a PyRUA Python cell. Available calls are robo.observe(), robo.show(), "
                "robo.describe_robot() for the coordinate and action contract, "
                "robo.pixel_to_arm('front', u, v, arm='left' or 'right', table_z_m=0.175), "
                "with u,v measured in the current live 640x360 front image, "
                "robo.fixed_front_target_snapshot(u, v, radius=24) before a grasp and "
                "robo.fixed_front_target_check() after lifting to verify that the object left its original fixed view, "
                "robo.update_todo('short persistent plan') to retain phase and recovery state, "
                "robo.move_to([x,y,z], arm='left'|'right', pitch=degrees, yaw=degrees, roll=degrees). "
                "This sets the full TCP orientation and may make a large change; let IK and safety "
                "checks validate it. If pitch/yaw/roll are omitted, the current orientation is kept. "
                "Omit pitch/yaw/roll for hover and side-hem approach, and provide all three angles "
                "for a validated final contact pose, "
                "robo.move_relative([dx,dy,dz], arm='left'|'right') for a generic relative step, "
                "robo.micro_adjust([dx,dy,dz], arm='left'|'right') for one bounded 30 mm-per-axis "
                "fine adjustment followed by a fresh observation, "
                "robo.move_to([x,y,z], arm='left' or 'right'), robo.set_gripper(value, arm=...), "
                "robo.move_eef20(list_of_20_numbers), and robo.forecast() in C. "
                "Never retry a target inside an exclusion box. "
                "EEF20 order is left xyz+rot6d+gripper01 followed by right xyz+rot6d+gripper01."
                + " " + task_tools
            ),
            "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]},
        }},
        {"type": "function", "function": {
            "name": "finish", "description": "End the episode after success or when progress is impossible.",
            "parameters": {"type": "object", "properties": {
                "status": {"type": "string", "enum": ["success", "failure", "stuck"]},
                "summary": {"type": "string"},
            }, "required": ["status", "summary"]},
        }},
    ]


def live_user_message(args: argparse.Namespace, observation: Dict[str, Any]) -> Dict[str, Any]:
    todo = getattr(args, "_todo_state", "")
    failed = sorted(getattr(args, "_failed_targets", set()))
    parts: List[Dict[str, Any]] = [{"type": "text", "text": (
        "Current live Agilex observation follows. Use python for every robot operation. "
        "The front image coordinate system is exactly 640x360 pixels. Use the current frame, "
        "not coordinates remembered from an earlier frame.\n"
        + "Robot action contract: " + json.dumps(robot_description(), ensure_ascii=False)
        + "\n" + json.dumps(observation, ensure_ascii=False)
        + ("\nPersistent task state: " + todo if todo else "")
        + ("\nPreviously rejected target fingerprints: " + json.dumps(failed) if failed else ""))}]
    camera_labels = {
        "front": "Front fixed global view",
        "left": "Left wrist static observer view",
        "right": "Right wrist moving-arm close view",
    }
    for camera in ("front", "left", "right"):
        try:
            parts.append({"type": "text", "text": camera_labels[camera]})
            parts.append(image_part(request_bytes(args.image_base_url + "/live/" + camera + ".jpg")))
        except Exception as exc:
            parts[0]["text"] += "\nimage_error=" + camera + ":" + str(exc)
    forecast_images = list(getattr(args, "_forecast_images", []))
    args._forecast_images = []
    for relative in forecast_images:
        try:
            parts.append({"type": "text", "text": "Forecast frame: " + relative})
            parts.append(image_part((args.package / relative).read_bytes()))
        except Exception as exc:
            parts[0]["text"] += "\nforecast_image_error=" + str(exc)
    return {"role": "user", "content": parts}


def execute_python(code: str, args: argparse.Namespace, bridge_headers: Dict[str, str],
                   trace: Path) -> Tuple[Dict[str, Any], bool]:
    if not hasattr(args, "_todo_state"):
        args._todo_state = ""
    if not hasattr(args, "_failed_targets"):
        args._failed_targets = set()
    if not hasattr(args, "_observed_since_action"):
        args._observed_since_action = True
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        return {"error": "python_syntax_error: " + str(exc)}, False
    literal_env: Dict[str, Any] = {}
    for statement in tree.body:
        if isinstance(statement, (ast.Assign, ast.AnnAssign)):
            try:
                value_node = statement.value
                value = safe_literal(value_node, literal_env)
                targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
                for target_node in targets:
                    if isinstance(target_node, ast.Name):
                        literal_env[target_node.id] = value
            except Exception:
                pass
    literal = lambda node: safe_literal(node, literal_env)
    outputs: List[Dict[str, Any]] = []
    moved = False
    call_names = [node.func.attr for node in ast.walk(tree)
                  if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                  and isinstance(node.func.value, ast.Name) and node.func.value.id == "robo"]
    action_names = {"move_to", "move_relative", "micro_adjust", "set_gripper", "move_eef20", "training_phase"}
    if len([name for name in call_names if name in action_names]) > 1:
        result = {"error": "Real Agilex adapter executes one stateful robot action per Python cell. "
                           "Split the plan, observe feedback, then issue the next action."}
        write_event(trace, "multiple_action_boundary_error", result=result, code=code)
        return result, False
    if "check_target" in call_names and action_names.intersection(call_names):
        result = {"error": "check_target must be issued in its own Python cell. "
                           "Inspect its result before issuing the motion or gripper action."}
        write_event(trace, "target_check_boundary_error", result=result, code=code)
        return result, False
    if args.condition == "C" and "forecast" in call_names and action_names.intersection(call_names):
        result = {"error": "C v7 requires forecast and physical action in separate Python cells. "
                           "Review the returned forecast images, then issue the action in the next cell."}
        write_event(trace, "forecast_execution_boundary_error", result=result, code=code)
        return result, False
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        owner = node.func.value
        if not isinstance(owner, ast.Name) or owner.id != "robo":
            continue
        name = node.func.attr
        if name in ("observe", "state", "show", "image"):
            outputs.append({"tool": name, "observation": request_json(args.bridge_url + "/observation")})
            args._observed_since_action = True
            continue
        if name in ("describe_robot", "robot_description"):
            outputs.append({"tool": name, "result": robot_description()})
            continue
        if name == "update_todo":
            if not node.args:
                outputs.append({"tool": name, "error": "update_todo requires a short plan string"})
                continue
            try:
                value = literal(node.args[0])
            except Exception as exc:
                outputs.append({"tool": name, "error": "todo must be a literal string: " + str(exc)})
                continue
            if not isinstance(value, str) or not value.strip():
                outputs.append({"tool": name, "error": "todo must be a non-empty string"})
                continue
            args._todo_state = value.strip()[:1000]
            outputs.append({"tool": name, "saved": True, "todo": args._todo_state})
            write_event(trace, "update_todo", todo=args._todo_state)
            continue
        if name == "pixel_to_arm":
            if len(node.args) < 3:
                outputs.append({"tool": name, "error": "pixel_to_arm requires camera,u,v"})
                continue
            try:
                camera = str(literal(node.args[0]))
                u = float(literal(node.args[1]))
                v = float(literal(node.args[2]))
                arm = "left"
                table_z = 0.10
                # Accept both the documented keyword form and the natural
                # positional form pixel_to_arm(camera, u, v, arm, table_z).
                # Older runs used the latter, and silently falling back to
                # 0.10 m produced a wrong table intersection.
                if len(node.args) >= 4:
                    arm = str(literal(node.args[3]))
                if len(node.args) >= 5:
                    table_z = float(literal(node.args[4]))
                for keyword in node.keywords:
                    if keyword.arg == "arm":
                        arm = str(literal(keyword.value))
                    elif keyword.arg == "table_z_m":
                        table_z = float(literal(keyword.value))
                outputs.append({"tool": name, "result": pixel_to_arm(args, camera, u, v, arm, table_z)})
            except Exception as exc:
                outputs.append({"tool": name, "error": str(exc)})
            continue
        if name in ("fixed_front_target_snapshot", "fixed_front_target_check"):
            try:
                if name == "fixed_front_target_snapshot":
                    if len(node.args) < 2:
                        raise ValueError("fixed_front_target_snapshot requires u,v")
                    u = float(literal(node.args[0]))
                    v = float(literal(node.args[1]))
                    radius = 24
                    for keyword in node.keywords:
                        if keyword.arg == "radius":
                            radius = int(literal(keyword.value))
                    result = fixed_front_patch(args, u, v, radius)
                    if result.get("valid"):
                        args._fixed_front_reference = result
                        result = {**result, "stored": True,
                                  "semantic": "reference patch before grasp; fixed camera only"}
                    outputs.append({"tool": name, "result": result})
                    write_event(trace, name, result=result)
                else:
                    reference = getattr(args, "_fixed_front_reference", None)
                    if not isinstance(reference, dict) or not reference.get("valid"):
                        raise ValueError("call fixed_front_target_snapshot(u,v) before lifting")
                    current = fixed_front_patch(args, reference["pixel"][0], reference["pixel"][1],
                                                reference["radiusPx"])
                    changed = bool(current.get("patchHash") != reference.get("patchHash"))
                    result = {"valid": bool(current.get("valid")), "changed": changed,
                              "reference": reference, "current": current,
                              "semantic": "changed means the fixed-front patch changed; inspect the image before transport"}
                    outputs.append({"tool": name, "result": result})
                    write_event(trace, name, result=result)
            except Exception as exc:
                outputs.append({"tool": name, "error": str(exc),
                                "errorCategory": "fixed_front_verification"})
            continue
        if name in ("towel_targets", "towel_centering_plan", "demonstration_skill") and str(getattr(args, "task_id", "")).upper() != "T2":
            outputs.append({"tool": name, "published": False,
                            "error": "task-specific towel tool is available only for T2",
                            "errorCategory": "task_tool_unavailable", "retryable": False})
            continue
        if name in ("puzzle_scene", "puzzle_demonstration_skill"):
            if str(getattr(args, "task_id", "")).upper() != "T3":
                outputs.append({"tool": name, "published": False,
                                "error": "T3 puzzle tools are available only for T3",
                                "errorCategory": "task_tool_unavailable", "retryable": False})
            else:
                result = puzzle_scene(args) if name == "puzzle_scene" else puzzle_demonstration_skill()
                outputs.append({"tool": name, "result": result})
                write_event(trace, name, result=result)
            continue
        if name == "check_target":
            try:
                if not node.args:
                    raise ValueError("check_target requires [x,y,z]")
                xyz = literal(node.args[0])
                if not isinstance(xyz, (list, tuple)) or len(xyz) < 3:
                    raise ValueError("check_target requires [x,y,z]")
                arm = "left"
                rpy = {"roll": None, "pitch": None, "yaw": None}
                for keyword in node.keywords:
                    if keyword.arg == "arm":
                        arm = str(literal(keyword.value))
                    elif keyword.arg in rpy:
                        rpy[keyword.arg] = float(literal(keyword.value))
                if arm not in ("left", "right"):
                    raise ValueError("arm must be left or right")
                current = request_json(args.bridge_url + "/observation")
                target = list(current["eef20"])
                offset = 0 if arm == "left" else 10
                target[offset:offset + 3] = [float(xyz[0]), float(xyz[1]), float(xyz[2])]
                if any(value is not None for value in rpy.values()):
                    if any(value is None for value in rpy.values()):
                        raise ValueError("pitch, yaw and roll must be supplied together")
                    target[offset + 3:offset + 9] = rot6d_from_rpy_degrees(
                        rpy["roll"], rpy["pitch"], rpy["yaw"])
                result = request_json(args.bridge_url + "/plan", method="POST", body={"eef20": target})
                plan = result.get("plan") if isinstance(result, dict) else None
                joint_actions = plan.get("jointActions") if isinstance(plan, dict) else None
                if result.get("success") is True and isinstance(joint_actions, list) and joint_actions:
                    lower = [-2.6179, 0.0, -2.967, -1.745, -1.22, -2.09439, 0.0] * 2
                    upper = [2.6179, 3.14, 0.0, 1.745, 1.22, 2.09439, 0.08] * 2
                    margin = joint_limit_margin_rad()
                    planned = [float(v) for v in joint_actions[0]]
                    near_limit = [index for index, value in enumerate(planned)
                                  if value < lower[index] + margin or value > upper[index] - margin]
                    if near_limit:
                        result = {"success": False, "error": "target rejected with joint-limit margin",
                                  "errorCategory": "joint_limit_margin", "retryable": True,
                                  "jointIndices": near_limit, "marginRad": margin, "plan": plan}
                outputs.append({"tool": name, "published": False, "arm": arm,
                                "target": target, "result": result})
                if result.get("success") is True:
                    args._last_target_check_arm = arm
                write_event(trace, "target_check", arm=arm, target=target, result=result)
            except Exception as exc:
                outputs.append({"tool": name, "published": False, "error": str(exc),
                                "errorCategory": "target_check_failed", "retryable": False})
                write_event(trace, "target_check", error=str(exc))
            continue
        if name == "towel_targets":
            try:
                result = towel_targets(args)
                args._latest_towel_targets = result
                outputs.append({"tool": name, "result": result})
                write_event(trace, "towel_targets", result=result)
            except Exception as exc:
                outputs.append({"tool": name, "error": str(exc)})
            continue
        if name == "towel_centering_plan":
            try:
                result = towel_centering_plan(args)
                outputs.append({"tool": name, "result": result})
                write_event(trace, "towel_centering_plan", result=result)
            except Exception as exc:
                outputs.append({"tool": name, "error": str(exc)})
            continue
        if name == "demonstration_skill":
            result = demonstration_skill()
            outputs.append({"tool": name, "result": result})
            write_event(trace, "demonstration_skill", result=result)
            continue
        if name == "training_prior":
            outputs.append({"tool": name, "error": "training prior is internal calibration data and is not exposed during benchmark execution"})
            continue
        if name == "training_phase":
            outputs.append({"tool": name, "published": False,
                            "error": "training trajectory replay is disabled for benchmark execution; "
                                     "use robo.towel_targets() and plan from the current live image"})
            continue
            current = request_json(args.bridge_url + "/observation")
            forecast = None
            if args.condition == "C" and name != "set_gripper":
                forecast = getattr(args, "_forecast_ready", None)
                if not forecast:
                    forecast = acwm_forecast(args, current, trace)
                    outputs.append({"tool": "forecast_required_before_action", "result": forecast})
                    if forecast.get("available"):
                        args._forecast_ready = forecast
                    outputs.append({"tool": name, "published": False,
                                    "error": "C v7 phase must follow forecast in the next Python cell"})
                    continue
            published = 0
            errors = []
            previous = list(current["eef20"])
            if args.execute_actions:
                phase_start, phase_end = _T2_PHASES[phase]
                all_rows = [row for row in _training_rows(args)
                            if phase_start <= int(row["frame"]) <= phase_end]
                last_frame = int(round(float(phase_result["waypoints"][0]["frame"]))) - 1
                for waypoint in phase_result["waypoints"]:
                    coarse_frame = int(waypoint["frame"])
                    candidate_rows = [row for row in all_rows
                                      if last_frame < int(row["frame"]) <= coarse_frame]
                    if not candidate_rows:
                        candidate_rows = [next(row for row in all_rows
                                               if int(row["frame"]) == coarse_frame)]
                    # A coarse sample can cross an IK branch even when its Cartesian
                    # displacement is small. Retry that interval at native frame
                    # spacing before abandoning the semantic phase.
                    attempts = [next((row for row in candidate_rows
                                      if int(row["frame"]) == coarse_frame), candidate_rows[-1])]
                    step_error = target_step_error(_row_eef20(attempts[0]), previous)
                    if step_error or len(candidate_rows) > 1:
                        attempts = candidate_rows
                    advanced = False
                    for row in attempts:
                        target = _row_eef20(row)
                        step_error = target_step_error(target, previous)
                        if step_error:
                            continue
                        try:
                            result = request_json(args.bridge_url + "/execute", method="POST",
                                                  headers=bridge_headers,
                                                  body={"execute": True, "eef20": target,
                                                        "holdSeconds": 0.05,
                                                        "expectedEef20": previous})
                            published += 1
                            previous = list(target)
                            last_frame = int(row["frame"])
                            advanced = True
                            write_event(trace, "training_phase_waypoint", phase=phase,
                                        frame=last_frame, result=result)
                        except Exception as exc:
                            errors.append({"frame": int(row["frame"]), "error": str(exc)})
                            break
                    if not advanced:
                        if not errors:
                            errors.append({"frame": coarse_frame, "error": "no continuous IK waypoint accepted"})
                        break
            else:
                published = 0
            if forecast:
                write_event(trace, "forecast_action_binding",
                            forecastRequestSha256=forecast.get("requestSha256"),
                            action={"phase": phase, "waypoints": len(phase_result["waypoints"])},
                            tool=name)
                args._forecast_ready = None
            outputs.append({"tool": name, "phase": phase,
                            "waypoints": len(phase_result["waypoints"]),
                            "published": published, "errors": errors})
            moved = moved or bool(published)
            continue
        if name == "forecast":
            if args.condition != "C":
                outputs.append({"tool": name, "status": "error", "error": "forecast is available only in C v7"})
            else:
                result = acwm_forecast(args, request_json(args.bridge_url + "/observation"), trace)
                outputs.append({"tool": name, "result": result})
                if result.get("available"):
                    args._forecast_ready = result
            continue
        if name in ("move_to", "move_relative", "micro_adjust", "set_gripper"):
            # Keep the public surface close to the simulation API.  The pose
            # is interpreted in the selected Piper per-arm base frame.  A
            # common calibrated table/world frame is a separate adapter
            # requirement and is never silently assumed here.
            arm = "left"
            if name in ("move_to", "move_relative", "micro_adjust", "set_gripper") and len(node.args) >= 2:
                try:
                    arm = str(literal(node.args[1]))
                except Exception:
                    pass
            for keyword in node.keywords:
                if keyword.arg == "arm":
                    try:
                        arm = str(literal(keyword.value))
                    except Exception:
                        arm = "left"
            if arm not in ("left", "right"):
                outputs.append({"tool": name, "error": "arm must be left or right"})
                continue
            current = request_json(args.bridge_url + "/observation")
            forecast = None
            if args.condition == "C" and name != "set_gripper":
                forecast = getattr(args, "_forecast_ready", None)
                if not forecast:
                    forecast = acwm_forecast(args, current, trace)
                    outputs.append({"tool": "forecast_required_before_action", "result": forecast})
                    if forecast.get("available"):
                        args._forecast_ready = forecast
                    continue
                if not forecast.get("available"):
                    outputs.append({"tool": name, "published": False,
                                    "error": "C v7 action withheld because forecast was unavailable"})
                    continue
            target = list(current["eef20"])
            offset = 0 if arm == "left" else 10
            orientation_mode = "current"
            explicit_rotation = None
            public_rpy = None
            if name in ("move_to", "move_relative", "micro_adjust"):
                if not node.args:
                    outputs.append({"tool": name, "error": f"{name} requires a three-number list"})
                    continue
                try:
                    xyz = literal(node.args[0])
                except Exception as exc:
                    outputs.append({"tool": name, "error": f"{name} target must be a literal [x,y,z]: " + str(exc)})
                    continue
                if not isinstance(xyz, (list, tuple)) or len(xyz) < 3:
                    outputs.append({"tool": name, "error": f"{name} requires [x,y,z]"})
                    continue
                if name == "move_to":
                    target[offset:offset + 3] = [float(xyz[0]), float(xyz[1]), float(xyz[2])]
                else:
                    if name == "micro_adjust":
                        delta = [float(xyz[i]) for i in range(3)]
                        cap = micro_adjust_cap_m()
                        if any(abs(value) > cap for value in delta):
                            outputs.append({"tool": name, "published": False,
                                            "error": "micro_adjust delta must be within ±%.4f m per axis" % cap,
                                            "errorCategory": "micro_adjust_limit", "retryable": False})
                            continue
                    target[offset:offset + 3] = [target[offset + i] + float(xyz[i]) for i in range(3)]
                for keyword in node.keywords:
                    if keyword.arg == "orientation":
                        orientation_mode = str(literal(keyword.value))
                    elif keyword.arg in ("pitch", "yaw", "roll"):
                        if public_rpy is None:
                            public_rpy = {"roll": None, "pitch": None, "yaw": None}
                        public_rpy[keyword.arg] = float(literal(keyword.value))
                if public_rpy is not None:
                    if any(public_rpy[key] is None for key in ("roll", "pitch", "yaw")):
                        outputs.append({"tool": name, "error": "pitch, yaw and roll must be supplied together in degrees"})
                        continue
                    explicit_rotation = rot6d_from_rpy_degrees(
                        public_rpy["roll"], public_rpy["pitch"], public_rpy["yaw"])
                if explicit_rotation is not None:
                    if not isinstance(explicit_rotation, (list, tuple)) or len(explicit_rotation) != 6:
                        outputs.append({"tool": name, "error": "internal orientation conversion error"})
                        continue
                    try:
                        explicit_rotation = [float(value) for value in explicit_rotation]
                    except (TypeError, ValueError) as exc:
                        outputs.append({"tool": name, "error": "internal orientation conversion error: " + str(exc)})
                        continue
                    if not np.isfinite(np.asarray(explicit_rotation, dtype=np.float64)).all():
                        outputs.append({"tool": name, "error": "internal orientation conversion error"})
                        continue
                    target[offset + 3:offset + 9] = explicit_rotation
                    orientation_mode = "explicit"
                if orientation_mode == "towel":
                    target[offset + 3:offset + 9] = _calibrated_towel_rot6d(args, arm)
                elif orientation_mode not in ("current", "explicit"):
                    outputs.append({"tool": name, "error": "orientation must be current or towel"})
                    continue
            else:
                if not node.args:
                    outputs.append({"tool": name, "error": "set_gripper requires a value"})
                    continue
                try:
                    value = float(literal(node.args[0]))
                except Exception:
                    value = 1.0
                target[offset + 9] = max(0.0, min(1.0, value))
                if (str(getattr(args, "task_id", "")).upper() in ("T2", "T3") and value < 0.5
                        and getattr(args, "_last_target_check_arm", None) != arm):
                    outputs.append({"tool": name, "published": False,
                                    "error": "closing requires a successful check_target for this arm first",
                                    "errorCategory": "missing_target_check", "retryable": True})
                    continue
                if (str(getattr(args, "task_id", "")).upper() in ("T2", "T3") and value < 0.5
                        and not getattr(args, "_observed_since_action", False)):
                    outputs.append({"tool": name, "published": False,
                                    "error": "observe the wrist and front cameras after the contact move before closing",
                                    "errorCategory": "missing_post_move_observation", "retryable": True})
                    continue
            seeded_towel = name in ("move_to", "move_relative", "micro_adjust") and orientation_mode == "towel"
            blocked = blocked_pose_error(target, arm)
            if blocked:
                category = action_error_class(blocked)
                args._failed_targets.add(failed_target_key(target))
                outputs.append({"tool": name, "published": False, "error": blocked,
                                "errorCategory": category, "retryable": False})
                write_event(trace, "safety_exclusion_block", arm=arm, target=target, error=blocked)
                continue
            if failed_target_key(target) in args._failed_targets:
                error = "same target was rejected earlier; re-observe and choose a different target"
                outputs.append({"tool": name, "published": False, "error": error,
                                "errorCategory": "repeat_failed_target", "retryable": False})
                continue
            if (str(getattr(args, "task_id", "")).upper() in ("T2", "T3")
                    and not getattr(args, "_observed_since_action", False)):
                outputs.append({"tool": name, "published": False,
                                "error": "observe the current cameras after the previous action before issuing another action",
                                "errorCategory": "missing_post_action_observation", "retryable": True})
                continue
            step_error = target_step_error(target, current["eef20"])
            if step_error and not seeded_towel:
                args._failed_targets.add(failed_target_key(target))
                outputs.append({"tool": name, "published": False, "error": step_error,
                                "errorCategory": "target_unreachable", "retryable": False})
                continue
            if not args.execute_actions:
                outputs.append({"tool": name, "published": False, "eef20": target})
            else:
                try:
                    body = {"execute": True, "eef20": target, "holdSeconds": 0.1,
                            "expectedEef20": current["eef20"]}
                    if name == "micro_adjust":
                        body["microAdjust"] = True
                    if seeded_towel:
                        body["jointSeed14"] = _calibrated_towel_joint_seed(args)
                        body["seedArm"] = arm
                    result = request_json(args.bridge_url + "/execute", method="POST", headers=bridge_headers,
                                          body=body)
                    receipt = action_receipt_id()
                    verification = None
                    if name == "set_gripper":
                        # Piper feedback can lag the command publication by a few
                        # ROS samples.  Read after a short settle interval so a
                        # stale opening is not reported as a successful grasp.
                        time.sleep(0.20)
                        after = request_json(args.bridge_url + "/observation")
                        opening = float(after["eef20"][offset + 9])
                        requested_closed = float(target[offset + 9]) < 0.5
                        verification = {
                            "measuredOpeningNormalized": opening,
                            "graspLikely": bool(requested_closed and opening > 0.12),
                            "feedbackAgeSec": after.get("feedbackAgeSec"),
                            "commandedOpeningNormalized": float(target[offset + 9]),
                            "rule": "closed command with residual opening above 12% suggests an object is retained",
                        }
                        result = {**result, "graspVerification": verification}
                    elif name == "micro_adjust":
                        result = {**result, "postObservation": request_json(args.bridge_url + "/observation")}
                    outputs.append({"tool": name, "published": True, "receiptId": receipt,
                                    "executionStatus": "published", "result": result,
                                    "forecastRequestSha256": forecast.get("requestSha256") if forecast else None})
                    if name == "set_gripper" and float(target[offset + 9]) < 0.5:
                        args._last_target_check_arm = None
                    args._observed_since_action = False
                    write_event(trace, "forecast_action_binding",
                                forecastRequestSha256=forecast.get("requestSha256") if forecast else None,
                                action=target, tool=name)
                    args._forecast_ready = None
                    moved = True
                except Exception as exc:
                    error = str(exc)
                    category = action_error_class(error)
                    if category != "resource_busy":
                        args._failed_targets.add(failed_target_key(target))
                    outputs.append({"tool": name, "published": False, "error": error,
                                    "errorCategory": category,
                                    "retryable": category not in ("fatal_execution_error", "repeat_failed_target")})
                    write_event(trace, "action_failure", tool=name, target=target,
                                error=error, errorCategory=category)
            continue
        if name != "move_eef20":
            outputs.append({"tool": name, "error": "unsupported robo method"})
            continue
        if not node.args:
            return {"error": "move_eef20 requires a 20-number list"}, moved
        try:
            target = literal(node.args[0])
        except Exception as exc:
            return {"error": "move_eef20 target must be a literal list: " + str(exc)}, moved
        if not isinstance(target, (list, tuple)) or len(target) != 20:
            return {"error": "move_eef20 requires exactly 20 numbers"}, moved
        target = [float(item) for item in target]
        blocked = blocked_pose_error(target, "left") or blocked_pose_error(target, "right")
        if blocked:
            category = action_error_class(blocked)
            args._failed_targets.add(failed_target_key(target))
            outputs.append({"tool": name, "published": False, "error": blocked,
                            "errorCategory": category, "retryable": False, "eef20": target})
            write_event(trace, "safety_exclusion_block", target=target, error=blocked)
            continue
        if failed_target_key(target) in args._failed_targets:
            outputs.append({"tool": name, "published": False,
                            "error": "same target was rejected earlier; re-observe and choose a different target",
                            "errorCategory": "repeat_failed_target", "retryable": False, "eef20": target})
            continue
        current = request_json(args.bridge_url + "/observation")["eef20"]
        step_error = target_step_error(target, current)
        if step_error:
            args._failed_targets.add(failed_target_key(target))
            outputs.append({"tool": name, "published": False, "error": step_error,
                            "errorCategory": "target_unreachable", "retryable": False,
                            "eef20": target})
            continue
        forecast = None
        if args.condition == "C":
            forecast = getattr(args, "_forecast_ready", None)
            if not forecast:
                forecast = acwm_forecast(args, request_json(args.bridge_url + "/observation"), trace)
                outputs.append({"tool": "forecast_required_before_action", "result": forecast})
                if forecast.get("available"):
                    args._forecast_ready = forecast
                outputs.append({"tool": name, "published": False,
                                "error": "C v7 action must follow forecast in the next Python cell"})
                continue
        if args.execute_actions:
            try:
                result = request_json(args.bridge_url + "/execute", method="POST", headers=bridge_headers,
                                      body={"execute": True, "eef20": target, "holdSeconds": 0.1,
                                            "expectedEef20": current})
                outputs.append({"tool": name, "published": True, "receiptId": action_receipt_id(),
                                "executionStatus": "published", "result": result,
                                "forecastRequestSha256": forecast.get("requestSha256") if forecast else None})
                if forecast:
                    write_event(trace, "forecast_action_binding",
                                forecastRequestSha256=forecast.get("requestSha256"),
                                action=target, tool=name)
                    args._forecast_ready = None
                moved = True
            except Exception as exc:
                error = str(exc)
                category = action_error_class(error)
                if category != "resource_busy":
                    args._failed_targets.add(failed_target_key(target))
                outputs.append({"tool": name, "published": False,
                                "error": error, "errorCategory": category,
                                "retryable": category not in ("fatal_execution_error", "repeat_failed_target"),
                                "eef20": target})
                write_event(trace, "action_failure", tool=name, target=target,
                            error=error, errorCategory=category)
        else:
            outputs.append({"tool": name, "published": False, "eef20": target})
            moved = True
    if not outputs:
        return {"error": "No supported robo call found in python cell"}, moved
    write_event(trace, "python", code=code, outputs=outputs)
    return {"ok": True, "outputs": outputs}, moved


def run_agent(args: argparse.Namespace, trace: Path) -> Dict[str, Any]:
    token = Path(args.token_file).read_text(encoding="utf-8").strip() if args.token_file else ""
    bridge_headers = {"X-PyRUA-Token": token} if token else {}
    health = request_json(args.bridge_url + "/health")
    if not health.get("success"):
        raise RuntimeError(health.get("error", "Agilex bridge unavailable"))
    observation = request_json(args.bridge_url + "/observation")
    runtime_log("prompt condition=%s planner=%s model=%s instruction=%s" %
                (args.condition, args.planner, args.model, args.instruction))
    runtime_log("demonstration_skill=t2_real_teleop_grasp_v1 source=successful_real_T2_episode0")
    runtime_log("eef_step_cap_m=%s ik_branch_delta_cap=disabled" % eef_step_cap_m())
    runtime_log("observation ready cameras=front,left,right eef20=%s" %
                json.dumps(observation.get("eef20"), ensure_ascii=False))
    write_event(trace, "observation", condition=args.condition, instruction=args.instruction,
                bridge=health, observation=observation)
    task_has_visual_monitor = str(getattr(args, "task_id", "")).upper() == "T2"
    monitor = {"initial": towel_measure(args) if task_has_visual_monitor else {"available": False, "reason": "task_monitor_not_configured"}, "samples": [],
               "firstFoldVisual": False, "secondFoldVisual": False}
    write_event(trace, "task_monitor_initial", monitor=monitor["initial"])
    if args.smoke:
        deadline = time.monotonic() + 2.5
        samples = 1
        while time.monotonic() < deadline:
            time.sleep(0.2)
            write_event(trace, "observation_sample", observation=request_json(args.bridge_url + "/observation"))
            samples += 1
        write_event(trace, "finish", success=False, reason="web_smoke_no_motion")
        return {"success": True, "steps": 0, "observationSamples": samples,
                "policyInferenceUsed": False, "benchmarkEligible": False, "reason": "web_smoke_no_motion"}
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key and args.api_key_file and Path(args.api_key_file).is_file():
        api_key = Path(args.api_key_file).read_text(encoding="utf-8").strip()
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY 未配置，拒绝把 bridge 保持伪装成正式 PyRUA 推理")
    task_guidance = ""
    if str(getattr(args, "task_id", "")).upper() == "T2":
        task_guidance = (
            "This is T2 towel folding. Call robo.towel_centering_plan() first to decide whether the "
            "towel needs a live centering drag, then call robo.towel_targets() on every new scene before choosing "
            "from its complete top/bottom/left/right candidate set. Select the first edge from the "
            "instruction and current image rather than assuming a fixed direction. Projected Z is "
            "only a starting estimate. Approach from a visible hover pose, use wrist RGB, and "
            "refine contact with robo.micro_adjust() before closing. A final contact move MUST "
            "provide pitch, yaw and roll explicitly. Call check_target() in its own cell and "
            "inspect the no-motion IK result before that contact move; a position-only move is not a valid grasp pose. "
            "Check the returned orientation error and actual TCP pose before closing. Call robo.demonstration_skill() "
            "before the first grasp. It is a "
            "relative skill prior only. Never copy its absolute EEF coordinates or replay its path. "
            "For hover and side-hem moves angles may be omitted. For final contact provide pitch, yaw and roll. "
            "After closing a gripper inspect graspVerification and "
            "never lift after graspLikely=false. Reopen, reobserve, and choose another point. "
            + demonstration_skill_text() + " " + safety_skill_text()
        )
    elif str(getattr(args, "task_id", "")).upper() == "T3":
        task_guidance = (
            "This is T3 semantic vegetable puzzle. Do not call any towel tool. First inspect all "
            "three RGB views and identify the requested object order and matching slots. Keep the "
            "select one arm for the current object and keep the opposite arm parked. Use the front "
            "camera for global object/slot pixels, and use the wrist camera mounted on the selected "
            "arm for close contact confirmation. The other wrist camera remains a static observer. Use "
            "puzzle_scene() once to parse the live object-order protocol and "
            "puzzle_demonstration_skill() once to review the relative single-object place phases. "
            "Use pixel_to_arm() for "
            "current object and slot pixels from the current 640x360 live front image. Forecast "
            "Before approaching the current object, call fixed_front_target_snapshot(object_u, object_v). "
            "After lifting, call fixed_front_target_check() and inspect the current image. A changed patch "
            "is only evidence to inspect, not automatic success, but an unchanged patch rejects transport. "
            "frames are supplementary motion predictions and must never be used as coordinate "
            "measurements. Before every hover, contact, and placement motion, "
            "call check_target() with the proposed TCP xyz and explicit pitch/yaw/roll. This is "
            "a no-motion IK, joint-limit, and cross-arm-clearance preflight. If it is rejected, "
            "do not call the rejected move. Re-observe and choose the other arm, a different "
            "approach height, or a different visible candidate. Never repeatedly retry an "
            "unreachable object or slot. Then move above the object with "
            "Use the demonstration's tabletop contact orientation family, adapted to the current TCP "
            "frame as roll=180 degrees, pitch=20-30 degrees, yaw=-160 to -170 degrees. Do not use "
            "pitch=90, yaw=0, roll=0 as a default grasp pose. The projection plane z is not the "
            "grasp height. The recorded T3 pose field is flange-like, while this bridge reports the "
            "physical TCP after the tool offset. Replaying the demonstration contact joints in the "
            "current hardware frame produced a live TCP height near 0.02-0.05 m, not the recorded "
            "pose-field height near 0.15 m. Never copy either number as a universal contact height. "
            "Start from the live TCP pose, use wrist RGB to decide whether the jaws are above the object, "
            "and descend in 5-10 mm increments with a fresh observation after each increment. For thin flat "
            "objects, if an overhead attempt leaves the fixed-front object in place, switch to a lateral "
            "approach at contact height and move from the object's side in 5-10 mm steps. Close only when "
            "the object is visibly between the fingers. Then verify the "
            "grasp. Use the live exploration pattern: open and hover, descend in 10-20 mm "
            "steps, keep the normalized gripper partially open around the demonstrated 0.2-0.4 range while aligning, "
            "and close only when both observer views show the jaws straddling the object, "
            "then lift 20-30 mm and require both wrist evidence and a fresh fixed-front observation: "
            "the object must disappear from its original fixed-front pixel region or visibly move with the TCP. "
            "If it remains at the original fixed-front location, classify the grasp as failed, open, and replan; "
            "never transport on wrist-camera evidence alone. "
            "A fully closed measured opening near 0.001 m is a failed grasp. Do not close a "
            "gripper until check_target succeeded for that arm and the contact move returned "
            "feedback. Move to the matching slot only after a fresh check_target, and verify "
            "placement before continuing to the next "
            "object. Re-observe after every placement. " + safety_skill_text()
        )
    system = (
        "You are PyRUA-Lean on a real Agilex robot. Follow the task instruction exactly. "
        "Observe the three current images and call robo.describe_robot() before the first action. Use python for every robot operation "
        "and put exactly one stateful action call (move_to, move_relative, set_gripper, or "
        "move_eef20) in each Python cell. Never batch two gripper or motion calls in one cell. "
        "After each action, wait for the returned feedback and issue the next action in a new cell. "
        "Use robo.update_todo() to persist the current phase, verified grasp state, and next safe action. "
        "Action results include errorCategory. Never repeat a target with retryable=false. "
        "For fatal_execution_error, driver, communication, collision, overcurrent, overtemperature, "
        "stale feedback, or emergency-stop errors, stop issuing robot actions and call finish(status='stuck'). "
        "and call finish when complete or stuck. Never probe with large exploratory motions or "
        "invent a target outside observation. move_to coordinates are per-arm Piper-base metres. "
        "Use the task's declared perception and target tools before contact motions. You may use "
        "move_to(..., pitch=..., yaw=..., roll=...) when the task requires a large wrist rotation. "
        "Do not approximate a required rotation with many XYZ moves. The table "
        "projection Z is a seed only. Handle table-height OOD with wrist RGB, micro_adjust, "
        "re-observation, and grasp verification. "
        "Do not use training trajectories as absolute coordinates. "
        + task_guidance + " "
        "Do not use robo.training_phase. "
        "Condition " + args.condition + (" must call robo.forecast() and review its returned frames before any move_to or move_eef20 action." if args.condition == "C"
                                         else " disables ACWM forecast.")
    )
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": args.instruction},
        live_user_message(args, observation),
    ]
    requests = 0
    action_steps = 0
    finish_result: Optional[Dict[str, Any]] = None
    started = time.monotonic()
    turn_limit = max(args.max_turns, 60) if str(getattr(args, "task_id", "")).upper() == "T3" else args.max_turns
    while requests < turn_limit and time.monotonic() - started < args.budget_seconds:
        runtime_log("request=%d context_messages=%d reasoning=%s max_tokens=%d" %
                    (requests + 1, len(compact_messages(messages, args.context_message_window)),
                     args.reasoning_effort, args.max_tokens))
        response = deepseek_request(
            api_key, compact_messages(messages, args.context_message_window),
            tool_specs(args.condition, args.task_id), args.model, args.api_timeout,
            args.reasoning_effort, args.max_tokens,
        )
        requests += 1
        choice = (((response.get("choices") or [{}])[0]).get("message") or {})
        messages.append(choice)
        write_event(trace, "api_response", request=requests, response=response)
        calls = choice.get("tool_calls") or []
        usage = response.get("usage") or {}
        call_names = [((call.get("function") or {}).get("name", "unknown")) for call in calls]
        runtime_log("response=%d tool_calls=%s reasoning_tokens=%s" %
                    (requests, ",".join(call_names) or "none",
                     usage.get("completion_tokens_details", {}).get("reasoning_tokens", "NA")))
        if not calls:
            messages.append({"role": "user", "content": "Continue with python or call finish."})
            continue
        for call in calls:
            function = call.get("function") or {}
            name = function.get("name", "")
            try:
                arguments = json.loads(function.get("arguments") or "{}")
            except ValueError as exc:
                result, moved = {"error": "tool arguments JSON invalid: " + str(exc)}, False
            else:
                if name == "python":
                    result, moved = execute_python(str(arguments.get("code", "")), args, bridge_headers, trace)
                    action_steps += int(moved)
                    if action_steps >= args.execution_horizon:
                        finish_result = {"status": "stuck", "summary": "execution horizon reached"}
                elif name == "finish":
                    finish_result = arguments
                    result, moved = {"finished": True, **arguments}, False
                else:
                    result, moved = {"error": "unknown tool: " + name}, False
            write_event(trace, "tool", name=name, arguments=arguments, result=result)
            if name == "python":
                outputs = result.get("outputs", []) if isinstance(result, dict) else []
                for output in outputs:
                    if output.get("tool") in ("move_to", "move_relative", "move_eef20", "set_gripper"):
                        runtime_log("action=%s published=%s result=%s" %
                                    (output.get("tool"), output.get("published", False),
                                     json.dumps(output.get("result", output.get("error")), ensure_ascii=False)[:1800]))
                    elif output.get("tool") in ("observe", "towel_targets", "towel_centering_plan", "demonstration_skill", "puzzle_scene", "puzzle_demonstration_skill", "check_target", "fixed_front_target_snapshot", "fixed_front_target_check"):
                        runtime_log("%s=%s" %
                                    (output.get("tool"), json.dumps(output.get("observation", output.get("result")), ensure_ascii=False)[:1200]))
                fatal = next((output for output in outputs
                              if output.get("errorCategory") == "fatal_execution_error"), None)
                if fatal is not None:
                    finish_result = {
                        "status": "stuck",
                        "summary": "fatal execution error: " + str(fatal.get("error", "unknown")),
                    }
                    write_event(trace, "fatal_execution_error", result=fatal)
            elif name == "finish":
                runtime_log("finish=%s" % json.dumps(arguments, ensure_ascii=False))
            messages.append({"role": "tool", "tool_call_id": call.get("id", "call_%s" % requests),
                             "content": json.dumps(result, ensure_ascii=False, default=str)})
            if finish_result is not None:
                break
        if finish_result is not None:
            break
        sample = towel_measure(args) if task_has_visual_monitor else {"available": False, "reason": "task_monitor_not_configured"}
        monitor["samples"].append(sample)
        initial = monitor["initial"]
        if initial.get("available") and sample.get("available"):
            ratio = sample["bboxArea"] / max(1, initial["bboxArea"])
            monitor["firstFoldVisual"] |= ratio < 0.78
            monitor["secondFoldVisual"] |= ratio < 0.52
        write_event(trace, "task_monitor_sample", monitor=sample,
                    firstFoldVisual=monitor["firstFoldVisual"],
                    secondFoldVisual=monitor["secondFoldVisual"])
        messages.append(live_user_message(args, request_json(args.bridge_url + "/observation")))
    if finish_result is None:
        finish_result = {"status": "stuck", "summary": "budget exhausted after %d requests" % requests}
    write_event(trace, "finish", **finish_result)
    monitor["independentSuccessEvidence"] = bool(monitor["firstFoldVisual"] and monitor["secondFoldVisual"])
    write_event(trace, "task_monitor_final", monitor=monitor)
    return {"success": True, "steps": action_steps, "apiRequests": requests,
            "maxTurnLimit": turn_limit,
            "policyInferenceUsed": True, "benchmarkEligible": True,
            "finish": finish_result, "taskMonitor": monitor, "reason": "deepseek_tool_loop"}


def codex_action_schema(path: Path) -> None:
    nullable = lambda value: {"anyOf": [value, {"type": "null"}]}
    schema = {"type": "object", "properties": {
        "kind": {"type": "string", "enum": ["observe", "towel_targets", "move_to", "move_relative", "micro_adjust", "set_gripper", "finish"]},
        "arm": nullable({"type": "string", "enum": ["left", "right"]}),
        "xyz": nullable({"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}),
        "delta": nullable({"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}),
        "value": nullable({"type": "number"}),
        "pitch": nullable({"type": "number"}),
        "yaw": nullable({"type": "number"}),
        "roll": nullable({"type": "number"}),
        "status": nullable({"type": "string", "enum": ["success", "failure", "stuck"]}),
        "summary": nullable({"type": "string"})},
        "required": ["kind", "arm", "xyz", "delta", "value", "pitch", "yaw", "roll", "status", "summary"],
        "additionalProperties": False}
    path.write_text(json.dumps(schema), encoding="utf-8")


def codex_request(args: argparse.Namespace, prompt: str, turn: int) -> Dict[str, Any]:
    inputs = args.package / "codex_inputs"
    inputs.mkdir(exist_ok=True)
    image_args = []
    for camera in ("front", "left", "right"):
        image = inputs / f"turn_{turn:03d}_{camera}.jpg"
        image.write_bytes(request_bytes(args.image_base_url + "/live/" + camera + ".jpg"))
        image_args.extend(["-i", str(image)])
    schema = inputs / "action_schema.json"
    if not schema.exists():
        codex_action_schema(schema)
    output = inputs / f"turn_{turn:03d}_last.json"
    command = ["codex", "exec", "--model", "gpt-6.2-sol", "-c", "model_reasoning_effort=high",
               "--output-schema", str(schema), "--ephemeral", "--json", "--color", "never",
               "--sandbox", "read-only", "-o", str(output), *image_args, "-"]
    completed = subprocess.run(command, input=prompt, text=True, capture_output=True,
                               timeout=min(float(args.api_timeout), 180.0), check=False)
    if completed.returncode != 0:
        raise RuntimeError("codex exec failed: " + (completed.stderr or completed.stdout)[-1200:])
    return json.loads(output.read_text(encoding="utf-8"))


def codex_action_code(action: Dict[str, Any]) -> str:
    def angles() -> str:
        values = {key: action.get(key) for key in ("pitch", "yaw", "roll")}
        if any(value is None for value in values.values()):
            return ""
        return ", pitch=%r, yaw=%r, roll=%r" % (values["pitch"], values["yaw"], values["roll"])
    kind = action.get("kind")
    if kind == "observe": return "print(robo.observe())"
    if kind == "towel_targets": return "print(robo.towel_targets())"
    if kind == "move_to":
        return f"print(robo.move_to({json.dumps(action.get('xyz'))}, arm={action.get('arm','left')!r}{angles()}))"
    if kind == "move_relative":
        return f"print(robo.move_relative({json.dumps(action.get('delta'))}, arm={action.get('arm','left')!r}{angles()}))"
    if kind == "micro_adjust":
        return f"print(robo.micro_adjust({json.dumps(action.get('delta'))}, arm={action.get('arm','left')!r}{angles()}))"
    if kind == "set_gripper":
        return f"print(robo.set_gripper({float(action.get('value', 1.0))!r}, arm={action.get('arm','left')!r}))"
    raise ValueError("unsupported codex action " + str(kind))


def run_codex_agent(args: argparse.Namespace, trace: Path) -> Dict[str, Any]:
    token = Path(args.token_file).read_text(encoding="utf-8").strip() if args.token_file else ""
    headers = {"X-PyRUA-Token": token} if token else {}
    health = request_json(args.bridge_url + "/health")
    if not health.get("success"):
        raise RuntimeError(health.get("error", "Agilex bridge unavailable"))
    observation = request_json(args.bridge_url + "/observation")
    task_has_visual_monitor = str(getattr(args, "task_id", "")).upper() == "T2"
    monitor = {"initial": towel_measure(args) if task_has_visual_monitor else {"available": False, "reason": "task_monitor_not_configured"}, "samples": [], "firstFoldVisual": False, "secondFoldVisual": False}
    write_event(trace, "observation", condition=args.condition, instruction=args.instruction, bridge=health, observation=observation)
    write_event(trace, "task_monitor_initial", monitor=monitor["initial"])
    history: List[Dict[str, Any]] = []
    finish_result = None
    actions = 0
    started = time.monotonic()
    for turn in range(1, args.max_turns + 1):
        if time.monotonic() - started >= args.budget_seconds: break
        prompt = ("You are a PyRUA-Lean planner for a real Agilex robot. Return exactly one JSON action. "
                  "Use current images and observation, never old trajectory coordinates. Observe and call "
                  "towel_targets before moving. Use move_to with pitch/yaw/roll when a rotation is needed, and "
                  "move_relative or micro_adjust for small "
                  "steps, and verify graspVerification after closing. Do not lift after graspLikely=false. "
                  "For this T2 instruction, the first fold requires a two-arm grasp: use the live "
                  "complete top/bottom/side candidate set returned by towel_targets(), selecting the "
                  "edge from the instruction and current image, and assigning the chosen points to the "
                  "arms only after checking their per-arm projected coordinates, "
                  "close and verify both before lifting. The second fold requires reobserving and "
                  "choosing the next side and motion from the instruction and the newly observed image. "
                  "Task: " + args.instruction + "\nObservation:\n" + json.dumps(observation) +
                  "\nRecent results:\n" + json.dumps(history[-6:], default=str))
        action = codex_request(args, prompt, turn)
        write_event(trace, "codex_response", request=turn, action=action)
        if action.get("kind") == "finish":
            finish_result = {"status": action.get("status", "stuck"), "summary": action.get("summary", "")}
            break
        code = codex_action_code(action)
        result, moved = execute_python(code, args, headers, trace)
        history.append({"action": action, "result": result})
        actions += int(moved)
        if actions >= args.execution_horizon: break
        observation = request_json(args.bridge_url + "/observation")
        sample = towel_measure(args) if task_has_visual_monitor else {"available": False, "reason": "task_monitor_not_configured"}; monitor["samples"].append(sample)
        if monitor["initial"].get("available") and sample.get("available"):
            ratio = sample["bboxArea"] / max(1, monitor["initial"]["bboxArea"])
            monitor["firstFoldVisual"] |= ratio < .78; monitor["secondFoldVisual"] |= ratio < .52
        write_event(trace, "task_monitor_sample", monitor=sample, firstFoldVisual=monitor["firstFoldVisual"], secondFoldVisual=monitor["secondFoldVisual"])
    if finish_result is None: finish_result = {"status": "stuck", "summary": "budget exhausted"}
    write_event(trace, "finish", **finish_result)
    monitor["independentSuccessEvidence"] = bool(monitor["firstFoldVisual"] and monitor["secondFoldVisual"])
    write_event(trace, "task_monitor_final", monitor=monitor)
    return {"success": True, "steps": actions, "apiRequests": len(history), "policyInferenceUsed": True,
            "benchmarkEligible": True, "finish": finish_result, "taskMonitor": monitor, "reason": "codex_cli_loop"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", choices=("B", "C"), required=True)
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--task-id", default="")
    parser.add_argument("--execution-horizon", type=int, default=1500)
    parser.add_argument("--bridge-url", default="http://127.0.0.1:5056")
    parser.add_argument("--image-base-url", default="http://127.0.0.1:5054")
    parser.add_argument(
        "--calibration-bundle",
        default=os.environ.get(
            "PYRUA_CALIBRATION_BUNDLE",
            str(Path.home() / "Documents/camera_calibration/calibration_bundle_optimized.json"),
        ),
    )
    parser.add_argument(
        "--training-prior-path",
        default=os.environ.get(
            "PYRUA_T2_TRAINING_PRIOR",
            str(Path(__file__).resolve().parents[1] /
                "agilex_eval_client/tests/fixtures/t2_id2_episode49_frames0_30.json"),
        ),
    )
    parser.add_argument("--token-file")
    parser.add_argument(
        "--api-key-file",
        default=str(Path.home() / ".config/songling_eval_orchestrator/deepseek_api_key"),
    )
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--planner", choices=("deepseek", "codex"), default="deepseek")
    parser.add_argument("--reasoning-effort", choices=("high", "max"), default="high")
    parser.add_argument("--max-tokens", type=int, default=65536)
    parser.add_argument("--context-message-window", type=int, default=12)
    parser.add_argument("--max-turns", type=int, default=40)
    parser.add_argument("--budget-seconds", type=float, default=600.0)
    parser.add_argument("--api-timeout", type=float, default=600.0)
    parser.add_argument("--acwm-url", default="")
    parser.add_argument("--acwm-token-file", default="")
    parser.add_argument("--acwm-model-id", default="lingbot-va-real2938-step50000-nativefps")
    parser.add_argument("--acwm-timeout", type=float, default=120.0)
    parser.add_argument("--execute-actions", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    trace = args.package / "pyrua_trace.jsonl"
    metadata: Dict[str, Any] = {
        "schemaVersion": 2, "method": "PyRUA-Lean", "condition": args.condition,
        "forecastVariant": "v7" if args.condition == "C" else "v0",
        "instruction": args.instruction, "executionHorizon": args.execution_horizon,
        "bridgeUrl": args.bridge_url, "imageBaseUrl": args.image_base_url,
        "model": args.model, "planner": args.planner,
        "reasoningEffort": args.reasoning_effort, "maxTokens": args.max_tokens,
        "contextMessageWindow": args.context_message_window,
        "demonstrationSkill": "t2_real_teleop_grasp_v1",
        "executeActions": args.execute_actions,
        "maxTurns": args.max_turns, "startedAt": time.time(),
        "acwmUrl": args.acwm_url, "acwmModelId": args.acwm_model_id,
    }
    (args.package / "pyrua_runner.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    try:
        result = run_codex_agent(args, trace) if args.planner == "codex" else run_agent(args, trace)
        finish_status = str((result.get("finish") or {}).get("status", "stuck"))
        terminal_status = "completed" if finish_status == "success" else "stuck"
        metadata.update(result, status=terminal_status, finishedAt=time.time())
        (args.package / "pyrua_runner.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return 0 if finish_status == "success" else 2
    except Exception as exc:
        write_event(trace, "error", error=str(exc))
        metadata.update(status="failed", error=str(exc), finishedAt=time.time())
        (args.package / "pyrua_runner.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
