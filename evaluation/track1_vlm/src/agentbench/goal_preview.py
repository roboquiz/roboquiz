"""Render a caller-selected pose onto an archived public RGB image copy.

This is calibrated projection and drawing only. It cannot inspect task objects,
select/rank poses, run a planner, change robot state, or establish visibility.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import stat
import uuid

from PIL import Image, ImageDraw, PngImagePlugin

from .geometry import rotate, vector
from .public_geometry import _observation, _quaternion, dispatch_geometry
from .storage import fingerprint, write_bytes_new, write_new


GOAL_PREVIEW_VERSION = "agentbench.goal-pose-preview.v1"
AXIS_LENGTH_M = 0.04
_CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
_COLORS = dict(x=(235, 65, 65), y=(40, 210, 80), z=(60, 135, 255))
_MAX_RGB_BYTES = 32 * 1024 * 1024
_MAX_IMAGE_PIXELS = 16 * 1024 * 1024


def _camera(value):
    canonical = "cam_head" if value == "cam_high" else value
    if not isinstance(canonical, str) or canonical not in _CAMERAS:
        raise ValueError("Unknown public preview camera")
    return canonical


def _no_symlinks(path, root):
    """Reject links in every component within this rollout's output scope."""
    if not path.is_relative_to(root):
        raise ValueError("Preview image is outside this rollout's observations")
    for component in (root, *reversed(path.parents), path):
        if component.is_relative_to(root) and component.is_symlink():
            raise ValueError("Preview paths must not contain symlinks")


def _source(rollout, observation_id, camera, record):
    output = Path(rollout.output)
    if not output.is_absolute():
        raise ValueError("Rollout output must be an absolute path")
    _no_symlinks(output, output)
    output = output.resolve(strict=True)
    scope = output / "observations"
    _no_symlinks(scope, output)
    if not scope.is_dir():
        raise ValueError("The rollout has no archived observation directory")
    images = rollout.public_observation_images.get(observation_id)
    if not isinstance(images, list):
        raise ValueError("No image mapping exists for this public observation")
    candidates = []
    for image in images:
        if not isinstance(image, dict):
            raise ValueError("Invalid public image mapping")
        mapped_camera = image.get("camera", image.get("view"))
        if (
            mapped_camera in (*_CAMERAS, "cam_high")
            and _camera(mapped_camera) == camera
        ):
            candidates.append(image)
    if len(candidates) != 1:
        raise ValueError("The named public camera needs exactly one bound RGB image")
    raw_path = candidates[0].get("path")
    if not isinstance(raw_path, str):
        raise ValueError("Public image path is missing")
    path = Path(raw_path)
    if not path.is_absolute() or not path.is_relative_to(scope):
        raise ValueError(
            "Public preview image must be under rollout.output/observations"
        )
    _no_symlinks(path, output)
    path = path.resolve(strict=True)
    if not path.is_relative_to(scope.resolve(strict=True)):
        raise ValueError("Public preview image escapes the observation scope")
    if path.is_relative_to(scope / "_goal_previews"):
        raise ValueError("A preview must use an original public RGB image")
    # The last component is opened without following links as an additional
    # guard against a last-moment file replacement. The host supplies the path.
    descriptor = os.open(
        path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    )
    with os.fdopen(descriptor, "rb") as stream:
        details = os.fstat(stream.fileno())
        if not stat.S_ISREG(details.st_mode) or details.st_size > _MAX_RGB_BYTES:
            raise ValueError("Public RGB image is not a bounded regular file")
        content = stream.read(_MAX_RGB_BYTES + 1)
    if len(content) > _MAX_RGB_BYTES:
        raise ValueError("Public RGB image exceeds the preview byte bound")
    digest = hashlib.sha256(content).hexdigest()
    expected = record.get("image_sha256")
    if expected is not None and expected != digest:
        raise ValueError("Public RGB image differs from its capture-bound hash")
    return output, scope, path, content, digest


def _clip_line(first, second, width, height):
    """Clip projection strokes without changing the reported projected points."""
    x0, y0 = first
    x1, y1 = second
    dx, dy = x1 - x0, y1 - y0
    if not all(math.isfinite(value) for value in (x0, y0, x1, y1, dx, dy)):
        return None
    low, high = 0.0, 1.0
    for p, q in ((-dx, x0), (dx, width - 1 - x0), (-dy, y0), (dy, height - 1 - y0)):
        if p == 0:
            if q < 0:
                return None
            continue
        ratio = q / p
        if p < 0:
            low = max(low, ratio)
        else:
            high = min(high, ratio)
        if low > high:
            return None
    return ((x0 + low * dx, y0 + low * dy), (x0 + high * dx, y0 + high * dy))


def _label(draw, location, text, color, width, height):
    box = draw.textbbox((0, 0), text)
    text_width, text_height = box[2] - box[0], box[3] - box[1]
    x = max(0, min(width - text_width - 4, int(location[0])))
    y = max(0, min(height - text_height - 5, int(location[1])))
    draw.rectangle(
        (
            x,
            y,
            min(width - 1, x + text_width + 3),
            min(height - 1, y + text_height + 4),
        ),
        fill=(15, 15, 15),
    )
    draw.text((x + 2, y + 1 - box[1]), text, fill=color)


def preview_pose(rollout, observation_id, camera, position, quaternion_wxyz):
    """Draw exactly the explicit controlled-point origin and fixed local axes."""
    canonical = _camera(camera)
    declared_frame = getattr(rollout, "goal_pose_frame", None)
    declaration_source = "rollout.goal_pose_frame"
    if declared_frame not in ("tcp", "link6"):
        capabilities = getattr(rollout, "goal_capabilities", None)
        declared_frame = (
            capabilities.get("pose_frame") if isinstance(capabilities, dict) else None
        )
        declaration_source = "rollout.goal_capabilities.pose_frame"
    pose_frame = {"tcp": "nominal_tcp", "link6": "link6"}.get(
        declared_frame, "caller_pose"
    )
    pose_label = {
        "nominal_tcp": "nominal TCP",
        "link6": "link6",
        "caller_pose": "caller pose",
    }[pose_frame]
    if pose_frame == "caller_pose":
        declaration_source = "unspecified_public_caller_pose"
    point = vector(position, 3)
    quaternion, quaternion_receipt = _quaternion(quaternion_wxyz)
    observations = rollout.public_observations
    _, _, _, shape, calibration_provenance = _observation(
        dict(observation_id=observation_id, camera=canonical), observations
    )
    if observations[observation_id].get("coordinate_frame") != "environment_origin":
        raise ValueError("Goal previews require the declared environment_origin frame")
    height, width, channels = shape
    if height * width > _MAX_IMAGE_PIXELS:
        raise ValueError("RGB dimensions exceed the fixed preview pixel bound")
    record = observations[observation_id]["cameras"][canonical]
    output, scope, source_path, raw, source_sha = _source(
        rollout, observation_id, canonical, record
    )
    with Image.open(io.BytesIO(raw)) as original:
        if (
            original.size != (width, height)
            or len(original.getbands()) != channels
            or original.mode not in ("RGB", "RGBA")
        ):
            raise ValueError(
                "Archived RGB dimensions/channels differ from public calibration"
            )
        rgb_array_sha = hashlib.sha256(original.tobytes()).hexdigest()
        expected_array_sha = record.get("rgb_array_sha256")
        if expected_array_sha is not None and expected_array_sha != rgb_array_sha:
            raise ValueError(
                "Public RGB pixels differ from their capture-bound array hash"
            )
        canvas = original.convert("RGB").copy()
    points = {"origin": list(point)}
    for index, name in enumerate(("x", "y", "z")):
        direction = [0.0, 0.0, 0.0]
        direction[index] = AXIS_LENGTH_M
        rotated = rotate(quaternion.tolist(), direction)
        points[name] = [a + b for a, b in zip(point, rotated)]
    projections = {
        name: dispatch_geometry(
            "geometry_project",
            dict(
                observation_id=observation_id,
                camera=canonical,
                point_environment_m=value,
            ),
            observations,
            {},
        )
        for name, value in points.items()
    }
    draw = ImageDraw.Draw(canvas)
    origin = projections["origin"]
    rendering = {}
    for name in ("x", "y", "z"):
        endpoint = projections[name]
        segment = None
        if origin["point_in_front_of_camera"] and endpoint["point_in_front_of_camera"]:
            segment = _clip_line(
                origin["pixel_uv"], endpoint["pixel_uv"], width, height
            )
        if segment is not None:
            draw.line(segment, fill=_COLORS[name], width=2)
            suffix = "" if endpoint["pixel_in_image"] else " (clipped)"
            _label(
                draw,
                (segment[1][0] + 4, segment[1][1] + 4),
                name.upper() + suffix,
                _COLORS[name],
                width,
                height,
            )
        rendering[name] = dict(
            drawn=segment is not None,
            projected_segment_clipped=bool(
                segment is not None
                and (not origin["pixel_in_image"] or not endpoint["pixel_in_image"])
            ),
            reason=(
                None
                if segment is not None
                else "projection_behind_camera_or_outside_image"
            ),
            axis_length_m=AXIS_LENGTH_M,
        )
    if origin["pixel_in_image"]:
        x, y = origin["pixel_uv"]
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), outline=(255, 220, 40), width=2)
        _label(
            draw,
            (x + 5, y - 18),
            f"{pose_label} proposal",
            (255, 220, 40),
            width,
            height,
        )
    _label(
        draw,
        (3, 3),
        f"MODEL PROPOSAL: {pose_label} + local XYZ (0.04 m)",
        (255, 255, 255),
        width,
        height,
    )
    _label(
        draw,
        (3, height - 18),
        "Projection only; no occlusion/reach/collision/grasp check",
        (255, 255, 255),
        width,
        height,
    )
    request = dict(
        version=GOAL_PREVIEW_VERSION,
        observation_id=observation_id,
        camera=canonical,
        position_environment_m=point,
        original_quaternion_wxyz=list(quaternion_wxyz),
        normalized_quaternion_wxyz=quaternion.tolist(),
        source_image_sha256=source_sha,
        calibration_sha256=fingerprint(record),
        axis_length_m=AXIS_LENGTH_M,
        controlled_pose_frame=pose_frame,
    )
    request_sha = fingerprint(request)
    identifier = fingerprint(dict(request_sha256=request_sha, nonce=uuid.uuid4().hex))
    directory = scope / "_goal_previews"
    _no_symlinks(directory, output)
    directory.mkdir(exist_ok=True)
    _no_symlinks(directory, output)
    provenance = dict(
        calibration_provenance,
        source_image_path=str(source_path),
        source_image_sha256=source_sha,
        source_image_hash_verified=record.get("image_sha256") is not None,
        source_rgb_array_sha256=rgb_array_sha,
        source_rgb_array_hash_verified=expected_array_sha is not None,
        capture_image_binding_verified=(
            record.get("image_sha256") is not None or expected_array_sha is not None
        ),
        calibration_sha256=request["calibration_sha256"],
        pose_source="explicit_caller_proposal",
        pose_frame=pose_frame,
        pose_frame_declaration_source=declaration_source,
        axes_convention="quaternion rotates local XYZ into environment_origin",
        quaternion_adapter=quaternion_receipt,
        axis_length_m=AXIS_LENGTH_M,
        copied_original_rgb=True,
        projection_only=True,
        occlusion_checked=False,
        scene_identity_read=False,
        object_pose_read=False,
        gripper_cad_rendered=False,
        reachability_checked=False,
        collision_checked=False,
        grasp_quality_evaluated=False,
        pose_selected=False,
        candidate_ranked=False,
        robot_commands_executed=0,
    )
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text(
        "agentbench_preview",
        json.dumps(
            dict(identifier=identifier, request=request, provenance=provenance),
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ),
    )
    encoded = io.BytesIO()
    canvas.save(encoded, format="PNG", pnginfo=metadata)
    path = directory / f"{identifier}.png"
    digest = write_bytes_new(path, encoded.getvalue())
    result = dict(
        schema=GOAL_PREVIEW_VERSION,
        tool="goal_preview_pose",
        path=str(path),
        sha256=digest,
        preview_id=identifier,
        request_sha256=request_sha,
        observation_id=observation_id,
        camera=canonical,
        image_shape_hwc=[height, width, 3],
        proposed_pose=copy.deepcopy(request),
        projected_points=projections,
        rendering=rendering,
        origin_drawn=origin["pixel_in_image"],
        provenance=provenance,
        physical_steps=0,
        candidate_api_calls=0,
        interpretation=f"Caller-proposed {pose_label} origin/local axes on copied RGB; not gripper CAD, visibility, reachability, collision, grasp or task-success evidence",
    )
    write_new(directory / f"{identifier}.json", result)
    return result
