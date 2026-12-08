"""Public, deterministic geometry; no scene access, perception, or file reads.

Every scene-related input is supplied by the caller or by an already public,
observation-bound calibration record.  In particular a ray has no depth and a
ray/plane intersection does not establish that the plane is an object surface.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np

from .geometry import vector


PUBLIC_GEOMETRY_VERSION = "agentbench.public-geometry.v1"
_CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
_RIGID_TOLERANCE = 1e-6
_AXIS_DOT_TOLERANCE = 1e-6
_QUATERNION_NORM_TOLERANCE = 1e-3
_MIN_TRIANGULATION_BASELINE_M = 1e-6
_MIN_TRIANGULATION_ANGLE_DEG = 0.1


def _array(size, description=""):
    return dict(
        type="array",
        items={"type": "number"},
        minItems=size,
        maxItems=size,
        description=description,
    )


def _object(properties, required=None):
    return dict(
        type="object",
        additionalProperties=False,
        properties=properties,
        required=list(properties) if required is None else list(required),
    )


def geometry_tool_specs() -> list[dict]:
    """Return fresh, closed function schemas shared by all evaluated models."""
    observed = dict(
        observation_id={"type": "string", "minLength": 1},
        camera={"type": "string", "enum": list(_CAMERAS)},
    )
    point = _array(3, "[x,y,z] metres in the observation's environment frame")
    pixel = _array(2, "[u,v] in this observation's original image pixels")
    matrix = dict(type="array", items=_array(4), minItems=4, maxItems=4)
    definitions = [
        (
            "geometry_project",
            "Project a caller-selected environment point using exactly the named RGB "
            "observation's calibration. Returns pixel coordinates and image-bound checks, "
            "not object identity, scene depth, visibility, occlusion, or a grasp verdict.",
            _object(dict(observed, point_environment_m=point)),
        ),
        (
            "geometry_ray",
            "Back-project a caller-selected RGB pixel to a unit environment-frame ray. "
            "A ray supplies direction only, never a scene depth or object position. "
            "Out-of-image pixels are rejected; no pixel correspondence is selected.",
            _object(dict(observed, pixel_uv=pixel)),
        ),
        (
            "geometry_plane_intersect",
            "Intersect a caller-selected pixel ray with a caller-supplied plane, or "
            "plane_source=public_table to use ONLY the table_plane already present in "
            "that public observation. For caller planes supply both point and normal; "
            "for public_table omit both. This is deterministic geometry, not surface "
            "detection: a table intersection is not an object's contact point. No "
            "perception, true object dimensions, height, or pose is consulted.",
            _object(
                dict(
                    observed,
                    pixel_uv=pixel,
                    plane_source={"type": "string", "enum": ["caller", "public_table"]},
                    plane_point_environment_m=point,
                    plane_normal_environment=_array(
                        3, "Nonzero environment-frame normal"
                    ),
                ),
                ["observation_id", "camera", "pixel_uv", "plane_source"],
            ),
        ),
        (
            "geometry_triangulate_correspondence",
            "Triangulate two caller-selected corresponding RGB pixels using ONLY "
            "their named capture-bound calibrations. Choose each observation_id, "
            "camera and pixel yourself; no image matching, image reading, object "
            "detection, depth sensor or active camera motion occurs. Returns the "
            "midpoint of the two nearest ray points, ray gap, triangulation angle "
            "and reprojection errors. Degenerate baseline, nearly parallel rays "
            "or a solution behind a camera return no point with an explicit reason. "
            "Numerical solvability does not verify your correspondence; uncertainty "
            "is unknown without a pixel/calibration error model, never a confidence "
            "or true-position accuracy claim.",
            _object(
                dict(
                    observation_id_before={"type": "string", "minLength": 1},
                    camera_before={"type": "string", "enum": list(_CAMERAS)},
                    pixel_uv_before=pixel,
                    observation_id_after={"type": "string", "minLength": 1},
                    camera_after={"type": "string", "enum": list(_CAMERAS)},
                    pixel_uv_after=pixel,
                )
            ),
        ),
        (
            "geometry_axes_to_quaternion",
            "Convert caller-selected local +X and +Y directions in the environment "
            "frame to a unit wxyz quaternion, with +Z from the right-handed cross "
            "product. Directions must be orthogonal after normalization within 1e-6. "
            "This is a representation conversion: it does not choose approach/opening "
            "directions, inspect the scene, or rank poses. Consult the robot's public "
            "embodiment card for what its local axes mean.",
            _object(
                dict(
                    local_x_axis_environment=_array(3),
                    local_y_axis_environment=_array(3),
                    coordinate_frame={"type": "string", "minLength": 1},
                )
            ),
        ),
        (
            "geometry_transform_point",
            "Apply the caller-supplied rigid T_target_source 4x4 transform to a "
            "caller-supplied source-frame point. Frame labels and transform provenance "
            "are the caller's responsibility; no scene or object frame is looked up.",
            _object(
                dict(
                    point_source_m=_array(3),
                    T_target_source=matrix,
                    source_frame={"type": "string", "minLength": 1},
                    target_frame={"type": "string", "minLength": 1},
                )
            ),
        ),
        (
            "geometry_pose_errors",
            "Compare two caller-supplied [x,y,z,qw,qx,qy,qz] poses in the SAME named "
            "coordinate frame. Returns target-minus-actual translation, Euclidean "
            "position error and shortest rotation angle, not task success or a "
            "reached/grasped verdict. Finite nonzero quaternions within 0.001 of unit "
            "norm are normalized and this numerical adjustment is disclosed.",
            _object(
                dict(
                    target_pose_wxyz=_array(7),
                    actual_pose_wxyz=_array(7),
                    coordinate_frame={"type": "string", "minLength": 1},
                )
            ),
        ),
    ]
    return [
        dict(type="function", name=name, description=description, inputSchema=schema)
        for name, description, schema in definitions
    ]


def _keys(arguments, required, optional=()):
    if not isinstance(arguments, Mapping):
        raise ValueError("Geometry arguments must be an object")
    if set(arguments) - set(required) - set(optional) or set(required) - set(arguments):
        raise ValueError("Geometry arguments contain missing or unknown fields")


def _text(value, name):
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{name} must be a nonempty, unpadded string")
    return value


def _vec(value, size):
    return np.asarray(vector(value, size), dtype=float)


def _unit(value, name):
    # hypot is stable for large and small finite inputs, unlike sum(v*v).
    norm = math.hypot(*value)
    if not math.isfinite(norm) or norm < 1e-12:
        raise ValueError(f"{name} must be a finite nonzero direction")
    return value / norm


def _matrix(value, size, name):
    if not isinstance(value, (list, tuple)) or len(value) != size:
        raise ValueError(f"{name} must be a {size}x{size} matrix")
    return np.asarray([vector(row, size) for row in value], dtype=float)


def _rigid(value):
    matrix = _matrix(value, 4, "Transform")
    rotation = matrix[:3, :3]
    with np.errstate(over="ignore", invalid="ignore"):
        gram = rotation.T @ rotation
        determinant = float(np.linalg.det(rotation))
    if (
        not np.allclose(matrix[3], [0, 0, 0, 1], atol=_RIGID_TOLERANCE, rtol=0)
        or not np.all(np.isfinite(gram))
        or not np.allclose(gram, np.eye(3), atol=_RIGID_TOLERANCE, rtol=0)
        or not math.isclose(determinant, 1.0, abs_tol=_RIGID_TOLERANCE, rel_tol=0)
    ):
        raise ValueError("Transform must be a proper rigid rotation and translation")
    return matrix


def _observation(arguments, observations):
    observation_id = _text(arguments["observation_id"], "observation_id")
    camera = arguments["camera"]
    if camera not in _CAMERAS:
        raise ValueError("Unknown public camera")
    if not isinstance(observations, Mapping) or observation_id not in observations:
        raise ValueError("Unknown public observation_id")
    obs = observations[observation_id]
    if not isinstance(obs, Mapping):
        raise ValueError("Public observation must be an object")
    frame = _text(obs.get("coordinate_frame"), "observation coordinate_frame")
    cameras = obs.get("cameras")
    if not isinstance(cameras, Mapping) or not isinstance(cameras.get(camera), Mapping):
        raise ValueError("Observation has no calibration for this camera")
    record = cameras[camera]
    k = _matrix(record.get("intrinsic_matrix"), 3, "Camera intrinsic")
    if (
        k[0, 0] <= 0
        or k[1, 1] <= 0
        or not np.allclose(k[2], [0, 0, 1], atol=1e-9, rtol=0)
        or abs(k[1, 0]) > 1e-9
        or np.allclose(k, np.eye(3), atol=1e-9, rtol=0)
    ):
        raise ValueError("Invalid or placeholder camera intrinsic")
    transform = _rigid(record.get("T_environment_camera_opencv"))
    shape = record.get("image_shape_hwc")
    if (
        not isinstance(shape, (list, tuple))
        or len(shape) != 3
        or any(type(v) is not int or v <= 0 for v in shape)
        or shape[2] not in (3, 4)
    ):
        raise ValueError("Invalid RGB image_shape_hwc")
    distortion = record.get("distortion_coefficients")
    if distortion is not None:
        if not isinstance(distortion, (list, tuple)) or not distortion:
            raise ValueError("Invalid distortion coefficients")
        if any(abs(v) > 1e-12 for v in vector(distortion, len(distortion))):
            raise ValueError(
                "Only undistorted public pinhole observations are supported"
            )
    provenance = dict(
        observation_id=observation_id,
        camera=camera,
        coordinate_frame=frame,
        calibration_source="exact_named_public_observation",
        transform_convention="T_environment_camera_opencv maps camera to environment",
        image_shape_hwc=list(shape),
    )
    return obs, k, transform, shape, provenance


def _ray(arguments, observations):
    obs, k, transform, shape, provenance = _observation(arguments, observations)
    pixel = _vec(arguments["pixel_uv"], 2)
    height, width = shape[:2]
    if not 0 <= pixel[0] < width or not 0 <= pixel[1] < height:
        raise ValueError("pixel_uv is outside the named observation")
    camera_direction = np.linalg.solve(k, [pixel[0], pixel[1], 1.0])
    direction = _unit(transform[:3, :3] @ camera_direction, "Pixel ray")
    return (
        obs,
        transform[:3, 3],
        direction,
        dict(
            provenance,
            pixel_uv=pixel.tolist(),
            pixel_source="caller_selected",
            scene_depth_available=False,
        ),
    )


def _plane(arguments, observation):
    source = arguments["plane_source"]
    if source == "caller":
        if not all(
            key in arguments
            for key in (
                "plane_point_environment_m",
                "plane_normal_environment",
            )
        ):
            raise ValueError("Caller plane requires its point and normal")
        point = _vec(arguments["plane_point_environment_m"], 3)
        normal = _unit(_vec(arguments["plane_normal_environment"], 3), "Plane normal")
        return point, normal, "caller_supplied_unverified"
    if source != "public_table":
        raise ValueError("Unknown plane_source")
    if any(
        key in arguments
        for key in (
            "plane_point_environment_m",
            "plane_normal_environment",
        )
    ):
        raise ValueError("public_table must not also supply a caller plane")
    plane = observation.get("table_plane")
    if not isinstance(plane, Mapping):
        raise ValueError("No table_plane exists in this public observation")
    point = _vec(plane.get("point_environment_m"), 3)
    raw_normal = _vec(plane.get("normal_environment"), 3)
    normal = _unit(raw_normal, "Public table plane normal")
    offset = plane.get("offset_m")
    if (
        isinstance(offset, bool)
        or not isinstance(offset, (int, float))
        or not math.isfinite(offset)
    ):
        raise ValueError("Public table plane has no finite offset")
    residual = float(raw_normal @ point) + offset
    if not math.isfinite(residual) or abs(residual) > 1e-6 * max(
        1.0, math.hypot(*raw_normal)
    ):
        raise ValueError("Public table plane equation and point disagree")
    return point, normal, "table_plane_already_in_named_public_observation"


def _triangulate(arguments, observations):
    rays, inputs = {}, {}
    for suffix in ("before", "after"):
        inputs[suffix] = {
            key: arguments[f"{key}_{suffix}"]
            for key in ("observation_id", "camera", "pixel_uv")
        }
        _, origin, direction, provenance = _ray(inputs[suffix], observations)
        rays[suffix] = (origin, direction, provenance)
    first_origin, first_direction, first_provenance = rays["before"]
    second_origin, second_direction, second_provenance = rays["after"]
    if first_provenance["coordinate_frame"] != second_provenance["coordinate_frame"]:
        raise ValueError("Triangulation observations must share one coordinate frame")
    baseline = math.hypot(*(second_origin - first_origin))
    cosine = min(1.0, max(-1.0, float(first_direction @ second_direction)))
    angle = math.degrees(math.acos(abs(cosine)))
    result = dict(
        point_environment_m=None,
        numerical_solution_available=False,
        reason=None,
        correspondence_verified=False,
        baseline_m=baseline,
        triangulation_angle_deg=angle,
        ray_gap_m=None,
        closest_ray_points_environment_m=None,
        distance_along_rays_m=None,
        reprojection=None,
        uncertainty_m=None,
        uncertainty_status="unknown_no_pixel_or_calibration_error_model_supplied",
        provenance=dict(
            before=first_provenance,
            after=second_provenance,
            correspondence_source="caller_selected_unverified",
            method="midpoint_of_closest_calibrated_ray_points",
            minimum_baseline_m=_MIN_TRIANGULATION_BASELINE_M,
            minimum_triangulation_angle_deg=_MIN_TRIANGULATION_ANGLE_DEG,
        ),
        assumptions=[
            "both caller pixels depict the same stationary physical point",
            "each named RGB observation uses its own undistorted calibration",
            "ray gap and reprojection error measure geometric consistency, not correspondence correctness or physical accuracy",
        ],
    )
    if baseline < _MIN_TRIANGULATION_BASELINE_M:
        result["reason"] = "degenerate_camera_baseline"
        return result
    if angle < _MIN_TRIANGULATION_ANGLE_DEG:
        result["reason"] = "rays_nearly_parallel"
        return result
    delta = second_origin - first_origin
    first_dot, second_dot = float(first_direction @ delta), float(
        second_direction @ delta
    )
    denominator = 1 - cosine * cosine
    first_distance = (first_dot - cosine * second_dot) / denominator
    second_distance = (cosine * first_dot - second_dot) / denominator
    first_point = first_origin + first_distance * first_direction
    second_point = second_origin + second_distance * second_direction
    result.update(
        ray_gap_m=math.hypot(*(first_point - second_point)),
        closest_ray_points_environment_m=dict(
            before=first_point.tolist(), after=second_point.tolist()
        ),
        distance_along_rays_m=dict(before=first_distance, after=second_distance),
    )
    if min(first_distance, second_distance) <= 1e-12:
        result["reason"] = "closest_ray_solution_behind_camera"
        return result
    point = first_point / 2 + second_point / 2
    reprojection = {}
    for suffix in ("before", "after"):
        _, k, transform, _, _ = _observation(inputs[suffix], observations)
        camera_point = transform[:3, :3].T @ (point - transform[:3, 3])
        if camera_point[2] <= 1e-12:
            result["reason"] = "triangulated_midpoint_behind_camera"
            return result
        projected = k @ camera_point
        pixel = projected[:2] / projected[2]
        error = pixel - _vec(inputs[suffix]["pixel_uv"], 2)
        reprojection[suffix] = dict(
            pixel_uv=pixel.tolist(),
            reprojection_minus_input_px=error.tolist(),
            error_px=math.hypot(*error),
        )
    result.update(
        numerical_solution_available=True,
        point_environment_m=point.tolist(),
        reprojection=reprojection,
    )
    return result


def _quaternion(value):
    quaternion = _vec(value, 4)
    norm = math.hypot(*quaternion)
    if (
        not math.isfinite(norm)
        or norm < 1e-12
        or abs(norm - 1.0) > _QUATERNION_NORM_TOLERANCE
    ):
        raise ValueError(
            "Quaternion must be finite, nonzero, and within0.001 of unit norm"
        )
    return quaternion / norm, dict(
        input_norm=norm,
        normalization_applied=norm != 1.0,
        max_norm_deviation=_QUATERNION_NORM_TOLERANCE,
    )


def _rotation_quaternion(rotation):
    # Symmetric eigenproblem avoids the near-180-degree division in trace formulas.
    r = rotation
    k = (
        np.asarray(
            [
                [
                    r[0, 0] - r[1, 1] - r[2, 2],
                    r[0, 1] + r[1, 0],
                    r[0, 2] + r[2, 0],
                    r[2, 1] - r[1, 2],
                ],
                [
                    r[0, 1] + r[1, 0],
                    r[1, 1] - r[0, 0] - r[2, 2],
                    r[1, 2] + r[2, 1],
                    r[0, 2] - r[2, 0],
                ],
                [
                    r[0, 2] + r[2, 0],
                    r[1, 2] + r[2, 1],
                    r[2, 2] - r[0, 0] - r[1, 1],
                    r[1, 0] - r[0, 1],
                ],
                [
                    r[2, 1] - r[1, 2],
                    r[0, 2] - r[2, 0],
                    r[1, 0] - r[0, 1],
                    r[0, 0] + r[1, 1] + r[2, 2],
                ],
            ]
        )
        / 3.0
    )
    _, axes = np.linalg.eigh(k)
    x, y, z, w = axes[:, -1]
    result = np.asarray([w, x, y, z])
    if result[np.argmax(np.abs(result))] < 0:
        result = -result
    return result.tolist()


def _checked_result(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Geometry result is not finite")
    if isinstance(value, dict):
        for item in value.values():
            _checked_result(item)
    elif isinstance(value, list):
        for item in value:
            _checked_result(item)
    return value


def dispatch_geometry(
    name, arguments, observations: Mapping[str, dict], embodiment: dict
) -> dict:
    """Execute pure public geometry or raise ValueError for invalid inputs.

    ``embodiment`` is accepted for the shared dispatcher contract; no private
    fields are read and no robot-specific axis semantics are inferred from it.
    """
    specifications = {
        spec["name"]: spec["inputSchema"] for spec in geometry_tool_specs()
    }
    if not isinstance(name, str) or name not in specifications:
        raise ValueError("Unknown public geometry tool")
    schema = specifications[name]
    _keys(
        arguments,
        schema["required"],
        set(schema["properties"]) - set(schema["required"]),
    )
    result = dict(
        tool=name,
        version=PUBLIC_GEOMETRY_VERSION,
        computation_only=True,
        scene_identity_read=False,
        object_pose_read=False,
        task_success_evaluated=False,
    )
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if name == "geometry_project":
            _, k, transform, shape, provenance = _observation(arguments, observations)
            point = _vec(arguments["point_environment_m"], 3)
            camera_point = transform[:3, :3].T @ (point - transform[:3, 3])
            if not np.all(np.isfinite(camera_point)):
                raise ValueError("Projected camera point is not finite")
            in_front = bool(camera_point[2] > 1e-12)
            pixel = None
            if in_front:
                projected = k @ camera_point
                pixel = (projected[:2] / projected[2]).tolist()
            height, width = shape[:2]
            result.update(
                pixel_uv=pixel,
                point_in_front_of_camera=in_front,
                pixel_in_image=bool(
                    pixel is not None
                    and 0 <= pixel[0] < width
                    and 0 <= pixel[1] < height
                ),
                provenance=dict(
                    provenance,
                    point_source="caller_supplied_unverified",
                    point_environment_m=point.tolist(),
                ),
                assumptions=[
                    "undistorted calibrated pinhole camera",
                    "input point is not verified as a scene point",
                ],
                visibility_evaluated=False,
            )
        elif name in ("geometry_ray", "geometry_plane_intersect"):
            observation, origin, direction, provenance = _ray(arguments, observations)
            result.update(
                ray_origin_environment_m=origin.tolist(),
                ray_direction_environment=direction.tolist(),
            )
            if name == "geometry_plane_intersect":
                point, normal, source = _plane(arguments, observation)
                denominator = float(normal @ direction)
                point_out, distance, reason = None, None, None
                if abs(denominator) < 1e-9:
                    reason = "ray_parallel_to_plane"
                else:
                    distance = float(normal @ (point - origin)) / denominator
                    if distance <= 1e-12:
                        reason = "intersection_not_in_front_of_camera"
                        distance = None
                    else:
                        point_out = (origin + distance * direction).tolist()
                result.update(
                    point_environment_m=point_out,
                    distance_along_ray_m=distance,
                    intersection_exists=point_out is not None,
                    reason=reason,
                    provenance=dict(
                        provenance,
                        plane_source=source,
                        plane_point_environment_m=point.tolist(),
                        plane_normal_environment=normal.tolist(),
                    ),
                    assumptions=[
                        "the supplied or public table plane is the plane intended by the caller",
                        "the intersection is not verified as an object surface or contact point",
                    ],
                    object_surface_evaluated=False,
                )
            else:
                result.update(
                    provenance=provenance,
                    assumptions=[
                        "undistorted calibrated pinhole camera",
                        "a single RGB ray contains no scene depth",
                    ],
                )
        elif name == "geometry_triangulate_correspondence":
            result.update(_triangulate(arguments, observations))
        elif name == "geometry_axes_to_quaternion":
            frame = _text(arguments["coordinate_frame"], "coordinate_frame")
            x = _unit(_vec(arguments["local_x_axis_environment"], 3), "Local X axis")
            y_input = _unit(
                _vec(arguments["local_y_axis_environment"], 3), "Local Y axis"
            )
            dot = float(x @ y_input)
            if abs(dot) > _AXIS_DOT_TOLERANCE:
                raise ValueError("Local X and Y axes must be orthogonal within1e-6")
            y = _unit(y_input - dot * x, "Local Y axis")
            z = np.cross(x, y)
            result.update(
                quaternion_wxyz=_rotation_quaternion(np.column_stack([x, y, z])),
                local_axes_environment=dict(x=x.tolist(), y=y.tolist(), z=z.tolist()),
                provenance=dict(
                    coordinate_frame=frame,
                    axes_source="caller_selected",
                    normalized_input_dot=dot,
                    orthogonalization_applied=bool(abs(dot) > 32 * np.finfo(float).eps),
                ),
                assumptions=[
                    "quaternion rotates local axes into the named environment frame",
                    "the caller chooses axes using the public robot convention",
                ],
                pose_selected=False,
            )
        elif name == "geometry_transform_point":
            source = _text(arguments["source_frame"], "source_frame")
            target = _text(arguments["target_frame"], "target_frame")
            point = _vec(arguments["point_source_m"], 3)
            transform = _rigid(arguments["T_target_source"])
            result.update(
                point_target_m=(transform[:3, :3] @ point + transform[:3, 3]).tolist(),
                provenance=dict(
                    source_frame=source,
                    target_frame=target,
                    transform_source="caller_supplied_unverified",
                    point_source="caller_supplied_unverified",
                ),
                assumptions=[
                    "T_target_source maps the named source frame into the named target frame",
                    "frame labels and transform provenance are not verified",
                ],
            )
        else:
            frame = _text(arguments["coordinate_frame"], "coordinate_frame")
            target = _vec(arguments["target_pose_wxyz"], 7)
            actual = _vec(arguments["actual_pose_wxyz"], 7)
            q_target, target_receipt = _quaternion(target[3:].tolist())
            q_actual, actual_receipt = _quaternion(actual[3:].tolist())
            delta = target[:3] - actual[:3]
            dot = min(1.0, max(0.0, abs(float(q_target @ q_actual))))
            result.update(
                target_minus_actual_translation_m=delta.tolist(),
                position_error_m=math.hypot(*delta),
                rotation_error_rad=2 * math.acos(dot),
                provenance=dict(
                    coordinate_frame=frame,
                    target_source="caller_supplied",
                    actual_source="caller_supplied",
                    target_quaternion=target_receipt,
                    actual_quaternion=actual_receipt,
                ),
                assumptions=[
                    "both input poses use the same named coordinate frame",
                    "no target tolerance or task success threshold is applied",
                ],
                reached_evaluated=False,
            )
    return _checked_result(result)
