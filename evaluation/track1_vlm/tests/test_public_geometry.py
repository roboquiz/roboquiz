import copy
import json
import math

import numpy as np
import pytest

from agentbench.geometry import rotate
from agentbench.public_geometry import (
    PUBLIC_GEOMETRY_VERSION,
    dispatch_geometry,
    geometry_tool_specs,
)


@pytest.fixture
def observations():
    camera = dict(
        intrinsic_matrix=[[500, 0, 320], [0, 400, 240], [0, 0, 1]],
        T_environment_camera_opencv=[
            [1, 0, 0, 1],
            [0, 1, 0, 2],
            [0, 0, 1, 3],
            [0, 0, 0, 1],
        ],
        image_shape_hwc=[480, 640, 3],
        distortion_coefficients=[0, 0, 0, 0, 0],
    )
    return {
        "obs_old": dict(
            coordinate_frame="environment_origin",
            cameras={
                name: copy.deepcopy(camera)
                for name in ("cam_head", "cam_left_wrist", "cam_right_wrist")
            },
            table_plane=dict(
                point_environment_m=[0, 0, 5],
                normal_environment=[0, 0, 1],
                offset_m=-5,
            ),
        )
    }


def observed(**extra):
    return dict(observation_id="obs_old", camera="cam_head", **extra)


def call(name, args, observations=None):
    return dispatch_geometry("geometry_" + name, args, observations or {}, {})


def test_tool_schemas_are_closed_prefixed_fresh_and_json_safe():
    specs = geometry_tool_specs()
    assert {s["name"] for s in specs} == {
        "geometry_project",
        "geometry_ray",
        "geometry_plane_intersect",
        "geometry_triangulate_correspondence",
        "geometry_axes_to_quaternion",
        "geometry_transform_point",
        "geometry_pose_errors",
    }
    for spec in specs:
        assert spec["type"] == "function"
        schema = spec["inputSchema"]
        assert schema["additionalProperties"] is False
        assert set(schema["required"]) <= set(schema["properties"])
    json.dumps(specs, allow_nan=False)
    specs[0]["inputSchema"]["properties"]["camera"]["enum"].append("private_camera")
    assert "private_camera" not in str(geometry_tool_specs())


def test_project_uses_named_observation_not_latest(observations):
    observations["obs_new"] = copy.deepcopy(observations["obs_old"])
    observations["obs_new"]["cameras"]["cam_head"]["T_environment_camera_opencv"][0][
        3
    ] = 2
    args = observed(point_environment_m=[1.4, 2.2, 5])
    old = call("project", args, observations)
    new = call("project", dict(args, observation_id="obs_new"), observations)
    assert old["pixel_uv"] == pytest.approx([420, 280])
    assert new["pixel_uv"] == pytest.approx([170, 280])
    assert old["provenance"]["observation_id"] == "obs_old"
    assert old["visibility_evaluated"] is False
    assert old["object_pose_read"] is False
    assert old["version"] == PUBLIC_GEOMETRY_VERSION


@pytest.mark.parametrize("point", [[1, 2, 3], [1, 2, 2]])
def test_project_at_or_behind_camera_has_no_pixel(point, observations):
    result = call("project", observed(point_environment_m=point), observations)
    assert result["pixel_uv"] is None
    assert result["point_in_front_of_camera"] is False
    assert result["pixel_in_image"] is False
    json.dumps(result, allow_nan=False)


def test_projection_may_be_outside_image_without_claiming_occlusion(observations):
    result = call("project", observed(point_environment_m=[10, 2, 5]), observations)
    assert result["pixel_uv"] is not None
    assert result["pixel_in_image"] is False
    assert result["visibility_evaluated"] is False


def test_ray_roundtrip_and_rotated_camera_transform_direction(observations):
    transform = observations["obs_old"]["cameras"]["cam_head"][
        "T_environment_camera_opencv"
    ]
    transform[0][:3], transform[1][:3], transform[2][:3] = (
        [0, -1, 0],
        [1, 0, 0],
        [0, 0, 1],
    )
    args = observed(pixel_uv=[420, 280])
    ray = call("ray", args, observations)
    assert ray["ray_origin_environment_m"] == [1, 2, 3]
    assert ray["ray_direction_environment"] == pytest.approx(
        np.asarray([-0.1, 0.2, 1]) / math.sqrt(1.05)
    )
    point = np.asarray(ray["ray_origin_environment_m"]) + 4 * np.asarray(
        ray["ray_direction_environment"]
    )
    projection = call(
        "project", observed(point_environment_m=point.tolist()), observations
    )
    assert projection["pixel_uv"] == pytest.approx([420, 280])
    assert ray["provenance"]["scene_depth_available"] is False


@pytest.mark.parametrize("pixel", [[-1, 240], [640, 240], [320, 480], [320, -0.1]])
def test_ray_rejects_outside_pixels(pixel, observations):
    with pytest.raises(ValueError, match="outside"):
        call("ray", observed(pixel_uv=pixel), observations)


def test_caller_plane_and_explicit_public_table_agree(observations):
    base = observed(pixel_uv=[420, 280])
    caller = call(
        "plane_intersect",
        dict(
            base,
            plane_source="caller",
            plane_point_environment_m=[0, 0, 5],
            plane_normal_environment=[0, 0, 2],
        ),
        observations,
    )
    table = call(
        "plane_intersect", dict(base, plane_source="public_table"), observations
    )
    assert caller["point_environment_m"] == pytest.approx([1.4, 2.2, 5])
    assert table["point_environment_m"] == pytest.approx(caller["point_environment_m"])
    assert (
        table["provenance"]["plane_source"]
        == "table_plane_already_in_named_public_observation"
    )
    assert caller["provenance"]["plane_source"] == "caller_supplied_unverified"
    assert caller["object_surface_evaluated"] is False


@pytest.mark.parametrize(
    "normal,point,reason",
    [
        ([1, 0, 0], [2, 0, 0], "ray_parallel_to_plane"),
        ([0, 0, 1], [0, 0, 2], "intersection_not_in_front_of_camera"),
        ([0, 0, 1], [0, 0, 3], "intersection_not_in_front_of_camera"),
    ],
)
def test_plane_unsolvable_is_explicit_not_invented(normal, point, reason, observations):
    result = call(
        "plane_intersect",
        observed(
            pixel_uv=[320, 240],
            plane_source="caller",
            plane_point_environment_m=point,
            plane_normal_environment=normal,
        ),
        observations,
    )
    assert result["point_environment_m"] is None
    assert result["intersection_exists"] is False
    assert result["reason"] == reason
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    "plane",
    [
        None,
        {},
        dict(point_environment_m=[0, 0, 5], normal_environment=[0, 0, 1], offset_m=-4),
    ],
)
def test_missing_or_inconsistent_public_plane_fails_closed(plane, observations):
    observations["obs_old"]["table_plane"] = plane
    with pytest.raises(ValueError):
        call(
            "plane_intersect",
            observed(pixel_uv=[320, 240], plane_source="public_table"),
            observations,
        )


@pytest.mark.parametrize(
    "args",
    [
        dict(plane_source="caller"),
        dict(plane_source="caller", plane_point_environment_m=[0, 0, 5]),
        dict(
            plane_source="caller",
            plane_point_environment_m=[0, 0, 5],
            plane_normal_environment=[0, 0, 0],
        ),
        dict(plane_source="public_table", plane_point_environment_m=[0, 0, 5]),
        dict(plane_source="true_bowl_surface"),
    ],
)
def test_plane_sources_are_explicit_and_cannot_be_mixed(args, observations):
    with pytest.raises(ValueError):
        call("plane_intersect", observed(pixel_uv=[320, 240], **args), observations)


@pytest.mark.parametrize(
    "x,y",
    [
        ([1, 0, 0], [0, 1, 0]),
        ([0, 1, 0], [-1, 0, 0]),
        ([-1, 0, 0], [0, -1, 0]),
        ([0, 0, 1], [0, 1, 0]),
        ([1, 1, 1], [1, -1, 0]),
    ],
)
def test_axes_quaternion_rotates_local_basis_without_selecting_direction(x, y):
    result = call(
        "axes_to_quaternion",
        dict(
            local_x_axis_environment=x,
            local_y_axis_environment=y,
            coordinate_frame="environment_origin",
        ),
    )
    q = result["quaternion_wxyz"]
    assert math.hypot(*q) == pytest.approx(1)
    assert rotate(q, [1, 0, 0]) == pytest.approx(
        np.asarray(x) / math.hypot(*x), abs=1e-12
    )
    assert rotate(q, [0, 1, 0]) == pytest.approx(
        np.asarray(y) / math.hypot(*y), abs=1e-12
    )
    assert result["pose_selected"] is False


def test_tiny_axis_residual_is_disclosed():
    result = call(
        "axes_to_quaternion",
        dict(
            local_x_axis_environment=[1, 0, 0],
            local_y_axis_environment=[1e-7, 1, 0],
            coordinate_frame="environment_origin",
        ),
    )
    assert result["provenance"]["orthogonalization_applied"] is True
    assert result["local_axes_environment"]["y"] == pytest.approx([0, 1, 0])


@pytest.mark.parametrize(
    "x,y", [([0, 0, 0], [0, 1, 0]), ([1, 0, 0], [1, 0, 0]), ([1, 0, 0], [1e-4, 1, 0])]
)
def test_degenerate_or_nonorthogonal_axes_rejected(x, y):
    with pytest.raises(ValueError):
        call(
            "axes_to_quaternion",
            dict(
                local_x_axis_environment=x,
                local_y_axis_environment=y,
                coordinate_frame="environment_origin",
            ),
        )


def test_transform_point_uses_forward_direction_and_no_frame_lookup():
    result = call(
        "transform_point",
        dict(
            point_source_m=[1, 0, 0],
            source_frame="caller_camera",
            target_frame="caller_world",
            T_target_source=[[0, -1, 0, 1], [1, 0, 0, 2], [0, 0, 1, 3], [0, 0, 0, 1]],
        ),
    )
    assert result["point_target_m"] == pytest.approx([1, 3, 3])
    assert result["provenance"]["transform_source"] == "caller_supplied_unverified"


def test_pose_errors_sign_invariant_quaternion_and_target_minus_actual():
    result = call(
        "pose_errors",
        dict(
            actual_pose_wxyz=[0, 0, 0, -1, 0, 0, 0],
            target_pose_wxyz=[0.3, 0.4, 0, math.sqrt(0.5), 0, 0, math.sqrt(0.5)],
            coordinate_frame="environment_origin",
        ),
    )
    assert result["position_error_m"] == pytest.approx(0.5)
    assert result["target_minus_actual_translation_m"] == pytest.approx([0.3, 0.4, 0])
    assert result["rotation_error_rad"] == pytest.approx(math.pi / 2)
    assert result["task_success_evaluated"] is False
    assert result["reached_evaluated"] is False


def test_pose_errors_accept_and_disclose_shared_small_quaternion_rounding():
    result = call(
        "pose_errors",
        dict(
            actual_pose_wxyz=[0, 0, 0, 1, 0, 0, 0],
            target_pose_wxyz=[0, 0, 0, 0.707, 0, 0, 0.707],
            coordinate_frame="environment_origin",
        ),
    )
    assert result["rotation_error_rad"] == pytest.approx(math.pi / 2)
    assert result["provenance"]["target_quaternion"]["normalization_applied"] is True


@pytest.mark.parametrize("quat", [[0, 0, 0, 0], [2, 0, 0, 0], [0.7, 0, 0, 0.7]])
def test_pose_errors_reject_bad_quaternions(quat):
    with pytest.raises(ValueError, match="Quaternion"):
        call(
            "pose_errors",
            dict(
                actual_pose_wxyz=[0, 0, 0, 1, 0, 0, 0],
                target_pose_wxyz=[0, 0, 0, *quat],
                coordinate_frame="environment_origin",
            ),
        )


@pytest.mark.parametrize(
    "value", [float("nan"), float("inf"), -float("inf"), True, "1"]
)
@pytest.mark.parametrize(
    "name,args,key",
    [
        ("project", observed(point_environment_m=[1, 2, 5]), "point_environment_m"),
        ("ray", observed(pixel_uv=[320, 240]), "pixel_uv"),
        (
            "axes_to_quaternion",
            dict(
                local_x_axis_environment=[1, 0, 0],
                local_y_axis_environment=[0, 1, 0],
                coordinate_frame="environment_origin",
            ),
            "local_x_axis_environment",
        ),
        (
            "pose_errors",
            dict(
                target_pose_wxyz=[0, 0, 0, 1, 0, 0, 0],
                actual_pose_wxyz=[0, 0, 0, 1, 0, 0, 0],
                coordinate_frame="environment_origin",
            ),
            "target_pose_wxyz",
        ),
    ],
)
def test_all_caller_vectors_reject_nonfinite_boolean_and_nonnumeric(
    value, name, args, key, observations
):
    args = copy.deepcopy(args)
    args[key][0] = value
    with pytest.raises(ValueError):
        call(name, args, observations)


@pytest.mark.parametrize(
    "field,value",
    [
        ("intrinsic_matrix", [[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
        ("intrinsic_matrix", [[-500, 0, 320], [0, 400, 240], [0, 0, 1]]),
        ("intrinsic_matrix", [[500, 0, 320], [0, 400, 240], [0, 0, 0]]),
        ("intrinsic_matrix", [[500, 0, float("nan")], [0, 400, 240], [0, 0, 1]]),
        ("intrinsic_matrix", [[500, 0], [0, 400]]),
        (
            "T_environment_camera_opencv",
            [[-1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        ),
        (
            "T_environment_camera_opencv",
            [[2, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        ),
        (
            "T_environment_camera_opencv",
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 1, 1]],
        ),
        ("image_shape_hwc", [480, 640, 1]),
        ("image_shape_hwc", [480, 640, True]),
        ("image_shape_hwc", [480.0, 640, 3]),
        ("distortion_coefficients", [0.01, 0, 0, 0, 0]),
    ],
)
def test_invalid_calibration_fails_closed(field, value, observations):
    observations["obs_old"]["cameras"]["cam_head"][field] = value
    with pytest.raises(ValueError):
        call("ray", observed(pixel_uv=[320, 240]), observations)


@pytest.mark.parametrize(
    "change",
    [
        {"observation_id": "missing"},
        {"camera": "depth_camera"},
        {"observation_id": " obs_old"},
        {"object_id": "bowl_0"},
        {"pixel_uv": [320]},
    ],
)
def test_no_unknown_observation_tool_or_extra_parameters(change, observations):
    with pytest.raises(ValueError):
        call("ray", dict(observed(pixel_uv=[320, 240]), **change), observations)
    with pytest.raises(ValueError, match="Unknown public geometry"):
        dispatch_geometry("get_object_pose", {}, observations, {})


def test_inputs_are_not_mutated_and_private_sibling_data_not_consulted(observations):
    class Forbidden(dict):
        def __getitem__(self, key):
            raise AssertionError("Private scene state was accessed")

    observations["obs_old"]["objects"] = Forbidden()
    before = copy.deepcopy(observations)
    args = observed(pixel_uv=[320, 240])
    saved = copy.deepcopy(args)
    result = call("ray", args, observations)
    assert args == saved
    assert observations == before
    json.dumps(result, allow_nan=False)


def test_geometry_requires_no_files_simulator_or_model(monkeypatch, observations):
    import builtins

    def forbidden(*args, **kwargs):
        raise AssertionError("Geometry must not read a file")

    monkeypatch.setattr(builtins, "open", forbidden)
    result = dispatch_geometry(
        "geometry_ray",
        observed(pixel_uv=[320, 240]),
        observations,
        {"private": object()},
    )
    assert result["ray_direction_environment"] == pytest.approx([0, 0, 1])


@pytest.fixture
def triangulation(observations):
    observations["obs_after"] = copy.deepcopy(observations["obs_old"])
    observations["obs_after"]["cameras"]["cam_right_wrist"][
        "T_environment_camera_opencv"
    ][0][3] = 2
    return observations, dict(
        observation_id_before="obs_old",
        camera_before="cam_head",
        pixel_uv_before=[370, 256],
        observation_id_after="obs_after",
        camera_after="cam_right_wrist",
        pixel_uv_after=[270, 256],
    )


def test_triangulation_of_explicit_correspondence_and_own_calibrations(triangulation):
    observations, args = triangulation
    result = call("triangulate_correspondence", args, observations)
    assert result["numerical_solution_available"] is True
    assert result["point_environment_m"] == pytest.approx([1.5, 2.2, 8])
    assert result["baseline_m"] == 1
    assert result["ray_gap_m"] == pytest.approx(0, abs=1e-12)
    assert result["triangulation_angle_deg"] > 10
    assert result["reprojection"]["before"]["pixel_uv"] == pytest.approx(
        args["pixel_uv_before"]
    )
    assert result["reprojection"]["after"]["pixel_uv"] == pytest.approx(
        args["pixel_uv_after"]
    )
    assert result["reprojection"]["before"]["error_px"] == pytest.approx(0, abs=1e-10)
    assert result["correspondence_verified"] is False
    assert result["uncertainty_m"] is None
    assert "no_pixel_or_calibration_error_model" in result["uncertainty_status"]
    assert result["provenance"]["before"]["observation_id"] == "obs_old"
    assert result["provenance"]["after"]["camera"] == "cam_right_wrist"
    json.dumps(result, allow_nan=False)


def test_triangulation_handles_two_cameras_in_one_public_capture(triangulation):
    observations, args = triangulation
    observations["obs_old"]["cameras"]["cam_right_wrist"] = copy.deepcopy(
        observations["obs_after"]["cameras"]["cam_right_wrist"]
    )
    args["observation_id_after"] = "obs_old"
    result = call("triangulate_correspondence", args, observations)
    assert result["point_environment_m"] == pytest.approx([1.5, 2.2, 8])


def test_triangulation_skew_rays_exposes_gap_and_errors_without_verdict(triangulation):
    observations, args = triangulation
    args["pixel_uv_after"][1] = 260
    result = call("triangulate_correspondence", args, observations)
    assert result["numerical_solution_available"] is True
    assert result["ray_gap_m"] > 0.01
    assert result["reprojection"]["before"]["error_px"] > 0
    assert result["reprojection"]["after"]["error_px"] > 0
    assert result["correspondence_verified"] is False
    assert result["uncertainty_m"] is None
    assert "confidence" not in result


@pytest.mark.parametrize("delta", [0, 1e-7])
def test_triangulation_degenerate_baseline_is_explicit_no_solution(
    delta, triangulation
):
    observations, args = triangulation
    observations["obs_after"]["cameras"]["cam_right_wrist"][
        "T_environment_camera_opencv"
    ][0][3] = (1 + delta)
    result = call("triangulate_correspondence", args, observations)
    assert result["numerical_solution_available"] is False
    assert result["reason"] == "degenerate_camera_baseline"
    assert result["point_environment_m"] is None
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("pixel_after", [[370, 256], [370.0001, 256]])
def test_triangulation_parallel_or_tiny_parallax_is_not_invented(
    pixel_after, triangulation
):
    observations, args = triangulation
    args["pixel_uv_after"] = pixel_after
    result = call("triangulate_correspondence", args, observations)
    assert result["numerical_solution_available"] is False
    assert result["reason"] == "rays_nearly_parallel"
    assert result["point_environment_m"] is None
    assert result["provenance"]["minimum_triangulation_angle_deg"] == 0.1


def test_triangulation_diverging_pixels_have_behind_camera_solution(triangulation):
    observations, args = triangulation
    args["pixel_uv_before"], args["pixel_uv_after"] = (
        args["pixel_uv_after"],
        args["pixel_uv_before"],
    )
    result = call("triangulate_correspondence", args, observations)
    assert result["numerical_solution_available"] is False
    assert result["reason"] == "closest_ray_solution_behind_camera"
    assert result["point_environment_m"] is None
    assert result["distance_along_rays_m"]["before"] < 0
    json.dumps(result, allow_nan=False)


def test_triangulation_cannot_mix_different_world_frames(triangulation):
    observations, args = triangulation
    observations["obs_after"]["coordinate_frame"] = "different_world_origin"
    with pytest.raises(ValueError, match="share one coordinate frame"):
        call("triangulate_correspondence", args, observations)


@pytest.mark.parametrize(
    "field,value",
    [
        ("pixel_uv_before", [float("nan"), 1]),
        ("pixel_uv_after", [True, 1]),
        ("pixel_uv_after", [640, 1]),
        ("observation_id_after", "unknown"),
        ("camera_before", "segmentation"),
    ],
)
def test_triangulation_rejects_bad_caller_inputs(field, value, triangulation):
    observations, args = triangulation
    args[field] = value
    with pytest.raises(ValueError):
        call("triangulate_correspondence", args, observations)


def test_triangulation_requires_no_file_or_image_read_and_keeps_inputs(
    monkeypatch, triangulation
):
    import builtins

    observations, args = triangulation
    originals = copy.deepcopy((observations, args))

    def forbidden(*args, **kwargs):
        raise AssertionError("Triangulation must not open images or files")

    monkeypatch.setattr(builtins, "open", forbidden)
    result = call("triangulate_correspondence", args, observations)
    assert result["point_environment_m"] == pytest.approx([1.5, 2.2, 8])
    assert (observations, args) == originals
