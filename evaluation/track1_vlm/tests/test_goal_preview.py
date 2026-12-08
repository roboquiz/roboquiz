"""Pose overlays use only a host-bound RGB file and its public calibration."""

import copy
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, UnidentifiedImageError
import pytest

from agentbench.goal_preview import AXIS_LENGTH_M, GOAL_PREVIEW_VERSION, preview_pose
from agentbench.storage import file_sha, read_json


class PublicRollout(SimpleNamespace):
    def __getattr__(self, name):
        if name in ("goal_pose_frame", "goal_capabilities"):
            return None
        raise AssertionError(
            f"Preview accessed undeclared/private rollout field: {name}"
        )


@pytest.fixture
def rollout(tmp_path):
    output = tmp_path / "rollout"
    root = output / "observations" / "000"
    root.mkdir(parents=True)
    source = root / "cam_high.png"
    Image.new("RGB", (320, 240), (92, 105, 118)).save(source)
    calibration = dict(
        intrinsic_matrix=[[200, 0, 160], [0, 200, 120], [0, 0, 1]],
        T_environment_camera_opencv=np.eye(4).tolist(),
        image_shape_hwc=[240, 320, 3],
        distortion_coefficients=[0, 0, 0, 0, 0],
        image_sha256=file_sha(source),
    )
    measurement = dict(
        coordinate_frame="environment_origin",
        cameras={
            camera: copy.deepcopy(calibration)
            for camera in ("cam_head", "cam_left_wrist", "cam_right_wrist")
        },
        robot_measured_state={},
        table_plane=None,
    )
    return PublicRollout(
        output=output,
        goal_pose_frame="tcp",
        public_observations={"episode:0": measurement},
        public_observation_images={
            "episode:0": [dict(camera="cam_high", path=str(source))]
        },
    )


def call(rollout, **changes):
    arguments = dict(
        observation_id="episode:0",
        camera="cam_head",
        position=[0, 0, 1],
        quaternion_wxyz=[1, 0, 0, 0],
    )
    arguments.update(changes)
    return preview_pose(rollout, **arguments)


def source(rollout):
    return Path(rollout.public_observation_images["episode:0"][0]["path"])


def test_preview_projects_exact_pose_and_axes_without_touching_source(rollout):
    original = source(rollout).read_bytes()
    result = call(rollout)
    assert result["schema"] == GOAL_PREVIEW_VERSION
    assert result["physical_steps"] == result["candidate_api_calls"] == 0
    assert result["projected_points"]["origin"]["pixel_uv"] == [160, 120]
    assert result["projected_points"]["x"]["pixel_uv"] == [168, 120]
    assert result["projected_points"]["y"]["pixel_uv"] == [160, 128]
    assert result["projected_points"]["z"]["pixel_uv"] == [160, 120]
    assert all(
        row["axis_length_m"] == AXIS_LENGTH_M == 0.04
        for row in result["rendering"].values()
    )
    path = Path(result["path"])
    assert path.is_relative_to(rollout.output / "observations" / "_goal_previews")
    assert file_sha(path) == result["sha256"]
    assert read_json(path.with_suffix(".json")) == result
    with Image.open(path) as image:
        assert image.size == (320, 240) and image.mode == "RGB"
        assert np.any(np.asarray(image) != np.array([92, 105, 118]))
        metadata = json.loads(image.info["agentbench_preview"])
        assert (
            metadata["request"]["source_image_sha256"]
            == hashlib.sha256(original).hexdigest()
        )
        assert metadata["provenance"]["gripper_cad_rendered"] is False
    assert source(rollout).read_bytes() == original
    for key in (
        "scene_identity_read",
        "object_pose_read",
        "gripper_cad_rendered",
        "reachability_checked",
        "collision_checked",
        "grasp_quality_evaluated",
        "pose_selected",
        "candidate_ranked",
        "occlusion_checked",
    ):
        assert result["provenance"][key] is False


def test_quaternion_rotates_local_axes_and_normalization_is_disclosed(rollout):
    result = call(rollout, quaternion_wxyz=[0.707, 0, 0, 0.707])
    assert result["projected_points"]["x"]["pixel_uv"] == pytest.approx([160, 128])
    assert result["projected_points"]["y"]["pixel_uv"] == pytest.approx([152, 120])
    adapter = result["provenance"]["quaternion_adapter"]
    assert (
        adapter["normalization_applied"] is True
        and adapter["max_norm_deviation"] == 0.001
    )
    assert result["proposed_pose"]["original_quaternion_wxyz"] == [0.707, 0, 0, 0.707]
    assert math.hypot(
        *result["proposed_pose"]["normalized_quaternion_wxyz"]
    ) == pytest.approx(1)


def test_native_camera_alias_does_not_use_another_image(rollout):
    result = call(rollout, camera="cam_high")
    assert result["camera"] == "cam_head"
    assert result["provenance"]["source_image_path"] == str(source(rollout))


def test_repeated_requests_create_new_immutable_copies_with_same_request_digest(
    rollout,
):
    first = call(rollout)
    first_bytes = Path(first["path"]).read_bytes()
    second = call(rollout)
    assert first["path"] != second["path"]
    assert first["request_sha256"] == second["request_sha256"]
    assert Path(first["path"]).read_bytes() == first_bytes
    assert file_sha(Path(second["path"])) == second["sha256"]
    assert source(rollout).name == "cam_high.png"


@pytest.mark.parametrize(
    "changes",
    [
        dict(position=[True, 0, 1]),
        dict(position=[0, 0, float("nan")]),
        dict(position=[0, 0, float("inf")]),
        dict(position=[0, 1]),
        dict(quaternion_wxyz=[0, 0, 0, 0]),
        dict(quaternion_wxyz=[1.002, 0, 0, 0]),
        dict(quaternion_wxyz=[float("nan"), 0, 0, 1]),
        dict(quaternion_wxyz=[True, 0, 0, 0]),
        dict(camera="private_cam"),
        dict(observation_id="unknown"),
    ],
)
def test_invalid_pose_or_observation_cannot_create_artifact(rollout, changes):
    with pytest.raises(ValueError):
        call(rollout, **changes)
    assert not (rollout.output / "observations" / "_goal_previews").exists()


def test_orientation_is_required_and_is_never_inferred(rollout):
    with pytest.raises(TypeError):
        preview_pose(rollout, "episode:0", "cam_head", [0, 0, 1])


def test_missing_camera_mapping_never_reads_an_arbitrary_model_path(rollout):
    with pytest.raises(ValueError, match="exactly one bound"):
        call(rollout, camera="cam_left_wrist")
    assert not (rollout.output / "observations" / "_goal_previews").exists()


def test_duplicate_alias_mapping_is_ambiguous_and_rejected(rollout):
    rollout.public_observation_images["episode:0"].append(
        dict(camera="cam_head", path=str(source(rollout)))
    )
    with pytest.raises(ValueError, match="exactly one bound"):
        call(rollout)


def test_outside_rollout_image_is_not_read(rollout, tmp_path):
    outside = tmp_path / "private.png"
    Image.new("RGB", (320, 240)).save(outside)
    rollout.public_observation_images["episode:0"][0]["path"] = str(outside)
    with pytest.raises(ValueError, match="rollout.output/observations"):
        call(rollout)


def test_parent_traversal_cannot_escape_image_scope(rollout):
    private = rollout.output / "private"
    private.mkdir()
    Image.new("RGB", (320, 240)).save(private / "secret.png")
    rollout.public_observation_images["episode:0"][0]["path"] = str(
        rollout.output / "observations" / ".." / "private" / "secret.png"
    )
    with pytest.raises(ValueError, match="escapes"):
        call(rollout)


@pytest.mark.parametrize("kind", ["file", "parent", "preview_directory"])
def test_symlinks_are_rejected(rollout, tmp_path, kind):
    original = source(rollout)
    if kind == "file":
        target = original.with_name("alias.png")
        target.symlink_to(original)
        rollout.public_observation_images["episode:0"][0]["path"] = str(target)
    elif kind == "parent":
        parent = rollout.output / "observations" / "alias"
        parent.symlink_to(original.parent, target_is_directory=True)
        rollout.public_observation_images["episode:0"][0]["path"] = str(
            parent / original.name
        )
    else:
        (rollout.output / "observations" / "_goal_previews").symlink_to(
            tmp_path, target_is_directory=True
        )
    with pytest.raises(ValueError, match="symlinks"):
        call(rollout)


def test_hash_mismatch_does_not_get_a_new_preview(rollout):
    Image.new("RGB", (320, 240), (20, 20, 20)).save(source(rollout))
    with pytest.raises(ValueError, match="capture-bound hash"):
        call(rollout)


@pytest.mark.parametrize(
    "kind",
    ["dimensions", "channels", "intrinsics", "extrinsics", "distortion", "frame"],
)
def test_invalid_calibration_or_image_binding_is_rejected(rollout, kind):
    measurement = rollout.public_observations["episode:0"]
    calibration = measurement["cameras"]["cam_head"]
    if kind == "dimensions":
        calibration["image_shape_hwc"] = [120, 160, 3]
    elif kind == "channels":
        calibration["image_shape_hwc"] = [240, 320, 4]
    elif kind == "intrinsics":
        calibration["intrinsic_matrix"] = np.eye(3).tolist()
    elif kind == "extrinsics":
        calibration["T_environment_camera_opencv"][0][0] = 2
    elif kind == "distortion":
        calibration["distortion_coefficients"] = [0.1, 0, 0, 0, 0]
    else:
        measurement["coordinate_frame"] = "object_hidden_frame"
    with pytest.raises(ValueError):
        call(rollout)


def test_corrupt_image_io_error_is_not_hidden_as_pose_validation(rollout):
    source(rollout).write_bytes(b"not an RGB image")
    rollout.public_observations["episode:0"]["cameras"]["cam_head"].pop("image_sha256")
    with pytest.raises(UnidentifiedImageError):
        call(rollout)


def test_no_image_hash_claim_is_invented_when_calibration_has_none(rollout):
    rollout.public_observations["episode:0"]["cameras"]["cam_head"].pop("image_sha256")
    result = call(rollout)
    assert result["provenance"]["source_image_hash_verified"] is False
    assert result["provenance"]["source_image_sha256"] == file_sha(source(rollout))


def test_behind_camera_pose_gets_explicit_not_drawn_result(rollout):
    result = call(rollout, position=[0, 0, -1])
    assert result["origin_drawn"] is False
    assert result["projected_points"]["origin"]["pixel_uv"] is None
    assert all(not row["drawn"] for row in result["rendering"].values())
    assert Path(result["path"]).is_file()


def test_outside_view_does_not_clip_or_substitute_requested_pose(rollout):
    result = call(rollout, position=[1000, 0, 1])
    assert result["origin_drawn"] is False
    assert result["proposed_pose"]["position_environment_m"] == [1000, 0, 1]
    assert result["projected_points"]["origin"]["pixel_uv"] == [200160, 120]
    assert not any(row["drawn"] for row in result["rendering"].values())


def test_nonidentity_extrinsics_use_capture_bound_transform(rollout):
    calibration = rollout.public_observations["episode:0"]["cameras"]["cam_head"]
    calibration["T_environment_camera_opencv"][0][3] = 1
    result = call(rollout, position=[1, 0, 1])
    assert result["projected_points"]["origin"]["pixel_uv"] == [160, 120]
    assert result["projected_points"]["x"]["pixel_uv"] == pytest.approx([168, 120])


def test_same_nonce_cannot_overwrite_a_previous_image(rollout, monkeypatch):
    import agentbench.goal_preview as module

    monkeypatch.setattr(
        module.uuid, "uuid4", lambda: SimpleNamespace(hex="fixed-preview-nonce")
    )
    first = call(rollout)
    digest = file_sha(Path(first["path"]))
    with pytest.raises(FileExistsError):
        call(rollout)
    assert file_sha(Path(first["path"])) == digest


def test_preview_does_not_mutate_public_observations_or_image_mapping(rollout):
    measurements = copy.deepcopy(rollout.public_observations)
    images = copy.deepcopy(rollout.public_observation_images)
    call(rollout)
    assert rollout.public_observations == measurements
    assert rollout.public_observation_images == images


def test_capture_rgb_array_hash_binds_png_when_encoded_file_hash_is_absent(rollout):
    calibration = rollout.public_observations["episode:0"]["cameras"]["cam_head"]
    calibration.pop("image_sha256")
    with Image.open(source(rollout)) as image:
        calibration["rgb_array_sha256"] = hashlib.sha256(image.tobytes()).hexdigest()
    result = call(rollout)
    assert result["provenance"]["source_image_hash_verified"] is False
    assert result["provenance"]["source_rgb_array_hash_verified"] is True
    assert result["provenance"]["capture_image_binding_verified"] is True
    assert (
        result["provenance"]["source_rgb_array_sha256"]
        == calibration["rgb_array_sha256"]
    )


def test_same_size_wrong_frame_pixels_cannot_pass_capture_array_hash(rollout):
    calibration = rollout.public_observations["episode:0"]["cameras"]["cam_head"]
    calibration.pop("image_sha256")
    with Image.open(source(rollout)) as image:
        calibration["rgb_array_sha256"] = hashlib.sha256(image.tobytes()).hexdigest()
    Image.new("RGB", (320, 240), (10, 20, 30)).save(source(rollout))
    with pytest.raises(ValueError, match="capture-bound array hash"):
        call(rollout)


@pytest.mark.parametrize(
    "declaration,expected,source_field",
    [
        ("link6", "link6", "rollout.goal_pose_frame"),
        ("tcp", "nominal_tcp", "rollout.goal_pose_frame"),
        (None, "caller_pose", "unspecified_public_caller_pose"),
    ],
)
def test_pose_origin_label_follows_explicit_controlled_frame(
    rollout, declaration, expected, source_field
):
    rollout.goal_pose_frame = declaration
    result = call(rollout)
    assert result["provenance"]["pose_frame"] == expected
    assert result["provenance"]["pose_frame_declaration_source"] == source_field
    assert result["proposed_pose"]["controlled_pose_frame"] == expected
    with Image.open(result["path"]) as image:
        metadata = json.loads(image.info["agentbench_preview"])
        assert metadata["provenance"]["pose_frame"] == expected


def test_capability_frame_is_used_when_client_frame_is_not_declared(rollout):
    rollout.goal_pose_frame = None
    rollout.goal_capabilities = dict(pose_frame="link6")
    result = call(rollout)
    assert result["provenance"]["pose_frame"] == "link6"
    assert (
        result["provenance"]["pose_frame_declaration_source"]
        == "rollout.goal_capabilities.pose_frame"
    )
