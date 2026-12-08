"""Private real-channel shapes and exact original observation call boundaries."""

import hashlib
import io
from pathlib import Path
from types import SimpleNamespace
import zipfile

import numpy as np
from PIL import Image
import pytest

from agentbench.runtime.initial_visual_capture import (
    CAMERAS,
    CHANNELS,
    InitialVisualCapture,
    asset_evidence,
    pixel_statistics,
    verify_initial_visual_evidence,
)
from agentbench.storage import file_sha, read_json


def boundary(tmp_path, *, info=None, shape=(4, 6), stamp_changes=True):
    state = {"stamp": 1.0}
    image = np.full((*shape, 3), 40, np.uint8)
    obs = {
        "cam_high": image,
        "cam_left_wrist": image.copy(),
        "cam_right_wrist": image.copy(),
    }
    calls = {"get_obs": 0, "render": 0, "physics": 0, "reward": 0}
    ann = []
    ids = np.zeros(shape, np.uint32)
    ids[1:3, 2:5] = 12
    depth = np.full(shape, 1.25, np.float32)
    depth[0, 0] = np.inf

    class Annotator:
        def __init__(self, channel):
            self.channel = channel
            self.calls = 0
            self.attached = []
            self.detached = []

        def attach(self, product):
            self.attached.append(product)

        def detach(self, product):
            self.detached.append(product)

        def get_data(self, *, device):
            assert device == "cpu"
            self.calls += 1
            if self.channel == "distance_to_image_plane":
                return depth[None, ..., None]
            return {
                "data": ids[None, ..., None],
                "info": (
                    info
                    if info is not None
                    else {
                        "idToLabels": {
                            12: "/World/envs/env_0/rigid/cube/model",
                            13: "/World/envs/env_0/rigid/hidden/model",
                        }
                    }
                ),
            }

    def factory(channel):
        item = Annotator(channel)
        ann.append(item)
        return item

    def get_obs():
        calls["get_obs"] += 1
        if stamp_changes:
            state["stamp"] += 1
        return obs

    env = SimpleNamespace(
        sim=SimpleNamespace(
            sim=SimpleNamespace(current_time_step_index=840, current_time=3.36)
        ),
        capture_manager=SimpleNamespace(
            tiled_cameras=[
                SimpleNamespace(_render_product_path="/Render/" + name)
                for name in CAMERAS
            ]
        ),
        camera_manager=SimpleNamespace(
            camera_names=[["cam_head", "cam_left_wrist", "cam_right_wrist"]]
        ),
        get_obs=get_obs,
    )
    render = lambda: {
        "dispatcher_time": state["stamp"],
        "zero_delay_active": True,
        "renderer_mode": "PathTracing",
    }
    assets = lambda env, root, **kwargs: (
        {},
        {
            "cube": "/World/envs/env_0/rigid/cube",
            "hidden": "/World/envs/env_0/rigid/hidden",
        },
    )
    evidence = InitialVisualCapture(
        env, annotator_factory=factory, render_state=render, assets=assets
    )
    directory = tmp_path / "sim/physical-episode/observations"
    directory.mkdir(parents=True)
    np.savez_compressed(directory / "000000.npz", **obs)
    measurements = {
        "cameras": {
            name: {
                "intrinsic_matrix": np.eye(3).tolist(),
                "T_environment_camera_opencv": np.eye(4).tolist(),
            }
            for name in CAMERAS
        }
    }
    return evidence, env, obs, measurements, ann, calls, ids, depth


def test_private_initial_masks_are_bound_to_exact_original_pixels_without_extra_calls(
    tmp_path,
):
    capture, env, obs, measurements, annotators, calls, ids, depth = boundary(tmp_path)
    original = env.get_obs
    with capture:
        assert env.get_obs() is obs
    result = capture.save(tmp_path, "physical-episode", obs, measurements)
    assert env.get_obs is original
    assert calls == {"get_obs": 1, "render": 0, "physics": 0, "reward": 0}
    assert len(annotators) == 6 and all(
        a.calls == 1 and a.attached == a.detached for a in annotators
    )
    assert result["native_step_id"] == 0 and result["episode_id"] == "physical-episode"
    assert result["observation"]["sha256"] == file_sha(
        tmp_path / result["observation"]["path"]
    )
    for name, camera in result["cameras"].items():
        assert camera["synchronization"]["status"] == "captured"
        assert camera["calibration"] == measurements["cameras"][name]
        channel = camera["channels"]["instance_id_segmentation_fast"]
        assert (
            channel["info"]["idToLabels"]["12"] == "/World/envs/env_0/rigid/cube/model"
        )
        with np.load(tmp_path / channel["path"], allow_pickle=False) as data:
            np.testing.assert_array_equal(data[channel["array_key"]], ids)
            np.testing.assert_array_equal(
                data[camera["channels"]["distance_to_image_plane"]["array_key"]], depth
            )
        assert file_sha(tmp_path / channel["path"]) == channel["sha256"]
        assert camera["objects"]["cube"]["visible_pixel_count"] == 6
        assert camera["objects"]["cube"]["bbox_xyxy"] == [2, 1, 5, 3]
        assert camera["objects"]["hidden"]["visible_pixel_count"] == 0
        assert camera["objects"]["cube"]["readability"] == "not_assessed"
        buffer = io.BytesIO()
        Image.fromarray(obs["cam_high"] if name == "cam_head" else obs[name]).save(
            buffer, format="PNG"
        )
        assert camera["rgb_png_sha256"] == hashlib.sha256(buffer.getvalue()).hexdigest()
    assert read_json(tmp_path / "private/initial_visual_evidence.json") == result
    for name, camera in result["cameras"].items():
        path = tmp_path / camera["rgb_public_path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(obs["cam_high"] if name == "cam_head" else obs[name]).save(path)
    from agentbench.storage import write_new

    write_new(
        tmp_path / "private/runtime_initial_capture.json",
        {"public": {"measurements": measurements}},
    )
    receipt = verify_initial_visual_evidence(tmp_path, "physical-episode")
    assert receipt["cameras_with_bound_pixels"] == sorted(CAMERAS)
    assert receipt["numeric_channels"] == 6 and receipt["readability_verified"] is False
    # Real initial_payload binds the PNG digest in public calibration after
    # measurement; this exporter field must not invalidate the physical fields.
    for name, camera in result["cameras"].items():
        measurements["cameras"][name]["image_sha256"] = camera["rgb_png_sha256"]
    import json

    (tmp_path / "private/runtime_initial_capture.json").write_text(
        json.dumps({"public": {"measurements": measurements}})
    )
    assert verify_initial_visual_evidence(tmp_path)["numeric_channels"] == 6
    with pytest.raises(ValueError, match="identity"):
        verify_initial_visual_evidence(tmp_path, "other-episode")
    with pytest.raises(FileExistsError):
        capture.save(tmp_path, "physical-episode", obs, measurements)


def test_projection_is_never_substituted_for_missing_id_to_prim_mapping(tmp_path):
    capture, env, obs, measurements, *_ = boundary(
        tmp_path, info={"semanticClass": "cube"}
    )
    with capture:
        env.get_obs()
    result = capture.save(tmp_path, "physical-episode", obs, measurements)
    for camera in result["cameras"].values():
        assert camera["objects"]["cube"] == {
            "status": "unavailable",
            "reason": "renderer_id_to_prim_map_missing",
        }


@pytest.mark.parametrize(
    "corrupt, reason",
    [
        ("pixel_count", "pixel_statistics"),
        ("calibration", "calibration_binding"),
        ("channel_scope", "channel_contract"),
        ("stale_render", "current_render_receipt"),
        ("path_traversal", "file_binding"),
        ("symlink", "file_binding"),
    ],
)
def test_readback_rejects_changed_pixel_geometry_clock_and_file_bindings(
    tmp_path, corrupt, reason
):
    from agentbench.storage import write_new

    capture, env, obs, measurements, *_ = boundary(tmp_path)
    with capture:
        env.get_obs()
    value = capture.save(tmp_path, "physical-episode", obs, measurements)
    for name, camera in value["cameras"].items():
        image = tmp_path / camera["rgb_public_path"]
        image.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(obs["cam_high"] if name == "cam_head" else obs[name]).save(
            image
        )
    write_new(
        tmp_path / "private/runtime_initial_capture.json",
        {"public": {"measurements": measurements}},
    )
    camera = value["cameras"]["cam_head"]
    if corrupt == "pixel_count":
        camera["objects"]["cube"]["visible_pixel_count"] += 1
    elif corrupt == "calibration":
        camera["calibration"] = {}
    elif corrupt == "channel_scope":
        del camera["channels"]["distance_to_image_plane"]
    elif corrupt == "stale_render":
        camera["synchronization"]["render_after"]["dispatcher_time"] = 1.0
        camera["synchronization"]["render_after_read"]["dispatcher_time"] = 1.0
    elif corrupt == "path_traversal":
        value["observation"]["path"] = "sim/../" + value["observation"]["path"]
    elif corrupt == "symlink":
        observation = tmp_path / value["observation"]["path"]
        moved = observation.with_name("original.npz")
        observation.rename(moved)
        observation.symlink_to(moved.name)
    path = tmp_path / "private/initial_visual_evidence.json"
    import json

    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match=reason):
        verify_initial_visual_evidence(tmp_path, "physical-episode")


def test_masks_with_unconfirmed_current_render_do_not_claim_object_visibility(tmp_path):
    capture, env, obs, measurements, *_ = boundary(tmp_path, stamp_changes=False)
    with capture:
        env.get_obs()
    result = capture.save(tmp_path, "physical-episode", obs, measurements)
    assert result["capabilities"]["pixel_masks"] == "unavailable"
    for camera in result["cameras"].values():
        assert (
            camera["channels"]["instance_id_segmentation_fast"]["status"] == "captured"
        )
        assert camera["objects"]["cube"]["status"] == "unavailable"


def test_physics_step_inside_original_observation_is_explicitly_unverified(tmp_path):
    capture, env, obs, measurements, *_ = boundary(tmp_path)
    with capture:
        env.get_obs()
        env.sim.sim.current_time_step_index += 1
    result = capture.save(tmp_path, "physical-episode", obs, measurements)
    assert result["capabilities"]["pixel_masks"] == "unavailable"


def test_private_annotators_detach_when_original_observation_raises(tmp_path):
    capture, env, _, _, annotators, *_ = boundary(tmp_path)
    with pytest.raises(RuntimeError, match="original failure"):
        with capture:
            raise RuntimeError("original failure")
    assert all(
        item.calls == 0 and item.attached == item.detached for item in annotators
    )


def test_unknown_camera_api_produces_explicit_unavailable_not_import_or_extra_render(
    tmp_path,
):
    _, _, obs, measurements, *_ = boundary(tmp_path)
    env = SimpleNamespace(
        sim=SimpleNamespace(current_time_step_index=0, current_time=0.0)
    )
    capture = InitialVisualCapture(
        env,
        annotator_factory=lambda _: pytest.fail("absent camera requested SDK"),
        render_state=lambda: {"dispatcher_time": None, "zero_delay_active": False},
        assets=lambda *_, **kwargs: ({}, {}),
    )
    with capture:
        pass
    result = capture.save(tmp_path, "physical-episode", obs, measurements)
    assert result["capabilities"]["pixel_masks"] == "unavailable"
    assert all(
        c["channels"][channel]["status"] == "unavailable"
        for c in result["cameras"].values()
        for channel in CHANNELS
    )
    assert not (tmp_path / "private/initial_visual_evidence.npz").exists()


def test_renderer_prim_binding_uses_path_boundaries_and_combines_multiple_meshes():
    ids = np.array([[2, 3, 4]], np.uint32)
    result = pixel_statistics(
        ids,
        {
            "idToLabels": {
                2: "/World/cube/a",
                3: "/World/cube/b",
                4: "/World/cube_extra/a",
            }
        },
        {"cube": "/World/cube"},
    )
    assert result["cube"]["visible_pixel_count"] == 2
    assert result["cube"]["instance_ids"] == [2, 3]


def test_actual_usdz_metadata_and_embedded_material_texture_bytes_are_bound(tmp_path):
    asset = tmp_path / "asset"
    asset.mkdir()
    package = asset / "object.usdz"
    with zipfile.ZipFile(package, "w") as archive:
        archive.writestr("main.usda", "#usda 1.0\n")
        archive.writestr("materials/original.mdl", "actual native material")
        archive.writestr("textures/color.png", b"native texture bytes")
    metadata = asset / "metadata.json"
    metadata.write_text('{"geometry":{"vertices":7}}')
    obj = SimpleNamespace(
        instance_config={
            "label": "object",
            "visual": {"visible": True, "scale": [1, 1, 1]},
        },
        usd_prim_path="/World/object",
        usd_path=str(package),
    )
    env = SimpleNamespace(
        scene_manager=SimpleNamespace(
            get_objects=lambda **kwargs: {"a": obj, "alias": obj}
        )
    )
    rows, paths = asset_evidence(env, tmp_path)
    assert paths == {"object": "/World/object"}
    row = rows["object"]
    assert row["usd"]["sha256"] == file_sha(package)
    assert row["metadata"]["sha256"] == file_sha(metadata)
    assert file_sha(tmp_path / row["metadata"]["archive_path"]) == file_sha(metadata)
    assert len(row["dependencies"]) == 3
    assert (
        row["dependencies"][2]["sha256"]
        == hashlib.sha256(b"native texture bytes").hexdigest()
    )
    assert row["live_materials"]["status"] == "unavailable"
    assert row["semantics_verified"] is False


def test_original_scene_enumeration_is_reused_for_initial_asset_capture(tmp_path):
    from agentbench.runtime.capture import measured_scene

    calls = []
    obj = SimpleNamespace(
        instance_config={"label": "cube", "visual": {}}, usd_prim_path="/World/cube"
    )

    def objects(**kwargs):
        calls.append(kwargs)
        return {"cube": obj}

    env = SimpleNamespace(scene_manager=SimpleNamespace(get_objects=objects))
    instances = {}
    measured_scene(env, {}, instances_out=instances)
    assert len(calls) == 1
    rows, paths = asset_evidence(env, tmp_path, instances=instances)
    assert len(calls) == 1 and paths == {"cube": "/World/cube"}
    assert rows["cube"]["usd"]["status"] == "unavailable"


def instruction_fixture(tmp_path, task="press_by_number", entry=None):
    import json
    from agentbench.storage import write_new

    source = tmp_path / f"private/native_source_archive/{task}.py"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text("# Actual native task source\n")
    source_name = f"task/RoboDojo/tasks/{task}.py"
    digest = file_sha(source)
    write_new(
        tmp_path / "private/native_sources.json",
        dict(
            source_archive={
                source_name: dict(path=str(source.relative_to(tmp_path)), sha256=digest)
            },
            python_source_sha256={source_name: digest},
        ),
    )
    spec = dict(
        entry
        or dict(
            rule="fixed",
            native="Native original public task instruction.",
            text="Left presses, confirm, right presses, confirm, release, reset.",
        ),
        source_sha256=digest,
    )
    registry = tmp_path / "registry.json"
    registry.write_text(
        json.dumps(
            dict(
                schema="agentbench.task-instructions.v2",
                version="test-table",
                tasks={task: spec},
            ),
            ensure_ascii=False,
        )
    )
    calls, raw = [], dict(instruction=spec["native"], pixels="untouched")

    class Env:
        def get_obs(self):
            calls.append(1)
            return raw

    return Env(), raw, calls, registry, spec, source


def test_normalization_preserves_original_getter_and_packet_and_binds_both_inputs(
    tmp_path,
):
    from agentbench.runtime.capture import ScopedInstructionNormalization

    env, raw, calls, registry, spec, _ = instruction_fixture(tmp_path)
    for step in (0, 1):
        with ScopedInstructionNormalization(
            env,
            tmp_path,
            "press_by_number",
            "actual-episode",
            step,
            layout={},
            registry_path=registry,
        ):
            observation = env.get_obs()
            assert observation["instruction"] == spec["text"]
            assert observation["pixels"] is raw["pixels"]
        assert "get_obs" not in vars(env)
    assert len(calls) == 2
    assert raw["instruction"] == spec["native"]
    receipt = read_json(tmp_path / "private/instruction_normalization.json")
    assert receipt["schema"] == "agentbench.instruction-normalization.v2"
    assert receipt["episode_id"] == "actual-episode"
    assert receipt["original_instruction"] == raw["instruction"]
    assert (
        receipt["model_instruction_sha256"]
        == hashlib.sha256(observation["instruction"].encode()).hexdigest()
    )
    assert receipt["changed"] is True
    assert receipt["native_reward_or_physics_modified"] is False


def test_ordered_task_instruction_is_built_from_the_layout(tmp_path):
    import json
    from agentbench.runtime.capture import ScopedInstructionNormalization

    real = json.loads(
        (
            Path(__file__).resolve().parents[1]
            / "src/agentbench/data/task_instructions.v2.json"
        ).read_text()
    )["tasks"]["pack_objects_into_box"]
    env, raw, _, registry, spec, _ = instruction_fixture(
        tmp_path, "pack_objects_into_box", real
    )
    layout = dict(
        Rigid={
            name: [dict(label=name, category=name, category_idx=0)]
            for name in ("box", "car", "electric_toothbrush", "hammer", "shoe")
        }
    )
    with ScopedInstructionNormalization(
        env,
        tmp_path,
        "pack_objects_into_box",
        "actual-episode",
        0,
        layout=layout,
        registry_path=registry,
    ):
        observation = env.get_obs()
    assert observation["instruction"].startswith(
        "Place the shoe, hammer, toy car, and electric toothbrush into the box"
    )
    receipt = read_json(tmp_path / "private/instruction_normalization.json")
    assert receipt["parameters"]["registered_order"] == [
        "shoe",
        "hammer",
        "car",
        "electric_toothbrush",
    ]
    del layout["Rigid"]["shoe"]
    with pytest.raises(ValueError, match="instruction_normalization_ordered_object"):
        with ScopedInstructionNormalization(
            env,
            tmp_path,
            "pack_objects_into_box",
            "actual-episode",
            0,
            layout=layout,
            registry_path=registry,
        ):
            env.get_obs()


def test_tasks_outside_the_table_pass_through(tmp_path):
    from agentbench.runtime.capture import ScopedInstructionNormalization

    env, raw, calls, registry, _, _ = instruction_fixture(tmp_path)
    with ScopedInstructionNormalization(
        env, tmp_path, "make_toast", "actual-episode", 0, registry_path=registry
    ):
        assert env.get_obs() is raw
    assert not (tmp_path / "private/instruction_normalization.json").exists()


@pytest.mark.parametrize("mutation", ["source", "instruction", "receipt"])
def test_normalization_fails_closed_on_source_text_or_cross_episode_drift(
    tmp_path, mutation
):
    from agentbench.runtime.capture import ScopedInstructionNormalization

    env, raw, calls, registry, _, source = instruction_fixture(tmp_path)
    if mutation == "source":
        source.write_text("# changed native source\n")
    elif mutation == "instruction":
        raw["instruction"] = "Changed native text"
    else:
        with ScopedInstructionNormalization(
            env,
            tmp_path,
            "press_by_number",
            "other-episode",
            0,
            layout={},
            registry_path=registry,
        ):
            env.get_obs()
    with pytest.raises(ValueError, match="instruction_normalization"):
        with ScopedInstructionNormalization(
            env,
            tmp_path,
            "press_by_number",
            "actual-episode",
            0,
            layout={},
            registry_path=registry,
        ):
            env.get_obs()
    assert "get_obs" not in vars(env)
    assert len(calls) == (
        0 if mutation == "source" else 2 if mutation == "receipt" else 1
    )
