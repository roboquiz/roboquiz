from types import SimpleNamespace

import numpy as np
import pytest

from agentbench.runtime.native_compat import install_garment_pose_compatibility


def setup(tmp_path, result, pose=([1, 2, 3], [1, 0, 0, 0])):
    calls = dict(sample=0, pose=0)

    class Garment:
        def sample_mesh_vertices(self):
            calls["sample"] += 1
            return result

        def get_world_pose(self):
            calls["pose"] += 1
            return pose

    receipt = install_garment_pose_compatibility(
        Garment, {"Garment": {"clothes": [{"label": "shirt"}]}}, tmp_path
    )
    return Garment(), calls, receipt


def test_gpu_missing_pose_uses_real_sdk_pose_and_preserves_vertices(tmp_path):
    world = np.array([[0.1, 0.2, 0.3]])
    local = world.copy()
    obj, calls, receipt = setup(tmp_path, (world, local, None, None))
    result = obj.sample_mesh_vertices()
    assert result[0] is world and result[1] is local
    assert result[2:] == ([1, 2, 3], [1, 0, 0, 0])
    assert calls == {"sample": 1, "pose": 1}
    assert receipt["repairs"][0]["predicate_formula_modified"] is False
    assert (tmp_path / "private/native_sdk_repairs.json").is_file()


def test_complete_native_pose_is_returned_without_an_extra_read(tmp_path):
    native = ([], [], [4, 5, 6], [0, 0, 0, 1])
    obj, calls, _ = setup(tmp_path, native)
    assert obj.sample_mesh_vertices() is native
    assert calls == {"sample": 1, "pose": 0}


def test_new_instances_after_scene_reload_keep_the_class_repair(tmp_path):
    first, calls, _ = setup(tmp_path, ([], [], None, None))
    assert first.sample_mesh_vertices()[3] == [1, 0, 0, 0]
    replacement = type(first)()
    assert replacement.sample_mesh_vertices()[3] == [1, 0, 0, 0]
    assert calls == {"sample": 2, "pose": 2}


def test_repeated_installation_does_not_wrap_the_sampler_twice(tmp_path):
    obj, calls, _ = setup(tmp_path / "first", ([], [], None, None))
    installed = type(obj).sample_mesh_vertices
    install_garment_pose_compatibility(
        type(obj), {"Garment": {"clothes": [{"label": "shirt"}]}}, tmp_path / "second"
    )
    assert type(obj).sample_mesh_vertices is installed
    obj.sample_mesh_vertices()
    assert calls == {"sample": 1, "pose": 1}


def test_only_missing_field_is_filled(tmp_path):
    position = [9, 8, 7]
    obj, _, _ = setup(tmp_path, ([], [], position, None))
    assert obj.sample_mesh_vertices()[2] is position


@pytest.mark.parametrize(
    "pose", [(None, None), ([1, 2, 3], [0, 0, 0, 0]), ([1, 2, 3], [1, np.nan, 0, 0])]
)
def test_invalid_sdk_pose_fails_without_guessing_identity(tmp_path, pose):
    obj, _, _ = setup(tmp_path, ([], [], None, None), pose)
    with pytest.raises(ValueError):
        obj.sample_mesh_vertices()


def test_no_garment_never_inspects_objects(tmp_path):
    existing = tmp_path / "private/native_compatibility.json"
    existing.parent.mkdir()
    existing.write_text('{"preexisting_server_receipt":true}\n')
    before = existing.read_bytes()
    receipt = install_garment_pose_compatibility(SimpleNamespace(), {}, tmp_path)
    assert receipt["repairs"] == []
    assert existing.read_bytes() == before
    assert (tmp_path / "private/native_sdk_repairs.json").is_file()
