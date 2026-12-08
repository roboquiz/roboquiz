import math
import pytest
from agentbench.geometry import actual_centers, center, verify_asset_files


ASSET = dict(
    kind="Rigid",
    category="tile",
    category_idx=0,
    status="verified_composed_mesh_bounds",
    local_bbox_min=[0, -0.1, -0.1],
    local_bbox_max=[0.2, 0.1, 0.1],
)


def test_center_uses_scale_rotation_and_actual_pose():
    q = [math.sqrt(0.5), 0, 0, math.sqrt(0.5)]
    assert center(ASSET, [2, 1, 1], [1, 2, 3, *q]) == pytest.approx([1, 2.2, 3])


def test_missing_actual_rigid_pose_cannot_use_layout_default():
    layout = {
        "Rigid": {
            "tile": [
                dict(
                    label="tile",
                    category="tile",
                    category_idx=0,
                    scale=[1, 1, 1],
                    default_pos=[0, 0, 0],
                    default_ori=[1, 0, 0, 0],
                )
            ]
        }
    }
    with pytest.raises(ValueError, match="Actual rigid-body pose missing"):
        actual_centers(layout, {}, [ASSET])


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), True])
def test_invalid_coordinates_fail_closed(bad):
    with pytest.raises(ValueError):
        center(ASSET, [1, 1, 1], [bad, 0, 0, 1, 0, 0, 0])


def test_changed_runtime_asset_cannot_use_frozen_center(tmp_path):
    from agentbench.storage import file_sha

    folder = tmp_path / "Assets/Object/RoboDojo/Rigid/tile/00000"
    folder.mkdir(parents=True)
    usd = folder / "object.usdz"
    usd.write_bytes(b"original")
    meta = folder / "metadata.json"
    meta.write_text("{}")
    asset = dict(
        ASSET,
        asset_path=str(usd),
        asset_sha256=file_sha(usd),
        metadata_sha256=file_sha(meta),
    )
    layout = {"Rigid": {"tile": [dict(label="tile", category="tile", category_idx=0)]}}
    assert len(verify_asset_files(layout, [asset], tmp_path)) == 1
    usd.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Native asset differs"):
        verify_asset_files(layout, [asset], tmp_path)
