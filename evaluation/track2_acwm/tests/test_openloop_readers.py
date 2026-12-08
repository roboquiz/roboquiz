import json
import numpy as np
import pytest
from acwm_eval.openloop_readers import (
    checked_asset, file_sha256, jepa_future_indices, rgb_uint8, _remove_prefixes,
)


def test_native_jepa_never_injects_condition_or_repeated_future():
    for frames, expected_count in [(13, 12), (25, 16), (37, 16)]:
        indices = jepa_future_indices(frames)
        assert len(indices) == expected_count
        assert indices[0] == 1 and indices[-1] == frames - 1
        assert np.all(np.diff(indices) > 0)
    assert np.array_equal(jepa_future_indices(13), np.arange(1, 13))


def test_jepa_rejects_temporal_shape_instead_of_padding():
    for frames in [0, 1, 2, 4]:
        with pytest.raises(ValueError):
            jepa_future_indices(frames)
    with pytest.raises(ValueError):
        jepa_future_indices(13, max_frames=20)


def test_asset_tampering_rejected_even_if_same_length(tmp_path):
    path = tmp_path / "weights.bin"
    path.write_bytes(b"original")
    manifest = {"cache_root": str(tmp_path), "assets": {
        "x": {"path": path.name, "bytes": 8, "sha256": file_sha256(path)}}}
    assert checked_asset(manifest, "x") == path
    path.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="identity mismatch"):
        checked_asset(manifest, "x")
    path.unlink()
    with pytest.raises(FileNotFoundError):
        checked_asset(manifest, "x")


def test_decode_contract_refuses_float_and_empty_fallback():
    video = np.zeros((13, 32, 32, 3), dtype=np.uint8)
    assert rgb_uint8(video) is video  # Genuine static black frames remain legal.
    with pytest.raises(ValueError):
        rgb_uint8(video.astype(np.float32))
    with pytest.raises(ValueError):
        rgb_uint8(video[:0])


def test_checkpoint_prefix_collision_is_not_silently_overwritten():
    with pytest.raises(ValueError, match="collision"):
        _remove_prefixes({"module.x": 1, "x": 2}, ("module.",))
    assert _remove_prefixes({"module.backbone.x": 1},
                            ("module.", "backbone.")) == {"x": 1}
