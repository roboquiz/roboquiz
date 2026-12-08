import numpy as np
import pytest
from acwm_eval.openloop_b_readers import (
    cotracker_queries, readable_tracks, prepare_dpflow_images, DPFlowReader,
)


def test_track_query_endpoints_preserve_align_corners_geometry():
    q = cotracker_queries([[0, 0], [639, 479]], source_hw=(480, 640), model_hw=(384, 512))
    np.testing.assert_array_equal(q, [[0, 0, 0], [0, 511, 383]])
    for p in ([[640, 479]], [[-1, 0]], [[np.nan, 2]]):
        with pytest.raises(ValueError):
            cotracker_queries(p, source_hw=(480, 640), model_hw=(384, 512))


def test_invalid_tracks_stay_missing_and_raw_coordinates_are_preserved():
    raw = np.array([[[12, 20], [400, 20], [30, 40], [np.nan, 2]]], dtype=np.float32)
    before = raw.copy()
    observed, valid = readable_tracks(raw, [[.91, .99, .9, .99]], height=256, width=320)
    np.testing.assert_array_equal(valid, [[True, False, False, False]])
    assert np.isnan(observed[0, 1:]).all()
    np.testing.assert_array_equal(raw, before)
    assert np.array_equal(observed[0, 0], raw[0, 0])


def test_dpflow_receives_bgr_instead_of_swapped_rgb():
    rgb = np.full((480, 640, 3), (255, 127, 0), dtype=np.uint8)
    bgr = prepare_dpflow_images(rgb, rgb, device="cpu")
    assert tuple(bgr.shape) == (1, 2, 3, 128, 160)
    np.testing.assert_allclose(bgr[0, 0, :, 0, 0].numpy(), [0, 127 / 255, 1], atol=1e-7)
    with pytest.raises(ValueError):
        prepare_dpflow_images(rgb, rgb, device="cpu", width=320)


def test_flow_rejects_wrong_or_missing_timestamps_before_prediction():
    reader = DPFlowReader.__new__(DPFlowReader)
    video = np.zeros((3, 32, 32, 3), dtype=np.uint8)
    for timestamps in ([0, .04, .08], [0, .24], [0, .24, np.nan]):
        with pytest.raises(ValueError):
            reader.sequence(video, timestamps)
