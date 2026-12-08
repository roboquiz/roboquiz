from types import SimpleNamespace

import numpy as np
import pytest

from agentbench.runtime.capture_raw import RawObservationTap
from agentbench.storage import file_sha


def test_native_observation_called_once_and_restored_with_sensor_values(tmp_path):
    class Env:
        calls = 0

        def get_obs(self):
            self.calls += 1
            return raw

    raw = dict(
        vision={
            "wrist": {
                "color": np.zeros((2, 3, 3), dtype=np.uint8),
                "depth": np.array([[1.0, np.inf, 0.0]], dtype=np.float32),
                "instance_segmentation": {
                    "data": np.array([[1, 2, 2]], dtype=np.uint32),
                    "info": {"idToLabels": {1: "block", 2: "table"}},
                },
                "unrelated": SimpleNamespace(secret="do not inspect"),
            }
        }
    )
    env = Env()
    original = env.get_obs
    with RawObservationTap(env) as tap:
        assert env.get_obs() is raw
    assert env.get_obs == original and "get_obs" not in env.__dict__
    assert env.calls == 1
    refs = tap.save(tmp_path, "physical", 2)
    assert {r["channel"] for r in refs} == {"depth", "instance_segmentation"}
    for ref in refs:
        assert file_sha(tmp_path / ref["path"]) == ref["sha256"]
        with np.load(tmp_path / ref["path"], allow_pickle=False) as arrays:
            result = arrays[ref["array_key"]]
            assert list(result.shape) == ref["shape"]
            assert str(result.dtype) == ref["dtype"]
    depth = next(r for r in refs if r["channel"] == "depth")
    assert depth["finite_elements"] == 2 and depth["nonfinite_elements"] == 1
    mask = next(r for r in refs if r["channel"] == "instance_segmentation")
    assert mask["info"] == {"idToLabels": {"1": "block", "2": "table"}}


def test_tap_restores_instance_override_even_when_native_raises():
    def original():
        raise RuntimeError("native failure")

    env = SimpleNamespace(get_obs=original)
    with pytest.raises(RuntimeError, match="native failure"):
        with RawObservationTap(env):
            env.get_obs()
    assert env.get_obs is original


def test_absent_extra_channels_are_not_invented(tmp_path):
    env = SimpleNamespace(get_obs=lambda: {"vision": {"camera": {"color": 1}}})
    with RawObservationTap(env) as tap:
        env.get_obs()
    assert tap.save(tmp_path, "physical", 0) == []
    assert not (tmp_path / "private/sensor_trace").exists()


def test_two_observation_calls_are_rejected_without_repeating_them():
    calls = []

    def original():
        calls.append(1)
        return {"vision": {}}

    env = SimpleNamespace(get_obs=original)
    with pytest.raises(ValueError, match="exactly one"):
        with RawObservationTap(env):
            env.get_obs()
            env.get_obs()
    assert len(calls) == 2 and env.get_obs is original


def test_object_arrays_are_never_pickled(tmp_path):
    env = SimpleNamespace(
        get_obs=lambda: {"vision": {"camera": {"depth": np.array([object()])}}}
    )
    with pytest.raises(ValueError, match="numeric"):
        with RawObservationTap(env):
            env.get_obs()
    assert not list(tmp_path.rglob("*.npz"))
