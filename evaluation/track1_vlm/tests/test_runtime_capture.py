"""Exercise the actual host session hook with a deterministic native boundary."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from agentbench.process_evidence import (
    verify_initial_process_capture,
    verify_process_evidence,
)
from agentbench.runtime.capture import session_class
from agentbench.storage import read_json, write_new
from test_process_capture import Reward


def test_host_hook_records_initial_and_post_action_without_extra_observation(tmp_path):
    class Env:
        def __init__(self):
            self.calls = 0
            self.take_action_cnt = [0]
            self.reward_manager = Reward()
            self.scene_manager = SimpleNamespace(
                get_objects=lambda **kwargs: {},
                layout_manager=SimpleNamespace(),
            )
            self.sim = SimpleNamespace(current_time=0.0, current_time_step_index=0)
            self.camera_manager = SimpleNamespace(
                camera_names=[["cam_high", "cam_left_wrist", "cam_right_wrist"]],
                get_camera_extrinsics=lambda *args: np.eye(4),
                get_camera_intrinsics=lambda *args: np.array(
                    [[20, 0, 3], [0, 20, 2], [0, 0, 1]]
                ),
            )

        def get_obs(self):
            self.calls += 1
            return dict(
                **{
                    name: np.full((4, 6, 3), self.take_action_cnt[0], np.uint8)
                    for name in ("cam_high", "cam_left_wrist", "cam_right_wrist")
                },
                states=np.zeros(14),
                eef_positions=np.zeros((2, 3)),
                eef_quaternions_wxyz=np.array([[1, 0, 0, 0]] * 2),
                instruction="Move the object.",
                vision={"cam_high": {"depth": np.ones((4, 6), np.float32)}},
            )

    class Base:
        def __init__(self, env, output, task, evaluation_identity):
            self.env = env
            self.output = Path(output)
            self.metadata = {"control_dt": 0.04}
            self.success = False

        def _observe(self, record=False):
            self.obs = {
                key: value
                for key, value in self.env.get_obs().items()
                if key != "vision"
            }
            if record:
                folder = self.output / self.episode_id / "observations"
                folder.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(folder / f"{self.step_id:06d}.npz", **self.obs)
            return self.obs

        def reset(self, seed, source, policy_version):
            self.episode_id, self.step_id = "actual-hook-fixture", 0
            self._observe(record=True)
            write_new(
                self.output / "reset.json",
                dict(episode_id=self.episode_id, step_id=0, metadata=self.metadata),
            )
            return {"episode_id": self.episode_id, "step_id": 0}

    env = Env()
    session = session_class(Base)(
        env,
        tmp_path / "sim",
        "fixture_task",
        episode_root=tmp_path,
        layout={},
        case={
            "layout_id": 1,
            "layout_sha256": "layout",
            "source_episode_id": "source",
            "manifest_sha256": "manifest",
            "scene_seed": 1,
        },
    )
    session.reset(1, "gpt_eef", "v1")
    assert env.calls == 1
    assert env.reward_manager.calls == 0
    assert verify_initial_process_capture(tmp_path, session.episode_id)["verified"]
    assert (
        read_json(tmp_path / "private/runtime_initial_capture.json")["episode_id"]
        == session.episode_id
    )
    env.take_action_cnt[0] = session.step_id = 1
    env.sim.current_time = 0.04
    env.sim.current_time_step_index = 1
    env.reward_manager.check_once(("is_moved", {"update": True}), 0)
    session._observe(record=True)
    # Match native ordering: acknowledged action is persisted after _observe.
    write_new(
        tmp_path / f"sim/{session.episode_id}/action_000000.json",
        dict(
            valid=True,
            step_id=1,
            executed_action=[0.0] * 14,
            obs={"states": [0.0] * 14},
        ),
    )
    write_new(
        tmp_path / "sim/summary.json",
        dict(episode_id=session.episode_id, step_id=1, video_frames=2, control_dt=0.04),
    )
    write_new(tmp_path / "sim/evaluation_outcome.json", dict(native_control_steps=1))
    assert verify_process_evidence(tmp_path)["verified"]
    assert env.calls == 2 and env.reward_manager.calls == env.reward_manager.checks == 1
    frame = read_json(tmp_path / "private/process_trace/step-000001.json")
    assert frame["extra_sensors"][0]["channel"] == "depth"
    assert frame["events"][0]["native_control_step"] == 1

    def fail_record(*args, **kwargs):
        raise ValueError("private simulator details")

    session.agentbench_recorder.record = fail_record
    env.take_action_cnt[0] = session.step_id = 2
    with pytest.raises(ValueError, match="private simulator details"):
        session._observe(record=True)
    fault = read_json(tmp_path / "private/process_capture_fault.json")
    assert fault["category"] == "process_capture_incomplete"
    assert fault["phase"] == "observation"
    assert "private simulator details" not in str(fault)
    assert env.calls == 3
