"""RoboDojo's registry has joint widths; EE payloads carry xyz+wxyz."""

import contextlib
import json
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from XPolicyLab.policy.OpenDM.benchmark2027_model import EE20Model
from XPolicyLab.policy.OpenDM.benchmark2027_data import EE20Normalizer, ee20_to_robodojo
from XPolicyLab.utils.process_data import get_robot_action_dim_info


def test_ee_adapter_keeps_quaternion_pose_width_and_rgb(monkeypatch, tmp_path):
    info = get_robot_action_dim_info("arx_x5")
    assert info["arm_dim"] == [6, 6]  # Registry width is not pose width.
    state = np.zeros(20, np.float32)
    state[[3, 7, 13, 17]] = 1
    state[[9, 19]] = [0.25, 0.75]
    state[[0, 10]] = [0.2, -0.2]
    packed = ee20_to_robodojo(state[None, None])[0, 0]
    red = np.zeros((480, 640, 3), np.uint8)
    red[..., 0] = 255

    class StubModel:
        def inference_action(self, **batch):
            assert batch["action_mask"].shape == (1, 50, 32)
            assert batch["action_mask"][..., :20].all()
            assert not batch["action_mask"][..., 20:].any()
            out = torch.zeros(1, 50, 32)
            out[..., 3] = out[..., 7] = out[..., 13] = out[..., 17] = 1
            return out

    stats = tmp_path / "stats.json"
    stats.write_text(json.dumps({
        key: {"q01": [-1.] * 20, "q99": [1.] * 20}
        for key in ("observation.state", "action")
    }), encoding="utf-8")

    class Bridge:
        def __init__(self):
            self.normalizer = EE20Normalizer(stats)

        def observation(self, images, observed_state, instruction):
            assert all(np.array_equal(image, red) for image in images)
            np.testing.assert_allclose(observed_state, state, atol=1e-6)
            assert instruction == "Move the object."
            return {}

    # This checks the adapter boundary on CPU; the real model is separately GPU-qualified.
    monkeypatch.setattr(torch.Tensor, "cuda", lambda value, *args, **kwargs: value)
    original_zeros = torch.zeros
    monkeypatch.setattr(torch, "zeros", lambda *args, **kwargs: original_zeros(*args, **{**kwargs, "device": "cpu"}))
    monkeypatch.setattr(torch, "autocast", lambda *args, **kwargs: contextlib.nullcontext())
    model = object.__new__(EE20Model)
    model.model = StubModel()
    model.bridge = Bridge()
    model.robot_action_dim_info = info
    model.model_cfg = {}
    model.action_steps = 10
    model.diffusion_noise_seed = 123
    model.reset()
    obs = dict(
        state=dict(
            left_ee_pose=packed[:7],
            left_ee_joint_state=packed[7:8],
            right_ee_pose=packed[8:15],
            right_ee_joint_state=packed[15:16],
        ),
        vision={camera: dict(color=red) for camera in ["cam_head", "cam_left_wrist", "cam_right_wrist"]},
        instruction="Move the object.",
        env_idx=3,
    )
    model.update_obs(obs)
    actions = model.get_action()
    assert len(actions) == 10
    combined = np.asarray(
        [
            np.concatenate(
                [a[key] for key in ["left_ee_pose", "left_ee_joint_state", "right_ee_pose", "right_ee_joint_state"]]
            )
            for a in actions
        ]
    )
    assert combined.shape == (10, 16) and np.isfinite(combined).all()
    np.testing.assert_allclose(np.linalg.norm(combined[:, 3:7], axis=-1), 1, atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(combined[:, 11:15], axis=-1), 1, atol=1e-6)
    model.update_obs_batch([obs, {**obs, "env_idx": 7}])
    outputs = model.get_action_batch([7, 3])
    assert len(outputs) == 2 and all(len(output) == 10 for output in outputs)
    model.reset()
    assert not model._observations and not model._latest
