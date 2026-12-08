import json
import numpy as np
import pyarrow as pa
import pytest
import torch

from benchmark2027_data import EE20Normalizer, action_chunk, rot6d_to_matrix, ee20_to_robodojo
from opendm.model.dm05.dm05_arch import masked_flow_inputs, masked_flow_loss


def test_recovered_ee_validity_is_not_replaced_by_original_recorder_flags():
    raw = np.arange(60, dtype=np.float32).reshape(3, 20)
    raw[1] = np.nan
    table = pa.table(
        {
            "action": raw.tolist(),
            "supervision.ee_valid": [True, False, True],
            "source.terminal_padding": [False, False, True],
            "source.action_valid": [False] * 3,
            "source.native_action_valid": [False] * 3,
            "source.action_mask": [0] * 3,
        }
    )
    value, mask = action_chunk(table, 0, horizon=5, valid_columns=("supervision.ee_valid",))
    np.testing.assert_array_equal(value[0], raw[0])
    assert mask[0].all() and not mask[1:].any()
    assert np.isfinite(value).all() and (value[1:] == 0).all()


def test_masked_nan_targets_never_change_diffusion_or_parameter_gradient():
    torch.manual_seed(0)
    action = torch.randn(3, 50, 32)
    mask = torch.rand_like(action) > 0.5
    mask[..., 20:] = False
    mask[-1] = False
    noise = torch.randn_like(action)
    time = torch.tensor([0.1, 0.4, 0.9])
    poisoned = torch.where(mask, action, torch.full_like(action, float("nan")))
    x, u, m = masked_flow_inputs(action, mask, noise, time)
    y, v, _ = masked_flow_inputs(poisoned, mask, noise, time)
    assert torch.equal(x, y) and torch.equal(u, v)
    assert (x[~m] == 0).all() and (u[~m] == 0).all()
    prediction = torch.randn_like(action, requires_grad=True)
    loss = masked_flow_loss(prediction, u, m)
    loss.backward()
    assert torch.isfinite(loss) and (prediction.grad[~m] == 0).all()
    assert masked_flow_loss(prediction.detach(), u, torch.zeros_like(m)) == 0


def test_normalization_keeps_rotations_and_is_invertible(tmp_path):
    stats = {key: {"q01": [-5.0] * 20, "q99": [7.0] * 20} for key in ["action", "observation.state"]}
    path = tmp_path / "stats.json"
    path.write_text(json.dumps(stats))
    normalizer = EE20Normalizer(path)
    value = np.random.default_rng(1).normal(size=(8, 20)).astype(np.float32)
    result = normalizer.normalize(value, "action")
    rotation = np.r_[3:9, 13:19]
    np.testing.assert_array_equal(result[:, rotation], value[:, rotation])
    np.testing.assert_allclose(normalizer.denormalize(result), value, atol=1e-6)


def test_column_major_gram_schmidt_and_wxyz():
    # Rz(90deg): first column [0,1,0], second [-1,0,0].
    rotation = np.array([0, 1, 0, -1, 0, 0], dtype=np.float32)
    np.testing.assert_allclose(rot6d_to_matrix(rotation), [[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    physical = np.zeros((2, 20), dtype=np.float32)
    physical[:, 3:9] = physical[:, 13:19] = rotation
    output = ee20_to_robodojo(physical)
    expected = np.broadcast_to([np.sqrt(0.5), 0, 0, np.sqrt(0.5)], (2, 4))
    np.testing.assert_allclose(output[:, 3:7], expected, atol=1e-6)
    np.testing.assert_allclose(output[:, 11:15], expected, atol=1e-6)
    with pytest.raises(ValueError):
        rot6d_to_matrix(np.zeros(6))


def test_production_recipe_preserves_confirmed_dm05_settings(monkeypatch):
    monkeypatch.setenv("DM05_CHECKPOINT_MODE", "model_only")
    for key in ("DM05_TRAIN_WORLD_SIZE","DM05_GLOBAL_BATCH","DM05_MICROBATCH"):
        monkeypatch.delenv(key,raising=False)
    from benchmark2027_train import recipe

    r = recipe()
    assert r["max_steps"] == 60000 and r["effective_batch"] == 256 and r["seed"] == 0
    assert r["peak_lr"] == 2.5e-5 and r["warmup_steps"] == 1000 and r["decay_end"] == 30000
    assert r["physical_action_dim"] == 20 and r["internal_action_dim"] == 32
    assert r["full_finetuning"] and not r["freeze_vlm_embedding"]
    assert r["save_steps"] == 5000 and r["model_only_inference_checkpoint"] and not r["optimizer_resume_supported"]
    assert not r["mem"] and not r["rtc"] and not r["ema"] and not r["continuity_loss"]


def test_bf16_masked_loss_retains_native_fp32_mse_precision():
    import torch.nn.functional as F
    from opendm.model.dm05.dm05_arch import masked_flow_loss

    prediction = torch.tensor([[[1.0, 1.0, 2.0, 4.0]]], dtype=torch.bfloat16, requires_grad=True)
    target = torch.tensor([[[0.001953125, 0.00390625, 0.00390625, 0.0078125]]], dtype=torch.bfloat16)
    mask = torch.ones_like(prediction, dtype=torch.bool)
    expected = F.mse_loss(prediction.float(), target.float())
    result = masked_flow_loss(prediction, target, mask)
    assert result.dtype == torch.float32 and torch.equal(result, expected)
    old_precision = (prediction - target).float().square().mean()
    assert not torch.equal(old_precision, expected)
    mask[..., -1] = False
    poisoned = torch.where(mask, target, torch.full_like(target, float("nan")))
    result = masked_flow_loss(prediction, poisoned, mask)
    result.backward()
    assert torch.isfinite(result) and prediction.grad[..., -1] == 0


def test_mix24_masks_terminal_dimensions_and_boundary_before_diffusion():
    raw = np.ones((3, 20), dtype=np.float32)
    raw[1] = np.nan
    dim = np.ones((3, 20), dtype=bool)
    dim[0, 9] = False
    raw[0, 9] = np.nan
    table = pa.table({"action": raw.tolist(), "action_valid": [True, False, True],
                      "source.terminal_padding": [False, False, True], "action.mask": dim.tolist()})
    value, mask = action_chunk(table, 0, 5, valid_columns=("action_valid",))
    assert mask[0].sum() == 19 and not mask[1:].any()
    assert np.isfinite(value).all() and value[0, 9] == 0
    assert (value[1:] == 0).all()
