"""Bounded CPU, real-weight CUDA and cross-node NCCL qualifications; no rollout."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time

POLICY = Path(__file__).resolve().parent
SOURCE = POLICY/'Hy-Embodied-0.5-VLA'
sys.path.insert(0, str(SOURCE))
sys.path.insert(0, str(POLICY))


def config(output):
    from hydra import compose, initialize_config_dir
    from benchmark2027_train import native_overrides
    with initialize_config_dir(config_dir=str(SOURCE/'hy_vla/config'), version_base=None):
        cfg = compose(config_name='base', overrides=native_overrides(output, True)+['dataset.image_aug=false'])
    return cfg


def cpu(out):
    import numpy as np
    import torch
    from hy_vla.data.benchmark2027_ee20 import EE20Dataset, sanitize_flow, masked_flow_mean, ee20_to_robodojo
    cfg = config(out/'native')
    ds = EE20Dataset(cfg)
    checks = []
    # Two bounded windows: history-start clamp and terminal/episode boundary.
    end = int(ds.reader.meta.episodes[0]['dataset_to_index'])-1
    for idx in (0, end):
        row = ds[idx]
        assert row['action'].shape == (25, 32) and row['action_mask'].dtype == torch.bool
        assert not row['action_mask'][:, 20:].any()
        assert not row['action'][~row['action_mask']].any()
        assert row['observation.images.top_head'].shape[:2] == (6, 3)
        if idx == 0:
            assert not row['observation.images.top_head'][:-1].any(), 'Native unavailable history must be zero RGB'
        assert isinstance(row['task'], str) and row['task'].strip() and row['task'] != '0'
        checks.append(dict(index=idx, valid_cells=int(row['action_mask'].sum()), task=row['task'],
                           images=list(row['observation.images.top_head'].shape)))
    x = ds[0]
    m = x['action_mask']
    a, n = x['action'].clone(), torch.randn_like(x['action'])
    poisoned_a, poisoned_n = a.clone(), n.clone()
    poisoned_a[~m] = float('nan'); poisoned_n[~m] = float('inf')
    a1, n1 = sanitize_flow(a, n, m)
    a2, n2 = sanitize_flow(poisoned_a, poisoned_n, m)
    assert torch.equal(a1, a2) and torch.equal(n1, n2)
    loss = ((a1-n1)**2).requires_grad_()
    l = masked_flow_mean(loss, m)
    l.backward()
    assert not loss.grad[~m].any()
    zero = masked_flow_mean(loss, torch.zeros_like(m))
    assert float(zero) == 0
    valid = m[:, :20].all(1).numpy()
    reference = x.get('ee20.reference_state')
    reference = reference.numpy() if reference is not None else None
    physical = ds.processor.physical_action(x['action'].numpy(), reference, valid)
    bridge = ee20_to_robodojo(physical[valid])
    assert bridge.shape[-1] == 16 and np.isfinite(bridge).all()
    # Check round-trip normalization on supervised physical rows.
    raw = ds.reader[0]['action'].numpy()
    np.testing.assert_allclose(physical[valid], raw[valid], atol=2e-7, rtol=1e-6)
    (out/'cpu_result.json').write_text(json.dumps(dict(status='PASS', samples=checks, length=len(ds),
               poison_invariance=True, empty_mask_zero=True, masked_gradient_zero=True,
               normalization_roundtrip=True, quaternion_bridge_shape=list(bridge.shape),
               training_started=False, GPU_qualification=False), indent=2))


def rdma(out):
    import datetime
    import torch
    import torch.distributed as dist
    local = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    dist.init_process_group('nccl', timeout=datetime.timedelta(minutes=5))
    rank, world = dist.get_rank(), dist.get_world_size()
    assert world == 16
    value = torch.tensor([rank+1.], device='cuda')
    dist.all_reduce(value)
    assert value.item() == world*(world+1)/2
    from hy_vla.data.benchmark2027_ee20 import masked_flow_mean
    # Unequal per-rank mask counts: verify distributed denominator and backward.
    v = torch.ones((16,), device='cuda', requires_grad=True)
    mask = torch.arange(16, device='cuda') <= rank
    loss = masked_flow_mean(v, mask)
    loss.backward()
    assert torch.allclose(v.grad[mask], torch.full_like(v.grad[mask], 16/136))
    result = dict(rank=rank, world=world, host=os.uname().nodename, cuda=torch.version.cuda,
                  torch=torch.__version__, device=torch.cuda.get_device_name(local), sum=value.item(),
                  status='PASS', unequal_mask_gradient=True)
    (out/f'rank{rank}.json').write_text(json.dumps(result, indent=2))
    dist.barrier(); dist.destroy_process_group()


def single(out):
    import numpy as np
    import torch
    from safetensors import safe_open
    from hy_vla import HyVLA, HyVLAConfig
    from hy_vla.data.benchmark2027_ee20 import EE20Dataset, ee20_to_robodojo
    from hy_vla.benchmark2027_checkpoint import save_model_only, validate_checkpoint
    assert torch.cuda.is_available() and torch.version.cuda == '12.8'
    cfg = config(out/'native')
    base = str(cfg.model.vla_model_path)
    c = HyVLAConfig.from_pretrained(base)
    c.ee20_absolute = cfg.dataset.get("representation", "absolute_column_major") == "absolute_column_major"
    c.ee20_relative_umi = not c.ee20_absolute
    c.chunk_size = c.n_action_steps = cfg.dataset.action_chunk_size
    c.tokenizer_max_length = int(cfg.dataset.get('tokenizer_max_length', c.tokenizer_max_length))
    c.use_video_encoder = True
    start = time.time()
    model = HyVLA.from_pretrained(base, config=c, strict=True, local_files_only=True)
    # Verify actual initial action projections against original tensors, before any update.
    heads = []
    with safe_open(str(Path(base)/'model.safetensors'), framework='pt', device='cpu') as tensors:
        for name, value in model.named_parameters():
            if any(x in name for x in ('state_proj', 'action_in_proj', 'action_out_proj', 'action_time')):
                expected = tensors.get_tensor(name)
                torch.testing.assert_close(value.detach(), expected.to(value.dtype), atol=0, rtol=0)
                heads.append(name)
    assert heads
    model = model.cuda().to(torch.bfloat16).eval()
    ds = EE20Dataset(cfg)
    sample = ds[0]
    batch = {k: v[None].cuda().to(torch.bfloat16) if torch.is_tensor(v) and v.is_floating_point() and k != 'ee20.reference_state'
                else v[None].cuda() if torch.is_tensor(v) else [v] for k, v in sample.items()}
    # A full native action flow forward and backward, not a shape-only stub.
    torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    model.eval()
    fixed_noise = torch.randn_like(batch['action'])
    fixed_time = torch.full((1,), .4, device='cuda')
    original_loss = model(batch, noise=fixed_noise, time=fixed_time)['loss'].detach()
    poison = dict(batch, action=batch['action'].clone())
    poison['action'][~batch['action_mask']] = float('nan')
    poisoned_noise = fixed_noise.clone()
    poisoned_noise[~batch['action_mask']] = float('inf')
    poisoned_loss = model(poison, noise=poisoned_noise, time=fixed_time)['loss'].detach()
    torch.testing.assert_close(original_loss, poisoned_loss, atol=0, rtol=0)
    del original_loss, poisoned_loss, poison, poisoned_noise
    model.train()
    loss = model(batch)['loss']
    assert torch.isfinite(loss)
    loss.backward()
    assert model.model.action_out_proj.weight.grad is not None
    assert torch.isfinite(model.model.action_out_proj.weight.grad).all()
    model.zero_grad(set_to_none=True)
    model.eval()
    with torch.inference_mode():
        torch.manual_seed(1234); torch.cuda.manual_seed_all(1234)
        pred = model.forward_evaluate(batch)['pred'].float().cpu().numpy()
    assert pred.shape == (1, 25, 20) and np.isfinite(pred).all()
    reference = batch.get('ee20.reference_state')
    reference = reference.detach().cpu().numpy() if reference is not None else None
    bridge = ds.processor.robodojo_actions(pred, reference)
    np.save(out/'reference_prediction.npy', pred)
    # Persist the exact decoded fixed input for independent reload.
    np.savez(out/'fixed_input.npz', **{k: v.detach().float().cpu().numpy() for k,v in batch.items() if torch.is_tensor(v)}, task=np.array(batch['task']))
    checkpoint = save_model_only(model, cfg, 0)
    manifest = validate_checkpoint(checkpoint)
    peak = torch.cuda.max_memory_allocated()
    del model; gc.collect(); torch.cuda.empty_cache()
    reloaded = HyVLA.from_pretrained(str(checkpoint/'pretrained_model'), strict=True, local_files_only=True).cuda().to(torch.bfloat16).eval()
    with torch.inference_mode():
        torch.manual_seed(1234); torch.cuda.manual_seed_all(1234)
        actual = reloaded.forward_evaluate(batch)['pred'].float().cpu().numpy()
    np.save(out/'reload_prediction.npy', actual)
    np.testing.assert_array_equal(actual, pred)
    (out/'single_result.json').write_text(json.dumps(dict(status='PASS', strict_base_load=True, initial_heads=heads,
                 true_forward_backward=True, real_model_poison_invariance=True, loss=float(loss.detach()), prediction_shape=list(pred.shape),
                 quaternion_bridge_shape=list(bridge.shape), checkpoint=str(checkpoint), bytes=manifest['total_bytes'],
                 independent_strict_reload=True, fixed_input_noise_bitwise_equal=True,
                 optimizer_state_written=False, peak_gpu_bytes=peak, elapsed_s=time.time()-start,
                 python=sys.executable, torch=torch.__version__, cuda=torch.version.cuda,
                 formal_training_started=False), indent=2))


def reload_check(out, checkpoint, reference):
    import numpy as np
    import torch
    from hy_vla import HyVLA
    from hy_vla.benchmark2027_checkpoint import validate_checkpoint
    from hy_vla.data.benchmark2027_ee20 import processor_from_pretrained
    # Match the native trainer's backend settings for the fixed-input comparison.
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    torch.backends.cuda.matmul.allow_tf32 = True
    manifest = validate_checkpoint(checkpoint)
    root = checkpoint/'pretrained_model'
    model = HyVLA.from_pretrained(str(root), strict=True, local_files_only=True).cuda().to(torch.bfloat16).eval()
    stored = np.load(reference, allow_pickle=False)
    batch = {k: torch.from_numpy(stored[k]).cuda() if k == 'ee20.reference_state' else torch.from_numpy(stored[k]).cuda().to(torch.bfloat16) for k in stored.files if k not in ('task', 'prediction')}
    if 'action_mask' in batch:
        batch['action_mask'] = batch['action_mask'].bool()
    batch['task'] = stored['task'].tolist()
    with torch.inference_mode():
        torch.manual_seed(1234); torch.cuda.manual_seed_all(1234)
        prediction = model.forward_evaluate(batch)['pred'].float().cpu().numpy()
    np.testing.assert_array_equal(prediction, stored['prediction'])
    processor = processor_from_pretrained(root)
    reference_state = stored['ee20.reference_state'] if 'ee20.reference_state' in stored.files else None
    bridge = processor.robodojo_actions(prediction, reference_state)
    (out/'native_reload_result.json').write_text(json.dumps(dict(status='PASS', checkpoint=str(checkpoint),
           step=manifest['step'], bytes=manifest['total_bytes'], independent_process_reload=True,
           fixed_input_noise_bitwise_equal=True, quaternion_bridge_shape=list(bridge.shape),
           formal_training_started=False), indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['cpu','single','rdma','reload'], required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--reference', type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.mode == 'reload':
        reload_check(a.out, a.checkpoint, a.reference)
    else:
        globals()[a.mode](a.out)


if __name__ == '__main__':
    main()
