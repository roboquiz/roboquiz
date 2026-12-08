"""Bounded current-source checks. Never launches formal training or simulation."""

from __future__ import annotations
import argparse
import datetime
import json
import os
from pathlib import Path
import sys

from benchmark2027_train import (BASE, DATASET, load_model, load_processor, make_data,
                                recipe, sha256, action_profile, load_saved_action_processor)


def dump(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def cpu(out):
    if action_profile() == "joint14_abs":
        from benchmark2027_joint14_check import cpu_joint14
        return cpu_joint14(out)
    import numpy as np
    import torch
    from benchmark2027_data import EE20Normalizer, STATS_SHA, ee20_to_robodojo
    from opendm.model.dm05.dm05_arch import masked_flow_inputs, masked_flow_loss

    normalizer = EE20Normalizer(Path(DATASET) / "meta/stats.json", STATS_SHA)
    dataset, bridge = make_data(load_processor())
    assert len(dataset) == 3035608
    # Inspect real population paths, episode boundaries, masks, and timing.
    result = []
    video_count = 0
    valid_rows = 0
    for i, e in enumerate(dataset.episodes):
        t = dataset.table(i)
        raw = t.to_pydict()
        length = e["length"]
        assert raw["index"] == list(range(e["dataset_from_index"], e["dataset_to_index"]))
        assert raw["frame_index"] == list(range(length))
        assert set(raw["episode_index"]) == {i}
        assert np.allclose(np.diff(raw["source.sim_time"]), 0.04, atol=1e-8)
        assert np.all(np.diff(raw["source_index"]) > 0)  # source frame IDs, not 250Hz physics ticks
        active = np.ones(length, dtype=bool)
        for col in ("supervision.ee_valid",):
            active &= np.asarray(raw[col], dtype=bool)
        active &= ~np.asarray(raw["source.terminal_padding"], dtype=bool)
        valid_rows += int(active.sum())
        actions = np.asarray(raw["action"], dtype=np.float32)
        states = np.asarray(raw["observation.state"], dtype=np.float32)
        assert np.isfinite(states).all() and np.isfinite(actions[active]).all()
        assert np.all((states[:, [9, 19]] >= -1e-4) & (states[:, [9, 19]] <= 1.0001))
        assert np.all((actions[active][:, [9, 19]] >= -1e-4) & (actions[active][:, [9, 19]] <= 1.0001))
        for cam in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
            key = "observation.images." + cam
            p = dataset.root / dataset.info["video_path"].format(
                video_key=key, chunk_index=e[f"videos/{key}/chunk_index"], file_index=e[f"videos/{key}/file_index"]
            )
            assert p.is_file() and p.stat().st_size > 0, str(p)
            video_count += 1
        if i % 100 == 0:
            first = dataset[e["dataset_from_index"]]
            last = dataset[e["dataset_to_index"] - 1]
            assert first["action"].shape == (1, 50, 32) and first["action_mask"].shape == (1, 50, 32)
            assert not first["action_mask"][..., 20:].any()
            assert not last["action_mask"].any()
            assert torch.isfinite(last["action"]).all() and (last["action"] == 0).all()
            result.append(
                {
                    "episode": i,
                    "token_shape": list(first["input_ids"].shape),
                    "images_shape": list(first["pixel_values"].shape),
                    "terminal_mask_zero": True,
                }
            )
    assert valid_rows == 2921897, ("Supervision population changed", valid_rows)
    # Property tests on the actual native forward helpers, not a reimplementation.
    torch.manual_seed(2)
    target = torch.randn(2, 50, 32)
    mask = torch.rand_like(target) > 0.4
    mask[..., 20:] = False
    mask[1] = False
    noise = torch.randn_like(target)
    times = torch.tensor([0.2, 0.8])
    poisoned = torch.where(mask, target, torch.full_like(target, float("nan")))
    a, u, m = masked_flow_inputs(target, mask, noise, times)
    b, v, _ = masked_flow_inputs(poisoned, mask, noise, times)
    assert torch.equal(a, b) and torch.equal(u, v) and (a[~m] == 0).all() and (u[~m] == 0).all()
    pred = torch.randn_like(target, requires_grad=True)
    loss = masked_flow_loss(pred, u, m)
    loss.backward()
    assert torch.isfinite(loss) and (pred.grad[~m] == 0).all()
    assert masked_flow_loss(pred.detach(), u, torch.zeros_like(m)) == 0
    x = np.random.default_rng(0).normal(size=(5, 20)).astype(np.float32)
    normalized = normalizer.normalize(x, "action")
    assert np.array_equal(x[:, np.r_[3:9, 13:19]], normalized[:, np.r_[3:9, 13:19]])
    np.testing.assert_allclose(normalizer.denormalize(normalized), x, atol=1e-6)
    identity = np.zeros((1, 50, 20), np.float32)
    identity[..., 3] = identity[..., 7] = identity[..., 13] = identity[..., 17] = 1
    q = ee20_to_robodojo(identity)
    np.testing.assert_allclose(q[..., 3:7], np.broadcast_to([1, 0, 0, 0], q[..., 3:7].shape))
    np.testing.assert_allclose(q[..., 11:15], np.broadcast_to([1, 0, 0, 0], q[..., 11:15].shape))
    red = np.zeros((480, 640, 3), np.uint8)
    red[..., 0] = 255
    pixels = bridge.observation([red] * 3, np.zeros(20, dtype=np.float32), "Move the object.")["pixel_values"]
    assert pixels[0, 0, 224, 224] > 0.5 and pixels[0, 1, 224, 224] < -0.5
    bridge.save_pretrained(out / "processor_cpu")
    record = dict(
        PASS=True,
        environment="CPU only; not GPU qualification",
        python=sys.executable,
        torch=torch.__version__,
        cuda_available=torch.cuda.is_available(),
        episodes=2500,
        frames=len(dataset),
        valid_rows=valid_rows,
        videos=video_count,
        all_video_full_decode=False,
        sampled_episode_processors=result,
        mask_poison_invariance=True,
        invalid_noise_xt_target_zero=True,
        padding_dimension_grad_zero=True,
        all_invalid_finite_zero_loss=True,
        normalization_identity_rot6d=True,
        RGB=True,
        quaternion_order="wxyz",
        formal_training_started=False,
        rollout_started=False,
    )
    dump(out / "cpu_result.json", record)
    print(json.dumps(record), flush=True)


def gpu(out, checkpoint=None, reference=None):
    import torch
    import numpy as np

    assert torch.cuda.is_available() and torch.version.cuda == "12.8"
    torch.set_num_threads(4)
    if checkpoint:
        source = Path(checkpoint)
    else:
        source = Path(BASE)
    model, identity = load_model(source, dtype="bfloat16", training=False)
    dump(out / "strict_load.json", identity)
    model = model.cuda().eval()
    processor = load_processor(source)
    dataset, bridge = make_data(processor)
    if checkpoint:
        bridge = load_saved_action_processor(processor, source)
        dataset.processor = bridge
    sample = dataset[0]
    batch = {k: v.cuda() for k, v in sample.items()}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        torch.manual_seed(7)
        first = model(**batch).loss
        dirty = {
            **batch,
            "action": torch.where(
                batch["action_mask"], batch["action"], torch.full_like(batch["action"], float("nan"))
            ),
        }
        torch.manual_seed(7)
        second = model(**dirty).loss
        assert torch.equal(first, second) and torch.isfinite(first)
        infer = {k: v for k, v in batch.items() if k != "action"}
        pred = model.inference_action(**infer, diffusion_steps=10, diffusion_noise_seed=123)
    physical = bridge.normalizer.denormalize(pred.float().cpu().numpy())
    from benchmark2027_data import ee20_to_robodojo

    if action_profile() == "joint14_abs":
        executed = physical
        assert physical.shape == (1, 50, 14) and np.isfinite(executed).all()
        quaternion_shape = None
    else:
        executed = ee20_to_robodojo(physical)
        assert physical.shape == (1, 50, 20) and executed.shape == (1, 50, 16) and np.isfinite(executed).all()
        quaternion_shape = list(executed.shape)
    if checkpoint:
        # Preserve the complete output even when the strict comparison fails.
        np.save(out / "reload_prediction.npy", physical)
        expected = np.load(reference or (out / "before_save_prediction.npy"))
        np.testing.assert_array_equal(physical, expected)
        reload_exact = True
    else:
        np.save(out / "before_save_prediction.npy", physical)
        root = out / "checkpoint"
        model.save_pretrained(root, safe_serialization=True, max_shard_size="64GB")
        bridge.save_pretrained(root)
        dump(root / "train_config.json", recipe())
        from benchmark2027_train import source_identity

        dump(root / "provenance/source_identity.json", source_identity())
        manifest = dict(model_only_inference_checkpoint=True, optimizer_resume_supported=False, files={})
        for p in root.rglob("*"):
            if p.is_file():
                manifest["files"][str(p.relative_to(root))] = {"bytes": p.stat().st_size, "sha256": sha256(p)}
        dump(root / "checkpoint_manifest.json", manifest)
        reload_exact = None
    record = dict(
        PASS=True,
        mode="reload" if checkpoint else "single_gpu",
        python=sys.executable,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0),
        loss=float(first),
        mask_poison_invariance=True,
        strict_load=identity,
        physical_shape=list(physical.shape),
        action_representation=action_profile(),
        robodojo_shape=list(executed.shape),
        quaternion_shape=quaternion_shape,
        fixed_observation_noise_reload_exact=reload_exact,
        optimizer_updates=0,
        formal_training_started=False,
        rollout_started=False,
        peak_gpu_GiB=torch.cuda.max_memory_allocated() / 2**30,
    )
    dump(out / ("reload_result.json" if checkpoint else "gpu_result.json"), record)
    print(json.dumps(record), flush=True)


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--mode", choices=["cpu", "gpu", "reload", "rdma", "collective"], required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--reference", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.mode == "cpu":
        cpu(a.out)
    elif a.mode in ("rdma", "collective"):
        # Only communication qualification here; the true model path is checked separately.
        import torch
        import torch.distributed as dist

        rank = int(os.environ["RANK"])
        local = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local)
        dist.init_process_group("nccl", timeout=datetime.timedelta(seconds=300))
        world = dist.get_world_size()
        assert world == (16 if a.mode == "rdma" else 8) and torch.version.cuda == "12.8"
        value = torch.tensor([rank], device="cuda", dtype=torch.float32)
        dist.all_reduce(value)
        assert value.item() == world*(world-1)//2
        # Exercise the real inter-node transport with a 64MiB payload as well.
        payload = torch.full((16 * 1024 * 1024,), float(rank + 1), device="cuda")
        dist.barrier()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        dist.all_reduce(payload)
        end.record()
        end.synchronize()
        assert (payload == world*(world+1)//2).all()
        milliseconds = start.elapsed_time(end)
        record = dict(
            PASS=True,
            rank=rank,
            world_size=world,
            transport_scope="inter-node RDMA" if a.mode=="rdma" else "intra-node; RDMA not applicable",
            gpu=torch.cuda.get_device_name(local),
            cuda=torch.version.cuda,
            torch=torch.__version__,
            sum=value.item(),
            payload_bytes=payload.numel() * payload.element_size(),
            payload_sum=world*(world+1)//2,
            all_reduce_ms=milliseconds,
            rank_cuda_device=local,
            device_properties=str(torch.cuda.get_device_properties(local)),
            optimizer_updates=0,
            formal_training_started=False,
            rollout_started=False,
        )
        prefix = "rdma" if a.mode=="rdma" else "collective"
        dump(a.out / f"{prefix}.rank{rank}.json", record)
        dist.destroy_process_group()
    else:
        gpu(a.out, a.checkpoint, a.reference)


if __name__ == "__main__":
    main()
