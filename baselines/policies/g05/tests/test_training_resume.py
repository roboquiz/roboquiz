"""CPU recovery tests. These never qualify real G05 GPU continuation."""
import copy
import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from benchmark2027_resume import (
    capture_rng_state, collect_rank_states, restore_rng_state,
    restore_training_state, save_native_payload, validate_resume_bundle,
)
from g05.utils.common.dist import ResumableDistributedSampler


def small_config(world=1):
    return OmegaConf.create(dict(
        seed=7, model=dict(batch_size=2, grad_accumulation_steps=2),
        data=dict(root="deterministic_cpu_fixture"), tokenizer={},
        checkpointing_steps=5000, eval_steps=500, batch_size_val=16,
        benchmark2027_joint14=False,
        benchmark2027_training_draft=dict(expected_world_size=world,
            global_batch=world * 4, action_representation="joint14_absolute",
            normalization_sha256="fixture", checkpoint_format="native_training")))


@pytest.fixture
def native_bundle(tmp_path):
    from benchmark2027_data import sha256
    cfg = small_config()
    root = tmp_path / "005000"
    weights = root / "training_state/checkpoints/step_5000.pt"
    weights.parent.mkdir(parents=True)
    torch.save({"fixture": True}, weights)
    (weights.parent.parent / "last.pt").symlink_to("checkpoints/step_5000.pt")
    OmegaConf.save(cfg, root / "train_config.yaml")
    (root / "normalization_stats.json").write_text("{}")
    files = {str(p.relative_to(root)): dict(bytes=p.stat().st_size, sha256=sha256(p))
             for p in root.rglob("*") if p.is_file() and not p.is_symlink()}
    manifest = dict(checkpoint_format="native_training_v1", optimizer_resume_supported=True,
                    model_only_inference_checkpoint=False, weights_file=str(weights.relative_to(root)),
                    files=files)
    (root / "checkpoint_manifest.json").write_text(json.dumps(manifest))
    return root, weights, cfg, manifest


def test_resume_accepts_bundle_canonical_payload_and_last_alias(native_bundle):
    root, weights, cfg, _ = native_bundle
    for p in (root, weights, root / "training_state/last.pt"):
        assert validate_resume_bundle(p, cfg) == (weights.resolve(), root)


@pytest.mark.parametrize("key,value", [("seed", 8), ("model.batch_size", 1),
    ("model.grad_accumulation_steps", 4), ("data.root", "other"),
    ("benchmark2027_training_draft.expected_world_size", 2)])
def test_resume_rejects_changed_recipe(native_bundle, key, value):
    root, _, cfg, _ = native_bundle
    OmegaConf.update(cfg, key, value)
    with pytest.raises(ValueError, match="changed"):
        validate_resume_bundle(root, cfg)


def test_resume_rejects_model_only_and_corrupt_contract(native_bundle):
    root, _, cfg, manifest = native_bundle
    manifest["model_only_inference_checkpoint"] = True
    (root / "checkpoint_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Model-only"):
        validate_resume_bundle(root, cfg)
    manifest["model_only_inference_checkpoint"] = False
    (root / "checkpoint_manifest.json").write_text(json.dumps(manifest))
    (root / "normalization_stats.json").write_text('{"changed": true}')
    with pytest.raises(ValueError, match="hash mismatch"):
        validate_resume_bundle(root, cfg)


def test_strict_training_load_verifies_payload_manifest(tmp_path):
    from benchmark2027_checkpoint import strict_load
    from benchmark2027_data import sha256
    model = torch.nn.Linear(3, 1)
    path = tmp_path / "005000/training_state/checkpoints/step_5000.pt"
    path.parent.mkdir(parents=True)
    torch.save(dict(model_state_dict=model.state_dict(), optimizer_state_dict={},
                    checkpoint_format="native_training_v1"), path)
    root = path.parents[2]
    name = str(path.relative_to(root))
    manifest = dict(weights_file=name, files={name: dict(sha256=sha256(path))})
    (root / "checkpoint_manifest.json").write_text(json.dumps(manifest))
    arch = OmegaConf.create(dict(_target_="torch.nn.Linear", in_features=3, out_features=1))
    loaded = strict_load(arch, path)
    assert_tree_equal(model.state_dict(), loaded.state_dict())
    manifest["files"][name]["sha256"] = "0" * 64
    (root / "checkpoint_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(IOError, match="SHA256"):
        strict_load(arch, path)


def assert_tree_equal(a, b, path="root"):
    if torch.is_tensor(a):
        assert torch.equal(a, b), f"{path}: max_abs={(a - b).abs().max().item()}"
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_tree_equal(a[key], b[key], f"{path}.{key}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for i, (x, y) in enumerate(zip(a, b)):
            assert_tree_equal(x, y, f"{path}[{i}]")
    else:
        assert a == b


def make_training_state():
    model = torch.nn.Sequential(torch.nn.Linear(3, 8), torch.nn.Dropout(.25), torch.nn.Linear(8, 1))
    # Match the native trainer's reducer configuration; default DDP rebuilds
    # buckets after warmup whereas this run uses find_unused_parameters=True.
    ddp = DistributedDataParallel(model, find_unused_parameters=True,
        gradient_as_bucket_view=True, bucket_cap_mb=128) if dist.is_initialized() else model
    optimizer = torch.optim.AdamW(ddp.parameters(), lr=1e-3, betas=(.9, .95))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda n: 1. / (1 + .01 * n))
    return model, ddp, optimizer, scheduler


def make_iterator(sampler, epoch, batch_idx):
    sampler.set_epoch(epoch)
    sampler.set_start_batch(batch_idx)
    return iter(DataLoader(sampler.dataset, batch_size=2, sampler=sampler))


def train_updates(ddp, optimizer, scheduler, data, updates):
    losses, indices = [], []
    for _ in range(updates):
        optimizer.zero_grad(set_to_none=True)
        for _ in range(2):
            ids = next(data)
            indices.extend(ids.tolist())
            x = ids.float()[:, None].expand(-1, 3) / 100 + torch.randn(len(ids), 3) * .01
            target = random.random() + float(np.random.random())
            loss = (ddp(x) - target).square().mean()
            losses.append(loss.item())
            (loss / 2).backward()
        optimizer.step()
        scheduler.step()
    return losses, indices


def recovery_roundtrip(output):
    """Native writer + all-rank RNG + native sampler + DDP/Adam cold restore."""
    world = dist.get_world_size() if dist.is_initialized() else 1
    rank = dist.get_rank() if dist.is_initialized() else 0
    cfg = small_config(world)
    random.seed(7 + rank); np.random.seed(7 + rank); torch.manual_seed(7 + rank)
    model, ddp, optimizer, scheduler = make_training_state()
    sampler = ResumableDistributedSampler(range(1024), num_replicas=world,
        rank=rank, seed=7, batch_size=2)
    original_data = make_iterator(sampler, 3, 0)
    train_updates(ddp, optimizer, scheduler, original_data, updates=2)
    states = collect_rank_states(step=2, epoch=3, batch_idx=4, action_batch_idx=4, cfg=cfg)
    if rank == 0:
        save_native_payload(output, model=model, optimizer=optimizer, scheduler=scheduler,
            step=2, epoch=3, batch_idx=4, action_batch_idx=4, rank_states=states)
    if dist.is_initialized():
        dist.barrier()
    # Iterator construction consumes a CPU random seed; restore at precisely
    # the native trainer's boundary, after construction and before next().
    saved_rng = capture_rng_state()
    reference = train_updates(ddp, optimizer, scheduler, original_data, updates=3)
    expected = copy.deepcopy((model.state_dict(), optimizer.state_dict(), scheduler.state_dict()))
    del ddp, model, optimizer, scheduler
    model, ddp, optimizer, scheduler = make_training_state()
    ck = torch.load(Path(output) / "last.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    pending = restore_training_state(model, optimizer, scheduler, ck, cfg)
    assert_tree_equal(pending, saved_rng)
    resumed_data = make_iterator(sampler, 3, 4)
    restore_rng_state(pending)
    actual = train_updates(ddp, optimizer, scheduler, resumed_data, updates=3)
    assert reference == actual
    assert_tree_equal(expected, (model.state_dict(), optimizer.state_dict(), scheduler.state_dict()))
    bad = copy.deepcopy(ck)
    bad["runtime_state_by_rank"][rank]["batch_idx"] += 1
    with pytest.raises(ValueError):
        restore_training_state(model, optimizer, scheduler, bad, cfg)
    # Original checkpoint is untouched; dtype mismatches must fail before cast.
    bad = copy.deepcopy(ck)
    state = next(iter(bad["optimizer_state_dict"]["state"].values()))
    state["exp_avg"] = state["exp_avg"].double()
    with pytest.raises(ValueError, match="Serialized optimizer moment"):
        restore_training_state(model, optimizer, scheduler, bad, cfg)
    return dict(rank=rank, world_size=world, status="PASS", backend="gloo_cpu",
        loss_bitwise_equal=True, model_optimizer_scheduler_bitwise_equal=True,
        next_sample_indices_equal=True, gpu_continuation_qualified=False)


def test_single_rank_native_state_roundtrip(tmp_path):
    assert recovery_roundtrip(tmp_path / "native")["status"] == "PASS"


if __name__ == "__main__":
    import sys
    dist.init_process_group("gloo")
    output = Path(sys.argv[1])
    result = recovery_roundtrip(output / "native")
    (output / f"rank{dist.get_rank()}.json").write_text(json.dumps(result, indent=2))
    dist.barrier()
    dist.destroy_process_group()
