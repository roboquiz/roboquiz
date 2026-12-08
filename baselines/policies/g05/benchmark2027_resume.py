"""Opt-in native G05 training-state persistence; never reset Adam moments."""
from __future__ import annotations

import random
import json
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist


def full_state_enabled(cfg):
    return cfg.get("benchmark2027_training_draft", {}).get("checkpoint_format") == "native_training"


def validate_resume_bundle(path, cfg):
    """Resolve a completed native bundle and reject a changed training recipe.

    Accept the bundle directory, its canonical .pt, or training_state/last.pt.
    Payload integrity is checked again by strict_load; verify the small contract
    sidecars here before constructing the expensive model.
    """
    from omegaconf import OmegaConf
    from benchmark2027_data import sha256

    requested = Path(path).expanduser().absolute()
    candidates = [requested] if requested.is_dir() else list(requested.parents)[:3]
    bundle = next((p for p in candidates if (p / "checkpoint_manifest.json").is_file()), None)
    if bundle is None or bundle.name.endswith(".partial"):
        raise ValueError("Resume requires a completed G05 checkpoint bundle")
    manifest = json.loads((bundle / "checkpoint_manifest.json").read_text())
    if (manifest.get("checkpoint_format") != "native_training_v1" or
            manifest.get("optimizer_resume_supported") is not True or
            manifest.get("model_only_inference_checkpoint") is not False):
        raise ValueError("Model-only checkpoints cannot resume optimizer training")
    weights = (bundle / manifest["weights_file"]).resolve()
    if not weights.is_relative_to(bundle.resolve()):
        raise ValueError("Resume payload must belong to this checkpoint bundle")
    if requested.is_file() and requested.resolve() != weights:
        raise ValueError("Requested payload differs from the checkpoint manifest")
    item = manifest["files"][manifest["weights_file"]]
    if not weights.is_file() or weights.stat().st_size != item["bytes"]:
        raise ValueError("Missing or truncated native training payload")
    sidecars = ["train_config.yaml", "normalization_stats.json"]
    if cfg.get("benchmark2027_joint14", False):
        sidecars.append("joint14_contract.json")
    for name in sidecars:
        if sha256(bundle / name) != manifest["files"][name]["sha256"]:
            raise ValueError(f"Resume sidecar hash mismatch: {name}")
    saved = OmegaConf.load(bundle / "train_config.yaml")
    for name in ("seed", "model", "data", "tokenizer", "checkpointing_steps", "eval_steps", "batch_size_val"):
        a, b = saved[name], cfg[name]
        if OmegaConf.is_config(a):
            a, b = OmegaConf.to_container(a, resolve=True), OmegaConf.to_container(b, resolve=True)
        if a != b:
            raise ValueError(f"Exact resume training configuration changed: {name}")
    for name in ("expected_world_size", "global_batch", "action_representation", "normalization_sha256"):
        if saved.benchmark2027_training_draft[name] != cfg.benchmark2027_training_draft[name]:
            raise ValueError(f"Exact resume layout/identity changed: {name}")
    if cfg.get("benchmark2027_joint14", False):
        contract = json.loads((bundle / "joint14_contract.json").read_text())
        if (contract["action"] != "joint14_absolute" or
                contract["normalization_sha256"] != cfg.model.processor.stats_sha256):
            raise ValueError("Resume action or normalization contract changed")
    return weights, bundle


def validate_runtime_counters(checkpoint, cfg, world):
    """Only complete updates are resumable; gradients need not be serialized."""
    for key in ("model_state_dict", "optimizer_state_dict", "scheduler_state_dict"):
        if checkpoint.get(key) is None:
            raise ValueError(f"Missing training checkpoint state: {key}")
    states = checkpoint["runtime_state_by_rank"]
    if len(states) != world or [s["rank"] for s in states] != list(range(world)):
        raise ValueError("Resume requires the original ordered rank topology")
    accum = int(cfg.model.grad_accumulation_steps)
    for state in states:
        for name in ("step", "epoch", "batch_idx", "action_batch_idx"):
            if int(state[name]) != int(checkpoint[name]):
                raise ValueError(f"Rank runtime counter disagrees with payload: {name}")
        if state["world_size"] != world or state["batch_idx"] % accum:
            raise ValueError("Resume requires the same world size and a complete update")
        if state["action_batch_idx"] != state["batch_idx"]:
            raise ValueError("FM-only action/data-loader cursors disagree")
        if not {"python", "numpy", "torch_cpu"}.issubset(state["rng"]):
            raise ValueError("Incomplete per-rank random state")
        if torch.cuda.is_available() and "torch_cuda" not in state["rng"]:
            raise ValueError("GPU continuation requires every rank's CUDA RNG state")
    last_epoch = checkpoint["scheduler_state_dict"].get("last_epoch")
    if last_epoch is not None and int(last_epoch) != int(checkpoint["step"]):
        raise ValueError("Scheduler position disagrees with optimizer update count")


def capture_rng_state():
    ns = np.random.get_state()
    state = {
        "python": random.getstate(),
        "numpy": (ns[0], ns[1].tolist(), int(ns[2]), int(ns[3]), float(ns[4])),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state(torch.cuda.current_device()).cpu()
    return state


def restore_rng_state(state):
    random.setstate(state["python"])
    ns = state["numpy"]
    np.random.set_state((ns[0], np.asarray(ns[1], dtype=np.uint32), ns[2], ns[3], ns[4]))
    torch.set_rng_state(state["torch_cpu"].cpu())
    if "torch_cuda" in state:
        if not torch.cuda.is_available():
            raise ValueError("CUDA RNG checkpoint requires a CUDA runtime")
        torch.cuda.set_rng_state(state["torch_cuda"].cpu(), torch.cuda.current_device())


def collect_rank_states(*, step, epoch, batch_idx, action_batch_idx, cfg, scaler=None):
    """Every rank calls this at a completed update, before rank0 does file I/O."""
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    state = {
        "rank": rank, "world_size": world, "step": int(step), "epoch": int(epoch),
        "batch_idx": int(batch_idx), "action_batch_idx": int(action_batch_idx),
        "rng": capture_rng_state(), "scaler": scaler.state_dict() if scaler is not None else None,
        "contract": {
            "per_gpu_batch": int(cfg.model.batch_size),
            "gradient_accumulation": int(cfg.model.grad_accumulation_steps),
            "global_batch": world * int(cfg.model.batch_size) * int(cfg.model.grad_accumulation_steps),
            "dataset": str(cfg.data.root),
        },
    }
    if int(batch_idx) % int(cfg.model.grad_accumulation_steps):
        raise ValueError("Training checkpoints require an optimizer-update boundary")
    states = [None] * world
    if dist.is_initialized():
        dist.all_gather_object(states, state)
    else:
        states[0] = state
    return states


def optimizer_signature(model, optimizer):
    names = {id(p): name for name, p in model.named_parameters()}
    return [
        [{"name": names[id(p)], "shape": list(p.shape), "dtype": str(p.dtype)}
         for p in group["params"]]
        for group in optimizer.param_groups
    ]


def save_native_payload(output_dir, *, model, optimizer, scheduler, step, epoch,
                        batch_idx, action_batch_idx, rank_states):
    """Use the official writer once. The .pt holds the sole model-weight copy."""
    from g05.utils.checkpoint.checkpoint_utils import save_training_checkpoint
    if dist.is_initialized() and dist.get_rank() != 0:
        raise ValueError("Only rank0 may write a replicated DDP checkpoint")
    if optimizer is None or scheduler is None or not rank_states:
        raise ValueError("A training checkpoint requires optimizer, scheduler and all-rank runtime state")
    if sorted(s["rank"] for s in rank_states) != list(range(len(rank_states))):
        raise ValueError("Incomplete rank-state collection")
    for state in rank_states:
        if state["world_size"] != len(rank_states) or state["step"] != int(step):
            raise ValueError("Rank runtime state identity mismatch")
    return save_training_checkpoint(
        output_dir, model=model, optimizer=optimizer, scheduler=scheduler, ema_model=None,
        step=int(step), epoch=int(epoch), batch_idx=int(batch_idx),
        action_batch_idx=int(action_batch_idx), runtime_state_by_rank=rank_states,
        optimizer_param_signature=optimizer_signature(model, optimizer),
        optimizer_class=f"{type(optimizer).__module__}.{type(optimizer).__qualname__}",
        optimizer_resume_supported=True, model_only_inference_checkpoint=False,
        checkpoint_format="native_training_v1", exact_distributed_resume_qualified=False,
    )


def restore_training_state(model, optimizer, scheduler, checkpoint, cfg, scaler=None):
    """Strict same-layout restore, with no forgiving state reset or dtype repair."""
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    if checkpoint.get("checkpoint_format") != "native_training_v1":
        raise ValueError("Not a qualified-format native G05 training-state checkpoint")
    validate_runtime_counters(checkpoint, cfg, world)
    if checkpoint["optimizer_param_signature"] != optimizer_signature(model, optimizer):
        raise ValueError("Optimizer parameter names/order/shapes/dtypes changed")
    if checkpoint["optimizer_class"] != f"{type(optimizer).__module__}.{type(optimizer).__qualname__}":
        raise ValueError("Optimizer class changed")
    states = checkpoint["runtime_state_by_rank"]
    if len(states) != world or states[rank]["rank"] != rank:
        raise ValueError("Resume world size/rank topology changed")
    runtime = states[rank]
    expected = {
        "per_gpu_batch": int(cfg.model.batch_size),
        "gradient_accumulation": int(cfg.model.grad_accumulation_steps),
        "global_batch": world * int(cfg.model.batch_size) * int(cfg.model.grad_accumulation_steps),
        "dataset": str(cfg.data.root),
    }
    if runtime["contract"] != expected:
        raise ValueError("Resume batch/accumulation/dataset contract changed")
    # Check the serialized moments before load_state_dict can silently cast
    # them to the new parameter dtype.
    stored = checkpoint["optimizer_state_dict"]
    for group, saved_group in zip(optimizer.param_groups, stored["param_groups"]):
        for param, identifier in zip(group["params"], saved_group["params"]):
            for name, value in stored["state"].get(identifier, {}).items():
                if torch.is_tensor(value) and name != "step":
                    if value.shape != param.shape or value.dtype != param.dtype:
                        raise ValueError(f"Serialized optimizer moment changed shape/dtype: {name}")
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    for param, state in optimizer.state.items():
        for name, value in state.items():
            if not torch.is_tensor(value):
                continue
            if name == "step" and value.numel() == 1:
                continue  # Adam's scalar step is not a parameter-shaped moment.
            if value.shape != param.shape or value.dtype != param.dtype:
                raise ValueError(f"Invalid optimizer moment for {name}; refusing a silent reset")
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    if runtime["scaler"] is not None:
        if scaler is None:
            raise ValueError("Checkpoint requires an AMP scaler")
        scaler.load_state_dict(runtime["scaler"])
    # Restore after the resumed DataLoader iterator is constructed, before forward.
    return runtime["rng"]
