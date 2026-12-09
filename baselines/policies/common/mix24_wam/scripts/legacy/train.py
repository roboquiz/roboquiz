"""Train either base-initialized RoboDojo arm; steps count optimizer updates."""
import argparse
import json
import os
import random
import time
import uuid
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from balanced_sampler import TaskEpisodeBalancedGroupedSampler, TaskEpisodeBalancedSampler
from resume_sampler import ResumeDistributedSampler

from data import CONTRACT, RoboDojoDataset, fingerprint, read_json
from runtime import configure, source_commit, integration_provenance
from asset_paths import require_external_paths

TRACKER = None
PROGRESS = None
DIAGNOSTIC = None


def on_rank_zero(function):
    """Propagate logging/preflight failures so other ranks don't wait forever."""
    status = [None]
    if dist.get_rank() == 0:
        try:
            function()
        except Exception as error:
            status[0] = f"{type(error).__name__}: {error}"
    dist.broadcast_object_list(status, src=0)
    if status[0]:
        raise RuntimeError(f"Rank-zero operation failed: {status[0]}")


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True)
    p.add_argument("--variant", choices=["native", "qwen_external"], required=True)
    p.add_argument("--base", required=True)
    p.add_argument("--processor", required=True)
    p.add_argument("--vae", required=True)
    p.add_argument("--qwen", default="")
    p.add_argument("--data", required=True)
    p.add_argument("--stats", required=True)
    p.add_argument("--action-representation", choices=["absolute_joint", "absolute_ee_rot6d"])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--max-steps", type=int, default=10000)
    p.add_argument("--global-batch", type=int, default=32)
    p.add_argument("--micro-batch-per-gpu", type=int, default=1)
    p.add_argument("--learning-rate", type=float, default=5e-5)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--save-every", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--condition-tokens", type=int, default=128)
    p.add_argument("--resume", type=Path)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--sample-after", action="store_true")
    p.add_argument("--denoise-steps", type=int, default=2)
    p.add_argument("--training-protocol", choices=["dev98", "full3500", "efficiency10", "task_diversity"])
    p.add_argument("--subset-manifest", default="")
    p.add_argument("--episodes-per-task", type=int, default=0)
    p.add_argument("--video-frames", type=int, default=9)
    p.add_argument("--video-frame-stride", type=int, default=4)
    p.add_argument("--image-augmentation", choices=["none", "droid"], default="none")
    p.add_argument("--sampling", choices=["window", "task_episode"], default="window")
    p.add_argument("--prompt-format", choices=["plain", "action_json", "action_json_horizon_v1"], default="plain")
    p.add_argument("--cfg-dropout-rate", type=float, default=0.0)
    p.add_argument("--ema", action="store_true")
    p.add_argument("--activation-checkpointing", choices=["none", "selective", "full"], default="selective")
    p.add_argument("--lr-schedule", choices=["constant", "lambda_linear"], default="constant")
    p.add_argument("--lr-cycle-steps", type=int, default=100000)
    p.add_argument("--lr-warmup-steps", type=int, default=0)
    p.add_argument("--lr-max-factor", type=float, default=1.0)
    p.add_argument("--lr-min-factor", type=float, default=0.0)
    p.add_argument("--lr-extension", choices=["error", "constant_floor", "constant_floor_full_run"], default="error",
                   help="Continue at the positive terminal factor, optionally in one fresh run")
    p.add_argument("--action-head-lr-multiplier", type=float, default=1.0)
    p.add_argument("--progress-every", type=int, default=10)
    p.add_argument("--diagnostic-no-checkpoints", action="store_true",
                   help="Only for a fresh diagnostic run of at most 100 steps")
    p.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default="disabled")
    p.add_argument("--wandb-key-file", default=(os.environ.get("ROBOQUIZ_DATA_ROOT") or os.environ.get("ROBOEXAM_DATA_ROOT", "./data")))
    p.add_argument("--wandb-project", default="cosmos3-robodojo")
    p.add_argument("--wandb-entity", default="")
    p.add_argument("--wandb-group", default="full3500-joint-raw-v3")
    p.add_argument("--wandb-name", default="")
    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def merge_singleton_batches(parts):
    """Merge independently prefetched B=1 batches into one GPU micro batch."""
    if len(parts) == 1:
        return parts[0]
    merged = {}
    for key in parts[0]:
        values = [part[key] for part in parts]
        if all(torch.is_tensor(value) for value in values):
            merged[key] = torch.cat(values, dim=0)
        elif all(isinstance(value, (list, tuple)) for value in values):
            merged[key] = [item for value in values for item in value]
        else:
            raise TypeError(f"Cannot merge DataLoader field {key}: {type(values[0])}")
    return merged


def learning_rate_factor(args, update_index):
    """Official LambdaLinear factor, evaluated before a zero-based update."""
    if args.lr_schedule == "constant":
        return 1.0
    if args.lr_cycle_steps <= 0 or update_index < 0:
        raise ValueError("Invalid LambdaLinear step/cycle")
    if update_index > args.lr_cycle_steps:
        if getattr(args, "lr_extension", "error") not in ("constant_floor", "constant_floor_full_run"):
            raise ValueError("Invalid LambdaLinear step/cycle")
        return args.lr_min_factor
    warmup = int(getattr(args, "lr_warmup_steps", 0))
    if not 0 <= warmup < args.lr_cycle_steps:
        raise ValueError("Warmup must be shorter than the LR cycle")
    if update_index < warmup:
        return args.lr_max_factor * (update_index+1) / warmup
    return (args.lr_min_factor + (args.lr_max_factor-args.lr_min_factor)
            * (args.lr_cycle_steps-update_index) / (args.lr_cycle_steps-warmup))


def apply_learning_rate(optimizers, factor):
    values = []
    for optimizer in optimizers:
        for group in optimizer.param_groups:
            group["lr"] = float(group["recipe_lr"]) * factor
            values.append((float(group.get("lr_multiplier", 1.0)), float(group["lr"])))
    base = min(value for multiplier, value in values if multiplier == min(x[0] for x in values))
    action = max(value for _, value in values)
    return base, action


def validate_lr_target(args):
    extension = getattr(args, "lr_extension", "error")
    if args.lr_schedule == "lambda_linear" and args.max_steps > args.lr_cycle_steps and extension not in ("constant_floor", "constant_floor_full_run"):
        raise ValueError("max-steps cannot exceed the LambdaLinear cycle without --lr-extension constant_floor")
    if extension == "constant_floor" and (args.lr_schedule != "lambda_linear" or args.lr_min_factor <= 0
                                           or not getattr(args, "resume", None)):
        raise ValueError("constant_floor requires resume, LambdaLinear, and a positive terminal factor")
    if extension == "constant_floor_full_run" and (args.lr_schedule != "lambda_linear" or args.lr_min_factor <= 0):
        raise ValueError("constant_floor_full_run requires LambdaLinear and a positive terminal factor")


def validate_diagnostic_mode(args):
    if getattr(args, 'diagnostic_no_checkpoints', False):
        if args.max_steps > 100 or args.resume or args.sample_after:
            raise ValueError('No-checkpoint diagnostics require a fresh run of at most 100 steps without sampling')


def should_save_checkpoint(args, step):
    return (not getattr(args, 'diagnostic_no_checkpoints', False)
            and (step % args.save_every == 0 or step == args.max_steps))


def validate_resume_contract(old, metadata):
    # Optimizer state restores LR/decay; refuse metadata that would describe a
    # different run. The seed also defines the replayed sample/noise sequence.
    legacy_defaults = dict(subset_manifest_sha256=None, episodes_per_task=0, video_frames=9,
                           video_frame_stride=4, image_augmentation="none", sampling="window",
                           prompt_format="plain", cfg_dropout_rate=0.0,
                           ema=False, activation_checkpointing="selective",
                           lr_schedule="constant", lr_cycle_steps=100000,
                           lr_warmup_steps=0,
                           lr_max_factor=1.0, lr_min_factor=0.0,
                           micro_batch_per_gpu=1)
    for key in ("variant", "contract", "stats_sha256", "source_commit", "global_batch",
                "condition_tokens", "learning_rate", "weight_decay", "seed", "training_protocol",
                "subset_manifest_sha256", "episodes_per_task", "video_frames", "video_frame_stride",
                "image_augmentation", "sampling", "ema", "activation_checkpointing",
                "lr_schedule", "lr_cycle_steps", "lr_warmup_steps",
                "lr_max_factor", "lr_min_factor", "prompt_format", "cfg_dropout_rate",
                "micro_batch_per_gpu", "action_representation", "action_dim", "data_revision"):
        old_value = old.get(key, legacy_defaults.get(key, metadata.get(key)))
        new_value = metadata.get(key, legacy_defaults.get(key, old_value))
        if old_value != new_value:
            raise ValueError(f"Resume contract mismatch: {key}; changed recipes require a new run from base")
    if old.get("action_head_lr_multiplier", 1.0) != metadata["action_head_lr_multiplier"]:
        raise ValueError("Resume action-head LR multiplier mismatch")
    if int(old["step"]) > metadata["max_steps"]:
        raise ValueError("Resume checkpoint exceeds max-steps")
    previous_extension = old.get("lr_extension", "error")
    extension = metadata.get("lr_extension", "error")
    if previous_extension != extension and not (previous_extension == "error" and extension == "constant_floor"):
        raise ValueError("Resume contract mismatch: lr_extension")
    if extension == "constant_floor" and (metadata.get("lr_schedule") != "lambda_linear"
            or metadata.get("lr_min_factor", 0) <= 0 or int(old["step"]) < metadata["lr_cycle_steps"]):
        raise ValueError("LR extension requires a checkpoint at/after the completed original LR cycle")


def checkpoint(model, optimizers, output, step, metadata):
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_state_dict
    path = output / f"checkpoint_{step:08d}"
    exists = [path.exists() if dist.get_rank() == 0 else None]
    dist.broadcast_object_list(exists, src=0)
    if exists[0]:
        raise FileExistsError(f"Will not overwrite checkpoint {path}")
    state, optimizer = get_state_dict(model, optimizers)
    # All ranks participate; DCP creates the directory collectively.
    dcp.save({"model": state, "optimizer": optimizer}, checkpoint_id=path)
    if dist.get_rank() == 0:
        (path / "run.json").write_text(json.dumps(dict(metadata, step=step), indent=2)+"\n")
    dist.barrier()
    return path


def main():
    global TRACKER, PROGRESS, DIAGNOSTIC
    a = arguments()
    require_external_paths(a.output, a.source, a.base, a.processor, a.vae, a.data, a.stats)
    if a.qwen:
        require_external_paths(a.qwen)
    configure(a.source)
    from cosmos_framework.inference.common.init import init_script
    init_script(training=True)
    rank, world = dist.get_rank(), dist.get_world_size()
    local_step_batch = world * a.micro_batch_per_gpu
    if a.micro_batch_per_gpu <= 0 or a.global_batch < local_step_batch or a.global_batch % local_step_batch:
        raise ValueError(
            "global-batch must be a positive multiple of world-size * micro-batch-per-gpu"
        )
    if a.max_steps <= 0 or a.save_every <= 0 or a.progress_every <= 0:
        raise ValueError("max-steps, save-every and progress-every must be positive")
    validate_lr_target(a)
    validate_diagnostic_mode(a)
    if a.lr_min_factor < 0 or a.lr_max_factor <= 0 or a.lr_min_factor > a.lr_max_factor:
        raise ValueError("Invalid LR factors")
    if not 0 <= a.cfg_dropout_rate < 1:
        raise ValueError("cfg-dropout-rate must be in [0,1)")
    accumulation = a.global_batch // local_step_batch
    if a.variant == "qwen_external" and not a.qwen:
        raise ValueError("qwen_external requires --qwen")
    if a.micro_batch_per_gpu > 1 and a.sampling != "task_episode":
        raise ValueError("micro-batch-per-gpu > 1 requires task_episode sampling for equal-length dense packs")
    if a.training_protocol in ("efficiency10", "task_diversity") and a.sampling != "task_episode":
        raise ValueError(f"{a.training_protocol} requires task_episode sampling to avoid duration bias")
    dataset = RoboDojoDataset(
        a.data, a.stats, seed=a.seed, smoke=a.smoke,
        max_episodes=2 if a.smoke else 0, protocol=a.training_protocol,
        subset_manifest=a.subset_manifest or None, episodes_per_task=a.episodes_per_task,
        video_frames=a.video_frames, video_frame_stride=a.video_frame_stride,
        image_augmentation=a.image_augmentation, action_representation=a.action_representation)
    old = read_json(a.resume / "run.json") if a.resume else None
    metadata = {**vars(a), "output": str(a.output), "resume": str(a.resume) if a.resume else None,
                "contract": dataset.contract, "action_representation": dataset.action_representation,
                "action_dim": dataset.action_dim, "source_action_dim": dataset.source_action_dim,
                "data_revision": dataset.stats.get("data_revision"),
                "fps": 25, "domain_id": 31, "action_steps": 32,
                "world_size": world, "grad_accumulation": accumulation,
                "stats_sha256": fingerprint(a.stats), "stats_data": read_json(a.stats),
                "initialization": "official_base_backbone_fresh_action_heads",
                "paper_pt_init_provenance_verified": False,
                "vision_loss_scale": 10.0, "action_loss_weight": 10.0,
                "encode_exact_durations": [33] if a.video_frames == 33 else None,
                "max_num_tokens_after_packing": -1 if a.video_frames == 33 else None,
                "source_commit": source_commit(a.source),
                "framework_commit": source_commit(Path(a.source)/"third_party/cosmos-framework"),
                "integration_code": integration_provenance(),
                "training_protocol": dataset.protocol,
                "subset_manifest": str(dataset.subset_manifest_path) if dataset.subset_manifest_path else None,
                "subset_manifest_sha256": dataset.subset_manifest_sha256,
                "selected_episode_ids": dataset.selected_episode_ids,
                "efficiency_tasks": dataset.efficiency_tasks,
                "training_task_count": len(dataset.task_episode_ranges),
                "training_task_indices": sorted(dataset.task_episode_ranges),
                "evaluation_task_indices": dataset.evaluation_task_indices,
                "task_diversity_experiment": dataset.experiment,
                "lr_extension_start_step": a.lr_cycle_steps if a.lr_extension in ("constant_floor", "constant_floor_full_run") else None,
                "action_normalization": dataset.stats.get("action_normalization", "quantile"),
                "training_episodes": len(dataset.selected), "training_windows": len(dataset),
                "training_frames": sum(int(ep["length"]) for ep in dataset.selected),
                "wandb_run_id": (old or {}).get("wandb_run_id") or uuid.uuid4().hex[:12]}
    if old:
        validate_resume_contract(old, metadata)
    # One run identity across ranks, persisted into every checkpoint.
    run_id = [metadata["wandb_run_id"] if rank == 0 else None]
    dist.broadcast_object_list(run_id, src=0)
    metadata["wandb_run_id"] = run_id[0]
    def initialize_tracking():
        global TRACKER
        from tracking import TrainingTracker
        a.output.mkdir(parents=True, exist_ok=True)
        if not a.resume and (a.output / "run.json").exists():
            raise FileExistsError("Output already has a run; choose a new directory or --resume")
        TRACKER = TrainingTracker(a, metadata)
        (a.output / "run.json").write_text(json.dumps(metadata, indent=2)+"\n")
        print(f"[DATA] protocol={dataset.protocol} episodes={len(dataset.selected)} "
              f"windows={len(dataset)} normalization={metadata['action_normalization']}", flush=True)
        print("[MODEL] Loading base weights and preparing optimizer; training ETA starts after initialization", flush=True)
        if a.diagnostic_no_checkpoints:
            print('[DIAGNOSTIC] Short fresh run: checkpoints intentionally disabled', flush=True)
    on_rank_zero(initialize_tracking)
    if a.sampling == "task_episode" and a.micro_batch_per_gpu > 1:
        sampler = TaskEpisodeBalancedGroupedSampler(
            dataset, group_size=a.micro_batch_per_gpu,
            num_replicas=world, rank=rank, seed=a.seed, drop_last=True)
    elif a.sampling == "task_episode":
        sampler = TaskEpisodeBalancedSampler(
            dataset, num_replicas=world, rank=rank, seed=a.seed, drop_last=True)
    else:
        sampler = ResumeDistributedSampler(dataset, num_replicas=world, rank=rank,
                                           seed=a.seed, drop_last=True)
    data_timeout = float(os.environ.get('COSMOS_DATALOADER_TIMEOUT', '0'))
    if data_timeout < 0:
        raise ValueError('COSMOS_DATALOADER_TIMEOUT must not be negative')
    loader = DataLoader(dataset, batch_size=1, sampler=sampler, num_workers=a.workers,
                        pin_memory=True, persistent_workers=a.workers > 0,
                        timeout=data_timeout if a.workers > 0 else 0)
    if len(loader) == 0:
        raise ValueError("Too few dataset windows for this world size")
    # All ranks/arms initialize common backbone and fresh heads with the SAME seed.
    set_seed(a.seed)
    from models import RoboDojoWAM, build_optimizers, sync_and_clip
    model = RoboDojoWAM(variant=a.variant, checkpoint=a.base, processor=a.processor,
                        vae=a.vae, qwen_path=a.qwen, source_root=a.source,
                        condition_tokens=a.condition_tokens, training=True,
                        video_frames=a.video_frames, video_frame_stride=a.video_frame_stride,
                        enable_ema=a.ema, use_ema_for_inference=a.ema,
                        prompt_format=a.prompt_format,
                        activation_checkpointing=a.activation_checkpointing,
                        local_batch_size=a.micro_batch_per_gpu, action_dim=dataset.action_dim)
    optimizers = build_optimizers(model, a.learning_rate, a.weight_decay, a.action_head_lr_multiplier)
    start_step = 0
    if a.resume:
        if rank == 0:
            print(f"[RESUME] Restoring model + optimizer from {a.resume}", flush=True)
        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
        state, opt = get_state_dict(model, optimizers)
        payload = {"model": state, "optimizer": opt}
        dcp.load(payload, checkpoint_id=a.resume)
        set_state_dict(model, optimizers, model_state_dict=payload["model"], optim_state_dict=payload["optimizer"])
        for optimizer in optimizers:
            for group in optimizer.param_groups:
                multiplier = float(group.get("lr_multiplier", group["lr"] / a.learning_rate))
                group.setdefault("lr_multiplier", multiplier)
                group.setdefault("recipe_lr", a.learning_rate * multiplier)
        start_step = int(old["step"])
        if rank == 0:
            print(f"[RESUME] Restored step={start_step}; next={start_step+1}; target={a.max_steps}", flush=True)
    micro_seen = start_step * accumulation
    epoch, offset = sampler.seek(micro_seen * a.micro_batch_per_gpu)
    iterator = iter(loader)
    if rank == 0 and a.resume:
        print(f"[RESUME DATA] epoch={epoch} offset={offset}; skipped indices without decoding history", flush=True)
    model.train()
    for optimizer in optimizers:
        optimizer.zero_grad(set_to_none=True)
    last_batch = None
    diagnostic_timeout = float(os.environ.get('COSMOS_STALL_DIAGNOSTICS_SECONDS', '0'))
    if diagnostic_timeout > 0:
        from hang_diagnostics import HangDiagnostics
        DIAGNOSTIC = HangDiagnostics(a.output, rank, diagnostic_timeout)
        print(f'[DIAGNOSTICS] rank={rank} stall_seconds={diagnostic_timeout:g} '
              f'data_timeout={data_timeout:g} output={DIAGNOSTIC.path}', flush=True)

    def phase(value):
        if DIAGNOSTIC:
            DIAGNOSTIC.mark(value)

    if rank == 0:
        from tracking import StepProgress
        PROGRESS = StepProgress(a.max_steps, initial=start_step, every=a.progress_every,
                                save_every=a.save_every)
    for step in range(start_step + 1, a.max_steps + 1):
        phase(f'step={step} learning_rate')
        started = time.monotonic()
        lr, action_lr = apply_learning_rate(optimizers, learning_rate_factor(a, step-1))
        sums = torch.zeros(3, device="cuda")
        for micro in range(accumulation):
            phase(f'step={step} micro={micro} data_loading')
            parts = []
            for sample_index in range(a.micro_batch_per_gpu):
                phase(f'step={step} micro={micro} data_loading sample={sample_index+1}/{a.micro_batch_per_gpu}')
                try:
                    parts.append(next(iterator))
                except StopIteration:
                    epoch += 1
                    sampler.set_epoch(epoch)
                    iterator = iter(loader)
                    parts.append(next(iterator))
            batch = merge_singleton_batches(parts)
            # Replayable noise/dropout without storing global RNG state in DCP.
            set_seed(a.seed + (step-1)*a.global_batch
                     + micro*world*a.micro_batch_per_gpu + rank*a.micro_batch_per_gpu)
            # The Ampere dense fallback needs identical token geometry inside
            # a local batch. Apply CFG dropout per local batch (same marginal
            # probability) so a homogeneous task prompt remains homogeneous.
            if a.cfg_dropout_rate and random.random() < a.cfg_dropout_rate:
                batch["prompts"] = [""] * len(batch["prompts"])
            phase(f'step={step} micro={micro} forward')
            aux, loss = model(batch, iteration=step)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at step={step}")
            phase(f'step={step} micro={micro} backward')
            (loss / accumulation).backward()
            sums += torch.stack([loss.detach(), aux["flow_matching_loss_vision"].detach(),
                                  aux["flow_matching_loss_action"].detach()]).float()
            last_batch = batch
        phase(f'step={step} gradient_sync_and_clip')
        norm = sync_and_clip(model)
        phase(f'step={step} optimizer_and_ema')
        model.cosmos.on_before_optimizer_step(optimizers[0], None, iteration=step-1)
        for optimizer in optimizers:
            optimizer.step()
        model.cosmos.on_before_zero_grad(optimizers[0], None, iteration=step-1)
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        phase(f'step={step} loss_reduce_and_cuda_sync')
        dist.all_reduce(sums)
        sums /= world * accumulation
        # Synchronize CUDA before wall-time measurement; use the slowest rank.
        torch.cuda.synchronize()
        seconds = torch.tensor(time.monotonic()-started, device="cuda", dtype=torch.float64)
        dist.all_reduce(seconds, op=dist.ReduceOp.MAX)
        record = dict(step=step, loss=float(sums[0]), video_loss=float(sums[1]),
                      action_loss=float(sums[2]), grad_norm=float(norm),
                      seconds=float(seconds), lr=lr, action_head_lr=action_lr,
                      lr_factor=learning_rate_factor(a, step-1),
                      max_memory_gib=torch.cuda.max_memory_allocated()/2**30,
                      samples_per_second=a.global_batch/max(float(seconds), 1e-9),
                      epochs_equivalent=step*a.global_batch/len(dataset), checkpoint_seconds=0.)
        if should_save_checkpoint(a, step):
            phase(f'step={step} checkpoint')
            if rank == 0:
                print(f"[CHECKPOINT] Saving step {step}; all ranks participate", flush=True)
            save_started = time.monotonic()
            checkpoint(model, optimizers, a.output, step, metadata)
            record["checkpoint_seconds"] = time.monotonic()-save_started
        def log_update():
            PROGRESS.update(record)
            with (a.output / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(record)+"\n")
            TRACKER.log(record)
        phase(f'step={step} log_update')
        on_rank_zero(log_update)
    if a.sample_after and last_batch is not None:
        model.eval()
        # Never send GT future video or actions to the deployment sampler.
        last_batch["actions"].zero_()
        for camera in ("cam_high", "cam_left_wrist", "cam_right_wrist"):
            v = last_batch[f"video_{camera}"]
            v[:, 1:] = v[:, :1]
        result = model.sample(last_batch, seed=a.seed, steps=a.denoise_steps)
        if rank == 0:
            with torch.no_grad():
                result["decoded_video"] = [model.cosmos.decode(x).detach() for x in result["vision"]]
            save_sample(result, a.output / "sample.pt")
    dist.barrier()
    if rank == 0 and a.diagnostic_no_checkpoints:
        print(f'[DIAGNOSTIC COMPLETE] completed_steps={a.max_steps} no_checkpoint=1', flush=True)


def save_sample(result, path):
    # Tensor-only debug artifact; offline prediction is not a closed-loop success rate.
    tensors = {k: [x.detach().cpu() for x in value] for k, value in result.items()
               if isinstance(value, list) and value and all(torch.is_tensor(x) for x in value)}
    if not all(torch.isfinite(x).all() for values in tensors.values() for x in values):
        raise FloatingPointError("Non-finite sampled video/action")
    torch.save(tensors, path)
    if tensors.get("decoded_video"):
        import imageio.v3 as iio
        video = tensors["decoded_video"][0][0].float().add(1).mul(127.5).clamp(0,255)
        video = video.permute(1,2,3,0).numpy().astype(np.uint8)
        iio.imwrite(path.with_suffix(".mp4"), video, fps=6.25)


if __name__ == "__main__":
    exit_code = 1
    try:
        main()
        exit_code = 0
    finally:
        try:
            if PROGRESS:
                PROGRESS.close()
            if TRACKER:
                TRACKER.finish(exit_code=exit_code)
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()
