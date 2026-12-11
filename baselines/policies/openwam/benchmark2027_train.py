"""Launch native OpenWAM on Benchmark2027 LeRobot-v3 EE20; supports metadata-only dry-run."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys


def prepare_launch(args, environ=None):
    env = dict(os.environ if environ is None else environ)
    policy = Path(__file__).resolve().parent
    root = Path(env.get("OPENWAM_ROOT", policy / "OpenWAM")).resolve()
    if not (root / "scripts/train.py").is_file():
        raise ValueError(f"Missing native OpenWAM trainer: {root}")
    def git_commit(directory):
        result = subprocess.run(["git", "-C", str(directory), "rev-parse", "HEAD"],
                                capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else None
    source_commit = git_commit(root)
    declared = env.get("SOURCE_COMMIT")
    if source_commit and declared and declared != source_commit:
        raise ValueError("SOURCE_COMMIT does not match the actual OpenWAM source")
    source_commit = source_commit or declared
    if not source_commit:
        raise ValueError("A frozen source snapshot requires its verified SOURCE_COMMIT")
    robodojo_commit = git_commit(policy.parents[2]) or env.get("ROBODOJO_SOURCE_COMMIT")
    dataset = Path(env["OPENWAM_DATASET_DIR"]).absolute()
    stats = Path(env["OPENWAM_NORMALIZATION_STATS_PATH"]).resolve()
    output = Path(env["OPENWAM_OUTPUT_DIR"])
    canonical = Path("./checkpoints/training").resolve()
    if not output.is_absolute() or not output.resolve().is_relative_to(canonical):
        raise ValueError(f"OPENWAM_OUTPUT_DIR must be inside {canonical}")
    output = output.resolve()
    resume_source = env.get("OPENWAM_RESUME_CKPT_PATH")
    if resume_source:
        resume_source = Path(resume_source).resolve()
        if resume_source != output or not output.is_dir():
            raise ValueError("Exact resume must reuse the existing OPENWAM_OUTPUT_DIR")
        if env.get("OPENWAM_FINETUNE_CKPT_PATH"):
            raise ValueError("Set only OPENWAM_RESUME_CKPT_PATH for exact resume")
    elif output.exists():
        raise FileExistsError(f"Native output already exists: {output}")
    if args.env_cfg_type != "arx_x5" or args.action_type != "ee":
        raise ValueError("Benchmark2027 EE20 supports arx_x5 / ee")
    gpu_ids = args.gpu_id.split(",")
    local_gpus = args.num_gpus or len(gpu_ids)
    if local_gpus != len(gpu_ids) or len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError("num_gpus must match the distinct gpu_id list")
    nnodes = int(env.get("NNODES", env.get("HOST_NUM", "1")))
    rank = int(env.get("NODE_RANK", env.get("RANK", "0")))
    if not 0 <= rank < nnodes:
        raise ValueError("NODE_RANK is out of range")
    if nnodes > 1 and not env.get("MASTER_ADDR"):
        raise ValueError("Multi-node launch requires MASTER_ADDR")
    config_dir = Path(env.get("OPENWAM_TRAIN_CONFIG_PATH", root / "configs")).resolve()
    config_name = env.get("OPENWAM_TRAIN_CONFIG_NAME", "benchmark2027_openwam_ee20_16gpu")
    quote = lambda value: json.dumps(str(value))
    overrides = [
        f"dataloader.dataset_dir={quote(dataset)}",
        f"dataloader.normalization_stats_path={quote(stats)}",
        f"training.output_path={quote(output)}",
        f"project.output_dir={quote(output.parent / 'hydra')}",
        f"project.seed={args.seed}",
    ]
    if resume_source:
        overrides.extend(("training.finetune_ckpt_path=null", f"training.resume_ckpt_path={quote(resume_source)}"))
    elif env.get("OPENWAM_FINETUNE_CKPT_PATH"):
        overrides.append(f"training.finetune_ckpt_path={quote(env['OPENWAM_FINETUNE_CKPT_PATH'])}")
    overrides.extend(shlex.split(env.get("OPENWAM_TRAIN_OVERRIDES", "")))
    sys.path.insert(0, str(root))
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    import openwam
    if not Path(openwam.__file__).resolve().is_relative_to(root):
        raise RuntimeError(f"Wrong openwam import: {openwam.__file__}")
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        cfg = compose(config_name=config_name, overrides=overrides)
    data = OmegaConf.to_container(cfg.dataloader, resolve=True)
    t = cfg.training
    is_resumable = config_name == "benchmark2027_openwam_ee20_sdk_single8_resumable"
    is_sdk_single8 = config_name == "benchmark2027_openwam_ee20_sdk_single8" or is_resumable
    if resume_source and not is_resumable:
        raise ValueError("Exact resume requires the resumable SDK single-node profile")
    expected = {
        "max_steps": 60000,
        "effective_batch_size": 128 if is_resumable else 256, "save_steps": 5000,
        "save_full_states_for_resume": is_resumable, "keep_last_k_ckpts": 12,
        "strict_action_mask": True, "continuity_diagnostics": True,
        "exact_output_path": True, "zero_stage": 2, "mixed_precision": "bf16",
    }
    if is_sdk_single8:
        expected["step_unit"] = "optimizer"
        if is_resumable:
            expected["deterministic_sample_rng"] = True
        if nnodes != 1 or local_gpus != 8:
            raise ValueError("SDK single-node profile requires exactly one node x eight GPUs")
        if int(t.batch_size) <= 0 or int(t.gradient_accumulation_steps) <= 0:
            raise ValueError("Positive microbatch and accumulation required")
    else:
        expected["batch_size"] = 16
        expected["gradient_accumulation_steps"] = 1
    for key, value in expected.items():
        if t.get(key) != value:
            raise ValueError(f"Training contract mismatch {key}: {t.get(key)!r} != {value!r}")
    actual_batch = int(t.batch_size) * int(t.gradient_accumulation_steps) * nnodes * local_gpus
    if actual_batch != int(t.effective_batch_size):
        raise ValueError(f"Effective batch mismatch: {actual_batch} != {t.effective_batch_size}")
    required_reader = "benchmark2027_sdk_ee20" if is_sdk_single8 else "benchmark2027_ee20"
    if data["type"] != required_reader or data.get("split") != "train":
        raise ValueError("Expected the selected EE20 reader in the training split")
    expected_jitter = dict(enabled=True, brightness=0.2, contrast=0.2, saturation=0.2, hue=0.0)
    jitter = data.get("color_jitter", {})
    if any(jitter.get(key) != value for key, value in expected_jitter.items()):
        raise ValueError("Color jitter must match the released RoboDojo recipe")
    if Path(data["dataset_dir"]).absolute() != dataset or Path(data["normalization_stats_path"]).resolve() != stats:
        raise ValueError("Select dataset/stats through their explicit environment variables")
    if Path(t.output_path).resolve() != output:
        raise ValueError("Select output through OPENWAM_OUTPUT_DIR")
    from openwam.train.utils.checkpointing import find_latest_accel_state
    resume_state = find_latest_accel_state(str(resume_source)) if resume_source else None
    if resume_source:
        if Path(t.resume_ckpt_path).resolve() != resume_source or t.finetune_ckpt_path is not None:
            raise ValueError("Resume source or finetune override mismatch")
        if resume_state is None:
            raise FileNotFoundError(f"No complete accel_state_step_* in {resume_source}")
        foundation = None
        foundation_exists = False
    else:
        if t.resume_ckpt_path is not None:
            raise ValueError("Select resume through OPENWAM_RESUME_CKPT_PATH")
        foundation = Path(t.finetune_ckpt_path).resolve()
        foundation_exists = (foundation / "checkpoint_step_154000.safetensors").is_file()
        if not foundation_exists and env.get("OPENWAM_DRY_RUN") != "1":
            raise FileNotFoundError("Missing robotic-pretrained Foundation step154000; restore and verify it before training")
    from openwam.dataloader.registry import build_dataset
    reader = build_dataset(data)
    if reader._color_jitter is None:
        raise RuntimeError("Configured color augmentation did not reach the native reader")
    info = json.loads((dataset / "meta/info.json").read_text())
    if info["codebase_version"] != "v3.0" or info["fps"] != 25:
        raise ValueError("Expected LeRobot v3.0 at 25 Hz")
    env.update({
        "SOURCE_COMMIT": source_commit,
        "ROBODOJO_SOURCE_COMMIT": robodojo_commit or "",
        "CUDA_VISIBLE_DEVICES": args.gpu_id, "NPROC_PER_NODE": str(local_gpus),
        "NNODES": str(nnodes), "NODE_RANK": str(rank),
        "MASTER_ADDR": env.get("MASTER_ADDR", "127.0.0.1"),
        "MASTER_PORT": env.get("MASTER_PORT", "23456"),
        "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": str(root) + os.pathsep + str(policy.parents[2]),
        "PATH": str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", ""),
    })
    if nnodes > 1:
        env.setdefault("NCCL_IB_DISABLE", "0")
        env.setdefault("NCCL_NET", "IB")
    cuda = Path(sys.prefix) / "cuda-12.8"
    if cuda.is_dir():
        env["CUDA_HOME"] = str(cuda)
        env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + str(cuda / "bin") + os.pathsep + env["PATH"]
    command = [
        "bash", str(root / "scripts/train.sh"),
        f"--config-path={config_dir}", f"--config-name={config_name}", *overrides,
        f"hydra.run.dir={output.parent / 'hydra' / ('node_' + str(rank))}",
    ]
    import torch
    if env.get("OPENWAM_DRY_RUN") != "1":
        os.environ.update({k: env[k] for k in ("CUDA_HOME", "PATH") if k in env})
        import accelerate
        import deepspeed
        if torch.__version__ != "2.7.1+cu128" or torch.version.cuda != "12.8":
            raise RuntimeError("Training requires the dedicated torch 2.7.1+cu128 environment")
        if not torch.cuda.is_available() or torch.cuda.device_count() != local_gpus:
            raise RuntimeError("Training requires the requested visible CUDA GPUs")
    plan = dict(
        status="PASS" if (foundation_exists or resume_state) else "PASS_WITH_TRAINING_BLOCKER", mode="dry_run" if env.get("OPENWAM_DRY_RUN") == "1" else "launch",
        source_root=str(root), source_commit=source_commit, robodojo_source_commit=robodojo_commit,
        openwam_file=openwam.__file__, python=sys.executable,
        dataset=str(dataset), normalization_stats=str(stats),
        episodes=len(reader._eps_df), frames=info["total_frames"], windows=len(reader),
        physical_action_dim=20, internal_action_dim=reader.action_dim,
        coordinate_frame="per_arm_robot_base", action_representation="absolute_column_major_rot6d",
        nnodes=nnodes, gpus_per_node=local_gpus, effective_batch=actual_batch,
        microbatch_per_gpu=int(t.batch_size), gradient_accumulation_steps=int(t.gradient_accumulation_steps),
        step_unit=t.get("step_unit", "micro"), optimizer_updates=60000 if is_sdk_single8 else None,
        color_jitter=jitter, color_jitter_active_in_reader=True,
        augmentation_train_only=True,
        whole_layer_recompute=bool(t.use_gradient_checkpointing),
        mixed_attention_recompute=bool(cfg.model.architecture.get("mot_checkpoint_mixed_attn", True)),
        initialize_model_on_cpu=bool(t.initialize_model_on_cpu),
        checkpoint_steps=list(range(5000, 60001, 5000)), output_path=str(output),
        native_command=command, model_only_inference_checkpoint=True,
        optimizer_resume_supported=is_resumable, full_state_persistence_configured=is_resumable,
        deterministic_sample_rng=bool(t.get("deterministic_sample_rng", False)),
        resume_source=str(resume_source) if resume_source else None, resume_state=resume_state,
        foundation=str(foundation) if foundation else None,
        foundation_weight_exists=foundation_exists, foundation_strict_load="NOT_RUN",
        training_blockers=[] if (foundation_exists or resume_state) else ["missing_foundation_step154000"],
        torch=torch.__version__, cuda_build=torch.version.cuda,
        gpu_qualification="NOT_RUN", training_started=False,
    )
    return plan, command, env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bench_name", "ckpt_name", "env_cfg_type", "action_type"):
        parser.add_argument(name)
    parser.add_argument("seed", type=int)
    parser.add_argument("gpu_id")
    parser.add_argument("num_gpus", type=int, nargs="?")
    args = parser.parse_args()
    plan, command, env = prepare_launch(args)
    print(json.dumps(plan), flush=True)
    if env.get("OPENWAM_DRY_RUN") == "1":
        return
    os.chdir(plan["source_root"])
    os.execvpe(command[0], command, env)


if __name__ == "__main__":
    main()
