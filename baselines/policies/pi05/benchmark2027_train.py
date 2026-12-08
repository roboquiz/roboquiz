"""Opt-in EE20 launcher for XPolicyLab's native OpenPI/JAX trainer.

One Python process per node. This launcher never uses torchrun or the historical
./workspace environment. --dry-run only inspects configuration and metadata.
"""
from __future__ import annotations
import argparse
import dataclasses
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import time

POLICY = Path(__file__).resolve().parent
XPL = POLICY.parents[1]
BENCH = XPL.parent
SOURCE = POLICY / "openpi"
sys.path[:0] = [str(SOURCE / "src"), str(SOURCE / "packages/openpi-client/src"), str(BENCH)]
PROFILES = ("official26", "curated25_v4", "mix24_sdk_v1")
OUTPUT = Path("./checkpoints/training")
RUNTIME = Path("./runs")


def git(*args, root=XPL):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def build_config(args):
    from openpi.training import config as cfg
    from openpi.policies import joint14_policy
    format_name = os.environ.get("OPENPI_DATA_FORMAT", "benchmark2027_ee20")
    joint14 = format_name == "benchmark2027_joint14"
    if format_name not in ("benchmark2027_ee20", "benchmark2027_joint14"):
        raise ValueError("Unknown native Pi05 prepared-data format")
    action_type = "joint" if joint14 else "ee"
    if args.action_type != action_type or args.env_cfg_type != "arx_x5" or args.seed != 0:
        raise ValueError(f"Registered Pi05 recipe requires arx_x5 / {action_type} / seed0")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run_id):
        raise ValueError("Run identity must be one safe directory component")
    profile = (os.environ.get("OPENPI_JOINT14_PROFILE", joint14_policy.CHUNK_QUANTILE_PROFILE) if joint14
               else os.environ.get("OPENPI_EE20_PROFILE", "official26"))
    if joint14 and profile not in joint14_policy.PROFILES:
        raise ValueError("Unknown joint14 normalization profile")
    if not joint14 and profile not in PROFILES:
        raise ValueError("Unknown EE20 population")
    base = cfg.get_config("pi05_" + profile)
    # Guard common old-wrapper overrides rather than silently ignoring them.
    forbidden = ("OPENPI_RESUME", "OPENPI_OVERWRITE")
    if any(os.environ.get(k, "0").lower() not in ("", "0", "false") for k in forbidden):
        raise ValueError("Use OPENPI_RESUME_CHECKPOINT with a new run identity; overwrite is forbidden")
    mode = os.environ.get("OPENPI_CHECKPOINT_MODE", "full" if joint14 else "model_only")
    if mode not in ("full", "model_only") or (mode == "full" and not joint14):
        raise ValueError("Full-state persistence is currently qualified only for joint14")
    full_state = mode == "full"
    if os.environ.get("OPENPI_SAVE_FULL_STATE", "0").lower() not in ("", "0", "false") and not full_state:
        raise ValueError("OPENPI_SAVE_FULL_STATE conflicts with model_only mode")
    resume_checkpoint = os.environ.get("OPENPI_RESUME_CHECKPOINT") or None
    if resume_checkpoint:
        if not full_state:
            raise ValueError("Model-only weights cannot provide exact optimizer resume")
        from openpi.training.full_state import FORMAT
        resume_checkpoint = str(Path(resume_checkpoint).resolve())
        manifest = json.loads((Path(resume_checkpoint)/"resume_manifest.json").read_text())
        if manifest.get("format") != FORMAT or not manifest.get("optimizer_resume_supported"):
            raise ValueError("Resume input is not a committed complete training checkpoint")
    if int(os.environ.get("OPENPI_SAVE_INTERVAL", "5000")) != 5000:
        raise ValueError("EE20 saves every 5000 completed optimizer updates")
    if int(os.environ.get("OPENPI_GLOBAL_BATCH", "256")) != 256:
        raise ValueError("Pre-registered global batch is 256")
    if os.environ.get("OPENPI_ROOT") and Path(os.environ["OPENPI_ROOT"]).resolve() != SOURCE.resolve():
        raise ValueError("Stale external OpenPI source root")
    nodes = int(os.environ.get("NNODES", os.environ.get("WORLD_SIZE", "1")))
    rank = int(os.environ.get("NODE_RANK", os.environ.get("RANK", "0")))
    if nodes < 1 or not 0 <= rank < nodes or 256 % nodes:
        raise ValueError("Invalid per-node topology/global batch")
    if full_state and nodes != 1:
        raise ValueError("Full data-state restore currently supports one JAX process / eight GPUs")
    root = OUTPUT / args.run_id
    runtime = RUNTIME / args.run_id
    value = dataclasses.replace(
        base, exp_name=args.run_id, checkpoint_dir_override=str(root / "checkpoints"),
        model_only_runtime_cache=str(runtime / "model_export"),
        source_snapshot=str(runtime / "source.tar"),
        full_state_checkpoints=full_state, resume_checkpoint=resume_checkpoint,
        num_workers=int(os.environ.get("OPENPI_NUM_WORKERS", str(base.num_workers))),
        loader_batch_size=int(os.environ["OPENPI_LOADER_BATCH_SIZE"]) if "OPENPI_LOADER_BATCH_SIZE" in os.environ else base.loader_batch_size,
        fsdp_devices=int(os.environ.get("OPENPI_FSDP_DEVICES", "8")),
        log_interval=10,
    )
    if value.fsdp_devices < 1 or (nodes * 8) % value.fsdp_devices:
        raise ValueError("FSDP devices must divide the intended 8-GPU/node topology")
    weights = Path(value.weight_loader.params_path)
    if not (weights / "_METADATA").is_file():
        raise FileNotFoundError(f"Original robotic Pi05 params missing: {weights}")
    data = value.data.create(value.assets_dirs, value.model)
    info = json.loads((Path(data.dataset_root) / "meta/info.json").read_text())
    stats_file = (Path(joint14_policy.stats_path(profile)) if joint14 else
                  Path(data.dataset_root) / (
                      "meta/consumption_stats_ee20_affine.v1.json"
                      if profile == "mix24_sdk_v1" else "meta/stats.json"))
    identity = dict(
        source_commit=git("rev-parse", "HEAD"), branch=git("branch", "--show-current"),
        robodojo_commit=git("rev-parse", "HEAD", root=BENCH),
        source_root=str(SOURCE), native_entry=str(SOURCE / "scripts/train.py"),
        python=sys.executable, environment=sys.prefix, dataset=data.dataset_root,
        data_info_sha256=hashlib.sha256((Path(data.dataset_root)/"meta/info.json").read_bytes()).hexdigest(),
        data_stats_path=str(stats_file),
        data_stats_sha256=hashlib.sha256(stats_file.read_bytes()).hexdigest(),
        action_contract=("joint14_applied_target_delta12_internal_gripper_absolute"
                         if joint14 else "EE20_absolute_column_major_rot6D"),
        physical_action_dim=value.model.physical_action_dim,
        internal_action_dim=value.model.action_dim,
        max_token_len=value.model.max_token_len,
        profile=profile,
        normalization="q01_q99" if data.use_quantile_norm else "mean_std",
        episodes=info["total_episodes"], frames=info["total_frames"],
        held_out=False, init_params=str(weights),
        base_metadata_sha256=hashlib.sha256((weights/"_METADATA").read_bytes()).hexdigest(),
        nodes=nodes, node_rank=rank, GPUs_per_node=8, global_batch=256,
        local_batch=256//nodes, fsdp_devices=value.fsdp_devices,
        data_loader_workers_per_process=value.num_workers,
        data_loader_batch_size=value.loader_batch_size or 256//nodes,
        data_loader_prefetch_factor=2 if value.num_workers else None,
        cache_window_columns=data.cache_window_columns,
        optimizer_updates=value.num_train_steps, save_interval=5000,
        ema_decay=value.ema_decay,
        checkpoint_parameter_set="ema" if value.ema_decay is not None else "raw",
        training_image_augmentation=bool(value.model.image_augmentation),
        inference_image_augmentation=False,
        checkpoint_steps=list(range(5000,60001,5000)),
        checkpoint_root=str(value.checkpoint_dir), runtime=str(runtime),
        estimated_model_only_checkpoint_GB=13.5,
        estimated_native_training_state_GB=54 if full_state else 0,
        checkpoint_plus_temporary_budget_GB=1200 if full_state else 200,
        checkpoint_persistence="full_state_plus_ema_inference" if full_state else "model_only",
        optimizer_resume_supported=full_state, model_only_inference_checkpoint=True,
        resume_checkpoint_root=str(root/"resume_checkpoints") if full_state else None,
        resumed_from=resume_checkpoint,
        training_started=False,
    )
    return value, identity


def freeze_source(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Native trainer and deployment support, never checkpoints/data/env/cache.
    with tarfile.open(path, "x") as archive:
        for relative in ("policy/Pi_05", "utils", "model_template.py", "setup_policy_server.py"):
            src = XPL / relative
            def keep(info):
                parts = Path(info.name).parts
                if any(p in ("checkpoints", ".venv", ".git", "__pycache__", ".pytest_cache") for p in parts):
                    return None
                return info
            archive.add(src, arcname=relative, filter=keep)


def main(argv=None):
    parser = argparse.ArgumentParser(__doc__)
    for name in ("bench_name", "run_id", "env_cfg_type", "action_type"):
        parser.add_argument(name)
    parser.add_argument("seed", type=int)
    parser.add_argument("gpu_id")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    dry_run = args.dry_run or os.environ.get("OPENPI_DRY_RUN") == "1"
    if not dry_run:
        from benchmark2027_runtime import ensure_bootstrap
        rank = os.environ.get("NODE_RANK", os.environ.get("RANK", "0"))
        ensure_bootstrap(RUNTIME / args.run_id / "numerics" / f"node_{rank}")
    config, identity = build_config(args)
    if dry_run:
        print(json.dumps(identity, indent=2))
        return
    env = Path(sys.prefix).resolve()
    if env != Path("./runs"):
        raise RuntimeError("Use the independent pi05_xpolicylab_gpu uv environment")
    if git("status", "--porcelain", "--", "policy/Pi_05", "utils", "model_template.py", "setup_policy_server.py"):
        raise RuntimeError("Commit the reviewed source before formal execution")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import jax
    nodes, rank = identity["nodes"], identity["node_rank"]
    if nodes > 1:
        coordinator = os.environ.get("JAX_COORDINATOR_ADDRESS")
        if not coordinator:
            host = os.environ.get("MASTER_ADDR")
            if not host:
                raise ValueError("Multi-node JAX needs MASTER_ADDR/JAX_COORDINATOR_ADDRESS")
            coordinator = f"{host}:{os.environ.get('MASTER_PORT', '12355')}"
        # Explicit topology avoids scheduler autodetection and is initialized
        # before the first backend/device query. RDMA/NCCL env comes from job.
        jax.distributed.initialize(coordinator_address=coordinator,
                                   num_processes=nodes, process_id=rank,
                                   local_device_ids=list(range(8)),
                                   initialization_timeout=300)
    devices = jax.local_devices()
    if len(devices) != 8 or any(d.platform != "gpu" for d in devices):
        raise RuntimeError(f"Expected eight visible GPUs per node, got {devices}")
    runtime = Path(identity["runtime"])
    from benchmark2027_runtime import library_identity, write_new
    numerical_identity = library_identity()
    write_new(Path(os.environ["PI05_NUMERICS_DIR"]) / "runtime_identity.json", numerical_identity)
    identity["numerical_runtime"] = numerical_identity
    identity["numerical_mode"] = os.environ["PI05_NUMERICS_MODE"]
    from jax.experimental import multihost_utils
    import numpy as np
    status=np.int32(0)
    if rank == 0:
        try:
            runtime.mkdir(parents=True, exist_ok=True)
            Path(config.checkpoint_dir).parent.mkdir(parents=True, exist_ok=False)
            freeze_source(config.source_snapshot)
            (runtime/"run_identity.json").write_text(json.dumps(identity, indent=2))
        except Exception:
            import traceback
            print(traceback.format_exc(),file=sys.stderr)
            status=np.int32(1)
    if int(multihost_utils.broadcast_one_to_all(status)):
        raise RuntimeError("Fresh run identity/source snapshot failed; inspect rank-zero stderr")
    multihost_utils.sync_global_devices("ee20-source-frozen")
    os.environ["SOURCE_COMMIT"] = identity["source_commit"]
    # Node-local caches prevent parquet/JAX cache lock contention.
    cache = Path(os.environ.get("OPENPI_LOCAL_CACHE_ROOT", f"/tmp/pi05-ee20-{args.run_id}-{rank}"))
    for key, part in (("HF_DATASETS_CACHE","hf"), ("JAX_COMPILATION_CACHE_DIR","jax")):
        target=cache/part
        target.mkdir(parents=True, exist_ok=True)
        os.environ[key]=str(target)
    # Import native training only after distributed initialization.
    spec = importlib.util.spec_from_file_location("xpl_native_openpi_train", SOURCE/"scripts/train.py")
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    native.main(config)


if __name__ == "__main__":
    main()
