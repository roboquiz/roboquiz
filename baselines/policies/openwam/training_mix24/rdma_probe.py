"""24-rank IB collective and cross-node input identity probe for OpenWAM."""
from datetime import timedelta
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys

import torch
import torch.distributed as dist


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
dist.init_process_group('nccl', timeout=timedelta(minutes=10))
try:
    rank, world = dist.get_rank(), dist.get_world_size()
    if world != 24:
        raise RuntimeError(f'Expected 24 ranks, got {world}')
    root = Path(os.environ['OPENWAM_TASK_ROOT'])
    src = Path(os.environ['OPENWAM_SOURCE'])
    base = Path(os.environ['OPENWAM_FOUNDATION'])
    data = Path(os.environ['MIX_DATA'])
    sys.path.insert(0, str(root.parents[1] / 'common' / 'mix24_wam' / 'scripts' / 'legacy'))
    from runtime import source_commit
    keys = ('OPENWAM_SOURCE', 'OPENWAM_FOUNDATION', 'MIX_DATA', 'OPENWAM_OUTPUT',
            'OPENWAM_MICRO', 'OPENWAM_ACCUM', 'OPENWAM_OPT_STEPS', 'OPENWAM_STATS',
            'OPENWAM_RESUME_DIR', 'OPENWAM_NO_CHECKPOINTS', 'OPENWAM_TEXT_OFFLOAD', 'WANDB_MODE', 'DATA_WORKERS',
            'DATA_TIMEOUT', 'OPENWAM_GRAPHICS_ROOT', 'OPENWAM_PYAV_LOGGING')
    identity = {key: os.environ.get(key) for key in keys}
    identity.update(source_commit=source_commit(src),
                    python_version=platform.python_version(),
                    platform_libc=platform.libc_ver(),
                    gpu_name=torch.cuda.get_device_name(),
                    torch_version=str(torch.__version__),
                    package_versions={name: importlib.metadata.version(name) for name in
                                      ('deepspeed', 'accelerate', 'transformers', 'opencv-python', 'av')},
                    checkpoint_bytes=(base / 'checkpoint_step_154000.safetensors').stat().st_size,
                    checkpoint_config_sha256=digest(base / 'config.yaml'),
                    data_info_sha256=digest(data / 'meta/info.json'),
                    stats_sha256=digest(os.environ['OPENWAM_STATS']),
                    adapter_sha256=digest(root / 'mix24_dataset.py'),
                    pyav_guard_sha256=digest(root / 'pyav_runtime.py'),
                    entry_sha256=digest(root / 'train_entry.py'),
                    graphics_manifest_sha256=digest(Path(os.environ['OPENWAM_GRAPHICS_ROOT']) / 'manifest.json'),
                    graphics_selector_sha256=digest(root / 'graphics_runtime.py'),
                    ipc_check_sha256=digest(root / 'ipc_runtime.py'),
                    preflight_sha256=digest(root / 'check_environment.py'),
                    mix_reader_sha256=digest(root.parents[1] / 'common' / 'mix24_wam' / 'scripts' / 'mix24_train.py'),
                    cosmos_data_sha256=digest(root.parents[1] / 'common' / 'mix24_wam' / 'scripts' / 'legacy' / 'data.py'),
                    cosmos_sampler_sha256=digest(root.parents[1] / 'common' / 'mix24_wam' / 'scripts' / 'legacy' / 'balanced_sampler.py'))
    peers = [None] * world
    dist.all_gather_object(peers, identity)
    if any(peer != peers[0] for peer in peers):
        raise RuntimeError('Nodes disagree on dataset, model, code, or run settings')
    value = torch.full((1024,), float(rank + 1), device='cuda')
    dist.all_reduce(value)
    if not bool((value == world * (world + 1) // 2).all()):
        raise RuntimeError('All-reduce incorrect')
    part = torch.full((1024,), float(rank + 1), device='cuda')
    gathered = torch.empty(world * 1024, device='cuda')
    dist.all_gather_into_tensor(gathered, part)
    if not bool((gathered == torch.arange(1, world + 1, device='cuda').repeat_interleave(1024)).all()):
        raise RuntimeError('All-gather incorrect')
    out = torch.empty_like(part)
    dist.reduce_scatter_tensor(out, gathered)
    if not bool((out == world * (rank + 1)).all()):
        raise RuntimeError('Reduce-scatter incorrect')
    dist.barrier()
    print('[OPENWAM RDMA PASS]', rank, json.dumps(identity, sort_keys=True), flush=True)
finally:
    dist.destroy_process_group()
