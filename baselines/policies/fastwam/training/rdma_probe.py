"""16-rank NCCL IB check and cross-node code/data identity for FastWAM."""
from datetime import timedelta
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform

import torch
import torch.distributed as dist


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
dist.init_process_group('nccl', timeout=timedelta(minutes=10))
try:
    rank, world = dist.get_rank(), dist.get_world_size()
    if world != 16:
        raise ValueError(f'Expected 16 ranks, got {world}')
    here = Path(__file__).resolve().parent
    data = Path(os.environ['MIX_DATA'])
    src = Path(os.environ['FASTWAM_SOURCE'])
    base = Path(os.environ['DIFFSYNTH_MODEL_BASE_PATH'])
    identity = {k: os.environ.get(k) for k in ('MIX_DATA', 'FASTWAM_OUTPUT', 'FASTWAM_SOURCE',
                'DIFFSYNTH_MODEL_BASE_PATH', 'FASTWAM_ACTION_DIT', 'FASTWAM_MICRO', 'FASTWAM_ACCUM',
                'FASTWAM_STEPS', 'DATA_WORKERS', 'FASTWAM_DATA_TIMEOUT', 'FASTWAM_NO_CHECKPOINTS', 'FASTWAM_RESUME_STATE',
                'FASTWAM_PYAV_LOGGING', 'WANDB_MODE')}
    identity['code'] = {str(p): digest(p) for p in [here/'mix24_adapter.py', here/'train_entry.py', here/'schedule.py', here/'check_environment.py',
        here/'check_launcher.py', here/'train_16gpu_ib.sh', here.parents[1]/'openwam/training_mix24/pyav_runtime.py',
        src/'scripts/train.py', src/'src/fastwam/runtime.py', src/'src/fastwam/trainer.py',
        here.parents[1]/'common/mix24_wam/scripts/mix24_train.py', here.parents[1]/'common/mix24_wam/scripts/legacy/data.py']}
    identity['data_info'] = digest(data/'meta/info.json')
    identity['stats'] = digest(data/'meta/consumption_stats_ee20_affine.v1.json')
    files = [Path(os.environ['FASTWAM_ACTION_DIT']),
             *sorted((base/'Wan-AI/Wan2.2-TI2V-5B').glob('diffusion_pytorch_model-*.safetensors')),
             base/'DiffSynth-Studio/Wan-Series-Converted-Safetensors/Wan2.2_VAE.safetensors',
             base/'DiffSynth-Studio/Wan-Series-Converted-Safetensors/models_t5_umt5-xxl-enc-bf16.safetensors']
    identity['asset_sizes'] = [(p.name, p.stat().st_size) for p in files]
    identity['torch'] = torch.__version__
    identity['python'] = platform.python_version()
    identity['gpu'] = torch.cuda.get_device_name()
    identity['packages'] = {name: importlib.metadata.version(name) for name in
                            ('av', 'accelerate', 'deepspeed', 'transformers', 'pyarrow')}
    identity['graphics_manifest'] = digest(Path(os.environ['FASTWAM_GRAPHICS_ROOT'])/'manifest.json')
    peers = [None] * world
    dist.all_gather_object(peers, identity)
    if any(x != peers[0] for x in peers):
        raise RuntimeError('Cross-node code/data/config/asset identity mismatch')
    value = torch.full((1024,), float(rank+1), device='cuda')
    dist.all_reduce(value)
    if not bool((value == world * (world+1)//2).all()):
        raise RuntimeError('NCCL all-reduce incorrect')
    part = torch.full((1024,), float(rank+1), device='cuda')
    gathered = torch.empty(world*1024, device='cuda')
    dist.all_gather_into_tensor(gathered, part)
    if not bool((gathered == torch.arange(1, world+1, device='cuda').repeat_interleave(1024)).all()):
        raise RuntimeError('NCCL all-gather incorrect')
    output = torch.empty_like(part)
    dist.reduce_scatter_tensor(output, gathered)
    if not bool((output == world*(rank+1)).all()):
        raise RuntimeError('NCCL reduce-scatter incorrect')
    dist.barrier()
    print(f'[FASTWAM RDMA PASS] rank={rank}', flush=True)
finally:
    dist.destroy_process_group()
