"""24-rank NCCL transport and cross-node training identity probe."""
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist


def digest(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
dist.init_process_group('nccl', timeout=timedelta(minutes=10))
try:
    rank, world = dist.get_rank(), dist.get_world_size()
    if world != 24:
        raise RuntimeError(f'Expected 24 ranks, got {world}')
    root = Path(os.environ['MIX_DATA'])
    keys = ('MIX_DATA', 'MODEL_ROOT', 'MIX_OUTPUT', 'MIX_MICRO', 'MIX_STEPS',
            'MIX_RECIPE_ID', 'WANDB_MODE', 'RESUME_CHECKPOINT',
            'COSMOS_DATALOADER_TIMEOUT', 'COSMOS_STALL_DIAGNOSTICS_SECONDS',
            'TORCH_NCCL_TRACE_BUFFER_SIZE', 'COSMOS_WORKER_TRACE_ROOT',
            'COSMOS_WORKER_STALL_SECONDS', 'COSMOS_WORKER_TRACE_SAMPLES',
            'COSMOS_DIAGNOSTIC_ONLY', 'DATA_WORKERS')
    identity = {key: os.environ.get(key) for key in keys}
    identity['data_info_sha256'] = digest(root / 'meta/info.json')
    identity['action_stats_sha256'] = digest(root / 'meta/consumption_stats_ee20_affine.v1.json')
    identity['base_metadata_sha256'] = digest(Path(os.environ['MODEL_ROOT']) / 'Cosmos3-Edge-dcp/model/.metadata')
    identity['entry_sha256'] = digest(Path(__file__).with_name('mix24_train.py'))
    legacy = Path(os.environ['COSMOS_LEGACY_TRAIN'])
    identity['trainer_sha256'] = {name: digest(legacy / name) for name in
                                  ('train.py', 'models.py', 'data.py', 'balanced_sampler.py', 'tracking.py',
                                   'hang_diagnostics.py', 'worker_diagnostics.py')}
    if os.environ.get('RESUME_CHECKPOINT'):
        checkpoint = Path(os.environ['RESUME_CHECKPOINT'])
        identity['resume_run_sha256'] = digest(checkpoint / 'run.json')
        identity['resume_metadata_sha256'] = digest(checkpoint / '.metadata')
    peers = [None] * world
    dist.all_gather_object(peers, identity)
    if any(peer != peers[0] for peer in peers):
        raise RuntimeError('Nodes have differing input/configuration identities')
    x = torch.full((1024,), float(rank + 1), device='cuda')
    dist.all_reduce(x)
    if not bool((x == world * (world + 1) // 2).all()):
        raise RuntimeError('NCCL all-reduce result incorrect')
    part = torch.full((1024,), float(rank + 1), device='cuda')
    gathered = torch.empty(world * 1024, device='cuda')
    dist.all_gather_into_tensor(gathered, part)
    target = torch.arange(1, world + 1, device='cuda').repeat_interleave(1024)
    if not bool((gathered == target).all()):
        raise RuntimeError('NCCL all-gather result incorrect')
    scattered = torch.empty_like(part)
    dist.reduce_scatter_tensor(scattered, gathered)
    if not bool((scattered == world * (rank + 1)).all()):
        raise RuntimeError('NCCL reduce-scatter result incorrect')
    dist.barrier()
    print('[RDMA24 PASS]', rank, json.dumps(identity, sort_keys=True), flush=True)
finally:
    dist.destroy_process_group()
