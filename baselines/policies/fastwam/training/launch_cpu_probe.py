"""CPU-only worker used to exercise the actual two-node launch path locally."""
from datetime import timedelta
import json
import os

import torch
import torch.distributed as dist


dist.init_process_group('gloo', timeout=timedelta(seconds=120))
try:
    rank, world = dist.get_rank(), dist.get_world_size()
    item = {key: os.environ.get(key) for key in ('RANK', 'LOCAL_RANK', 'LOCAL_WORLD_SIZE',
            'GROUP_RANK', 'WORLD_SIZE', 'ACCELERATE_USE_DEEPSPEED')}
    peers = [None] * world
    dist.all_gather_object(peers, item)
    if world != 16 or sorted(int(p['RANK']) for p in peers) != list(range(16)):
        raise AssertionError(f'Unexpected worker world: {world}')
    for group in range(2):
        rows = [p for p in peers if int(p['GROUP_RANK']) == group]
        if len(rows) != 8 or sorted(int(p['LOCAL_RANK']) for p in rows) != list(range(8)):
            raise AssertionError(f'Invalid node group {group}')
    if any(p['ACCELERATE_USE_DEEPSPEED'] != 'true' for p in peers):
        raise AssertionError('Worker did not inherit DeepSpeed optimizer environment')
    value = torch.tensor([rank + 1], dtype=torch.int64)
    dist.all_reduce(value)
    if value.item() != 136:
        raise AssertionError('CPU collective failed')
    if rank == 0:
        print('[LAUNCH CPU PASS] ' + json.dumps({'world': world, 'node_groups': [0, 1],
              'workers_per_node': 8, 'deepspeed_optimizer_enabled': True}), flush=True)
finally:
    dist.destroy_process_group()
