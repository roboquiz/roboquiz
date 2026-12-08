"""Two-rank CPU helper: one simulated data error while its peer waits."""
from pathlib import Path
import runpy
import sys
import types
from unittest import mock

import torch.distributed as dist

dist.init_process_group('gloo')
rank = dist.get_rank()
data = types.ModuleType('data')
data.RoboDojoDataset = type('RoboDojoDataset', (), {})
train = types.ModuleType('train')
train.TaskEpisodeBalancedGroupedSampler = type('GroupedSampler', (), {})
train.DIAGNOSTIC = train.PROGRESS = train.TRACKER = None


def pretend_training():
    if rank == 1:
        raise RuntimeError('synthetic rank 1 data failure')
    dist.barrier()


train.main = pretend_training
sampler = types.ModuleType('balanced_sampler')
sampler.TaskEpisodeBalancedBatchSampler = type('BatchSampler', (), {})
sampler.splitmix64 = lambda value: value
with mock.patch.dict(sys.modules, {'data': data, 'train': train, 'balanced_sampler': sampler}):
    runpy.run_path(str(Path(__file__).with_name('mix24_train.py')), run_name='__main__')
