"""16-rank NCCL transport and cross-node input identity probe."""
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import torch
import torch.distributed as dist

def digest(path):
    with open(path,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
dist.init_process_group('nccl', timeout=timedelta(minutes=10))
try:
    rank=dist.get_rank(); world=dist.get_world_size()
    if world != 16: raise RuntimeError(f'Expected 16 ranks, got {world}')
    root=Path(os.environ['MIX_DATA'])
    identity={k:os.environ.get(k) for k in ('MIX_DATA','MODEL_ROOT','MIX_OUTPUT','MIX_MICRO','MIX_STEPS','MIX_RECIPE_ID')}
    identity['data_info_sha256']=digest(root/'meta/info.json')
    identity['action_stats_sha256']=digest(root/'meta/consumption_stats_ee20_affine.v1.json')
    identity['base_metadata_sha256']=digest(Path(os.environ['MODEL_ROOT'])/'Cosmos3-Edge-dcp/model/.metadata')
    identity['entry_sha256']=digest(Path(__file__).with_name('mix24_train.py'))
    legacy=Path(os.environ['COSMOS_LEGACY_TRAIN'])
    identity['trainer_sha256']={name:digest(legacy/name) for name in ('train.py','models.py','data.py','balanced_sampler.py','tracking.py')}
    peers=[None]*world
    dist.all_gather_object(peers,identity)
    if any(x!=peers[0] for x in peers): raise RuntimeError('Nodes have differing input/configuration identities')
    x=torch.tensor([rank+1.],device='cuda');dist.all_reduce(x)
    if x.item()!=136: raise RuntimeError('NCCL all-reduce result incorrect')
    dist.barrier()
    print('[RDMA16 PASS]',rank,json.dumps(identity,sort_keys=True),flush=True)
finally:
    dist.destroy_process_group()
