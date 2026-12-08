"""Cosmos-environment RDMA checks and a real multi-node NCCL collective probe.

No installation or Socket fallback. The IB/GDR profile follows the supplied
run_qwen35vl_failure_24gpu_ib.sh, but exercises the Cosmos Torch/NCCL runtime.
"""
import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import re
import socket
import time


def transport_evidence(text, require_gdr=False):
    ib = bool(re.search(r'Using network IB|NET/IB', text))
    socket_transport = bool(re.search(r'Using network Socket|via NET/Socket', text))
    gdr = bool(re.search(r'GDRDMA|GDR 1|GPU Direct RDMA Enabled', text))
    if not ib or socket_transport or (require_gdr and not gdr):
        raise RuntimeError(f'RDMA evidence rejected: IB={ib}, Socket={socket_transport}, GDR={gdr}')
    return dict(ib_confirmed=ib, socket_fallback=socket_transport, gdr_confirmed=gdr)


def static_check():
    import torch
    from rdma_runtime import check_libraries, device_names
    for key, value in dict(NCCL_NET='IB', NCCL_NET_PLUGIN='none', NCCL_IB_DISABLE='0').items():
        if os.environ.get(key) != value:
            raise ValueError(f'{key} must be {value}')
    try:
        loaded = check_libraries()
    except OSError as error:
        raise RuntimeError('RDMA userspace library load failed: '+str(error)+'. Mount the prepared '
                           'RDMA_RUNTIME_ROOT bundle or supply a matching RDMA_LIBRARY_PATH; '
                           'no auto-install during training.') from error
    verbs_devices = device_names(loaded)
    if torch.cuda.device_count() != 8:
        raise RuntimeError(f'Require 8 visible GPUs per node, got {torch.cuda.device_count()}')
    devices = list(Path('/dev/infiniband').glob('uverbs*'))
    if not devices or not any(os.access(p, os.R_OK | os.W_OK) for p in devices):
        raise RuntimeError('No accessible /dev/infiniband/uverbs*: platform must expose RDMA devices')
    spec = os.environ.get('NCCL_IB_HCA', '')
    if not spec.startswith('='):
        raise ValueError('Use an exact HCA allowlist: NCCL_IB_HCA==mlx5_1,mlx5_2,...')
    ports = {}
    for selector in spec[1:].split(','):
        if not re.fullmatch(r'[A-Za-z0-9_]+(?::[1-9][0-9]*)?', selector):
            raise ValueError(f'Invalid exact HCA selector: {selector}')
        name, _, port = selector.partition(':')
        if name not in verbs_devices:
            raise RuntimeError(f'Configured HCA {name} not discovered by libibverbs: {verbs_devices}')
        root = Path('/sys/class/infiniband')/name/'ports'
        states = [root/port/'state'] if port else sorted(root.glob('*/state'))
        values = {str(p): p.read_text().strip() for p in states if p.is_file()}
        if not any('ACTIVE' in v for v in values.values()):
            raise RuntimeError(f'Configured HCA {selector} absent or inactive: {values}; check allocation/topology')
        ports[selector] = values
    interface = os.environ.get('NCCL_SOCKET_IFNAME', '')
    if not re.fullmatch(r'=[A-Za-z0-9_.-]+', interface) or not (Path('/sys/class/net')/interface[1:]).exists():
        raise ValueError(f'Expected one existing exact bootstrap interface, got {interface}')
    print('[RDMA STATIC] '+json.dumps(dict(host=socket.gethostname(), torch=torch.__version__,
          cuda=torch.version.cuda, nccl=torch.cuda.nccl.version(), active_hcas=ports, verbs_devices=verbs_devices,
          bootstrap_interface=interface, peer_memory=Path('/sys/module/nvidia_peermem').exists())), flush=True)


def probe(args):
    import torch
    import torch.distributed as dist
    from data import fingerprint
    from runtime import integration_provenance, source_commit
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    dist.init_process_group('nccl', timeout=timedelta(seconds=args.timeout))
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        if world != 24:
            raise ValueError(f'Require the full 3x8 probe, got {world} ranks')
        fields = ('RUN_ROOT', 'MODEL_ROOT', 'ROBODOJO_DATA', 'ROBODOJO_STATS', 'GLOBAL_BATCH',
                  'MAX_STEPS', 'SEED', 'SAVE_EVERY', 'ROBODOJO_VARIANT', 'WANDB_MODE', 'RESUME_CHECKPOINT')
        identity = {key: os.environ.get(key) for key in fields}
        identity.update(stats_sha256=fingerprint(os.environ['ROBODOJO_STATS']),
                        code=integration_provenance(), source=source_commit(os.environ['FASTUNIDIT_ROOT']))
        if os.environ.get('RESUME_CHECKPOINT'):
            resume = Path(os.environ['RESUME_CHECKPOINT'])
            identity.update(resume_run_sha256=fingerprint(resume/'run.json'),
                            resume_metadata_sha256=fingerprint(resume/'.metadata'))
        identities = [None]*world
        dist.all_gather_object(identities, identity)
        if any(item != identities[0] for item in identities):
            raise ValueError('Nodes have different run paths, configuration, stats, or integration/source code')
        x = torch.empty(args.size_mb*1024*1024//4, device='cuda', dtype=torch.float32)
        expected = world*(world+1)//2
        started = time.monotonic()
        for _ in range(args.iters):
            x.fill_(rank+1)
            dist.all_reduce(x)
            if not bool((x == expected).all()):
                raise RuntimeError(f'All-reduce value mismatch at rank {rank}')
        # FSDP also depends on all-gather and reduce-scatter, not just all-reduce.
        part = torch.full((1024,), float(rank+1), device='cuda')
        gathered = torch.empty(world*1024, device='cuda')
        dist.all_gather_into_tensor(gathered, part)
        target = torch.arange(1, world+1, device='cuda').repeat_interleave(1024)
        if not bool((gathered == target).all()):
            raise RuntimeError('All-gather value mismatch')
        scattered = torch.empty_like(part)
        dist.reduce_scatter_tensor(scattered, gathered)
        if not bool((scattered == world*(rank+1)).all()):
            raise RuntimeError('Reduce-scatter value mismatch')
        torch.cuda.synchronize()
        dist.barrier()
        print('[RDMA COLLECTIVES PASS] '+json.dumps(dict(host=socket.gethostname(), rank=rank,
              world=world, seconds=time.monotonic()-started, size_mb=args.size_mb)), flush=True)
    finally:
        dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--static', action='store_true')
    p.add_argument('--evidence', type=Path)
    p.add_argument('--require-gdr', action='store_true')
    p.add_argument('--size-mb', type=int, default=16)
    p.add_argument('--iters', type=int, default=5)
    p.add_argument('--timeout', type=int, default=300)
    a = p.parse_args()
    if a.static:
        static_check()
    elif a.evidence:
        files = list(a.evidence.glob('nccl_*.log'))
        if not files:
            raise FileNotFoundError(f'No fresh NCCL transport logs at {a.evidence}')
        for file in files:
            result = transport_evidence(file.read_text(errors='replace'), a.require_gdr)
            print('[RDMA EVIDENCE] '+json.dumps(dict(file=str(file), **result)), flush=True)
            if not result['gdr_confirmed']:
                print('[WARN] IB confirmed but GDR not confirmed; may stage via CPU. REQUIRE_GDR=1 makes this fatal.', flush=True)
    else:
        if not 1 <= a.size_mb <= 256 or not 1 <= a.iters <= 100 or a.timeout <= 0:
            raise ValueError('Invalid probe budget')
        probe(a)


if __name__ == '__main__':
    main()
