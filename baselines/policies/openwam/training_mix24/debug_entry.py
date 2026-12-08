"""Isolated OpenWAM diagnostics; the normal training entry is unchanged."""
import multiprocessing as mp
import os
from pathlib import Path
import runpy
import sys
import time
import traceback

import debug_state as state
from debug_observer import observe


def communication():
    from datetime import timedelta
    import hashlib
    import json
    import torch
    import torch.distributed as dist
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('nccl', timeout=timedelta(seconds=300))
    rank, world = dist.get_rank(), dist.get_world_size()
    if world != int(os.environ.get('OW_DEBUG_EXPECTED_WORLD', '16')):
        raise ValueError('Diagnostic world-size mismatch')
    here = Path(__file__).resolve().parent
    fields = ('OW_DEBUG_STEPS', 'OW_DEBUG_DATA_STEPS', 'OW_DEBUG_FIXED_STEPS', 'OW_DEBUG_CHECKPOINT',
              'OW_DEBUG_WARN', 'OW_DEBUG_HARD', 'OW_DEBUG_MP_CONTEXT', 'DATA_WORKERS', 'OPENWAM_MICRO', 'OPENWAM_ACCUM',
              'OW_DEBUG_PLAN', 'OPENWAM_PYAV_LOGGING')
    identity = {key: os.environ.get(key) for key in fields}
    identity['code'] = {name: hashlib.sha256((here/name).read_bytes()).hexdigest() for name in
                        ('debug_entry.py', 'debug_hooks.py', 'debug_state.py', 'debug_observer.py', 'debug_supervisor.py', 'pyav_runtime.py')}
    peers = [None]*world
    dist.all_gather_object(peers, identity)
    if any(peer != peers[0] for peer in peers):
        raise ValueError('Nodes disagree on debug settings/code')
    # The failed training issued ~1.85 GB gradient all-reduces. Include a
    # comparable message instead of testing only small collectives.
    for size in (1, 64, 256, 2048):
        with state.phase('communication.stress', size_mib=size):
            part = torch.empty(size*1024*1024//4, device='cuda')
            gathered = torch.empty(part.numel()*world, device='cuda') if size <= 256 else None
            output = torch.empty_like(part) if gathered is not None else None
            started = time.monotonic()
            for _ in range(int(os.environ.get('OW_DEBUG_COMM_ITERS', '5'))):
                part.fill_(rank+1)
                dist.all_reduce(part)
                if not bool((part == world*(world+1)//2).all()):
                    raise ValueError('Stress all-reduce mismatch')
                if gathered is None:
                    continue
                part.fill_(rank+1)
                dist.all_gather_into_tensor(gathered, part)
                # Validate each gathered rank slice without allocating another huge tensor.
                if any(not bool((gathered.view(world, -1)[j] == j+1).all()) for j in range(world)):
                    raise ValueError('Stress all-gather mismatch')
                dist.reduce_scatter_tensor(output, gathered)
                if not bool((output == world*(rank+1)).all()):
                    raise ValueError('Stress reduce-scatter mismatch')
            torch.cuda.synchronize()
            if rank == 0:
                state.log(f'[COMM PASS] input={size}MiB gather={size*world if gathered is not None else 0}MiB elapsed={time.monotonic()-started:.1f}s')
            del part, gathered, output
    dist.destroy_process_group()


def data_only(cfg, entry, module):
    import torch
    from types import SimpleNamespace
    from openwam.dataloader.registry import build_dataset
    from openwam.train.utils.seeding import seed_everything, seed_process, wire_sampler_seed
    entry['_inject_project_seed'](cfg)
    rank = int(os.environ['RANK'])
    seed_everything(int(cfg.project.seed), rank=rank)
    accelerator = entry['_build_accelerator'](cfg)
    with state.phase('build_dataset'):
        dataset = build_dataset(cfg.dataloader, split='train')
    # Use the actual OpenWAM loader builder/collator/Accelerate sharding, without
    # constructing the 6B model. This is a control, not a model-memory replay.
    obj = object.__new__(module.OpenWAMTrainer)
    obj.cfg, obj.dataset, obj.accelerator = cfg, dataset, accelerator
    obj._rank, obj._run_seed = rank, int(cfg.project.seed)
    obj.architecture = SimpleNamespace(video_backbone=SimpleNamespace(accepts_uint8_clips=True))
    seed_process(obj._run_seed, rank=rank)
    loader = obj.build_dataloader(int(cfg.training.batch_size))
    loader = accelerator.prepare_data_loader(loader)
    wire_sampler_seed(loader, obj._run_seed, rank=rank)
    epoch = 0
    loader.set_epoch(epoch)
    iterator = iter(loader)
    started = time.monotonic()
    accumulation = int(cfg.training.gradient_accumulation_steps)
    for opt in range(1, int(os.environ['OW_DEBUG_DATA_STEPS'])+1):
        tick = time.monotonic()
        for micro in range(accumulation):
            try:
                batch = next(iterator)
            except StopIteration:
                epoch += 1
                loader.set_epoch(epoch)
                iterator = iter(loader)
                batch = next(iterator)
            if len(batch) != int(cfg.training.batch_size):
                raise ValueError('Unexpected data-only batch length')
            with state.phase('data.sync'):
                value = torch.ones(1, device=accelerator.device)
                torch.distributed.all_reduce(value)
                if value.item() != accelerator.num_processes:
                    raise ValueError('Data-only rank synchronization mismatch')
            state.CONTEXT.update(optimizer_step=opt, micro_step=(opt-1)*accumulation+micro+1)
        pace = float(os.environ.get('OW_DEBUG_DATA_PACE_SECONDS', '0'))
        if pace > time.monotonic()-tick:
            with state.phase('idle'):
                time.sleep(pace-(time.monotonic()-tick))
        if rank == 0 and (opt <= 3 or opt % 10 == 0):
            elapsed = time.monotonic()-started
            eta = elapsed/opt * (int(os.environ['OW_DEBUG_DATA_STEPS'])-opt)
            state.log(f'[DATA CONTROL] optimizer_equivalent={opt}/{os.environ["OW_DEBUG_DATA_STEPS"]} '
                      f'elapsed={elapsed:.1f}s ETA={eta/60:.1f}min '
                      f'pyav_policy={os.environ.get("OPENWAM_PYAV_LOGGING", "disabled")}')
    state.log(f'[DATA CONTROL PASS] rank={rank}')


def main():
    rank = int(os.environ['RANK'])
    ctx = mp.get_context('spawn')
    state.MAIN = ctx.RawArray('c', 16384)
    state.WORKERS = [ctx.RawArray('c', 8192) for _ in range(int(os.environ['DATA_WORKERS']))]
    state.CONTEXT.update(rank=rank, campaign_stage=os.environ['OW_DEBUG_STAGE'])
    state.mark('initialize.startup')
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'common' / 'mix24_wam' / 'scripts'))
    from native_worker_capture import allow_capture
    allow_capture()
    stop = ctx.Event()
    observer = ctx.Process(target=observe, args=(os.getpid(), [state.MAIN, *state.WORKERS],
                 str(Path(os.environ['OW_DEBUG_LOCAL'])/f'rank{rank}'), rank, stop,
                 float(os.environ['OW_DEBUG_WARN']), float(os.environ['OW_DEBUG_HARD'])), daemon=True)
    observer.start()
    try:
        if os.environ['OW_DEBUG_STAGE'] == 'communication':
            communication()
        elif os.environ['OW_DEBUG_STAGE'] == 'preflight':
            import torch
            import debug_hooks
            original_loader = torch.utils.data.DataLoader
            def loader(*args, **kwargs):
                return debug_hooks.instrument_loader(original_loader(*args, **kwargs))
            torch.utils.data.DataLoader = loader
            import mix24_dataset
            mix24_dataset.OpenWAMMix24Dataset.__getitem__ = debug_hooks.dataset_getitem
            sys.argv = [str(Path(__file__).with_name('check_environment.py'))]
            with state.phase('initialize.preflight'):
                runpy.run_path(sys.argv[0], run_name='__main__')
        else:
            import train_entry as base
            source = Path(os.environ['OPENWAM_SOURCE'])
            entry = runpy.run_path(str(source/'scripts/train.py'), run_name='_openwam_debug_entry')
            original = entry['_train']
            def train(cfg):
                try:
                    base.install_integration()
                    import openwam.train.openwam_trainer as module
                    import debug_hooks
                    debug_hooks.install(module)
                    if os.environ['OW_DEBUG_STAGE'] == 'data':
                        data_only(cfg, entry, module)
                    else:
                        original(cfg)
                except BaseException:
                    # Report BEFORE upstream's collective destroy-process-group
                    # finally block can hide the initiating rank's exception.
                    state.failure(traceback.format_exc())
                    traceback.print_exc()
                    time.sleep(35)
                    os._exit(1)
            original.__globals__['_train'] = train
            entry['main']()
        state.mark('finished')
    except BaseException:
        state.failure(traceback.format_exc())
        traceback.print_exc()
        time.sleep(35)
        raise
    finally:
        stop.set()
        observer.join(timeout=5)
        if observer.is_alive():
            observer.terminate(); observer.join(timeout=5)


if __name__ == '__main__':
    main()
