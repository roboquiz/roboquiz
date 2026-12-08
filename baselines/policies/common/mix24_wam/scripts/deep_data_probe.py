"""Distributed real-Mix24 DataLoader probe; never creates or updates model weights."""
from datetime import timedelta
from collections import deque
import ctypes
import faulthandler
from functools import partial
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import traceback

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data._utils.collate import default_collate

from mix24_train import MixDataset, MixGroupedSampler, MixGroups, old_data

_slot = None
_context = {}
_stack_stream = None
_recent_collated = deque(maxlen=16)


def mark(stage, **values):
    if _slot is None:
        return
    record = dict(_context, **values, stage=stage, monotonic=time.monotonic(), pid=os.getpid(),
                  recent_collated=list(_recent_collated))
    raw = json.dumps(record, ensure_ascii=True, separators=(',', ':')).encode()
    if len(raw) >= len(_slot):
        raise ValueError('Diagnostic worker state exceeds shared buffer')
    _slot.value = raw


class FrameProxy:
    def __init__(self, frame):
        self.frame = frame

    @property
    def time(self):
        return self.frame.time

    def to_ndarray(self, *args, **kwargs):
        mark('video.rgb_convert')
        result = self.frame.to_ndarray(*args, **kwargs)
        mark('video.rgb_done')
        return result


class ContainerProxy:
    def __init__(self, container):
        self.container = container

    def __enter__(self):
        self.container.__enter__()
        return self

    def __exit__(self, *args):
        mark('video.close')
        result = self.container.__exit__(*args)
        mark('video.closed')
        return result

    @property
    def streams(self):
        return self.container.streams

    def seek(self, *args, **kwargs):
        mark('video.seek')
        result = self.container.seek(*args, **kwargs)
        mark('video.seek_done')
        return result

    def decode(self, *args, **kwargs):
        mark('video.decode_start')
        iterator = iter(self.container.decode(*args, **kwargs))
        while True:
            mark('video.decode_next')
            try:
                frame = next(iterator)
            except StopIteration:
                mark('video.decode_eof')
                return
            mark('video.frame_decoded')
            yield FrameProxy(frame)


def worker_init(worker_id, slots, rank_dir, stack_after):
    global _slot, _stack_stream, _recent_collated
    _slot = slots[worker_id]
    _recent_collated = deque(maxlen=16)
    # Keep the signal-time stack on node-local storage: the shared filesystem
    # may itself be the thing that is stalled.
    del rank_dir
    path = Path(tempfile.gettempdir()) / f'cdp-r{os.environ.get("RANK", "0")}-w{worker_id}-p{os.getpid()}.stack.log'
    _stack_stream = path.open('a', buffering=1)
    faulthandler.enable(file=_stack_stream, all_threads=True)
    import av
    import pyarrow.parquet as parquet
    original_open = av.open
    original_read = parquet.read_table
    original_resize = old_data.resize_rgb

    def traced_open(path, *args, **kwargs):
        _context['video_path'] = str(path)
        mark('video.open')
        result = original_open(path, *args, **kwargs)
        mark('video.open_done')
        return ContainerProxy(result)

    def traced_read(path, *args, **kwargs):
        mark('parquet.read', parquet_path=str(path))
        result = original_read(path, *args, **kwargs)
        mark('parquet.read_done', parquet_path=str(path))
        return result

    def traced_resize(*args, **kwargs):
        mark('video.resize')
        result = original_resize(*args, **kwargs)
        mark('video.resize_done')
        return result

    av.open = traced_open
    parquet.read_table = traced_read
    old_data.resize_rgb = traced_resize
    _context.update(worker=worker_id, stack_file=str(_stack_stream.name), stack_after=stack_after)
    mark('worker.ready')


class TracedDataset(MixDataset):
    def episode_rows(self, ep):
        mark('episode_rows.begin')
        result = super().episode_rows(ep)
        mark('episode_rows.done')
        return result

    def __getitem__(self, key):
        index = int(key[0] if isinstance(key, (tuple, list)) else key)
        position = int(np.searchsorted(self.cumulative, index, side='right'))
        episode = self.selected[position]
        start = index - (int(self.cumulative[position - 1]) if position else 0)
        _context.update(flat_index=index, episode=int(episode['episode_index']),
                        scene=episode['_scene'], start=start, video_path=None)
        mark('sample.begin')
        if _stack_stream is not None:
            _stack_stream.write('[STACK SAMPLE] ' + json.dumps(
                dict(flat_index=index, episode=int(episode['episode_index']), start=start)) + '\n')
            faulthandler.dump_traceback_later(float(_context['stack_after']), repeat=False, file=_stack_stream)
        try:
            result = super().__getitem__(key)
            mark('sample.ready')
            return result
        except BaseException as error:
            mark('sample.error', exception=repr(error))
            raise
        finally:
            if _stack_stream is not None:
                faulthandler.cancel_dump_traceback_later()


def traced_collate(batch):
    mark('collate.begin')
    try:
        result = default_collate(batch)
        _recent_collated.append(_context.get('flat_index'))
        mark('collate.done')
        return result
    except BaseException as error:
        mark('collate.error', exception=repr(error))
        raise


def read_slot(slot):
    try:
        return json.loads(slot.value.decode())
    except (ValueError, UnicodeDecodeError):
        return {'stage': 'snapshot_raced_or_uninitialized'}


def main():
    local = int(os.environ['LOCAL_RANK'])
    rank = int(os.environ['RANK'])
    world = int(os.environ['WORLD_SIZE'])
    expected_world = int(os.environ.get('DEEP_EXPECTED_WORLD', '24'))
    sampler_world = int(os.environ.get('DEEP_SAMPLER_WORLD', '24'))
    if world != expected_world or not 0 <= rank < sampler_world:
        raise RuntimeError(f'Unexpected distributed/sampler world: {world}/{sampler_world}, rank={rank}')
    steps = int(os.environ.get('DEEP_STEPS', '400'))
    start_step = int(os.environ.get('DEEP_START_STEP', '0'))
    micro = int(os.environ.get('DEEP_MICRO', '8'))
    accum = int(os.environ.get('DEEP_ACCUM', '2'))
    workers = int(os.environ.get('DEEP_WORKERS', '2'))
    timeout = float(os.environ.get('DEEP_TIMEOUT', '180'))
    warn = float(os.environ.get('DEEP_WARN', '30'))
    period = float(os.environ.get('DEEP_PERIOD_SECONDS', '10.5'))
    pin_memory = os.environ.get('DEEP_PIN_MEMORY', '1')
    if (min(steps, micro, accum, workers) <= 0 or start_step < 0 or
            not all(math.isfinite(value) for value in (timeout, warn, period)) or
            not 0 < warn < timeout or period < 0 or pin_memory not in ('0', '1')):
        raise ValueError('Invalid diagnostic settings')
    out = Path(os.environ['DEEP_LOG_DIR']) / f'rank{rank:02d}'
    out.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(local)
    dist.init_process_group('nccl', timeout=timedelta(minutes=10))
    completed = False
    iterator = None
    try:
        def digest(path):
            with Path(path).open('rb') as stream:
                return hashlib.file_digest(stream, 'sha256').hexdigest()

        data = Path(os.environ['MIX_DATA'])
        root = Path(__file__).resolve().parent
        fields = ('MIX_DATA', 'DEEP_STEPS', 'DEEP_START_STEP', 'DEEP_MICRO', 'DEEP_ACCUM',
                  'DEEP_WORKERS', 'DEEP_TIMEOUT', 'DEEP_WARN', 'DEEP_PERIOD_SECONDS', 'DEEP_PIN_MEMORY')
        identity = {name: os.environ.get(name) for name in fields}
        identity.update(info_sha256=digest(data / 'meta/info.json'),
                        stats_sha256=digest(data / 'meta/consumption_stats_ee20_affine.v1.json'),
                        probe_sha256=digest(root / 'deep_data_probe.py'),
                        reader_sha256=digest(root / 'mix24_train.py'),
                        sampler_sha256=digest(root / 'legacy/balanced_sampler.py'),
                        decoder_sha256=digest(root / 'legacy/data.py'))
        identities = [None] * world
        dist.all_gather_object(identities, identity)
        if any(other != identities[0] for other in identities):
            raise RuntimeError('Nodes disagree on diagnostic data, settings, or code')
        x = torch.full((1024 * 1024,), float(rank + 1), device='cuda')
        dist.all_reduce(x)
        if x[0].item() != world * (world + 1) / 2:
            raise RuntimeError('NCCL initial all-reduce is incorrect')
        print(f'[RDMA COLLECTIVE PASS] rank={rank} world={world}', flush=True)
        del x
        dataset = TracedDataset(data, data / 'meta/consumption_stats_ee20_affine.v1.json')
        sampler = MixGroupedSampler(dataset, group_size=micro, num_replicas=sampler_world, rank=rank,
                                    seed=42, drop_last=True)
        expected_groups = MixGroups(dataset, batch_size=micro, num_replicas=sampler_world,
                                    rank=rank, seed=42, drop_last=True)
        epoch, offset = sampler.seek(start_step * accum * micro)
        slots = [mp.RawArray(ctypes.c_char, 8192) for _ in range(workers)]
        loader = DataLoader(dataset, batch_size=1, sampler=sampler, num_workers=workers, pin_memory=pin_memory == '1',
                            persistent_workers=True, timeout=timeout, collate_fn=traced_collate,
                            worker_init_fn=partial(worker_init, slots=slots, rank_dir=out, stack_after=warn))
        iterator = iter(loader)
        print(f'[DATA BOOT] rank={rank} workers={workers} start_step={start_step} epoch={epoch} '
              f'offset={offset} samples_per_step={accum*micro} timeout={timeout:g}s log={out}', flush=True)
        state = {'wait': None, 'generation': 0}
        state_lock = threading.Lock()
        done = threading.Event()
        report_path = out / 'stalls.jsonl'

        def snapshot(reason, current):
            workers_state = [read_slot(s) for s in slots]
            record = dict(reason=reason, rank=rank, pending=current, workers=workers_state,
                          utc=time.time(), tmpdir=os.environ.get('TMPDIR'))
            print('[DATA SNAPSHOT] ' + json.dumps(record, ensure_ascii=True), file=sys.stderr, flush=True)
            stacks = {}
            for item in workers_state:
                path = item.get('stack_file')
                if path:
                    try:
                        # Keep the current sample only; a timeout from a previous
                        # prefetched sample must not be misidentified as current.
                        with Path(path).open('rb') as stream:
                            stream.seek(0, os.SEEK_END)
                            stream.seek(max(0, stream.tell() - 16000))
                            stack = stream.read().decode(errors='replace')
                        if '[STACK SAMPLE]' in stack:
                            stack = '[STACK SAMPLE]' + stack.rsplit('[STACK SAMPLE]', 1)[-1]
                        if 'Timeout (' in stack:
                            stacks[path] = stack
                            print(f'[WORKER STACK] {path}\n{stack}', file=sys.stderr, flush=True)
                    except OSError as error:
                        print(f'[WORKER STACK ERROR] {path}: {error}', file=sys.stderr, flush=True)
            record['worker_stacks'] = stacks
            try:
                with report_path.open('a') as stream:
                    stream.write(json.dumps(record, ensure_ascii=True) + '\n')
            except OSError as error:
                print(f'[SNAPSHOT WRITE ERROR] {report_path}: {error}', file=sys.stderr, flush=True)

        def monitor():
            last = -1
            while not done.wait(1):
                with state_lock:
                    current = dict(state['wait']) if state['wait'] else None
                    generation = state['generation']
                if current and time.monotonic() - current['since_monotonic'] >= warn and generation != last:
                    last = generation
                    snapshot('consumer_wait_timeout', current)

        watcher = threading.Thread(target=monitor, daemon=True, name='deep-data-monitor')
        watcher.start()
        began = time.monotonic()
        try:
            for relative in range(steps):
                step = start_step + relative + 1
                step_start = time.monotonic()
                for mi in range(accum):
                    group_number = (step - 1) * accum + mi
                    expected_epoch, group_position = divmod(group_number, expected_groups.num_batches)
                    expected_groups.set_epoch(expected_epoch)
                    expected_items = expected_groups._batch(group_position)
                    for pos in range(micro):
                        expected_index = int(expected_items[pos][0])
                        ep_position = int(np.searchsorted(dataset.cumulative, expected_index, side='right'))
                        ep = dataset.selected[ep_position]
                        expected_start = expected_index - (int(dataset.cumulative[ep_position-1]) if ep_position else 0)
                        with state_lock:
                            state['generation'] += 1
                            state['wait'] = dict(step=step, micro=mi, sample=pos+1,
                                                 expected_flat_index=expected_index,
                                                 expected_episode=int(ep['episode_index']),
                                                 expected_scene=ep['_scene'], expected_start=expected_start,
                                                 since_monotonic=time.monotonic())
                        try:
                            batch = next(iterator)
                        except StopIteration:
                            epoch += 1
                            sampler.set_epoch(epoch)
                            iterator = iter(loader)
                            batch = next(iterator)
                        except BaseException:
                            with state_lock:
                                pending = dict(state['wait'])
                            snapshot('loader_exception', pending)
                            raise
                        with state_lock:
                            state['wait'] = None
                        if batch['actions'].shape != (1, 32, 20):
                            raise RuntimeError(f'Unexpected action shape: {tuple(batch["actions"].shape)}')
                        actual_episode = int(batch['episode_index'][0])
                        if actual_episode != int(ep['episode_index']):
                            raise RuntimeError(f'Sampler replay mismatch: expected episode={ep["episode_index"]}, '
                                               f'got={actual_episode}, step={step} micro={mi} sample={pos+1}')
                # Keep ranks aligned, as model collectives do in the real job.
                status = torch.ones(1, device='cuda')
                dist.all_reduce(status)
                if status.item() != world:
                    raise RuntimeError('NCCL per-step synchronization incorrect')
                delay = period - (time.monotonic() - step_start)
                if delay > 0:
                    time.sleep(delay)
                if rank == 0 and (relative < 3 or (relative + 1) % 10 == 0 or relative + 1 == steps):
                    elapsed = time.monotonic() - began
                    eta = elapsed / (relative + 1) * (steps - relative - 1)
                    print(f'[PROGRESS] completed={relative+1}/{steps} absolute_step={step} '
                          f'elapsed={elapsed/60:.1f}min ETA={eta/60:.1f}min', flush=True)
            dist.barrier()
            print(f'[DATA DIAGNOSTIC PASS] rank={rank} completed_steps={steps}', flush=True)
            completed = True
        finally:
            done.set()
            watcher.join(timeout=2)
    except BaseException:
        print(f'[DATA DIAGNOSTIC ERROR] rank={rank}', file=sys.stderr, flush=True)
        traceback.print_exc()
        # Abort only DataLoader children created by this rank. A worker may be
        # stuck inside a native decoder and Python's ordinary interpreter exit
        # can otherwise wait indefinitely, leaving all peers in NCCL.
        for child in getattr(iterator, '_workers', ()):
            try:
                if child.is_alive():
                    print(f'[DIAGNOSTIC CLEANUP] rank={rank} terminating own worker pid={child.pid}',
                          file=sys.stderr, flush=True)
                    child.terminate()
            except (OSError, AssertionError) as error:
                print(f'[DIAGNOSTIC CLEANUP WARNING] {error}', file=sys.stderr, flush=True)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    finally:
        # On a failure, peers can be stuck in a collective; do not hide the
        # original traceback in distributed cleanup. torchrun terminates peers.
        if completed and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
