"""Worker-local data-stage tracing; prints only startup, errors and stalls."""
import faulthandler
import json
import os
from pathlib import Path
import sys
import threading
import time
import traceback

_trace = None


class WorkerTrace:
    def __init__(self, root, rank, worker, timeout=30, sample_limit=256):
        self.rank, self.worker = int(rank), int(worker)
        self.timeout, self.limit = float(timeout), int(sample_limit)
        if self.timeout <= 0 or self.limit < 0:
            raise ValueError('Invalid worker diagnostic timeout or sample limit')
        self.count = 0
        self.current = None
        self.base = None
        self.timer_active = False
        self.changed = time.monotonic()
        self.generation = 0
        self.lock = threading.Lock()
        self.stop = threading.Event()
        directory = Path(root)
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / f'rank{self.rank:02d}_worker{self.worker}_pid{os.getpid()}.log'
        self.stream = self.path.open('a', buffering=1)
        self.thread = threading.Thread(target=self._watch, daemon=True,
                                       name=f'data-watch-{self.rank}-{self.worker}')
        self.thread.start()
        print(f'[DATA DEBUG] rank={self.rank} worker={self.worker} pid={os.getpid()} '
              f'stall={self.timeout:g}s trace={self.path}', flush=True)

    def begin(self, *, index, episode, scene, start):
        self.count += 1
        self.base = dict(rank=self.rank, worker=self.worker, pid=os.getpid(),
                         sample=self.count, flat_index=int(index), episode=int(episode),
                         scene=str(scene), start=int(start))
        self.current = dict(self.base)
        self.mark('begin')
        # During the initial detailed window, a C-level timer also dumps stacks
        # if a native operation holds the GIL. Avoid its per-sample overhead
        # for the rest of a long training run; the watchdog remains active.
        self.timer_active = self.count <= self.limit
        if self.timer_active:
            faulthandler.dump_traceback_later(self.timeout, repeat=False, file=self.stream)

    def mark(self, stage, **details):
        if self.current is None:
            return
        with self.lock:
            self.current = {**self.base, 'stage': stage, **details}
            self.changed = time.monotonic()
            self.generation += 1
            item = dict(self.current)
        # Trace the first few hundred samples only; after that retain the
        # active state in memory and write it if a slow phase is detected.
        if self.count <= self.limit:
            self.stream.write('[DATA PHASE] ' + json.dumps(item, ensure_ascii=False) + '\n')

    def finish(self):
        if self.timer_active:
            faulthandler.cancel_dump_traceback_later()
            self.timer_active = False
        with self.lock:
            self.current = None
            self.generation += 1

    def failed(self):
        with self.lock:
            state = dict(self.current or {})
        text = '[DATA ERROR] ' + json.dumps(state, ensure_ascii=False)
        print(text, file=sys.stderr, flush=True)
        self.stream.write(text + '\n')
        traceback.print_exc(file=self.stream)
        self.stream.flush()

    def _watch(self):
        reported = -1
        while not self.stop.wait(min(2.0, self.timeout / 4)):
            with self.lock:
                current = dict(self.current) if self.current else None
                elapsed = time.monotonic() - self.changed
                generation = self.generation
            if current is None or elapsed < self.timeout or generation == reported:
                continue
            reported = generation
            text = '[DATA STALL] ' + json.dumps({**current, 'elapsed_seconds': round(elapsed, 1),
                                                'trace': str(self.path)}, ensure_ascii=False)
            try:
                print(text, file=sys.stderr, flush=True)
                self.stream.write(text + '\n')
                faulthandler.dump_traceback(file=self.stream, all_threads=True)
                self.stream.flush()
            except Exception:
                traceback.print_exc(file=sys.stderr)


def get_worker_trace():
    """Instantiate only inside DataLoader workers, not the training process."""
    global _trace
    root = os.environ.get('COSMOS_WORKER_TRACE_ROOT', '')
    if not root:
        return None
    from torch.utils.data import get_worker_info
    info = get_worker_info()
    if info is None:
        return None
    if _trace is None:
        _trace = WorkerTrace(root, os.environ.get('RANK', '0'), info.id,
                             os.environ.get('COSMOS_WORKER_STALL_SECONDS', '30'),
                             os.environ.get('COSMOS_WORKER_TRACE_SAMPLES', '256'))
    return _trace
