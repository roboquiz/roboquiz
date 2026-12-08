"""Low-overhead per-rank stalled-phase diagnostics for distributed training."""
import faulthandler
import os
from pathlib import Path
import sys
import threading
import time
import traceback


class HangDiagnostics:
    def __init__(self, root, rank, timeout):
        self.timeout = float(timeout)
        if self.timeout <= 0:
            raise ValueError('Diagnostic timeout must be positive')
        self.rank = int(rank)
        self.root = Path(root) / '_diagnostics'
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / f'rank{self.rank:02d}.log'
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.phase = 'initializing'
        self.changed = time.monotonic()
        self.generation = 0
        self.thread = threading.Thread(target=self._watch, daemon=True,
                                       name=f'cosmos-hang-watch-rank{self.rank}')
        self.thread.start()

    def mark(self, phase):
        with self.lock:
            self.phase = phase
            self.changed = time.monotonic()
            self.generation += 1

    def _watch(self):
        last_reported = -1
        while not self.stop.wait(min(5.0, self.timeout / 4)):
            with self.lock:
                phase, changed, generation = self.phase, self.changed, self.generation
            elapsed = time.monotonic() - changed
            if elapsed < self.timeout or generation == last_reported:
                continue
            last_reported = generation
            header = (f'[STALL] rank={self.rank} pid={os.getpid()} phase={phase} '
                      f'elapsed={elapsed:.1f}s; Python thread stacks follow\n')
            try:
                with self.path.open('a', buffering=1) as stream:
                    stream.write(header)
                    faulthandler.dump_traceback(file=stream, all_threads=True)
                    stream.flush()
                print(header.strip() + f'; details={self.path}', file=sys.stderr, flush=True)
            except Exception:
                traceback.print_exc(file=sys.stderr)

    def close(self):
        self.stop.set()
        self.thread.join(timeout=2)
