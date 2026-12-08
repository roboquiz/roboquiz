"""Independent observer survives a training/worker thread holding the GIL."""
import json
import os
from pathlib import Path
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'common' / 'mix24_wam' / 'scripts'))
from native_worker_capture import capture, thread_state
from debug_state import read


def belongs_to(pid, root):
    for _ in range(32):
        if pid == root:
            return True
        try:
            content = Path(f'/proc/{pid}/status').read_text()
            pid = int(next(s.split()[1] for s in content.splitlines() if s.startswith('PPid:')))
        except (OSError, StopIteration, ValueError):
            return False
        if pid <= 1:
            return False
    return False


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, default=str) + '\n')
    os.replace(tmp, path)


def observe(main_pid, slots, directory, rank, stop, warn, hard):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    captured, last_snapshot = set(), 0.0
    while not stop.wait(0.5):
        rows = [read(slot) for slot in slots]
        now = time.monotonic()
        waiting_for_data = bool(rows and rows[0].get('stage') == 'data.wait'
                                and now-rows[0].get('monotonic', now) >= warn)
        if now-last_snapshot >= 5:
            write_json(directory/f'rank{rank}_latest.json', {'rank': rank, 'wall_time': time.time(), 'states': rows})
            last_snapshot = now
        for index, row in enumerate(rows):
            stage = row.get('stage', '')
            idle = stage in ('worker.ready', 'collate.done', 'idle', 'finished')
            if not stage or (idle and not (index > 0 and waiting_for_data)):
                continue
            began, pid = row.get('monotonic', now), int(row.get('pid', 0))
            age = now-began
            # Model/optimizer initialization and checkpoint I/O legitimately take
            # longer; do not apply the video-call deadline to them.
            deadline = 900 if index == 0 and any(x in stage for x in ('startup', 'initialize', 'checkpoint', 'setup_output', 'prepare_accelerate', 'build_')) else hard
            if age < warn or not belongs_to(pid, main_pid):
                continue
            level = 1 if age >= warn+60 else 0
            key = (pid, began, level)
            if key not in captured:
                captured.add(key)
                prefix = directory/f'rank{rank}_slot{index}_pid{pid}_{int(began*1e6)}_dump{level}'
                write_json(prefix.with_suffix('.state.json'), {'elapsed': age, 'state': row, 'all_states': rows})
                proc = thread_state(pid)
                try:
                    descriptors = sorted(Path(f'/proc/{pid}/fd').iterdir(), key=lambda p: int(p.name))
                    proc['fd_count'] = len(descriptors)
                    proc['fd_targets_first128'] = {}
                    for descriptor in descriptors[:128]:
                        try:
                            proc['fd_targets_first128'][descriptor.name] = os.readlink(descriptor)
                        except OSError:
                            pass
                except OSError as error:
                    proc['fd_error'] = repr(error)
                write_json(prefix.with_suffix('.proc.json'), proc)
                try:
                    capture(pid, prefix.with_suffix('.native.txt'))
                except Exception as error:
                    prefix.with_suffix('.capture_error.txt').write_text(traceback.format_exc())
                    os.write(2, f'[NATIVE CAPTURE ERROR] rank={rank} pid={pid} {error}\n'.encode())
                os.write(2, f'[DEBUG STALL] rank={rank} pid={pid} phase={stage} elapsed={age:.1f}s capture={prefix}\n'.encode())
            if not idle and age >= deadline:
                failure_path = directory/f'failure_rank{rank}.json'
                if not failure_path.exists():
                    write_json(failure_path, {'rank': rank, 'pid': pid, 'wall_time': time.time(),
                               'stage': stage, 'error': f'Unchanged phase exceeded {deadline}s', 'states': rows})
        try:
            os.kill(main_pid, 0)
        except ProcessLookupError:
            break
