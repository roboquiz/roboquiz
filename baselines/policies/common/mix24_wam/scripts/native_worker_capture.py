"""Parent-side native stack capture: remains alive when a worker holds the GIL."""
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback


def allow_capture():
    # Allow this job's separately launched profiler through Linux Yama.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(0x59616d61, ctypes.c_ulong(-1), 0, 0, 0):
        raise OSError(ctypes.get_errno(), 'PR_SET_PTRACER failed')


def capture(pid, destination):
    result = subprocess.run(
        [os.environ['COSMOS_PYSPY'], 'dump', '--pid', str(pid), '--native', '--full-filenames'],
        capture_output=True, text=True, timeout=20)
    destination.write_text(result.stdout + '\nSTDERR:\n' + result.stderr)
    if result.returncode or not result.stdout.strip():
        raise RuntimeError(f'Native capture failed: {result.returncode}: {result.stderr}')


def thread_state(pid):
    """Capture kernel wait locations even for threads without Python frames."""
    root = Path('/proc') / str(pid)
    result = {'pid': pid, 'threads': {}}
    for name in ('status', 'maps'):
        try:
            result[name] = (root / name).read_text()
        except OSError as exc:
            result[name] = str(exc)
    for task in sorted((root / 'task').glob('*')):
        values = {}
        for name in ('comm', 'status', 'wchan', 'syscall'):
            try:
                values[name] = (task / name).read_text()
            except OSError as exc:
                values[name] = str(exc)
        result['threads'][task.name] = values
    return result


def monitor(slots, directory, thresholds, stop=None, interval=1):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if isinstance(thresholds, (int, float)):
        thresholds = (thresholds,)
    thresholds = tuple(sorted(set(float(t) for t in thresholds)))
    if not thresholds or thresholds[0] <= 0:
        raise ValueError('Capture thresholds must be positive')
    stop = stop or threading.Event()
    captured = set()
    while not stop.wait(interval):
        for worker, slot in enumerate(slots):
            # Written by one worker, read without a Python/OS lock: a hung writer
            # cannot stop the observer. A torn observation can only delay a dump.
            pid, began, index = slot[:]
            if pid <= 0 or began <= 0:
                continue
            for number, threshold in enumerate(thresholds, 1):
                key = (pid, began, number)
                if key in captured or time.monotonic()-began < threshold:
                    continue
                if list(slot[:]) != [pid, began, index]:
                    break  # The sample completed or changed while observing it.
                captured.add(key)
                prefix = directory / (f'worker{worker}_pid{int(pid)}_sample{int(index)}'
                                      f'_start{int(began*1e6)}_dump{number}')
                try:
                    prefix.with_suffix('.json').write_text(json.dumps(dict(
                        pid=int(pid), worker=worker, index=int(index), threshold=threshold,
                        elapsed=time.monotonic()-began), indent=2))
                    prefix.with_suffix('.proc.json').write_text(json.dumps(thread_state(int(pid)), indent=2))
                    capture(int(pid), prefix.with_suffix('.native.txt'))
                    print(f'[NATIVE CAPTURE] {prefix}.native.txt', flush=True)
                except Exception as exc:
                    print(f'[NATIVE CAPTURE ERROR] {exc}', flush=True)
                    try:
                        prefix.with_suffix('.error.txt').write_text(repr(exc))
                    except OSError:
                        traceback.print_exc()


def start_monitor(slots, directory, thresholds):
    threading.Thread(target=monitor, args=(slots, directory, thresholds), daemon=True).start()


def _blocked_child(connection):
    allow_capture()
    connection.send(os.getpid())
    # PyDLL deliberately retains the GIL, like the suspected native hang.
    ctypes.PyDLL(None).sleep(4)


if __name__ == '__main__':
    import multiprocessing as mp
    target = Path(sys.argv[1])
    ctx = mp.get_context('fork')
    parent, child = ctx.Pipe(duplex=False)
    process = ctx.Process(target=_blocked_child, args=(child,))
    process.start()
    child.close()
    try:
        if not parent.poll(10):
            raise RuntimeError('Native capture test child did not start')
        pid = parent.recv()
        time.sleep(0.2)
        capture(pid, target)
        if 'sleep' not in target.read_text():
            raise RuntimeError('Profiler did not resolve the native sleeping frame')
    finally:
        process.join(timeout=5)
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)
        parent.close()
    print(f'[NATIVE CAPTURE PREFLIGHT PASS] {target}', flush=True)
