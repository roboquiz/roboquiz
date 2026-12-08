"""Supervise only this diagnostic's process group and persist node-local evidence."""
import json
import os
from pathlib import Path
import shutil
import signal
import stat
import subprocess
import sys
import time


def telemetry(local):
    row = {'wall_time': time.time(), 'pid': os.getpid()}
    for name in ('memory.current', 'memory.events', 'memory.max', 'pids.current', 'pids.max'):
        path = Path('/sys/fs/cgroup')/name
        if path.is_file():
            row[name] = path.read_text()
    row['dev_shm'] = shutil.disk_usage('/dev/shm')._asdict()
    try:
        r = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu', '--format=csv,noheader'],
                           capture_output=True, text=True, timeout=5)
        row['gpu'] = r.stdout if r.returncode == 0 else r.stderr
    except Exception as error:
        row['gpu'] = repr(error)
    with (local/'telemetry.jsonl').open('a') as stream:
        stream.write(json.dumps(row)+'\n')


def process_identity(pid):
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(') ', 1)[1].split()
        return {'parent': int(fields[1]), 'birth': fields[19], 'state': fields[0]}
    except (OSError, IndexError, ValueError):
        return None


def remember_children(process):
    owned = getattr(process, '_debug_owned', {})
    process._debug_owned = owned
    root = process_identity(process.pid)
    if not root or process.poll() is not None:
        return
    if not hasattr(process, '_debug_root_birth'):
        process._debug_root_birth = root['birth']
    if root['birth'] != process._debug_root_birth:
        return
    members = {process.pid}
    rows = {}
    for path in Path('/proc').iterdir():
        if path.name.isdigit():
            identity = process_identity(int(path.name))
            if identity:
                rows[int(path.name)] = identity
    while True:
        found = {pid for pid, row in rows.items() if row['parent'] in members}
        if found.issubset(members):
            break
        members.update(found)
    owned.update({pid: rows[pid]['birth'] for pid in members if pid in rows})


def terminate(process):
    remember_children(process)
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=8)
    # Torch elastic ranks create their own sessions. They are not necessarily
    # in torchrun's process group; retain and verify their birth IDs, including
    # workers/observers that may have been reparented after torchrun exited.
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for pid, birth in process._debug_owned.items():
            current = process_identity(pid)
            if current and current['birth'] == birth and current['state'] != 'Z':
                try:
                    os.kill(pid, sig)
                except ProcessLookupError:
                    pass
        if sig == signal.SIGTERM:
            time.sleep(.5)


def ignore_nonfiles(directory, names):
    ignored = []
    for name in names:
        path = Path(directory)/name
        if name.endswith('.tmp') or name.startswith('pymp-'):
            ignored.append(name)
            continue
        try:
            mode = path.lstat().st_mode
            if not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
                ignored.append(name)
        except OSError:
            ignored.append(name)
    return ignored


def supervise(command):
    local = Path(os.environ['OW_DEBUG_LOCAL']); local.mkdir(parents=True, exist_ok=True)
    shared = Path(os.environ['OW_DEBUG_SHARED']); shared.mkdir(parents=True, exist_ok=True)
    failures = Path(os.environ['OW_DEBUG_JOB'])/'_failures'; failures.mkdir(parents=True, exist_ok=True)
    rank = os.environ['NODE_RANK']; stage = os.environ['OW_DEBUG_STAGE']
    process = subprocess.Popen(command, start_new_session=True)
    (local/'supervisor.json').write_text(json.dumps({'root_pid': process.pid, 'command': command, 'stage': stage}))
    copier, copied_at, sampled_at, failed_at = None, 0., 0., None
    started = time.monotonic()
    try:
        while process.poll() is None:
            now = time.monotonic()
            if now-sampled_at >= 10:
                remember_children(process)
                telemetry(local); sampled_at = now
            if copier and copier.poll() is None and now-copied_at > 20:
                terminate(copier); copier = None
                print(f'[DEBUG WARNING] Shared evidence copy timed out; local evidence={local}', flush=True)
            if (not copier or copier.poll() is not None) and now-copied_at >= 10:
                copier = subprocess.Popen([sys.executable, __file__, '--copy', str(local), str(shared)], start_new_session=True)
                copied_at = now
            own_failures = sorted(local.rglob('failure_rank*.json'))
            if own_failures:
                for path in own_failures:
                    shutil.copy2(path, failures/f'node{rank}_{stage}_{path.name}')
            if own_failures or any(failures.glob('*.json')):
                failed_at = failed_at or now
                if now-failed_at >= float(os.environ.get('OW_DEBUG_CAPTURE_GRACE', '30')):
                    print(f'[DEBUG STOP] evidence retained; terminating only this diagnostic group pid={process.pid}', flush=True)
                    terminate(process)
                    break
            if now-started > int(os.environ.get('OW_DEBUG_STAGE_TIMEOUT', '5400')):
                (failures/f'node{rank}_{stage}_walltimeout.json').write_text(json.dumps({'stage': stage, 'error': 'Stage wall timeout'}))
                failed_at = failed_at or now
            time.sleep(.5)
        code = process.wait()
        telemetry(local)
        (local/'stage_result.json').write_text(json.dumps({'stage': stage, 'node': rank, 'exit_code': code,
              'elapsed_seconds': time.monotonic()-started, 'failure_observed': failed_at is not None}, indent=2))
        if code:
            (failures/f'node{rank}_{stage}_exit.json').write_text(json.dumps({'stage': stage, 'exit_code': code, 'wall_time': time.time()}))
        if copier:
            terminate(copier)
        try:
            result = subprocess.run([sys.executable, __file__, '--copy', str(local), str(shared)], timeout=25)
            copied = result.returncode == 0
        except subprocess.TimeoutExpired:
            copied = False
        if not copied:
            print(f'[DEBUG WARNING] Evidence remains node-local: {local}', flush=True)
        print(f'[STAGE EXIT] stage={stage} node={rank} code={code} shared={shared} local={local}', flush=True)
        return code or (1 if failed_at is not None else 0)
    finally:
        terminate(process)
        if copier:
            terminate(copier)


if __name__ == '__main__':
    if sys.argv[1] == '--copy':
        shutil.copytree(sys.argv[2], sys.argv[3], dirs_exist_ok=True, ignore=ignore_nonfiles)
    else:
        raise SystemExit(supervise(sys.argv[1:]))
