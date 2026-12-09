#!/usr/bin/env bash
# Read-only cloud-vs-local video decoding probe. No GPU, model, or downloads.
# Optional: PROBE_WORKERS=4 PROBE_TIMEOUT_SECONDS=40 PROBE_REPEATS=3 bash <this-script>
exec 2>&1
set -Eeuo pipefail
trap 'rc=$?; printf "[ERROR] line=%s exit=%s command=%s\n" "$LINENO" "$rc" "$BASH_COMMAND"' ERR
trap 'rc=$?; printf "[EXIT] code=%s\n" "$rc"' EXIT
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${COSMOS_PYTHON:-${WORK_ROOT:-./upstream_sources}/venvs/cosmos3-ready-v2/bin/python}"
export COSMOS_LEGACY_TRAIN="${COSMOS_LEGACY_TRAIN:-$HERE/legacy}"
export PROBE_WORKERS="${PROBE_WORKERS:-32}"
export PROBE_TIMEOUT_SECONDS="${PROBE_TIMEOUT_SECONDS:-40}"
export PROBE_REPEATS="${PROBE_REPEATS:-3}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
[[ -x "$PYTHON_BIN" && -f "$COSMOS_LEGACY_TRAIN/data.py" ]] || { echo '[STOP] Python or training data.py unavailable'; exit 2; }
for value in "$PROBE_WORKERS" "$PROBE_TIMEOUT_SECONDS" "$PROBE_REPEATS"; do
 [[ "$value" =~ ^[1-9][0-9]*$ ]] || { echo '[STOP] Probe options must be positive integers'; exit 2; }
done
(( PROBE_WORKERS <= 64 && PROBE_TIMEOUT_SECONDS <= 300 && PROBE_REPEATS <= 100 )) || { echo '[STOP] Probe options exceed safe limits'; exit 2; }
echo "[BOOT] Read-only decode test; host=$(hostname); python=$PYTHON_BIN; parallel=$PROBE_WORKERS; per-test timeout=${PROBE_TIMEOUT_SECONDS}s"
command -v timeout >/dev/null || { echo '[STOP] GNU timeout not found in job image'; exit 2; }
timeout "$((PROBE_TIMEOUT_SECONDS * 2 + 90))s" "$PYTHON_BIN" -B -u - <<'PY'
import hashlib
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from datetime import timedelta

print('[BOOT] Importing the same data reader as the training job', flush=True)
sys.path.insert(0, os.environ['COSMOS_LEGACY_TRAIN'])
from data import decode_frames

distributed = os.environ.get('PROBE_DISTRIBUTED', '0') == '1'
rank = int(os.environ.get('RANK', '0'))
if distributed:
    import torch.distributed as dist
    dist.init_process_group('gloo', timeout=timedelta(seconds=300))
    rank = dist.get_rank()
    print(f'[DIST] rank={rank} world={dist.get_world_size()} host={os.uname().nodename}', flush=True)

video = (Path((os.environ.get('ROBOQUIZ_DATA_ROOT') or os.environ.get('ROBOEXAM_DATA_ROOT', './data')))
         / 'policy_mix24_clean2400_sdk_ee20_25hz_instruction_20261029_v2'
         / 'videos/observation.images.cam_left_wrist/chunk-000/file-154.mp4')
expected_digest = '0b38fafa9d365a985ef13dbc9f25ebc0df9487b266aea4eab3433639faa4cd1c'
times = [53.91999816894531, 54.08000183105469, 54.2400016784668,
         54.400001525878906, 54.560001373291016, 54.720001220703125,
         54.880001068115234, 55.04000076293945, 55.20000076293945]
repeats = int(os.environ['PROBE_REPEATS'])


def worker(worker_id):
    try:
        started = time.monotonic()
        for _ in range(repeats):
            frames = decode_frames(video, times)
            if len(frames) != 9:
                raise RuntimeError(f'Expected 9 frames, got {len(frames)}')
        print(f'[PASS] node_rank={rank} worker={worker_id} seconds={time.monotonic()-started:.2f}', flush=True)
    except Exception as error:
        print(f'[FAIL] node_rank={rank} worker={worker_id} {type(error).__name__}: {error}', flush=True)
        raise


print(f'[ENV] host={os.uname().nodename} python={sys.executable} video={video}', flush=True)
started = time.monotonic()
with video.open('rb') as stream:
    digest = hashlib.file_digest(stream, 'sha256').hexdigest()
print(f'[FILE] sha256={digest} matches_local={digest == expected_digest} '
      f'seconds={time.monotonic()-started:.2f}', flush=True)
if digest != expected_digest:
    raise RuntimeError('Video content differs from the known local copy; stop before decoding')

passed = True
for count in (1, int(os.environ['PROBE_WORKERS'])):
    limit = int(os.environ['PROBE_TIMEOUT_SECONDS'])
    if distributed:
        dist.barrier()
    print(f'[START] node_rank={rank} processes={count} iterations={repeats} timeout={limit}s', flush=True)
    context = mp.get_context('fork')
    processes = [context.Process(target=worker, args=(i,)) for i in range(count)]
    for process in processes:
        process.start()
    deadline = time.monotonic() + limit
    while any(process.is_alive() for process in processes) and time.monotonic() < deadline:
        time.sleep(0.2)
    hanging = [i for i, process in enumerate(processes) if process.is_alive()]
    for process in processes:
        if process.is_alive():
            process.terminate()  # Only this probe's own child processes.
    for process in processes:
        process.join(timeout=1)
    failed = [i for i, process in enumerate(processes) if process.exitcode != 0]
    print(f'[RESULT] node_rank={rank} processes={count} hanging={hanging} failed={failed}', flush=True)
    if failed:
        passed = False
    # All nodes must execute the same barriers even if one node failed.
    if distributed:
        states = [None] * dist.get_world_size()
        dist.all_gather_object(states, dict(rank=rank, host=os.uname().nodename,
                                           processes=count, hanging=hanging, failed=failed))
        if rank == 0:
            print('[NODE SUMMARY] ' + repr(states), flush=True)
        passed = passed and all(not state['failed'] for state in states)
    if not passed:
        break
if distributed:
    dist.destroy_process_group()
if not passed:
    sys.exit(1)
print(f'[DONE] node_rank={rank} both single-process and concurrent tests passed', flush=True)
PY
