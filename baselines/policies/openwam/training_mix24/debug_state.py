"""Lock-free diagnostic state; no torch imports or shared-filesystem hot writes."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import time

MAIN = None
WORKERS = []
CONTEXT = {}


def log(message):
    os.write(1, (message + '\n').encode('utf-8', errors='replace'))


def read(slot):
    try:
        return json.loads(slot.value.decode())
    except (ValueError, UnicodeDecodeError):
        return {}


def mark(stage, **values):
    if MAIN is None:
        return
    row = dict(CONTEXT, stage=stage, pid=os.getpid(), monotonic=time.monotonic(),
               wall_time=time.time(), **values)
    encoded = json.dumps(row, default=str).encode()
    if len(encoded) >= len(MAIN):
        raise ValueError('Debug main state exceeded shared buffer')
    MAIN.value = encoded


@contextmanager
def phase(stage, **values):
    previous = read(MAIN) if MAIN is not None else {}
    mark(stage, **values)
    try:
        yield
    except BaseException as error:
        mark('exception', failed_stage=stage, error=repr(error))
        raise
    else:
        mark(previous.get('stage', stage + '.done'))


def failure(error, stage=None):
    root = Path(os.environ['OW_DEBUG_LOCAL'])
    root.mkdir(parents=True, exist_ok=True)
    row = dict(rank=int(os.environ.get('RANK', '0')), pid=os.getpid(), wall_time=time.time(),
               stage=stage or read(MAIN).get('stage'), error=str(error), main=read(MAIN),
               workers=[read(slot) for slot in WORKERS])
    # Keep the traceback separate from the observer's earliest timeout record.
    path = root / f'failure_rank{row["rank"]}_exception.json'
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(row, indent=2, default=str) + '\n')
    os.replace(tmp, path)
    log('[DEBUG FAILURE] ' + json.dumps(row, default=str))
