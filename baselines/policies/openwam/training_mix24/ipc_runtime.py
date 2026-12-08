"""Fail early if multiprocessing cannot create its temporary AF_UNIX socket."""
from multiprocessing.connection import Listener
import os
from pathlib import Path
import tempfile


def verify_ipc():
    requested = os.environ.get('TMPDIR')
    if not requested or not Path(requested).is_absolute():
        raise RuntimeError(f'TMPDIR must be an absolute private node-local directory: {requested!r}')
    resolved = tempfile.gettempdir()
    if os.path.realpath(resolved) != os.path.realpath(requested):
        raise RuntimeError(f'TMPDIR is not usable: requested={requested!r}, actual={resolved!r}')
    try:
        with Listener(family='AF_UNIX') as listener:
            address = listener.address
    except OSError as error:
        raise RuntimeError(f'Multiprocessing AF_UNIX socket failed under TMPDIR={requested!r} '
                           f'(path length={len(os.fsencode(requested))} bytes): {error}') from error
    print(f'[IPC PASS] TMPDIR={requested} socket={address} socket_bytes={len(os.fsencode(address))}', flush=True)
