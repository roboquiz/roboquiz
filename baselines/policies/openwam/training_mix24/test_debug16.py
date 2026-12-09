"""CPU fault injection and bitwise data checks for the debug instrumentation."""
import ctypes
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import subprocess
import socket
import sys
import tempfile
import time
import unittest

import debug_state as state
from debug_observer import belongs_to, observe

HERE = Path(__file__).resolve().parent


def blocked(slot):
    sys.path.insert(0, str(HERE.parents[1] / 'common' / 'mix24_wam' / 'scripts'))
    from native_worker_capture import allow_capture
    allow_capture()
    slot.value = json.dumps({'pid': os.getpid(), 'monotonic': time.monotonic(),
                             'stage': 'video.decode_next', 'flat_index': 571515}).encode()
    ctypes.PyDLL(None).sleep(8)  # deliberately holds the GIL


class DebugTests(unittest.TestCase):
    def test_phase_and_pid_scope(self):
        state.MAIN = mp.get_context('spawn').RawArray('c', 16384)
        state.mark('before')
        with state.phase('test'):
            self.assertEqual(state.read(state.MAIN)['stage'], 'test')
        self.assertEqual(state.read(state.MAIN)['stage'], 'before')
        self.assertTrue(belongs_to(os.getpid(), os.getpid()))
        self.assertFalse(belongs_to(1, os.getpid()))

    def test_independent_native_observer_captures_gil_hang(self):
        profiler = os.environ.get('COSMOS_PYSPY') or shutil.which('py-spy')
        if not profiler:
            self.skipTest('py-spy is required for native profiler integration')
        os.environ.setdefault('COSMOS_PYSPY', profiler)
        ctx = mp.get_context('spawn')
        slot, stop = ctx.RawArray('c', 16384), ctx.Event()
        folder = Path(tempfile.mkdtemp(prefix='owdbg_native_test_'))
        child = ctx.Process(target=blocked, args=(slot,))
        child.start()
        watcher = ctx.Process(target=observe, args=(child.pid, [slot], str(folder), 0, stop, .5, 2))
        watcher.start()
        try:
            deadline = time.monotonic()+15
            while not (folder/'failure_rank0.json').exists() and time.monotonic() < deadline:
                time.sleep(.1)
            self.assertTrue((folder/'failure_rank0.json').exists(), str(folder))
            files = list(folder.glob('*.native.txt'))
            self.assertTrue(files, str(folder))
            self.assertTrue(any('sleep' in f.read_text() for f in files))
        finally:
            stop.set(); watcher.join(timeout=5)
            if watcher.is_alive(): watcher.terminate(); watcher.join(timeout=5)
            child.join(timeout=1)
            if child.is_alive(): child.terminate(); child.join(timeout=5)

    def test_supervisor_timeout_preserves_evidence(self):
        root = Path(tempfile.mkdtemp(prefix='owdbg_supervisor_test_'))
        env = dict(os.environ, OW_DEBUG_LOCAL=str(root/'local'), OW_DEBUG_SHARED=str(root/'shared'),
                   OW_DEBUG_JOB=str(root/'job'), OW_DEBUG_STAGE='synthetic', NODE_RANK='0',
                   OW_DEBUG_STAGE_TIMEOUT='1', OW_DEBUG_CAPTURE_GRACE='1')
        result = subprocess.run([sys.executable, str(HERE/'debug_supervisor.py'), sys.executable,
                                '-c', 'import time; time.sleep(60)'], env=env, capture_output=True, text=True, timeout=30)
        self.assertNotEqual(result.returncode, 0)
        self.assertTrue((root/'shared/stage_result.json').exists(), result.stdout+result.stderr)
        self.assertTrue(list((root/'job/_failures').glob('*.json')))

    def test_supervisor_cleans_only_its_separate_session_children(self):
        root = Path(tempfile.mkdtemp(prefix='owdbg_children_test_'))
        env = dict(os.environ, OW_DEBUG_LOCAL=str(root/'local'), OW_DEBUG_SHARED=str(root/'shared'),
                   OW_DEBUG_JOB=str(root/'job'), OW_DEBUG_STAGE='synthetic', NODE_RANK='0',
                   OW_DEBUG_STAGE_TIMEOUT='1', OW_DEBUG_CAPTURE_GRACE='1')
        code = ('import subprocess,sys,os,time; from pathlib import Path; '
                'p=subprocess.Popen([sys.executable,"-c","import time; time.sleep(60)"],start_new_session=True); '
                'Path(os.environ["OW_DEBUG_LOCAL"],"child.pid").write_text(str(p.pid)); time.sleep(60)')
        unrelated = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
        try:
            result = subprocess.run([sys.executable, str(HERE/'debug_supervisor.py'), sys.executable, '-c', code],
                                    env=env, capture_output=True, text=True, timeout=30)
            self.assertNotEqual(result.returncode, 0)
            from debug_supervisor import process_identity
            child = process_identity(int((root/'local/child.pid').read_text()))
            self.assertTrue(child is None or child['state'] == 'Z', child)
            self.assertIsNone(unrelated.poll(), 'Supervisor affected an unrelated process')
        finally:
            unrelated.terminate(); unrelated.wait(timeout=5)

    def test_evidence_sync_excludes_unix_sockets(self):
        root = Path(tempfile.mkdtemp(prefix='owdbg_sync_test_'))
        source, target = root/'source', root/'target'
        source.mkdir()
        (source/'evidence.json').write_text('{"ok": true}')
        with socket.socket(socket.AF_UNIX) as sock:
            sock.bind(str(source/'ipc.socket'))
            result = subprocess.run([sys.executable, str(HERE/'debug_supervisor.py'), '--copy', str(source), str(target)],
                                    capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((target/'evidence.json').is_file())
        self.assertFalse((target/'ipc.socket').exists())


def check_data():
    import numpy as np
    import torch
    from mix24_dataset import OpenWAMMix24Dataset
    from openwam.dataloader.collate import openwam_collate
    import debug_hooks
    root = Path((os.environ.get("ROBOQUIZ_DATA_ROOT") or os.environ.get("ROBOEXAM_DATA_ROOT", "./data")))
    dataset = OpenWAMMix24Dataset(root, root/'meta/consumption_stats_ee20_affine.v1.json',
                                  './upstream_sources')
    baseline = dataset[0]
    slot = mp.get_context('spawn').RawArray('c', 8192)
    debug_hooks.worker_init(0, None, [slot], tempfile.gettempdir())
    observed = dataset[0]
    assert baseline['prompt'] == observed['prompt'] and baseline['episode_index'] == observed['episode_index']
    for key in ('action', 'action_mask', 'proprio', 'proprio_mask', 'video_mask'):
        assert torch.equal(baseline[key], observed[key]), key
    assert all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(baseline['video'], observed['video']))
    a = openwam_collate([baseline]); b = debug_hooks.collate([observed], openwam_collate)
    assert torch.equal(a[0]['video'], b[0]['video'])
    print('[BITWISE DATA PASS] original and observed video/actions/proprio/collator match')


def check_fixed_loader():
    import setuptools  # enable the same distutils shim as the training entry
    import torch
    from accelerate.data_loader import DataLoaderShard
    from openwam.dataloader.collate import openwam_collate
    import openwam.train.openwam_trainer as module
    from mix24_dataset import OpenWAMMix24Dataset
    import debug_hooks
    local = tempfile.mkdtemp(prefix='owfix.')
    os.environ.update(OW_DEBUG_LOCAL=local, TMPDIR=local, OW_DEBUG_STAGE='fixed', RANK='0')
    tempfile.tempdir = None
    ctx = mp.get_context('spawn')
    state.MAIN = ctx.RawArray('c', 16384)
    state.WORKERS = [ctx.RawArray('c', 8192) for _ in range(2)]
    root = Path((os.environ.get("ROBOQUIZ_DATA_ROOT") or os.environ.get("ROBOEXAM_DATA_ROOT", "./data")))
    dataset = OpenWAMMix24Dataset(root, root/'meta/consumption_stats_ee20_affine.v1.json',
                                  './upstream_sources')
    debug_hooks.install(module)
    loader = DataLoaderShard(dataset, batch_size=1, num_workers=2, timeout=30, collate_fn=openwam_collate)
    debug_hooks.instrument_loader(loader.base_dataloader)
    iterator = iter(loader)
    first = next(iterator)
    expected = first[0]['action'].clone()
    first[0]['action'].add_(1)
    second = next(iterator)
    assert torch.equal(second[0]['action'], expected)
    for slot in state.WORKERS:
        pid = state.read(slot).get('pid')
        if pid:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                continue
            raise AssertionError(f'Fixed control left prefetch worker alive: {pid}')
    iterator.close()
    print('[FIXED LOADER PASS] independent cached batches; prefetch workers stopped')


if __name__ == '__main__':
    if '--data' in sys.argv:
        check_data()
    elif '--fixed-loader' in sys.argv:
        check_fixed_loader()
    else:
        unittest.main()
