"""Validate the long-run guard and two native captures of a GIL-held worker."""
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest

from native_worker_capture import _blocked_child, monitor
from debug_8gpu_native_entry import validate_native_diagnostic, trainer


class NativeLongDebugTest(unittest.TestCase):
    def arguments(self, **changes):
        values = dict(diagnostic_no_checkpoints=True, max_steps=1000, resume=None,
                      sample_after=False, workers=2, global_batch=48, micro_batch_per_gpu=1)
        return SimpleNamespace(**(values | changes))

    def test_no_checkpoints_for_entire_run(self):
        args = self.arguments(save_every=5000)
        validate_native_diagnostic(args)
        self.assertFalse(any(trainer.should_save_checkpoint(args, step) for step in range(1, 1001)))
        # Ordinary trainer validation must remain unchanged by merely importing this entry.
        with self.assertRaises(ValueError):
            trainer.validate_diagnostic_mode(args)
        for bad in [dict(max_steps=1001), dict(max_steps=0), dict(resume='checkpoint'),
                    dict(sample_after=True), dict(diagnostic_no_checkpoints=False),
                    dict(workers=0), dict(global_batch=384), dict(micro_batch_per_gpu=8)]:
            with self.assertRaises(ValueError):
                validate_native_diagnostic(self.arguments(**bad))

    def test_two_native_captures_while_child_holds_gil(self):
        profiler = os.environ.get('COSMOS_PYSPY') or shutil.which('py-spy')
        if not profiler:
            self.skipTest('py-spy is required for native profiler integration')
        os.environ.setdefault('COSMOS_PYSPY', profiler)
        ctx = mp.get_context('fork')
        parent, child = ctx.Pipe(duplex=False)
        process = ctx.Process(target=_blocked_child, args=(child,))
        stop = threading.Event()
        process.start()
        child.close()
        observer = None
        try:
            self.assertTrue(parent.poll(10))
            pid = parent.recv()
            slots = [[pid, time.monotonic(), 571515]]
            with tempfile.TemporaryDirectory(prefix='cosmos-native-monitor-') as directory:
                observer = threading.Thread(target=monitor,
                    args=(slots, directory, (0.2, 1.2), stop, 0.05), daemon=True)
                observer.start()
                process.join(timeout=10)
                self.assertEqual(process.exitcode, 0)
                stop.set()
                observer.join(timeout=25)
                self.assertFalse(observer.is_alive())
                files = sorted(Path(directory).glob('*.native.txt'))
                self.assertEqual(len(files), 2)
                self.assertFalse(list(Path(directory).glob('*.error.txt')))
                for f in files:
                    self.assertIn('sleep', f.read_text())
                states = list(Path(directory).glob('*.proc.json'))
                self.assertEqual(len(states), 2)
                self.assertTrue(all(json.loads(f.read_text())['threads'] for f in states))
        finally:
            stop.set()
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)
            parent.close()
            if observer:
                observer.join(timeout=25)


if __name__ == '__main__':
    unittest.main()
