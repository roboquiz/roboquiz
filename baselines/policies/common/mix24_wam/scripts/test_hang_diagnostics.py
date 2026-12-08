"""CPU checks for timeout diagnostics and preservation of originating errors."""
import contextlib
import io
from pathlib import Path
import runpy
import sys
import tempfile
import time
import types
import unittest
from unittest import mock

import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'legacy'))
from hang_diagnostics import HangDiagnostics


class SlowDataset(Dataset):
    def __len__(self):
        return 1

    def __getitem__(self, index):
        time.sleep(1)
        return index


class DiagnosticsTest(unittest.TestCase):
    def test_stall_reports_phase_and_threads(self):
        with tempfile.TemporaryDirectory() as directory:
            watchdog = HangDiagnostics(directory, rank=6, timeout=0.1)
            try:
                watchdog.mark('step=22 micro=0 data_loading')
                deadline = time.monotonic() + 3
                while not watchdog.path.exists() and time.monotonic() < deadline:
                    time.sleep(0.025)
                self.assertTrue(watchdog.path.exists())
                contents = watchdog.path.read_text()
                self.assertIn('rank=6', contents)
                self.assertIn('step=22 micro=0 data_loading', contents)
                self.assertIn('Thread', contents)
            finally:
                watchdog.close()

    def test_dataloader_timeout_surfaces_worker_stall(self):
        loader = DataLoader(SlowDataset(), num_workers=1, timeout=0.1)
        with self.assertRaisesRegex(RuntimeError, 'timed out'):
            next(iter(loader))

    def test_original_exception_printed_without_destroy_on_failure(self):
        data = types.ModuleType('data')
        data.RoboDojoDataset = type('RoboDojoDataset', (), {})
        train = types.ModuleType('train')
        train.TaskEpisodeBalancedGroupedSampler = type('GroupedSampler', (), {})
        train.DIAGNOSTIC = train.PROGRESS = train.TRACKER = None

        def fail():
            raise RuntimeError('synthetic originating data error')

        train.main = fail
        sampler = types.ModuleType('balanced_sampler')
        sampler.TaskEpisodeBalancedBatchSampler = type('BatchSampler', (), {})
        sampler.splitmix64 = lambda value: value
        errors = io.StringIO()
        modules = {'data': data, 'train': train, 'balanced_sampler': sampler}
        with mock.patch.dict(sys.modules, modules), \
             mock.patch.object(dist, 'is_initialized', return_value=True), \
             mock.patch.object(dist, 'destroy_process_group') as destroy, \
             contextlib.redirect_stderr(errors):
            with self.assertRaisesRegex(RuntimeError, 'synthetic originating data error'):
                runpy.run_path(str(ROOT / 'mix24_train.py'), run_name='__main__')
        self.assertIn('[TRAIN ERROR]', errors.getvalue())
        self.assertIn('synthetic originating data error', errors.getvalue())
        destroy.assert_not_called()


if __name__ == '__main__':
    unittest.main()
