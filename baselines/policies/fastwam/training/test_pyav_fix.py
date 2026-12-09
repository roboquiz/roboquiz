"""FastWAM real-data parity and late callback re-enable regressions (CPU only)."""
import os
from pathlib import Path
import sys
import tempfile

import av
import torch
from torch.utils.data import DataLoader

from mix24_adapter import FastWAMMix24


def make_dataset():
    root = Path((os.environ.get("ROBOQUIZ_DATA_ROOT") or os.environ.get("ROBOEXAM_DATA_ROOT", "./data")))
    return FastWAMMix24(root, root/'meta/consumption_stats_ee20_affine.v1.json')


def parity():
    dataset = make_dataset()
    for index in (0, 761590, 53157):
        os.environ['FASTWAM_PYAV_LOGGING'] = 'original'
        av.logging.set_level(av.logging.FATAL)
        original = dataset[index]
        os.environ['FASTWAM_PYAV_LOGGING'] = 'disabled'
        guarded = dataset[index]
        assert av.logging.get_level() is None
        assert set(original) == set(guarded)
        for key in original:
            if isinstance(original[key], torch.Tensor):
                assert torch.equal(original[key], guarded[key]), (index, key)
            else:
                assert original[key] == guarded[key], (index, key)
        print(f'[FASTWAM PYAV BITWISE PASS] index={index} all tensors/prompt match', flush=True)


class ReenableDataset:
    def __init__(self):
        self.dataset = make_dataset()

    def __len__(self):
        return 12

    def __getitem__(self, index):
        av.logging.set_level(av.logging.FATAL)
        row = self.dataset[(761590, 53157, 0)[index % 3]]
        assert av.logging.get_level() is None, 'FastWAM actual worker decoder left Python callback enabled'
        return row


def workers(context):
    os.environ['FASTWAM_PYAV_LOGGING'] = 'disabled'
    os.environ['TMPDIR'] = tempfile.mkdtemp(prefix='fw-pyav.')
    tempfile.tempdir = None
    loader = DataLoader(ReenableDataset(), batch_size=2, num_workers=2, timeout=60,
                        multiprocessing_context=context)
    count = 0
    for batch in loader:
        assert batch['video'].shape == (2, 3, 9, 384, 320)
        assert batch['action'].shape == (2, 32, 20)
        count += len(batch['prompt'])
    assert count == 12
    print(f'[FASTWAM PYAV WORKERS PASS] context={context} workers=2 samples={count}; late callback re-enable repaired', flush=True)


if __name__ == '__main__':
    if '--workers' in sys.argv:
        workers(sys.argv[sys.argv.index('--workers')+1])
    else:
        parity()
