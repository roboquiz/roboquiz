"""Fail early on mismatched source, checkpoint, runtime or accelerator assets."""
import argparse
import ctypes
import importlib.metadata
import os
from pathlib import Path
import sys

import setuptools  # noqa: F401 -- enable the distutils shim before DeepSpeed
import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1] / 'common' / 'mix24_wam' / 'scripts' / 'legacy'))
from runtime import source_commit  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu-count', type=int, default=8)
    args = parser.parse_args()
    from ipc_runtime import verify_ipc
    verify_ipc()
    src, model = Path(os.environ['OPENWAM_SOURCE']), Path(os.environ['OPENWAM_FOUNDATION'])
    expected = '090c4d41668fcb238d77d3d5a2da9183088b119c'
    commit = source_commit(src)
    if commit != expected:
        raise RuntimeError(f'OpenWAM source mismatch: {commit} != {expected}')
    if not torch.cuda.is_available() or torch.cuda.device_count() != args.gpu_count:
        raise RuntimeError(f'Expected {args.gpu_count} visible CUDA GPUs; found {torch.cuda.device_count()}')
    for library in ('libGL.so.1', 'libGLX.so.0', 'libGLdispatch.so.0', 'libglib-2.0.so.0', 'libgthread-2.0.so.0'):
        try:
            ctypes.CDLL(library)
        except OSError as error:
            raise RuntimeError(f'Cannot load required system library {library}; graphics runtime: '
                               f'{os.environ.get("OPENWAM_GRAPHICS_ROOT", "unset")}: {error}') from error
    from openwam.dataloader.registry import register_dataset  # noqa: F401
    import deepspeed  # noqa: F401
    import av  # noqa: F401
    import cv2
    import numpy  # noqa: F401
    import pyarrow  # noqa: F401
    import wandb  # noqa: F401
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(model / 'tokenizer/google/umt5-xxl'), local_files_only=True)
    if not tokenizer('openwam offline check')['input_ids']:
        raise RuntimeError('Local tokenizer returned no token IDs')
    with safe_open(model / 'checkpoint_step_154000.safetensors', framework='pt', device='cpu') as f:
        keys = list(f.keys())
        if not keys:
            raise RuntimeError('Empty foundation checkpoint')
    for package in ('torch', 'deepspeed', 'accelerate', 'transformers', 'diffusers', 'av'):
        print(f'[ENV] {package}={importlib.metadata.version(package)}', flush=True)
    cudnn_version = torch.backends.cudnn.version()
    if not torch.backends.cudnn.is_available() or cudnn_version is None:
        raise RuntimeError('cuDNN is unavailable in the configured runtime')
    print(f'[ENV] cv2={cv2.__version__} source={cv2.__file__} cudnn={cudnn_version}', flush=True)
    for index in range(args.gpu_count):
        device = torch.device('cuda', index)
        value = torch.ones((1, 4, 8, 8), device=device)
        weight = torch.ones((4, 4, 3, 3), device=device)
        result = torch.nn.functional.conv2d(value, weight)
        torch.cuda.synchronize(device)
        if not torch.isfinite(result).all():
            raise RuntimeError(f'Non-finite convolution result on GPU {index}')
        print(f'[GPU PASS] index={index} name={torch.cuda.get_device_name(index)}', flush=True)
        del value, weight, result
    print(f'[ENV] official_source={commit} foundation_tensors={len(keys)} cuda_gpus={torch.cuda.device_count()}', flush=True)

    from mix24_dataset import OpenWAMMix24Dataset
    from pyav_runtime import configure_logging
    configure_logging()
    from openwam.dataloader.collate import openwam_collate
    root = Path(os.environ['MIX_DATA'])
    dataset = OpenWAMMix24Dataset(root, root / 'meta/consumption_stats_ee20_affine.v1.json',
                                  os.environ['OPENWAM_STATS'])
    workers = int(os.environ.get('DATA_WORKERS', '2'))
    timeout = float(os.environ.get('DATA_TIMEOUT', '180')) if workers else 0
    print(f'[DATA PREFLIGHT] reading a real batch with workers={workers} timeout={timeout:g}s', flush=True)
    loader = torch.utils.data.DataLoader(dataset, batch_size=int(os.environ.get('OPENWAM_MICRO', '4')),
                                         num_workers=workers, timeout=timeout, collate_fn=openwam_collate)
    batch = next(iter(loader))
    if not batch or tuple(batch[0]['video'].shape) != (9, 384, 320, 3) or tuple(batch[0]['action'].shape) != (32, 80):
        raise RuntimeError('Unexpected decoded training batch shape')
    print(f'[DATA PREFLIGHT PASS] samples={len(dataset)} batch={len(batch)} '
          f'video={tuple(batch[0]["video"].shape)} action={tuple(batch[0]["action"].shape)}', flush=True)


if __name__ == '__main__':
    main()
