"""Read-only import, GPU, local asset and exact-data preflight."""
import json
import os
from pathlib import Path

import av
import deepspeed
import fastwam
import hydra
import pyarrow
import torch
import torchvision
import transformers
import accelerate
import wandb
import modelscope
from transformers import AutoTokenizer
from safetensors import safe_open
from mix24_adapter import FastWAMMix24

source = Path(os.environ['FASTWAM_SOURCE']).resolve()
actual = Path(fastwam.__file__).resolve()
if source not in actual.parents:
    raise RuntimeError(f'Wrong FastWAM source loaded: {actual}, expected under {source}')
expected = int(os.environ.get('FASTWAM_EXPECTED_GPUS', '8'))
if torch.cuda.device_count() != expected:
    raise RuntimeError(f'Expected {expected} visible GPUs, got {torch.cuda.device_count()}')
for device in range(expected):
    torch.empty(1, device=f'cuda:{device}')
data = Path(os.environ['MIX_DATA'])
dataset = FastWAMMix24(data, data / 'meta/consumption_stats_ee20_affine.v1.json')
sample = dataset[571515]
pyav_policy = os.environ.get('FASTWAM_PYAV_LOGGING', 'disabled')
if pyav_policy == 'disabled' and av.logging.get_level() is not None:
    raise RuntimeError('FastWAM actual decoder did not disable the PyAV Python callback')
tokenizer_path = Path(os.environ['DIFFSYNTH_MODEL_BASE_PATH']) / 'Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl'
tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path), local_files_only=True)
if not tokenizer('preflight')['input_ids']:
    raise RuntimeError('Offline T5 tokenizer returned no tokens')
base = Path(os.environ['DIFFSYNTH_MODEL_BASE_PATH'])
asset_files = [*sorted((base / 'Wan-AI/Wan2.2-TI2V-5B').glob('diffusion_pytorch_model-*.safetensors')),
               base / 'DiffSynth-Studio/Wan-Series-Converted-Safetensors/Wan2.2_VAE.safetensors',
               base / 'DiffSynth-Studio/Wan-Series-Converted-Safetensors/models_t5_umt5-xxl-enc-bf16.safetensors']
for path in asset_files:
    with safe_open(str(path), framework='pt', device='cpu') as model_file:
        if not model_file.keys():
            raise ValueError(f'Empty safetensors model: {path}')
payload = torch.load(os.environ['FASTWAM_ACTION_DIT'], map_location='cpu', weights_only=True, mmap=True)
if payload.get('meta', {}).get('hidden_dim') != 1024 or len(payload.get('backbone_state_dict', {})) != 820:
    raise ValueError('ActionDiT backbone metadata/keys do not match the expected FastWAM model')
del payload
memory_limit = Path('/sys/fs/cgroup/memory.max')
limit = memory_limit.read_text().strip() if memory_limit.is_file() else 'unknown'
print('[PREFLIGHT] ' + json.dumps({'python': os.sys.executable, 'source': str(actual),
      'torch': torch.__version__, 'torchvision': torchvision.__version__, 'av': av.__version__,
      'deepspeed': deepspeed.__version__, 'hydra': hydra.__version__, 'pyarrow': pyarrow.__version__,
      'accelerate': accelerate.__version__, 'transformers': transformers.__version__, 'wandb': wandb.__version__,
      'gpu_count': expected, 'memory_cgroup_limit_bytes': limit, 'windows': len(dataset), 'video': list(sample['video'].shape),
      'action': list(sample['action'].shape), 'proprio': list(sample['proprio'].shape),
      'pyav_logging_policy': pyav_policy, 'pyav_log_level_after_decode': av.logging.get_level()}), flush=True)
