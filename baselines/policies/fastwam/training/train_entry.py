"""Use pinned upstream FastWAM trainer with the scoped Mix24 EE20 adapter."""
import json
import os
from pathlib import Path
import runpy

from mix24_adapter import FastWAMMix24
import fastwam.runtime as runtime
from omegaconf import OmegaConf
from schedule import lr_factor
from torch.optim.lr_scheduler import LambdaLR
import torch

_original_adamw_init = torch.optim.AdamW.__init__


def adamw_init(self, *args, **kwargs):
    # PyTorch's default CUDA foreach implementation materializes a temporary
    # sqrt of every FP32 optimizer partition (11+ GiB with two GPUs). The
    # supported fused AdamW kernel avoids that allocation without CPU offload.
    kwargs['foreach'] = False
    kwargs['fused'] = True
    return _original_adamw_init(self, *args, **kwargs)


torch.optim.AdamW.__init__ = adamw_init

_original_build_loader = runtime.Wan22Trainer._build_loader


def build_loader(self, dataset, worker_init_fn=None):
    loader = _original_build_loader(self, dataset, worker_init_fn=worker_init_fn)
    loader.timeout = float(os.environ.get('FASTWAM_DATA_TIMEOUT', '180')) if loader.num_workers else 0
    if loader.timeout < 0:
        raise ValueError('FASTWAM_DATA_TIMEOUT must not be negative')
    print(f'[DATALOADER] workers={loader.num_workers} timeout={loader.timeout}s', flush=True)
    return loader


runtime.Wan22Trainer._build_loader = build_loader


def build_scheduler(self, scheduler_type, total_train_steps, warmup_steps=0):
    del total_train_steps, warmup_steps
    if str(scheduler_type).lower() != 'cosine':
        raise ValueError('Mix24 FastWAM recipe requires cosine LR')
    if not self.optimizer.defaults.get('fused') or self.optimizer.defaults.get('foreach'):
        raise ValueError('Expected memory-efficient fused AdamW with foreach disabled')
    print('[OPTIMIZER] AdamW fused=True foreach=False', flush=True)
    print('[LR] optimizer-step warmup=2000; cosine to 1% at step 40000, then hold', flush=True)
    return LambdaLR(self.optimizer, lr_lambda=lr_factor)


runtime.Wan22Trainer._build_scheduler = build_scheduler

_original_estimate_eta = runtime.Wan22Trainer._estimate_eta


def estimate_eta(self):
    eta, steps_per_sec = _original_estimate_eta(self)
    effective = steps_per_sec * self.batch_size * self.accelerator.num_processes * self.gradient_accumulation_steps
    print(f'[SPEED] optimizer_step={self.global_step} effective_samples_per_second={effective:.2f}', flush=True)
    return eta, steps_per_sec


runtime.Wan22Trainer._estimate_eta = estimate_eta

_original_save_checkpoint = runtime.Wan22Trainer.save_checkpoint


def save_checkpoint(self):
    # Upstream requests a periodic and a final save at the same step when
    # max_steps is divisible by save_every. Avoid overwriting that checkpoint.
    last = getattr(self, '_mix24_saved_step', None)
    if last == self.global_step:
        return self._mix24_saved_result
    if os.environ.get('FASTWAM_NO_CHECKPOINTS') == '1':
        self.accelerator.wait_for_everyone()
        result = {'weights_path': None, 'state_path': None}
    else:
        tag = f'step_{self.global_step:06d}'
        if (Path(self.weights_dir) / f'{tag}.pt').exists() or (Path(self.state_dir) / tag).exists():
            raise FileExistsError(f'Refusing to overwrite checkpoint {tag}')
        result = _original_save_checkpoint(self)
    self._mix24_saved_step = self.global_step
    self._mix24_saved_result = result
    return result


runtime.Wan22Trainer.save_checkpoint = save_checkpoint


def build_datasets(_data_cfg):
    data = Path(os.environ['MIX_DATA'])
    dataset = FastWAMMix24(data, data / 'meta/consumption_stats_ee20_affine.v1.json')
    if int(os.environ.get('RANK', '0')) == 0:
        output = Path(os.environ['FASTWAM_OUTPUT'])
        output.mkdir(parents=True, exist_ok=True)
        (output / 'mix24_effective_normalization.json').write_text(
            json.dumps(dataset.source.stats, indent=2) + '\n')
        print(f'[DATA] Mix24 full 2400 episodes; {len(dataset)} full valid windows; '
              'EE20 quantile affine; 3-camera mosaic; 9 video frames / 32 actions', flush=True)
    # All 2400 episodes are training; there is no held-out validation set.
    return dataset, None


runtime.build_datasets = build_datasets
_original_run_training = runtime.run_training


def run_training(cfg):
    # Resolve official task/model interpolations first, then record the actual
    # adapter in config.yaml instead of the unrelated 14-D RoboTwin dataset.
    cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    if int(cfg.model.action_dit_config.action_dim) != 20 or int(cfg.model.proprio_dim) != 20:
        raise ValueError('Mix24 requires 20-D action and proprio dimensions')
    data = Path(os.environ['MIX_DATA'])
    cfg.data = OmegaConf.create({'train': {'_target_': 'mix24_adapter.FastWAMMix24',
                                'data': str(data),
                                'stats': str(data / 'meta/consumption_stats_ee20_affine.v1.json')},
                                'val': None})
    cfg.mix24_recipe = OmegaConf.create({'episode_count': 2400, 'action_dim': 20, 'action_horizon': 32,
        'video_frames': 9, 'video_stride': 4, 'sampling': 'scene_instruction_episode_window',
        'normalization': 'q01_q99_affine_no_clip', 'lr_schedule': 'cosine_40k_then_floor',
        'lr_warmup_steps': 2000, 'lr_floor_factor': 0.01, 'optimizer': 'AdamW_fused'})
    if os.environ.get('FASTWAM_NO_CHECKPOINTS') == '1' and int(cfg.max_steps) > 100:
        raise ValueError('No-checkpoint diagnostics are limited to 100 steps')
    return _original_run_training(cfg)


runtime.run_training = run_training
runpy.run_path(str(Path(os.environ['FASTWAM_SOURCE']) / 'scripts/train.py'), run_name='__main__')
