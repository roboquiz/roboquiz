"""Run pinned official OpenWAM with the local Mix24 adapter and safety hooks."""
import json
import math
import os
from pathlib import Path
import runpy
import sys
import time

# The shared Python base is added through a .pth file; explicitly importing
# setuptools enables its Python-3.12 distutils shim before DeepSpeed imports it.
import setuptools  # noqa: F401


def lr_factor(scheduler_step, world_size, warmup_steps=2000, decay_steps=40000, floor=0.01):
    """Official-style cosine/warmup, clamped at floor after 40k optimizer updates.

    Accelerate advances its wrapped scheduler world_size times per optimizer
    update when batches are not split; this scaling follows OpenWAM's helper.
    """
    if world_size <= 0 or not 0 < warmup_steps < decay_steps or not 0 < floor <= 1:
        raise ValueError('Invalid LR schedule')
    position = max(0.0, float(scheduler_step)) / world_size
    if position < warmup_steps:
        return max(float(scheduler_step), 1.0) / (world_size * warmup_steps)
    fraction = min(1.0, max(0.0, (position - warmup_steps) / (decay_steps - warmup_steps)))
    return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * fraction))


def configure_loader_timeout(loader, seconds):
    seconds = float(seconds)
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError('DATA_TIMEOUT must be a positive finite number of seconds')
    # PyTorch requires timeout=0 for its synchronous (zero-worker) iterator.
    loader.timeout = seconds if loader.num_workers else 0
    return loader


def install_integration():
    from openwam.dataloader.registry import register_dataset
    from mix24_dataset import OpenWAMMix24Dataset
    import openwam.train.openwam_trainer as module
    import torch

    register_dataset('mix24_sdk_ee20')(OpenWAMMix24Dataset)

    original_build_dataloader = module.OpenWAMTrainer.build_dataloader

    def build_dataloader(self, batch_size):
        loader = original_build_dataloader(self, batch_size)
        configure_loader_timeout(loader, os.environ.get('DATA_TIMEOUT', '180'))
        if self.accelerator is None or self.accelerator.is_main_process:
            print(f'[DATALOADER] workers={loader.num_workers} timeout={loader.timeout:g}s '
                  f'traces={os.environ.get("COSMOS_WORKER_TRACE_ROOT", "disabled")}', flush=True)
        return loader

    module.OpenWAMTrainer.build_dataloader = build_dataloader

    def scheduler(self, optimizer, total_opt_steps, debug=False):
        del total_opt_steps
        if debug:
            return None
        world = int(self.accelerator.num_processes)
        if self.accelerator.split_batches:
            world = 1
        print(f'[LR] cosine warmup=2000 opt steps; floor=1% at 40000 and held; scheduler_scale={world}', flush=True)
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: lr_factor(step, world))

    module.OpenWAMTrainer.build_lr_scheduler = scheduler

    original_log = module.OpenWAMTrainer.log_step
    state = {'started': None, 'first_micro': None}

    def log_step(self, **kwargs):
        rank0 = self.accelerator is None or self.accelerator.is_main_process
        pbar = kwargs.get('pbar')
        if pbar is not None and (not rank0 or not sys.stderr.isatty()):
            pbar.disable = True
        original_log(self, **kwargs)
        step, opt = kwargs['global_step'], kwargs['opt_step']
        accumulation = int(self.cfg.training.gradient_accumulation_steps)
        if not rank0 or step % accumulation:
            return
        now = time.monotonic()
        if state['started'] is None:
            state['started'], state['first_micro'] = now, step
        elapsed = now - state['started']
        processed = step - state['first_micro']
        remaining = (elapsed / processed * max(0, int(self.cfg.training.max_steps) - step)
                     if processed else None)
        metrics = kwargs['metrics']
        record = dict(micro_step=step, optimizer_step=opt,
                      loss=float(metrics['loss_total']), video_loss=float(metrics['loss_video']),
                      action_loss=float(metrics['loss_action']), lr=float(kwargs['lr']),
                      elapsed_seconds=elapsed, remaining_seconds=remaining)
        path = Path(kwargs['output_path']) / 'metrics_optimizer.jsonl'
        with path.open('a') as stream:
            stream.write(json.dumps(record) + '\n')
        if opt <= 3 or opt % 10 == 0:
            target = int(self.cfg.training.max_steps) // accumulation
            eta = f'{remaining/3600:.2f}h' if remaining is not None else 'estimating'
            print(f'[PROGRESS] optimizer={opt}/{target} micro={step} loss={record["loss"]:.5f} '
                  f'video={record["video_loss"]:.5f} action={record["action_loss"]:.5f} '
                  f'lr={record["lr"]:.3e} ETA={eta}', flush=True)

    module.OpenWAMTrainer.log_step = log_step

    # Upstream normally prunes checkpoints and removes ALL optimizer states at
    # successful completion. Preserve user artifacts and future resume ability.
    module.manage_checkpoints = lambda *_args, **_kwargs: None
    module.finalize_keep_weights_only = lambda *_args, **_kwargs: None

    def finish(self, output_path, global_step, save_steps, keep_last_k, is_main, wandb_run):
        del keep_last_k, is_main
        if save_steps and global_step % save_steps:
            module.save_weights(self.accelerator, self.architecture, output_path, global_step, final=True)
        self.accelerator.wait_for_everyone()
        if wandb_run is not None:
            wandb_run.finish()

    module.OpenWAMTrainer.finish_training = finish


def main():
    source = Path(os.environ['OPENWAM_SOURCE']).resolve()
    entry = runpy.run_path(str(source / 'scripts/train.py'), run_name='_openwam_official_entry')
    original = entry['_train']

    def train_with_adapter(cfg):
        install_integration()
        return original(cfg)

    # Modify the original module globals used by the Hydra-decorated entry.
    original.__globals__['_train'] = train_with_adapter
    entry['main']()


if __name__ == '__main__':
    main()
