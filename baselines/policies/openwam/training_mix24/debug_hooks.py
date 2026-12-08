"""Instrumentation only: preserve OpenWAM losses, data values and optimizer recipe."""
import copy
import faulthandler
import functools
import json
import os
from pathlib import Path
import sys
import time

import debug_state as state

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'common' / 'mix24_wam' / 'scripts'))
import deep_data_probe as deep
from native_worker_capture import allow_capture
from mix24_dataset import OpenWAMMix24Dataset
from pyav_runtime import configure_logging

_original_getitem = OpenWAMMix24Dataset.__getitem__
_pending = []


def dataset_getitem(self, index):
    import numpy as np
    flat = int(self.groups._batch(int(index))[0][0])
    j = int(np.searchsorted(self.dataset.cumulative, flat, side='right'))
    episode = self.dataset.selected[j]
    start = flat-(int(self.dataset.cumulative[j-1]) if j else 0)
    deep._context.update(dataset_index=int(index), flat_index=flat,
                         episode=int(episode['episode_index']), scene=episode['_scene'], start=start,
                         video_path=None)
    deep.mark('adapter.getitem')
    if deep._stack_stream is not None:
        faulthandler.dump_traceback_later(float(os.environ.get('OW_DEBUG_WARN', '30')),
                                          file=deep._stack_stream)
    try:
        value = _original_getitem(self, index)
        _pending.append({'dataset_index': int(index), 'flat_index': flat,
                         'episode': int(episode['episode_index']), 'start': start})
        deep.mark('sample.ready')
        return value
    except BaseException as error:
        deep.mark('sample.error', exception=repr(error))
        raise
    finally:
        if deep._stack_stream is not None:
            faulthandler.cancel_dump_traceback_later()


def worker_init(worker_id, original, slots, directory):
    allow_capture()
    deep.worker_init(worker_id, slots, directory, float(os.environ.get('OW_DEBUG_WARN', '30')))
    deep.mark('worker.initialize')
    if original:
        original(worker_id)
    deep._context['pyav_logging'] = configure_logging()
    OpenWAMMix24Dataset.__getitem__ = dataset_getitem
    deep.mark('worker.ready')


def collate(samples, original):
    deep.mark('collate.begin')
    result = original(samples)
    deep._recent_collated.extend(_pending)
    _pending.clear()
    deep.mark('collate.done')
    return result


def instrument_loader(loader):
    if loader.num_workers != len(state.WORKERS):
        raise ValueError('Debug worker count differs from the configured DataLoader')
    loader.worker_init_fn = functools.partial(worker_init, original=loader.worker_init_fn,
                              slots=state.WORKERS, directory=os.environ['OW_DEBUG_LOCAL'])
    loader.collate_fn = functools.partial(collate, original=loader.collate_fn)
    if loader.num_workers:
        loader.multiprocessing_context = os.environ.get('OW_DEBUG_MP_CONTEXT', 'fork')
    return loader


def install(module):
    import torch
    from accelerate import Accelerator
    from accelerate.data_loader import DataLoaderShard
    from deepspeed import DeepSpeedEngine
    OpenWAMMix24Dataset.__getitem__ = dataset_getitem
    original_loader = module.OpenWAMTrainer.build_dataloader

    def build_loader(self, batch_size):
        with state.phase('build_dataloader'):
            loader = original_loader(self, batch_size)
            return instrument_loader(loader)
    module.OpenWAMTrainer.build_dataloader = build_loader

    original_iter = DataLoaderShard.__iter__

    def iterate(self):
        iterator = original_iter(self)
        frozen = None
        while True:
            with state.phase('data.wait'):
                try:
                    if frozen is not None:
                        value = copy.deepcopy(frozen)
                    else:
                        value = next(iterator)
                        if os.environ['OW_DEBUG_STAGE'] == 'fixed':
                            frozen = copy.deepcopy(value)
                            # Stop background prefetch as well: this control
                            # must not continue decoding unrelated videos.
                            with state.phase('data.fixed_release'):
                                iterator.close()
                                self.end()
                except StopIteration:
                    return
            state.mark('batch.ready', episodes=[int(x['episode_index']) for x in value])
            yield value
    DataLoaderShard.__iter__ = iterate

    def wrap(owner, name, stage):
        original = getattr(owner, name)
        @functools.wraps(original)
        def call(*args, **kwargs):
            with state.phase(stage):
                return original(*args, **kwargs)
        setattr(owner, name, call)

    for method in ('build_optimizer', 'setup_output_dir', 'prepare_accelerate'):
        wrap(module.OpenWAMTrainer, method, method)
    wrap(Accelerator, 'backward', 'backward')
    wrap(Accelerator, 'clip_grad_norm_', 'gradient.clip')
    wrap(torch.optim.AdamW, 'step', 'optimizer.step')
    wrap(DeepSpeedEngine, 'step', 'deepspeed.step')
    wrap(module, 'reduce_step_metrics', 'metrics.reduce')

    def compute_loss(self, batch):
        if not isinstance(batch, list):
            batch = [batch]
        with state.phase('prepare_inputs'):
            inputs = self.architecture.prepare_inputs(batch)
        if self.lambda_action > 0 and inputs.get('actions') is None:
            raise ValueError('lambda_action > 0 but no action in data')
        with state.phase('forward.compute_loss'):
            result = self.architecture.compute_loss(**inputs, lambda_video=self.lambda_video,
                                                    lambda_action=self.lambda_action)
        return {'total': result['loss'], 'video': result.get('loss_video', torch.tensor(0.0)),
                'action': result.get('loss_action', torch.tensor(0.0))}
    module.OpenWAMTrainer.compute_loss = compute_loss

    original_log = module.OpenWAMTrainer.log_step
    def log_step(self, **kwargs):
        state.CONTEXT.update(micro_step=kwargs['global_step'], optimizer_step=kwargs['opt_step'], epoch=kwargs['epoch'])
        with state.phase('log_step'):
            original_log(self, **kwargs)
        accumulation = int(self.cfg.training.gradient_accumulation_steps)
        if kwargs['global_step'] % accumulation == 0:
            row = dict(state.CONTEXT, wall_time=time.time(), loss=float(kwargs['metrics']['loss_total']),
                       output_path=kwargs['output_path'])
            with (Path(os.environ['OW_DEBUG_LOCAL'])/f'rank{os.environ["RANK"]}_progress.jsonl').open('a') as stream:
                stream.write(json.dumps(row)+'\n')
        state.mark('micro_step.done')
    module.OpenWAMTrainer.log_step = log_step

    def finish(self, output_path, global_step, save_steps, keep_last_k, is_main, wandb_run):
        del save_steps, keep_last_k, is_main
        if os.environ['OW_DEBUG_STAGE'] == 'fixed' and os.environ.get('OW_DEBUG_CHECKPOINT', '1') == '1':
            opt = global_step // int(self.cfg.training.gradient_accumulation_steps)
            with state.phase('checkpoint.weights'):
                module.save_weights(self.accelerator, self.architecture, output_path, global_step, final=False)
            with state.phase('checkpoint.full_state'):
                module.save_full_state(self.accelerator, output_path, global_step, opt, int(state.CONTEXT.get('epoch', 0)))
                # save_full_state writes the rank-0 metadata after its last
                # internal barrier; wait before other ranks attempt to read it.
                self.accelerator.wait_for_everyone()
            from openwam.train.utils.checkpointing import load_full_state
            model = self.accelerator.unwrap_model(self.architecture)
            parameter = next(p for p in model.parameters() if p.requires_grad and p.numel() and p.is_contiguous())
            expected = parameter.detach().view(-1)[0].clone()
            # This is an isolated diagnostic model, never a production run.
            # Perturb one trainable value to verify load_state really restores it.
            with torch.no_grad():
                parameter.view(-1)[0].add_(1)
            with state.phase('checkpoint.restore'):
                meta = load_full_state(self.accelerator, str(Path(output_path)/f'accel_state_step_{global_step}'))
                if int(meta.get('global_step', -1)) != global_step or int(meta.get('opt_step', -1)) != opt:
                    raise RuntimeError('Checkpoint metadata did not round-trip')
                if not torch.equal(parameter.detach().view(-1)[0], expected):
                    raise RuntimeError('Checkpoint load did not restore the perturbed model value')
            state.log(f'[CHECKPOINT ROUNDTRIP PASS] rank={os.environ["RANK"]} output={output_path}')
        self.accelerator.wait_for_everyone()
        if wandb_run:
            wandb_run.finish()
        state.mark('finished')
    module.OpenWAMTrainer.finish_training = finish
