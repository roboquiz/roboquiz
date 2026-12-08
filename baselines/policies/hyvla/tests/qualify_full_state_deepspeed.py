"""Bounded real GPU/ZeRO2 continuation check; never a formal model training run.

Launch control then resume in separate Accelerate processes, same allocation.
Uses a small dropout model to check actual native optimizer shards, rank-local
worker/prefetch/RNG state and exact subsequent updates without a 9GB model copy.
"""
import argparse
import copy
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch
from accelerate import Accelerator, DataLoaderConfiguration
from accelerate.utils import DeepSpeedPlugin, GradientAccumulationPlugin
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_full_state_resume import (
    RandomDataset, seed, stage_export, cfg_for, assert_tree_equal)
from hy_vla.benchmark2027_resume import (
    CheckpointableDataset, StatefulEpochIterator, rng_state,
    save_full_checkpoint, load_full_checkpoint)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=['control', 'resume'], required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    import hy_vla.benchmark2027_checkpoint as checkpoint
    checkpoint.save_model_only = stage_export
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    plugin = DeepSpeedPlugin(hf_ds_config=dict(
        train_batch_size='auto', train_micro_batch_size_per_gpu='auto',
        gradient_accumulation_steps=2, gradient_clipping=1.0,
        bf16=dict(enabled=True), zero_optimization=dict(stage=2, overlap_comm=True),
        zero_allow_untested_optimizer=True, steps_per_print=100000))
    accelerator = Accelerator(mixed_precision='bf16', deepspeed_plugin=plugin,
        gradient_accumulation_plugin=GradientAccumulationPlugin(num_steps=2, sync_with_dataloader=False),
        dataloader_config=DataLoaderConfiguration(dispatch_batches=False, use_stateful_dataloader=True,
                                                     use_seedable_sampler=True, data_seed=42))
    seed(42 if args.phase == 'control' else 987)
    cfg = cfg_for(args.out/args.phase, 2)
    cfg.training.grad_accumulation_steps = 2
    dataset = CheckpointableDataset(RandomDataset())
    loader = DataLoader(dataset, batch_size=2, shuffle=True, num_workers=2,
                        prefetch_factor=3, persistent_workers=True)
    policy = torch.nn.Sequential(torch.nn.Linear(4, 5), torch.nn.Dropout(.2), torch.nn.Linear(5, 1))
    optimizer = torch.optim.AdamW(policy.parameters(), lr=.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda n: max(.1, 1-n/30))
    policy, optimizer, loader, scheduler = accelerator.prepare(policy, optimizer, loader, scheduler)
    cursor = StatefulEpochIterator(loader)
    resumed_at = 0
    if args.phase == 'resume':
        cfg.resume_ckpt = str(args.out/'control/checkpoints/000003')
        resumed_at = load_full_checkpoint(accelerator, policy, scheduler, cfg, cursor, dataset)
        assert resumed_at == 3
    records = []
    for update in range(resumed_at+1, 6):
        rows, losses = [], []
        for micro in range(2):
            batch = next(cursor).to(accelerator.device, dtype=torch.bfloat16)
            rows.append(batch.detach().cpu().clone())
            target = random.random()+np.random.rand()
            with accelerator.accumulate(policy):
                loss = (policy(batch).float().flatten()-target).square().mean()
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(policy.parameters(), 1.)
                optimizer.step(); scheduler.step(); optimizer.zero_grad()
            losses.append(float(loss.detach()))
        assert int(policy.global_steps) == update
        if update == 3 and args.phase == 'control':
            save_full_checkpoint(accelerator, policy, scheduler, cfg, update, cursor, dataset)
        if update > 3:
            records.append(dict(update=update, rows=rows, losses=losses,
                                lr=float(optimizer.param_groups[0]['lr'])))
    result = dict(records=records,
        weights={k:v.detach().cpu().clone() for k,v in accelerator.unwrap_model(policy).state_dict().items()},
        optimizer=copy.deepcopy(policy.optimizer.state_dict()),
        scheduler=copy.deepcopy(scheduler.state_dict()), rng=rng_state(),
        global_steps=int(policy.global_steps), accelerator_step=accelerator.step)
    path = args.out/f'{args.phase}_rank{accelerator.process_index:02d}.pt'
    torch.save(result, path)
    accelerator.wait_for_everyone()
    if args.phase == 'resume':
        expected = torch.load(args.out/f'control_rank{accelerator.process_index:02d}.pt', weights_only=False)
        assert_tree_equal(expected, result)
        success = dict(status='PASS', rank=accelerator.process_index,
            world_size=accelerator.num_processes, GPU=torch.cuda.get_device_name(),
            torch=torch.__version__, cuda=torch.version.cuda,
            restored_update=3, compared_updates=[4,5],
            exact_weights_optimizer_scheduler_loss_data_rng=True,
            fixture='small dropout model; actual native DeepSpeed ZeRO2 and prefetched workers',
            real_base_full_state_export_qualified=False, formal_training_started=False)
        (args.out/f'PASS_rank{accelerator.process_index:02d}.json').write_text(json.dumps(success, indent=2)+'\n')
        print('FULL_STATE_GPU_PASS', json.dumps(success), flush=True)
    accelerator.wait_for_everyone()
    accelerator.end_training()


if __name__ == '__main__':
    main()
