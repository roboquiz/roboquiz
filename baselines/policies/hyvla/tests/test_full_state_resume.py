"""Actual Accelerate AdamW + prefetched worker/augmentation/RNG continuation."""
import copy
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from accelerate import Accelerator, DataLoaderConfiguration
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'Hy-Embodied-0.5-VLA'))
from hy_vla.benchmark2027_resume import (
    CheckpointableDataset, StatefulEpochIterator, save_full_checkpoint,
    load_full_checkpoint, validate_full_checkpoint, rng_state, restore_rng)


class RandomDataset(torch.utils.data.Dataset):
    processor = SimpleNamespace(stats_sha='frozen-stats', source_sha='frozen-source',
                                training_manifest_sha='frozen-membership')

    def __len__(self):
        return 19

    def __getitem__(self, index):
        return torch.tensor([index/20, random.random(), np.random.rand(), torch.rand(()).item()])


def seed(value):
    random.seed(value); np.random.seed(value); torch.manual_seed(value)


def stage_export(policy, cfg, update, stage_only=False):
    """Only the 9GB inference export is replaced; native training save is real."""
    assert stage_only
    stage = Path(cfg.ckpt_save_dir)/'checkpoints'/f'{update:06d}.partial'
    stage.mkdir(parents=True)
    (stage/'pretrained_model').mkdir()
    torch.save(policy.state_dict(), stage/'pretrained_model/model-fixture.pt')
    (stage/'provenance').mkdir()
    (stage/'provenance/identity.json').write_text('{}')
    return stage


def cfg_for(path, workers):
    return OmegaConf.create(dict(ckpt_save_dir=str(path), resume_ckpt=None,
        save_training_state=True, benchmark2027_qualification=True,
        model=dict(vla_model_path='original-robotics-base'),
        dataset=dict(root='same-frozen-data'),
        dataloader=dict(num_workers=workers, prefetch_factor=3 if workers else None,
                        persistent_workers=bool(workers)),
        training=dict(batch_size=2, grad_accumulation_steps=1, max_training_steps=10)))


def setup(workers):
    a = Accelerator(cpu=True, dataloader_config=DataLoaderConfiguration(
        dispatch_batches=False, use_stateful_dataloader=True,
        use_seedable_sampler=True, data_seed=42))
    ds = CheckpointableDataset(RandomDataset())
    dl = DataLoader(ds, batch_size=2, shuffle=True, num_workers=workers,
                    prefetch_factor=3 if workers else None, persistent_workers=bool(workers))
    model = torch.nn.Sequential(torch.nn.Linear(4, 5), torch.nn.Dropout(.2), torch.nn.Linear(5, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda n: max(.1, 1-n/30))
    model, optimizer, dl, scheduler = a.prepare(model, optimizer, dl, scheduler)
    return a, model, optimizer, scheduler, StatefulEpochIterator(dl), ds


def advance(parts, count):
    a, model, opt, scheduler, cursor, _ = parts
    records = []
    for _ in range(count):
        batch = next(cursor)
        # Include process Python/NumPy RNG as well as dropout's torch RNG.
        target = random.random()+np.random.rand()
        with a.accumulate(model):
            loss = (model(batch).flatten()-target).square().mean()
            a.backward(loss); opt.step(); scheduler.step(); opt.zero_grad()
        records.append((batch.clone(), float(loss), float(opt.param_groups[0]['lr'])))
    return records


def assert_tree_equal(x, y):
    if torch.is_tensor(x):
        assert torch.equal(x, y)
    elif isinstance(x, np.ndarray):
        assert np.array_equal(x, y)
    elif isinstance(x, dict):
        assert x.keys() == y.keys()
        for k in x: assert_tree_equal(x[k], y[k])
    elif isinstance(x, (list, tuple)):
        assert len(x) == len(y)
        for a,b in zip(x,y): assert_tree_equal(a,b)
    else:
        assert x == y


@pytest.mark.parametrize('workers,save_at', [(0,7),(2,7),(0,10),(2,10)])
def test_full_resume_matches_uninterrupted_across_epoch(tmp_path, monkeypatch, workers, save_at):
    import hy_vla.benchmark2027_checkpoint as checkpoint
    monkeypatch.setattr(checkpoint, 'save_model_only', stage_export)
    torch.set_num_threads(1)
    seed(42)
    old = setup(workers)
    advance(old, save_at)
    cfg = cfg_for(tmp_path/'control', workers)
    before = rng_state()
    saved = save_full_checkpoint(old[0], old[1], old[3], cfg, save_at, old[4], old[5])
    assert_tree_equal(before, rng_state())
    expected = advance(old, 6)  # crosses the epoch boundary and shuffled restart
    expected_weights = copy.deepcopy(old[0].unwrap_model(old[1]).state_dict())
    expected_opt = copy.deepcopy(old[2].state_dict())
    expected_sched = copy.deepcopy(old[3].state_dict())
    seed(987)
    new = setup(workers)
    cfg.ckpt_save_dir = str(tmp_path/'resumed')
    cfg.resume_ckpt = saved['path']
    assert load_full_checkpoint(new[0], new[1], new[3], cfg, new[4], new[5]) == save_at
    actual = advance(new, 6)
    assert_tree_equal(expected, actual)
    assert_tree_equal(expected_weights, new[0].unwrap_model(new[1]).state_dict())
    assert_tree_equal(expected_opt, new[2].state_dict())
    assert_tree_equal(expected_sched, new[3].state_dict())
    md = validate_full_checkpoint(saved['path'])
    assert md['optimizer_resume_supported'] and md['complete']
    assert 'training_state/rank_00000.pt' in md['files']
    assert not new[0]._dataloaders == []
    original_batch = cfg.training.batch_size
    cfg.training.batch_size += 1
    with pytest.raises(RuntimeError, match='mismatch'):
        load_full_checkpoint(new[0], new[1], new[3], cfg, new[4], new[5])
    cfg.training.batch_size = original_batch
    bad = Path(saved['path'])/'training_state/rank_00000.pt'
    bad.write_bytes(bad.read_bytes()+b'corruption')
    with pytest.raises(ValueError, match='integrity'):
        validate_full_checkpoint(saved['path'])


def test_reject_model_only_and_incomplete(tmp_path):
    (tmp_path/'checkpoint_manifest.json').write_text(json.dumps(dict(optimizer_resume_supported=False)))
    with pytest.raises(ValueError, match='model-only'):
        validate_full_checkpoint(tmp_path)
    (tmp_path/'checkpoint_manifest.json').write_text(json.dumps(dict(optimizer_resume_supported=True, mode='full', complete=False)))
    with pytest.raises(ValueError, match='Incomplete'):
        validate_full_checkpoint(tmp_path)


class MaskDataset(RandomDataset):
    def __getitem__(self, index):
        mask = torch.zeros(2, 32, dtype=torch.bool)
        mask[:1+(index % 2), :20] = True
        return dict(action=torch.rand(2,32)*.2, action_mask=mask, task='EE20 CPU check')


class MaskPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(.3))

    def forward(self, batch):
        from hy_vla.data.benchmark2027_ee20 import masked_flow_mean
        return dict(loss=masked_flow_mean((self.weight-batch['action']).square(),
            batch['action_mask'], batch.get('_ee20_update_valid_count'),
            batch.get('_ee20_accumulation_steps', 1)))

    def forward_evaluate(self, batch):
        return dict(pred=self.weight.expand_as(batch['action']))


def test_native_ee20_loop_restores_update_ga_loss_and_lr(tmp_path, monkeypatch):
    from accelerate.utils import GradientAccumulationPlugin
    from hy_vla.benchmark2027_updates import train_ee20_updates, expected_update_lr
    import hy_vla.benchmark2027_checkpoint as checkpoint
    monkeypatch.setattr(checkpoint, 'save_model_only', stage_export)

    def run(name, maximum, resume=None):
        seed(987 if resume else 42)
        a = Accelerator(cpu=True, gradient_accumulation_plugin=GradientAccumulationPlugin(
                num_steps=2, sync_with_dataloader=False),
            dataloader_config=DataLoaderConfiguration(dispatch_batches=False,
                use_stateful_dataloader=True, use_seedable_sampler=True, data_seed=42))
        cfg = cfg_for(tmp_path/name, 2)
        cfg.resume_ckpt = str(resume) if resume else None
        cfg.debug = True
        cfg.training.update(dict(grad_accumulation_steps=2, max_training_steps=maximum,
            optimizer_lr=.01, scheduler_warmup_steps=2, scheduler_decay_steps=150000,
            scheduler_decay_lr=.001, max_grad_norm=1., train_frequency=1,
            eval_frequency=5000, ckpt_frequency=5000))
        dataset = CheckpointableDataset(MaskDataset())
        loader = DataLoader(dataset, batch_size=2, shuffle=True, num_workers=2,
                            persistent_workers=True, prefetch_factor=3)
        policy = MaskPolicy()
        optimizer = torch.optim.AdamW(policy.parameters(), lr=.01)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,
            lambda n: expected_update_lr(cfg.training,n)/.01)
        policy, optimizer, loader, scheduler = a.prepare(policy, optimizer, loader, scheduler)
        cursor = StatefulEpochIterator(loader)
        train_ee20_updates(cfg, a, policy, optimizer, scheduler, dataset, cursor,
                          cursor.__next__, torch.float32, 1, 1)
        rows = [json.loads(s) for s in (Path(cfg.ckpt_save_dir)/'progress.jsonl').read_text().splitlines()]
        return copy.deepcopy(a.unwrap_model(policy).state_dict()), rows

    expected, control = run('control', 4)
    run('first_segment', 2)
    actual, resumed = run('resumed', 4, tmp_path/'first_segment/checkpoints/000002')
    assert [r['step'] for r in resumed] == [3,4]
    assert [r['microsteps'] for r in resumed] == [6,8]
    assert [r['lr'] for r in resumed] == [r['lr'] for r in control[-2:]]
    assert [r['loss'] for r in resumed] == [r['loss'] for r in control[-2:]]
    assert_tree_equal(expected, actual)


def test_independent_imgaug_rng_is_restored():
    from PIL import Image
    from hy_vla.utils.image_corrupt import image_corrupt
    image = Image.fromarray(np.full((32,32,3),127,dtype=np.uint8))
    state = rng_state()
    assert 'imgaug' in state
    expected = np.asarray(image_corrupt(image))
    image_corrupt(image)
    restore_rng(state)
    actual = np.asarray(image_corrupt(image))
    assert np.array_equal(expected,actual)
