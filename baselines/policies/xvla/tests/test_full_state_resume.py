"""Small CPU contracts for exact EE20 sampling and Accelerate state reload."""
import copy
import itertools
import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from accelerate import Accelerator
from safetensors.torch import save_file
from torch.utils.data import DistributedSampler

from benchmark2027 import ResumableEE20Loader, resume_full_state, save_checkpoint
from benchmark2027_data import EE20Dataset


class IndexedData:
    def __len__(self):
        return 101

    def __getitem__(self, key):
        index, epoch = key
        return {"index": torch.tensor(index), "epoch": torch.tensor(epoch)}


def test_resumed_loader_matches_uninterrupted_batches_across_epoch():
    data = IndexedData()
    sampler = DistributedSampler(data, num_replicas=1, rank=0, seed=17, shuffle=True, drop_last=True)
    loader = ResumableEE20Loader(data, sampler, 4, 2, 17, 0)
    full = list(itertools.islice(loader.iter_from(0), 30))
    for cursor in (7, 24, 25, 26):
        resumed = list(itertools.islice(loader.iter_from(cursor), 30-cursor))
        for expected, actual in zip(full[cursor:], resumed):
            assert torch.equal(expected["index"], actual["index"])
            assert torch.equal(expected["epoch"], actual["epoch"])
    assert loader.cursor(25)["epoch"] == 1
    assert loader.cursor(25)["batch_offset"] == 0


def test_augmentation_seed_is_stateless_per_epoch_and_index():
    data = EE20Dataset.__new__(EE20Dataset)
    data.deterministic_augmentation_seed = 23
    data.processor = lambda *_: (torch.rand(3), np.random.rand(3), random.random())
    data.raw = lambda index: ({"observation.state": [0] * 20}, None, None, "task",
                              {"dataset_from_index": 0})
    data.images = lambda local, episode: []
    torch.manual_seed(7)
    np.random.seed(7)
    random.seed(7)
    expected_next = (torch.rand(1), np.random.rand(1), random.random())
    torch.manual_seed(7)
    np.random.seed(7)
    random.seed(7)
    first = data[(9, 3)]
    second = data[(9, 3)]
    assert all(torch.equal(a, b) if isinstance(a, torch.Tensor) else np.array_equal(a, b)
               for a, b in zip(first, second))
    assert not torch.equal(first[0], data[(9, 4)][0])
    actual_next = (torch.rand(1), np.random.rand(1), random.random())
    assert torch.equal(expected_next[0], actual_next[0])
    assert np.array_equal(expected_next[1], actual_next[1])
    assert expected_next[2] == actual_next[2]


class TinyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 2)

    def forward(self, x):
        return self.linear(x)

    def save_pretrained(self, path, **kwargs):
        save_file({key: value.detach().cpu().contiguous() for key, value in self.state_dict().items()},
                  str(Path(path) / "model.safetensors"))


class TinyBridge:
    def save_pretrained(self, path):
        (Path(path) / "ee20_contract.json").write_text('{"test": true}\n')


def test_full_state_restores_optimizer_rng_and_next_update(tmp_path):
    torch.manual_seed(23)
    accelerator = Accelerator(cpu=True)
    native_model = TinyPolicy()
    native_optimizer = torch.optim.AdamW(native_model.parameters(), lr=0.01)
    native_optimizer.param_groups[0]["name"] = "toy"
    model, optimizer = accelerator.prepare(native_model, native_optimizer)
    args = SimpleNamespace(models="test-base", train_metas_path="test-data", ee20_profile="mix24_sdk2400",
                           batch_size=4, learning_rate=0.01, learning_coef=0.1, weight_decay=0.01,
                           betas=[0.9, 0.95], max_grad_norm=1.0, iters=4, freeze_steps=1,
                           warmup_steps=1, use_lr_warmup=True, use_cosine_decay=False,
                           min_lr_ratio=0.1, seed=23, domain_id=0, qualification=True,
                           checkpoint_mode="full_state", resume_from=None)
    pop = {"name": "mix24_sdk2400", "root": "test-data"}
    sampler = DistributedSampler(IndexedData(), num_replicas=1, rank=0, seed=23,
                                 shuffle=True, drop_last=True)
    loader = ResumableEE20Loader(IndexedData(), sampler, 4, 0, 23, 0)

    def update():
        x = torch.rand(4, 4)
        loss = model(x).square().mean()
        accelerator.backward(loss)
        optimizer.step()
        optimizer.zero_grad()
        return float(loss)

    update()
    update()
    ckpt = save_checkpoint(model, accelerator, tmp_path, 2, TinyBridge(), args, pop,
                           optimizer=optimizer, data_loader=loader, mode="full_state")
    manifest = json.loads((ckpt / "checkpoint_manifest.json").read_text())
    assert manifest["optimizer_resume_supported"]
    assert (ckpt / "training_state" / "optimizer.bin").is_file()
    expected_loss = update()
    expected_model = copy.deepcopy(model.state_dict())
    expected_optimizer = copy.deepcopy(optimizer.state_dict())
    assert resume_full_state(ckpt, accelerator, args, pop, loader) == 2
    assert update() == expected_loss
    for key, value in expected_model.items():
        assert torch.equal(value, model.state_dict()[key])
    restored_optimizer = optimizer.state_dict()
    assert restored_optimizer["param_groups"] == expected_optimizer["param_groups"]
    for param, states in expected_optimizer["state"].items():
        for key, value in states.items():
            assert torch.equal(value, restored_optimizer["state"][param][key])
    with pytest.raises(RuntimeError, match="scientific config mismatch"):
        resume_full_state(ckpt, accelerator, SimpleNamespace(**{**vars(args), "weight_decay": 0.0}), pop, loader)
