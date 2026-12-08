"""Bounded CPU qualification: true AdamW state and mid-epoch worker resume."""
import copy
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import subprocess
import sys
from types import SimpleNamespace

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
import torch

from openpi.training import config as training_config, data_loader, full_state, utils


class Indexed:
    def __len__(self):
        return 70

    def __getitem__(self, index):
        return {"index": np.int64(index), "x": np.array([index, index + 1], np.float32)}


class NoisyIndexed(Indexed):
    def __getitem__(self, index):
        item = super().__getitem__(index)
        item["noise"] = np.array([random.random(), np.random.rand(), torch.rand(()).item()])
        return item


def make_loader(workers=0, stateful=True, noisy=False):
    return data_loader.TorchDataLoader(
        NoisyIndexed() if noisy else Indexed(), local_batch_size=16, loader_batch_size=4,
        num_workers=workers, num_batches=12, seed=0, shuffle=True,
        framework="pytorch", checkpointable=stateful)


def close(loader):
    iterator = getattr(loader.torch_loader, "_iterator", None)
    if iterator is not None and hasattr(iterator, "_shutdown_workers"):
        iterator._shutdown_workers()


def arrays(batch):
    return {k: v.numpy().copy() for k, v in batch.items()}


def state_sha(state):
    digest = hashlib.sha256()
    for leaf in jax.tree.leaves(state):
        array = np.asarray(leaf)
        digest.update(str((array.shape, array.dtype)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


@pytest.mark.parametrize("workers", [0, 2])
def test_stateful_keeps_native_order_across_epochs(workers):
    loaders = [make_loader(workers, stateful=False), make_loader(workers)]
    try:
        a, b = [[arrays(x) for x in loader] for loader in loaders]
        for x, y in zip(a, b, strict=True):
            for key in x:
                np.testing.assert_array_equal(x[key], y[key])
    finally:
        for loader in loaders:
            close(loader)


@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("boundary", [3, 4, 5, 9])
def test_mid_epoch_resume_includes_worker_rng_and_drops_tail(workers, boundary):
    random.seed(8); np.random.seed(8); torch.manual_seed(8)
    original = make_loader(workers, noisy=True)
    restored = make_loader(workers, noisy=True)
    try:
        iterator = iter(original)
        for _ in range(boundary):
            next(iterator)
        state = copy.deepcopy(original.state_dict())
        expected = [arrays(x) for x in iterator]
        restored.load_state_dict(state)
        actual = [arrays(x) for x in restored]
        for x, y in zip(actual, expected, strict=True):
            for key in x:
                np.testing.assert_array_equal(x[key], y[key])
    finally:
        close(original); close(restored)


def test_complete_state_rejects_loader_topology_change():
    first, second = make_loader(), make_loader(workers=2)
    try:
        next(iter(first))
        with pytest.raises(ValueError, match="topology"):
            second.load_state_dict(first.state_dict())
    finally:
        close(first); close(second)


@pytest.mark.skipif(os.environ.get("PI05_REAL_DATA_RESUME_CHECK") != "1", reason="explicit bounded real-data check")
def test_real_joint14_rgb_tokens_masks_next_batches_match():
    config = training_config.get_config("pi05_joint14_mix24_sdk_v1")
    data = config.data.create(config.assets_dirs, config.model)
    def make():
        return data_loader.create_torch_data_loader(
            data, config.model, 50, 8, shuffle=True, num_workers=2,
            loader_batch_size=4, seed=0, framework="pytorch", checkpointable=True, num_batches=4)
    first, second = make(), make()
    try:
        iterator = iter(first)
        next(iterator)
        state = copy.deepcopy(first.state_dict())
        expected = [jax.tree.map(lambda x: np.asarray(x).copy(), next(iterator)) for _ in range(2)]
        second.load_state_dict(state)
        resumed = iter(second)
        for reference in expected:
            actual = next(resumed)
            for x, y in zip(jax.tree.leaves(reference), jax.tree.leaves(actual), strict=True):
                np.testing.assert_array_equal(x, np.asarray(y))
    finally:
        close(first._data_loader); close(second._data_loader)


class TinyLoader:
    def __init__(self, config, loader):
        self.config, self.loader = config, loader

    def data_config(self):
        return self.config

    def state_dict(self):
        return self.loader.state_dict()

    def load_state_dict(self, state):
        self.loader.load_state_dict(state)


def test_full_checkpoint_restores_adamw_raw_ema_rng_and_next_update(tmp_path, monkeypatch):
    dataset = tmp_path / "dataset"
    (dataset / "meta").mkdir(parents=True)
    (dataset / "meta/info.json").write_text('{"total_frames":70}')
    tokenizer = tmp_path / "tokenizer"
    tokenizer.mkdir()
    (tokenizer / "tokenizer.json").write_text('{}')
    source = tmp_path / "source.tar"
    source.write_bytes(b"tiny-cpu-test-source")
    config = SimpleNamespace(
        checkpoint_dir=tmp_path / "run/checkpoints", model_only_runtime_cache=tmp_path / "cache",
        source_snapshot=str(source), ema_decay=.99, seed=0, batch_size=16, num_workers=0,
        loader_batch_size=4, fsdp_devices=1, num_train_steps=12, trainable_filter=nnx.Param,
        model={"tiny_cpu_qualification": True}, optimizer={"type":"AdamW"},
        lr_schedule={"warmup":2,"peak":.01}, data=SimpleNamespace(profile="joint14_mix24_sdk_v1"))
    config.model = SimpleNamespace(image_augmentation=True)
    data = SimpleNamespace(
        dataset_root=str(dataset), norm_stats={}, tokenizer_path=str(tokenizer), asset_id="tiny",
        normalization_epsilon=1e-6, data_transforms="none", model_transforms="none", repack_transforms="none")
    original = make_loader()
    resumed = make_loader()
    a, b = TinyLoader(data, original), TinyLoader(data, resumed)
    tx = optax.adamw(optax.warmup_cosine_decay_schedule(0., .01, 2, 12), weight_decay=1e-10)
    graph, params = nnx.split(nnx.Linear(2, 1, rngs=nnx.Rngs(0)))
    state = utils.TrainState(step=jnp.array(0), params=params, model_def=graph,
                             tx=tx, opt_state=tx.init(params), ema_decay=.99, ema_params=params)
    rng = jax.random.key(10)
    def update(state, batch, rng):
        folded = jax.random.fold_in(rng, state.step)
        # Nonconstant data and RNG-dependent gradients exercise optimizer moments and schedule counters.
        scale = jnp.mean(jnp.asarray(batch["x"].numpy())) * .001 + jax.random.uniform(folded) * .01
        gradients = jax.tree.map(lambda x: jnp.ones_like(x) * scale, state.params)
        updates, optimizer = tx.update(gradients, state.opt_state, state.params)
        params = optax.apply_updates(state.params, updates)
        ema = jax.tree.map(lambda old, new: .99 * old + .01 * new, state.ema_params, params)
        return dataclasses.replace(state, step=state.step+1, params=params, opt_state=optimizer, ema_params=ema)
    iterator = iter(original)
    for _ in range(3):
        state = update(state, next(iterator), rng)
    expected_rng = (random.getstate(), np.random.get_state(), torch.get_rng_state().clone())
    try:
        full_state.save(config, state, a, rng, 3)
        checkpoint = tmp_path / "run/resume_checkpoints/000003"
        assert checkpoint.is_dir()
        manifest = json.loads((checkpoint / "resume_manifest.json").read_text())
        assert manifest["contains_optimizer_state"] and manifest["contains_ema_params"]
        shapes = jax.eval_shape(lambda: state)
        shard = jax.sharding.NamedSharding(jax.sharding.Mesh(np.array(jax.devices()), ("x",)),
                                          jax.sharding.PartitionSpec())
        shardings = jax.tree.map(lambda _: shard, state)
        loaded, loaded_rng, host_rng = full_state.restore(checkpoint, config, shapes, shardings, b, shard)
        initial_sha = state_sha(state)
        full_state.restore_host_rng(host_rng)
        assert random.getstate() == expected_rng[0]
        np.testing.assert_array_equal(np.random.get_state()[1], expected_rng[1][1])
        torch.testing.assert_close(torch.get_rng_state(), expected_rng[2], rtol=0, atol=0)
        continued = iter(resumed)
        first_indices = None
        for _ in range(6):
            left, right = next(iterator), next(continued)
            if first_indices is None:
                first_indices = left["index"].tolist()
            for key in left:
                torch.testing.assert_close(left[key], right[key], rtol=0, atol=0)
            state, loaded = update(state, left, rng), update(loaded, right, loaded_rng)
            for x, y in zip(jax.tree.leaves(state), jax.tree.leaves(loaded), strict=True):
                np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
        # A truly new interpreter must reconstruct static model/optimizer code,
        # restore every leaf and fetch the same first unseen global batch.
        child_input = tmp_path / "fresh_process.pkl"
        child_input.write_bytes(pickle.dumps((config, data, initial_sha, first_indices)))
        child_code = '''
import sys,pickle
from pathlib import Path
import jax,numpy as np,jax.numpy as jnp,optax
from flax import nnx
from test_exact_resume import make_loader,TinyLoader,close,state_sha
from openpi.training import utils,full_state
config,data,expected,indices=pickle.loads(Path(sys.argv[1]).read_bytes())
loader=make_loader()
graph,params=nnx.split(nnx.Linear(2,1,rngs=nnx.Rngs(0)))
tx=optax.adamw(optax.warmup_cosine_decay_schedule(0.,.01,2,12),weight_decay=1e-10)
template=utils.TrainState(step=jnp.array(0),params=params,model_def=graph,tx=tx,opt_state=tx.init(params),ema_decay=.99,ema_params=params)
shard=jax.sharding.NamedSharding(jax.sharding.Mesh(np.array(jax.devices()),('x',)),jax.sharding.PartitionSpec())
try:
 state,rng,host=full_state.restore(Path(sys.argv[1]).parent/'run/resume_checkpoints/000003',config,jax.eval_shape(lambda:template),jax.tree.map(lambda _:shard,template),TinyLoader(data,loader),shard)
 assert state_sha(state)==expected
 full_state.restore_host_rng(host)
 assert next(iter(loader))['index'].tolist()==indices
 print('FRESH_PROCESS_RESTORE_PASS')
finally:
 close(loader)
'''
        child_env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(Path(__file__).parent), *sys.path]))
        child = subprocess.run([sys.executable, "-c", child_code, str(child_input)],
                               env=child_env, capture_output=True, text=True, timeout=300)
        assert child.returncode == 0, child.stdout + child.stderr
        assert "FRESH_PROCESS_RESTORE_PASS" in child.stdout
        # Corruption and missing state must fail closed before pickle restore.
        (checkpoint / "pipeline.pkl").write_bytes(b"corrupt")
        with pytest.raises(ValueError, match="integrity"):
            full_state.validate(checkpoint, config, b)
    finally:
        close(original); close(resumed)
