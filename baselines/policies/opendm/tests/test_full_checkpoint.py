"""Real native Trainer save/reload continuity tests; CPU is not GPU qualification."""
import hashlib
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest
import torch
from transformers import PretrainedConfig, PreTrainedModel

import benchmark2027_train as training
from benchmark2027_checkpoint import checkpoint_mode, validate_resume


class TinyConfig(PretrainedConfig):
    model_type = "dm05-checkpoint-cpu-fixture"


class TinyModel(PreTrainedModel):
    config_class = TinyConfig

    def __init__(self, config):
        super().__init__(config)
        self.projection = torch.nn.Linear(14, 32)
        self.dropout = torch.nn.Dropout(0.25)
        self.readout = torch.nn.Linear(32, 1)
        self.seen = []
        self.post_init()

    def forward(self, inputs, target, sample_id):
        self.seen.append(sample_id.detach().cpu().tolist())
        y = self.readout(self.dropout(torch.tanh(self.projection(inputs)))).squeeze(-1)
        loss = (y - target).float().square().mean()
        return {"loss": loss, "fm_loss": loss.detach()}


class Rows(torch.utils.data.Dataset):
    def __len__(self):
        return 40

    def __getitem__(self, index):
        # No worker-local stochastic augmentation, as in the production reader.
        x = torch.arange(14, dtype=torch.float32) * 0.02 + index * 0.01
        return {"inputs": x, "target": torch.tensor(index * 0.005), "sample_id": torch.tensor(index)}


def digest(value):
    h = hashlib.sha256()

    def visit(x):
        if torch.is_tensor(x):
            t = x.detach().cpu().contiguous()
            h.update(str((t.dtype, tuple(t.shape))).encode())
            h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(x, dict):
            for key in sorted(x, key=str):
                h.update(str(key).encode()); visit(x[key])
        elif isinstance(x, (list, tuple)):
            for item in x: visit(item)
        else:
            h.update(repr(x).encode())
    visit(value)
    return h.hexdigest()


@pytest.fixture
def configured(monkeypatch, tmp_path):
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("DM05_CHECKPOINT_MODE", "full_state")
    monkeypatch.setenv("DM05_TRAIN_WORLD_SIZE", "8")
    monkeypatch.setenv("DM05_GLOBAL_BATCH", "128")
    monkeypatch.setenv("DM05_MICROBATCH", "16")
    monkeypatch.setenv("DM05_ACTION_REPRESENTATION", "joint14_abs")
    monkeypatch.delenv("DM05_FROZEN_SOURCE_IDENTITY", raising=False)
    import benchmark2027_data

    root = str(tmp_path / "mix24")
    monkeypatch.setattr(benchmark2027_data, "MIX24", root)
    monkeypatch.setattr(training, "DATASET", root)
    recipe = training.recipe()
    stats = Path(root) / recipe["stats_relative"]
    stats.parent.mkdir(parents=True)
    stats.write_text(json.dumps({
        key: {"q01": [-1.] * 14, "q99": [1.] * 14}
        for key in ("observation.joint", "action.joint")
    }), encoding="utf-8")
    recipe.update(distributed_world_size=1, distributed_microbatch=2,
                  distributed_accumulation_steps=1, effective_batch=2,
                  stats_sha256=training.sha256(stats),
                  fsdp_wrapping="unsharded CPU continuity qualification")
    monkeypatch.setattr(training, "recipe", lambda: dict(recipe))
    src = {"files": {"benchmark2027_checkpoint.py": training.sha256(training.POLICY / "benchmark2027_checkpoint.py")},
           "dataset_identity": {"root": root, "metadata_sha256": {recipe["stats_relative"]: recipe["stats_sha256"]}}}
    monkeypatch.setattr(training, "source_identity", lambda: src)
    return recipe


def make_trainer(path):
    from opendm.exp.dm05_exp import DM05Exp
    exp = DM05Exp()
    t = exp.trainer_config
    t.output_dir = str(path)
    t.run_name = path.name
    t.num_train_steps = 6
    t.per_device_train_batch_size = 2
    t.gradient_accumulation_steps = 1
    t.bf16 = False
    t.tf32 = False
    t.save_strategy = "steps"
    t.save_steps = 2
    t.save_total_limit = 12
    t.save_only_model = False
    t.dataloader_num_workers = 4
    t.dataloader_persistent_workers = True
    t.dataloader_prefetch_factor = 2
    t.logging_steps = 1
    t.wandb_project = None
    t.fsdp1 = False
    exp.qualification_only = True
    exp.qualification_inference_reference = False
    stats = Path(training.DATASET) / training.recipe()["stats_relative"]

    class Bridge:
        normalizer = SimpleNamespace(path=stats)

        def save_pretrained(self, dest):
            shutil.copy2(stats, Path(dest) / "normalization_stats.json")
            (Path(dest) / "joint14_contract.json").write_text(json.dumps({"format": "joint14_abs", "physical_dim": 14, "internal_dim": 32}))
    exp.action_processor = Bridge()

    class FixtureTrainer(training.trainer_class()):
        def create_optimizer(self, model=None):
            if self.optimizer is None:
                self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=2.5e-5,
                                                  betas=(0.9, 0.95), eps=1e-8, weight_decay=1e-10)
            return self.optimizer
    torch.manual_seed(0)
    trainer = FixtureTrainer(model=TinyModel(TinyConfig()), exp_config=exp, train_dataset=Rows())
    trainer.args.use_cpu = True
    return trainer


def test_native_four_worker_exact_cpu_continuation(configured, tmp_path):
    baseline = make_trainer(tmp_path / "continuous")
    baseline.train()
    checkpoint = tmp_path / "continuous/checkpoint-2"
    contract = validate_resume(checkpoint, configured)
    assert contract["global_step"] == 2
    with pytest.raises(ValueError, match="Qualification"):
        validate_resume(checkpoint, configured, require_formal=True)
    manifest = json.loads((checkpoint / "checkpoint_manifest.json").read_text())
    assert manifest["optimizer_resume_supported"] and not manifest["model_only_inference_checkpoint"]
    assert (checkpoint / "optimizer.pt").is_file()
    assert (checkpoint / "scheduler.pt").is_file()
    assert (checkpoint / "rng_state.pth").is_file()
    expected_model = digest(baseline.model.state_dict())
    expected_optimizer = digest(baseline.optimizer.state_dict())
    expected_scheduler = digest(baseline.lr_scheduler.state_dict())
    expected_seen = baseline.model.seen[2:]
    expected_logs = [x["loss"] for x in baseline.state.log_history if "loss" in x][2:]
    resumed = make_trainer(tmp_path / "resumed")
    resumed.train(resume_from_checkpoint=str(checkpoint))
    assert resumed.state.global_step == 6
    assert digest(resumed.model.state_dict()) == expected_model
    assert digest(resumed.optimizer.state_dict()) == expected_optimizer
    assert digest(resumed.lr_scheduler.state_dict()) == expected_scheduler
    assert resumed.model.seen == expected_seen
    assert [x["loss"] for x in resumed.state.log_history if "loss" in x][2:] == expected_logs
    # A tempting weight-only or changed-batch restart must not pass as exact.
    wrong = dict(configured, effective_batch=4)
    with pytest.raises(ValueError, match="contract differs"):
        validate_resume(checkpoint, wrong)
    broken = tmp_path / "missing_rng"
    shutil.copytree(checkpoint, broken)
    (broken / "rng_state.pth").unlink()
    with pytest.raises(ValueError, match="missing"):
        validate_resume(broken, configured)
    corrupt = tmp_path / "corrupt_model"
    shutil.copytree(checkpoint, corrupt)
    model = corrupt / "model.safetensors"
    payload = bytearray(model.read_bytes()); payload[-1] ^= 1; model.write_bytes(payload)
    with pytest.raises(ValueError, match="SHA mismatch"):
        validate_resume(corrupt, configured)


def test_rejects_model_only_before_loading(configured, tmp_path):
    with pytest.raises(ValueError, match="model-only"):
        validate_resume(tmp_path, configured)


def test_mode_is_explicit_and_legacy_works(monkeypatch):
    monkeypatch.delenv("DM05_CHECKPOINT_MODE", raising=False)
    assert checkpoint_mode() == "full_state"
    monkeypatch.setenv("DM05_CHECKPOINT_MODE", "model_only")
    assert not training.recipe()["optimizer_resume_supported"]
    monkeypatch.setenv("DM05_CHECKPOINT_MODE", "invalid")
    with pytest.raises(ValueError): checkpoint_mode()
