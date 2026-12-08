"""Atomic full-state checkpoints on the installed HF/OpenDM native save/load path.

The model-only exporter remains available for historical compatibility. Full mode
adds HF/FSDP optimizer, scheduler, rank RNG and TrainerState, without changing the
optimizer, model forward, loss or native training loop.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time


def checkpoint_mode():
    mode = os.environ.get("DM05_CHECKPOINT_MODE", "full_state")
    if mode not in ("model_only", "full_state"):
        raise ValueError("DM05_CHECKPOINT_MODE must be model_only or full_state")
    return mode


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def resume_signature(recipe):
    """Fields whose changes would invalidate exact optimizer/data continuation."""
    keys = (
        "dataset", "base_sha256", "stats_sha256", "action_representation",
        "physical_action_dim", "internal_action_dim", "chunk_size", "seed",
        "effective_batch", "distributed_world_size", "distributed_microbatch",
        "distributed_accumulation_steps", "fsdp_wrapping", "optimizer", "betas",
        "eps", "weight_decay", "gradient_clip", "peak_lr", "warmup_steps",
        "decay_end", "final_lr", "bf16_compute", "parameter_dtype",
        "gradient_checkpointing", "full_finetuning", "freeze_vlm_embedding",
        "mem", "rtc", "ema", "continuity_loss", "max_steps",
    )
    return {key: recipe[key] for key in keys}


def validate_resume(path, recipe, *, hash_payload=True, require_formal=False):
    """Reject model-only/partial/topology-mismatched resumes before GPU loading."""
    path = Path(path)
    if path.name.endswith(".partial") or not (path / "resume_contract.json").is_file():
        raise ValueError("Exact resume requires a completed full-state checkpoint; model-only is insufficient")
    manifest = json.loads((path / "checkpoint_manifest.json").read_text())
    contract = json.loads((path / "resume_contract.json").read_text())
    if require_formal and not manifest.get("formal_training_started"):
        raise ValueError("Qualification checkpoints cannot resume formal training")
    if not manifest.get("optimizer_resume_supported") or manifest.get("checkpoint_mode") != "full_state":
        raise ValueError("Checkpoint does not contain resumable training state")
    if contract["signature"] != resume_signature(recipe):
        raise ValueError("Resume science/topology/batch/dataset contract differs")
    if manifest.get("normalization_sha256") != recipe["stats_sha256"] or manifest.get("dataset") != recipe["dataset"]:
        raise ValueError("Resume dataset or normalization identity differs")
    # Compare the current immutable metadata to the saved population identity.
    identity = manifest["source"]["dataset_identity"]
    if identity["root"] != recipe["dataset"]:
        raise ValueError("Resume dataset root identity differs")
    for relative, expected in identity["metadata_sha256"].items():
        metadata = Path(recipe["dataset"]) / relative
        if not metadata.is_file() or sha256(metadata) != expected:
            raise ValueError("Resume dataset metadata changed: " + relative)
    import torch
    import transformers
    import accelerate
    versions = dict(torch=torch.__version__, transformers=transformers.__version__, accelerate=accelerate.__version__)
    if contract["versions"] != versions:
        raise ValueError("Exact resume requires the checkpoint's verified dependency versions")
    world = int(contract["world_size"])
    if int(os.environ.get("WORLD_SIZE", "1")) != world:
        raise ValueError("Exact rank RNG restore requires the same world size")
    required = ["model.safetensors", "trainer_state.json", "scheduler.pt", "data_resume.json"]
    required += (["pytorch_model_fsdp.bin", "optimizer.bin"] if world > 1 else ["optimizer.pt"])
    required += ([f"rng_state_{rank}.pth" for rank in range(world)] if world > 1 else ["rng_state.pth"])
    if any(name not in manifest["files"] or not (path / name).is_file() for name in required):
        raise ValueError("Full-state checkpoint is missing optimizer/scheduler/rank RNG/trainer state")
    state = json.loads((path / "trainer_state.json").read_text())
    if state["global_step"] != manifest["step"] or state["global_step"] != contract["global_step"]:
        raise ValueError("Model, optimizer and TrainerState checkpoint steps differ")
    for relative, item in manifest["files"].items():
        file = path / relative
        if not file.is_file() or file.stat().st_size != item["bytes"]:
            raise ValueError("Incomplete checkpoint: " + relative)
        if hash_payload and sha256(file) != item["sha256"]:
            raise ValueError("Checkpoint SHA mismatch: " + relative)
    return contract


class FullStateCheckpointMixin:
    """Compose native HF full persistence with the existing inference exporter."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.args.save_only_model = False
        self.args.ignore_data_skip = False
        if self.is_fsdp_enabled:
            from torch.distributed.fsdp import StateDictType, FullStateDictConfig, FullOptimStateDictConfig
            plugin = self.accelerator.state.fsdp_plugin
            plugin.state_dict_type = StateDictType.FULL_STATE_DICT
            # One full optimizer is written by rank0, never one full copy/rank.
            plugin.state_dict_config = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
            plugin.optim_state_dict_config = FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=True)

    def _get_output_dir(self, trial):
        parent = getattr(self, "_full_checkpoint_parent", None)
        return str(parent) if parent is not None else super()._get_output_dir(trial)

    def save_model(self, output_dir=None, _internal_call=False):
        """Reuse the tested exporter; native HF then appends training state."""
        parent = getattr(self, "_full_checkpoint_parent", None)
        if parent is None:
            return super().save_model(output_dir, _internal_call=_internal_call)
        step = int(self.state.global_step)
        expected = parent / f"checkpoint-{step}"
        if Path(output_dir) != expected:
            raise ValueError("Unexpected native checkpoint staging path")
        original = self.args.output_dir
        self.args.output_dir = str(parent)
        try:
            # The next MRO member is the existing tested model-only exporter.
            super()._save_checkpoint(self.model, None)
        finally:
            self.args.output_dir = original
        reference = parent / f"reference_step{step}.npy"
        if self.args.should_save and reference.exists():
            reference.rename(Path(original) / reference.name)

    def _save_checkpoint(self, model, trial, metrics=None):
        from transformers import Trainer
        import torch
        import accelerate
        import transformers
        if __package__:
            from .benchmark2027_train import recipe
        else:
            from benchmark2027_train import recipe

        step = int(self.state.global_step)
        root = Path(self.args.output_dir)
        target = root / f"checkpoint-{step}"
        parent = root / f"checkpoint-{step}.partial"
        if self.args.should_save:
            if target.exists():
                raise FileExistsError("Never overwrite an existing checkpoint")
            parent.mkdir(exist_ok=False)
        self.accelerator.wait_for_everyone()
        self._full_checkpoint_parent = parent
        try:
            # Native HF: save_model, FSDP model/optimizer, scheduler/scaler,
            # all rank RNG files, TrainerState/callback state. No custom loop.
            Trainer._save_checkpoint(self, model, trial)
        finally:
            self._full_checkpoint_parent = None
        self.accelerator.wait_for_everyone()
        staged = parent / f"checkpoint-{step}"
        if self.args.should_save:
            manifest_path = staged / "checkpoint_manifest.json"
            manifest = json.loads(manifest_path.read_text())
            world = self.args.world_size
            production = recipe()
            data = dict(global_step=step, epoch=self.state.epoch,
                        strategy="native HF Trainer deterministic epoch replay + batch skip",
                        ignore_data_skip=False, data_seed=self.args.data_seed,
                        workers=self.args.dataloader_num_workers,
                        dataset_length=len(self.train_dataset),
                        dataset_identity=manifest["source"]["dataset_identity"],
                        restriction="same world/batch/seed and deterministic dataset/collator; no worker stochastic augmentation")
            (staged / "data_resume.json").write_text(json.dumps(data, indent=2) + "\n")
            contract = dict(version=1, global_step=step, world_size=world,
                            signature=resume_signature(production),
                            versions=dict(torch=torch.__version__, transformers=transformers.__version__, accelerate=accelerate.__version__),
                            native_trainer_state=True, rank_rng_saved=True,
                            optimizer_layout="rank0-only FULL_STATE_DICT" if self.is_fsdp_enabled else "single optimizer.pt",
                            bitwise_equivalence_qualification="required separately; not inferred from file presence")
            (staged / "resume_contract.json").write_text(json.dumps(contract, indent=2) + "\n")
            # Save the real final arguments, not the temporary exporter directory.
            torch.save(self.args, staged / "training_args.bin")
            cfg = json.loads((staged / "train_config.json").read_text())
            cfg["actual_training_arguments"] = self.args.to_dict()
            (staged / "train_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
            manifest.update(checkpoint_mode="full_state", model_only_inference_checkpoint=False,
                            inference_model_included=True, optimizer_resume_supported=True,
                            world_size=world, resume_contract="resume_contract.json", files={})
            for file in staged.rglob("*"):
                if file.is_file() and file != manifest_path:
                    manifest["files"][str(file.relative_to(staged))] = dict(bytes=file.stat().st_size, sha256=sha256(file))
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
            validate_resume(staged, production, hash_payload=False)
            staged.rename(target)
            parent.rmdir()  # Own now-empty staging directory; no old artifact deleted.
        self.accelerator.wait_for_everyone()

