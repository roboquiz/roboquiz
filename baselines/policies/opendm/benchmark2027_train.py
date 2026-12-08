"""Explicit EE20/Joint14 contracts for the official OpenDM model and DMTrainer.

No training loop is implemented here. Normal invocations only inspect the contract;
formal training requires --formal, which this adaptation task never invokes.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

POLICY = Path(__file__).resolve().parent
XPL = POLICY.parents[1]
sys.path.insert(0, str(POLICY / "opendm"))

if __package__:
    from .benchmark2027_data import DATASET, STATS_SHA, STATS_RELATIVE, EE20Dataset, EE20Normalizer, EE20Processor, sha256
else:
    from benchmark2027_data import DATASET, STATS_SHA, STATS_RELATIVE, EE20Dataset, EE20Normalizer, EE20Processor, sha256

BASE = os.environ.get("DM05_BASE", "./pretrained_models/dm05")
BASE_SHA = "8a5f81e751ecb52c018f634ffd3c6a61a420f70f1faa09eadecfb3bb5b1c8226"

if __package__:
    from .benchmark2027_checkpoint import checkpoint_mode
else:
    from benchmark2027_checkpoint import checkpoint_mode


def action_profile():
    profile = os.environ.get("DM05_ACTION_REPRESENTATION", "ee20_rot6d")
    if profile not in ("ee20_rot6d", "joint14_abs"):
        raise ValueError("Unknown DM05 action representation")
    if profile == "joint14_abs":
        from benchmark2027_data import MIX24
        if Path(DATASET).resolve() != Path(MIX24).resolve():
            raise ValueError("Joint14 requires the explicitly selected mix24 dataset")
    return profile


def runtime_plan(world=None):
    """Resolve the explicitly selected topology; never alter global batch on OOM."""
    selected = int(os.environ.get("DM05_TRAIN_WORLD_SIZE", "16"))
    world = selected if world is None else int(world)
    if selected not in (8, 16) or world not in (1, 8, 16):
        raise ValueError("Supported production worlds are8 and16; qualification also allows1")
    batch = int(os.environ.get("DM05_GLOBAL_BATCH", "256"))
    default_micro = 2 if world == 8 else (4 if world == 16 else 1)
    micro = int(os.environ.get("DM05_MICROBATCH", default_micro)) if world == selected else default_micro
    allowed_micro = (1, 2, 4, 8, 16) if world == 8 else (1, 2, 4, 8)
    if batch not in (128, 256) or micro not in allowed_micro or batch % (world * micro):
        raise ValueError("Global batch must divide exactly into world x microbatch")
    return dict(world_size=world, global_batch=batch, microbatch=micro,
                accumulation_steps=batch // (world * micro),
                fsdp_strategy="FULL_SHARD" if world == 8 else ("HYBRID_SHARD" if world == 16 else "NO_SHARD"),
                fsdp_wrapping="root-only FULL_SHARD8" if world == 8 else
                    ("root-only HYBRID_SHARD 8x2" if world == 16 else "unsharded qualification"))

def recipe():
    plan = runtime_plan()
    result = dict(
        dataset=DATASET,
        base=BASE,
        base_sha256=BASE_SHA,
        stats_sha256=STATS_SHA,
        stats_relative=STATS_RELATIVE,
        max_steps=60000,
        effective_batch=plan["global_batch"],
        seed=0,
        optimizer="AdamW",
        betas=[0.9, 0.95],
        eps=1e-8,
        weight_decay=1e-10,
        gradient_clip=1.0,
        peak_lr=2.5e-5,
        warmup_steps=1000,
        decay_end=30000,
        final_lr=2.5e-6,
        chunk_size=50,
        physical_action_dim=20,
        internal_action_dim=32,
        action_format="EE absolute column-major rot6D",
        relative_actions=False,
        full_finetuning=True,
        freeze_vlm_embedding=False,
        bf16_compute=True,
        parameter_dtype="float32",
        gradient_checkpointing=True,
        distributed_world_size=plan["world_size"],
        distributed_microbatch=plan["microbatch"],
        distributed_accumulation_steps=plan["accumulation_steps"],
        fsdp_wrapping=plan["fsdp_wrapping"],
        mem=False,
        rtc=False,
        ema=False,
        continuity_loss=False,
        save_steps=5000,
        checkpoint_mode=checkpoint_mode(),
        model_only_inference_checkpoint=checkpoint_mode() == "model_only",
        optimizer_resume_supported=checkpoint_mode() == "full_state",
        held_out=False,
        checkpoint_steps=list(range(5000, 60001, 5000)),
        checkpoint_selection="60000 primary; 5k diagnostics; no test selection",
        source="OpenDM 5186ad7738d3cd0161ad35f98e84621a93844355 + baseline-local EE20 boundary",
    )
    result["action_representation"] = action_profile()
    if action_profile() == "joint14_abs":
        from benchmark2027_joint14 import STATS_SHA as joint_sha, STATS_RELATIVE as joint_stats
        result.update(physical_action_dim=14, action_format="joint14 absolute radians + gripper01",
                      state_key="observation.joint", action_key="action.joint",
                      valid_key="action.joint_valid", stats_sha256=joint_sha,
                      stats_relative=joint_stats, internal_padding_dimensions=18,
                      source="OpenDM 5186ad7738d3cd0161ad35f98e84621a93844355 + Joint14 data boundary")
    return result


def load_processor(path=BASE):
    from transformers import GemmaTokenizer, Gemma3Processor, AutoImageProcessor

    root = Path(path)
    assets = root / "dm05_processor" if (root / "dm05_processor").exists() else root
    # HF5.3 forwards the serialized fix_mistral_regex twice. Load the identical
    # Rust tokenizer JSON directly, removing only this unsupported metadata flag.
    cfg = json.loads((assets / "tokenizer_config.json").read_text())
    for key in ("fix_mistral_regex", "tokenizer_class", "processor_class"):
        cfg.pop(key, None)
    tokenizer = GemmaTokenizer(tokenizer_file=str(assets / "tokenizer.json"), **cfg)
    image = AutoImageProcessor.from_pretrained(assets, local_files_only=True, use_fast=True)
    processor_cfg = json.loads((assets / "processor_config.json").read_text())
    return Gemma3Processor(
        image_processor=image,
        tokenizer=tokenizer,
        image_seq_length=processor_cfg.get("image_seq_length", 256),
        chat_template=(assets / "chat_template.jinja").read_text(),
    )


def load_model(path=BASE, *, dtype="float32", training=False, verify_payload=True):
    """Exact format mapping of the same robotic base, with no reinitialized keys.

    LeRobot adds one outer `model.` prefix. Native exports need no key mapping.
    Missing tied aliases are materialized only from the identical embedding tensor.
    """
    import torch
    from accelerate import init_empty_weights
    from safetensors.torch import load_file
    from opendm.model.dm05.dm05_arch import DM05Config, DM05ForConditionalGeneration
    from opendm.exp.dm05_exp import DM05ModelConfig

    root = Path(path)
    raw = json.loads((root / "config.json").read_text())
    original = "core_config" in raw
    if original and verify_payload and sha256(root / "model.safetensors") != BASE_SHA:
        raise ValueError("Historical DM05 base payload SHA mismatch")
    config = DM05Config(**(raw["core_config"] if original else raw))
    native = DM05ModelConfig(
        model_name_or_path=str(root),
        bf16=dtype == "bfloat16",
        freeze_vlm_embedding=False,
        liger_kernel=False,
        llm_attn_implementation="eager",
        vision_attn_implementation="sdpa",
        action_attn_implementation="sdpa",
        vlm_gradient_checkpointing=training,
        ae_gradient_checkpointing=training,
        force_fp32_action_path=False,
    )
    native._materialize_checkpoint_runtime_config(config)
    with init_empty_weights():
        model = DM05ForConditionalGeneration(config)
    state = load_file(root / "model.safetensors", device="cpu")
    if original:
        if not all(k.startswith("model.model.") for k in state):
            raise ValueError("Unexpected LeRobot weight key namespace")
        state = {k.removeprefix("model."): v for k, v in state.items()}
    expected = model.state_dict()
    serialized_tensors = len(state)
    aliases = {}
    # Safe serialization may keep either side of an explicitly tied pair.
    # Recover only aliases declared by the native model, in either direction.
    declared_ties = model.all_tied_weights_keys
    for alias, target in declared_ties.items():
        for missing, present in ((alias, target), (target, alias)):
            if missing not in state and present in state:
                if tuple(expected[missing].shape) != tuple(state[present].shape):
                    raise ValueError("Declared tied alias shape mismatch: " + missing)
                state[missing] = state[present]
                aliases[missing] = present
    if set(state) != set(expected):
        raise ValueError(
            {"missing": sorted(set(expected) - set(state)), "unexpected": sorted(set(state) - set(expected))}
        )
    model.load_state_dict(state, strict=True, assign=True)
    model.tie_weights()
    model.to(dtype=getattr(torch, dtype))
    native._apply_runtime_model_options(model)
    model.config.use_cache = False
    model.model.vlm.config.use_cache = False
    if any(not p.requires_grad for p in model.parameters()):
        raise ValueError("Full fine-tuning requires every parameter trainable")
    exact = {}
    for key, value in model.state_dict().items():
        if not torch.equal(value.detach().cpu(), state[key].to(value.dtype)):
            raise ValueError("Initialized tensor differs: " + key)
        if ".action_in_proj." in key or ".action_out_proj." in key:
            exact[key] = hashlib.sha256(
                value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
            ).hexdigest()
    identity = dict(
        strict_load=True,
        checkpoint=str(root),
        prefix_mapping="remove one model. wrapper" if original else "native",
        tensors=len(state),
        serialized_tensors=serialized_tensors,
        declared_tied_weights=declared_ties,
        tied_aliases=aliases,
        all_payload_tensors_exact=True,
        parameters=sum(p.numel() for p in model.parameters()),
        all_trainable=True,
        action_head_sha256=exact,
        parameter_dtype=dtype,
    )
    del state, expected
    return model, identity


def make_data(processor, root=DATASET):
    if action_profile() == "joint14_abs":
        from benchmark2027_joint14 import Joint14Normalizer, Joint14Processor, Joint14Dataset
        from benchmark2027_joint14 import STATS_SHA as joint_sha, STATS_RELATIVE as joint_stats
        bridge = Joint14Processor(processor, Joint14Normalizer(Path(root) / joint_stats, joint_sha))
        return Joint14Dataset(root, bridge), bridge
    normalizer = EE20Normalizer(Path(root) / STATS_RELATIVE, STATS_SHA)
    bridge = EE20Processor(processor, normalizer)
    return EE20Dataset(root, bridge), bridge


def make_training_collator(bridge):
    if action_profile() == "joint14_abs":
        from benchmark2027_joint14 import Joint14TrainingCollator
        return Joint14TrainingCollator(bridge)
    from benchmark2027_data import EE20TrainingCollator
    return EE20TrainingCollator(bridge)


def load_saved_action_processor(processor, checkpoint):
    root = Path(checkpoint)
    if action_profile() == "joint14_abs":
        from benchmark2027_joint14 import Joint14Processor, STATS_SHA as joint_sha
        bridge = Joint14Processor.from_pretrained(processor, root)
        if sha256(root / "normalization_stats.json") != joint_sha:
            raise ValueError("Checkpoint uses another Joint14 population")
        return bridge
    contract = json.loads((root / "ee20_contract.json").read_text())
    if contract["physical_dim"] != 20 or contract["relative_actions"] or contract["history_enabled"]:
        raise ValueError("Checkpoint is not the EE20 contract")
    return EE20Processor(processor, EE20Normalizer(root / "normalization_stats.json", STATS_SHA))


def source_identity():
    frozen = os.environ.get("DM05_FROZEN_SOURCE_IDENTITY")
    if frozen:
        identity = json.loads(Path(frozen).read_text())
        for rel, expected in identity["files"].items():
            if sha256(POLICY / rel) != expected:
                raise RuntimeError("Frozen source changed: " + rel)
        return identity

    def git(path):
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()

    files = {}
    for p in POLICY.rglob("*"):
        if (
            p.is_file()
            and p.suffix in (".py", ".sh", ".json", ".md", ".toml", ".yml")
            and not any(x in p.parts for x in ("__pycache__", "checkpoints", ".pytest_cache"))
        ):
            files[str(p.relative_to(POLICY))] = sha256(p)
    return dict(
        robodojo_commit=git(XPL.parent),
        xpolicylab_commit=git(XPL),
        upstream_opendm_commit="5186ad7738d3cd0161ad35f98e84621a93844355",
        files=files,
        action_representation=action_profile(),
        dataset_identity={
            "root": DATASET,
            "metadata_sha256": {
                rel: sha256(Path(DATASET) / rel)
                for rel in ("meta/info.json", recipe()["stats_relative"],
                            "POLICY_CONSUMPTION.json", "PAYLOAD_HASHES.json", "SAMPLE_MAPPING.jsonl")
                if (Path(DATASET) / rel).is_file()
            },
        },
    )


def trainer_class():
    import torch
    from opendm.trainer.trainer import DMTrainer

    class EE20Trainer(DMTrainer):
        """Native HF/OpenDM training, with the frozen schedule and model-only I/O."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if int(os.environ.get("WORLD_SIZE", "1")) > 1:
                # Torch2.7 requires a policy (or explicit groups) for HSDP.
                # A non-None policy permits its native 8x2 group construction;
                # returning False prevents every child wrap and keeps one root.
                def root_only_policy(module, recurse, nonwrapped_numel):
                    return False

                self.accelerator.state.fsdp_plugin.auto_wrap_policy = root_only_policy

        def _link_exp_config(self):
            args = super()._link_exp_config()
            args.adam_epsilon = 1e-8
            args.max_grad_norm = 1.0
            args.save_only_model = checkpoint_mode() == "model_only"
            args.restore_callback_states_from_checkpoint = checkpoint_mode() == "full_state"
            args.save_total_limit = 12
            args.seed = args.data_seed = 0
            # Native FSDP1 hybrid sharding: 8 shards/node, 2 replicated nodes.
            # Root-only wrapping follows native OpenDM's non-auto-wrapped backend.
            # Prefix K/V caches escape decoder layers through mutation, so a layer's
            # output hooks do not cover every gradient path. The suffix also reads
            # projection parameters directly. Both need the outer loss-bearing root.
            if int(os.environ.get("WORLD_SIZE", "1")) > 1:
                from transformers.trainer_utils import FSDPOption

                args.fsdp = [getattr(FSDPOption, runtime_plan(int(os.environ["WORLD_SIZE"]))["fsdp_strategy"])]
                config = dict(args.fsdp_config)
                config.update(
                    auto_wrap_policy="NO_WRAP",
                    use_orig_params=True,
                    sync_module_states=True,
                    limit_all_gathers=True,
                    version=1,
                )
                # Re-run TrainingArguments validation/backend setup with final values.
                args = dataclasses.replace(args, fsdp=args.fsdp, fsdp_config=config, ddp_find_unused_parameters=False)
            return args

        def get_train_dataloader(self):
            from benchmark2027_runtime import bound_dataloader_wait
            return bound_dataloader_wait(super().get_train_dataloader())

        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            diagnostic = inputs.pop("_target_continuity", None)
            value = super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)
            if diagnostic:
                values = torch.tensor(list(diagnostic.values()), device=self.args.device, dtype=torch.float32)
                if torch.distributed.is_initialized():
                    torch.distributed.all_reduce(values)
                    values /= torch.distributed.get_world_size()
                self.loss_cache.update(dict(zip(diagnostic, values.cpu().tolist())))
            return value

        def create_scheduler(self, num_training_steps, optimizer=None):
            if self.lr_scheduler is None:

                def scale(step):
                    if step < 1000:
                        return (step + 1) / (1000 + 1)
                    progress = min(1.0, (step - 1000) / (30000 - 1000))
                    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))

                self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer or self.optimizer, scale)
            return self.lr_scheduler

        def _save_checkpoint(self, model, trial, metrics=None):
            step = int(self.state.global_step)
            if not self.exp_config.qualification_only and step % 5000:
                raise ValueError("Only 5k cadence model-only checkpoints are allowed")
            # All ranks enter the collective. Never call super/_save_optimizer/
            # save_state, DCP, accelerator.save_state, or scheduler/RNG persistence.
            state = self.accelerator.get_state_dict(self.model_wrapped)
            if self.args.should_save:
                target = Path(self.args.output_dir) / f"checkpoint-{step}"
                temporary = target.with_name(target.name + ".partial")
                temporary.mkdir(parents=True, exist_ok=False)
                unwrapped = self.accelerator.unwrap_model(self.model)
                # FSDP's CPU collection may clone the two names of a tied tensor.
                # Re-share only declared byte-equal aliases so safetensors exports
                # one embedding, preserving every value without duplicate payload.
                coalesced = {}
                for alias, target_key in unwrapped.all_tied_weights_keys.items():
                    if alias in state and target_key in state:
                        if not torch.equal(state[alias], state[target_key]):
                            raise ValueError("FSDP tied weights diverged: " + alias)
                        state[alias] = state[target_key]
                        coalesced[alias] = target_key
                if self.exp_config.qualification_only and getattr(self.exp_config, "qualification_inference_reference", True):
                    # Predict from the live collected tensors before serialization.
                    # This is a separate, unsharded inference model; no action-layer
                    # forward hooks are bypassed on the training FSDP model.
                    import copy
                    import gc
                    import numpy as np
                    from accelerate import init_empty_weights
                    from opendm.model.dm05.dm05_arch import DM05ForConditionalGeneration

                    with init_empty_weights():
                        reference = DM05ForConditionalGeneration(copy.deepcopy(unwrapped.config))
                    reference.load_state_dict(state, strict=True, assign=True)
                    reference.tie_weights()
                    reference = reference.to(dtype=torch.bfloat16, device="cuda").eval()
                    # The native action constructor resets its backend to eager.
                    # Apply the same official runtime setter used by reload.
                    reference.set_attention_implementation(
                        llm_attn_implementation="eager",
                        vision_attn_implementation="sdpa",
                        action_attn_implementation="sdpa",
                        bf16=True,
                    )
                    sample = self.train_dataset[0]
                    batch = {k: v.cuda() for k, v in sample.items() if k != "action"}
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                        prediction = reference.inference_action(**batch, diffusion_steps=10, diffusion_noise_seed=123)
                    physical = self.exp_config.action_processor.normalizer.denormalize(prediction.float().cpu().numpy())
                    np.save(Path(self.args.output_dir) / f"reference_step{step}.npy", physical)
                    del reference, batch, prediction
                    gc.collect()
                    torch.cuda.empty_cache()
                unwrapped.save_pretrained(temporary, state_dict=state, safe_serialization=True, max_shard_size="64GB")
                self.exp_config.action_processor.save_pretrained(temporary)
                (temporary / "train_config.json").write_text(
                    json.dumps(
                        {
                            "production_recipe": recipe(),
                            "actual_training_arguments": self.args.to_dict(),
                            "qualification_only": self.exp_config.qualification_only,
                        },
                        indent=2,
                    )
                    + "\n"
                )
                source = source_identity()
                provenance = temporary / "provenance"
                provenance.mkdir()
                (provenance / "source_identity.json").write_text(json.dumps(source, indent=2) + "\n")
                for rel in source["files"]:
                    p = POLICY / rel
                    dest = provenance / "source" / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(p, dest)
                manifest = dict(
                    step=step,
                    tied_aliases_coalesced=coalesced,
                    model_only_inference_checkpoint=True,
                    optimizer_resume_supported=False,
                    formal_training_started=not self.exp_config.qualification_only,
                    source=source,
                    dataset=DATASET,
                    base_sha256=BASE_SHA,
                    action_representation=action_profile(),
                    physical_action_dim=recipe()["physical_action_dim"],
                    normalization_sha256=sha256(self.exp_config.action_processor.normalizer.path),
                    files={},
                )
                for p in temporary.rglob("*"):
                    if p.is_file():
                        manifest["files"][str(p.relative_to(temporary))] = {
                            "bytes": p.stat().st_size,
                            "sha256": sha256(p),
                        }
                (temporary / "checkpoint_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
                if any(
                    p.relative_to(temporary).parts[0] != "provenance"
                    and any(
                        x in str(p.relative_to(temporary))
                        for x in ("optimizer", "training_state", ".distcp", "pytorch_model_fsdp")
                    )
                    for p in temporary.rglob("*")
                    if p.is_file()
                ):
                    raise ValueError("Forbidden training-state artifact")
                temporary.rename(target)
            del state
            self.accelerator.wait_for_everyone()

    if checkpoint_mode() == "full_state":
        if __package__:
            from .benchmark2027_checkpoint import FullStateCheckpointMixin
        else:
            from benchmark2027_checkpoint import FullStateCheckpointMixin

        class FullStateEE20Trainer(FullStateCheckpointMixin, EE20Trainer):
            pass

        return FullStateEE20Trainer
    return EE20Trainer


def make_experiment(output, qualification_steps=None, resume_from_checkpoint=None):
    from opendm.exp.dm05_exp import DM05Exp
    from opendm.constants.robot import ActionMode

    class EE20Exp(DM05Exp):
        def _initialize_train(self):
            self.model, identity = load_model(path=resume_from_checkpoint or BASE, training=True)
            self.processor = load_processor(resume_from_checkpoint or BASE)
            dataset, self.action_processor = make_data(self.processor)
            collator = make_training_collator(self.action_processor)
            self.trainer = trainer_class()(
                model=self.model,
                processing_class=self.processor,
                exp_config=self,
                train_dataset=dataset,
                data_collator=collator,
            )
            from transformers import TrainerCallback

            experiment = self

            class Proof(TrainerCallback):
                def on_train_begin(self, args, state, control, **kwargs):
                    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

                    wrapped = experiment.trainer.model_wrapped
                    record = {
                        "world_size": int(os.environ.get("WORLD_SIZE", "1")),
                        "formal_training_started": not experiment.qualification_only,
                    }
                    if record["world_size"] > 1:
                        assert isinstance(wrapped, FSDP)
                        record["sharding_strategy"] = str(wrapped.sharding_strategy)
                        record["shard_group_size"] = wrapped.process_group.size()
                        replicas = getattr(wrapped, "_inter_node_pg", None)
                        record["replicate_group_size"] = replicas.size() if replicas is not None else 1
                        record["wrapped_modules"] = sum(isinstance(m, FSDP) for m in wrapped.modules())
                        assert record["shard_group_size"] == 8
                        assert record["replicate_group_size"] == record["world_size"] // 8
                        assert wrapped.sharding_strategy.name == runtime_plan(record["world_size"])["fsdp_strategy"]
                        native = experiment.trainer.accelerator.unwrap_model(wrapped)
                        assert not any(isinstance(layer, FSDP) for layer in native.model.action_expert.layers)
                        assert record["wrapped_modules"] == 1
                        record["action_layers_not_individually_wrapped"] = True
                        record["prefix_layers_not_individually_wrapped"] = True
                        record["gradient_checkpointing"] = "native non-reentrant VLM + AE"
                    Path(output, f"fsdp.rank{os.environ.get('RANK', '0')}.json").write_text(
                        json.dumps(record, indent=2)
                    )

            class Progress(TrainerCallback):
                def on_train_begin(self, args, state, control, **kwargs):
                    import torch
                    self.probe = next(p for p in experiment.trainer.model_wrapped.parameters() if p.requires_grad and p.numel())
                    count = min(4096,self.probe.numel())
                    self.probe_indices = (torch.arange(count,device=self.probe.device,dtype=torch.long)
                                          * (self.probe.numel()-1) // max(count-1,1))
                    value = self.probe.detach().flatten()[self.probe_indices].float().cpu().numpy()
                    self.probe_before = hashlib.sha256(value.tobytes()).hexdigest()

                def on_step_end(self, args, state, control, **kwargs):
                    import torch
                    import time
                    if state.global_step <= 3 or state.global_step % 50 == 0:
                        value = self.probe.detach().flatten()[self.probe_indices].float().cpu().numpy()
                        digest = hashlib.sha256(value.tobytes()).hexdigest()
                        memory = dict(rank=args.process_index,step=state.global_step,
                                      peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
                                      peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
                                      probe_before=self.probe_before,probe_after=digest,
                                      sampled_parameter_changed=digest!=self.probe_before,
                                      microbatch=args.per_device_train_batch_size,
                                      accumulation=args.gradient_accumulation_steps,
                                      global_batch=runtime_plan()["global_batch"],unix=time.time())
                        Path(output,f"memory.rank{args.process_index}.json").write_text(json.dumps(memory,indent=2))
                    if args.process_index == 0:
                        import time
                        record = dict(step=state.global_step, max_steps=state.max_steps,
                                      unix=time.time(), training_started=not experiment.qualification_only,
                                      checkpoint_mode=checkpoint_mode(),
                                      model_only_inference_checkpoint=checkpoint_mode() == "model_only",
                                      optimizer_resume_supported=checkpoint_mode() == "full_state")
                        dest = Path(output) / "progress.json"
                        tmp = dest.with_suffix(".tmp")
                        tmp.write_text(json.dumps(record) + "\n")
                        tmp.replace(dest)

            # Native DMTrainer already adds step to logs. Keep a dedicated
            # callback with explicit key precedence instead of duplicate kwargs.
            from benchmark2027_runtime import make_metrics_callback
            self.trainer.add_callback(make_metrics_callback(output))
            self.trainer.add_callback(Progress())
            self.trainer.add_callback(Proof())
            evidence = Path(output) / f"strict_load.rank{os.environ.get('RANK', '0')}.json"
            evidence.parent.mkdir(parents=True, exist_ok=True)
            evidence.write_text(json.dumps(identity, indent=2) + "\n")

        def train(self):
            # Exact resume is explicit and validated; never infer it from the
            # existence of an output directory or from a model-only artifact.
            self._initialize_train()
            self.trainer.train(resume_from_checkpoint=str(resume_from_checkpoint) if resume_from_checkpoint else None)

    exp = EE20Exp()
    exp.qualification_only = qualification_steps is not None
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world not in (1, 8, 16):
        raise ValueError("Supported topology is1GPU,1x8 or2x8 GPUs")
    plan = runtime_plan(world)
    exp.model_config.model_name_or_path = BASE
    exp.data_config.action_mode = ActionMode.ABSOLUTE
    exp.data_config.is_history = False
    t = exp.trainer_config
    t.output_dir = str(output)
    t.run_name = Path(output).name
    t.num_train_steps = qualification_steps or 60000
    t.seed = 0
    t.per_device_train_batch_size = plan["microbatch"]
    t.gradient_accumulation_steps = plan["accumulation_steps"]
    t.save_strategy = "steps"
    t.save_steps = qualification_steps or 5000
    t.save_only_model = checkpoint_mode() == "model_only"
    t.save_total_limit = 12
    t.bf16 = True
    t.tf32 = False
    t.model_max_length = 1024
    t.dataloader_num_workers = 4 if world > 1 or not qualification_steps else 0
    t.dataloader_persistent_workers = t.dataloader_num_workers > 0
    t.dataloader_prefetch_factor = 2 if t.dataloader_num_workers else None
    t.logging_steps = 1 if qualification_steps else 50
    t.wandb_project = None
    return exp


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--output", type=Path)
    p.add_argument("--formal", action="store_true")
    p.add_argument("--qualification-steps", type=int, choices=(1, 2))
    p.add_argument("--checkpoint-mode", choices=("model_only", "full_state"))
    p.add_argument("--resume-from-checkpoint", type=Path)
    a = p.parse_args()
    if a.checkpoint_mode:
        os.environ["DM05_CHECKPOINT_MODE"] = a.checkpoint_mode
    if a.resume_from_checkpoint and checkpoint_mode() != "full_state":
        p.error("Exact resume requires --checkpoint-mode full_state")
    if a.resume_from_checkpoint and not (a.formal or a.qualification_steps):
        p.error("Resume requires an explicit training or qualification invocation")
    if a.resume_from_checkpoint and a.output and a.output.resolve().is_relative_to(a.resume_from_checkpoint.resolve()):
        p.error("Resume output must be a fresh directory outside the immutable source checkpoint")
    if not a.formal and not a.qualification_steps:
        print(json.dumps(recipe(), indent=2))
        return
    if a.formal and a.qualification_steps:
        p.error("Formal and qualification modes are mutually exclusive")
    if a.output is None:
        p.error("Provide a fresh run output outside the repository")
    if Path(__file__).resolve().is_relative_to(a.output.resolve()):
        p.error("Output cannot contain source")
    if str(a.output.resolve()).startswith(str(XPL.resolve())):
        p.error("Artifacts belong outside Git")
    os.environ.setdefault("WORLD_SIZE", "1")
    import torch
    import torch.distributed as dist

    world = int(os.environ["WORLD_SIZE"])
    if a.resume_from_checkpoint:
        from benchmark2027_checkpoint import validate_resume
        validate_resume(a.resume_from_checkpoint, recipe(), hash_payload=int(os.environ.get("RANK", "0")) == 0, require_formal=a.formal)
    if a.formal and world != runtime_plan()["world_size"]:
        p.error("WORLD_SIZE must match the explicitly selected production topology")
    if world > 1:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl")
        status = torch.tensor([0], device="cuda")
        if dist.get_rank() == 0:
            try:
                a.output.mkdir(parents=True, exist_ok=False)
            except FileExistsError:
                status[0] = 1
        dist.broadcast(status, src=0)
        if status.item():
            raise ValueError("Output already exists; automatic resume prohibited")
        dist.barrier()
    else:
        a.output.mkdir(parents=True, exist_ok=False)
    make_experiment(a.output, a.qualification_steps, a.resume_from_checkpoint).train()


if __name__ == "__main__":
    main()
