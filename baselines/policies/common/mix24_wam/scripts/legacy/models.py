"""Base-initialized WAM baselines: native Cosmos text vs frozen external Qwen.

The supplied Edge checkpoint's equivalence to the paper's pre-action PT-init
checkpoint is NOT established by its directory name or by resetting action heads.

Both use the identical official MoT video/action backbone, fresh action heads,
current-image VAE conditioning and a clean initial joint/EE-state action token.
Only qwen_external installs the soft-text embedding replacement hook.
"""
from __future__ import annotations

import contextlib
import json
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

FRESH_KEYS = ("action2llm", "llm2action", "action_modality_embed", "action_pos_embed")
TRAIN_KEYS = ("moe_gen", "time_embedder", "vae2llm", "llm2vae", *FRESH_KEYS)


def load_base(checkpoint, processor, vae, *, training, source_root, fresh_action_heads=True,
              enable_ema=False, video_frames=9, activation_checkpointing="selective",
              local_batch_size=1):
    """Instantiate the native training graph, not an inference-disabled training graph.

Config overrides are in memory only; the shared DCP JSON and VAE are untouched.
By default DCP loads the backbone while leaving fresh action heads for SFT.
Evaluation can preserve every official action tensor with fresh_action_heads=False.
"""
    import hydra
    import omegaconf
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_model_state_dict
    from cosmos_integration.compat import bundled_cosmos_processor, ensure_cosmos_python_compat
    ensure_cosmos_python_compat()
    from cosmos_framework.inference.model import Cosmos3OmniConfig, Cosmos3OmniModel
    from cosmos_framework.inference.common.config import structure_config
    from cosmos_integration.model import (
        _patch_cosmos_dense_single_sample_attention, _patch_cosmos_rotary_elementwise,
        _patch_cosmos_linear_fp32, _patch_cosmos_domain_linear_mm,
    )
    path = Path(checkpoint)
    if (path / "model/config.json").is_file():
        path /= "model"
    config = Cosmos3OmniConfig.from_pretrained(path)
    c = config.model["config"]
    c["tokenizer"]["vae_path"] = str(Path(vae).resolve())
    c["ema"]["enabled"] = bool(enable_ema)
    if activation_checkpointing not in ("none", "selective", "full"):
        raise ValueError(activation_checkpointing)
    c["activation_checkpointing"]["mode"] = activation_checkpointing if training else "none"
    c["parallelism"]["enable_inference_mode"] = not training
    c["parallelism"]["data_parallel_shard_degree"] = -1
    c["parallelism"]["data_parallel_replicate_degree"] = 1
    c["parallelism"]["fsdp_master_dtype"] = "float32"
    c["rectified_flow_training_config"]["loss_scale"] = 10.0
    c["rectified_flow_training_config"]["action_loss_weight"] = 10.0
    if int(video_frames) == 33:
        # Official DROID policy recipe: encode the full 33-frame window and do
        # not silently truncate its packed vision tokens.
        c["tokenizer"]["encode_exact_durations"] = [33]
        c["max_num_tokens_after_packing"] = -1
    Cosmos3OmniModel.before_load_model()
    _patch_cosmos_dense_single_sample_attention()
    if int(local_batch_size) > 1:
        from dense_batch_attention import patch_cosmos_dense_batched_attention
        patch_cosmos_dense_batched_attention()
    with bundled_cosmos_processor(processor), contextlib.chdir(Path(source_root)/"third_party/cosmos-framework"):
        cosmos = hydra.utils.instantiate(structure_config(config.model, omegaconf.DictConfig))
    state = get_model_state_dict(cosmos)
    # Base init is a warm start, not a resume. Official action SFT skips EMA and
    # then initializes it from the loaded regular network.
    state = {k: v for k, v in state.items() if "net_ema." not in k}
    if fresh_action_heads:
        state = {k: v for k, v in state.items() if not any(x in k for x in FRESH_KEYS)}
    dcp.load(state_dict=state, checkpoint_id=str(path))
    if enable_ema:
        cosmos.net_ema_worker.copy_to(src_model=cosmos.net, tgt_model=cosmos.net_ema)
    print('[BASE LOAD] '+str(dict(tensors=len(state), fresh_action_heads=fresh_action_heads,
          ema=enable_ema, loaded_action_keys=[k for k in state if any(x in k for x in FRESH_KEYS)])), flush=True)
    # These are the same Ampere-safe arithmetic patches as the colleague's path.
    _patch_cosmos_rotary_elementwise(cosmos)
    _patch_cosmos_linear_fp32(cosmos)
    _patch_cosmos_domain_linear_mm(cosmos)
    return cosmos


class RoboDojoWAM(nn.Module):
    def __init__(self, *, variant, checkpoint, processor, vae, qwen_path,
                 source_root, training=True, condition_tokens=128, fresh_action_heads=True,
                 video_frames=9, video_frame_stride=4, enable_ema=False,
                 use_ema_for_inference=False, prompt_format="plain",
                 activation_checkpointing="selective", local_batch_size=1, action_dim=14):
        super().__init__()
        if variant not in ("native", "qwen_external"):
            raise ValueError(variant)
        from cosmos_integration.alignment import CosmosVAAlignment
        from cosmos_integration.batch_adapter import CosmosVABatchAdapter
        self.variant = variant
        self.action_dim = int(action_dim)
        if self.action_dim not in (14, 20):
            raise ValueError("RoboDojo action width must be 14 joint or 20 EE rotation6D")
        self.video_frames = int(video_frames)
        self.video_frame_stride = int(video_frame_stride)
        self.use_ema_for_inference = bool(use_ema_for_inference)
        if prompt_format not in ("plain", "action_json", "action_json_horizon_v1"):
            raise ValueError(prompt_format)
        self.prompt_format = prompt_format
        self.cosmos = load_base(checkpoint, processor, vae, training=training, source_root=source_root,
                                fresh_action_heads=fresh_action_heads, enable_ema=enable_ema,
                                video_frames=self.video_frames,
                                activation_checkpointing=activation_checkpointing,
                                local_batch_size=local_batch_size)
        # Dedicated new domain slot. Never reinterpret a RoboTwin/D4 domain head.
        self.adapter = CosmosVABatchAdapter(
            alignment=CosmosVAAlignment(canonical_fps=25, action_dim=self.action_dim,
                                        video_frames=self.video_frames,
                                        video_frame_stride=self.video_frame_stride),
            domain_id=31, condition_tokens=condition_tokens, mode="wam")
        self.conditioner = None
        self.text_hook = None
        if variant == "qwen_external":
            from cosmos_integration.qwen35_conditioner import Qwen35CosmosConditioner
            from cosmos_integration.model import CosmosExternalTextHook
            self.conditioner = Qwen35CosmosConditioner(
                model_path=qwen_path, output_dim=int(self.cosmos.net.hidden_size),
                condition_tokens=condition_tokens, state_dim=self.action_dim,
                dtype=self.cosmos.precision, backbone_dtype=torch.float32,
                attn_implementation="sdpa", freeze_backbone=True,
                feature_layer=-1, fusion_mode="direct", state_injection="post",
                action_input="none", image_mode="legacy_concat",
                device=next(self.cosmos.net.parameters()).device)
            self.text_hook = CosmosExternalTextHook(self.cosmos.net, condition_tokens)
        for parameter in self.cosmos.parameters():
            parameter.requires_grad_(False)
        for name, parameter in self.cosmos.named_parameters():
            if name.startswith("net.") and any(key in name for key in TRAIN_KEYS):
                parameter.requires_grad_(True)

    def build_batch(self, local):
        from cosmos_framework.data.generator.action.utils.transforms import build_sequence_plan_from_mode
        batch, inputs = self.adapter.build(local, self.cosmos)
        device = next(self.cosmos.net.parameters()).device
        # Native use_state convention: clean state at t0, followed by 32 command targets.
        action_dim = self.adapter.alignment.action_dim
        states = F.pad(local["state"].float(), (0, int(self.cosmos.config.max_action_dim)-action_dim)).to(device)
        batch["action"] = [torch.cat([state[None], action], dim=0)
                           for state, action in zip(states, batch["action"])]
        batch["sequence_plan"] = [build_sequence_plan_from_mode(
            mode="wam", video_length=self.adapter.alignment.video_frames,
            action_length=33, has_text=True,
            video_temporal_downsample=4) for _ in batch["action"]]
        if self.variant == "native":
            prompts = [self.format_prompt(prompt) for prompt in inputs["prompts"]]
            batch[self.cosmos.input_caption_key] = prompts
            batch["text_token_ids"] = [torch.tensor(self.cosmos.vlm_processor.tokenize_text(
                prompt, is_video=False, use_system_prompt=False)[:4096], device=device).long().unsqueeze(0)
                for prompt in prompts]
        return batch, inputs

    def format_prompt(self, prompt):
        if getattr(self, "prompt_format", "plain") == "plain" or not prompt:
            return prompt
        description = prompt.rstrip()
        if description[-1] not in ".!?":
            description += "."
        alignment = self.adapter.alignment
        if self.prompt_format == "action_json_horizon_v1":
            # Versioned format: sparse video does not shorten the action horizon.
            # Leave legacy action_json byte-compatible for existing checkpoints.
            duration = alignment.horizon_seconds
            action_time = f"0:00-0:{duration:05.2f}"
            duration_text = f"{duration:g}s"
            video_fps = alignment.vision_fps
        else:
            duration = alignment.video_frames / 25
            action_time = f"0:00-0:{round(duration):02d}"
            duration_text = f"{int(duration)}s"
            video_fps = 25.0
        payload = {
            "cinematography": {
                "framing": "This video contains concatenated views from multiple camera perspectives."
            },
            "actions": [{"time": action_time, "description": description}],
            "duration": duration_text,
            "fps": video_fps,
            "resolution": {"H": 384, "W": 320},
            "aspect_ratio": "5,6",
        }
        return json.dumps(payload)

    def forward(self, local, iteration=0):
        batch, inputs = self.build_batch(local)
        if self.text_hook:
            self.text_hook.set(self.conditioner(**inputs))
        try:
            return self.cosmos.training_step(batch, iteration=iteration)
        finally:
            if self.text_hook:
                self.text_hook.clear()

    @torch.no_grad()
    def sample(self, local, *, seed=42, steps=10):
        batch, inputs = self.build_batch(local)
        context = contextlib.nullcontext()
        if self.text_hook:
            tokens = self.conditioner(**inputs)
            self.text_hook.set(tokens)
            context = self.text_hook.reserve_inference_text_slots(self.cosmos, tokens.shape[0])
        try:
            ema_context = (self.cosmos.ema_scope(context="RoboDojo inference")
                           if self.use_ema_for_inference else contextlib.nullcontext())
            with ema_context:
                with context:
                    result = self.cosmos.generate_samples_from_batch(
                        batch, guidance=1.0, seed=[seed], num_steps=steps, has_negative_prompt=False)
            # The native sampler returns the conditioned state too. Validate, then remove it.
            actions = result["action"][0]
            if tuple(actions.shape) != (33, self.adapter.alignment.action_dim):
                raise ValueError(f"Unexpected generated action layout: {tuple(actions.shape)}")
            result["action"] = [actions[1:]]
            return result
        finally:
            if self.text_hook:
                self.text_hook.clear()


def build_optimizers(model, learning_rate, weight_decay, action_head_lr_multiplier=1.0):
    if action_head_lr_multiplier <= 0:
        raise ValueError("Action-head LR multiplier must be positive")
    groups = {}
    for name, p in model.named_parameters():
        if p.requires_grad:
            mesh = getattr(p, "device_mesh", None)
            key = str(mesh.mesh_dim_names) if mesh is not None else "replicated"
            multiplier = action_head_lr_multiplier if any(x in name for x in FRESH_KEYS) else 1.0
            groups.setdefault(key, {}).setdefault(multiplier, []).append(p)
    return [torch.optim.AdamW([dict(params=params, lr=learning_rate*multiplier,
                                    recipe_lr=learning_rate*multiplier,
                                    lr_multiplier=multiplier)
                              for multiplier, params in group.items()], lr=learning_rate, betas=(0.9, 0.99),
            eps=1e-8, weight_decay=weight_decay, fused=True) for group in groups.values()]


@torch.no_grad()
def sync_and_clip(model):
    import torch.distributed as dist
    groups = {}
    for p in model.parameters():
        if p.grad is None:
            continue
        mesh = getattr(p, "device_mesh", None)
        if mesh is None and dist.is_initialized() and dist.get_world_size() > 1:
            dist.all_reduce(p.grad)
            p.grad.div_(dist.get_world_size())
        groups.setdefault(str(mesh.mesh_dim_names) if mesh is not None else "replicated", []).append(p)
    norms = []
    for parameters in groups.values():
        norm = torch.nn.utils.get_total_norm([p.grad for p in parameters])
        norms.append((norm.full_tensor() if hasattr(norm, "full_tensor") else norm).float())
    norm = torch.linalg.vector_norm(torch.stack(norms))
    if not torch.isfinite(norm):
        raise FloatingPointError("Non-finite gradient norm")
    for parameters in groups.values():
        torch.nn.utils.clip_grads_with_norm_(parameters, 1.0, norm)
    return norm
