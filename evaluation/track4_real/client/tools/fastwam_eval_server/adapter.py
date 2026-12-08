"""Native RoboMIND real3 FastWAM / AHA-WAM first-chunk inference; no robot IO.

Only the reviewed training reader defines state, image, prompt and action
conversions. AHA support here is a fresh-episode first-chunk audit, not an
implementation of its online history policy.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from tools.pi05_eval_server.adapter import (
    LOWER, UPPER, WIRE_INDICES, WIRE_NAMES, _decode_rgb, state14_to_canonical16,
)

PREFIX = "A video recorded from a robot's point of view executing the following instruction: Agilex dual-arm robot. "
CAMERAS = ("head_camera", "left_wrist_camera", "right_wrist_camera")


def load_statistics(path):
    values = json.loads(Path(path).read_text())
    result = {}
    for key in ("state_mean", "state_std", "action_mean", "action_std"):
        array = np.asarray(values[key], dtype=np.float32)
        if array.shape != (16,) or not np.isfinite(array).all():
            raise ValueError("Expected finite canonical16 statistics: " + key)
        if key.endswith("std") and np.any(array <= 0):
            raise ValueError("Nonpositive training standard deviation: " + key)
        result[key] = array
    return result


def prepare_observation(payload, statistics):
    import torch
    from torchvision.transforms import functional as TF

    prompt = payload.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Exact nonempty evaluation prompt is required")
    model_prompt = prompt if prompt.startswith(PREFIX) else PREFIX + prompt
    state = state14_to_canonical16(payload["state"])
    normalized = np.clip((state - statistics["state_mean"]) / statistics["state_std"], -5, 5)
    images = [torch.from_numpy(_decode_rgb(payload["images"][name], name)).permute(2, 0, 1)
              for name in CAMERAS]
    # Match reader's uint8 tensor resize, including antialias and rounding.
    top = TF.resize(images[0], [256, 320], antialias=True)
    bottom = torch.cat([TF.resize(image, [128, 160], antialias=True) for image in images[1:]], dim=-1)
    mosaic = torch.cat([top, bottom], dim=-2).float().div(127.5).sub(1).unsqueeze(0)
    return mosaic, torch.from_numpy(normalized), model_prompt


def convert_actions(normalized, statistics):
    value = np.asarray(normalized, dtype=np.float32)
    if value.ndim != 2 or value.shape[1] != 16 or not len(value) or not np.isfinite(value).all():
        raise ValueError("Native action prediction must be finite [T,16]")
    canonical = value * statistics["action_std"] + statistics["action_mean"]
    raw = canonical[:, WIRE_INDICES]
    bounded = np.clip(raw, LOWER, UPPER)
    changed = np.argwhere(raw != bounded)
    diagnostics = {
        "reconstruction": "inverse_training_zscore_absolute_master_joint_and_gripper",
        "rawCanonicalActions": canonical.tolist(), "rawJoint14Actions": raw.tolist(),
        "discardedCanonicalSlots": [6, 14],
        "clipping": {"valueCount": len(changed), "maxAbsoluteChange": float(np.abs(raw - bounded).max()),
                     "entries": [{"step": int(t), "index": int(i), "name": WIRE_NAMES[i],
                                  "raw": float(raw[t, i]), "clipped": float(bounded[t, i])}
                                 for t, i in changed]},
    }
    return bounded.astype(np.float32), diagnostics


class FastWAMAdapter:
    def __init__(self, source, checkpoint, config, stats, pretrained_base, *,
                 fastwam_assets, kind="fastwam", device="cuda:0", num_inference_steps=10,
                 text_cache=None, seed=42):
        if kind not in ("fastwam", "ahawam"):
            raise ValueError("Unsupported native policy kind")
        self.kind, self.steps, self.seed = kind, int(num_inference_steps), int(seed)
        if self.steps < 1:
            raise ValueError("num_inference_steps must be positive")
        source = Path(source).resolve()
        checkpoint = Path(checkpoint).resolve()
        config = Path(config).resolve()
        assets = Path(fastwam_assets).resolve()
        for required in (checkpoint, config, Path(stats), assets / "vae_full_state.pt"):
            if not required.is_file():
                raise ValueError("Missing inference asset: " + str(required))
        os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = str(Path(pretrained_base).resolve())
        os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] = "true"
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        sys.path.insert(0, str(source / "src"))
        import torch
        from hydra.utils import instantiate
        from omegaconf import OmegaConf

        self.statistics = load_statistics(stats)
        cfg = OmegaConf.load(config)
        if (cfg.model.proprio_dim != 16 or cfg.model.action_dit_config.action_dim != 16
                or cfg.model.tokenizer_max_len != 128 or list(cfg.data.train.video_size) != [384, 320]):
            raise ValueError("Checkpoint config differs from reviewed canonical16 real3 contract")
        cfg.output_dir = str(config.parent)
        cfg.model.load_text_encoder = True  # Exact evaluation prompt may be absent from train cache.
        cfg.model.redirect_common_files = False
        cfg.model.action_dit_pretrained_path = str(assets / "ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt")
        # Both experts are wholly overwritten below with strict checkpoint loads.
        cfg.model.skip_dit_load_from_pretrain = True
        self.model = instantiate(cfg.model, model_dtype=torch.bfloat16, device=device)
        native = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        required_modules = ["mot", "proprio_encoder"]
        if kind == "ahawam":
            required_modules.extend(["action_obs_visual_proj", "chunk_obs_query_encoder"])
        for name in required_modules:
            if name not in native or getattr(self.model, name, None) is None:
                raise ValueError("Missing trained module: " + name)
            getattr(self.model, name).load_state_dict(native[name], strict=True)
        self.model.vae.load_state_dict(torch.load(assets / "vae_full_state.pt", map_location="cpu",
                                                weights_only=True, mmap=True), strict=True)
        checkpoint_step = native.get("step")
        del native
        self.model.eval()
        self.contexts = {}
        self.text_cache = Path(text_cache) if text_cache else config.parent / "text_embeds"
        self.metadata = {
            "model_name": kind, "checkpoint": str(checkpoint), "checkpoint_step": checkpoint_step,
            "representation": "joint", "action_dim": 14, "input_state_dim": 14,
            # Advertise the same bounds used by convert_actions so the Client
            # can construct its measured-state anchor for joint interpolation.
            "clipLower": LOWER.tolist(), "clipUpper": UPPER.tolist(),
            "clipSource": "installed Piper SDK 0.6.1 joint defaults; existing Piper gripper 0..0.08m contract",
            "model_action_dim": 16, "action_horizon": 32 if kind == "fastwam" else 16,
            "nativeFullHorizon": 32 if kind == "fastwam" else 64,
            "config": str(config), "statistics": str(Path(stats).resolve()),
            "normalization_sha256": hashlib.sha256(Path(stats).read_bytes()).hexdigest(),
            "num_inference_steps": self.steps, "seed": self.seed,
            "trainingSourceFrameDt": 1 / 30, "clientPlaybackWaypointDt": .1,
            "robotPromptPrefix": PREFIX, "imagePreprocessing": "RGB uint8 torchvision bilinear antialias head256x320+wrists128x160 mosaic384x320",
            "weightLoading": "all native trainable modules and packaged frozen VAE strict=True",
            "auditOnly": kind == "ahawam",
            "historyMode": "fresh_episode_first16_actions_only" if kind == "ahawam" else "stateless_first_frame",
        }
        self.last_prediction_metadata = {}

    def _context(self, prompt):
        import torch

        digest = hashlib.sha256(prompt.encode()).hexdigest()
        if digest not in self.contexts:
            cache = self.text_cache / (digest + ".t5_len128.wan22ti2v5b.pt")
            if cache.is_file():
                value = torch.load(cache, map_location="cpu", weights_only=True)
                context, mask = value["context"], value["mask"]
                origin = str(cache)
            else:
                with torch.inference_mode():
                    context, mask = self.model.encode_prompt(prompt)
                context, mask = context.cpu(), mask.cpu()
                origin = "native_T5_exact_prompt"
            if context.ndim == 2:
                context, mask = context.unsqueeze(0), mask.unsqueeze(0)
            if context.shape != (1, 128, 4096) or mask.shape != (1, 128):
                raise ValueError("Unexpected T5 context shape")
            # The real3 training reader zeros padded tokens then attends all128.
            context = context.clone()
            context[~mask.bool()] = 0
            self.contexts[digest] = (context, torch.ones_like(mask, dtype=torch.bool), origin)
        return self.contexts[digest]

    def predict(self, payload):
        import torch

        started = time.perf_counter()
        image, proprio, prompt = prepare_observation(payload, self.statistics)
        context, mask, origin = self._context(prompt)
        with torch.inference_mode():
            if self.kind == "fastwam":
                result = self.model.infer_action(prompt=None, input_image=image, action_horizon=32,
                                                proprio=proprio, context=context, context_mask=mask,
                                                seed=self.seed, num_inference_steps=self.steps)
                native = result["action"]
            else:
                # Native AHA starts with video prefill, then gets a CURRENT
                # observation for each16-step chunk. No invented future images.
                self.model.reset_history()
                self.model.infer_action(prompt=None, input_image=image, action_horizon=64,
                                        context=context, context_mask=mask, seed=self.seed,
                                        video_frame_index=0, phase="video")
                result = self.model.infer_action(chunk_obs_image=image, chunk_proprio=proprio.unsqueeze(0),
                                                num_inference_steps=self.steps, phase="action")
                native = result["action_chunk"]
        if native.ndim == 3 and native.shape[0] == 1:
            native = native[0]
        actions, details = convert_actions(native.detach().cpu().float().numpy(), self.statistics)
        self.last_prediction_metadata = {
            **details, "inputPrompt": payload["prompt"], "modelPrompt": prompt,
            "modelPromptSha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "textContextSource": origin, "inferenceSeconds": time.perf_counter() - started,
            "normalizationSha256": self.metadata["normalization_sha256"],
        }
        return actions

    def reset(self):
        self.last_prediction_metadata = {}
