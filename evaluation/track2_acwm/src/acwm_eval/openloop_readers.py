"""Frozen lossless readers for ACWM A3/A4/A6.

No network downloads, missing-key fallbacks, synthetic frames, or metric
aggregation here. A caller must hold the experiment claim before inference.
CPU construction can qualify checkpoint structure without generating results.
"""
from __future__ import annotations

import os

import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

from packaging.version import Version

import numpy as np
import torch
import torchvision.transforms.functional as TF


WORLD_ARENA_COMMIT = "2da2ae253b8637ba9de3afc7bea4e087f778ee4d"


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def checked_runtime(assets):
    expected = assets["runtime"]
    for package in ("torch", "torchvision"):
        if importlib.metadata.version(package) != expected[package]:
            raise ValueError(f"reader runtime version changed: {package}")
    cache = Path(expected["pycache_prefix"]).resolve()
    allowed_prefix = (os.environ.get("ROBOQUIZ_PYCACHE_PREFIX") or os.environ.get("ROBOEXAM_PYCACHE_PREFIX", ""))
    if allowed_prefix and not str(cache).startswith(allowed_prefix):
        raise ValueError("external governed runtime bytecode cache required")
    sys.pycache_prefix = str(cache)


def checked_asset(manifest, name):
    """Verify the declared local bytes, never substitute another weight."""
    spec = manifest["assets"][name]
    path = Path(manifest["cache_root"]) / spec["path"]
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.stat().st_size != spec["bytes"] or file_sha256(path) != spec["sha256"]:
        raise ValueError(f"asset identity mismatch: {name}")
    return path


def checked_worldarena(root):
    root = Path(root).resolve()
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()
    if git("rev-parse", "HEAD") != WORLD_ARENA_COMMIT:
        raise ValueError("WorldArena version changed")
    if git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("WorldArena tracked sources are dirty")
    base = root / "video_quality"
    if str(base) not in sys.path:
        sys.path.insert(0, str(base))
    third_party = base / "WorldArena" / "third_party"
    if str(third_party) not in sys.path:
        sys.path.insert(0, str(third_party))
    return third_party


def rgb_uint8(video, *, min_frames=2):
    video = np.asarray(video)
    if video.dtype != np.uint8 or video.ndim != 4 or video.shape[-1] != 3:
        raise ValueError("lossless THWC uint8 RGB required")
    if len(video) < min_frames or min(video.shape[1:3]) < 16:
        raise ValueError("insufficient valid frames or image extent")
    return video


def jepa_future_indices(frame_count, max_frames=16):
    """Unique uniform future indices; 12 genuine frames stay 12, never padded.

    The frozen 16-frame encoder interpolates its temporal positional embedding
    for a 12-frame input through the upstream implementation. Native horizons
    have 12/24/36 future frames; only the latter two are subsampled to 16.
    """
    if max_frames != 16:
        raise ValueError("this reader version freezes max_frames=16")
    count = min(frame_count - 1, max_frames)
    if count < 2 or count % 2:
        raise ValueError("an even number of genuine future frames is required")
    indices = np.rint(np.linspace(1, frame_count - 1, count)).astype(np.int64)
    if len(np.unique(indices)) != count:
        raise ValueError("duplicated JEPA temporal samples")
    return indices


def _remove_prefixes(state, prefixes):
    clean = {}
    for key, value in state.items():
        for prefix in prefixes:
            if key.startswith(prefix):
                key = key[len(prefix):]
        if key in clean:
            raise ValueError(f"checkpoint key collision: {key}")
        clean[key] = value
    return clean


def _require_loaded(model):
    if any(t.is_meta for t in model.state_dict().values()):
        raise ValueError("checkpoint did not materialize all tensors")
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


class JepaReader:
    """Pinned ViT-H/16 + SSV2 attentive pooler, L2-normalized episode feature."""
    def __init__(self, assets, *, device="cuda:0"):
        checked_runtime(assets)
        source = assets["sources"]["vjepa"]
        for name, digest in source["files"].items():
            if file_sha256(Path(source["root"]) / name) != digest:
                raise ValueError(f"V-JEPA source identity mismatch: {name}")
        if Path(importlib.util.find_spec("vjepa").origin).parent.resolve() != Path(source["root"]).resolve():
            raise ValueError("V-JEPA import source changed")
        if importlib.metadata.version("vjepa") != "0.1.2":
            raise ValueError("vjepa==0.1.2 required")
        encoder_path = checked_asset(assets, "jedi_encoder")
        probe_path = checked_asset(assets, "jedi_probe")
        from vjepa.models import vit_huge
        from vjepa.models.attentive_pooler import AttentiveClassifier
        self.device = torch.device(device)
        with torch.device("meta"):
            encoder = vit_huge(img_size=224, patch_size=16, num_frames=16,
                tubelet_size=2, uniform_power=True, use_sdpa=True,
                use_SiLU=False, tight_SiLU=False)
            classifier = AttentiveClassifier(embed_dim=1280, num_heads=16,
                depth=1, num_classes=174)
        checkpoint = torch.load(encoder_path, map_location="cpu",
            weights_only=False, mmap=True)
        encoder.load_state_dict(_remove_prefixes(checkpoint["target_encoder"],
            ("module.", "backbone.")), strict=True, assign=True)
        del checkpoint
        checkpoint = torch.load(probe_path, map_location="cpu",
            weights_only=False, mmap=True)
        classifier.load_state_dict(_remove_prefixes(checkpoint["classifier"],
            ("module.",)), strict=True, assign=True)
        del checkpoint
        self.encoder = _require_loaded(encoder).to(self.device)
        self.classifier = _require_loaded(classifier).to(self.device)

    @torch.inference_mode()
    def extract(self, video):
        video = rgb_uint8(video, min_frames=3)
        indices = jepa_future_indices(len(video))
        x = torch.from_numpy(video[indices].copy()).permute(0, 3, 1, 2).float() / 255
        x = TF.resize(x, [224, 224], antialias=True)
        x = TF.normalize(x, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        tokens = self.encoder(x.permute(1, 0, 2, 3)[None].to(self.device))
        raw = self.classifier.pooler(tokens).squeeze(1)[0].float()
        norm = torch.linalg.vector_norm(raw)
        if not torch.isfinite(raw).all() or not torch.isfinite(norm) or norm <= 0:
            raise ValueError("invalid JEPA feature")
        return {"feature": (raw / norm).cpu().numpy(), "raw_feature": raw.cpu().numpy(),
                "raw_norm": float(norm),
                "source_coarse_indices": indices.tolist(),
                "normalization": "L2", "feature_version": "vjepa012-ssv2pooler-future12or16-l2-v1"}


class VFIReader:
    """Exact VFIMamba architecture and strict weights, all future triples."""
    def __init__(self, assets, worldarena_root, *, device="cuda:0"):
        checked_runtime(assets)
        if Version(importlib.metadata.version("mamba-ssm")) != Version(assets["runtime"]["mamba_ssm"]):
            raise ValueError("Mamba runtime version changed")
        source = assets["sources"]["mamba"]
        for name, digest in source["files"].items():
            if file_sha256(Path(source["root"]) / name) != digest:
                raise ValueError(f"Mamba source/binary identity mismatch: {name}")
        checkpoint_path = checked_asset(assets, "vfimamba")
        third_party = checked_worldarena(worldarena_root)
        vfi_root = third_party / "VFIMamba"
        existing = sys.modules.get("model")
        if existing is not None and not str(getattr(existing, "__file__", "")).startswith(str(vfi_root)):
            raise RuntimeError("VFIMamba top-level model import collision; use a fresh worker")
        if str(vfi_root) not in sys.path:
            sys.path.insert(0, str(vfi_root))
        from VFIMamba import config as cfg
        from VFIMamba.Trainer_finetune import Model, convert
        from VFIMamba.benchmark.utils.padder import InputPadder
        backbone, estimator = cfg.MODEL_CONFIG["MODEL_TYPE"]
        backbone_args, estimator_args = cfg.init_model_config(F=32, depth=[2, 2, 2, 3, 3])
        # The upstream constructor unconditionally moves to CUDA. Construct its
        # exact net directly so CPU load qualification is possible as well.
        net = estimator(backbone(**backbone_args), **estimator_args)
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        net.load_state_dict(convert(state), strict=True)
        self.device = torch.device(device)
        self.model = Model.__new__(Model)
        self.model.net = _require_loaded(net).to(self.device)
        self.padder_type = InputPadder

    @torch.inference_mode()
    def reconstruct(self, video):
        video = rgb_uint8(video, min_frames=4)
        results = []
        for first, last in zip(video[1:-2], video[3:]):
            def tensor(frame):
                return torch.from_numpy(frame.copy()).permute(2, 0, 1)[None].to(
                    self.device, dtype=torch.float32) / 255
            a, b = tensor(first), tensor(last)
            padder = self.padder_type(a.shape, divisor=32)
            a, b = padder.pad(a, b)
            middle = self.model.inference(a, b, True, TTA=True, fast_TTA=True, scale=0.0)
            middle = padder.unpad(middle)[0].permute(1, 2, 0)
            if not torch.isfinite(middle).all() or middle.min() < 0 or middle.max() > 1:
                raise ValueError("invalid VFI reconstruction")
            results.append((middle.cpu().numpy() * 255).astype(np.uint8))
        return np.stack(results)


class DinoReader:
    """Original DINO ViT-B/16; full image, shorter side 224, no crop."""
    def __init__(self, assets, *, device="cuda:0"):
        checked_runtime(assets)
        checkpoint_path = checked_asset(assets, "dino")
        source = assets["sources"]["dino"]
        root = Path(source["root"])
        for name, digest in source["files"].items():
            if file_sha256(root / name) != digest:
                raise ValueError(f"DINO source identity mismatch: {name}")
        previous = sys.modules.get("utils")
        try:
            for name in ("utils", "vision_transformer"):
                spec = importlib.util.spec_from_file_location(
                    name if name == "utils" else "acwm_frozen_dino_vit", root / (name + ".py"))
                module = importlib.util.module_from_spec(spec)
                if name == "utils":
                    sys.modules[name] = module
                spec.loader.exec_module(module)
            model = module.vit_base(patch_size=16, num_classes=0)
        finally:
            if previous is None:
                sys.modules.pop("utils", None)
            else:
                sys.modules["utils"] = previous
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
        model.load_state_dict(state, strict=True, assign=True)
        self.device = torch.device(device)
        self.model = _require_loaded(model).to(self.device)

    @torch.inference_mode()
    def extract(self, video):
        video = rgb_uint8(video)
        features = []
        for frame in video:
            x = torch.from_numpy(frame.copy()).permute(2, 0, 1)[None]
            # Match the frozen full-frame WorldArena tensor transform exactly.
            x = TF.resize(x, 224, antialias=False).float() / 255
            x = TF.normalize(x, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            feature = self.model(x.to(self.device))[0].float()
            if not torch.isfinite(feature).all() or torch.linalg.vector_norm(feature) <= 0:
                raise ValueError("invalid DINO feature")
            features.append(feature.cpu().numpy())
        return np.stack(features)


class DynamicRaftReader:
    """WorldArena RAFT-Things motion reader; not the B2 DPFlow reader."""
    def __init__(self, assets, worldarena_root, *, device="cuda:0"):
        checked_runtime(assets)
        checkpoint_path = checked_asset(assets, "raft_things")
        checked_worldarena(worldarena_root)
        from easydict import EasyDict
        from RAFT.core.raft import RAFT
        from RAFT.core.utils_core.utils import InputPadder
        model = RAFT(EasyDict(small=False, mixed_precision=False, alternate_corr=False))
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(_remove_prefixes(state, ("module.",)), strict=True)
        self.device = torch.device(device)
        self.model = _require_loaded(model).to(self.device)
        self.padder_type = InputPadder

    @torch.inference_mode()
    def measure(self, video, *, fps):
        video = rgb_uint8(video, min_frames=3)
        if fps <= 0 or not np.isfinite(fps):
            raise ValueError("finite positive fps required")
        indices = np.arange(1, len(video), max(1, round(fps / 8)))
        if len(indices) < 2:
            raise ValueError("insufficient future frames for dynamic degree")
        scores, raw_motion = [], []
        threshold = 6 * min(video.shape[1:3]) / 256
        for i, j in zip(indices[:-1], indices[1:]):
            def tensor(frame):
                return torch.from_numpy(frame.copy()).permute(2, 0, 1)[None].to(
                    self.device, dtype=torch.float32)
            a, b = tensor(video[i]), tensor(video[j])
            padder = self.padder_type(a.shape)
            a, b = padder.pad(a, b)
            _, flow = self.model(a, b, iters=20, test_mode=True)
            flow = padder.unpad(flow)
            magnitude = torch.linalg.vector_norm(flow[0], dim=0).flatten()
            if not torch.isfinite(magnitude).all():
                raise ValueError("nonfinite RAFT flow")
            top_count = max(1, int(len(magnitude) * 0.05))
            motion = float(magnitude.topk(top_count).values.mean())
            raw_motion.append(motion)
            scores.append(float(1 / (1 + np.exp(-5 * (motion / threshold - 1)))))
        return {"dynamic_degree": float(np.mean(scores)), "raw_top5pct_motion": raw_motion,
                "soft_scores": scores, "threshold": threshold,
                "source_coarse_indices": indices.tolist(),
                "reader_version": "worldarena-raft-things-future-only-v1"}
