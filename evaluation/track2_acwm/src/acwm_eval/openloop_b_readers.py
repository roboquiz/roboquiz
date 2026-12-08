"""B1 CoTracker3 and B2 DPFlow readers with explicit pixel/time contracts.

Construction verifies complete weights. Prediction requires a caller-owned
experiment claim. These readers do not create GT labels, adjudicate model
failures, interpolate missing tracks, or turn reader failures into scores.
"""
from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .openloop_readers import checked_asset, checked_runtime, rgb_uint8, _require_loaded


def checked_b_runtime(assets):
    checked_runtime(assets)
    for package, version in assets["b_runtime_versions"].items():
        if importlib.metadata.version(package) != version:
            raise ValueError(f"B reader runtime changed: {package}")


def checked_source(manifest, name, module):
    source = manifest["sources"][name]
    root = Path(source["root"]).resolve()
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()
    if git("rev-parse", "HEAD") != source["commit"]:
        raise ValueError(f"source revision changed: {name}")
    if git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError(f"tracked source dirty: {name}")
    sys.path.insert(0, str(root))
    spec = importlib.util.find_spec(module)
    if spec is None or not Path(spec.origin).resolve().is_relative_to(root):
        raise ValueError(f"wrong import source: {module}")
    return root


def prepare_dpflow_images(first, second, *, device, height=128, width=160):
    """Lossless RGB source -> frozen grid -> BGR [0,1] expected by PTLFlow.

    DPFlow.preprocess_images subsequently swaps BGR back to RGB and applies
    2*x-1. Passing RGB directly to PTLFlow would swap red and blue incorrectly.
    """
    if (height, width) != (128, 160):
        raise ValueError("B2 reader version freezes the 160x128 flow grid")
    frames = rgb_uint8(np.stack((first, second)))
    resized = np.stack([cv2.resize(f, (width, height), interpolation=cv2.INTER_AREA)
                        for f in frames])
    bgr = resized[..., ::-1].copy()
    return torch.from_numpy(bgr).permute(0, 3, 1, 2)[None].to(
        device=device, dtype=torch.float32) / 255


def cotracker_queries(points, *, source_hw, model_hw):
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) == 0:
        raise ValueError("N,2 initial same-semantic pixel anchors required")
    h, w = source_hw
    mh, mw = model_hw
    if min(h, w, mh, mw) < 2 or not np.isfinite(points).all():
        raise ValueError("invalid initial query geometry")
    if np.any(points < 0) or np.any(points[:, 0] > w - 1) or np.any(points[:, 1] > h - 1):
        raise ValueError("initial query outside the shared condition frame")
    queries = np.zeros((len(points), 3), dtype=np.float32)
    queries[:, 1:] = points * np.array([(mw - 1) / (w - 1), (mh - 1) / (h - 1)])
    return queries


def readable_tracks(raw_xy, visibility_probability, *, height, width, threshold=.9):
    """Reader validity only. False is pending, never reviewed model failure."""
    p = np.asarray(raw_xy, dtype=np.float32)
    v = np.asarray(visibility_probability, dtype=np.float32)
    if p.ndim != 3 or p.shape[-1] != 2 or v.shape != p.shape[:-1]:
        raise ValueError("expected T,N,2 coordinates and T,N raw visibility")
    if not 0 < threshold < 1:
        raise ValueError("visibility threshold must be strictly between zero and one")
    valid = np.isfinite(p).all(axis=-1) & np.isfinite(v) & (v > threshold) & (v <= 1)
    valid &= (p[..., 0] >= 0) & (p[..., 0] <= width - 1)
    valid &= (p[..., 1] >= 0) & (p[..., 1] <= height - 1)
    observed = p.copy()
    observed[~valid] = np.nan
    return observed, valid


class CoTrackerReader:
    def __init__(self, assets, *, device="cuda:0"):
        checked_b_runtime(assets)
        checkpoint = checked_asset(assets, "cotracker3")
        checked_source(assets, "cotracker3", "cotracker")
        # Upstream modules seed the CPU RNG on import; restore caller CPU RNG.
        with torch.random.fork_rng(devices=[]):
            from cotracker.models.core.cotracker.cotracker3_offline import CoTrackerThreeOffline
            model = CoTrackerThreeOffline(stride=4, corr_radius=3, window_len=60)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        self.device = torch.device(device)
        self.model = _require_loaded(model).to(self.device)
        self.model_hw = tuple(self.model.model_resolution)

    @torch.inference_mode()
    def track(self, video, initial_points):
        video = rgb_uint8(video)
        t, h, w, _ = video.shape
        queries = cotracker_queries(initial_points, source_hw=(h, w), model_hw=self.model_hw)
        from cotracker.models.core.model_utils import get_points_on_a_grid
        x = torch.from_numpy(video.copy()).permute(0, 3, 1, 2).to(
            device=self.device, dtype=torch.float32)
        x = F.interpolate(x, self.model_hw, mode="bilinear", align_corners=True)[None]
        q = torch.from_numpy(queries)[None].to(self.device)
        support_xy = get_points_on_a_grid(6, self.model_hw, device=self.device)
        support = torch.cat((torch.zeros_like(support_xy[..., :1]), support_xy), dim=-1)
        q_all = torch.cat((q, support), dim=1)
        tracks, visibility, confidence, _ = self.model(
            video=x, queries=q_all, iters=6, is_train=False)
        n = len(queries)
        xy = tracks[0, :, :n].float().cpu().numpy()
        vis = visibility[0, :, :n].float().cpu().numpy()
        conf = confidence[0, :, :n].float().cpu().numpy()
        if xy.shape != (t, n, 2) or vis.shape != (t, n) or conf.shape != (t, n):
            raise ValueError("CoTracker returned a different time/point population")
        xy *= np.array([(w - 1) / (self.model_hw[1] - 1),
                        (h - 1) / (self.model_hw[0] - 1)], dtype=np.float32)
        observed, valid = readable_tracks(xy, vis, height=h, width=w)
        return {"raw_xy": xy, "visibility_probability": vis, "confidence_probability": conf,
                "observed_xy": observed, "reader_valid": valid,
                "initial_queries": np.asarray(initial_points, dtype=np.float32).copy(),
                "source_coarse_indices": np.arange(t),
                "visibility_threshold": .9, "confidence_used_as_gate": False,
                "interpolated": np.zeros_like(valid), "query_predictions_overwritten": False,
                "reader_version": "cotracker3-scaled-offline-raw-v1"}


class DPFlowReader:
    def __init__(self, assets, *, device="cuda:0"):
        checked_b_runtime(assets)
        checkpoint = checked_asset(assets, "dpflow")
        checked_source(assets, "ptlflow", "ptlflow")
        from ptlflow.models.dpflow.dpflow import DPFlow
        model = DPFlow(pyramid_levels=None, iters_per_level=4, corr_mode="allpairs",
                       warm_start=False)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state["state_dict"], strict=True)
        self.device = torch.device(device)
        self.model = _require_loaded(model).to(self.device)

    @torch.inference_mode()
    def sequence(self, video, source_timestamps):
        video = rgb_uint8(video)
        timestamps = np.asarray(source_timestamps, dtype=np.float64)
        if timestamps.shape != (len(video),) or not np.isfinite(timestamps).all():
            raise ValueError("one real timestamp per valid video frame required")
        if not np.allclose(np.diff(timestamps), .24, rtol=0, atol=1e-8):
            raise ValueError("B2 native pair interval must remain 0.24 seconds")
        flows = []
        for first, second in zip(video[:-1], video[1:]):
            images = prepare_dpflow_images(first, second, device=self.device)
            # Call the fixed-mode upstream method: propagate OOM rather than
            # letting forward() silently switch correlation implementations.
            prediction = self.model.forward_flow({"images": images})
            flow = prediction["flows"]
            if tuple(flow.shape) != (1, 1, 2, 128, 160):
                raise ValueError("DPFlow output grid or pair count changed")
            flows.append(flow[0, 0].permute(1, 2, 0).float().cpu().numpy())
        array = np.stack(flows)
        return {"flow": array, "finite": np.isfinite(array).all(axis=-1),
                "pair_timestamps": np.stack((timestamps[:-1], timestamps[1:]), axis=-1),
                "grid_hw": [128, 160], "units": "grid_pixels_per_0.24_seconds",
                "reader_version": "dpflow041-things-rgb-explicit-160x128-v1",
                "warm_start": False, "corr_mode": "allpairs", "fp16": False}
