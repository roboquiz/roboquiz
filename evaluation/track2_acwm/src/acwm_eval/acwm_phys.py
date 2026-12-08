#!/usr/bin/env python3
"""Evaluate the four ACWM-Phys pixel metrics on aligned ACWM videos."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import subprocess
from collections import defaultdict
from pathlib import Path
from types import FunctionType
from typing import Any

import cv2
import numpy as np
import torch
from skimage.metrics import structural_similarity


EXPECTED_ACWM_PHYS_COMMIT = "9a5ce2babb18ba42c83b56dc5b70fef7e4ca4b0c"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--acwm-phys-repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--groups", nargs="+", default=["heldout73", "all100"])
    return parser.parse_args()


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(path)


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def git_head(repo: Path) -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def extract_official_compute_metrics(eval_path: Path) -> tuple[FunctionType, str]:
    source = eval_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(eval_path))
    target = next(
        (
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "compute_metrics"
        ),
        None,
    )
    if target is None:
        raise ValueError(f"compute_metrics not found in {eval_path}")
    function_source = ast.get_source_segment(source, target)
    if function_source is None:
        raise ValueError(f"cannot extract compute_metrics source from {eval_path}")
    module = ast.Module(body=[target], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace: dict[str, Any] = {
        "torch": torch,
        "np": np,
        "structural_similarity": structural_similarity,
    }
    exec(compile(module, str(eval_path), "exec"), namespace)
    return namespace["compute_metrics"], function_source


def read_video(path: Path, expected_frames: int, width: int, height: int) -> torch.Tensor:
    capture = cv2.VideoCapture(str(path))
    frames: list[np.ndarray] = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if frame.shape[:2] != (height, width):
            raise ValueError(f"unexpected resolution {frame.shape[:2]} in {path}")
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    capture.release()
    if len(frames) != expected_frames:
        raise ValueError(f"expected {expected_frames} frames, got {len(frames)}: {path}")
    array = np.stack(frames).astype(np.float32) / 255.0
    return torch.from_numpy(array).unsqueeze(0)


def selected_groups(entry: dict[str, Any]) -> set[str]:
    groups = {"all100"}
    membership = entry["training_membership"]
    if entry["heldout73"]:
        groups.add("heldout73")
    groups.add(
        {
            "train": "train_overlap24",
            "val": "val_overlap3",
            "test": "test3",
            "manifest_unseen": "manifest_unseen70",
        }[membership]
    )
    return groups


def motion_weighted_sums(pred: torch.Tensor, gt: torch.Tensor) -> tuple[float, float]:
    min_len = min(pred.shape[1], gt.shape[1])
    pred = pred[:, :min_len]
    gt = gt[:, :min_len]
    motion_diff = torch.abs(gt - gt[:, :1])
    motion_mask = motion_diff.max(dim=4, keepdim=True)[0].max(dim=1, keepdim=True)[0]
    weight = (0.01 + motion_mask).expand_as(gt)
    numerator = float((weight * (pred - gt) ** 2).sum().item())
    denominator = float(weight.sum().item())
    return numerator, denominator


def main() -> None:
    args = parse_args()
    inputs = load_json(args.inputs)
    if inputs.get("status") != "PASS":
        raise ValueError("metric inputs are not PASS")
    head = git_head(args.acwm_phys_repo)
    if head != EXPECTED_ACWM_PHYS_COMMIT:
        raise ValueError(f"ACWM-Phys commit mismatch: {head}")
    official, official_source = extract_official_compute_metrics(args.acwm_phys_repo / "eval.py")

    protocol = inputs["video_protocol"]
    requested_groups = set(args.groups)
    unknown = requested_groups - set(inputs["groups"])
    if unknown:
        raise ValueError(f"unknown groups: {sorted(unknown)}")

    per_episode: list[dict[str, Any]] = []
    accumulators: dict[str, dict[str, float]] = defaultdict(
        lambda: {
            "count": 0.0,
            "mse_sum": 0.0,
            "ssim_sum": 0.0,
            "masked_numerator": 0.0,
            "masked_denominator": 0.0,
        }
    )
    for index, entry in enumerate(inputs["episodes"], start=1):
        groups = selected_groups(entry) & requested_groups
        if not groups:
            continue
        gt = read_video(
            Path(entry["metric_gt_video"]),
            protocol["valid_frame_count"],
            protocol["width"],
            protocol["height"],
        )
        pred = read_video(
            Path(entry["metric_prediction_video"]),
            protocol["valid_frame_count"],
            protocol["width"],
            protocol["height"],
        )
        metrics = official(pred, gt)
        masked_numerator, masked_denominator = motion_weighted_sums(pred, gt)
        record = {
            "episode": entry["episode"],
            "sample_id": entry["sample_id"],
            "training_membership": entry["training_membership"],
            "groups": sorted(groups),
            "mse": float(metrics["mse"]),
            "masked_mse": float(metrics["masked_mse"]),
            "psnr": float(metrics["psnr"]),
            "ssim": float(metrics["ssim"]),
        }
        per_episode.append(record)
        for group in groups:
            acc = accumulators[group]
            acc["count"] += 1
            acc["mse_sum"] += record["mse"]
            acc["ssim_sum"] += record["ssim"]
            acc["masked_numerator"] += masked_numerator
            acc["masked_denominator"] += masked_denominator
        if index % 10 == 0:
            print(f"processed {index}/{len(inputs['episodes'])}", flush=True)

    aggregates: dict[str, Any] = {}
    for group in sorted(requested_groups):
        acc = accumulators[group]
        count = int(acc["count"])
        expected = int(inputs["groups"][group])
        if count != expected:
            raise ValueError(f"{group} count mismatch: {count} != {expected}")
        mse = acc["mse_sum"] / count
        aggregates[group] = {
            "sample_count": count,
            "mse": mse,
            "masked_mse": acc["masked_numerator"] / (acc["masked_denominator"] + 1e-8),
            "psnr": 10 * math.log10(1.0 / (mse + 1e-8)),
            "ssim": acc["ssim_sum"] / count,
        }

    payload = {
        "schema_version": "benchmark2027_acwm_phys_metrics_v1",
        "status": "PASS",
        "inputs": str(args.inputs.resolve()),
        "upstream_repo": str(args.acwm_phys_repo.resolve()),
        "upstream_commit": head,
        "official_compute_metrics_sha256": sha256_bytes(official_source.encode("utf-8")),
        "official_compute_metrics_source": official_source,
        "aggregation_note": (
            "All episodes have equal T/H/W/C. Group MSE and SSIM are arithmetic means; "
            "PSNR is derived from group MSE exactly as upstream; masked MSE accumulates "
            "the upstream numerator and denominator before division."
        ),
        "video_protocol": protocol,
        "aggregates": aggregates,
        "per_episode": per_episode,
    }
    atomic_json(args.output, payload)
    print(json.dumps(aggregates, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
