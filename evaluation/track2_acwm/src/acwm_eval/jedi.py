#!/usr/bin/env python3
"""Run pinned WorldArena JEDi and report configured distribution similarities."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import random
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from videojedi import JEDiMetric
from videojedi.mmd_polynomial import mmd_poly


EXPECTED_WORLD_ARENA_COMMIT = "2da2ae253b8637ba9de3afc7bea4e087f778ee4d"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--worldarena-repo", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--group", default="all100")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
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


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_head(repo: Path) -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()


def load_upstream_batch(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("worldarena_jedi_batch_pinned", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def symlink_exact(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink():
        if destination.resolve() != source.resolve():
            raise ValueError(f"stale symlink: {destination}")
        return
    if destination.exists():
        raise ValueError(f"expected symlink, found existing object: {destination}")
    os.symlink(source.resolve(), destination)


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


def main() -> None:
    args = parse_args()
    inputs = load_json(args.inputs)
    if inputs.get("status") != "PASS":
        raise ValueError("metric inputs are not PASS")
    head = git_head(args.worldarena_repo)
    if head != EXPECTED_WORLD_ARENA_COMMIT:
        raise ValueError(f"WorldArena commit mismatch: {head}")
    for filename in ("vith16.pth.tar", "ssv2-probe.pth.tar"):
        if not (args.model_dir / filename).is_file():
            raise FileNotFoundError(args.model_dir / filename)

    if args.group not in inputs["groups"]:
        raise ValueError(f"unknown group: {args.group}")
    entries = sorted(
        (entry for entry in inputs["episodes"] if args.group in selected_groups(entry)),
        key=lambda entry: entry["sample_id"],
    )
    if args.max_samples:
        rng = random.Random(args.seed)
        entries = sorted(rng.sample(entries, args.max_samples), key=lambda entry: entry["sample_id"])
    real_dir = args.output_dir / "pairs" / "real"
    gen_dir = args.output_dir / "pairs" / "generated"
    for entry in entries:
        filename = f"{entry['sample_id']}.mp4"
        symlink_exact(Path(entry["metric_gt_video"]), real_dir / filename)
        symlink_exact(Path(entry["metric_prediction_video"]), gen_dir / filename)

    batch_source = args.worldarena_repo / "video_quality" / "JEDi" / "batch.py"
    config_path = args.worldarena_repo / "video_quality" / "JEDi" / "configs" / "vith16_ssv2_16x2x3.yaml"
    batch = load_upstream_batch(batch_source)
    names, real_paths, gen_paths = batch.intersect_pairs(real_dir, gen_dir)
    expected_names = [entry["sample_id"] for entry in entries]
    if names != expected_names:
        raise ValueError("JEDi pair intersection does not match selected samples")

    real_ds = batch.PairedVideoFolderDataset(names, real_paths, num_frames=16, size=224)
    gen_ds = batch.PairedVideoFolderDataset(names, gen_paths, num_frames=16, size=224)
    loader_kwargs = {
        "batch_size": args.batch_size,
        "shuffle": False,
        "num_workers": args.num_workers,
        "pin_memory": True,
        "collate_fn": batch.collate_videos,
    }
    real_loader = DataLoader(real_ds, **loader_kwargs)
    gen_loader = DataLoader(gen_ds, **loader_kwargs)
    features_dir = args.output_dir / "features"
    features_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    jedi = JEDiMetric(
        feature_path=str(features_dir),
        model_dir=str(args.model_dir),
        config_path=str(config_path),
    )
    real_features, gen_features = jedi.load_features(
        real_loader, gen_loader, num_samples=len(names)
    )
    if real_features.shape[0] != len(names) or gen_features.shape[0] != len(names):
        raise ValueError("JEDi feature count mismatch")

    membership = {entry["sample_id"]: entry["heldout73"] for entry in entries}
    group_indices = {
        f"pilot{args.max_samples}" if args.max_samples else args.group: list(range(len(names)))
    }
    if args.max_samples == 0 and args.group == "all100":
        group_indices["heldout73"] = [index for index, name in enumerate(names) if membership[name]]
    aggregates: dict[str, Any] = {}
    for group, indices in group_indices.items():
        distance = float(mmd_poly(real_features[indices], gen_features[indices], degree=2, coef0=0) * 100)
        similarity = math.exp(-0.4 * distance)
        aggregates[group] = {
            "sample_count": len(indices),
            "jedi_distance": distance,
            "jepa_similarity": similarity,
        }

    payload = {
        "schema_version": "benchmark2027_worldarena_jedi_v1",
        "status": "PASS",
        "inputs": str(args.inputs.resolve()),
        "upstream_repo": str(args.worldarena_repo.resolve()),
        "upstream_commit": head,
        "official_batch_source": str(batch_source.resolve()),
        "official_batch_source_sha256": sha256(batch_source),
        "official_config": str(config_path.resolve()),
        "official_config_sha256": sha256(config_path),
        "plumbing_note": (
            "Pinned batch.py parses --model_dir/--config_path but constructs JEDiMetric() "
            "without them. This adapter uses the same pinned dataset, sampling, JEDiMetric, "
            "MMD polynomial, and exp(-0.4*d) formula while passing those two explicit paths."
        ),
        "model_dir": str(args.model_dir.resolve()),
        "model_sha256": {
            filename: sha256(args.model_dir / filename)
            for filename in ("vith16.pth.tar", "ssv2-probe.pth.tar")
        },
        "seed": args.seed,
        "group": args.group,
        "max_samples": args.max_samples,
        "selected_sample_ids": names,
        "aggregates": aggregates,
        "features": {
            "real": str((features_dir / "train.npy").resolve()),
            "generated": str((features_dir / "test.npy").resolve()),
        },
    }
    atomic_json(args.output_dir / "results.json", payload)
    print(json.dumps(aggregates, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
