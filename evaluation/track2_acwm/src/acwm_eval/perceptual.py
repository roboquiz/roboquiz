#!/usr/bin/env python3
"""Run pinned WorldArena Image Quality and Motion Smoothness on one shard."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import random
import subprocess
import sys
import types
from pathlib import Path
from typing import Any


EXPECTED_WORLD_ARENA_COMMIT = "2da2ae253b8637ba9de3afc7bea4e087f778ee4d"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--worldarena-repo", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--group", default="heldout73")
    parser.add_argument(
        "--metrics",
        nargs="+",
        choices=["image_quality", "motion_smoothness"],
        default=["image_quality", "motion_smoothness"],
    )
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2027)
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


def git_head(repo: Path) -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def import_official_module(video_quality_root: Path, module_name: str) -> Any:
    # Load a submodule without executing WorldArena/__init__.py, which eagerly imports
    # unrelated metrics and their model stacks. The selected upstream source remains unchanged.
    package_root = video_quality_root / "WorldArena"
    package = sys.modules.get("WorldArena")
    if package is None:
        package = types.ModuleType("WorldArena")
        package.__path__ = [str(package_root)]
        package.__package__ = "WorldArena"
        sys.modules["WorldArena"] = package
    return importlib.import_module(f"WorldArena.{module_name}")


def main() -> None:
    args = parse_args()
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("invalid shard index/count")
    inputs = load_json(args.inputs)
    if inputs.get("status") != "PASS":
        raise ValueError("metric inputs are not PASS")
    if args.group not in inputs["groups"]:
        raise ValueError(f"unknown group: {args.group}")
    head = git_head(args.worldarena_repo)
    if head != EXPECTED_WORLD_ARENA_COMMIT:
        raise ValueError(f"WorldArena commit mismatch: {head}")

    members = [entry for entry in inputs["episodes"] if args.group in selected_groups(entry)]
    members.sort(key=lambda entry: entry["sample_id"])
    if args.max_samples:
        if args.max_samples > len(members):
            raise ValueError("max-samples exceeds group size")
        rng = random.Random(args.seed)
        members = sorted(rng.sample(members, args.max_samples), key=lambda entry: entry["sample_id"])
    selected_ids = [entry["sample_id"] for entry in members]
    shard_members = members[args.shard_index :: args.num_shards]
    if not shard_members:
        raise ValueError("empty shard")

    video_quality_root = args.worldarena_repo / "video_quality"
    shard_root = args.output_dir / args.group / f"shard_{args.shard_index:02d}_of_{args.num_shards:02d}"
    summary_path = shard_root / "worldarena_summary.json"
    summary = [
        {
            "dimension": list(args.metrics),
            "video_list": [entry["metric_prediction_video"] for entry in shard_members],
            "prompt": "Stack the three bowls together.",
        }
    ]
    atomic_json(summary_path, summary)

    checkpoints = {
        "image_quality": args.model_root / "musiq" / "musiq_spaq_ckpt-358bb6af.pth",
        "motion_smoothness": args.model_root / "vfimamba" / "VFIMamba.pkl",
    }
    results: dict[str, Any] = {}
    for metric in args.metrics:
        checkpoint = checkpoints[metric]
        if not checkpoint.is_file():
            raise FileNotFoundError(f"missing {metric} checkpoint: {checkpoint}")
        if metric == "image_quality":
            module = import_official_module(video_quality_root, "imaging_quality")
            aggregate, per_video = module.compute_imaging_quality(
                str(summary_path), {"model_path": str(checkpoint)}
            )
        else:
            module = import_official_module(video_quality_root, "motion_smoothness_metrics")
            aggregate, per_video = module.compute_motion_smoothness(
                str(summary_path), {"model": str(checkpoint)}
            )
        results[metric] = {
            "aggregate": float(aggregate),
            "checkpoint": str(checkpoint.resolve()),
            "checkpoint_sha256": file_sha256(checkpoint),
            "per_video": per_video,
        }

    payload = {
        "schema_version": "benchmark2027_worldarena_perceptual_shard_v1",
        "status": "PASS",
        "inputs": str(args.inputs.resolve()),
        "upstream_repo": str(args.worldarena_repo.resolve()),
        "upstream_commit": head,
        "group": args.group,
        "selection": {
            "population_count": int(inputs["groups"][args.group]),
            "selected_count": len(members),
            "max_samples": args.max_samples,
            "seed": args.seed,
            "selected_sample_ids": selected_ids,
        },
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "shard_sample_ids": [entry["sample_id"] for entry in shard_members],
        "results": results,
    }
    atomic_json(shard_root / "results.json", payload)
    print(json.dumps({key: value["aggregate"] for key, value in results.items()}, indent=2))


if __name__ == "__main__":
    main()
