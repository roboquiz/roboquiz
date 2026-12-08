#!/usr/bin/env python3
"""Aggregate pinned WorldArena trajectory accuracy for prepared ACWM groups."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import subprocess
from pathlib import Path
from typing import Any


EXPECTED_WORLD_ARENA_COMMIT = "2da2ae253b8637ba9de3afc7bea4e087f778ee4d"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--trajectory-data-root", type=Path, required=True)
    parser.add_argument("--worldarena-repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--groups", nargs="+", default=["heldout73", "all100"])
    parser.add_argument("--selection-status", type=Path)
    parser.add_argument("--selection-label", default="pilot")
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


def selected_groups(entry: dict[str, Any]) -> set[str]:
    groups = {"all100"}
    membership = entry["training_membership"]
    if entry["heldout73"]:
        groups.add("heldout73")
    groups.add(
        {"train": "train_overlap24", "val": "val_overlap3", "test": "test3", "manifest_unseen": "manifest_unseen70"}[membership]
    )
    return groups


def load_official(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("worldarena_trajectory_accuracy_pinned", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    args = parse_args()
    inputs = load_json(args.inputs)
    head = git_head(args.worldarena_repo)
    if head != EXPECTED_WORLD_ARENA_COMMIT:
        raise ValueError(f"WorldArena commit mismatch: {head}")
    source = args.worldarena_repo / "video_quality" / "WorldArena" / "trajectory_accuracy.py"
    official = load_official(source)
    selection_ids: set[str] | None = None
    if args.selection_status:
        selection = load_json(args.selection_status)
        if selection.get("status") != "PASS":
            raise ValueError("trajectory selection status is not PASS")
        selection_ids = set(selection["sample_ids"])
        requested = {args.selection_label}
    else:
        requested = set(args.groups)
    sums = {group: 0.0 for group in requested}
    counts = {group: 0 for group in requested}
    per_episode: list[dict[str, Any]] = []
    for entry in inputs["episodes"]:
        if selection_ids is not None:
            if entry["sample_id"] not in selection_ids:
                continue
            groups = {args.selection_label}
        else:
            groups = selected_groups(entry) & requested
        if not groups:
            continue
        sample_id = entry["sample_id"]
        gt = args.trajectory_data_root / "gt_dataset" / "stack_bowls" / sample_id / "traj" / "traj.npy"
        pred = args.trajectory_data_root / "generated_dataset" / "stack_bowls" / sample_id / "1" / "traj" / "traj.npy"
        if not gt.is_file() or not pred.is_file():
            raise FileNotFoundError(f"missing trajectory pair for {sample_id}: {gt}, {pred}")
        result = official.eval_traj(str(pred), str(gt))
        score = float(result["ndtw"])
        if not math.isfinite(score):
            raise ValueError(f"non-finite trajectory score for {sample_id}: {score}")
        per_episode.append(
            {
                "episode": entry["episode"],
                "sample_id": sample_id,
                "training_membership": entry["training_membership"],
                "groups": sorted(groups),
                "trajectory_accuracy_ndtw": score,
                "gt_trajectory": str(gt.resolve()),
                "prediction_trajectory": str(pred.resolve()),
            }
        )
        for group in groups:
            sums[group] += score
            counts[group] += 1
    aggregates = {}
    for group in sorted(requested):
        expected = len(selection_ids) if selection_ids is not None else int(inputs["groups"][group])
        if counts[group] != expected:
            raise ValueError(f"{group} count mismatch: {counts[group]} != {expected}")
        aggregates[group] = {"sample_count": counts[group], "trajectory_accuracy_ndtw": sums[group] / counts[group]}
    payload = {
        "schema_version": "benchmark2027_worldarena_trajectory_metrics_v1",
        "status": "PASS",
        "inputs": str(args.inputs.resolve()),
        "trajectory_data_root": str(args.trajectory_data_root.resolve()),
        "upstream_repo": str(args.worldarena_repo.resolve()),
        "upstream_commit": head,
        "official_source": str(source.resolve()),
        "official_source_sha256": sha256(source),
        "aggregates": aggregates,
        "per_episode": per_episode,
    }
    atomic_json(args.output, payload)
    print(json.dumps(aggregates, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
