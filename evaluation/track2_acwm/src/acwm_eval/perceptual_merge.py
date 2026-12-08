#!/usr/bin/env python3
"""Merge independent WorldArena perceptual metric shards."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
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


def main() -> None:
    args = parse_args()
    paths = sorted(args.shard_root.glob("shard_*_of_*/results.json"))
    if not paths:
        raise FileNotFoundError(f"no shard results below {args.shard_root}")
    shards = [load_json(path) for path in paths]
    if any(shard.get("status") != "PASS" for shard in shards):
        raise ValueError("not all shards are PASS")
    first = shards[0]
    expected_num_shards = int(first["num_shards"])
    if len(shards) != expected_num_shards:
        raise ValueError(f"expected {expected_num_shards} shards, found {len(shards)}")
    if {int(shard["shard_index"]) for shard in shards} != set(range(expected_num_shards)):
        raise ValueError("shard indices are incomplete")
    invariants = ["inputs", "upstream_commit", "group", "selection", "num_shards"]
    for shard in shards[1:]:
        for key in invariants:
            if shard[key] != first[key]:
                raise ValueError(f"shard invariant mismatch: {key}")

    selected = first["selection"]["selected_sample_ids"]
    observed_ids = [sample_id for shard in shards for sample_id in shard["shard_sample_ids"]]
    if sorted(observed_ids) != sorted(selected) or len(observed_ids) != len(set(observed_ids)):
        raise ValueError("shard sample coverage mismatch")

    metrics = sorted(first["results"])
    merged: dict[str, Any] = {}
    for metric in metrics:
        per_video = [item for shard in shards for item in shard["results"][metric]["per_video"]]
        if len(per_video) != len(selected):
            raise ValueError(f"{metric} result count mismatch")
        aggregate = sum(float(item["video_results"]) for item in per_video) / len(per_video)
        merged[metric] = {
            "aggregate": aggregate,
            "checkpoint": first["results"][metric]["checkpoint"],
            "checkpoint_sha256": first["results"][metric]["checkpoint_sha256"],
            "per_video": sorted(per_video, key=lambda item: item["video_path"]),
        }

    payload = {
        "schema_version": "benchmark2027_worldarena_perceptual_merged_v1",
        "status": "PASS",
        "inputs": first["inputs"],
        "upstream_commit": first["upstream_commit"],
        "group": first["group"],
        "selection": first["selection"],
        "num_shards": expected_num_shards,
        "shard_results": [str(path.resolve()) for path in paths],
        "results": merged,
    }
    atomic_json(args.output, payload)
    print(json.dumps({key: value["aggregate"] for key, value in merged.items()}, indent=2))


if __name__ == "__main__":
    main()
