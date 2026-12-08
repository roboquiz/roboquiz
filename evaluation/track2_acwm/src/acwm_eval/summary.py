#!/usr/bin/env python3
"""Build the final eight-metric ACWM report for configured evaluation groups."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--acwm-phys", type=Path, required=True)
    parser.add_argument("--perceptual", type=Path, required=True)
    parser.add_argument("--jedi", type=Path, required=True)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--runtime-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--status-output", type=Path, required=True)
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


def selected_groups(entry: dict[str, Any]) -> set[str]:
    groups = {"all100"}
    if entry["heldout73"]:
        groups.add("heldout73")
    return groups


def describe(values: list[float]) -> dict[str, float | int]:
    if not values or not all(math.isfinite(value) for value in values):
        raise ValueError("metric values must be non-empty and finite")
    return {
        "count": len(values),
        "mean": statistics.fmean(values),
        "std_population": statistics.pstdev(values),
        "min": min(values),
        "max": max(values),
    }


def main() -> None:
    args = parse_args()
    sources = {
        "inputs": load_json(args.inputs),
        "acwm_phys": load_json(args.acwm_phys),
        "perceptual": load_json(args.perceptual),
        "jedi": load_json(args.jedi),
        "trajectory": load_json(args.trajectory),
        "runtime_audit": load_json(args.runtime_audit),
    }
    if any(payload.get("status") != "PASS" for payload in sources.values()):
        raise ValueError("one or more source artifacts are not PASS")
    inputs = sources["inputs"]
    expected = {"heldout73": 73, "all100": 100}
    episodes_by_prediction = {
        str(Path(entry["metric_prediction_video"]).resolve()): entry
        for entry in inputs["episodes"]
    }

    perceptual_values: dict[str, dict[str, list[float]]] = {
        metric: {group: [] for group in expected}
        for metric in ("image_quality", "motion_smoothness")
    }
    per_video_records: dict[str, dict[str, float]] = {}
    for metric in perceptual_values:
        records = sources["perceptual"]["results"][metric]["per_video"]
        if len(records) != 100:
            raise ValueError(f"{metric} expected 100 per-video records")
        for record in records:
            path = str(Path(record["video_path"]).resolve())
            entry = episodes_by_prediction.get(path)
            if entry is None:
                raise ValueError(f"unknown perceptual video: {path}")
            value = float(record["video_results"])
            if not math.isfinite(value):
                raise ValueError(f"non-finite {metric}: {path}")
            per_video_records.setdefault(entry["sample_id"], {})[metric] = value
            for group in selected_groups(entry):
                perceptual_values[metric][group].append(value)

    trajectory_per_episode = {
        record["sample_id"]: float(record["trajectory_accuracy_ndtw"])
        for record in sources["trajectory"]["per_episode"]
    }
    pixel_per_episode = {
        record["sample_id"]: record for record in sources["acwm_phys"]["per_episode"]
    }
    if len(trajectory_per_episode) != 100 or len(pixel_per_episode) != 100:
        raise ValueError("per-episode metric coverage is incomplete")

    metrics = {
        "mse": {"label": "MSE", "direction": "lower_is_better"},
        "masked_mse": {"label": "M-MSE", "direction": "lower_is_better"},
        "psnr": {"label": "PSNR", "direction": "higher_is_better"},
        "ssim": {"label": "SSIM", "direction": "higher_is_better"},
        "jepa_similarity": {"label": "JEPA Similarity", "direction": "higher_is_better"},
        "image_quality": {"label": "Image Quality", "direction": "higher_is_better"},
        "motion_smoothness": {"label": "Motion Smoothness", "direction": "higher_is_better"},
        "trajectory_accuracy": {"label": "Trajectory Accuracy", "direction": "higher_is_better"},
    }
    group_results: dict[str, Any] = {}
    for group, count in expected.items():
        pixel = sources["acwm_phys"]["aggregates"][group]
        jedi = sources["jedi"]["aggregates"][group]
        trajectory = sources["trajectory"]["aggregates"][group]
        image_stats = describe(perceptual_values["image_quality"][group])
        motion_stats = describe(perceptual_values["motion_smoothness"][group])
        if image_stats["count"] != count or motion_stats["count"] != count:
            raise ValueError(f"perceptual group count mismatch: {group}")
        group_results[group] = {
            "sample_count": count,
            "metrics": {
                "mse": float(pixel["mse"]),
                "masked_mse": float(pixel["masked_mse"]),
                "psnr": float(pixel["psnr"]),
                "ssim": float(pixel["ssim"]),
                "jepa_similarity": float(jedi["jepa_similarity"]),
                "image_quality": float(image_stats["mean"]),
                "motion_smoothness": float(motion_stats["mean"]),
                "trajectory_accuracy": float(trajectory["trajectory_accuracy_ndtw"]),
            },
            "per_video_distribution": {
                "image_quality": image_stats,
                "motion_smoothness": motion_stats,
            },
            "jedi_distance": float(jedi["jedi_distance"]),
        }
        if not all(math.isfinite(value) for value in group_results[group]["metrics"].values()):
            raise ValueError(f"non-finite aggregate in {group}")

    per_episode = []
    for entry in inputs["episodes"]:
        sample_id = entry["sample_id"]
        pixel = pixel_per_episode[sample_id]
        perceptual = per_video_records[sample_id]
        per_episode.append(
            {
                "episode": entry["episode"],
                "sample_id": sample_id,
                "training_membership": entry["training_membership"],
                "heldout73": entry["heldout73"],
                "mse": float(pixel["mse"]),
                "masked_mse": float(pixel["masked_mse"]),
                "psnr": float(pixel["psnr"]),
                "ssim": float(pixel["ssim"]),
                "image_quality": perceptual["image_quality"],
                "motion_smoothness": perceptual["motion_smoothness"],
                "trajectory_accuracy": trajectory_per_episode[sample_id],
            }
        )

    payload = {
        "schema_version": "benchmark2027_cosmos25_acwm_official8_summary_v1",
        "status": "PASS",
        "primary_group": "heldout73",
        "secondary_group": "all100",
        "metric_definitions": metrics,
        "video_protocol": inputs["video_protocol"],
        "groups": group_results,
        "per_episode": per_episode,
        "source_artifacts": {
            "inputs": str(args.inputs.resolve()),
            "acwm_phys": str(args.acwm_phys.resolve()),
            "perceptual": str(args.perceptual.resolve()),
            "jedi": str(args.jedi.resolve()),
            "trajectory": str(args.trajectory.resolve()),
            "runtime_audit": str(args.runtime_audit.resolve()),
        },
        "deferred": ["interaction_quality", "action_following"],
        "composite_score": None,
    }
    atomic_json(args.output, payload)
    atomic_json(
        args.status_output,
        {
            "schema_version": "benchmark2027_cosmos25_acwm_official8_status_v1",
            "status": "PASS",
            "metric_count": 8,
            "groups": expected,
            "valid_frame_count": inputs["video_protocol"]["valid_frame_count"],
            "failure_count": 0,
            "summary": str(args.output.resolve()),
        },
    )
    atomic_json(args.status_output.parent / "failures.json", [])
    print(json.dumps(group_results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
