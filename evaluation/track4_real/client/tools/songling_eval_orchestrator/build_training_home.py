#!/usr/bin/env python3
"""Compute a Songling task home from selected training episodes' first observations.

Run on the dataset host (numpy, pyarrow and PyYAML required), for example:
  python build_training_home.py --task-id T1 --checkpoint /path/checkpoint_step_8330.safetensors \
      --gripper-open-stroke 0.08 \
      --root-map /mnt/public_ckp=/mnt/world_foundational_model/datasets > home.json

Only first-frame scalar/joint columns are read. No ROS, model, video, or robot
commands are involved. The checkpoint's sibling config.yaml selects the manifest;
the manifest's explicit training episode IDs select the rows. Raw observed puppet
joint radians/gripper metres are averaged, never master actions or EEF rotations.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re

import numpy as np
import yaml


OBSERVATION_COLUMNS = [
    "puppet.arm_left_position_align.data",
    "puppet.end_effector_left_position_align.data",
    "puppet.arm_right_position_align.data",
    "puppet.end_effector_right_position_align.data",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def statistics(values: np.ndarray) -> dict:
    return {
        "count": len(values),
        "mean": values.mean(axis=0).tolist(),
        "populationStd": values.std(axis=0, ddof=0).tolist(),
        "min": values.min(axis=0).tolist(),
        "max": values.max(axis=0).tolist(),
    }


def config_path_value(raw: str) -> str:
    """Resolve the simple OmegaConf environment path used in saved configs.

    Record the resolved path in the report; never treat an unresolved template
    as a filesystem path or evaluate arbitrary interpolation expressions.
    """
    if not isinstance(raw, str) or not raw:
        raise ValueError("Manifest must be a non-empty path string")
    match = re.fullmatch(r"\$\{oc\.env:([A-Za-z_][A-Za-z0-9_]*)(?:,([^{}]*))?\}", raw)
    if match:
        name, default = match.groups()
        value = os.environ.get(name, default)
        if not value:
            raise ValueError(f"Manifest environment variable {name} has no value or default")
        return value
    if "${" in raw:
        raise ValueError(f"Unsupported manifest interpolation: {raw}")
    return raw


def source_task_id(source: dict) -> str:
    """Match task identity against the recorded source path, not prompt wording."""
    match = re.search(r"_(T[123])_ID\d+(?:_|/)", source.get("root", ""))
    path_task = match.group(1) if match else None
    declared = source.get("task_family")
    if declared is not None and declared != path_task:
        raise ValueError(f"Task family/path mismatch: {declared!r}, {source.get('root')}")
    if path_task is None:
        raise ValueError(f"No supported task identity in Agilex source: {source.get('root')}")
    return path_task


def build(checkpoint: Path, root_maps: list[str], task_id: str = "T2",
          gripper_open_stroke: float | None = None) -> dict:
    import pyarrow.parquet as pq

    if task_id not in ("T1", "T2", "T3"):
        raise ValueError("task_id must be T1, T2 or T3")
    mappings = [entry.split("=", 1) for entry in root_maps]
    if any(len(entry) != 2 or not all(entry) for entry in mappings):
        raise ValueError("--root-map requires FROM=TO")

    def resolve(raw: str) -> Path:
        for old, new in mappings:
            if raw == old or raw.startswith(old.rstrip("/") + "/"):
                return Path(new.rstrip("/") + raw[len(old.rstrip("/")):])
        return Path(raw)

    if not checkpoint.is_file():
        raise ValueError(f"Checkpoint missing: {checkpoint}")
    config_path = checkpoint.parent / "config.yaml"
    loader = yaml.safe_load(config_path.read_text())["dataloader"]
    if loader["type"] != "robomind_real":
        raise ValueError("This extractor requires the robomind_real training schema")
    manifest_path = resolve(config_path_value(loader["manifest"]))
    manifest = json.loads(manifest_path.read_text())
    if manifest["purpose"] != "train":
        raise ValueError("Only the training split may supply the initial pose")
    sources = [s for s in manifest["sources"]
               if s["embodiment"] == "agilex" and source_task_id(s) == task_id]
    if not sources:
        raise ValueError(f"No Agilex {task_id} training sources in checkpoint manifest")
    stroke_source = "explicit_argument" if gripper_open_stroke is not None else "checkpoint_config"
    stroke = gripper_open_stroke if gripper_open_stroke is not None else loader.get("gripper_open_stroke")
    if isinstance(stroke, bool) or not isinstance(stroke, (float, int)) or not math.isfinite(stroke) or stroke <= 0:
        raise ValueError("A positive gripper stroke is required; use --gripper-open-stroke when checkpoint config omits it")
    instructions = sorted(set(s["task"] for s in sources))
    resolved_roots = [str(resolve(s["root"]).resolve()) for s in sources]
    if len(set(resolved_roots)) != len(resolved_roots):
        raise ValueError("Duplicate resolved training source roots would count episodes twice")

    all_values, source_reports = [], []
    for source in sources:
        canonical_root = source["root"]
        root = resolve(canonical_root)
        info_path = root / "meta/info.json"
        info = json.loads(info_path.read_text())
        episodes = source["episodes"]
        if len(episodes) != len(set(episodes)) or not episodes:
            raise ValueError(f"Empty or duplicate training episode IDs: {root}")
        selected = set(episodes)
        found, files = {}, []
        for parquet_path in sorted(root.glob("data/**/*.parquet")):
            # Predicate pushdown and column projection avoid loading images/videos.
            table = pq.read_table(
                parquet_path,
                columns=["episode_index", "frame_index", "timestamp"] + OBSERVATION_COLUMNS,
                filters=[("frame_index", "=", 0), ("episode_index", "in", episodes)],
            )
            if not table.num_rows:
                continue
            files.append({"path": str(parquet_path), "bytes": parquet_path.stat().st_size,
                          "selectedFirstFrames": table.num_rows})
            for row in table.to_pylist():
                episode = row["episode_index"]
                if episode not in selected or episode in found:
                    raise ValueError(f"Unexpected or duplicate episode {episode}: {root}")
                if row["frame_index"] != 0 or row["timestamp"] != 0:
                    raise ValueError(f"Expected first frame at timestamp zero: {episode}")
                parts = [np.asarray(row[column], dtype=np.float64).reshape(-1)
                         for column in OBSERVATION_COLUMNS]
                if [len(part) for part in parts] != [6, 1, 6, 1]:
                    raise ValueError(f"Unexpected puppet observation shape: {episode}")
                values = np.concatenate(parts)
                if not np.isfinite(values).all():
                    raise ValueError(f"Non-finite observation: {episode}")
                if np.any(np.abs(values[[0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]]) > 2 * np.pi):
                    raise ValueError(f"Joint values outside radians sanity bound: {episode}")
                if not all(0 <= values[i] <= stroke for i in [6, 13]):
                    raise ValueError(f"Gripper outside physical stroke: {episode}")
                found[episode] = values
        if set(found) != selected:
            raise ValueError(f"Missing first frames: {sorted(selected - set(found))}")
        values = np.asarray([found[episode] for episode in sorted(selected)], dtype=np.float64)
        all_values.extend(values)
        source_reports.append({
            "manifestRoot": canonical_root, "resolvedRoot": str(root),
            "robotType": info["robot_type"], "task": source["task"],
            "episodeIds": sorted(selected), "episodeCount": len(values),
            "metadataSha256": sha256(info_path), "parquetFiles": files,
            "firstFrameValuesSha256": hashlib.sha256(values.astype("<f8").tobytes()).hexdigest(),
            "statistics": statistics(values),
        })
    values = np.asarray(all_values, dtype=np.float64)
    stats = statistics(values)
    return {
        "schema": "songling-training-initial-mean-v1",
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "homePose": {
            "left": stats["mean"][:7], "right": stats["mean"][7:],
            "source": "training_episode_initial_mean", "episodeCount": len(values),
            "taskId": task_id, "instruction": instructions[0] if len(instructions) == 1 else None,
            "instructions": instructions, "checkpoint": str(checkpoint),
            "units": {"joints": "radians", "gripper": "metres"},
            "manifestSha256": sha256(manifest_path),
        },
        "method": "Equal-weight float64 arithmetic mean of one raw puppet observation at frame_index=0/timestamp=0 per explicitly selected training episode. No master/actions, normalization, EEF averaging, or IK.",
        "checkpointConfig": str(config_path), "checkpointConfigSha256": sha256(config_path),
        "manifest": loader["manifest"], "resolvedManifest": str(manifest_path),
        "manifestSha256": sha256(manifest_path), "manifestPurpose": manifest["purpose"],
        "manifestTotalEpisodes": manifest["episode_count"],
        "excludedOtherTaskOrRobotEpisodes": manifest["episode_count"] - len(values),
        "rootMaps": root_maps, "observationColumns": OBSERVATION_COLUMNS,
        "vectorOrder": [f"{arm}.joint_{i}" if i < 7 else f"{arm}.gripper"
                        for arm in ["left", "right"] for i in range(1, 8)],
        "trainingGripperOpenStrokeMetres": stroke,
        "gripperStrokeSource": stroke_source,
        "qualityChecks": {
            "nonFiniteValues": 0, "invalidGripperFirstFrames": 0,
            "invalidJointUnits": 0, "missingFirstFrames": 0,
            "duplicateEpisodes": 0,
            "allJointValuesZeroFirstFrames": int(np.sum(np.all(values[:, [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]] == 0, axis=1))),
        },
        "firstFrameValuesSha256": hashlib.sha256(values.astype("<f8").tobytes()).hexdigest(),
        "unitEvidence": [
            {"path": "/home/agilex/cobot_magic/Piper_ros_private-ros-noetic/src/piper/scripts/piper_start_slave_node.py", "lines": "181-187", "meaning": "Piper feedback joints divide by 1000 and multiply by 0.017444 to ROS radians; gripper divides by 1000000 to metres. Preserve recorded ROS values without rounding or rescaling."},
            {"path": "/home/agilex/embodied_data/device/app/data_service/domain/pre/agilex_bag/converter.py", "lines": "168-169, 305-332", "meaning": "ROS JointState position values are copied unchanged into puppet arm/end_effector position fields."},
            {"path": "/mnt/gyc/benchmark2027/roboexam/XPolicyLab/policy/OpenWAM/OpenWAM/openwam/dataloader/robomind_real.py", "lines": "75-105", "meaning": "Training gripper normalization divides recorded physical position by gripper_open_stroke=0.08; this extractor uses the original physical columns instead."},
        ],
        "statistics": stats, "sources": source_reports,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--root-map", action="append", default=[])
    parser.add_argument("--task-id", choices=("T1", "T2", "T3"), default="T2")
    parser.add_argument("--gripper-open-stroke", type=float,
                        help="explicit physical stroke in metres if checkpoint has no shared stroke")
    arguments = parser.parse_args()
    print(json.dumps(build(arguments.checkpoint, arguments.root_map, arguments.task_id,
                           arguments.gripper_open_stroke), ensure_ascii=False, indent=2, allow_nan=False))
