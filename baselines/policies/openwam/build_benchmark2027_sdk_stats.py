"""Build OpenWAM robot-base EE20 stats from selected SDK primary labels only."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from openwam.dataloader.benchmark2027_ee20 import transform_eef20
from openwam.dataloader.utils.normalization import ROT6D_DIMS_EEF20


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Moments:
    def __init__(self):
        self.n = 0
        self.lo = np.full(20, np.inf)
        self.hi = np.full(20, -np.inf)
        self.total = np.zeros(20)
        self.square = np.zeros(20)
        self.values = []

    def add(self, values):
        if len(values) == 0:
            return
        values = np.asarray(values, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != 20 or not np.isfinite(values).all():
            raise ValueError("Stats source must be finite [N,20]")
        self.n += len(values)
        self.lo = np.minimum(self.lo, values.min(axis=0))
        self.hi = np.maximum(self.hi, values.max(axis=0))
        f64 = values.astype(np.float64)
        self.total += f64.sum(axis=0)
        self.square += np.square(f64).sum(axis=0)
        self.values.append(values[:, [0,1,2,9,10,11,12,19]].copy())

    def finalize(self):
        if self.n == 0:
            raise ValueError("Zero stats rows")
        mean = self.total / self.n
        std = np.sqrt(np.maximum(0, self.square / self.n - mean**2))
        relevant = np.concatenate(self.values)
        q01, q99 = np.quantile(relevant, [.01, .99], axis=0)
        lo, hi = self.lo.copy(), self.hi.copy()
        lo[list(ROT6D_DIMS_EEF20)] = -1
        hi[list(ROT6D_DIMS_EEF20)] = 1
        mean[list(ROT6D_DIMS_EEF20)] = 0
        std[list(ROT6D_DIMS_EEF20)] = 1
        qlo, qhi = lo.copy(), hi.copy()
        dimensions = [0,1,2,9,10,11,12,19]
        qlo[dimensions], qhi[dimensions] = q01, q99
        if not np.all(hi > lo):
            raise ValueError("Degenerate normalization dimension")
        return {key: np.asarray(value, dtype=np.float32)
                for key, value in (("min",lo),("max",hi),("mean",mean),("std",std),("q01",qlo),("q99",qhi))} | {"row_count":self.n}


def column_matrix(batch, name, width):
    column = batch.column(name)
    # LeRobot v3 list columns are fixed-width at the schema level.
    values = column.values.to_numpy(zero_copy_only=False)
    result = np.asarray(values).reshape(batch.num_rows, width)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    root = a.dataset.resolve()
    out = a.output.resolve()
    if out.exists():
        raise FileExistsError(out)
    info = json.loads((root/"meta/info.json").read_text())
    validation = json.loads((root/"meta/export_validation.json").read_text())
    contract = json.loads((root/"POLICY_CONSUMPTION.json").read_text())
    if not validation["passed"] or info["total_episodes"] != 2400 or contract["dimensions"] != 20:
        raise ValueError("Unqualified or unexpected SDK population")
    action, state = Moments(), Moments()
    data_paths = sorted((root/"data").rglob("*.parquet"))
    if not data_paths:
        raise ValueError("No selected SDK data files")
    rows = 0
    invalid = 0
    for file in data_paths:
        parquet = pq.ParquetFile(file)
        for batch in parquet.iter_batches(
            batch_size=65536,
            columns=["action","observation.state","action_valid","action.mask","source.terminal_padding"],
        ):
            n = batch.num_rows
            rows += n
            valid = batch.column("action_valid").to_numpy(zero_copy_only=False).astype(bool)
            terminal = batch.column("source.terminal_padding").to_numpy(zero_copy_only=False).astype(bool)
            mask = column_matrix(batch, "action.mask", 20).astype(bool)
            if np.any(valid & terminal):
                raise ValueError(f"Terminal row marked valid: {file}")
            if np.any(valid & ~mask.all(axis=1)):
                raise ValueError(f"Partial valid EE20 mask: {file}")
            valid &= ~terminal & mask.all(axis=1)
            invalid += n - int(valid.sum())
            state.add(transform_eef20(column_matrix(batch, "observation.state", 20)))
            if valid.any():
                action.add(transform_eef20(column_matrix(batch, "action", 20)[valid]))
    if rows != info["total_frames"] or action.n != validation["valid_action_frames"]:
        raise ValueError(f"SDK row count mismatch: rows={rows}, valid={action.n}")
    a_stats, s_stats = action.finalize(), state.finalize()
    a_stats["_normalize_stats"] = s_stats
    a_stats["representation"] = "EE20_absolute_column_major_rot6D_robot_base"
    a_stats["gripper_convention"] = "SDK gripper01 source, zero closed, one open"
    provenance = {
        "dataset_root": str(root), "target_frame": "per_arm_robot_base",
        "frames": rows, "episodes": 2400, "action_rows": action.n, "state_rows": state.n,
        "invalid_action_rows": invalid, "parquet_files": len(data_paths),
        "info_sha256": sha(root/"meta/info.json"),
        "consumer_sha256": sha(root/"POLICY_CONSUMPTION.json"),
        "export_validation_sha256": sha(root/"meta/export_validation.json"),
        "payload_hash_manifest_sha256": sha(root/"PAYLOAD_HASHES.json"),
        "training_started": False,
    }
    payload = {"eef": a_stats, "provenance": provenance}
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as f:
        np.save(f, payload, allow_pickle=True)
    receipt = out.with_suffix(".receipt.json")
    receipt.write_text(json.dumps({
        "stats_path": str(out), "stats_sha256": sha(out),
        "dataset": str(root), "provenance": provenance,
        "action_min": a_stats["min"].tolist(), "action_max": a_stats["max"].tolist(),
        "state_min": s_stats["min"].tolist(), "state_max": s_stats["max"].tolist(),
    }, indent=2))
    print(json.dumps({"status":"PASS","stats":str(out),"sha256":sha(out),
                      "frames":rows,"valid_actions":action.n,"invalid_actions":invalid,
                      "parquet_files":len(data_paths)}), flush=True)


if __name__ == "__main__":
    main()
