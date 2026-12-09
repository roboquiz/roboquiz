#!/usr/bin/env python3
"""Prepare portable real-robot training manifests and stats from downloaded data.

Resolves the bundled RoboQuiz real-robot manifests against either:
  - the Hub layout (``<data-root>/<device>/<task_id>/meta/info.json``), or
  - the raw server collection layout
    (``<data-root>/<device>/<device>_<task_id>[_*]/success/lerobot_RoboMIND``),

and materializes normalized manifests, XVLA metadata, and precomputed
normalization stats under ``--output-dir`` for all six Track 4 policy stacks.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parents[3]
ASSETS_DIR = Path(__file__).resolve().parent / "real_train_assets"
MANIFESTS_DIR = ASSETS_DIR / "manifests"
STATS_DIR = ASSETS_DIR / "stats"

SPLIT_FILES: dict[str, tuple[str, str]] = {
    "songling3": ("songling3_train_1500.json", "songling3_val_194.json"),
    "button_only": ("button_only_train.json", "button_only_val.json"),
    "all22": ("all22_train.json", "all22_val.json"),
}

STATS_COPIES: tuple[tuple[str, str], ...] = (
    ("pi05_norm_stats.json", "stats/pi05/norm_stats.json"),
    ("pi05_norm_stats.json", "stats/pi05/robomind_real3_train1500/norm_stats.json"),
    ("fastwam_dataset_stats.json", "stats/fastwam/dataset_stats.json"),
    ("hyvla_norm_stats.pkl", "stats/hyvla/norm_stats.pkl"),
    ("openwam_normalization_stats.npy", "stats/openwam/normalization_stats.npy"),
    ("lingbot_vla_norm_stats.json", "stats/lingbot_vla/lingbot_vla_norm_stats.json"),
)


def default_data_root() -> Path:
    env = os.environ.get("ROBOQUIZ_REAL_TRAIN_DATA_ROOT", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return (REPO_ROOT / "data/real_train").resolve()


def _parse_task_filters(raw_tasks: Iterable[str] | None) -> set[str]:
    if not raw_tasks:
        return set()
    tokens: set[str] = set()
    for entry in raw_tasks:
        for part in str(entry).split(","):
            cleaned = part.strip().strip("/")
            if cleaned:
                tokens.add(cleaned)
    return tokens


def _matches_task_filter(rel_root: str, task_id: str | None, filters: set[str]) -> bool:
    if not filters:
        return True
    if rel_root in filters:
        return True
    if task_id and task_id in filters:
        return True
    return Path(rel_root).name in filters


def resolve_source_root(data_root: Path, rel_root: str) -> Path | None:
    """Resolve Hub-relative `<device>/<task_id>` under `--data-root`."""
    rel = Path(rel_root)
    if len(rel.parts) < 2:
        cand = data_root / rel
        return cand.resolve() if (cand / "meta/info.json").is_file() else None

    device, task_id = rel.parts[0], rel.parts[1]
    direct_candidates = (
        data_root / device / task_id,
        data_root / "real_train" / device / task_id,
        data_root / device / task_id / "success/lerobot_RoboMIND",
    )
    for cand in direct_candidates:
        if (cand / "meta/info.json").is_file():
            return cand.resolve()

    token_re = re.compile(rf"(?:^|_){re.escape(task_id)}(?:$|_)")
    for base in (data_root / device, data_root / "real_train" / device):
        if not base.is_dir():
            continue
        for sub in sorted(base.iterdir()):
            if not sub.is_dir() or not token_re.search(sub.name):
                continue
            for tail in (Path("success/lerobot_RoboMIND"), Path(".")):
                cand = sub / tail
                if (cand / "meta/info.json").is_file():
                    return cand.resolve()
    return None


def _build_xvla_metadata(manifest: dict[str, Any], source_manifest_ref: Path) -> dict[str, Any]:
    datalist = []
    for item in manifest["sources"]:
        emb = str(item.get("embodiment", "agilex")).lower()
        datalist.append(
            {
                "root": item["root"],
                "episodes": [int(e) for e in item["episodes"]],
                "task": item.get("task", ""),
                "embodiment": emb,
                "domain_id": 16 if emb == "agilex" else 19,
                "gripper_open_width": 0.08 if emb == "agilex" else 1.0,
                "qdur": 4.0,
            }
        )
    return {
        "dataset_name": "robomind-real-v3",
        "split": str(manifest.get("purpose", "train")),
        "source_manifest": str(source_manifest_ref),
        "strict": True,
        "datalist": datalist,
        "idx_for_delta": [],
    }


def _resolve_manifest(
    src_path: Path,
    *,
    data_root: Path,
    task_filters: set[str],
    allow_partial: bool,
) -> tuple[dict[str, Any], list[str]]:
    payload = json.loads(src_path.read_text(encoding="utf-8"))
    resolved_sources: list[dict[str, Any]] = []
    missing: list[str] = []

    for item in payload["sources"]:
        rel_root = str(item["root"])
        task_id = item.get("task_id")
        if not _matches_task_filter(rel_root, task_id, task_filters):
            continue
        resolved_root = resolve_source_root(data_root, rel_root)
        if resolved_root is None:
            missing.append(rel_root)
            if not allow_partial:
                raise FileNotFoundError(
                    f"Missing real-robot subdataset {rel_root!r} under {data_root}. "
                    "Download it with scripts/download_data.py --components real_train "
                    "or pass --allow-partial for subset runs."
                )
            continue
        updated = dict(item)
        updated["root"] = str(resolved_root)
        resolved_sources.append(updated)

    out = dict(payload)
    out["sources"] = resolved_sources
    out["episode_count"] = sum(len(s.get("episodes", [])) for s in resolved_sources)
    return out, missing


def prepare_real_train(
    *,
    data_root: Path,
    output_dir: Path,
    split: str = "songling3",
    tasks: Iterable[str] | None = None,
    allow_partial: bool = False,
) -> dict[str, Any]:
    """Materialize resolved manifests, XVLA metadata, and norm stats into `output_dir`."""
    if split not in SPLIT_FILES:
        raise ValueError(f"Unsupported split {split!r}; expected one of {sorted(SPLIT_FILES)}")

    data_root = Path(data_root).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    task_filters = _parse_task_filters(tasks)

    train_name, val_name = SPLIT_FILES[split]
    train_manifest, missing_train = _resolve_manifest(
        MANIFESTS_DIR / train_name,
        data_root=data_root,
        task_filters=task_filters,
        allow_partial=allow_partial,
    )
    if not train_manifest["sources"]:
        raise ValueError(
            f"No training sources matched split={split!r} tasks={sorted(task_filters)} under {data_root}"
        )

    val_manifest, missing_val = _resolve_manifest(
        MANIFESTS_DIR / val_name,
        data_root=data_root,
        task_filters=task_filters,
        allow_partial=allow_partial,
    )

    train_out = output_dir / "train_manifest.json"
    val_out = output_dir / "validation_manifest.json"
    train_out.write_text(json.dumps(train_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    val_out.write_text(json.dumps(val_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    xvla_dir = output_dir / "xvla_meta"
    xvla_dir.mkdir(parents=True, exist_ok=True)
    (xvla_dir / "train.json").write_text(
        json.dumps(_build_xvla_metadata(train_manifest, train_out), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (xvla_dir / "validation.json").write_text(
        json.dumps(_build_xvla_metadata(val_manifest, val_out), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    for src_rel, dst_rel in STATS_COPIES:
        dst = output_dir / dst_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(STATS_DIR / src_rel, dst)

    shutil.copy2(train_out, output_dir / "stats/openwam/train_manifest.json")
    shutil.copy2(val_out, output_dir / "stats/openwam/validation_manifest.json")

    summary = {
        "schema": "roboquiz.real_train.prepared.v1",
        "split": split,
        "data_root": str(data_root),
        "output_dir": str(output_dir),
        "task_filters": sorted(task_filters),
        "allow_partial": bool(allow_partial),
        "train_source_count": len(train_manifest["sources"]),
        "train_episode_count": int(train_manifest["episode_count"]),
        "validation_source_count": len(val_manifest["sources"]),
        "validation_episode_count": int(val_manifest["episode_count"]),
        "missing_train_sources": missing_train,
        "missing_validation_sources": missing_val,
        "artifacts": {
            "train_manifest": str(train_out),
            "validation_manifest": str(val_out),
            "xvla_train_meta": str(xvla_dir / "train.json"),
            "xvla_val_meta": str(xvla_dir / "validation.json"),
            "pi05_stats": str(output_dir / "stats/pi05/norm_stats.json"),
            "fastwam_stats": str(output_dir / "stats/fastwam/dataset_stats.json"),
            "hyvla_stats": str(output_dir / "stats/hyvla/norm_stats.pkl"),
            "openwam_stats": str(output_dir / "stats/openwam/normalization_stats.npy"),
            "lingbot_vla_stats": str(output_dir / "stats/lingbot_vla/lingbot_vla_norm_stats.json"),
        },
    }
    (output_dir / "prepared_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=default_data_root(), help="Real training dataset root.")
    parser.add_argument(
        "--split",
        choices=sorted(SPLIT_FILES),
        default="songling3",
        help="Bundled real-robot split to resolve (default: songling3).",
    )
    parser.add_argument(
        "--tasks",
        nargs="*",
        default=None,
        help="Optional task IDs (e.g. T1_ID1 T2_ID1) or <device>/<task_id> filters.",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Skip sources missing under --data-root instead of failing closed.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Destination directory for resolved manifests, XVLA metadata, and norm stats.",
    )
    args = parser.parse_args(argv)
    summary = prepare_real_train(
        data_root=args.data_root,
        output_dir=args.output_dir,
        split=args.split,
        tasks=args.tasks,
        allow_partial=args.allow_partial,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
