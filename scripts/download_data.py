#!/usr/bin/env python3
"""Download RoboQuiz assets, closed-loop evaluation scenes, and LeRobot v3.0 datasets.

Downloads from Hugging Face (https://huggingface.co/datasets/roboquiz/roboquiz)
or ModelScope (https://modelscope.cn/datasets/roboquiz/roboquiz) without needing
to clone the entire ~710 GB dataset at once.

Examples:
  # Download simulator Assets (~39 GB) + 600 closed-loop scene configs (<500 MB)
  python3 scripts/download_data.py --source auto --components assets eval_scenes

  # Download only 1 task from eval_scenes for a quick smoke test
  python3 scripts/download_data.py --source modelscope --components eval_scenes --tasks build_tower

  # Download LeRobot v3.0 evaluation & training datasets
  python3 scripts/download_data.py --source modelscope --components eval train
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import urllib.request

DEFAULT_REPO_ID = "roboquiz/roboquiz"
EVAL_BUNDLE_REL = "simulation/dataset/evaluation24_sdk_ee20_25hz_episode_mp4_instruction_20261029_v3"


def _build_allow_patterns(components: list[str], tasks: list[str] | None) -> list[str]:
    patterns: list[str] = ["README.md"]
    comps = set(components)
    if "all" in comps:
        comps = {"assets", "eval_scenes", "eval", "train"}

    if "assets" in comps:
        patterns.append("Assets/**")

    if "eval_scenes" in comps:
        if tasks:
            for t in tasks:
                patterns.append(f"eval_scenes/{t}/**")
        else:
            patterns.append("eval_scenes/**")

    if "eval" in comps:
        patterns.extend([
            "data/eval/README.md",
            "data/eval/COMPLETE.json",
            "data/eval/EVALUATION_INDEX.json",
            "data/eval/SUBSET_COUNTS.csv",
        ])
        if tasks:
            for t in tasks:
                patterns.append(f"data/eval/{t}/**")
        else:
            patterns.append("data/eval/**")

    if "train" in comps:
        patterns.append("data/train/**")

    return list(dict.fromkeys(patterns))


def _hf_reachable(timeout_s: float = 5.0) -> bool:
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    url = f"{endpoint}/api/datasets/{DEFAULT_REPO_ID}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "roboquiz-downloader"})
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return resp.status == 200
    except Exception:
        return False


def _download_hf(repo_id: str, target_dir: Path, allow_patterns: list[str], revision: str | None) -> None:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise SystemExit("Install huggingface_hub first: pip install huggingface_hub") from exc

    kwargs = dict(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(target_dir),
        allow_patterns=allow_patterns,
        token=os.environ.get("HF_TOKEN") or None,
    )
    if revision:
        kwargs["revision"] = revision
    snapshot_download(**kwargs)


def _download_modelscope(repo_id: str, target_dir: Path, allow_patterns: list[str], revision: str | None) -> None:
    try:
        from modelscope.hub.snapshot_download import dataset_snapshot_download
    except ImportError as exc:
        raise SystemExit("Install modelscope first: pip install modelscope") from exc

    token = os.environ.get("MODELSCOPE_API_TOKEN")
    if token:
        from modelscope.hub.api import HubApi
        HubApi().login(token)

    kwargs = dict(
        dataset_id=repo_id,
        local_dir=str(target_dir),
        allow_patterns=allow_patterns,
        revision=revision or "master",
    )
    dataset_snapshot_download(**kwargs)


def _setup_symlinks(repo_root: Path, target_dir: Path, link_sim_assets: bool) -> None:
    target_dir = target_dir.resolve()
    eval_scenes = target_dir / "eval_scenes"
    raw_link = target_dir / "raw"
    if eval_scenes.is_dir() and not raw_link.exists():
        raw_link.symlink_to("eval_scenes")

    data_eval = target_dir / "data/eval"
    sim_ds_link = target_dir / EVAL_BUNDLE_REL
    if data_eval.is_dir() and not sim_ds_link.exists():
        sim_ds_link.parent.mkdir(parents=True, exist_ok=True)
        rel_target = os.path.relpath(data_eval, sim_ds_link.parent)
        sim_ds_link.symlink_to(rel_target)

    assets_dir = target_dir / "Assets"
    sim_assets = repo_root / "simulator/Assets"
    if link_sim_assets and assets_dir.is_dir():
        if sim_assets.is_symlink() or not sim_assets.exists():
            if sim_assets.is_symlink():
                sim_assets.unlink()
            sim_assets.symlink_to(assets_dir)


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--source",
        choices=("auto", "hf", "modelscope"),
        default="auto",
        help="Download source (auto tries Hugging Face first, then falls back to ModelScope).",
    )
    parser.add_argument(
        "--repo-id",
        default=DEFAULT_REPO_ID,
        help=f"Dataset repository id (default: {DEFAULT_REPO_ID}).",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Optional hub branch/tag/commit revision.",
    )
    parser.add_argument(
        "--target-dir",
        type=Path,
        default=repo_root / "data/roboquiz",
        help="Local target directory (default: ./data/roboquiz).",
    )
    parser.add_argument(
        "--components",
        nargs="+",
        choices=("assets", "eval_scenes", "eval", "train", "all"),
        default=["assets", "eval_scenes"],
        help="Dataset components to download (default: assets eval_scenes).",
    )
    parser.add_argument(
        "--tasks",
        nargs="*",
        default=None,
        help="Optional subset of task names when downloading eval_scenes or eval.",
    )
    parser.add_argument(
        "--no-link-simulator-assets",
        dest="link_simulator_assets",
        action="store_false",
        help="Do not symlink simulator/Assets to <target-dir>/Assets.",
    )
    parser.set_defaults(link_simulator_assets=True)
    args = parser.parse_args()

    allow_patterns = _build_allow_patterns(args.components, args.tasks)
    target_dir = args.target_dir.expanduser().resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    source = args.source
    if source == "auto":
        source = "hf" if _hf_reachable() else "modelscope"
        print(f"[download_data] auto-selected source: {source}")

    print(f"[download_data] repo={args.repo_id} source={source} target={target_dir}")
    print(f"[download_data] allow_patterns={allow_patterns}")

    if source == "hf":
        _download_hf(args.repo_id, target_dir, allow_patterns, args.revision)
    else:
        _download_modelscope(args.repo_id, target_dir, allow_patterns, args.revision)

    _setup_symlinks(repo_root, target_dir, args.link_simulator_assets)

    print("\nDownload complete. Export these environment variables before running evaluation:")
    print(f'  export ROBOQUIZ_DATA_ROOT="{target_dir}"')
    if (target_dir / "Assets").is_dir():
        print(f'  export ROBOQUIZ_ASSETS_DIR="{target_dir / "Assets"}"')
    if (target_dir / "eval_scenes").is_dir():
        print(f'  export ROBOQUIZ_EVAL_SCENES_DIR="{target_dir / "eval_scenes"}"')
    if (target_dir / "data/eval").is_dir():
        print(f'  export ROBOQUIZ_EVAL_DATA_ROOT="{target_dir / "data/eval"}"')
    if (target_dir / "data/train").is_dir():
        print(f'  export ROBOQUIZ_TRAIN_DATA_ROOT="{target_dir / "data/train"}"')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
