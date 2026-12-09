#!/usr/bin/env python3
"""Download RoboQuiz assets, closed-loop evaluation scenes, and LeRobot v3.0 datasets.

Downloads from Hugging Face (https://huggingface.co/datasets/roboquiz/roboquiz)
or ModelScope (https://modelscope.cn/datasets/roboquiz/roboquiz) without needing
to clone the entire ~720 GB dataset at once.

Examples:
  # Download simulator Assets (~41 GB) + 600 closed-loop scene configs (~0.65 GB)
  python3 scripts/download_data.py --source auto --components assets eval_scenes

  # Download only 1 task from eval_scenes for a quick smoke test
  python3 scripts/download_data.py --source modelscope --components eval_scenes --tasks build_tower

  # Track 1 (VLM) inputs: assets + scenes + the track1/ package, then build the 600 scene manifests
  python3 scripts/download_data.py --source auto --components assets eval_scenes track1

  # Download LeRobot v3.0 evaluation & training datasets
  python3 scripts/download_data.py --source modelscope --components eval train

  # Download frozen Track 2 reader weights (AnyPos) and/or real-robot LeRobot v3.0 training data
  python3 scripts/download_data.py --source modelscope --components ckpt_track2
  python3 scripts/download_data.py --source modelscope --components real_train --tasks T1_ID1
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fnmatch
import json
import os
from pathlib import Path
import ssl
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_REPO_ID = "roboquiz/roboquiz"
EVAL_BUNDLE_REL = "simulation/dataset/evaluation24_sdk_ee20_25hz_episode_mp4_instruction_20261029_v3"


def _build_allow_patterns(components: list[str], tasks: list[str] | None) -> list[str]:
    patterns: list[str] = ["README.md"]
    comps = set(components)
    if "all" in comps:
        comps = {"assets", "eval_scenes", "eval", "train", "real_train", "ckpt_track2", "track1"}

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

    if "real_train" in comps:
        patterns.extend([
            "data/real_train/REAL_CONSUMPTION.json",
            "data/real_train/manifests/**",
        ])
        if tasks:
            for t in tasks:
                t_clean = t.strip("/")
                if "/" in t_clean or t_clean.startswith(("agilex_", "tienyi_")):
                    patterns.append(f"data/real_train/{t_clean}/**")
                else:
                    patterns.append(f"data/real_train/*/{t_clean}/**")
        else:
            patterns.append("data/real_train/**")

    if "ckpt_track2" in comps:
        patterns.append("ckpt/track2_acwm/**")

    if "track1" in comps:
        # Track 1 (e²RUA) inputs: contracts, OOD extras, frame-0/REC slices, VQA bank (~0.6 GB); the scene builder
        # also reads the 600-scene index (not the videos)
        patterns.extend(["track1/**", "data/eval/EVALUATION_INDEX.json"])

    return list(dict.fromkeys(patterns))


def _ssl_context() -> ssl.SSLContext:
    """Build a verified SSL context, falling back to certifi or system CA bundles in relocated Python envs."""
    paths = ssl.get_default_verify_paths()
    if (paths.cafile and Path(paths.cafile).is_file()) or (paths.capath and Path(paths.capath).is_dir()):
        return ssl.create_default_context()
    try:
        import certifi
        cafile = certifi.where()
        if cafile and Path(cafile).is_file():
            return ssl.create_default_context(cafile=cafile)
    except Exception:
        pass
    for cafile in (
        "/etc/ssl/certs/ca-certificates.crt",
        "/etc/pki/tls/certs/ca-bundle.crt",
        "/etc/ssl/cert.pem",
    ):
        if Path(cafile).is_file():
            return ssl.create_default_context(cafile=cafile)
    return ssl.create_default_context()


def _hf_reachable(timeout_s: float = 5.0) -> bool:
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    url = f"{endpoint}/api/datasets/{DEFAULT_REPO_ID}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "roboquiz-downloader"})
        with urllib.request.urlopen(req, timeout=timeout_s, context=_ssl_context()) as resp:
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


def _ms_tree_queries(allow_patterns: list[str]) -> list[tuple[str, bool, bool]]:
    """Map allow_patterns to deduplicated ``(root, recursive, optional)`` REST tree queries."""
    queries: dict[tuple[str, bool], bool] = {}
    has_wildcard = set("*?[")
    for pat in allow_patterns:
        if pat.endswith("/**") and not any(c in has_wildcard for c in pat[:-3]):
            key = (pat[:-3].strip("/"), True)
            queries[key] = queries.get(key, True) and False
        elif not any(c in has_wildcard for c in pat):
            parent = Path(pat).parent.as_posix()
            root = "" if parent == "." else parent.strip("/")
            key = (root, False)
            queries[key] = queries.get(key, True) and True
        else:
            prefix_parts: list[str] = []
            for part in pat.split("/"):
                if any(c in has_wildcard for c in part):
                    break
                prefix_parts.append(part)
            root = "/".join(prefix_parts).strip("/")
            queries[(root, True)] = False
    return [(root, rec, opt) for (root, rec), opt in queries.items()]


def _ms_matches_pattern(path: str, pat: str) -> bool:
    """Match a ModelScope repository path against HF-style allow_patterns."""
    if pat.endswith("/**"):
        prefix = pat[:-3].strip("/")
        if any(c in "*?[" for c in prefix):
            return fnmatch.fnmatch(path, prefix + "/*")
        return path == prefix or path.startswith(prefix + "/") or fnmatch.fnmatch(path, pat)
    return path == pat or fnmatch.fnmatch(path, pat)


def _ms_fetch_tree(
    endpoint: str,
    repo_id: str,
    revision: str,
    root: str,
    recursive: bool,
    headers: dict[str, str],
) -> list[dict]:
    """Fetch paginated blob entries from ModelScope's dataset repo/tree REST API."""
    blobs: list[dict] = []
    seen = 0
    page_number = 1
    page_size = 500
    base = f"{endpoint}/api/v1/datasets/{repo_id}/repo/tree"

    while True:
        params = {
            "Revision": revision,
            "Root": root,
            "Recursive": "True" if recursive else "False",
            "PageNumber": page_number,
            "PageSize": page_size,
        }
        url = f"{base}?{urllib.parse.urlencode(params)}"
        last_err: Exception | None = None
        data: dict | None = None
        for attempt in range(4):
            try:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=30, context=_ssl_context()) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    raise
                last_err = exc
            except Exception as exc:
                last_err = exc
            time.sleep(min(16, 2 ** attempt))

        if data is None:
            raise RuntimeError(f"Failed to list ModelScope tree root={root!r}: {last_err}")
        if data.get("Code") != 200:
            raise RuntimeError(
                f"ModelScope tree API error for root={root!r}: code={data.get('Code')} msg={data.get('Message')}"
            )

        payload = data.get("Data") or {}
        raw_entries = payload.get("Files") or []
        if not raw_entries:
            break

        for entry in raw_entries:
            if entry.get("Type") != "tree" and entry.get("Path"):
                blobs.append(entry)

        seen += len(raw_entries)
        total = int(payload.get("TotalCount") or 0)
        if total and seen >= total:
            break
        page_number += 1

    return blobs


def _ms_download_entry(
    endpoint: str,
    repo_id: str,
    revision: str,
    target_dir: Path,
    entry: dict,
    headers: dict[str, str],
) -> tuple[str, int]:
    """Download one ModelScope blob with size check and atomic rename; return ``(status, bytes)``."""
    rel_path = entry["Path"]
    dest = target_dir / rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)

    raw_size = entry.get("Size")
    expected_size = int(raw_size) if raw_size is not None else None
    if dest.is_file() and expected_size is not None and dest.stat().st_size == expected_size:
        return "skipped", expected_size

    url = (
        f"{endpoint}/api/v1/datasets/{repo_id}/repo?"
        + urllib.parse.urlencode({"Revision": revision, "FilePath": rel_path})
    )
    last_err: Exception | None = None
    for attempt in range(4):
        tmp_path = dest.parent / f".{dest.name}.part.{os.getpid()}.{threading.get_ident()}"
        try:
            req = urllib.request.Request(url, headers=headers)
            written = 0
            with urllib.request.urlopen(req, timeout=180, context=_ssl_context()) as resp, open(tmp_path, "wb") as out:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    written += len(chunk)
            if expected_size is not None and written != expected_size:
                raise IOError(f"Short read for {rel_path}: expected {expected_size} bytes, got {written}")
            os.replace(tmp_path, dest)
            return "downloaded", written
        except Exception as exc:
            last_err = exc
            if tmp_path.exists():
                tmp_path.unlink()
            time.sleep(min(16, 2 ** attempt))

    raise RuntimeError(f"Failed to download {rel_path} from ModelScope: {last_err}")


def _download_modelscope(repo_id: str, target_dir: Path, allow_patterns: list[str], revision: str | None) -> None:
    """Download matching files from ModelScope using only the standard library REST API."""
    endpoint = os.environ.get("MODELSCOPE_ENDPOINT", "https://modelscope.cn").rstrip("/")
    rev = revision or "master"
    headers = {"User-Agent": "roboquiz-downloader/1.0"}
    token = os.environ.get("MODELSCOPE_API_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"

    matched_by_path: dict[str, dict] = {}
    errors: list[Exception] = []
    for root, recursive, optional in _ms_tree_queries(allow_patterns):
        try:
            entries = _ms_fetch_tree(endpoint, repo_id, rev, root, recursive, headers)
        except urllib.error.HTTPError as exc:
            if optional and exc.code == 404:
                continue
            errors.append(exc)
            continue
        except Exception as exc:
            if optional:
                errors.append(exc)
                continue
            raise

        for entry in entries:
            rel_path = entry["Path"]
            if any(_ms_matches_pattern(rel_path, pat) for pat in allow_patterns):
                matched_by_path.setdefault(rel_path, entry)

    if not matched_by_path:
        if errors:
            raise RuntimeError(f"ModelScope tree listing failed for {repo_id}@{rev}: {errors[0]}")
        raise SystemExit(
            f"No files matched allow_patterns={allow_patterns} in ModelScope dataset {repo_id}@{rev}"
        )

    matched_entries = [matched_by_path[p] for p in sorted(matched_by_path)]
    total_files = len(matched_entries)
    print(f"[download_data] ModelScope matched {total_files} files from {repo_id}@{rev}")

    lock = threading.Lock()
    downloaded = 0
    skipped = 0
    total_bytes = 0
    done = 0

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [
            pool.submit(_ms_download_entry, endpoint, repo_id, rev, target_dir, entry, headers)
            for entry in matched_entries
        ]
        for fut in as_completed(futures):
            status, nbytes = fut.result()
            with lock:
                done += 1
                total_bytes += nbytes
                if status == "downloaded":
                    downloaded += 1
                else:
                    skipped += 1
                if done % 50 == 0 or done == total_files:
                    print(
                        f"[download_data] Progress: {done}/{total_files} "
                        f"(downloaded={downloaded}, skipped={skipped}, {total_bytes / 1e6:.2f} MB)"
                    )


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
        choices=("assets", "eval_scenes", "eval", "train", "real_train", "ckpt_track2", "track1", "all"),
        default=["assets", "eval_scenes"],
        help="Dataset components to download (default: assets eval_scenes).",
    )
    parser.add_argument(
        "--tasks",
        nargs="*",
        default=None,
        help="Optional subset of task names for eval_scenes, eval, or real_train (e.g. build_tower or T1_ID1).",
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
    if (target_dir / "data/real_train").is_dir():
        print(f'  export ROBOQUIZ_REAL_TRAIN_DATA_ROOT="{target_dir / "data/real_train"}"')
    if (target_dir / "track1").is_dir():
        print("  # Track 1 reads $ROBOQUIZ_DATA_ROOT/track1; next: evaluation/track1_vlm/scripts/build_roboquiz600.py")
    anypos_v5 = target_dir / "ckpt/track2_acwm/anypos_clean2400_v5/final.pt"
    if anypos_v5.is_file():
        print(f'  export ROBOQUIZ_ANYPOS_CKPT="{anypos_v5}"')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
