"""Episode directory, manifest, instruction, and portable asset helpers for tasks."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any


def sha256_file(path: str | Path) -> str:
    """Return lowercase hex SHA-256 digest of ``path``."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_episode_json(directory: Path, filename: str) -> dict[str, Any]:
    """Read a JSON object from ``directory / filename`` or return ``{}`` if absent."""
    path = directory / filename
    if path.is_file():
        return json.loads(path.read_text())
    return {}


def resolve_episode_dir(env: Any, env_idx: int) -> Path | None:
    """Resolve the active episode directory for ``env_idx``, or ``None`` if unavailable."""
    paths = getattr(env, "evaluation_episode_dirs", None)
    if paths is not None:
        return Path(paths[env_idx])

    single = os.environ.get("SINGLE_LAYOUT") or os.environ.get("ROBOQUIZ_LAYOUT_PATH") or os.environ.get("ROBOEXAM_LAYOUT_PATH")
    if single and getattr(env, "num_envs", 1) == 1:
        candidate = Path(single)
        if not candidate.is_dir():
            return candidate.parent

    seed_manager = getattr(env, "seed_manager", None)
    if seed_manager is None:
        return None

    seed = None
    if hasattr(env, "get_env_seed"):
        try:
            seed = env.get_env_seed(env_idx)
        except Exception:
            seed = None
    if seed is None:
        seeds = getattr(env, "env_seeds", None)
        if seeds is not None and env_idx < len(seeds):
            seed = seeds[env_idx]

    seed_info = getattr(seed_manager, "seed_info", None) or {}
    info = seed_info.get(seed)
    if info and info.get("scene_layout"):
        return Path(info["scene_layout"]).parent
    return None


def resolve_episode_instruction(ep_dir: Path | None, default: str) -> str:
    """Return episode-specific instruction from manifest overlays, falling back to ``default``."""
    if ep_dir is not None:
        for filename in (
            "delivery_case.json",
            "evaluation_entry.v1.json",
            "scene_manifest.json",
            "episode_manifest.json",
        ):
            data = read_episode_json(ep_dir, filename)
            instr = data.get("instruction")
            if isinstance(instr, str) and instr.strip():
                return instr
    return default


def resolve_assets_subpath(asset_ref_path: str | Path, assets_root: str | Path) -> Path:
    """Resolve an asset file reference against ``assets_root`` when ``/Assets/`` appears."""
    raw_str = str(asset_ref_path)
    if "/Assets/" in raw_str:
        rel = raw_str.split("/Assets/", 1)[1]
        candidate = Path(assets_root) / rel
        if candidate.is_file():
            return candidate
    direct = Path(raw_str)
    if direct.is_file():
        return direct
    raise FileNotFoundError(f"Unable to resolve asset file {raw_str!r} under ASSETS_PATH={assets_root!r}")
