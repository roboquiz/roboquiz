"""Load only the pinned GPT-as-Policy compatibility bundle."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from .storage import file_sha, fingerprint, read_json


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def verify_vendor(root: Path | None = None) -> dict:
    root = root or project_root()
    manifest = read_json(root / "vendor/PROVENANCE.json")
    declared = {row["path"] for row in manifest["files"]}
    actual = {
        str(path.relative_to(root))
        for path in (root / "vendor").rglob("*")
        if path.is_file()
        and path.name != "PROVENANCE.json"
        and not any(part in ("__pycache__", ".pytest_cache") for part in path.parts)
    }
    if len(declared) != len(manifest["files"]) or actual != declared:
        raise ValueError("Pinned dependency inventory changed")
    for row in manifest["files"]:
        path = root / row["path"]
        if (
            not path.resolve().is_relative_to((root / "vendor").resolve())
            or path.is_symlink()
            or not path.is_file()
            or file_sha(path) != row["sha256"]
        ):
            raise ValueError(f"Pinned dependency changed: {row['path']}")
    return manifest


def coordinator_sha(root: Path | None = None) -> str:
    root = root or project_root()
    paths = list((root / "src").rglob("*.py")) + list((root / "scripts").glob("*.sh"))
    return fingerprint({str(p.relative_to(root)): file_sha(p) for p in sorted(paths)})


def load(module: str):
    root = project_root() / "vendor/gpt_as_policy"
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    existing = sys.modules.get(module)
    if existing is not None:
        path = Path(existing.__file__).resolve()
        if not path.is_relative_to(root.resolve()):
            raise RuntimeError("Another harness/scorer package is already imported")
    result = importlib.import_module(module)
    if not Path(result.__file__).resolve().is_relative_to(root.resolve()):
        raise RuntimeError("Compatibility module came from an unpinned location")
    return result
