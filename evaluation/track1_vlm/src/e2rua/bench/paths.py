"""Locations. Everything machine-specific lives in one machine file (``configs/machine.json``).

``configs/machine.example.json`` documents every key. The machine file is resolved from
``$E2RUA_MACHINE`` or ``configs/machine.json``; results go to ``$E2RUA_RESULTS``, the
machine file's ``results_root`` or ``./results`` (in that order).
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

from agentbench.datapaths import contract

REPO = Path(__file__).resolve().parents[3]
CONFIGS = REPO / "configs"
MODELS_DIR = CONFIGS / "models"
SUITE_DIR = CONFIGS / "suite"
RELEASES = ("unibench-id24-v1", "unibench-ood24-v1", "unibench-rec24-v1")
# scene release -> its manifest in the data package (byte-identical to the manifests of every paper result)
SCENES = {release: contract(f"scenes/{release}.json") for release in RELEASES}


def read_json(path, default=None):
    path = Path(path)
    if not path.is_file():
        return default
    return json.loads(path.read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, ensure_ascii=False, default=str) + "\n")
    os.replace(tmp, path)


def machine_path() -> Path:
    path = Path(os.environ.get("E2RUA_MACHINE") or CONFIGS / "machine.json").expanduser()
    return path if path.is_absolute() else REPO / path


@lru_cache(maxsize=1)
def machine() -> dict:
    """The machine file (``{}`` when absent: offline commands such as ``board`` still work)."""
    return read_json(machine_path(), {}) or {}


def _path(value):
    if not value:
        return None
    path = Path(value).expanduser()
    return path if path.is_absolute() else REPO / path


def results_root() -> Path:
    return _path(os.environ.get("E2RUA_RESULTS") or machine().get("results_root") or "results")


def paper_input(key, default=None):
    """Optional inputs that only rebuild the paper's own board from the original result store
    (``paper_inputs`` in the machine file). New models never need them."""
    value = (machine().get("paper_inputs") or {}).get(key, default)
    if isinstance(value, list):
        return [_path(v) for v in value]
    return _path(value) if isinstance(value, str) else value


# Results store: one place for every model's results.
STORE = results_root()
# Runs recorded before the store existed (indexed in place, never moved); none for a fresh install.
LEGACY_RUNS = _path(os.environ.get("E2RUA_LEGACY_RUNS") or paper_input("legacy_runs"))
