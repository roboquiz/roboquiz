"""Where the benchmark data package lives.

Scene manifests, execution locks, asset geometry, calibration tables, case inputs and the probe bank are not part of
the code repository: they ship as one data package that is downloaded to a directory of the user's choice::

    <data root>/
      MANIFEST.json   relative path -> sha256 and size of every file in the package
      contracts/      engine tables (scene manifests under contracts/scenes/)
      scenes/         case inputs (layouts, recordings, assets)
      runtime/        native task sources bound to the cases
      vqa/bank/       the post-episode probe bank

The data root is ``$E2RUA_DATA``, else ``data_root`` of the machine file (``$E2RUA_MACHINE`` or
``configs/machine.json``), else ``$ROBOQUIZ_DATA_ROOT/track1`` (inside RoboQuiz), else ``data/`` in the checkout.
Relative paths inside the package resolve against it. Importing this module never touches the data; a missing
package is reported when a file is first needed.

Inside RoboQuiz the scenes are the shared evaluation episodes under ``$ROBOQUIZ_DATA_ROOT`` and the simulator is
RoboQuiz's ``simulator/`` (``simulator_root``).
"""

from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ENV = "E2RUA_DATA"
MANIFEST = "MANIFEST.json"


class DataMissing(FileNotFoundError):
    """A file of the data package is not where the configured data root says it is."""


def _machine_value(key):
    path = Path(os.environ.get("E2RUA_MACHINE") or REPO / "configs/machine.json").expanduser()
    path = path if path.is_absolute() else REPO / path
    try:
        return json.loads(path.read_text()).get(key)
    except (OSError, ValueError, AttributeError):
        return None


def _machine_data_root():
    return _machine_value("data_root")


def env(name):
    """``$ROBOQUIZ_<name>``; the pre-release ``ROBOEXAM_<name>`` spelling is still read as a fallback."""
    return os.environ.get("ROBOQUIZ_" + name) or os.environ.get("ROBOEXAM_" + name)


def roboquiz_data_root() -> Path | None:
    """``$ROBOQUIZ_DATA_ROOT``, else ``roboquiz_data_root`` of the machine file: the shared RoboQuiz data root
    (``Assets/``, ``eval_scenes/``, ``data/eval/`` and this track's ``track1/`` as downloaded from the Hub)."""
    value = env("DATA_ROOT") or _machine_value("roboquiz_data_root") or _machine_value("roboexam_data_root")
    return Path(value).expanduser() if value else None


def assets_root() -> Path | None:
    """``$ROBOQUIZ_ASSETS_DIR``, else ``Assets/`` under the shared data root: the simulator's object assets."""
    value = env("ASSETS_DIR")
    if value:
        return Path(value).expanduser()
    shared = roboquiz_data_root()
    return shared / "Assets" if shared is not None and (shared / "Assets").is_dir() else None


def data_root() -> Path:
    shared = roboquiz_data_root()
    value = (os.environ.get(ENV) or _machine_data_root()
             or (str(shared / "track1") if shared is not None else None) or "data")
    path = Path(value).expanduser()
    return path if path.is_absolute() else REPO / path


def simulator_root() -> Path:
    """RoboQuiz's ``simulator/``: ``$ROBOQUIZ_SIMULATOR_ROOT``, else ``simulator_root`` of the machine file, else
    ``simulator/`` of the RoboQuiz checkout this track lives in (``evaluation/track1_vlm`` -> ``../../simulator``)."""
    value = env("SIMULATOR_ROOT") or _machine_value("simulator_root")
    path = Path(value).expanduser() if value else REPO.parents[1] / "simulator"
    return path if path.is_absolute() else REPO / path


# Roots whose absolute location differs between machines. Digests that must agree everywhere (the case contract
# digest the shipped calibration, VQA and qualification tables are keyed by) are taken over values in which these
# prefixes are replaced by their names, so the same files give the same digest under any directory.
PORTABLE_ROOTS = (("${TRACK1_DATA}", "data_root"), ("${ROBOQUIZ_ASSETS_DIR}", "assets_root"),
                  ("${ROBOQUIZ_SIMULATOR_ROOT}", "simulator_root"), ("${ROBOQUIZ_DATA_ROOT}", "roboquiz_data_root"))
_ROOT_ENV = ("E2RUA_DATA", "E2RUA_MACHINE", "ROBOQUIZ_DATA_ROOT", "ROBOEXAM_DATA_ROOT", "ROBOQUIZ_ASSETS_DIR",
             "ROBOEXAM_ASSETS_DIR", "ROBOQUIZ_SIMULATOR_ROOT", "ROBOEXAM_SIMULATOR_ROOT")


@lru_cache(maxsize=8)
def _portable_prefixes(_key):
    pairs = set()
    for token, name in PORTABLE_ROOTS:
        root = globals()[name]()
        if root is None:
            continue
        for form in (Path(root).expanduser().absolute(), Path(root).expanduser().resolve()):
            if str(form) != "/":
                pairs.add((str(form).rstrip("/"), token))
    return tuple(sorted(pairs, key=lambda pair: (-len(pair[0]), pair[1])))


def portable_prefixes():
    """(absolute prefix, name) pairs of this machine's roots, longest first (both as given and resolved)."""
    machine = Path(os.environ.get("E2RUA_MACHINE") or REPO / "configs/machine.json")
    try:
        stamp = machine.stat().st_mtime_ns
    except OSError:
        stamp = None
    return _portable_prefixes(tuple(os.environ.get(k) for k in _ROOT_ENV) + (stamp,))


def portable(value, prefixes=None):
    """Copy of ``value`` with every string under one of this machine's roots rewritten as ``${ROOT}/relative``."""
    prefixes = portable_prefixes() if prefixes is None else prefixes
    if isinstance(value, dict):
        return {k: portable(v, prefixes) for k, v in value.items()}
    if isinstance(value, list):
        return [portable(v, prefixes) for v in value]
    if isinstance(value, str) and value.startswith("/"):
        for prefix, token in prefixes:
            if value == prefix or value.startswith(prefix + "/"):
                return token + value[len(prefix):]
    return value


def contracts_dir() -> Path:
    return data_root() / "contracts"


def contract(name: str) -> Path:
    """An engine table of the data package (``contracts/<name>``)."""
    return contracts_dir() / name


def resolve(path) -> Path:
    """A path recorded in the data package: relative paths are under the data root, absolute ones stay."""
    path = Path(path)
    return path if path.is_absolute() else data_root() / path


def require(path) -> Path:
    path = Path(path)
    if not path.exists():
        raise DataMissing(f"{path} not found: download the e2RUA data package and set {ENV} "
                          f"(or data_root in the machine file); current data root: {data_root()}")
    return path


@lru_cache(maxsize=2)
def _manifest(path, modified_ns, size):
    return json.loads(Path(path).read_text())


def manifest() -> dict | None:
    """``MANIFEST.json`` of the data root, or None when there is none."""
    path = data_root() / MANIFEST
    try:
        stat = path.stat()
    except OSError:
        return None
    return _manifest(str(path), stat.st_mtime_ns, stat.st_size)


def manifest_sha256(path) -> str | None:
    """The sha256 that ``MANIFEST.json`` records for ``path`` (a file under the data root), else None."""
    value = manifest()
    if value is None:
        return None
    root = data_root()
    try:
        relative = Path(path).relative_to(root).as_posix()
    except ValueError:
        try:
            relative = Path(path).resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            return None
    entry = (value.get("files") or {}).get(relative)
    return entry.get("sha256") if isinstance(entry, dict) else None


def pinned_file(path) -> bool:
    """True when ``path`` exists and matches the sha256 that ``MANIFEST.json`` records for it."""
    digest = manifest_sha256(path)
    return digest is not None and Path(path).is_file() and file_sha256(path) == digest


@lru_cache(maxsize=64)
def _file_sha256(path, modified_ns, size):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def file_sha256(path) -> str:
    stat = Path(path).stat()
    return _file_sha256(str(path), stat.st_mtime_ns, stat.st_size)
