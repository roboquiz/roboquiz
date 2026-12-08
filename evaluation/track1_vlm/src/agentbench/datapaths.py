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
``configs/machine.json``), else ``$ROBOEXAM_DATA_ROOT/track1`` (inside RoboExam), else ``data/`` in the checkout.
Relative paths inside the package resolve against it. Importing this module never touches the data; a missing
package is reported when a file is first needed.

Inside RoboExam the scenes are the shared evaluation episodes under ``$ROBOEXAM_DATA_ROOT`` and the simulator is
RoboExam's ``simulator/`` (``simulator_root``).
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


def roboexam_data_root() -> Path | None:
    """``$ROBOQUIZ_DATA_ROOT`` / ``$ROBOEXAM_DATA_ROOT``: shared evaluation data root."""
    value = (
        os.environ.get("ROBOQUIZ_DATA_ROOT")
        or os.environ.get("ROBOEXAM_DATA_ROOT")
        or _machine_value("roboquiz_data_root")
        or _machine_value("roboexam_data_root")
    )
    return Path(value).expanduser() if value else None


def data_root() -> Path:
    shared = roboexam_data_root()
    value = (os.environ.get(ENV) or _machine_data_root()
             or (str(shared / "track1") if shared is not None else None) or "data")
    path = Path(value).expanduser()
    return path if path.is_absolute() else REPO / path


def simulator_root() -> Path:
    """RoboExam's ``simulator/``: ``$ROBOEXAM_SIMULATOR_ROOT``, else ``simulator_root`` of the machine file, else
    ``simulator/`` of the RoboExam checkout this track lives in (``evaluation/track1_vlm`` -> ``../../simulator``)."""
    value = os.environ.get("ROBOQUIZ_SIMULATOR_ROOT") or os.environ.get("ROBOEXAM_SIMULATOR_ROOT") or _machine_value("simulator_root")
    path = Path(value).expanduser() if value else REPO.parents[1] / "simulator"
    return path if path.is_absolute() else REPO / path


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
