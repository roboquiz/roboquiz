"""Attach independent execution source locks without changing the scene freeze."""

from __future__ import annotations

from copy import deepcopy
import hashlib
from functools import lru_cache
import json
from pathlib import Path
import re

from ..datapaths import contract, contracts_dir

REGISTRY_PATH = contract("id24.execution-locks.v1.json")
# OOD24 cases bind the same native locks as their task's ID24 cases.
OOD_REGISTRY_PATH = contract("ood24.execution-locks.v1.json")
# REC24 (failure recovery) cases also bind their task's ID1 native lock.
REC_REGISTRY_PATH = contract("rec24.execution-locks.v1.json")
REGISTRIES = {"unibench-id24-v1": (REGISTRY_PATH, 120), "unibench-ood24-v1": (OOD_REGISTRY_PATH, 360),
              "unibench-rec24-v1": (REC_REGISTRY_PATH, 115)}
SCHEMA = "agentbench.id24.execution-lock-registry.v1"
# Archived pipeline sources are data-package files; locks name them by their historical
# "src/agentbench/data/<relative>" location, which maps to contracts/<relative without "data/">.


def _archived(relative: str) -> Path:
    return contracts_dir() / relative.removeprefix("data/")


OVERLAY_MODULES = frozenset("robodojo_data_generation." + name for name in (
    "failure_semantics", "match_visible_memory", "match_visible_task_phase",
    "legacy_contact_evidence", "native_contact_observer",
))
FOLD_OVERLAY_SHA = "2bc9d7aeb7af45a803faddd4ec3d7e1946abd23a9f2b610e7b553f6997a7fa17"
FOLD_RESOURCE_NAMES = frozenset({"six_task_failure_semantics.v1.json", "stack_blocks_native.v1.json", "insert_key_raw_protocol.v1.json"})


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def case_contract_sha256(record: dict) -> str:
    """Hash the original case; attaching an execution lock is idempotent."""
    source = deepcopy(record)
    source["runtime"].pop("execution_lock", None)
    source["runtime"].pop("execution_registry", None)
    return _digest(source)


def _overlay_archive(overlay: dict, lock: dict) -> Path:
    """Resolve only the frozen single-module capsule, including installed wheels."""
    if not isinstance(overlay, dict) or set(overlay) != {
        "module", "original_path", "repo_relative_archive_path", "sha256"
    }:
        raise ValueError("id24_execution_overlay_schema_invalid")
    module, digest = overlay["module"], overlay["sha256"]
    if module not in OVERLAY_MODULES or not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ValueError("id24_execution_overlay_module_or_hash_invalid")
    original = Path(lock["pipeline_root"]) / "src" / Path(*module.split(".")).with_suffix(".py")
    if overlay["original_path"] != str(original):
        raise ValueError("id24_execution_overlay_original_path_invalid")
    relative = "data/id24_runtime_sources/" + digest + ".py"
    if module == "robodojo_data_generation.failure_semantics":
        if digest != FOLD_OVERLAY_SHA:
            raise ValueError("id24_execution_overlay_fold_version_invalid")
        relative = f"data/id24_runtime_sources/capsules/{digest}/src/robodojo_data_generation/failure_semantics.py"
    if overlay["repo_relative_archive_path"] != "src/agentbench/" + relative:
        raise ValueError("id24_execution_overlay_archive_path_invalid")
    archive = _archived(relative)
    if archive.is_symlink() or archive.resolve() != contracts_dir().resolve() / relative.removeprefix("data/"):
        raise ValueError("id24_execution_overlay_archive_path_escaped")
    if not archive.is_file() or hashlib.sha256(archive.read_bytes()).hexdigest() != digest:
        raise ValueError("id24_execution_overlay_archive_hash_mismatch")
    return archive.resolve()


def _overlay_resources(lock: dict) -> list[tuple[dict, Path]]:
    resources = lock.get("pipeline_overlay_resources", [])
    fold = next((row for row in lock.get("pipeline_module_overlays", []) if row["module"] == "robodojo_data_generation.failure_semantics"), None)
    if not isinstance(resources, list) or (not fold and resources) or (fold and len(resources) != 3):
        raise ValueError("id24_execution_overlay_resources_incomplete")
    result, names = [], set()
    for ref in resources:
        if not isinstance(ref, dict) or set(ref) != {"module", "original_path", "repo_relative_archive_path", "sha256"}:
            raise ValueError("id24_execution_overlay_resource_schema_invalid")
        name = Path(ref["original_path"]).name
        if ref["module"] != fold["module"] or name not in FOLD_RESOURCE_NAMES or name in names or ref["original_path"] != str(Path(lock["pipeline_root"]) / "configs/contracts" / name):
            raise ValueError("id24_execution_overlay_resource_path_invalid")
        names.add(name)
        relative = f"data/id24_runtime_sources/capsules/{FOLD_OVERLAY_SHA}/configs/contracts/{name}"
        if ref["repo_relative_archive_path"] != "src/agentbench/" + relative:
            raise ValueError("id24_execution_overlay_resource_path_invalid")
        path = _archived(relative)
        if path.is_symlink() or path.resolve() != contracts_dir().resolve() / relative.removeprefix("data/"):
            raise ValueError("id24_execution_overlay_resource_path_escaped")
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != ref["sha256"]:
            raise ValueError("id24_execution_overlay_resource_hash_mismatch")
        result.append((ref, path.resolve()))
    return result


def _validate_overlays(lock: dict, files: dict):
    overlays = lock.get("pipeline_module_overlays", [])
    if not isinstance(overlays, list):
        raise ValueError("id24_execution_overlay_list_invalid")
    modules, paths = set(), set()
    for overlay in overlays:
        _overlay_archive(overlay, lock)
        if overlay["module"] in modules or overlay["original_path"] in paths:
            raise ValueError("id24_execution_overlay_duplicate")
        modules.add(overlay["module"])
        paths.add(overlay["original_path"])
        matches = [files[key] for key in lock["source_file_ids"] if files[key]["path"] == overlay["original_path"]]
        if len(matches) != 1:
            raise ValueError("id24_execution_overlay_original_reference_missing")
    _overlay_resources(lock)


def load_execution_registry(path: str | Path | None = None) -> dict:
    payload = Path(path or REGISTRY_PATH).read_bytes()
    value = json.loads(payload)
    if value.get("schema") != SCHEMA or value.get("name") not in REGISTRIES:
        raise ValueError("id24_execution_registry_schema_invalid")
    from ..datapaths import manifest_sha256
    from .eval24_v3 import is_supplement
    registry = Path(path or REGISTRY_PATH)
    if is_supplement(registry):
        if (hashlib.sha256(payload).hexdigest() != manifest_sha256(registry)
                or set(value.get("cases", {})) != set(value.get("v3_members", {}))):
            raise ValueError("id24_execution_registry_supplement_changed")
    elif len(value.get("cases", {})) != REGISTRIES[value["name"]][1]:
        raise ValueError("id24_execution_registry_case_membership_invalid")
    if any(not key.startswith(value["name"] + "/") for key in value.get("cases", {})):
        raise ValueError("id24_execution_registry_case_release_invalid")
    for key, ref in value.get("files", {}).items():
        if _digest(ref) != key:
            raise ValueError("id24_execution_registry_file_reference_changed")
    for key, lock in value.get("locks", {}).items():
        if _digest(lock) != key:
            raise ValueError("id24_execution_registry_lock_changed")
        ids = lock["source_file_ids"] + [lock["simulator_python_id"]]
        if any(item not in value["files"] for item in ids):
            raise ValueError("id24_execution_registry_file_reference_missing")
        _validate_overlays(lock, value["files"])
    if any(lock.get("pipeline_module_overlays") for lock in value["locks"].values()):
        capsule = value.get("historical_source_capsule", {})
        relative = "data/id24_runtime_sources/provenance.json"
        provenance_path = _archived(relative)
        if (capsule.get("repo_relative_provenance_path") != "src/agentbench/" + relative
            or not provenance_path.is_file()
            or hashlib.sha256(provenance_path.read_bytes()).hexdigest() != capsule.get("provenance_sha256")):
            raise ValueError("id24_execution_overlay_provenance_unbound")
        provenance = json.loads(provenance_path.read_text())
        receipts = {(row["module"], row["original_path"], row["repo_relative_archive_path"], row["sha256"]) for row in provenance["files"] + provenance.get("resources", [])}
        for lock in value["locks"].values():
            for overlay in lock.get("pipeline_module_overlays", []) + lock.get("pipeline_overlay_resources", []):
                if tuple(overlay[key] for key in ("module", "original_path", "repo_relative_archive_path", "sha256")) not in receipts:
                    raise ValueError("id24_execution_overlay_provenance_missing")
    value["sha256"] = hashlib.sha256(payload).hexdigest()
    return value


@lru_cache(maxsize=2)
def _default_registry(path, modified_ns, size):
    # The cache key changes on a registry rewrite; consumers never mutate this
    # internal value. Expanded case locks below are always independent copies.
    return load_execution_registry(path)


def bind_execution_lock(record: dict, registry: dict | None = None) -> dict:
    """Return a copy of the exact frozen case with its matching source lock.

    A source lock is not physical qualification and does not authorize model
    calls. Unavailable/mismatched production dependencies remain explicit.
    """
    if registry is None:
        release = str(record.get("case_id", "")).split("/", 1)[0]
        from .eval24_v3 import supplement_path
        path = REGISTRIES.get(release, (REGISTRY_PATH, 0))[0]
        if path == REGISTRY_PATH:
            path = supplement_path("execution_locks", record) or path
        stat = path.stat()
        registry = _default_registry(str(path), stat.st_mtime_ns, stat.st_size)
    entry = registry.get("cases", {}).get(record.get("case_id"))
    if not entry or entry.get("case_contract_sha256") != case_contract_sha256(record):
        raise ValueError("id24_execution_registry_case_contract_mismatch")
    row = deepcopy(registry["locks"][entry["lock_id"]])
    if row.get("task_name") != record["task_name"]:
        raise ValueError("id24_execution_registry_task_mismatch")
    if row.get("status") != "source_lock_ready":
        raise ValueError("id24_execution_registry_source_blocked: " + "; ".join(row.get("blockers", [])))
    _validate_overlays(row, registry["files"])
    expected = record["runtime"].get("production", {}).get("pipeline_source", {}).get("python_source_files_sha256", {})
    for overlay in row.get("pipeline_module_overlays", []):
        relative = str(Path(overlay["original_path"]).relative_to(row["pipeline_root"]))
        if expected.get(relative) != overlay["sha256"]:
            raise ValueError("id24_execution_overlay_production_hash_mismatch")
    row["source_files"] = [deepcopy(registry["files"][key]) for key in row.pop("source_file_ids")]
    for overlay in row.get("pipeline_module_overlays", []):
        archive = _overlay_archive(overlay, row)
        ref = next(ref for ref in row["source_files"] if ref["path"] == overlay["original_path"])
        ref.update(original_path=ref["path"], original_sha256=ref["sha256"], original_bytes=ref.get("bytes"),
                   path=str(archive), sha256=overlay["sha256"], bytes=archive.stat().st_size,
                   repo_relative_archive_path=overlay["repo_relative_archive_path"], module=overlay["module"])
        overlay["archive_path"] = str(archive)
    for ref, path in _overlay_resources(row):
        row["source_files"].append(dict(path=str(path), sha256=ref["sha256"], bytes=path.stat().st_size,
                                        role="overlay_resource", module=ref["module"], origin_resource_path=ref["original_path"],
                                        repo_relative_archive_path=ref["repo_relative_archive_path"]))
        ref["archive_path"] = str(path)
    row["simulator_python"] = deepcopy(registry["files"][row.pop("simulator_python_id")])
    row["case_contract_sha256"] = entry["case_contract_sha256"]
    row["registry_lock_sha256"] = entry["lock_id"]
    result = deepcopy(record)
    result["runtime"]["execution_lock"] = row
    result["runtime"]["execution_registry"] = dict(
        schema=SCHEMA, sha256=registry.get("sha256"), case_contract_sha256=entry["case_contract_sha256"],
        lock_id=entry["lock_id"])
    return result
