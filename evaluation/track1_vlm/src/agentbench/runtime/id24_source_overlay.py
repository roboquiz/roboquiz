"""Case-bound imports of exact historical pipeline source files.

Only explicit module names in a verified execution lock are intercepted. The
owner checkout remains untouched; code executes directly from the archived
bytes without reading or writing bytecode caches. This is a single-case process
binding, not a mechanism for changing modules in a running simulator.
"""
from __future__ import annotations

import ast
from copy import deepcopy
import hashlib
import importlib.abc
import importlib.util
from pathlib import Path
import re
import sys

from ..id24.runtime import ID24RuntimeError

PREFIX = "robodojo_data_generation."
ARCHIVE_PREFIX = "src/agentbench/data/id24_runtime_sources/"
SCHEMA = "agentbench.id24.pipeline-source-overlays.v1"
CAPSULE_MODULE = PREFIX + "failure_semantics"
CAPSULE_SHA = "2bc9d7aeb7af45a803faddd4ec3d7e1946abd23a9f2b610e7b553f6997a7fa17"
CAPSULE_RESOURCES = frozenset({
    "configs/contracts/six_task_failure_semantics.v1.json",
    "configs/contracts/stack_blocks_native.v1.json",
    "configs/contracts/insert_key_raw_protocol.v1.json",
})


def _sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _archive_root():
    # The data package's archive; never trust a caller's arbitrary path as a replacement source directory.
    from ..datapaths import contract
    return contract("id24_runtime_sources").resolve()


def _capsule(row):
    return row["module"] == CAPSULE_MODULE and row["sha256"] == CAPSULE_SHA


def _checked_resources(row, resources):
    """Verify the exact three paths evaluated by the original source bytes."""
    root = Path(row["archive_path"]).parents[2]
    actual = {item["archive_path"] for item in resources}
    if not _capsule(row) or actual != {str(root / name) for name in CAPSULE_RESOURCES}:
        raise ID24RuntimeError("id24_overlay_capsule_resources_unbound")
    for item in resources:
        path = Path(item["archive_path"])
        if path.is_symlink() or path.resolve() != path:
            raise ID24RuntimeError("id24_overlay_resource_path_escaped")
        try:
            payload = path.read_bytes()
        except OSError as error:
            raise ID24RuntimeError("id24_overlay_resource_unavailable") from error
        if hashlib.sha256(payload).hexdigest() != item["sha256"]:
            raise ID24RuntimeError("id24_overlay_resource_changed")


def _checked_bytes(row, resources=()):
    path = Path(row["archive_path"])
    try:
        payload = path.read_bytes()
    except OSError as error:
        raise ID24RuntimeError("id24_overlay_archive_unavailable:" + row["module"]) from error
    if hashlib.sha256(payload).hexdigest() != row["sha256"]:
        raise ID24RuntimeError("id24_overlay_archive_changed:" + row["module"])
    try:
        tree = ast.parse(payload, filename=str(path))
    except (SyntaxError, UnicodeError, ValueError) as error:
        raise ID24RuntimeError("id24_overlay_source_invalid:" + row["module"]) from error
    # The one reviewed source capsule retains the genuine source/resource tree.
    # Every other file-relative dependency remains unsupported; never spoof
    # __file__ to point at a different owner checkout.
    if any(isinstance(node, ast.Name) and node.id in {"__file__", "__path__"}
           or isinstance(node, ast.Constant) and node.value in {"__file__", "__path__"}
           for node in ast.walk(tree)):
        if not _capsule(row):
            raise ID24RuntimeError("id24_overlay_file_relative_resources_unsupported:" + row["module"])
        _checked_resources(row, resources)
    return payload


def _validate_resources(lock, overlays, *, verify_files):
    resources = lock.get("pipeline_overlay_resources", [])
    if not isinstance(resources, list):
        raise ID24RuntimeError("id24_overlay_resources_invalid")
    modules = {row["module"]: row for row in overlays if _capsule(row)}
    grouped = {name: [] for name in modules}
    expected_names = set()
    for item in resources:
        if not isinstance(item, dict) or set(item) != {
            "module", "original_path", "repo_relative_archive_path", "sha256", "archive_path"
        } or item["module"] not in modules or not _sha(item["sha256"]):
            raise ID24RuntimeError("id24_overlay_resource_descriptor_invalid")
        row = modules[item["module"]]
        root = Path(row["archive_path"]).parents[2]
        names = [name for name in CAPSULE_RESOURCES if item["original_path"] == str(Path(lock["pipeline_root"]) / name)]
        if len(names) != 1:
            raise ID24RuntimeError("id24_overlay_resource_original_path_invalid")
        name = names[0]
        if (name in expected_names or item["archive_path"] != str(root / name)
            or item["repo_relative_archive_path"] != ARCHIVE_PREFIX + f"capsules/{row['sha256']}/" + name):
            raise ID24RuntimeError("id24_overlay_resource_archive_path_invalid")
        expected_names.add(name)
        refs = [ref for ref in lock["source_files"] if ref.get("path") == item["archive_path"]]
        if (len(refs) != 1 or refs[0].get("role") != "overlay_resource"
            or refs[0].get("origin_resource_path") != item["original_path"]
            or refs[0].get("sha256") != item["sha256"]
            or refs[0].get("repo_relative_archive_path") != item["repo_relative_archive_path"]):
            raise ID24RuntimeError("id24_overlay_resource_source_reference_mismatch")
        grouped[item["module"]].append(deepcopy(item))
    for module, row in modules.items():
        if len(grouped[module]) != 3:
            raise ID24RuntimeError("id24_overlay_capsule_resources_unbound")
        if verify_files:
            _checked_resources(row, grouped[module])
    return grouped


def validate_pipeline_overlays(binding, *, verify_files=False):
    """Validate both overlay->source reference and source reference->overlay."""
    lock = binding.get("execution_lock") or {}
    overlays = lock.get("pipeline_module_overlays", [])
    refs = lock.get("source_files", [])
    if not isinstance(overlays, list) or not isinstance(refs, list):
        raise ID24RuntimeError("id24_overlay_contract_invalid")
    pipeline = Path(lock.get("pipeline_root", ""))
    if overlays and not pipeline.is_absolute():
        raise ID24RuntimeError("id24_overlay_pipeline_root_invalid")
    validated, names, originals, archives = [], set(), set(), set()
    for overlay in overlays:
        if not isinstance(overlay, dict) or set(overlay) != {
            "module", "original_path", "repo_relative_archive_path", "sha256", "archive_path"
        }:
            raise ID24RuntimeError("id24_overlay_descriptor_invalid")
        fullname, digest = overlay["module"], overlay["sha256"]
        if (not isinstance(fullname, str) or not fullname.startswith(PREFIX)
            or any(not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", part) for part in fullname.split("."))
            or fullname.endswith(".__init__") or not _sha(digest)):
            raise ID24RuntimeError("id24_overlay_module_or_digest_invalid")
        expected_original = pipeline / "src" / (fullname.replace(".", "/") + ".py")
        relative = (f"capsules/{digest}/src/robodojo_data_generation/failure_semantics.py"
                    if _capsule(overlay) else digest + ".py")
        expected_relative = ARCHIVE_PREFIX + relative
        expected_archive = _archive_root() / relative
        if (overlay["original_path"] != str(expected_original)
            or overlay["repo_relative_archive_path"] != expected_relative
            or overlay["archive_path"] != str(expected_archive)):
            raise ID24RuntimeError("id24_overlay_module_path_mismatch:" + fullname)
        if fullname in names or overlay["original_path"] in originals or overlay["archive_path"] in archives:
            raise ID24RuntimeError("id24_overlay_duplicate_binding")
        names.add(fullname)
        originals.add(overlay["original_path"])
        archives.add(overlay["archive_path"])
        matched = [r for r in refs if r.get("original_path") == overlay["original_path"]]
        if (len(matched) != 1
            or any(matched[0].get(key) != overlay[value] for key, value in (
                ("path", "archive_path"), ("sha256", "sha256"), ("module", "module"),
                ("repo_relative_archive_path", "repo_relative_archive_path")))
            or not _sha(matched[0].get("original_sha256"))
            or type(matched[0].get("original_bytes")) is not int or matched[0]["original_bytes"] < 0
            or any(r.get("path") == overlay["original_path"] for r in refs)):
            raise ID24RuntimeError("id24_overlay_source_reference_mismatch:" + fullname)
        validated.append(deepcopy(overlay))
    resources = _validate_resources(lock, validated, verify_files=verify_files)
    resource_paths = {row["archive_path"] for rows in resources.values() for row in rows}
    if verify_files:
        for row in validated:
            payload = _checked_bytes(row, resources.get(row["module"], []))
            ref = next(ref for ref in refs if ref.get("path") == row["archive_path"])
            if ref.get("bytes") != len(payload):
                raise ID24RuntimeError("id24_overlay_source_size_mismatch:" + row["module"])
    for ref in refs:
        if (ref.get("original_path") is not None and ref["original_path"] not in originals
            or ref.get("module") is not None and ref.get("path") not in archives | resource_paths
            or ref.get("repo_relative_archive_path") is not None and ref.get("path") not in archives | resource_paths
            or ref.get("origin_resource_path") is not None and ref.get("path") not in resource_paths):
            raise ID24RuntimeError("id24_overlay_unmapped_source_reference")
    return validated


def locked_pipeline_module_source(binding, fullname):
    """Return the effective locked file for one owner module, including overlays."""
    overlays = validate_pipeline_overlays(binding)
    by_name = {row["module"]: row for row in overlays}
    lock = binding["execution_lock"]
    path = (by_name[fullname]["archive_path"] if fullname in by_name else
            str(Path(lock["pipeline_root"]) / "src" / (fullname.replace(".", "/") + ".py")))
    matched = [row for row in lock["source_files"] if row.get("path") == path]
    if not fullname.startswith(PREFIX) or len(matched) != 1:
        raise ID24RuntimeError("id24_pipeline_module_source_unbound:" + fullname)
    return deepcopy(matched[0])


class _ArchiveLoader(importlib.abc.Loader):
    def __init__(self, row, identity, resources):
        self.row, self.identity = deepcopy(row), deepcopy(identity)
        self.resources = deepcopy(resources)

    def create_module(self, spec):
        return None

    def get_filename(self, fullname):
        if fullname != self.row["module"]:
            raise ID24RuntimeError("id24_overlay_loader_module_mismatch")
        return self.row["archive_path"]

    def get_source(self, fullname):
        self.get_filename(fullname)
        return importlib.util.decode_source(_checked_bytes(self.row, self.resources))

    def exec_module(self, module):
        fullname = module.__name__
        filename = self.get_filename(fullname)
        if module.__spec__.name != fullname or module.__spec__.origin != filename:
            raise ID24RuntimeError("id24_overlay_loaded_spec_mismatch")
        payload = _checked_bytes(self.row, self.resources)
        module.__agentbench_id24_source_overlay__ = {**self.identity, **deepcopy(self.row)}
        exec(compile(payload, filename, "exec", dont_inherit=True), module.__dict__)


class _CaseOverlayFinder(importlib.abc.MetaPathFinder):
    def __init__(self, binding, overlays):
        self.identity = {key: binding[key] for key in ("case_id", "binding_sha256")}
        self.rows = {row["module"]: deepcopy(row) for row in overlays}
        self.resources = _validate_resources(binding["execution_lock"], overlays, verify_files=True)
        self.receipt = dict(schema=SCHEMA, **self.identity, overlays=deepcopy(overlays),
                            resources=deepcopy(binding["execution_lock"].get("pipeline_overlay_resources", [])),
                            source_policy="exact_archived_bytes_no_owner_checkout_mutation")

    def find_spec(self, fullname, path=None, target=None):
        row = self.rows.get(fullname)
        if row is None:
            return None
        if target is not None:
            raise ID24RuntimeError("id24_overlay_module_reload_forbidden:" + fullname)
        return importlib.util.spec_from_file_location(
            fullname, row["archive_path"], loader=_ArchiveLoader(row, self.identity, self.resources.get(fullname, [])))


def install_pipeline_overlays(binding, source_receipt):
    """Install before all owner imports in the dedicated one-case process."""
    if (source_receipt.get("status") not in {"sources_verified", "admitted"}
        or any(source_receipt.get(key) != binding.get(key) for key in ("case_id", "binding_sha256"))):
        raise ID24RuntimeError("id24_overlay_verified_sources_required")
    # Even a case with no overrides must not inherit another case's finder.
    if any(isinstance(finder, _CaseOverlayFinder) for finder in sys.meta_path):
        raise ID24RuntimeError("id24_overlay_process_already_bound")
    overlays = validate_pipeline_overlays(binding, verify_files=True)
    if not overlays:
        return None
    if any(name == PREFIX[:-1] or name.startswith(PREFIX) for name in sys.modules):
        raise ID24RuntimeError("id24_overlay_owner_modules_already_loaded")
    finder = _CaseOverlayFinder(binding, overlays)
    sys.meta_path.insert(0, finder)
    return finder
