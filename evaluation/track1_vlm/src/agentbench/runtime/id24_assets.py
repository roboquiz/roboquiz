"""Select the scene owner's frozen asset root before native imports."""
from __future__ import annotations

import importlib
import inspect
import os
from pathlib import Path
import sys

from ..id24.runtime import ID24RuntimeError
from ..storage import file_sha, read_json, write_new


def new7_asset_description(record, binding):
    if binding.get("family") != "new7" or binding.get("case_id") != record.get("case_id"):
        raise ID24RuntimeError("id24_asset_case_binding_invalid")
    production = record["runtime"].get("production_episode_binding", {})
    root = production.get("asset_root")
    if not isinstance(root, str) or not Path(root).is_absolute() or not Path(root).is_dir():
        raise ID24RuntimeError("id24_production_asset_root_missing")
    source_lock = record["runtime"].get("runtime_lock", {})
    if (source_lock.get("path") != production.get("runtime_lock")
        or source_lock.get("sha256") != production.get("runtime_lock_sha256")
        or file_sha(source_lock["path"]) != source_lock["sha256"]):
        raise ID24RuntimeError("id24_asset_runtime_lock_changed")
    original = read_json(source_lock["path"])
    if (original.get("asset_root") != root
        or original.get("repo_root") != binding["execution_lock"]["native_root"]):
        raise ID24RuntimeError("id24_asset_root_differs_from_production_lock")
    config = Path(binding["execution_lock"]["native_root"]) / "env/global_configs.py"
    refs = [row for row in binding["execution_lock"]["source_files"] if row["path"] == str(config)]
    if len(refs) != 1 or file_sha(config) != refs[0]["sha256"]:
        raise ID24RuntimeError("id24_asset_native_resolver_source_unbound")
    if "ROBODOJO_ASSET_ROOT" not in config.read_text():
        raise ID24RuntimeError("id24_native_asset_root_hook_unavailable")
    return dict(asset_root=root, resolved_asset_root=str(Path(root).resolve()),
                native_resolver=dict(path=str(config), sha256=refs[0]["sha256"]),
                production_runtime_lock=dict(path=source_lock["path"], sha256=source_lock["sha256"]))


def bind_new7_asset_environment(case):
    """Use the owner's original environment hook in this owned process only."""
    binding = case["id24_runtime"]["binding"]
    description = new7_asset_description(case["id24_record"], binding)
    if "env.global_configs" in sys.modules:
        raise ID24RuntimeError("id24_asset_resolver_already_imported")
    layout = Path(case["layout_path"])
    if not layout.is_absolute() or not layout.is_file() or file_sha(layout) != case["layout_sha256"]:
        raise ID24RuntimeError("id24_asset_layout_not_absolute_and_bound")
    os.environ["ROBODOJO_ASSET_ROOT"] = description["asset_root"]
    # The production entry sets only ROBODOJO_ASSET_ROOT. An inherited USD CDN
    # rewrite prefix has no production binding and must not leak into this case.
    os.environ.pop("ROBODOJO_USD_ASSET_PREFIX", None)
    receipt = dict(schema="agentbench.id24.native-asset-root.v1", case_id=binding["case_id"],
                   binding_sha256=binding["binding_sha256"], **description,
                   environment_hook="ROBODOJO_ASSET_ROOT", usd_asset_prefix=None,
                   scene_layout=str(layout), scene_layout_sha256=case["layout_sha256"],
                   owner_checkout_modified=False)
    write_new(layout.parent / "id24_asset_root_binding.json", receipt)
    return receipt


def verify_new7_asset_resolver(case, root):
    """Read back the native globals before any environment is constructed."""
    description = new7_asset_description(case["id24_record"], case["id24_runtime"]["binding"])
    receipt = read_json(Path(root) / "private/id24_asset_root_binding.json")
    module = importlib.import_module("env.global_configs")
    if (Path(inspect.getsourcefile(module)).resolve() != Path(description["native_resolver"]["path"]).resolve()
        or receipt.get("binding_sha256") != case["id24_runtime"]["binding"]["binding_sha256"]
        or receipt.get("asset_root") != description["asset_root"]
        or getattr(module, "ASSETS_PATH", None) != description["resolved_asset_root"]
        or getattr(module, "OBJECTS_PATH", None) != str(Path(description["resolved_asset_root"]) / "Object/RoboDojo")
        or getattr(module, "ROBOTS_PATH", None) != str(Path(description["resolved_asset_root"]) / "Robots")
        or getattr(module, "USD_PATH", "unavailable") is not None):
        raise ID24RuntimeError("id24_native_asset_resolver_readback_mismatch")
    write_new(Path(root) / "private/id24_asset_root_readback.json", dict(
        schema="agentbench.id24.native-asset-root-readback.v1", case_id=case["id24_record"]["case_id"],
        ASSETS_PATH=module.ASSETS_PATH, OBJECTS_PATH=module.OBJECTS_PATH, ROBOTS_PATH=module.ROBOTS_PATH,
        USD_PATH=module.USD_PATH, before_environment_construction=True))
    return module
