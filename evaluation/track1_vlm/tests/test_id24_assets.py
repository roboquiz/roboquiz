import importlib
from pathlib import Path
import sys

import pytest

from agentbench.id24.runtime import ID24RuntimeError
from agentbench.runtime.id24_assets import bind_new7_asset_environment, verify_new7_asset_resolver
from agentbench.runtime.server import install_layout_mapping
from agentbench.storage import file_sha, read_json, write_new


NATIVE_SOURCE = '''import os
ASSETS_PATH = os.path.realpath(os.environ.get("ROBODOJO_ASSET_ROOT", "/incorrect/default/Assets"))
OBJECTS_PATH = os.path.join(ASSETS_PATH, "Object", "RoboDojo")
ROBOTS_PATH = os.path.join(ASSETS_PATH, "Robots")
USD_PATH = os.environ.get("ROBODOJO_USD_ASSET_PREFIX") or None
'''


def assets_case(tmp_path):
    root = tmp_path / "episode"
    native = tmp_path / "native"
    assets = tmp_path / "original-production-assets"
    assets.mkdir()
    package = native / "env"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    source = package / "global_configs.py"
    source.write_text(NATIVE_SOURCE)
    runtime = tmp_path / "runtime_lock.json"
    write_new(runtime, dict(asset_root=str(assets), repo_root=str(native)))
    descriptor = dict(path=str(runtime), sha256=file_sha(runtime))
    record = dict(case_id="unibench-id24-v1/set_button_colors/ID1", runtime=dict(
        runtime_lock=descriptor, production_episode_binding=dict(
            asset_root=str(assets), runtime_lock=str(runtime), runtime_lock_sha256=descriptor["sha256"])))
    binding = dict(family="new7", case_id=record["case_id"], binding_sha256="binding", execution_lock=dict(
        native_root=str(native), source_files=[dict(path=str(source), sha256=file_sha(source))]))
    layout = root / "private/id24_native_layout.json"
    write_new(layout, {"Articulation": {"SpringButton": []}})
    case = dict(id24_record=record, id24_runtime=dict(binding=binding),
                layout_path=str(layout), layout_sha256=file_sha(layout), native_seed=123)
    return case, root, native, assets


@pytest.fixture
def clean_native_globals(monkeypatch):
    names = [name for name in sys.modules if name == "env" or name.startswith("env.")]
    original = {name: sys.modules[name] for name in names}
    for name in names:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.delenv("ROBODOJO_ASSET_ROOT", raising=False)
    monkeypatch.delenv("ROBODOJO_USD_ASSET_PREFIX", raising=False)
    yield
    for name in list(sys.modules):
        if name == "env" or name.startswith("env."):
            sys.modules.pop(name)
    sys.modules.update(original)


def test_production_asset_root_reaches_native_globals_and_absolute_layout(tmp_path, monkeypatch, clean_native_globals):
    case, root, native, assets = assets_case(tmp_path)
    assert not (native / "Assets").exists()
    monkeypatch.setenv("ROBODOJO_ASSET_ROOT", "/unrelated/inherited/root")
    monkeypatch.setenv("ROBODOJO_USD_ASSET_PREFIX", "/unbound/cdn/rewrite")
    receipt = bind_new7_asset_environment(case)
    monkeypatch.syspath_prepend(str(native))
    module = verify_new7_asset_resolver(case, root)
    assert module.ASSETS_PATH == str(assets) and module.USD_PATH is None
    assert module.OBJECTS_PATH == str(assets / "Object/RoboDojo")
    assert receipt["production_runtime_lock"]["sha256"]
    class SeedManager:
        config = {"seed": 123}
    install_layout_mapping(SeedManager, case, Path(case["layout_path"]))
    seeds = SeedManager()
    seeds.init_eval()
    assert seeds.seed_info == {123: {"scene_layout": case["layout_path"]}}
    assert Path(seeds.seed_info[123]["scene_layout"]).is_absolute()
    assert read_json(root / "private/id24_asset_root_readback.json")["before_environment_construction"]


@pytest.mark.parametrize("change", ["root", "lock", "source", "layout"])
def test_asset_roots_and_resolver_sources_cannot_drift(tmp_path, clean_native_globals, change):
    case, root, native, assets = assets_case(tmp_path)
    if change == "root": case["id24_record"]["runtime"]["production_episode_binding"]["asset_root"] = str(native)
    elif change == "lock": Path(case["id24_record"]["runtime"]["runtime_lock"]["path"]).write_text("{}")
    elif change == "source": (native / "env/global_configs.py").write_text("# different resolver")
    else: case["layout_path"] = "relative/layout.json"
    with pytest.raises(ID24RuntimeError, match="asset"):
        bind_new7_asset_environment(case)
    assert not (root / "private/id24_asset_root_binding.json").exists()


def test_asset_binding_cannot_replace_already_imported_native_resolver(tmp_path, monkeypatch, clean_native_globals):
    case, root, native, assets = assets_case(tmp_path)
    monkeypatch.syspath_prepend(str(native))
    importlib.import_module("env.global_configs")
    with pytest.raises(ID24RuntimeError, match="resolver_already_imported"):
        bind_new7_asset_environment(case)


def test_native_readback_rejects_a_resolver_that_ignored_bound_assets(tmp_path, monkeypatch, clean_native_globals):
    case, root, native, assets = assets_case(tmp_path)
    bind_new7_asset_environment(case)
    monkeypatch.syspath_prepend(str(native))
    module = importlib.import_module("env.global_configs")
    module.ASSETS_PATH = str(native / "Assets")
    with pytest.raises(ID24RuntimeError, match="resolver_readback_mismatch"):
        verify_new7_asset_resolver(case, root)
