from copy import deepcopy
import hashlib
import importlib
import inspect
from pathlib import Path
import sys
from types import ModuleType

import pytest

from agentbench.id24.runtime import ID24RuntimeError, resolve_runtime, verify_runtime_sources
from agentbench.runtime import id24_source_overlay as overlays
from test_id24_runtime import locked
from agentbench import datapaths


@pytest.fixture(autouse=True)
def isolated_pipeline_imports(monkeypatch):
    original = {name: value for name, value in sys.modules.items()
                if name == overlays.PREFIX[:-1] or name.startswith(overlays.PREFIX)}
    for name in original:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    yield
    for name in list(sys.modules):
        if name == overlays.PREFIX[:-1] or name.startswith(overlays.PREFIX):
            sys.modules.pop(name)
    sys.modules.update(original)


def overlay_fixture(tmp_path, monkeypatch, payload=None):
    record, _, _ = locked(tmp_path)
    lock = record["runtime"]["execution_lock"]
    package = Path(lock["pipeline_root"]) / "src/robodojo_data_generation"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    original = package / "fixture.py"
    current = b"VALUE = 'current owner source'\n"
    original.write_bytes(current)
    (package / "sibling.py").write_text("VALUE = 'untouched sibling'\n")
    payload = payload or b"from .sibling import VALUE as SIBLING\nVALUE = 'historical source'\ndef read():\n    return VALUE\n"
    digest = hashlib.sha256(payload).hexdigest()
    root = tmp_path / "archives"
    root.mkdir()
    archive = root / (digest + ".py")
    archive.write_bytes(payload)
    monkeypatch.setattr(overlays, "_archive_root", lambda: root)
    monkeypatch.syspath_prepend(str(package.parent))
    descriptor = dict(module=overlays.PREFIX + "fixture", original_path=str(original),
                      repo_relative_archive_path=overlays.ARCHIVE_PREFIX + digest + ".py",
                      archive_path=str(archive), sha256=digest)
    lock["pipeline_module_overlays"] = [descriptor]
    lock["source_files"].append(dict(path=str(archive), sha256=digest, bytes=len(payload),
        role="runtime_source", module=descriptor["module"], original_path=str(original),
        original_sha256=hashlib.sha256(current).hexdigest(), original_bytes=len(current),
        repo_relative_archive_path=descriptor["repo_relative_archive_path"]))
    return record, original, archive


def test_loader_imports_only_exact_archived_module_and_preserves_owner_files(tmp_path, monkeypatch):
    record, original, archive = overlay_fixture(tmp_path, monkeypatch)
    binding = resolve_runtime(record)
    receipt = verify_runtime_sources(binding)
    assert receipt["pipeline_module_overlays_sha256"]
    before = original.read_bytes()
    finder = overlays.install_pipeline_overlays(binding, receipt)
    module = importlib.import_module(overlays.PREFIX + "fixture")
    assert module.read() == "historical source" and module.SIBLING == "untouched sibling"
    assert Path(module.__file__) == archive and Path(inspect.getsourcefile(module.read)) == archive
    assert module.__agentbench_id24_source_overlay__["case_id"] == binding["case_id"]
    assert finder.find_spec("json") is None
    assert original.read_bytes() == before and not (archive.parent / "__pycache__").exists()
    selected = overlays.locked_pipeline_module_source(binding, module.__name__)
    assert selected["path"] == str(archive) and selected["original_path"] == str(original)
    with pytest.raises(ID24RuntimeError, match="reload_forbidden"):
        importlib.reload(module)


@pytest.mark.parametrize("change", ["module", "original_path", "archive_path", "sha256", "unmapped_ref", "ref_module"])
def test_inconsistent_overlay_mapping_is_rejected_before_import(tmp_path, monkeypatch, change):
    record, _, _ = overlay_fixture(tmp_path, monkeypatch)
    lock = record["runtime"]["execution_lock"]
    row = lock["pipeline_module_overlays"][0]
    if change == "module": row["module"] = overlays.PREFIX + "other"
    elif change == "original_path": row["original_path"] = str(tmp_path / "unrelated.py")
    elif change == "archive_path": row["archive_path"] = str(tmp_path / "outside.py")
    elif change == "sha256": row["sha256"] = "0" * 64
    elif change == "unmapped_ref": lock["pipeline_module_overlays"] = []
    else: lock["source_files"][-1]["module"] = overlays.PREFIX + "other"
    with pytest.raises(ID24RuntimeError, match="overlay"):
        verify_runtime_sources(resolve_runtime(record))
    assert overlays.PREFIX + "fixture" not in sys.modules


def test_loader_rechecks_hash_after_admission_and_does_not_execute_changed_source(tmp_path, monkeypatch):
    record, _, archive = overlay_fixture(tmp_path, monkeypatch)
    binding = resolve_runtime(record)
    overlays.install_pipeline_overlays(binding, verify_runtime_sources(binding))
    archive.write_text("raise AssertionError('must never execute')\n")
    with pytest.raises(ID24RuntimeError, match="archive_changed"):
        importlib.import_module(overlays.PREFIX + "fixture")
    assert overlays.PREFIX + "fixture" not in sys.modules


def test_arbitrary_file_relative_resources_are_not_relocated(tmp_path, monkeypatch):
    record, _, _ = overlay_fixture(tmp_path, monkeypatch, b"from pathlib import Path\nROOT = Path(__file__).parent\n")
    with pytest.raises(ID24RuntimeError, match="file_relative_resources_unsupported"):
        verify_runtime_sources(resolve_runtime(record))


def test_existing_pipeline_module_cannot_be_replaced_in_a_live_process(tmp_path, monkeypatch):
    record, _, _ = overlay_fixture(tmp_path, monkeypatch)
    binding = resolve_runtime(record)
    monkeypatch.setitem(sys.modules, overlays.PREFIX + "fixture", ModuleType(overlays.PREFIX + "fixture"))
    with pytest.raises(ID24RuntimeError, match="owner_modules_already_loaded"):
        overlays.install_pipeline_overlays(binding, verify_runtime_sources(binding))


def test_normal_cases_install_nothing_and_cases_cannot_share_an_overlay_process(tmp_path, monkeypatch):
    ordinary, binding, _ = locked(tmp_path / "ordinary")
    before = list(sys.meta_path)
    assert overlays.install_pipeline_overlays(binding, verify_runtime_sources(binding)) is None
    assert sys.meta_path == before
    record, _, _ = overlay_fixture(tmp_path / "overlay", monkeypatch)
    first = resolve_runtime(record)
    overlays.install_pipeline_overlays(first, verify_runtime_sources(first))
    record["case_id"] = record["case_id"].replace("ID1", "ID2")
    second = resolve_runtime(record)
    with pytest.raises(ID24RuntimeError, match="process_already_bound"):
        overlays.install_pipeline_overlays(second, verify_runtime_sources(second))
    with pytest.raises(ID24RuntimeError, match="process_already_bound"):
        overlays.install_pipeline_overlays(binding, verify_runtime_sources(binding))


def test_overlay_install_requires_verified_case_binding(tmp_path, monkeypatch):
    record, _, _ = overlay_fixture(tmp_path, monkeypatch)
    binding = resolve_runtime(record)
    receipt = verify_runtime_sources(binding)
    receipt["case_id"] = "another-case"
    with pytest.raises(ID24RuntimeError, match="verified_sources_required"):
        overlays.install_pipeline_overlays(binding, receipt)


def _real_fold_binding():
    from agentbench.id24.execution_locks import bind_execution_lock
    from agentbench.id24.manifest import load_manifest

    manifest = load_manifest(datapaths.contract("scenes/unibench-id24-v1.json"))
    case = next(c for c in manifest["cases"] if c["task_name"] == "fold_clothes" and c["layout_id"] == 0)
    return resolve_runtime(bind_execution_lock(case))


@pytest.mark.legacy_data
@pytest.mark.needs_data
def test_real_historical_failure_semantics_uses_its_real_capsule_resources(monkeypatch):
    binding = _real_fold_binding()
    rows = overlays.validate_pipeline_overlays(binding, verify_files=True)
    assert len(rows) == 1 and rows[0]["module"] == overlays.CAPSULE_MODULE
    # Only the package namespace is synthetic; the module and all three JSON
    # contracts are the exact recovered production bytes and normal loaders.
    parent = ModuleType(overlays.PREFIX[:-1])
    parent.__path__ = []
    finder = overlays._CaseOverlayFinder(binding, rows)
    monkeypatch.setitem(sys.modules, parent.__name__, parent)
    sys.meta_path.insert(0, finder)
    module = importlib.import_module(overlays.CAPSULE_MODULE)
    assert Path(module.__file__) == Path(rows[0]["archive_path"])
    root = Path(module.__file__).resolve().parents[2]
    assert module.SEMANTICS_CONTRACT_PATH == root / "configs/contracts/six_task_failure_semantics.v1.json"
    assert module.STACK_BLOCKS_NATIVE_CONTRACT_PATH == root / "configs/contracts/stack_blocks_native.v1.json"
    assert module.INSERT_KEY_CONTRACT_PATH == root / "configs/contracts/insert_key_raw_protocol.v1.json"
    assert module.load_failure_semantics()["contract_id"] == module.SEMANTICS_CONTRACT_ID
    assert module.load_stack_blocks_native_contract()["contract_id"] == module.STACK_BLOCKS_NATIVE_CONTRACT_ID
    assert module.load_insert_key_contract()["contract_id"] == module.INSERT_KEY_CONTRACT_ID


@pytest.mark.legacy_data
@pytest.mark.needs_data
@pytest.mark.parametrize("change", ["missing", "unbound", "path", "sha"])
def test_capsule_resources_are_mandatory_and_exact(change):
    binding = _real_fold_binding()
    lock = binding["execution_lock"]
    if change == "missing": lock["pipeline_overlay_resources"].pop()
    elif change == "unbound": lock["source_files"] = [r for r in lock["source_files"] if r.get("role") != "overlay_resource"]
    elif change == "path": lock["pipeline_overlay_resources"][0]["archive_path"] += ".other"
    else: lock["pipeline_overlay_resources"][0]["sha256"] = "0" * 64
    with pytest.raises(ID24RuntimeError, match="overlay"):
        overlays.validate_pipeline_overlays(binding, verify_files=True)
