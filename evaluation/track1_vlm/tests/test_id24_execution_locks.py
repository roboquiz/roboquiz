from copy import deepcopy
import json
from pathlib import Path
import shutil

import pytest

from agentbench.id24.execution_locks import (
    REGISTRY_PATH, _digest, bind_execution_lock, case_contract_sha256, load_execution_registry,
)
from agentbench.id24.eval24_v3 import supplement_path
from agentbench import datapaths

pytestmark = pytest.mark.needs_data


ROOT = Path(__file__).resolve().parents[1]


def fixtures():
    registry = load_execution_registry()
    manifest = json.loads((datapaths.contract("scenes/unibench-id24-v1.json")).read_text())
    return registry, manifest


def registry_for(record, registry):
    """Re-membered evaluation24 v3 cases bind the classify supplement."""
    path = supplement_path("execution_locks", record)
    return load_execution_registry(path) if path else registry


@pytest.mark.legacy_data
def test_execution_registry_binds_exact_120_cases_without_mutation():
    registry, manifest = fixtures()
    assert set(registry["cases"]) == {row["case_id"] for row in manifest["cases"]}
    members = 0
    for record in manifest["cases"]:
        registry = registry_for(record, fixtures()[0])
        members += "v3_members" in registry
        entry = registry["cases"][record["case_id"]]
        assert entry["case_contract_sha256"] == case_contract_sha256(record)
        if registry["locks"][entry["lock_id"]]["status"] != "source_lock_ready":
            with pytest.raises(ValueError, match="source_blocked"):
                bind_execution_lock(record, registry)
            continue
        bound = bind_execution_lock(record, registry)
        lock = bound["runtime"]["execution_lock"]
        assert lock["task_name"] == record["task_name"]
        assert lock["simulator_python"]["sha256"]
        assert "execution_lock" not in record["runtime"]
        assert case_contract_sha256(bound) == case_contract_sha256(record)
        assert bind_execution_lock(bound, registry) == bound
        assert any(row["path"] == record["runtime"]["task_source"]["path"] and
                   row["sha256"] == record["runtime"]["task_source"]["sha256"] for row in lock["source_files"])
    assert members == 5


@pytest.mark.legacy_data
def test_execution_registry_rejects_another_layout_or_instruction():
    registry, manifest = fixtures()
    for mutation in (lambda row: row.update(scene_seed=row["scene_seed"] + 1),
                     lambda row: row["instruction"].update(text="different instruction")):
        record = deepcopy(manifest["cases"][0])
        mutation(record)
        with pytest.raises(ValueError, match="contract_mismatch"):
            bind_execution_lock(record, registry)


@pytest.mark.legacy_data
def test_registry_internal_hash_rejects_modified_source_ref(tmp_path):
    registry = json.loads(REGISTRY_PATH.read_text())
    first = next(iter(registry["files"].values()))
    first["sha256"] = "0" * 64
    changed = tmp_path / "registry.json"
    changed.write_text(json.dumps(registry))
    with pytest.raises(ValueError, match="file_reference_changed"):
        load_execution_registry(changed)


@pytest.mark.legacy_data
def test_registry_does_not_turn_source_lock_into_physical_admission():
    registry, _ = fixtures()
    assert registry["model_calls"] == 0 and registry["simulator_started"] is False
    for lock in registry["locks"].values():
        assert lock["qualification"] == "source_bytes_only_no_simulator_or_policy_execution"
        assert "admission" not in lock


@pytest.mark.legacy_data
def test_historical_capsule_resolves_exact_production_bytes_and_retains_original_refs():
    registry, manifest = fixtures()
    assert all(lock["status"] == "source_lock_ready" for lock in registry["locks"].values())
    affected, replacements, unique = set(), 0, set()
    base = registry
    for record in manifest["cases"]:
        registry = registry_for(record, base)
        bound = bind_execution_lock(record, registry)
        original = registry["locks"][registry["cases"][record["case_id"]]["lock_id"]]
        lock = bound["runtime"]["execution_lock"]
        for overlay in lock.get("pipeline_module_overlays", []):
            affected.add(record["case_id"])
            replacements += 1
            unique.add(overlay["sha256"])
            ref = next(r for r in lock["source_files"] if r.get("original_path") == overlay["original_path"])
            source = next(registry["files"][key] for key in original["source_file_ids"] if registry["files"][key]["path"] == overlay["original_path"])
            assert source["path"] == ref["original_path"]
            assert source["sha256"] == ref["original_sha256"] != overlay["sha256"]
            assert ref["path"] == overlay["archive_path"]
            assert ref["sha256"] == overlay["sha256"]
            assert Path(ref["path"]).is_file()
            assert original["resolved_source_blockers"]
    assert (len(affected), replacements, len(unique)) == (13, 19, 7)


def _rewrite_overlay_registry(tmp_path, mutation, *, lock_mutation=None):
    registry = json.loads(REGISTRY_PATH.read_text())
    old, lock = next((key, value) for key, value in registry["locks"].items() if value.get("pipeline_module_overlays"))
    mutation(lock["pipeline_module_overlays"][0])
    if lock_mutation:
        lock_mutation(lock)
    new = _digest(lock)
    registry["locks"].pop(old)
    registry["locks"][new] = lock
    for case in registry["cases"].values():
        if case["lock_id"] == old:
            case["lock_id"] = new
    path = tmp_path / "registry.json"
    path.write_text(json.dumps(registry))
    return path, registry


@pytest.mark.parametrize("mutation,error", [
    (lambda row: row.update(module="unrelated.arbitrary_code"), "module_or_hash_invalid"),
    (lambda row: row.update(original_path="/outside/" + Path(row["original_path"]).name), "original_path_invalid"),
    (lambda row: row.update(repo_relative_archive_path="src/agentbench/data/id24_runtime_sources/../../outside.py"), "archive_path_invalid"),
])
@pytest.mark.legacy_data
def test_overlay_load_rejects_rehashed_module_or_path_substitution(tmp_path, mutation, error):
    path, _ = _rewrite_overlay_registry(tmp_path, mutation)
    with pytest.raises(ValueError, match=error):
        load_execution_registry(path)


@pytest.mark.legacy_data
def test_overlay_load_checks_archived_bytes_in_installed_package(tmp_path, monkeypatch):
    package = tmp_path / "data_root"
    target = package / "contracts/id24_runtime_sources"
    shutil.copytree(datapaths.contract("id24_runtime_sources"), target)
    _, manifest = fixtures()
    monkeypatch.setenv(datapaths.ENV, str(package))
    registry = load_execution_registry()
    case = next(row for row in manifest["cases"] if row["task_name"] == "pour_liquid_into_cup")
    bound = bind_execution_lock(case, registry)
    assert all(Path(row["archive_path"]).is_relative_to(package) for row in bound["runtime"]["execution_lock"]["pipeline_module_overlays"])
    changed = next(target.glob("*.py"))
    changed.write_bytes(changed.read_bytes() + b"\n# changed\n")
    with pytest.raises(ValueError, match="archive_hash_mismatch"):
        load_execution_registry()


@pytest.mark.legacy_data
def test_overlay_binding_cannot_use_another_case_historical_version(tmp_path):
    registry, manifest = fixtures()
    case = next(row for row in manifest["cases"] if row["task_name"] == "match_and_pick_from_conveyor" and row["layout_id"] == 1)
    other = next(row for row in manifest["cases"] if row["task_name"] == case["task_name"] and row["layout_id"] == 2)
    registry["cases"][case["case_id"]]["lock_id"] = registry["cases"][other["case_id"]]["lock_id"]
    with pytest.raises(ValueError, match="production_hash_mismatch"):
        bind_execution_lock(case, registry)


@pytest.mark.legacy_data
def test_fold_capsule_restores_the_three_file_relative_resources():
    from types import ModuleType
    registry, manifest = fixtures()
    case = next(row for row in manifest["cases"] if row["task_name"] == "fold_clothes" and row["layout_id"] == 0)
    lock = bind_execution_lock(case, registry)["runtime"]["execution_lock"]
    overlay = lock["pipeline_module_overlays"][0]
    module = ModuleType("test_fold_capsule_source")
    module.__file__ = overlay["archive_path"]
    exec(compile(Path(module.__file__).read_bytes(), module.__file__, "exec"), module.__dict__)
    actual = {str(module.SEMANTICS_CONTRACT_PATH), str(module.STACK_BLOCKS_NATIVE_CONTRACT_PATH), str(module.INSERT_KEY_CONTRACT_PATH)}
    assert actual == {row["archive_path"] for row in lock["pipeline_overlay_resources"]}
    for row in lock["pipeline_overlay_resources"]:
        assert json.loads(Path(row["archive_path"]).read_text())
        ref = next(ref for ref in lock["source_files"] if ref["path"] == row["archive_path"])
        assert ref["role"] == "overlay_resource"
        assert ref["origin_resource_path"] == row["original_path"]


@pytest.mark.legacy_data
def test_fold_capsule_resource_tampering_fails_load(tmp_path, monkeypatch):
    package = tmp_path / "data_root"
    target = package / "contracts/id24_runtime_sources"
    shutil.copytree(datapaths.contract("id24_runtime_sources"), target)
    monkeypatch.setenv(datapaths.ENV, str(package))
    load_execution_registry()
    resource = next((target / "capsules").rglob("six_task_failure_semantics.v1.json"))
    resource.write_text("{}")
    with pytest.raises(ValueError, match="resource_hash_mismatch"):
        load_execution_registry()
