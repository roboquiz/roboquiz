"""Release identity failures must stop before a reset or model request."""
import copy
import hashlib
import json
from pathlib import Path

import pytest

from agentbench.id24.manifest import (
    EXPECTED_TASKS, ManifestError, RELEASE, SCHEMA, SOURCE,
    canonical_sha, load_manifest, resolve_cases, validate_manifest,
)
from agentbench import datapaths


def fixture_manifest(tmp_path):
    source = tmp_path / "episode_manifest.json"
    source.write_text(json.dumps({"instruction": "Put the object in the box."}))
    source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    instruction = "Put the object in the box."
    rows = []
    for task in sorted(EXPECTED_TASKS):
        for index in range(5):
            files = [{"path": str(source), "sha256": source_sha, "role": "instruction_source"}]
            rows.append({
                "task_name": task, "layout_id": index, "case_id": f"{RELEASE}/{task}/ID{index+1}",
                "split": "id", "source_directory": str(tmp_path), "payload_directory": str(tmp_path),
                "source_episode_id": f"source:{task}:{index}", "scene_seed": 2000+index,
                "manifest_sha256": source_sha, "layout_sha256": None,
                "instruction": {"text": instruction, "source_path": str(source), "field": "instruction",
                                "sha256": hashlib.sha256(instruction.encode()).hexdigest()},
                "files": files, "initial_state_slices": [],
                "initialization_sha256": canonical_sha({"files": files, "initial_state_slices": []}),
                "launch_eligible": False,
            })
    return {"schema": SCHEMA, "name": RELEASE, "split": "id", "cases": rows}


def test_complete_120_identities_and_distinct_native_seed(tmp_path):
    manifest = fixture_manifest(tmp_path)
    validate_manifest(manifest, verify_files=True)
    cases = resolve_cases(manifest)
    assert len(cases) == 120
    assert len({(c.task_name, c.layout_id) for c in cases}) == 120
    assert cases[0].source == SOURCE
    assert cases[0].reset_seed == 2000
    assert cases[0].layout_id == 0


@pytest.mark.parametrize("mutation", [
    lambda m: m["cases"].pop(),
    lambda m: m["cases"].__setitem__(1, copy.deepcopy(m["cases"][0])),
    lambda m: m["cases"][0].__setitem__("split", "ood"),
    lambda m: m["cases"][0].__setitem__("layout_id", True),
    lambda m: m["cases"][0].__setitem__("launch_eligible", True),
    lambda m: m["cases"][0]["instruction"].__setitem__("text", "Different instruction"),
    lambda m: m["cases"][0]["instruction"].__setitem__("source_path", "/unfrozen/authority.json"),
    lambda m: m["cases"][0]["files"][0].__setitem__("sha256", "z"*64),
])
def test_rejects_unfrozen_or_ambiguous_release(tmp_path, mutation):
    manifest = fixture_manifest(tmp_path)
    mutation(manifest)
    with pytest.raises(ManifestError):
        validate_manifest(manifest)


def test_rejects_source_drift_before_use(tmp_path):
    manifest = fixture_manifest(tmp_path)
    Path(manifest["cases"][0]["instruction"]["source_path"]).write_text('{"instruction":"tampered"}')
    with pytest.raises(ManifestError, match="Changed frozen dependency"):
        validate_manifest(manifest, verify_files=True)


def test_rejects_unbound_embedded_truth(tmp_path):
    manifest = fixture_manifest(tmp_path)
    manifest["cases"][0]["source_documents"] = {"layout.json": {"target": "blue"}}
    with pytest.raises(ManifestError, match="Unbound private source document"):
        validate_manifest(manifest)


def test_load_exposes_release_sha_without_remote_mount(tmp_path):
    path = tmp_path / "scenes.json"
    path.write_text(json.dumps(fixture_manifest(tmp_path)))
    loaded = load_manifest(path)
    assert loaded["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.legacy_data
def test_checked_in_id_release_is_complete_and_private():
    path = datapaths.contract("scenes/unibench-id24-v1.json")
    if not path.exists():
        pytest.skip("source freeze still running")
    manifest = load_manifest(path)
    assert len(resolve_cases(manifest)) == 120
    assert manifest["private_evaluator_input"] is True
    assert all(row["launch_eligible"] is False for row in manifest["cases"])
    conveyor = [row for row in manifest["cases"] if row["task_name"] == "match_and_pick_from_conveyor"]
    assert all(row["layout_sha256"] is None and row["semantic_task_name"] is None for row in conveyor)
    pack = [row for row in manifest["cases"] if row["task_name"] == "pack_mixed_objects_into_box_v1"]
    assert all(row["instruction"]["source_path"].endswith("/CASE.json") for row in pack)
    assert "/frozen_pack_small_main_eval_20261022_v4/" in pack[-1]["runtime"]["task_source"]["path"]


@pytest.mark.legacy_data
@pytest.mark.needs_data
def test_case_scoring_and_fold_source_bindings_do_not_use_audit_sample_defaults():
    path = datapaths.contract("scenes/unibench-id24-v1.json")
    manifest = load_manifest(path)
    for row in manifest["cases"]:
        if row["task_name"] == "arrange_largest_number":
            count = row["source_documents"]["scene_manifest.json"]["digit_count"]
            assert row["scoring"]["score_levels_0_100"] == (
                [0, 5, 15, 30, 100] if count == 4 else [0, 5, 15, 25, 40, 100]
            )
        if row["task_name"] == "fold_clothes":
            actual = row["runtime"]["task_source"]
            assert actual["path"] == row["source_facts"]["fold_program"]["binding"]["native_task_path"]
            assert actual["sha256"] == row["source_facts"]["fold_program"]["binding"]["native_task_sha256"]
            assert not row["runtime"]["missing_source_paths"]
        if row["scoring"]["kind"] == "terminal_success_only":
            assert row["scoring"]["score_levels_0_100"] is None


def scoped_missing_fixture(tmp_path):
    m=fixture_manifest(tmp_path)
    row=m['cases'][-1]
    row['files'].append({'path':str(tmp_path/'missing-input.json'),'sha256':'a'*64,'role':'input'})
    row['initialization_sha256']=canonical_sha({'files':row['files'],'initial_state_slices':[]})
    return m

def test_selected_scope_preserves_valid_files_despite_unselected_missing_dependency(tmp_path):
    m=scoped_missing_fixture(tmp_path)
    validate_manifest(m,verify_files=True,case_ids={m['cases'][0]['case_id']})
    with pytest.raises(ManifestError,match='Missing frozen dependency'):
        validate_manifest(m,verify_files=True)
    with pytest.raises(ManifestError,match='Missing frozen dependency'):
        validate_manifest(m,verify_files=True,case_ids={m['cases'][-1]['case_id']})

def test_scoped_validation_still_rejects_unselected_schema_corruption(tmp_path):
    m=scoped_missing_fixture(tmp_path);m['cases'][-1]['instruction']['text']='tampered'
    with pytest.raises(ManifestError,match='Instruction digest mismatch'):
        validate_manifest(m,verify_files=True,case_ids={m['cases'][0]['case_id']})

def test_scoped_validation_rejects_unknown_selection(tmp_path):
    with pytest.raises(ManifestError,match='Selected case outside'):
        validate_manifest(fixture_manifest(tmp_path),verify_files=True,case_ids={'outside/release'})
