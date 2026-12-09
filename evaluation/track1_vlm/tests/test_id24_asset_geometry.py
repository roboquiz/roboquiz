"""Physical source identity and scoped aliases; no simulator or model calls."""

import copy
import json
from pathlib import Path

import pytest

from agentbench.geometry import center
from agentbench.grading_equivalence import asset_context_receipt, asset_names, scoring_context
from agentbench.id24 import asset_geometry as subject
from agentbench.storage import file_sha, fingerprint, read_json, case_digest
from agentbench import datapaths

pytestmark = pytest.mark.needs_data

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="module")
def cases():
    return read_json(datapaths.contract("scenes/unibench-id24-v1.json"))["cases"]


def snapshot_metadata(case):
    """Synthetic shape of the documented native metadata loader, test only."""
    table = subject._case(case)
    keyed = {(subject._asset(r["asset_id"], case)["kind"], subject._asset(r["asset_id"], case)["category"], subject._asset(r["asset_id"], case)["category_idx"]): r for r in table["assets"]}
    rows = {}
    for obj in table["objects"]:
        if obj["kind"] not in subject.KINDS:
            continue
        key = obj["kind"], obj["category"], obj["category_idx"]
        row = keyed[key]
        asset = subject._asset(row["asset_id"], case)
        metadata = {k: copy.deepcopy(asset["metadata"].get(k, {})) for k in ("geometry", "active", "passive")}
        metadata["model_id"] = obj["category_idx"]
        desc = asset["description_source"]
        if desc["present"]:
            text = desc["document"].get("description", [])
            metadata["description"] = ([text] if text else []) if isinstance(text, str) else text
        config = {k: copy.deepcopy(v) for k, v in obj.items() if k != "kind"}
        config["usd_path"] = row["asset_path"]
        rows[obj["label"]] = {"kind": obj["kind"], "instance_config": config, "metadata": metadata}
    return rows


def test_every_case_has_its_own_source_bounds_and_no_reset_claim(cases):
    assert len(cases) == 120
    used = set()
    for case in cases:
        compiled = subject.compile_case_geometry(case)
        used.update((a["kind"], a["category"], a["category_idx"]) for a in compiled["assets"])  # two mugs share a file
        assert compiled["assets"] and compiled["receipt"]["files_verified"] is False
        for asset in compiled["assets"]:
            assert asset["status"] == "official_metadata_aligned_bbox"
        bound = subject.bind_snapshot_assets(case, snapshot_metadata(case), verified_receipt=compiled["receipt"] | {"files_verified": True})
        assert bound["objects"] or case["task_name"] == "match_and_pick_from_conveyor"
    assert len(subject._registry()["assets"]) == len(used)     # every registered asset belongs to some case


@pytest.mark.legacy_data
def test_new7_uses_frozen_asset_root_and_pack_scale_is_applied_once(cases):
    case = next(c for c in cases if c["task_name"] == "clear_keyboard_then_close_laptop")
    compiled = subject.compile_case_geometry(case)
    assert compiled["receipt"]["asset_root"] == case["runtime"]["production_episode_binding"]["asset_root"]
    assert any(a["category"] == "laptop" for a in compiled["assets"])
    pack = next(c for c in cases if c["task_name"] == "pack_mixed_objects_into_box_v1")
    table = subject._case(pack)
    obj = next(o for o in table["objects"] if o["kind"] == "Rigid")
    asset = next(a for a in subject.compile_case_geometry(pack)["assets"] if (a["kind"], a["category"], a["category_idx"]) == (obj["kind"], obj["category"], obj["category_idx"]))
    actual = center(asset, obj["scale"], [0, 0, 0, 1, 0, 0, 0])
    assert actual == [(a + b) / 2 * s for a, b, s in zip(asset["local_bbox_min"], asset["local_bbox_max"], obj["scale"])]


def test_case_mutation_or_old_table_cannot_rebind_assets(cases, tmp_path):
    case = copy.deepcopy(cases[0]); case["layout_id"] = 33
    with pytest.raises(ValueError, match="case_contract_changed"):
        subject.compile_case_geometry(case)
    path = tmp_path / "old.json"; path.write_text('{"assets":[]}')
    with pytest.raises(ValueError, match="frozen_id24"):
        subject.validate_registry_path(path)


@pytest.mark.parametrize("field", ["usd_path", "scale", "category_idx", "metadata", "description"])
def test_actual_snapshot_cannot_substitute_asset_scale_or_metadata(cases, field):
    case = next(c for c in cases if c["task_name"] == "imitate_sorting_sequence")
    rows = snapshot_metadata(case)
    label = next(k for k, v in rows.items() if v["instance_config"]["category"] == "garage")
    if field == "metadata": rows[label]["metadata"]["geometry"]["aligned_bbox"]["vertices"][0][0] += 1
    elif field == "description": rows[label]["metadata"]["description"] = ["unbound animal"]
    elif field == "scale": rows[label]["instance_config"][field] = [9, 9, 9]
    elif field == "category_idx": rows[label]["instance_config"][field] = 9999
    else: rows[label]["instance_config"][field] = "/some/other/object.usdz"
    receipt = subject.compile_case_geometry(case)["receipt"] | {"files_verified": True}
    with pytest.raises(ValueError, match="id24_snapshot"):
        subject.bind_snapshot_assets(case, rows, verified_receipt=receipt)


def test_snapshot_accepts_native_loader_env_parent_segments(cases):
    """Legacy global_configs builds OBJECTS_PATH from root/env/../Assets."""
    from agentbench.id24.runtime import NEW7

    checked = 0
    for case in cases:
        if case["task_name"] in NEW7:
            continue
        table = subject._case(case)
        native_root = str(Path(table["asset_root"]).parent)
        rows = snapshot_metadata(case)
        for actual in rows.values():
            config = actual["instance_config"]
            suffix = config["usd_path"].removeprefix(table["asset_root"])
            assert suffix.startswith("/Object/RoboDojo/")
            config["usd_path"] = native_root + "/env/../Assets" + suffix
        receipt = subject.compile_case_geometry(case)["receipt"] | {"files_verified": True}
        result = subject.bind_snapshot_assets(case, rows, verified_receipt=receipt)
        assert set(result["objects"]) == set(rows)
        checked += 1
    assert checked == 85


@pytest.mark.parametrize("changed", ["other_root", "other_asset", "relative", "missing"])
def test_snapshot_path_normalization_cannot_change_asset_identity(cases, changed):
    case = next(c for c in cases if c["task_name"] == "arrange_largest_number")
    rows = snapshot_metadata(case)
    config = next(iter(rows.values()))["instance_config"]
    original = config["usd_path"]
    if changed == "other_root":
        config["usd_path"] = "/another_root/env/../Assets" + original.split("/Assets", 1)[1]
    elif changed == "other_asset":
        config["usd_path"] = original + "/../other.usd"
    elif changed == "relative":
        config["usd_path"] = original.lstrip("/")
    else:
        config.pop("usd_path")
    receipt = subject.compile_case_geometry(case)["receipt"] | {"files_verified": True}
    with pytest.raises(ValueError, match="snapshot_loaded_usd_changed"):
        subject.bind_snapshot_assets(case, rows, verified_receipt=receipt)


def test_verify_reads_real_bytes_and_rejects_metadata_change(tmp_path, monkeypatch):
    root = tmp_path / "Assets"
    folder = root / "Object/RoboDojo/Rigid/test/00000"; folder.mkdir(parents=True)
    usd = folder / "object.usdz"; usd.write_bytes(b"synthetic geometry")
    metadata = {"geometry": {"aligned_bbox": {"vertices": [[x, y, z] for x in (0, 2) for y in (0, 4) for z in (0, 6)]}}}
    path = folder / "metadata.json"; path.write_text(json.dumps(metadata))
    record = {"case_id": "fixture", "runtime": {"production_episode_binding": {"asset_root": str(root)}}}
    asset = {"kind": "Rigid", "category": "test", "category_idx": 0, "asset_sha256": file_sha(usd), "metadata_sha256": file_sha(path), "metadata": metadata, "metadata_fingerprint": fingerprint(metadata), "local_bbox_min": [0, 0, 0], "local_bbox_max": [2, 4, 6], "description_source": {"present": False}}
    case = {"case_id": "fixture", "case_contract_sha256": case_digest(record), "asset_root": str(root), "assets": [{"asset_id": "test", "asset_path": str(usd), "metadata_path": str(path), "description_path": str(folder / "description.json")}]}
    monkeypatch.setattr(subject, "_registry", lambda: {"cases": [case], "assets": {"test": asset}})
    assert subject.verify_case_assets(record)["files_verified"]
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="source_bytes_changed:metadata_path"):
        subject.verify_case_assets(record)


def test_scoped_v3_alias_uses_same_usd_but_never_another_case_animal(cases):
    items = []
    for index in (0, 1):
        case = next(c for c in cases if c["task_name"] == "imitate_sorting_sequence" and c["layout_id"] == index)
        receipt = subject.compile_case_geometry(case)["receipt"] | {"files_verified": True}
        bound = subject.bind_snapshot_assets(case, snapshot_metadata(case), verified_receipt=receipt)
        proof = subject.build_asset_context(case, bound, snapshot_sha256="a" * 64, bindings_sha256="b" * 64)
        item = {"task_name": case["task_name"], "layout_id": index, "truth_mode": "runtime", "truth_status": "verified", "provenance": {"case_contract_sha256": case_digest(case)}, "initial_truth_provenance": {"mode": "runtime", "status": "verified", "snapshot_sha256": "a" * 64, "bindings_sha256": "b" * 64, "id24_asset_context": proof}}
        assert asset_context_receipt(item)["registered"]
        items.append(item)
    with scoring_context(items[0]):
        assert "bunny figurine" in asset_names("imitate_sorting_sequence", "figurine")
        assert "plush monkey" not in asset_names("imitate_sorting_sequence", "figurine")
    with scoring_context(items[1]):
        assert "plush monkey" in asset_names("imitate_sorting_sequence", "figurine")
        assert "bunny figurine" not in asset_names("imitate_sorting_sequence", "figurine")
    wrong = copy.deepcopy(items[0]); wrong["initial_truth_provenance"]["id24_asset_context"] = items[1]["initial_truth_provenance"]["id24_asset_context"]
    assert not asset_context_receipt(wrong)["registered"]
