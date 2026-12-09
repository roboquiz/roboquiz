"""evaluation24 v3: model wording table, classify ID members and result selection."""

import copy
import json
from pathlib import Path

import pytest

from agentbench.id24 import eval24_v3 as v3
from agentbench.id24.asset_geometry import registry_path
from agentbench.id24.case_calibration import table_path
from agentbench.id24.execution_locks import bind_execution_lock
from agentbench.id24.final_selection import select
from agentbench.id24.instructions import model_instruction, scene_bound_instruction
from agentbench.id24.manifest import load_manifest
from agentbench.id24.questions import case_program
from agentbench.storage import fingerprint, read_json, case_digest
from agentbench import datapaths

pytestmark = pytest.mark.needs_data

ROOT = Path(__file__).resolve().parents[1]
REWORDED = {"arrange_largest_number", "clear_keyboard_then_close_laptop", "find_category_outlier",
            "hold_button_until_cue", "hold_water_mug", "mirror_pair_layout", "place_between_references",
            "set_button_colors"}


@pytest.fixture(scope="module")
def manifests():
    return (load_manifest(datapaths.contract("scenes/unibench-id24-v1.json")),
            load_manifest(datapaths.contract("scenes/unibench-ood24-v1.json")))


def cases(manifests):
    return [c for m in manifests for c in m["cases"]]


@pytest.mark.legacy_data
def test_table_covers_exactly_the_reworded_scenes_and_binds_each_contract(manifests):
    table = v3.instruction_table()
    assert table["revised_cases"] == len(table["cases"]) == 169
    by_id = {c["case_id"]: c for c in cases(manifests)}
    for case_id, row in table["cases"].items():
        case = by_id[case_id]
        task = case["task_name"]
        assert task in REWORDED or (case_id.split("/")[2].startswith("ID") and
                                    task in {"play_stacking_toy", "classify_objects_by_language"})
        assert row["case_contract_sha256"] == case_digest(case)
        assert row["scene_instruction"] == case["instruction"]["text"]
    assert sum(1 for c in cases(manifests) if c["task_name"] in REWORDED) == 160


def test_model_sees_v3_text_while_scene_text_and_untouched_receipts_stay(manifests):
    for case in cases(manifests):
        row = v3.revised_instruction(case)
        receipt = model_instruction(case)
        assert scene_bound_instruction(case) == (case["instruction"].get("raw_episode_instruction")
                                                 or case["instruction"]["text"])
        if row is None:
            assert receipt["rule"] != v3.RULE
            continue
        assert receipt["text"] == row["text"] and receipt["rule"] == v3.RULE and receipt["changed"]
        assert receipt["original_text"] == case["instruction"]["text"]


def test_semantics_still_come_from_the_recording_text(manifests):
    ident = {c["case_id"]: c for c in manifests[0]["cases"]}
    button = ident["unibench-id24-v1/set_button_colors/ID1"]
    assert "Press and release" in model_instruction(button)["text"]
    assert case_program(button)["target_colors"] == ["red", "blue"]
    toy = case_program(ident["unibench-id24-v1/play_stacking_toy/ID1"])
    assert "five-pointed star" in toy["instruction"]
    assert [g["shape"] for g in toy["groups"]][0] == "star-shaped"


@pytest.mark.legacy_data
def test_classify_members_route_to_their_supplements_and_others_do_not(manifests):
    members = [c for c in manifests[0]["cases"] if "eval24_v3_member" in c]
    assert [c["case_id"].rsplit("/", 1)[1] for c in members] == ["ID1", "ID2", "ID3", "ID4", "ID5"]
    for case in members:
        assert registry_path(case).name == "id24.asset-geometry.v3-classify.json"
        assert table_path(case).name == "id24.case-calibration.v3-classify.json"
        assert "eval25_max8_20261026_v1" in case["source_directory"]
        bind_execution_lock(case)
    other = next(c for c in manifests[0]["cases"] if c["task_name"] == "build_tower")
    assert registry_path(other).name == "id24.asset-geometry.v1.json"
    assert table_path(other).name == "id24.case-calibration.v1.json"
    changed = copy.deepcopy(members[0])
    changed["scene_seed"] += 1
    with pytest.raises(v3.Eval24V3Error, match="supplement_case_changed"):
        registry_path(changed)


def _run(root, name, release, task, layout, model_facing, contract, status="success"):
    run = root / name
    attempt = run / "episodes" / task / str(layout) / "attempt_01"
    attempt.mkdir(parents=True)
    (run / "run.json").write_text(json.dumps({"config": {"scenes": {"name": release},
                                                         "model": {"name": "qwen38-27b-bf16-xhigh-optimized-b"}}}))
    (attempt / "result.json").write_text(json.dumps({"status": status, "finished_utc": "2026-10-29T00:00:00Z",
                                                     "instruction": {"case_contract_sha256": contract,
                                                                     "model_facing": model_facing}}))
    (attempt / "manifest.json").write_text("{}")
    return str(attempt)






def test_family_without_reuse_source_selects_every_case_as_missing(tmp_path):
    from agentbench.id24 import final_selection
    families = {"mimo-v2.6-pro-high": final_selection.FAMILIES["mimo-v2.6-pro-high"]}
    rows = final_selection.select(runs_root=tmp_path, families=families)["mimo-v2.6-pro-high"]
    assert rows["reuse_source"] is None and rows["counts"] == {"missing": len(rows["cases"])} == {"missing": 120}
