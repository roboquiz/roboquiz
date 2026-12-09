"""ID24 review beats no OCR evidence; 217 mask pixels do not identify a digit."""
import copy
from pathlib import Path

import pytest

from agentbench.id24 import oracle
from agentbench.initial_scene import SceneFacts
from agentbench.qualification import fullsnapshot_binding
from agentbench.storage import fingerprint, read_json, case_digest
from test_id24_oracle import snapshot
from agentbench import datapaths

pytestmark = pytest.mark.needs_data

ROOT = Path(__file__).parents[1]
VIEWS = ("cam_head", "cam_left_wrist", "cam_right_wrist")


class MaskOnlyDigits(oracle.ID24SceneFacts):
    """Stub only measured file loading; actual scene/qualifier/compiler methods."""
    def __init__(self, snap, assets, case):
        self.snapshot, self.task_name, self.instruction = snap, snap.task_name, snap.public["instruction"]
        self.id24_binding = {"case_contract_sha256": case_digest(case), "native_step_id": 0,
            "source_task_sha256": case["runtime"]["task_source"]["sha256"],
            "image_sha256": [r["sha256"] for r in snap.public["images"]]}
        self.source_proof = {"snapshot_sha256": fullsnapshot_binding(snap)}
        self.provenance = {"scene_facts_sha256": "a" * 64}
        self.queried_traits, self.queried_capabilities = set(), set()
        self.visual_review = None
        self.visual_receipt = {"verified": True}
        self.objects = {f"digit_{i}": {"kind": "Rigid", "category": "number", "category_idx": digit,
            "semantic": {"kind": "number", "digit": digit, "symbol": str(digit), "color": "blue"},
            "pose": [x, 0, .77, 1, 0, 0, 0], "center_m": [x, 0, .77], "center_verified": True,
            "metadata": {}, "scale": [1, 1, 1]}
            for i, (digit, x) in enumerate([(9, -.15), (8, .22), (2, -.05), (3, .35)])}
        # Real first-reset counts: the fourth number is a partly covered arc.
        counts = {"cam_head": [350, 409, 297, 217], "cam_left_wrist": [74, 0, 0, 0], "cam_right_wrist": [0]*4}
        self.visual = {"cameras": {v: {"synchronization": {"status": "captured"}, "objects": {
            f"digit_{i}": {"status": "captured", "visible_pixel_count": count}
            for i, count in enumerate(counts[v])}} for v in VIEWS}}

    def head_order(self, labels, axis=0):
        return sorted(labels, key=lambda label: self.objects[label]["pose"][axis])


@pytest.fixture
def setup(tmp_path, monkeypatch):
    case = next(c for c in read_json(datapaths.contract("scenes/unibench-id24-v1.json"))["cases"]
                if c["task_name"] == "arrange_largest_number" and c["layout_id"] == 0)
    snap = snapshot(tmp_path, case)
    snap.public["measurements"] = {"frame": "environment_origin", "units": "meters"}
    snap.private["layout"] = {"Rigid": {"number": [{"label": f"digit_{i}"} for i in range(4)]}}
    monkeypatch.setattr(oracle, "ID24SceneFacts", MaskOnlyDigits)
    adapter = oracle.ID24SnapshotOracle({"cases": [case]}, [])
    return case, snap, adapter


def review_for(adapter, snap, items, *, fourth_readable):
    review = adapter.qualification_template(snap, items)
    review["reviewer"] = {"method": "human_review", "identity": "independent synthetic test",
        "independent_of_candidate": True, "reviewed_utc": "2026-10-23T00:00:00Z",
        "evidence": [{"view": r["view"], "sha256": r["sha256"]} for r in snap.public["images"]]}
    review["questions"] = {items[1]["question_id"]: {"observations": [
        {"label": f"digit_{i}", "view": r["view"], "trait": "readable",
         "value": r["view"] == "cam_head" and (i < 3 or fourth_readable), "image_sha256": r["sha256"]}
        for i in range(4) for r in snap.public["images"]]}}
    return review


def test_actual_217_pixel_occlusion_does_not_prove_readability_and_legacy_is_unchanged(setup):
    case, snap, _ = setup
    scene = MaskOnlyDigits(snap, [], case)
    assert scene.machine_visibility("digit_3", "cam_head", "visible") is True
    assert scene.machine_visibility("digit_3", "cam_head", "readable") is None
    assert SceneFacts.machine_visibility(scene, "digit_3", "cam_head", "readable") is True
    assert scene.visibility("digit_3", "any", "readable") is None


def test_no_reading_evidence_leaves_numeric_and_implicit_plan_dependencies_pending(setup):
    _, snap, adapter = setup
    _, items = adapter.build(snap)
    assert [i["eligibility"]["status"] for i in items] == ["eligible", "pending", "eligible", "pending", "pending", "pending", "pending"]
    assert not adapter.last_report["dispatch_ready"]
    assert {r["label"] for r in items[-1]["requirements"]["readable"]} == {f"digit_{i}" for i in range(4)}


def test_independent_false_exempts_partial_questions_but_excludes_complete_order_and_plan(setup):
    _, snap, adapter = setup
    _, original = adapter.build(snap)
    review = review_for(adapter, snap, original, fourth_readable=False)
    _, items = adapter.build(snap, qualification=review)
    assert adapter.last_report["dispatch_ready"]
    assert [i["eligibility"]["status"] for i in items] == ["eligible", "eligible", "eligible", "ineligible", "eligible", "ineligible", "ineligible"]
    assert items[1]["reference"]["value"] == [9, 8, 2]
    assert items[1]["reference"]["exempt_tokens"] == [3]
    assert {o["id"] for o in items[4]["reference"]["objects"]} == {"digit_0", "digit_1", "digit_2"}
    assert items[4]["reference"]["exempt_objects"][0]["id"] == "digit_3"
    for item in items:
        assert not any(o["conflicting"] for o in item["eligibility_proof"]["observations"])
    assert all("readable" in items[i]["eligibility"]["reason"] for i in (3, 5, 6))


def test_all_numbers_actually_readable_allows_complete_gold_and_bound_review_is_required(setup):
    _, snap, adapter = setup
    _, items = adapter.build(snap)
    review = review_for(adapter, snap, items, fourth_readable=True)
    _, full = adapter.build(snap, qualification=review)
    assert all(i["eligibility"]["status"] == "eligible" for i in full)
    assert full[5]["reference"]["value"] == [9, 8, 3, 2]
    bad = copy.deepcopy(review)
    bad["reviewer"]["evidence"][0]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="actual images"):
        adapter.build(snap, qualification=bad)
