"""Missing head-only semantics stay head-only through real Oracle review flow."""
import copy
from pathlib import Path

import pytest

from agentbench.id24 import oracle
from agentbench.id24.missing_dependencies import HANDLE_QUESTION, missing_requirements
from agentbench.initial_scene import SceneFactMissing
from agentbench.qualification import fullsnapshot_binding
from agentbench.storage import file_sha, fingerprint, read_json, case_digest
from test_id24_oracle import snapshot
from test_initial_perception import current_scene, measured_object
from agentbench import datapaths

pytestmark = pytest.mark.needs_data

ROOT = Path(__file__).parents[1]
VIEWS = ("cam_head", "cam_left_wrist", "cam_right_wrist")


class MissingHandleScene(oracle.ID24SceneFacts):
    """Only initial file reading is replaced; geometry/traits/reviews are real."""
    def __init__(self, snap, assets, case):
        original = current_scene("hang_mugs", {
            "mug2": measured_object("mug", (-.08, .3, 1), color="black"),
            "mug0": measured_object("mug", (-.5, 0, 1), color="white", handle_visible=True),
            "mug1": measured_object("mug", (.4, 0, 1), color="yellow", handle_visible=False)})
        self.__dict__.update(original.__dict__)
        snap.public["measurements"] = original.snapshot.public["measurements"]
        snap.private["layout"] = {"Rigid": {"mug": [{"label": label} for label in self.objects]}}
        self.snapshot, self.instruction = snap, snap.public["instruction"]
        self.id24_binding = {"case_contract_sha256": case_digest(case), "native_step_id": 0,
            "source_task_sha256": case["runtime"]["task_source"]["sha256"],
            "image_sha256": [r["sha256"] for r in snap.public["images"]]}
        self.source_proof = {"snapshot_sha256": fullsnapshot_binding(snap)}
        self.provenance = {"scene_facts_sha256": "a" * 64}
        self.visual_review = None
        self.visual_receipt = {"verified": True}
        self.visual = {"cameras": {v: {"synchronization": {"status": "captured"}, "objects": {
            label: {"status": "captured", "visible_pixel_count": 500} for label in self.objects}}
            for v in VIEWS}}


@pytest.fixture(params=[0, 4])
def setup(tmp_path, monkeypatch, request):
    case = next(c for c in read_json(datapaths.contract("scenes/unibench-id24-v1.json"))["cases"]
                if c["task_name"] == "hang_mugs" and c["layout_id"] == request.param)
    snap = snapshot(tmp_path, case)
    monkeypatch.setattr(oracle, "ID24SceneFacts", MissingHandleScene)
    adapter = oracle.ID24SnapshotOracle({"cases": [case]}, [], question_ids=[HANDLE_QUESTION])
    return case, snap, adapter


def review_for(adapter, snap, items, *, head=None, wrist=True, semantic=None):
    review = adapter.qualification_template(snap, items)
    review["reviewer"] = {"method": "human_review", "identity": "independent synthetic pixel reviewer",
        "independent_of_candidate": True, "reviewed_utc": "2026-10-24T00:00:00Z",
        "evidence": [{"view": r["view"], "sha256": r["sha256"]} for r in snap.public["images"]]}
    by_view = {r["view"]: r["sha256"] for r in snap.public["images"]}
    observations = [{"label": "mug2", "view": "cam_left_wrist", "trait": "handle_visible", "value": wrist,
                     "image_sha256": by_view["cam_left_wrist"]}]
    if head is not None:
        observations.append({"label": "mug2", "view": "cam_head", "trait": "handle_visible", "value": head,
                             "image_sha256": by_view["cam_head"]})
    review["questions"] = {HANDLE_QUESTION: {"observations": observations}}
    if semantic is not None:
        review["questions"][HANDLE_QUESTION]["traits"] = [{"label": "mug2", "view": "cam_left_wrist",
            "trait": "handle_visible", "value": semantic, "image_sha256": by_view["cam_left_wrist"]}]
    return review


def test_head_false_with_wrist_true_excludes_without_inventing_answer(setup):
    _, snap, adapter = setup
    _, items = adapter.build(snap)
    assert items[0]["eligibility"]["status"] == "pending"
    assert items[0]["reference"] == {}
    assert {"label": "mug2", "view": "cam_head", "trait": "handle_visible"} in items[0]["requirements"]["semantic"]
    review = review_for(adapter, snap, items, head=False, wrist=True)
    public, final = adapter.build(snap, qualification=review)
    row = final[0]
    assert row["eligibility"]["status"] == "ineligible"
    assert "mug2:cam_head:handle_visible" in row["eligibility"]["reason"]
    assert row["reference"] == {} and row["truth_error"]["reason"] == "asset_semantic_trait_missing:handle_visible"
    assert adapter.last_report["dispatch_ready"] is True
    assert adapter.last_visual_review["questions"] == review["questions"]
    assert "reference" not in public[0]
    bound = adapter.last_report["bindings"]["id24_compiler_files"]
    assert bound["id24/missing_dependencies.py"] == file_sha(ROOT / "src/agentbench/id24/missing_dependencies.py")


@pytest.mark.parametrize("head,wrist", [(None, True), (None, False), (True, True)])
def test_unknown_head_or_unknown_answer_remains_engineering_pending(setup, head, wrist):
    _, snap, adapter = setup
    _, items = adapter.build(snap)
    _, after = adapter.build(snap, qualification=review_for(adapter, snap, items, head=head, wrist=wrist))
    assert after[0]["eligibility"]["status"] == "pending"
    assert after[0]["reference"] == {}
    assert not adapter.last_report["dispatch_ready"]


def test_known_handle_from_wrist_still_cannot_qualify_head_invisible(setup):
    _, snap, adapter = setup
    _, items = adapter.build(snap)
    review = review_for(adapter, snap, items, head=False, wrist=True, semantic=True)
    _, after = adapter.build(snap, qualification=review)
    # Verified semantic permits an answer but does not override head evidence.
    assert after[0]["reference"]["value"] == "yes"
    assert after[0]["eligibility"]["status"] != "eligible"


def test_wrong_image_hash_rejected_by_real_review_schema(setup):
    _, snap, adapter = setup
    _, items = adapter.build(snap)
    review = review_for(adapter, snap, items, head=False)
    review["questions"][HANDLE_QUESTION]["observations"][0]["image_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        adapter.build(snap, qualification=review)


@pytest.mark.parametrize("mutation", ["qid", "text", "task", "input", "scoring", "reason", "label", "query"])
def test_nonmatching_missing_path_keeps_original_fallback(setup, mutation):
    case, snap, adapter = setup
    public, items = adapter.build(snap)
    scene = MissingHandleScene(snap, [], case)
    scene.queried_traits.add(("mug2", "handle_visible"))
    header = copy.deepcopy(items[0])
    reason, labels = "asset_semantic_trait_missing:handle_visible", ["mug2"]
    if mutation == "qid": header["question_id"] = "hang_mugs.revised.mug_center"
    elif mutation == "text": public[0]["question_en"] += " changed"
    elif mutation == "task": header["task_name"] = "build_tower"
    elif mutation == "input": public[0]["input_kind"] = "images_and_public_calibration"
    elif mutation == "scoring": header["scoring_type"] = "scalar_exact"
    elif mutation == "reason": reason = "current_object_missing"
    elif mutation == "label": labels = ["mug0"]; scene.queried_traits.add(("mug0", "handle_visible"))
    else: scene.queried_traits.clear()
    assert missing_requirements(scene, header, SceneFactMissing(reason, labels=labels), public_question=public[0]) == {
        "visible": [{"label": label, "view": "any"} for label in labels]}
