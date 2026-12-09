import copy
import json
from pathlib import Path

import pytest

from agentbench.contracts import InitialSnapshot
from agentbench.id24 import oracle
from agentbench.id24.instructions import model_instruction
from agentbench.id24.questions import build_questions
from agentbench.initial_scene import SceneFactMissing
from agentbench.providers import _check_contract, messages_for
from agentbench.qualification import fullsnapshot_binding
from agentbench.storage import file_sha, fingerprint, write_new, case_digest
from agentbench import datapaths

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="module")
def case():
    return next(c for c in json.loads((datapaths.contract("scenes/unibench-id24-v1.json")).read_text())["cases"] if c["task_name"] == "set_button_colors" and c["layout_id"] == 0)


def snapshot(tmp_path, case):
    public = tmp_path / "public"
    public.mkdir(exist_ok=True)
    images = []
    for view in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
        path = public / (view + ".png")
        path.write_bytes(b"test-image")
        images.append({"view": view, "path": path.name, "sha256": file_sha(path)})
    return InitialSnapshot("test-only", case["task_name"], case["layout_id"], public, {"images": images, "instruction": model_instruction(case)["text"]}, {}, {"mode": "live_simulator", "simulator_initialized": True, "id24_case_contract_sha256": case_digest(case), "id24_case_id": case["case_id"]})


class SceneFixture:
    """Only the scene file reader is stubbed; compiler/qualifier/grader are real."""
    capability = True
    def __init__(self, snap, assets, case):
        self.snapshot = snap
        self.instruction = snap.public["instruction"]
        self.task_name = snap.task_name
        self.id24_binding = {"case_contract_sha256": case_digest(case), "source_task_sha256": case["runtime"]["task_source"]["sha256"], "native_step_id": 0, "image_sha256": [r["sha256"] for r in snap.public["images"]]}
        self.source_proof = {"snapshot_sha256": fullsnapshot_binding(snap)}
        self.provenance = {"scene_facts_sha256": "a" * 64}
        self.objects = {"left_button": {}, "right_button": {}}
        self.queried_traits, self.queried_capabilities = set(), set()
    def head_order(self, labels): return sorted(labels)
    def visible_labels(self, labels, view="any"):
        for label in labels:
            self.queried_capabilities.add((label, view, "visible"))
        if self.capability is None:
            raise SceneFactMissing("current_visual_evidence_missing", labels=labels)
        return list(labels) if self.capability else []
    def trait(self, label, trait):
        self.queried_traits.add((label, trait))
        return "red"
    def visibility(self, label, view="any", trait="visible"): return self.capability
    machine_visibility = visibility


@pytest.mark.needs_data
def test_live_oracle_compiles_and_public_requests_render_without_gold(tmp_path, monkeypatch, case):
    snap = snapshot(tmp_path, case)
    monkeypatch.setattr(oracle, "ID24SceneFacts", SceneFixture)
    adapter = oracle.ID24SnapshotOracle({"cases": [case]}, [])
    questions, items = adapter.build(snap)
    assert len(items) == 5 and adapter.last_report["dispatch_ready"]
    assert all(i["truth_status"] == "verified" for i in items)
    assert all(i["initial_truth_provenance"]["snapshot_sha256"] == fullsnapshot_binding(snap) for i in items)
    assert adapter.last_report["bindings"]["id24_compiler_sha256"]
    for question in questions:
        messages = messages_for(question, snap.public_root)
        assert "canonical_plan" not in str(messages)
        assert "case_contract_sha256" not in str(messages)
        assert (snap.public["instruction"] in str(messages)) == (question["dimension"] != "A")


@pytest.mark.needs_data
def test_unknown_visual_capture_blocks_dispatch_instead_of_model_zero(tmp_path, monkeypatch, case):
    snap = snapshot(tmp_path, case)
    class UnknownScene(SceneFixture): capability = None
    monkeypatch.setattr(oracle, "ID24SceneFacts", UnknownScene)
    adapter = oracle.ID24SnapshotOracle({"cases": [case]}, [])
    _, items = adapter.build(snap)
    assert not adapter.last_report["dispatch_ready"]
    assert any(i["eligibility"]["status"] == "pending" for i in items)
    assert "set_button_colors.revised.button_count" in adapter.last_report["truth_errors"]
    template = adapter.qualification_template(snap, items)
    assert template["review_requests"] and not template["questions"]
    assert "canonical_plan" not in json.dumps(template)


@pytest.mark.needs_data
def test_case_source_verifier_uses_frozen_case_not_legacy_registry(tmp_path, case):
    c = copy.deepcopy(case)
    source = tmp_path / "private/native_source_archive/task.py"
    source.parent.mkdir(parents=True)
    source.write_text("# fixture ID24 source not in old registry\n")
    digest = file_sha(source)
    c["runtime"]["task_source"]["sha256"] = digest
    snap = snapshot(tmp_path, c)
    key = "task/RoboDojo/tasks/set_button_colors.py"
    write_new(tmp_path / "private/native_sources.json", {"source_archive": {key: {"path": str(source.relative_to(tmp_path)), "sha256": digest}}, "python_source_sha256": {key: digest}})
    facts = oracle.ID24SceneFacts.__new__(oracle.ID24SceneFacts)
    facts.root, facts.task_name, facts.snapshot, facts.case_record = tmp_path, c["task_name"], snap, c
    assert facts._verify_source()["task_source_sha256"] == digest
    source.write_text("# changed\n")
    with pytest.raises(SceneFactMissing, match="hash_mismatch"):
        facts._verify_source()


@pytest.mark.needs_data
def test_all_public_static_contracts_pass_leak_guard():
    cases = json.loads((datapaths.contract("scenes/unibench-id24-v1.json")).read_text())["cases"]
    for c in cases:
        for q in build_questions(c)["public_questions"]:
            _check_contract(q, question=q)


def test_old_layout_state_claims_are_not_applied():
    facts = oracle.ID24SceneFacts.__new__(oracle.ID24SceneFacts)
    facts.task_name = "fold_clothes"
    facts.objects = {"target": {"kind": "Garment", "semantic": {}}}
    facts._apply_state_facts()
    assert not facts.objects["target"]["semantic"]
    facts.task_name = "set_button_colors"
    facts.objects = {"left_button": {"semantic": {"color": "red"}, "verified_semantic_traits": ["color"]}}
    facts._apply_state_facts()
    assert "color" not in facts.objects["left_button"]["semantic"]


def test_articulated_image_position_uses_current_synchronized_mask_not_static_bbox():
    facts = oracle.ID24SceneFacts.__new__(oracle.ID24SceneFacts)
    facts.objects = {"laptop": {"kind": "Articulation", "center_verified": False, "center_m": [100, 100, 100]}}
    facts.queried_capabilities = set()
    facts.visual = {"cameras": {"cam_head": {"synchronization": {"status": "captured"}, "objects": {
        "laptop": {"status": "captured", "visible_pixel_count": 400, "bbox_xyxy": [20, 40, 80, 100]}}}}}
    assert facts.projected("laptop") == [50, 70]
    facts.visual["cameras"]["cam_head"]["synchronization"]["status"] = "pending"
    with pytest.raises(SceneFactMissing, match="current_image_bounds_missing"):
        facts.projected("laptop")
