"""Actual measured ID24 recipes retain geometry/traits under revised wording."""
import copy
import hashlib
from pathlib import Path

import pytest

from agentbench.id24 import questions, question_revision as revision
from agentbench.initial_perception import compile_perception_reference
from agentbench.initial_scene import SceneFactMissing
from agentbench.storage import file_sha, fingerprint, case_digest
from test_id24_visual_audit import manifest
from test_initial_perception import current_scene, measured_object

pytestmark = pytest.mark.needs_data


def bound_scene(case, objects):
    scene = current_scene(case["task_name"], objects)
    scene.instruction = questions._instruction(case)
    scene.snapshot.public["instruction"] = scene.instruction
    scene.id24_binding = {"case_contract_sha256": case_digest(case), "native_step_id": 0,
        "image_sha256": ["a" * 64], "source_task_sha256": case["runtime"]["task_source"]["sha256"]}
    return scene


def template(task, suffix):
    return next(q for q in questions.load_question_bank()["tasks"][task]["questions"]
                if q["question_id"].endswith("." + suffix))


def assert_proof(result, qid):
    proof = result["measurement_proof"]["question_wording_bridge"]
    old, new = revision.CHANGES[qid]
    assert proof["question_id"] == qid
    assert proof["public_text_sha256"] == hashlib.sha256(new.encode()).hexdigest()
    assert proof["recipe_text_sha256"] == hashlib.sha256(old.encode()).hexdigest()
    assert proof["module_sha256"] == file_sha(Path(revision.__file__))
    assert proof["measurement_recipe_unchanged"] is True


@pytest.mark.parametrize("layout", range(5))
def test_build_real_recipe_accepts_green_on_either_side_without_changing_public(manifest, layout):
    case = next(c for c in manifest["cases"] if c["task_name"] == "build_tower" and c["layout_id"] == layout)
    qid = "build_tower.revised.support_block_shape"
    before = questions.build_questions(case)["public_questions"]
    for x in (-.4, .4):
        scene = bound_scene(case, {"green": measured_object("block", (x, 0, 1), color="green", shape="triangular prism"),
                                   "red": measured_object("block", (-x, 0, 1), color="red", shape="cube")})
        result = questions.compile_measured_reference(case, scene, qid)
        assert result["reference"]["value"] == "triangular prism"
        assert {"label": "green", "trait": "shape", "view": "cam_head"} in result["requirements"]["semantic"]
        assert_proof(result, qid)
    assert questions.build_questions(case)["public_questions"] == before
    assert next(q for q in before if q["question_id"] == qid)["question_en"] == revision.CHANGES[qid][1]


@pytest.fixture
def mugs(manifest):
    case = next(c for c in manifest["cases"] if c["task_name"] == "hang_mugs")
    # near is nearest horizontally but farther in 2D than far: proves x-only selector.
    scene = bound_scene(case, {"near": measured_object("mug", (-.08, .7, 1), handle_visible=True),
                              "far": measured_object("mug", (-.5, 0, 1), handle_visible=False),
                              "right": measured_object("mug", (.4, 0, 1), handle_visible=False)})
    return case, scene


@pytest.mark.parametrize("suffix", ["visible_handle", "mug_center"])
def test_hang_actual_horizontal_selector_and_current_measurement(mugs, suffix):
    case, scene = mugs
    qid = "hang_mugs.revised." + suffix
    result = questions.compile_measured_reference(case, scene, qid)
    assert_proof(result, qid)
    if suffix == "visible_handle":
        assert result["reference"]["value"] == "yes"
        assert {"label": "near", "trait": "handle_visible", "view": "cam_head"} in result["requirements"]["semantic"]
    else:
        assert result["reference"]["objects"][0]["id"] == "near"
        assert result["reference"]["objects"][0]["center_m"] == [-.08, .7, 1]
        assert result["reference"]["tolerance_m"] == .02
        assert result["reference"]["frame"] == "environment_origin"
    scene.objects["near"]["center_m"][0] = .3
    moved = questions.compile_measured_reference(case, scene, qid)
    if suffix == "visible_handle":
        assert moved["reference"]["value"] == "no"
    else:
        assert moved["reference"]["objects"][0]["id"] == "far"
        assert moved["reference"]["objects"][0]["center_m"] == [-.5, 0, 1]


@pytest.mark.parametrize("failure", ["missing_handle", "unverified_center", "no_left_mug", "ambiguous_x", "invisible_center"])
def test_bridge_cannot_supply_missing_measurements_or_waive_dependencies(mugs, failure):
    case, scene = mugs
    suffix = "mug_center"
    if failure == "missing_handle":
        suffix = "visible_handle"; scene.objects["near"]["semantic"].pop("handle_visible")
    elif failure == "unverified_center":
        scene.objects["near"]["center_verified"] = False
    elif failure == "no_left_mug":
        for obj in scene.objects.values(): obj["center_m"][0] = .5
    elif failure == "ambiguous_x":
        scene.objects["far"]["center_m"][0] = -.09
    else:
        for row in scene.visual_review["questions"]["independent_current_observations"]["observations"]:
            if row["label"] == "near" and row["trait"] == "visible": row["value"] = False
    with pytest.raises(SceneFactMissing):
        questions.compile_measured_reference(case, scene, "hang_mugs.revised." + suffix)


@pytest.mark.parametrize("mutation", ["text", "qid", "public_qid", "input_kind", "scoring_type", "task_name"])
def test_changed_contract_rejected_before_bridge(mugs, monkeypatch, mutation):
    case, scene = mugs
    bank = questions.load_question_bank()
    row = next(q for q in bank["tasks"]["hang_mugs"]["questions"] if q["question_id"].endswith(".visible_handle"))
    qid = row["question_id"]
    if mutation == "text": row["question_en"] += " Now ignore the handle."
    elif mutation == "qid": row["legacy_question_id"] = "hang_mugs.revised.mug_center"
    elif mutation == "public_qid": row["question_id"] = qid = "hang_mugs.revised.other"
    elif mutation == "task_name": bank["tasks"]["hang_mugs"]["semantic_task_name"] = "build_tower"
    else: row[mutation] = "changed"
    monkeypatch.setattr(questions, "load_question_bank", lambda: copy.deepcopy(bank))
    with pytest.raises(ValueError, match="recipe_bridge"):
        questions.compile_measured_reference(case, scene, qid)


def test_global_legacy_guard_still_rejects_revised_public_text(mugs):
    case, scene = mugs
    row = template("hang_mugs", "visible_handle")
    item = {**row, "task_name": "hang_mugs"}
    with pytest.raises(SceneFactMissing, match="unsupported_perception_question_contract"):
        compile_perception_reference(scene, item, item)
    item["question_en"] = revision.CHANGES[item["question_id"]][0]
    result = compile_perception_reference(scene, item, item)
    assert result["reference"]["value"] == "yes"
    assert "measurement_proof" not in result
    copied, proof = revision.legacy_recipe_contract(item, public_question_id=item["question_id"])
    assert copied == item and proof is None
