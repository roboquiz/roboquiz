"""ID24 instruction constraints and public A/B/C separation.

CPU recipe fixtures do not claim a simulator reset or grant runtime eligibility.
"""
import copy
import json
from pathlib import Path

import pytest

from agentbench.id24.instructions import model_instruction
from agentbench.id24.questions import (
    _objects, build_questions, compile_measured_reference,
)
from agentbench.initial_scene import SceneFactMissing
from agentbench.providers import messages_for
from agentbench.storage import file_sha, fingerprint, case_digest
from agentbench.structured_protocol import RUNTIME_VERSION, schema_for
from agentbench.structured_scoring import grade_structured_item
from agentbench import datapaths

pytestmark = pytest.mark.needs_data

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="module")
def cases():
    return json.loads((datapaths.contract("scenes/unibench-id24-v1.json")).read_text())["cases"]


def _plan(case):
    item = next(i for i in build_questions(case)["private_items"] if i["dimension"] == "C")
    item["eligibility"] = {"status": "eligible", "reason": "synthetic_contract_regression_only"}
    variant = item["reference"]["canonical_plan"]["variants"][0]
    answer = {
        "steps": [{k: copy.deepcopy(n[k]) for k in ("id", "action", "object", "goal", "parameters")} for n in variant["nodes"]],
        "dependencies": copy.deepcopy(variant["edges"]),
        "order": "parallel",
    }
    return item, answer


def _grade(item, answer):
    return grade_structured_item(item, {"instance_id": item["instance_id"], "status": "normal", "answer_text": json.dumps(answer)})


@pytest.mark.parametrize("layout", range(5))
@pytest.mark.parametrize("task,parameter", [
    ("clear_keyboard_then_close_laptop", "stable"),
    ("mirror_pair_layout", "stable"),
    ("store_tools_in_toolbox", "released"),
])
def test_complete_plan_requires_explicit_instruction_stability_or_release(cases, task, parameter, layout):
    case = next(c for c in cases if c["task_name"] == task and c["layout_id"] == layout)
    item, answer = _plan(case)
    assert _grade(item, answer)["score"] == 1
    targets = [n for n in answer["steps"] if
               (task == "clear_keyboard_then_close_laptop" and n["action"] == "wait" and n["object"]["kind"] == "keyboard_objects")
               or (task == "mirror_pair_layout" and n["action"] == "wait")
               or (task == "store_tools_in_toolbox" and n["action"] == "place")]
    assert len(targets) == (4 if task == "store_tools_in_toolbox" else 1)
    for target in targets:
        assert target["parameters"][parameter] is True
        for omit in (False, True):
            wrong = copy.deepcopy(answer)
            node = next(n for n in wrong["steps"] if n["id"] == target["id"])
            if omit:
                del node["parameters"][parameter]
            else:
                node["parameters"][parameter] = False
            result = _grade(item, wrong)
            assert result["format_compliant"]
            assert result["score"] < 1, (case["case_id"], target["id"], omit, result)


def test_all_645_public_questions_keep_instruction_and_calibration_scopes(cases):
    count = 0
    for case in cases:
        bundle = build_questions(case)
        for public, private in zip(bundle["public_questions"], bundle["private_items"]):
            count += 1
            assert public["dimension"] == private["dimension"]
            assert public["question_id"] == private["question_id"]
            assert (public["answer_schema_id"], public["answer_schema"]) == schema_for(private["scoring_type"], version=RUNTIME_VERSION)
            if public["dimension"] == "A":
                assert "public_instruction_en" not in public
                expected = "images_and_public_calibration" if private["scoring_type"] == "point3d_2cm" else "images_only"
                assert public["input_kind"] == expected
            else:
                assert public["input_kind"] == "images_and_public_instruction"
                assert public["public_instruction_en"] == model_instruction(case)["text"]
            assert not {"reference", "structured_reference", "eligibility", "source_documents", "case_contract_sha256"}.intersection(public)
    assert count == 645


class _PlaceRecipeScene:
    def __init__(self, case):
        self.objects = _objects(case)
        self.instruction = model_instruction(case)["text"]
        self.id24_binding = {"case_contract_sha256": case_digest(case), "native_step_id": 0,
                            "image_sha256": ["b" * 64], "source_task_sha256": case["runtime"]["task_source"]["sha256"]}

    def visible_labels(self, labels, view="any"):
        return list(labels)

    def trait(self, label, trait):
        assert trait == "kind"
        return self.objects[label]["asset"].split("/")[-2]


@pytest.mark.parametrize("layout", range(5))
def test_place_perception_uses_visible_shape_referent_not_task_role(cases, layout, tmp_path):
    case = next(c for c in cases if c["task_name"] == "place_between_references" and c["layout_id"] == layout)
    scene = _PlaceRecipeScene(case)
    assert {k: r["asset"] for k, r in scene.objects.items()} == {
        "figurine": "Rigid/figurine/00000", "speaker": "Rigid/speaker/00000", "bowl": "Rigid/bowl/00001"}
    bundle = build_questions(case)
    expected = {
        "reference_categories": ("Based on the provided images, list the categories of the two tabletop objects other than the human- or character-shaped object.", {"speaker", "bowl"}),
        "movable_category": ("Based on the provided images, what is the category of the human- or character-shaped tabletop object?", "figurine"),
    }
    images = []
    for view in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
        path = tmp_path / (view + ".png")
        path.write_bytes(b"public-request-test-image")
        images.append({"view": view, "path": path.name, "sha256": file_sha(path)})
    for public in bundle["public_questions"]:
        public = copy.deepcopy(public)
        public["images"] = images
        messages = messages_for(public, tmp_path)
        assert (scene.instruction in str(messages)) == (public["dimension"] != "A")
        suffix = public["question_id"].rsplit(".", 1)[1]
        if suffix not in expected:
            continue
        wording, gold = expected[suffix]
        assert public["question_en"] == wording and public["input_kind"] == "images_only"
        measured = compile_measured_reference(case, scene, public["question_id"])
        value = measured["reference"]["value"]
        assert (set(value) if isinstance(value, list) else value) == gold


@pytest.mark.parametrize("layout", range(5))
def test_mirror_a_counts_short_boards_not_private_movable_role(cases, layout, tmp_path):
    from test_id24_mirror_geometry import measured_fixture
    from test_id24_oracle import snapshot

    case = next(c for c in cases if c["task_name"] == "mirror_pair_layout" and c["layout_id"] == layout)
    scene = measured_fixture(snapshot(tmp_path, case), case)
    before = copy.deepcopy((scene.objects, scene.provenance, scene.source_proof))
    result = compile_measured_reference(case, scene, "mirror_pair_layout.revised.movable_count")
    expected = ["loose_short", "reference_short"]
    assert result["reference"] == {"value": 2}
    assert result["required_object_labels"] == expected
    assert result["requirements"]["visible"] == [{"label": label, "view": "any"} for label in expected]
    assert result["requirements"]["visibility_inventory"] == result["requirements"]["visible"]
    proof = result["measurement_proof"]
    assert proof["counted_object_labels"] == expected
    assert proof["source_asset"] == "Rigid/block/00001"
    assert proof["geometry"] == scene.mirror_axis_geometry()
    assert (scene.objects, scene.provenance, scene.source_proof) == before
    # A hidden movable compact block is irrelevant; a hidden reference short
    # board must change the visible count even though it is not a movable actor.
    for camera in scene.visual["cameras"].values():
        camera["objects"]["loose_block"]["visible_pixel_count"] = 0
    assert compile_measured_reference(case, scene, "mirror_pair_layout.revised.movable_count")["reference"] == {"value": 2}
    for camera in scene.visual["cameras"].values():
        camera["objects"]["reference_short"]["visible_pixel_count"] = 0
    hidden = compile_measured_reference(case, scene, "mirror_pair_layout.revised.movable_count")
    assert hidden["reference"] == {"value": 1}
    assert hidden["required_object_labels"] == ["loose_short"]
    assert hidden["requirements"]["visibility_inventory"] == [{"label": label, "view": "any"} for label in expected]
    scene.snapshot_asset_binding["files_verified"] = False
    with pytest.raises(SceneFactMissing, match="mirror_axis_current_assets_unbound"):
        compile_measured_reference(case, scene, "mirror_pair_layout.revised.movable_count")


def test_mirror_a_wording_uses_only_observable_categories(cases):
    expected = {
        "movable_count": "Based on the provided images, how many short wooden boards are on the table, excluding the long board and the compact blocks?",
        "mirror_axis": "Based on the provided images, identify the longest, narrow tabletop object.",
    }
    for case in (c for c in cases if c["task_name"] == "mirror_pair_layout"):
        for q in build_questions(case)["public_questions"]:
            if q["dimension"] == "A":
                assert q["question_en"] == expected[q["question_id"].rsplit(".", 1)[1]]
                assert q["input_kind"] == "images_only"
                assert "public_instruction_en" not in q
