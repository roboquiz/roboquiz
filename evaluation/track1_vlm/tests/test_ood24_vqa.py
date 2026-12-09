"""OOD24 instruction views, program semantics and VQA variant tags."""

import copy
import json
from pathlib import Path

import pytest

from agentbench.id24 import ood_vqa
from agentbench.id24.instructions import model_instruction
from agentbench.id24.questions import build_questions, case_program
from agentbench import datapaths

pytestmark = pytest.mark.needs_data

ROOT = Path(__file__).parents[1]
SLOTS = {"visual": ("V", 10), "semantic": ("S", 20), "behavior": ("B", 30)}


@pytest.fixture(scope="module")
def cases():
    return json.loads((datapaths.contract("scenes/unibench-ood24-v1.json")).read_text())["cases"]


def _id_case(task):
    manifest = json.loads((datapaths.contract("scenes/unibench-id24-v1.json")).read_text())
    return next(c for c in manifest["cases"] if c["task_name"] == task and c["layout_id"] == 0)


def _ood(case, family, slot, axis, *, view=None, raw=None, stage_ops=(), case_borne=()):
    """Turn an ID24 record into a synthetic OOD24 record of the same scene."""
    case = copy.deepcopy(case)
    letter, base = SLOTS[family]
    case["case_id"] = f"unibench-ood24-v1/{case['task_name']}/{letter}{slot}"
    case["layout_id"] = base + slot - 1
    original = case["instruction"]["text"]
    case["instruction"] = {**case["instruction"], "text": view or original, "raw_episode_instruction": raw or original}
    case["ood24"] = {"release": "unibench-ood24-v1", "family": family, "slot": f"{letter}{slot}", "axis": axis,
                     "condition": {"config_edits": [], "stage_ops": list(stage_ops), "case_borne": list(case_borne)}}
    return case


@pytest.mark.legacy_data
def test_ood_play_shows_the_approved_view_without_the_id_rewording():
    case = _id_case("play_stacking_toy")
    raw = case["instruction"]["text"]
    assert "pentagonal" in raw
    view = raw.replace("pentagonal", "five-pointed star")
    ood = _ood(case, "visual", 5, "clutter", view=view, raw=raw)
    receipt = model_instruction(ood)
    assert receipt["text"] == view and not receipt["changed"]
    assert receipt["source"] == "evaluation24_instruction_view"
    id_program, program = case_program(case), case_program(ood)
    assert program["instruction"] == view and program["semantics_source"] == "scene_bound_instruction"
    assert program["groups"] == id_program["groups"]


def test_ood_play_parses_the_group_sentence_form():
    case = _id_case("play_stacking_toy")
    raw = ("Put every stacking toy piece onto its matching peg. Place all 4 square pieces onto their matching peg "
           "first, then complete the 3 rectangle, 2 five-pointed star, and 1 circle groups in that order.")
    ood = _ood(case, "semantic", 1, "paraphrase", raw=raw, view=raw)
    ood["source_facts"].pop("task_program", None)
    assert case_program(ood)["groups"] == [
        {"count": 4, "shape": "square"}, {"count": 3, "shape": "rectangular"},
        {"count": 2, "shape": "star-shaped"}, {"count": 1, "shape": "circular"}]


def test_ood_semantic_order_comes_from_the_recording_text():
    case = _id_case("cover_blocks")
    id_program = case_program(case)
    colors = id_program["uncover_order"]
    view = (f"Remember the colours as you cover the blocks from left to right, then reveal the {colors[0]} block, "
            f"followed by the {colors[1]} block and finally the {colors[2]} block.")
    ood = _ood(case, "semantic", 3, "paraphrase", view=view)
    program = case_program(ood)
    assert program["instruction"] == view and program["uncover_order"] == colors


@pytest.mark.parametrize("template", [
    "For the right button use {right}; for the left button use {left}.",
    "Left: {left}; right: {right}.",
    "The left button should end up {left}, and the right button should end up {right}.",
    "Please adjust the buttons so the left is {left} and the right is {right}.",
])
def test_ood_set_button_paraphrases_bind_both_targets(template):
    case = _id_case("set_button_colors")
    left, right = case_program(case)["target_colors"]
    text = template.format(left=left, right=right) + " Colors cycle from red to blue to green to red."
    ood = _ood(case, "semantic", 2, "paraphrase", view=text, raw=text)
    ood["source_facts"].pop("task_program", None)
    assert case_program(ood)["target_colors"] == [left, right]


def test_clutter_note_only_where_the_object_set_is_location_described():
    case = _id_case("find_category_outlier")
    assert ood_vqa.variant(case, "find_category_outlier.revised.candidate_categories") is None
    lit = _ood(case, "visual", 3, "lighting")
    tag = ood_vqa.variant(lit, "find_category_outlier.revised.candidate_categories")
    assert tag["variant"] == "id_template" and "prefix" not in tag and tag["family"] == "visual"
    for clutter in (_ood(case, "visual", 4, "clutter"),
                    _ood(case, "visual", 1, "appearance", stage_ops=[{"op": "asset_distractors"}])):
        tag = ood_vqa.variant(clutter, "find_category_outlier.revised.candidate_categories")
        assert tag["variant"] == "clutter_scope_note" and tag["axis"] == clutter["ood24"]["axis"]
        assert ood_vqa.variant(clutter, "find_category_outlier.revised.outlier_target")["variant"] == "id_template"


def test_ood_questions_carry_family_tags_and_variant_wording():
    case = _ood(_id_case("find_category_outlier"), "visual", 4, "clutter")
    bundle = build_questions(case)
    public = {q["question_id"]: q for q in bundle["public_questions"]}
    items = {i["question_id"]: i for i in bundle["private_items"]}
    qid = "find_category_outlier.revised.candidate_categories"
    assert public[qid]["question_en"].startswith("Unrelated distractor objects may also be present")
    assert items[qid]["ood24_vqa"]["variant"] == "clutter_scope_note"
    assert all(i["ood24_vqa"]["slot"] == "V4" for i in items.values())
    id_bundle = build_questions(_id_case("find_category_outlier"))
    assert all("ood24_vqa" not in i for i in id_bundle["private_items"])


def test_every_frozen_ood_case_compiles_its_program(cases):
    for case in cases:
        program = case_program(case)
        assert program["instruction"] == model_instruction(case)["text"]
