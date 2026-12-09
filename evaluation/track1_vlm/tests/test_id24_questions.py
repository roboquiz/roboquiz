"""ID24 contracts: source isolation, live qualification and unchanged v3 math."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from agentbench.id24.questions import (
    NEW7, QuestionBindingError, build_questions, case_program, load_question_bank,
    compile_measured_reference, _objects,
)
from agentbench.id24.instructions import InstructionBindingError, model_instruction
from agentbench.initial_scene import SceneFactMissing, SceneFacts
from agentbench.storage import fingerprint, case_digest
from agentbench.structured_scoring import grade_structured_item
from agentbench.structured_reference import compile_item
from agentbench import datapaths

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="module")
def cases():
    return json.loads((datapaths.contract("scenes/unibench-id24-v1.json")).read_text())["cases"]


def _case(cases, task, index=0):
    return next(c for c in cases if c["task_name"] == task and c["layout_id"] == index)


def _private(bundle, suffix):
    return next(i for i in bundle["private_items"] if i["question_id"].endswith("." + suffix))


def _answer(item):
    r = item["reference"]
    if "canonical_plan" in r:
        v = r["canonical_plan"]["variants"][0]
        return {"steps": [{k: val for k, val in node.items() if k in {"id", "action", "object", "goal", "parameters"}} for node in v["nodes"]], "dependencies": v["edges"], "order": "parallel"}
    if "required_units" in r:
        return {"facts": [u["canonical_fact"] for u in r["required_units"]]}
    return {"order" if item["scoring_type"] == "sequence_pairs" else "value": r["value"]}


def _grade(item, answer):
    item = copy.deepcopy(item)
    item["eligibility"] = {"status": "eligible", "reason": "test_fixture_only"}
    return grade_structured_item(item, {"instance_id": item["instance_id"], "status": "normal", "answer_text": answer if isinstance(answer, str) else json.dumps(answer)})


@pytest.mark.needs_data
def test_all_cases_have_same_model_independent_bank_and_no_fake_reset(cases):
    counts = {}
    total = 0
    for c in cases:
        b = build_questions(c)
        assert not b["dispatch_ready"]
        assert {q["status"] for q in b["qualification"]} == {"pending"}
        assert all(i["truth_status"] != "verified" for i in b["private_items"])
        public = json.dumps(b["public_questions"])
        for private_token in ("source_documents", "canonical_plan", "source_directory", "final_object_poses", "case_contract_sha256", "native_scores"):
            assert private_token not in public
        signature = [(q["question_id"], q["question_en"], q["answer_schema"]) for q in b["public_questions"]]
        assert counts.setdefault(c["task_name"], signature) == signature
        total += len(signature)
    assert len(cases) == 120 and len(counts) == 24 and total == 645


@pytest.mark.needs_data
def test_all_preparable_references_score_full_with_existing_v3(cases):
    count = 0
    for c in cases:
        for item in build_questions(c)["private_items"]:
            if item["reference"]:
                result = _grade(item, _answer(item))
                assert result["score"] == 1, (item["instance_id"], result)
                assert result["grader_revision"] == "agentbench.lenient-matching.v3"
                count += 1
    assert count >= 200


@pytest.mark.needs_data
def test_new7_no_process_and_perception_never_filled_from_expert(cases):
    for task in NEW7:
        b = build_questions(_case(cases, task))
        assert b["process_contract"]["policy"] == "not_applicable_no_defined_subtasks"
        assert not b["process_contract"]["new_subtasks_invented"]
        assert all(not i["reference"] for i in b["private_items"] if i["dimension"] == "A")
        assert _private(b, "complete_plan")["reference"]["canonical_plan"]


@pytest.mark.needs_data
def test_native_case_order_is_not_the_old_fixed_order(cases):
    cover = [case_program(_case(cases, "cover_blocks", i))["uncover_order"] for i in range(5)]
    assert cover[:3] == [["red", "green", "blue"], ["green", "blue", "red"], ["blue", "red", "green"]]
    assert case_program(_case(cases, "fold_clothes", 4))["fold_order"] == ["bottom", "left_sleeve", "right_sleeve"]
    assert case_program(_case(cases, "pack_mixed_objects_into_box_v1", 1))["object_order"] == list("BDCA")
    assert case_program(_case(cases, "store_tools_in_toolbox", 4))["tool_order"] == ["wrench", "tape_measure", "pliers", "hammer"]
    assert case_program(_case(cases, "play_stacking_toy", 2))["groups"][0] == {"count": 3, "shape": "rectangular"}
    for i in range(5):
        p = case_program(_case(cases, "arrange_largest_number", i))
        assert len(p["native_scores"]) == p["digit_count"]


@pytest.mark.needs_data
def test_changed_pack_and_conveyor_do_not_inherit_wrong_goals(cases):
    pack = build_questions(_case(cases, "pack_mixed_objects_into_box_v1"))
    conveyor = build_questions(_case(cases, "match_and_pick_from_conveyor"))
    assert "front_direction" not in json.dumps(pack)
    assert "front_faces_left" not in json.dumps(pack["private_items"])
    assert "inside_basket" not in json.dumps(conveyor["private_items"])
    assert "reference image on the board" not in json.dumps(conveyor)


@pytest.mark.needs_data
def test_invalid_format_is_zero_and_semantic_alias_is_fair(cases):
    item = _private(build_questions(_case(cases, "clear_keyboard_then_close_laptop")), "clutter_destination")
    assert _grade(item, '{"value":"mouse mat","explanation":"correct"}')["score"] == 0
    assert _grade(item, '```json\n{"value":"mouse mat"}\n```')["score"] == 0
    for answer in ("mouse mat", "mouse pad", "the blue mouse mat"):
        assert _grade(item, {"value": answer})["score"] == 1
    for answer in ("not the mouse mat", "mouse mat or keyboard", "keyboard"):
        assert _grade(item, {"value": answer})["score"] == 0


@pytest.mark.needs_data
def test_order_and_hold_constraints_are_scored_not_discarded(cases):
    item = _private(build_questions(_case(cases, "hold_button_until_cue")), "complete_plan")
    answer = _answer(item)
    assert _grade(item, answer)["score"] == 1
    missing_cue = copy.deepcopy(answer)
    cue = next(n for n in missing_cue["steps"] if n["goal"] == "confirm")
    missing_cue["steps"].remove(cue)
    missing_cue["dependencies"] = [e for e in missing_cue["dependencies"] if cue["id"] not in e]
    assert _grade(item, missing_cue)["score"] < 1
    wrong_limit = copy.deepcopy(answer)
    release = next(n for n in wrong_limit["steps"] if "within_s" in n["parameters"])
    release["parameters"]["within_s"] = 10
    assert _grade(item, wrong_limit)["score"] < 1
    cover = _private(build_questions(_case(cases, "cover_blocks", 1)), "complete_plan")
    a = _answer(cover)
    a["dependencies"] = [[y, x] for x, y in a["dependencies"]]
    assert _grade(cover, a)["score"] < 1


@pytest.mark.needs_data
def test_reset_qualification_is_bound_to_case_and_images(cases):
    c = _case(cases, "set_button_colors")
    b = build_questions(c)
    reset = {"schema": "agentbench.id24.reset-facts.v1", "case_id": c["case_id"], "case_contract_sha256": b["case_contract_sha256"], "episode_id": "test_only", "native_step_id": 0, "reset_sha256": "a" * 64, "image_sha256": ["b" * 64], "questions": {}}
    qid = "set_button_colors.revised.button_count"
    reset["questions"][qid] = {"reference": {"value": 2}, "eligibility": {"status": "eligible"}, "evidence_sha256": "c" * 64}
    out = build_questions(c, reset)
    assert _private(out, "button_count")["truth_status"] == "verified"
    assert not out["dispatch_ready"]  # Other questions are still unqualified.
    with pytest.raises(QuestionBindingError, match="binding_mismatch"):
        build_questions(_case(cases, "set_button_colors", 1), reset)
    bad = copy.deepcopy(reset)
    bad["image_sha256"] = []
    with pytest.raises(QuestionBindingError, match="incomplete"):
        build_questions(c, bad)
    del reset["questions"][qid]["reference"]
    with pytest.raises(QuestionBindingError, match="without_current_reference"):
        build_questions(c, reset)


def test_bank_is_only_final24_tasks():
    b = load_question_bank()
    assert len(b["tasks"]) == 24
    assert "pour_by_language" not in b["tasks"]
    assert "pour_liquid_into_cup" in b["tasks"]
    assert b["tasks"]["match_and_pick_from_conveyor"]["semantic_task_name"] == "pick_from_conveyor_by_image"


class MeasuredScene:
    """Recipe unit fixture, never a claim that a simulator was reset."""
    def __init__(self, case):
        self.objects = _objects(case)
        self.instruction = model_instruction(case)["text"]
        self.id24_binding = {"case_contract_sha256": case_digest(case), "native_step_id": 0, "image_sha256": ["b" * 64], "source_task_sha256": case["runtime"]["task_source"]["sha256"], "mirror_axis_long_board_verified": True}
        self.hidden = set()
        self.colors = {"left_button": "red", "right_button": "red"}
    def visible_labels(self, labels, view="any"): return [label for label in labels if label not in self.hidden]
    def head_order(self, labels): return sorted(labels)
    def relative(self, subject, target): return "right"
    def upright(self, label): return "upright"
    def mirror_axis_geometry(self): return {"schema": "recipe-only-test-fixture"}
    def labels(self, *, category): return [label for label, row in self.objects.items() if row.get("category") == category]
    def trait(self, label, trait):
        if trait == "color": return self.colors.get(label, label)
        return self.objects[label].get("category") or self.objects[label].get("asset", "").split("/")[-2]


@pytest.mark.needs_data
def test_new7_measured_recipes_are_executable_and_visibility_sensitive(cases):
    bank = load_question_bank()
    for task in NEW7:
        c = _case(cases, task)
        scene = MeasuredScene(c)
        for q in bank["tasks"][task]["questions"]:
            if q["dimension"] == "A":
                result = compile_measured_reference(c, scene, q["question_id"])
                assert "value" in result["reference"]
                assert result["required_object_labels"]
                assert result["requirements"]["visible"]
    c = _case(cases, "set_button_colors")
    s = MeasuredScene(c)
    s.hidden = {"left_button"}
    result = compile_measured_reference(c, s, "set_button_colors.revised.button_count")
    assert result["reference"]["value"] == 1
    assert len(result["requirements"]["visibility_inventory"]) == 2
    s.id24_binding["image_sha256"] = ["not-a-sha"]
    with pytest.raises(QuestionBindingError, match="measured_scene_not_bound"):
        compile_measured_reference(c, s, "set_button_colors.revised.button_count")


@pytest.mark.needs_data
def test_measured_plan_rejects_wrong_reset_color_and_case(cases):
    c = _case(cases, "set_button_colors")
    s = MeasuredScene(c)
    result = compile_measured_reference(c, s, "set_button_colors.revised.complete_plan")
    assert result["reference"]["canonical_plan"]
    assert result["requirements"]["semantic"]
    s.colors["left_button"] = "green"
    with pytest.raises(SceneFactMissing, match="button_reset_colors_differ"):
        compile_measured_reference(c, s, "set_button_colors.revised.complete_plan")
    with pytest.raises(QuestionBindingError, match="measured_scene_not_bound"):
        compile_measured_reference(_case(cases, "set_button_colors", 1), s, "set_button_colors.revised.complete_plan")


@pytest.mark.needs_data
def test_cover_measured_uncover_order_uses_actual_image_position(cases):
    c = _case(cases, "cover_blocks", 1)
    scene = MeasuredScene(c)
    q = next(q for q in load_question_bank()["tasks"][c["task_name"]]["questions"] if q["question_id"].endswith("uncover_target_order"))
    result = compile_measured_reference(c, scene, q["question_id"])
    # Fixture image ordering: blue, green, red. ID2 requires green, blue, red.
    assert result["reference"]["value"] == ["middle", "left", "right"]


@pytest.mark.needs_data
def test_play_normalization_is_explicit_case_bound_and_does_not_edit_source(cases):
    from agentbench.id24.eval24_v3 import RULE, revised_instruction
    for c in cases:
        before = copy.deepcopy(c)
        r = model_instruction(c)
        assert c == before
        revised = revised_instruction(c)
        if revised is not None:
            # evaluation24 v3 wording replaces the earlier Play normalization.
            assert r["changed"] and r["rule"] == RULE and r["text"] == revised["text"]
            assert r["original_text"] == c["instruction"]["text"]
        if c["task_name"] != "play_stacking_toy":
            assert revised is not None or not r["changed"] and r["text"] == c["instruction"]["text"]
            continue
        if "pentagonal" in c["instruction"]["text"]:
            # The earlier source wording: normalized for the model, the source left untouched.
            assert r["changed"] and "pentagonal" in r["original_text"]
            b = build_questions(c)
            assert not b["dispatch_ready"]
            assert all(i["provenance"]["instruction_normalization_policy_sha256"] == r["policy_sha256"]
                       for i in b["private_items"])
        else:
            # RoboQuiz's scene instructions already name the five-pointed star: passed through unchanged.
            assert not r["changed"] and r["text"] == c["instruction"]["text"]
        assert "pentagonal" not in r["text"] and "five-pointed star" in r["text"]
        p = case_program(c)
        assert any(g["shape"] == "star-shaped" for g in p["groups"])
    changed = copy.deepcopy(_case(cases, "play_stacking_toy"))
    if (changed.get("runtime") or {}).get("family") == "roboquiz":
        # RoboQuiz scenes carry the shared evaluation set's instruction; it is never reworded.
        assert model_instruction(changed)["source"] == "roboquiz_evaluation_instruction"
        return
    changed["instruction"]["text"] = changed["instruction"]["text"].replace("pentagonal", "star-shaped")
    with pytest.raises(InstructionBindingError, match="source_binding_mismatch"):
        model_instruction(changed)


class MeasuredToyScene(MeasuredScene):
    """Use real calibrated projection/ordering; this is not a simulator reset."""
    projected = SceneFacts.projected
    head_order = SceneFacts.head_order
    relative = SceneFacts.relative
    center = SceneFacts.center

    def __init__(self, case):
        super().__init__(case)
        count = next(g["count"] for g in case_program(case)["groups"] if g["shape"] == "circular")
        # Label/insertion order intentionally differs from measured image order.
        points = [[0.4, -0.4, 2.0], [-0.4, 0.4, 2.0], [0.1, -0.4, 2.0]]
        self.objects = {f"circle{i}": {"category": "stackingblocks", "shape": "circular", "center_m": point, "center_verified": True} for i, point in enumerate(points[:count])}
        self.objects["square"] = {"category": "stackingblocks", "shape": "square", "center_m": [-0.7, 0.2, 2.0], "center_verified": True}
        self.objects["stack_base"] = {"category": "base", "center_m": [0.0, 0.0, 2.0], "center_verified": True}
        self.snapshot = SimpleNamespace(public={"measurements": {"cameras": {"cam_head": {
            "intrinsic_matrix": [[100.0, 0, 50.0], [0, 100.0, 50.0], [0, 0, 1.0]],
            "T_environment_camera_opencv": [[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]],
        }}}})

    def require(self, label): return self.objects[label]
    def trait(self, label, trait): return self.objects[label][trait]


@pytest.mark.needs_data
@pytest.mark.parametrize("index", range(5))
def test_play_perception_uses_same_leftmost_visible_circle_selector(cases, index):
    c = _case(cases, "play_stacking_toy", index)
    scene = MeasuredToyScene(c)
    expected = "circle0" if index == 0 else "circle1"
    bundle = build_questions(c)
    for suffix in ("piece_relative_position", "circular_piece_center"):
        qid = "play_stacking_toy.revised." + suffix
        question = next(q for q in bundle["public_questions"] if q["question_id"] == qid)
        assert "leftmost visible circular toy piece" in question["question_en"]
        generated = compile_measured_reference(c, scene, qid)
        assert {r["label"] for r in generated["requirements"]["visibility_inventory"]} == set(scene.labels(category="stackingblocks"))
        assert {"label": expected, "view": "cam_head"} in generated["requirements"]["visible"]
        if suffix == "piece_relative_position":
            assert generated["reference"]["value"] == ("above" if index == 0 else "below")
        else:
            row = generated["reference"]["objects"][0]
            assert row["id"] == expected
            assert row["center_m"] == scene.center(expected)
            item = _private(bundle, suffix)
            item["reference"] = generated["reference"]
            item = compile_item(item)
            answer = {"objects": [{"object": row["selector"], "center_m": row["center_m"]}], "frame": "environment_origin"}
            assert _grade(item, answer)["score"] == 1


@pytest.mark.needs_data
def test_play_leftmost_selector_respects_visibility_and_ambiguous_projection(cases):
    c = _case(cases, "play_stacking_toy", 4)
    scene = MeasuredToyScene(c)
    scene.hidden = {"circle1"}
    qid = "play_stacking_toy.revised.circular_piece_center"
    generated = compile_measured_reference(c, scene, qid)
    assert generated["reference"]["objects"][0]["id"] == "circle2"
    assert {"label": "circle1", "view": "cam_head"} in generated["requirements"]["visibility_inventory"]
    assert "circle1" not in generated["required_object_labels"]
    scene.hidden = {"circle0", "circle1", "circle2"}
    with pytest.raises(SceneFactMissing, match="no_visible_circular_toy_piece"):
        compile_measured_reference(c, scene, qid)
    scene.hidden.clear()
    scene.objects["circle2"]["center_m"][0] = -0.39
    with pytest.raises(SceneFactMissing, match="ambiguous_image_order_within_2px"):
        compile_measured_reference(c, scene, qid)


class MeasuredDigitScene(MeasuredScene):
    """Arrange recipe fixture: every digit visible and readable."""
    def __init__(self, case):
        super().__init__(case)
        for value, label in enumerate(sorted(self.labels(category="number"))):
            self.objects[label]["semantic"] = {"digit": value + 3}
    def labels(self, *, prefix=None, category=None):
        return [label for label, row in self.objects.items()
                if (category is None or row.get("category") == category)
                and (prefix is None or label.startswith(prefix))]
    def trait(self, label, trait):
        return self.objects[label]["semantic"][trait] if trait == "digit" else super().trait(label, trait)


def _steps(variant, drop=()):
    keep = [n for n in variant["nodes"] if n["id"] not in drop]
    ids = {n["id"] for n in keep}
    return {"steps": [{k: v for k, v in n.items() if k in {"id", "action", "object", "goal", "parameters"}} for n in keep],
            "dependencies": [e for e in variant["edges"] if set(e) <= ids], "order": "parallel"}


@pytest.mark.needs_data
def test_arrange_plan_accepts_final_reset_but_does_not_require_it(cases):
    """ID arrange instruction has no arm reset; the legacy recipe ended with one."""
    from agentbench.initial_plan_rules import compile_initial_plan
    from agentbench.initial_task_rules import Dependencies

    qid = "arrange_largest_number.revised.observation_conditional_complete_plan"
    c = _case(cases, "arrange_largest_number", 1)
    assert "reset" not in model_instruction(c)["text"].lower()
    scene = MeasuredDigitScene(c)
    generated = compile_measured_reference(c, scene, qid)["reference"]
    plan = generated["canonical_plan"]
    without, with_reset = plan["variants"]
    assert (without["id"], with_reset["id"]) == ("without_final_arm_reset", "with_final_arm_reset")
    # The with-reset variant is exactly the legacy robodojo17 recipe.
    legacy_scene = copy.copy(scene)
    legacy_scene.task_name = "arrange_largest_number"
    legacy = compile_initial_plan(legacy_scene, Dependencies())["canonical_plan"]["variants"][0]
    assert with_reset["nodes"] == legacy["nodes"] and with_reset["edges"] == legacy["edges"]
    reset = [n["id"] for n in with_reset["nodes"] if n["action"] == "reset"]
    assert len(reset) == 1 and without["nodes"] == [n for n in legacy["nodes"] if n["id"] not in reset]

    item = _private(build_questions(c), "observation_conditional_complete_plan")
    item["reference"] = generated
    item = compile_item(item)
    assert _grade(item, _steps(with_reset))["score"] == 1.0
    assert _grade(item, _steps(with_reset, drop=reset))["score"] == 1.0
    place = next(n["id"] for n in without["nodes"] if n["action"] == "place")
    assert _grade(item, _steps(with_reset, drop=[place]))["score"] < 1.0
