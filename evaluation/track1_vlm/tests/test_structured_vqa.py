"""Contract fixtures plus independently authored wrong/partial/alternative plans."""

import copy
import json
import os
from pathlib import Path
import pytest
from agentbench.structured_reference import compile_item
from agentbench.structured_scoring import grade_structured_item
from agentbench.structured_protocol import export_public_question, RESPONSE_CONTRACT

SOURCE = Path(
    os.environ.get(
        "AGENTBENCH_F9_MANIFEST",
        "/nonexistent/set-the-environment-variable",
    )
)
TEMPLATES = Path(
    os.environ.get(
        "AGENTBENCH_STRUCTURED_TEMPLATES",
        "/nonexistent/set-the-environment-variable",
    )
)


@pytest.fixture(scope="module")
def items():
    if not SOURCE.exists():
        pytest.skip("Full source fixture path not configured")
    return json.loads(SOURCE.read_text())["items"]


def gold_answer(item):
    r = item["reference"]
    kind = item["scoring_type"]
    c = compile_item(item)["structured_reference"]
    if kind == "scalar_exact":
        return {"count": r["value"]}
    if kind == "enum_exact":
        return {"value": r.get("accepted_values", [r.get("value")])[0]}
    if kind == "multiset_f1":
        return {"values": r["value"]}
    if kind == "sequence_pairs":
        return {"order": r.get("sequences", r.get("value"))}
    if kind == "equation_tokens":
        return {"tokens": r["value"]}
    if kind == "point3d_2cm":
        return {
            "objects": [
                {"object": o["aliases"][0], "center_m": copy.deepcopy(o["center_m"])}
                for o in r["objects"]
            ]
        }
    if kind != "C_plan_partial":
        return {"facts": c["facts"]}
    variant = c["variants"][0]
    steps = []
    groups = {}
    translated = {}
    for n in variant["nodes"]:
        fields = {
            k: copy.deepcopy(n[k]) for k in ("action", "object", "goal", "parameters")
        }
        key = (
            json.dumps(fields, sort_keys=True)
            if n["instance_id"] is not None
            else n["id"]
        )
        if key not in groups:
            fields["id"] = "s" + str(len(steps))
            steps.append(fields)
            groups[key] = fields
        elif (
            isinstance(groups[key]["object"], dict)
            and "all" not in groups[key]["object"]
        ):
            groups[key]["object"] = {"all": groups[key]["object"]}
        translated[n["id"]] = groups[key]["id"]
    edges = list(
        {
            (translated[a], translated[b])
            for a, b in variant["edges"]
            if translated[a] != translated[b]
        }
    )
    return {
        "steps": steps,
        "dependencies": [list(p) for p in edges],
        "order": "parallel",
    }


def grade(item, answer, **options):
    return grade_structured_item(
        compile_item(item),
        {
            "instance_id": item["instance_id"],
            "status": "normal",
            "answer_text": json.dumps(answer),
        },
        **options,
    )


def select(items, task, suffix=None):
    return copy.deepcopy(
        next(
            q
            for q in items
            if q["task_name"] == task
            and (
                q["dimension"] == "C"
                if suffix is None
                else q["question_id"].endswith(suffix)
            )
        )
    )


def test_full_2880_canonical_fixtures(items):
    assert len(items) == 2880
    errors = []
    ineligible = 0
    for q in items:
        result = grade(q, gold_answer(q))
        if q["eligibility"]["status"] != "eligible":
            assert result["score"] is None
            ineligible += 1
        elif result["score"] != 1:
            errors.append((q["instance_id"], result))
    assert ineligible == 1
    assert not errors, errors[:15]


def test_units_wrong_existing_slot_not_double_penalized(items):
    q = select(items, "push_T", "goal_and_method")
    a = gold_answer(q)
    a["facts"][1]["value"] = "wrong"
    assert grade(q, a)["score"] == pytest.approx(2 / 3)
    a["facts"].append(
        {"slot": "destination", "subject": "unknown", "value": "inside_box"}
    )
    semantic = grade(q, a)
    assert semantic["score"] == pytest.approx(2 / 3)
    assert semantic["semantic_matching"]["unresolved_facts"]
    assert grade(q, a, semantic_policy="exact-v2")["score"] == pytest.approx(2 / 4)
    a["facts"].pop()
    a["facts"].append(copy.deepcopy(a["facts"][0]))
    semantic = grade(q, a)
    assert semantic["score"] == pytest.approx(2 / 3)
    assert semantic["semantic_matching"]["duplicate_facts"]
    assert grade(q, a, semantic_policy="exact-v2")["score"] == pytest.approx(2 / 4)


def test_multiset_exempt_not_arbitrary_hidden_guesses(items):
    q = select(items, "arrange_largest_number", "visible_digit_values")
    r = q["reference"]
    assert grade(q, {"values": r["value"] + r["exempt_tokens"]})["score"] == 1
    assert grade(q, {"values": r["value"] + [100]})["score"] < 1
    assert grade(q, {"values": r["value"] + [r["value"][0]]})["score"] < 1


def test_coordinate_identity_boundary_and_extras(items):
    q = select(items, "arrange_largest_number", "visible_digit_positions")
    a = gold_answer(q)
    a["objects"][0]["center_m"][0] += 0.0200001
    result = grade(q, a)
    assert result["score"] == pytest.approx(2 / 3)
    assert grade(q, dict(a, frame="camera"))["score"] == 0
    a = gold_answer(q)
    a["objects"][0]["object"] = "unknown"
    # Since 2026-10-19 an unnamed point is paired by position: right place scores,
    # wrong place is a miss (not an extra).
    assert grade(q, a)["score"] == 1
    a["objects"][0]["center_m"][0] += 0.5
    assert grade(q, a)["score"] == pytest.approx(2 / 3)
    a = gold_answer(q)
    a["objects"].append(copy.deepcopy(a["objects"][0]))
    assert grade(q, a)["score"] == pytest.approx(3 / 4)
    a = gold_answer(q)
    e = q["reference"]["exempt_objects"][0]
    a["objects"].append(
        {"object": e["aliases"][0], "center_m": copy.deepcopy(e["center_m"])}
    )
    assert grade(q, a)["score"] == 1
    a["objects"][-1]["center_m"][0] += 1
    assert grade(q, a)["score"] == pytest.approx(3 / 4)


def test_c_independent_key_plan_wrong_target_and_reverse(items):
    q = select(items, "insert_key")
    steps = [
        {"id": "pick", "action": "pick", "object": {"kind": "key"}, "goal": "hold_key"},
        {
            "id": "pass",
            "action": "handover",
            "object": {"kind": "key"},
            "goal": "other_hand",
        },
        {
            "id": "insert",
            "action": "insert",
            "object": {"kind": "key"},
            "goal": "key_slot",
        },
        {
            "id": "turn",
            "action": "turn",
            "object": {"kind": "key"},
            "goal": "turn_while_inserted",
        },
    ]
    assert grade(q, {"steps": steps})["score"] == 1
    assert grade(q, {"steps": list(reversed(steps))})["score"] == 0.5
    wrong = copy.deepcopy(steps)
    wrong[2]["object"] = {"kind": "charger"}
    result = grade(q, {"steps": wrong})
    assert result["matched_nodes"] == 3 and result["score"] < 1


def test_c_explicit_wrong_pour_binding_never_repaired(items):
    q = select(items, "pour_by_language")
    a = gold_answer(q)
    a["steps"][0]["parameters"]["target"]["color"] = "wrong"
    assert grade(q, a)["matched_nodes"] == 6


def test_c_press_wrong_count_and_null_infrastructure(items):
    q = select(items, "press_by_number")
    a = gold_answer(q)
    a["steps"][0]["parameters"]["count"] = 100
    assert grade(q, a)["matched_nodes"] == 2
    result = grade_structured_item(
        compile_item(q),
        {
            "instance_id": q["instance_id"],
            "status": "infrastructure_missing",
            "reason": "HTTP_503",
        },
    )
    assert result["score"] is None and result["status"] == "infrastructure_missing"


def test_c_any_bowl_base_and_same_slice_duplicate(items):
    q = select(items, "stack_bowls")
    c = compile_item(q)["structured_reference"]
    for variant in c["variants"]:
        a = {
            "steps": [
                dict(
                    id="p" + str(i),
                    **{
                        k: copy.deepcopy(n[k])
                        for k in ("action", "object", "goal", "parameters")
                    },
                )
                for i, n in enumerate(variant["nodes"])
            ]
        }
        assert grade(q, a)["score"] == 1
    toast = select(items, "make_toast")
    a = gold_answer(toast)
    placements = [s for s in a["steps"] if s["goal"] == "toaster_slot"]
    placements[1]["object"] = copy.deepcopy(placements[0]["object"])
    assert grade(toast, a)["matched_nodes"] == 3


def test_c_all_scope_macro_and_explicit_hang_equivalent(items):
    q = select(items, "hang_mugs")
    a = gold_answer(q)
    body = {
        "id": "hang",
        "action": "hang",
        "object": {"var": "item"},
        "goal": "hang_by_handle",
        "parameters": {
            "target": {"kind": "rack_hook", "free": True},
            "part": "handle_opening",
        },
    }
    macro = {
        "steps": [
            {
                "id": "loop",
                "action": "for_each",
                "object": {"all": {"kind": "mug"}},
                "goal": "hang_by_handle",
                "parameters": {"body": [body]},
            }
        ]
    }
    assert grade(q, macro)["score"] == grade(q, a)["score"] == 1
    body["object"] = {"kind": "charger"}
    assert grade(q, macro)["score"] == 0


def test_json_invalid_and_partial_field_failure(items):
    q = select(items, "insert_key", "key_target")
    for text in [
        "",
        "not json",
        '{"facts":[],"facts":[]}',
        '{"score":1}',
        '{"facts":NaN}',
    ]:
        r = grade_structured_item(
            compile_item(q),
            {"instance_id": q["instance_id"], "status": "normal", "answer_text": text},
        )
        assert r["score"] == 0 and r["candidate_invalid"]
    q = select(items, "push_T", "goal_and_method")
    a = gold_answer(q)
    a["facts"][0] = {}
    result = grade(q, a)
    assert result["score"] == 0 and result["format_compliant"] is False
    assert result["content_score_ignored"] == pytest.approx(2 / 4)


def test_source_changed_canonical_rejected_as_evaluator_fault(items):
    q = compile_item(select(items, "arrange_largest_number", "visible_digit_values"))
    q["reference"]["value"] = [100]
    r = grade_structured_item(
        q,
        {
            "instance_id": q["instance_id"],
            "status": "normal",
            "answer_text": '{"values":[100]}',
        },
    )
    assert r["score"] is None and r["status"] == "structured_reference_error"


def test_public_templates_do_not_depend_on_layout_answers(items):
    templates = {
        q["question_id"]: q for q in json.loads(TEMPLATES.read_text())["questions"]
    }
    for q in items:
        source = {
            "instance_id": q["instance_id"],
            "question_id": q["question_id"],
            "question_en": q["question_en"],
        }
        pub = export_public_question(
            templates[q["question_id"]], source, q["scoring_type"]
        )
        assert not {
            "reference",
            "structured_reference",
            "eligibility",
            "required_object_labels",
            "exempt_object_labels",
        } & set(pub)
        assert pub["response_contract"] == RESPONSE_CONTRACT
        assert pub["question_en"] == templates[q["question_id"]]["question_en"]


def test_c_game_loop_until_full_has_finite_legal_recurrence(items):
    q = select(items, "play_tic_tac_toe")

    def step(i, action, goal):
        return {"id": i, "action": action, "object": {"kind": "game"}, "goal": goal}

    a = {
        "steps": [
            step("own", "select", "assigned_own_pieces"),
            step("first", "place", "empty_cell"),
            {
                "id": "turns",
                "action": "repeat",
                "object": {"kind": "game"},
                "goal": "board_full",
                "parameters": {
                    "until": "board_full",
                    "body": [
                        step("wait", "wait", "opponent_turn"),
                        step("move", "place", "empty_cell"),
                    ],
                },
            },
            step("done", "complete", "board_full"),
        ]
    }
    assert grade(q, a)["score"] == 1
    a["steps"][2]["parameters"]["body"].reverse()
    assert grade(q, a)["score"] < 1


def test_c_condition_entails_reachable_guard_without_guessing_future_object(items):
    q = select(items, "pick_from_conveyor_by_image")
    a = gold_answer(q)
    gate = next(s["id"] for s in a["steps"] if s["goal"] == "reachable_candidate")
    a["steps"] = [s for s in a["steps"] if s["id"] != gate]
    a["dependencies"] = [p for p in a["dependencies"] if gate not in p]
    pick = next(s for s in a["steps"] if s["goal"] == "matching_candidate")
    pick["condition"] = {
        "predicate": "reachable",
        "object": {"kind": "arriving_candidate"},
    }
    assert grade(q, a)["score"] == 1
    pick["condition"] = "wait until reachable"
    assert grade(q, a)["score"] < 1


def test_optional_observation_preserves_transitive_order_and_no_forced_observation(
    items,
):
    q = select(items, "insert_key")
    a = gold_answer(q)
    a.pop("dependencies")
    a.pop("order")
    a["steps"].insert(
        1,
        {
            "id": "look",
            "action": "observe",
            "object": {"kind": "scene"},
            "goal": "scene_observation",
        },
    )
    assert grade(q, a)["score"] == 1
    a["steps"][1] = {
        "id": "grip",
        "action": "grasp",
        "object": {"kind": "key"},
        "goal": "secure_grasp",
    }
    assert grade(q, a)["score"] == 1
    a["steps"][1]["object"] = {"kind": "bottle"}
    assert grade(q, a)["score"] < 1


def test_types_do_not_allow_boolean_as_count_unit_or_wrong_coordinate_kind(items):
    q = select(items, "press_by_number", "press_requirements")
    a = gold_answer(q)
    expected = a["facts"][1]["value"]
    a["facts"][1]["value"] = bool(expected)
    assert grade(q, a)["score"] == pytest.approx(2 / 3)
    q = select(items, "arrange_largest_number", "visible_digit_positions")
    a = gold_answer(q)
    digit = int(q["reference"]["objects"][0]["aliases"][0])
    a["objects"][0]["object"] = {"kind": "charger", "digit": digit}
    # The wrong kind binds nothing by name; the point is then paired by position.
    graded = grade(q, a)
    assert graded["bound_by_position"] == 1 and graded["score"] == 1


def test_qualification_can_drop_unit_but_must_keep_typed_facts(items):
    q = select(items, "push_T", "goal_and_method")
    c = compile_item(q)
    for u, f in zip(
        q["reference"]["required_units"], c["structured_reference"]["facts"]
    ):
        u["canonical_fact"] = f
    q["reference"]["required_units"].pop()
    a = {"facts": [u["canonical_fact"] for u in q["reference"]["required_units"]]}
    assert grade(q, a)["score"] == 1


def test_guard_subject_and_repeated_ambiguous_objects_are_not_repaired(items):
    q = select(items, "pick_from_conveyor_by_image")
    a = gold_answer(q)
    gate = next(s["id"] for s in a["steps"] if s["goal"] == "reachable_candidate")
    a["steps"] = [s for s in a["steps"] if s["id"] != gate]
    a["dependencies"] = [p for p in a["dependencies"] if gate not in p]
    pick = next(s for s in a["steps"] if s["goal"] == "matching_candidate")
    pick["condition"] = {"predicate": "reachable", "object": {"kind": "key"}}
    assert grade(q, a)["matched_nodes"] == 4
    q = select(items, "hang_mugs")
    a = {
        "steps": [
            {
                "id": str(i),
                "action": "hang",
                "object": {"kind": "mug"},
                "goal": "hang_by_handle",
            }
            for i in range(3)
        ]
    }
    assert grade(q, a)["matched_nodes"] == 1


def test_explicit_wrong_sort_direction_and_condition_invalidate_contents(items):
    q = select(items, "arrange_largest_number")
    a = gold_answer(q)
    a["steps"][0]["parameters"]["direction"] = "ascending"
    assert grade(q, a)["matched_nodes"] == 3
    q = select(items, "insert_key")
    a = gold_answer(q)
    a["steps"][1]["condition"] = {"predicate": "handover_needed"}
    assert grade(q, a)["matched_nodes"] == 3


def test_invalid_existing_coordinate_is_missing_not_double_penalized(items):
    q = select(items, "arrange_largest_number", "visible_digit_positions")
    a = gold_answer(q)
    first = copy.deepcopy(a["objects"][0])
    a["objects"][0]["center_m"] = None
    result = grade(q, a)
    # v2 (user, 2026-10-21): a format error scores the whole answer 0; the
    # content score the malformed answer would have had is kept for audit.
    assert result["score"] == 0 and not result["format_compliant"]
    assert result["content_score_ignored"] == pytest.approx(2 / 3)
    a["objects"].append(first)
    result = grade(q, a)
    assert result["score"] == 0
    assert result["content_score_ignored"] == pytest.approx(2 / 4)


def test_symbol_json_number_and_boolean_enum_are_canonical(items):
    q = select(items, "solve_equation", "missing_symbol")
    assert grade(q, {"value": int(q["reference"]["value"])})["score"] == 1
    q = select(items, "play_tic_tac_toe", "board_occupancy")
    assert grade(q, {"value": False})["score"] == 1


def test_for_each_preserves_distinct_indistinguishable_instances(items):
    q = select(items, "play_stacking_toy")
    body = [
        {"id": str(i), "action": act, "object": {"var": "item"}, "goal": goal}
        for i, (act, goal) in enumerate(
            [
                ("match", "compatible_peg"),
                ("align", "piece_opening_to_peg"),
                ("place", "peg_engaged"),
            ]
        )
    ]
    answer = {
        "steps": [
            {
                "id": "all",
                "action": "select",
                "object": {"kind": "toy_pieces"},
                "goal": "all_movable_pieces",
            },
            {
                "id": "loop",
                "action": "for_each",
                "object": {"all": {"kind": "toy_piece"}},
                "goal": "peg_engaged",
                "parameters": {"body": body},
            },
        ]
    }
    assert grade(q, answer)["score"] == 1


def test_final_pack_template_metadata_is_current_and_question_logic_unchanged(items):
    import importlib.util

    script = (
        Path(__file__).resolve().parents[1] / "scripts/build_structured_reference.py"
    )
    spec = importlib.util.spec_from_file_location(
        "structured_pack_builder_test", script
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    original = json.loads(TEMPLATES.read_text())
    types = {q["question_id"]: q["scoring_type"] for q in items}
    current = module.finalized_templates(original, types, "test-source-sha")
    assert current["status"] == "implemented_structured_protocol"
    assert current["runtime_template_file"] == "question_templates.json"
    assert current["provenance"]["absolute_source_paths_are_provenance_only"]
    assert "source_public_manifest" not in current
    assert (
        current["provenance"]["source_public_manifest"]
        == original["source_public_manifest"]
    )
    assert current["family_catalog"] == original["family_catalog"]
    assert len(current["questions"]) == 144
    for before, after in zip(original["questions"], current["questions"]):
        assert {k: v for k, v in after.items() if k != "scoring_type"} == before
    constraints = " ".join(current["design_constraints"]).lower()
    assert "future answer schema" not in constraints
    assert "this json changes no current scorer" not in constraints
    assert "scoring is deterministic" in constraints
    assert (
        "arbitrary natural-language if or while programs are not accepted"
        in constraints
    )
