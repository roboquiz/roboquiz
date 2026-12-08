"""Independent end-to-end safety checks for versioned initial B grading.

These use public semantic descriptions and frozen typed reference facts. No
candidate, judge, simulator, or network is needed.
"""

from copy import deepcopy
import json
import os
from pathlib import Path

import pytest

from agentbench.storage import fingerprint
from agentbench.structured_reference import SEMANTIC, compile_item
from agentbench.structured_scoring import grade_structured_item


def fact(slot, subject, value):
    return {"slot": slot, "subject": subject, "value": value}


def item(facts, *, task="stack_bowls", dimension="B"):
    reference = {
        "required_units": [
            {
                "id": f"u{index}",
                "text_en": f["slot"] + " for " + str(f["subject"]),
                "canonical_fact": deepcopy(f),
                "reference_answer": deepcopy(f["value"]),
            }
            for index, f in enumerate(facts, 1)
        ],
        "exempt_tokens": [],
    }
    return compile_item(
        {
            "instance_id": f"{task}:125:safety",
            "task_name": task,
            "layout_id": 125,
            "question_id": f"{task}.revised.safety",
            "dimension": dimension,
            "aggregation_group": dimension,
            "scoring_type": "structured_semantic_units",
            "truth_mode": "runtime",
            "eligibility": {"status": "eligible"},
            "reference": reference,
        }
    )


def grade(reference, facts, **options):
    prediction = {
        "instance_id": reference["instance_id"],
        "status": "normal",
        "answer_text": json.dumps({"facts": facts}),
    }
    before = fingerprint({"item": reference, "prediction": prediction})
    result = grade_structured_item(reference, prediction, **options)
    assert fingerprint({"item": reference, "prediction": prediction}) == before
    assert result["status"] == "scored", result
    return result


BOWL_GOLD = [
    fact("stack_alignment", "bowls", "above_and_aligned"),
    fact("stack_structure", "bowls", "one_stable_stack"),
]
M3_FACTS = [
    fact("support_relation", "a moved bowl", "supported_by_another_bowl"),
    fact("stack_structure", "a moved bowl", "one_stable_stack"),
    fact("relative_position", "a moved bowl", "above_another_bowl"),
    fact("stack_alignment", "a moved bowl", "aligned_with_other_bowls"),
]


def test_saved_m3_semantics_cover_both_units_but_exact_policy_is_reproducible():
    reference = item(BOWL_GOLD)
    result = grade(reference, M3_FACTS)
    assert result["score"] == 1
    assert result["correct"] == result["required"] == 2
    assert result["bad_extra"] == 0
    exact = grade(reference, M3_FACTS, semantic_policy="exact-v2")
    assert exact["score"] == 0
    assert exact["correct"] == 0
    assert exact["bad_extra"] == 4
    assert result["scorer_revision"] != exact["scorer_revision"]


@pytest.mark.parametrize("subject", ["bowl", "bowls", "the bowl", "a moved bowl"])
def test_generic_goal_category_uses_registered_complete_tokens(subject):
    assert (
        grade(
            item(BOWL_GOLD), [fact(f["slot"], subject, f["value"]) for f in BOWL_GOLD]
        )["score"]
        == 1
    )


@pytest.mark.parametrize(
    "subject", ["bowling", "bowler", "bowlful", "unrelated bowl gadget"]
)
def test_subjects_do_not_match_by_substring_or_drop_unknown_qualifiers(subject):
    result = grade(
        item(BOWL_GOLD), [fact(f["slot"], subject, f["value"]) for f in BOWL_GOLD]
    )
    assert result["correct"] == 0


def test_a_category_keyword_alone_is_not_relation_coverage():
    result = grade(item(BOWL_GOLD), [fact("stack_alignment", "bowl", "bowl")])
    assert result["correct"] == 0


def test_split_facts_need_both_required_atoms():
    reference = item(BOWL_GOLD[:1])
    above = fact("relative_position", "a moved bowl", "above_another_bowl")
    aligned = fact("stack_alignment", "bowl", "aligned_with_other_bowls")
    assert grade(reference, [above])["score"] == 0
    assert grade(reference, [aligned])["score"] == 0
    assert grade(reference, [above, aligned])["score"] == 1


def test_split_facts_cannot_merge_different_object_identities():
    left = {"kind": "bowl", "color": "red", "position": "left"}
    right = {"kind": "bowl", "color": "blue", "position": "right"}
    reference = item([fact("stack_alignment", left, "above_and_aligned")])
    above_left = fact("relative_position", left, "above_another_bowl")
    aligned_right = fact("stack_alignment", right, "aligned_with_other_bowls")
    assert grade(reference, [above_left, aligned_right])["correct"] == 0


def test_stack_structure_alone_is_partial_not_full_relation_credit():
    assert grade(item(BOWL_GOLD), BOWL_GOLD[1:])["score"] == pytest.approx(0.5)


def test_equivalent_positive_duplicates_and_fact_order_are_neutral():
    reference = item(BOWL_GOLD)
    assert grade(reference, M3_FACTS * 4)["score"] == 1
    assert grade(reference, list(reversed(M3_FACTS)))["score"] == 1


@pytest.mark.parametrize(
    "contradiction",
    [
        fact("relative_position", "bowl", "below_another_bowl"),
        fact("stack_alignment", "bowl", "not_aligned"),
        fact("stack_alignment", "bowl", "not_above_and_aligned"),
    ],
)
def test_opposite_or_negated_alignment_cannot_be_repaired_by_positive_duplicates(
    contradiction,
):
    reference = item(BOWL_GOLD[:1])
    assert grade(reference, M3_FACTS + [contradiction])["correct"] == 0
    assert grade(reference, M3_FACTS * 8 + [contradiction])["correct"] == 0


def test_stack_negation_cancels_the_stack_unit_only():
    facts = M3_FACTS + [fact("stack_structure", "bowls", "not_one_stable_stack")]
    result = grade(item(BOWL_GOLD), facts)
    assert result["correct"] <= 1
    assert result["score"] <= 0.5


@pytest.mark.parametrize(
    "candidate",
    [
        "bottle",
        {"kind": "bottle"},
        {"kind": "bottle", "color": "red", "position": "left"},
        {"kind": "bottle", "color": "green", "position": "right"},
        {"kind": "bottle", "color": "green"},
        {"kind": "bottle", "position": "left"},
    ],
)
def test_specific_selector_retains_every_identity_attribute(candidate):
    subject = {"kind": "bottle", "color": "green", "position": "left"}
    reference = item(
        [
            fact(
                "category_target",
                subject,
                {"kind": "bowl", "color": "white", "position": "right"},
            )
        ],
        task="pour_by_language",
    )
    result = grade(
        reference,
        [
            fact(
                "category_target",
                candidate,
                {"kind": "bowl", "color": "white", "position": "right"},
            )
        ],
    )
    assert result["correct"] == 0


def test_specific_target_retains_color_and_direction():
    subject = {"kind": "bottle", "color": "red", "position": "left"}
    target = {"kind": "bowl", "color": "white", "position": "right"}
    reference = item(
        [fact("category_target", subject, target)], task="pour_by_language"
    )
    for bad_target in (
        {"kind": "bowl", "color": "black", "position": "right"},
        {"kind": "bowl", "color": "white", "position": "left"},
        {"kind": "bowl", "color": "white"},
        {"kind": "bowl"},
    ):
        assert (
            grade(reference, [fact("category_target", subject, bad_target)])["correct"]
            == 0
        )


@pytest.mark.parametrize("subject", ["bottle", "red_bottle", "right_red_button"])
def test_string_subject_color_position_and_kind_are_not_discarded(subject):
    reference = item(
        [fact("destination", "green_bottle", "inside_left_dustbin")],
        task="put_bottles_into_dustbin",
    )
    assert (
        grade(reference, [fact("destination", subject, "inside_left_dustbin")])[
            "correct"
        ]
        == 0
    )


def test_source_and_receiver_cannot_be_swapped():
    gold = [
        fact("source", "liquid_transfer", "left_bottle"),
        fact("receiver", "liquid_transfer", "right_handled_cup"),
    ]
    wrong = [
        fact("receiver", "liquid_transfer", "left_bottle"),
        fact("source", "liquid_transfer", "right_handled_cup"),
    ]
    assert grade(item(gold, task="pour_liquid_into_cup"), wrong)["correct"] == 0


def test_numeric_count_does_not_accept_boolean():
    reference = item(
        [fact("press_count", "left_red_button", 1)], task="press_by_number"
    )
    assert (
        grade(reference, [fact("press_count", "left_red_button", True)])["correct"] == 0
    )


def test_final_only_confirmation_does_not_mean_confirmation_after_each_phase():
    reference = item(
        [fact("confirm_after", "blue_button", "each_red_phase_complete")],
        task="press_by_number",
    )
    assert (
        grade(
            reference,
            [fact("confirm_after", "blue_button", "both_red_counts_complete")],
        )["correct"]
        == 0
    )


def test_historical_specific_slot_does_not_become_generic_current_slot():
    reference = item([fact("insertion_target", "key", "key_slot")], task="insert_key")
    assert (
        grade(reference, [fact("insertion_target", "key", "brown_base_slot")])[
            "correct"
        ]
        == 0
    )


@pytest.mark.parametrize("dimension", ["A", "C"])
def test_new_semantic_policy_does_not_relax_other_dimensions(dimension):
    reference = item(BOWL_GOLD, dimension=dimension)
    assert grade(reference, M3_FACTS)["score"] == 0
    assert grade(reference, BOWL_GOLD + BOWL_GOLD[:1])["score"] == pytest.approx(2 / 3)


def test_unrecognized_supplement_remains_auditable_without_inventing_falsehood():
    result = grade(
        item(BOWL_GOLD),
        BOWL_GOLD + [fact("destination", "bowls", "unregistered_claim")],
    )
    assert result["correct"] == 2
    assert result["bad_extra"] == 0
    assert "unregistered_claim" in json.dumps(result)


def test_all_existing_canonical_b_fixtures_still_receive_full_credit():
    source = Path(
        os.environ.get(
            "AGENTBENCH_F9_MANIFEST",
            "/nonexistent/set-the-environment-variable",
        )
    )
    if not source.exists():
        pytest.skip("Full source fixture path not configured")
    checked = 0
    for row in json.loads(source.read_text())["items"]:
        if row["dimension"] != "B" or row["eligibility"]["status"] != "eligible":
            continue
        compiled = compile_item(row)
        kind, reference = row["scoring_type"], row["reference"]
        if kind in SEMANTIC:
            answer = {"facts": compiled["structured_reference"]["facts"]}
        elif kind == "enum_exact":
            answer = {
                "value": reference.get("accepted_values", [reference.get("value")])[0]
            }
        elif kind == "sequence_pairs":
            answer = {"order": reference.get("sequences", reference.get("value"))}
        elif kind == "multiset_f1":
            answer = {"values": reference["value"]}
        else:
            raise AssertionError(f"Uncovered B scoring type: {kind}")
        result = grade_structured_item(
            compiled,
            {
                "instance_id": row["instance_id"],
                "status": "normal",
                "answer_text": json.dumps(answer),
            },
        )
        assert result["score"] == 1, (row["instance_id"], result)
        checked += 1
    assert checked >= 38
