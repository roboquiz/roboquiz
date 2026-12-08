"""Independent examples and counterexamples for deterministic B fact matching."""

import copy

import pytest

from agentbench.semantic_facts import REVISION, RULES_SHA256, match_facts


def fact(slot, subject, value):
    return {"slot": slot, "subject": subject, "value": value}


def item(*required, task="stack_bowls"):
    return {
        "task_name": task,
        "question_id": task + ".revised.goal",
        "structured_reference": {"facts": list(required)},
    }


@pytest.fixture
def bowls():
    return item(
        fact("stack_alignment", "bowls", "above_and_aligned"),
        fact("stack_structure", "bowls", "one_stable_stack"),
    )


@pytest.fixture
def m3_answer():
    return [
        fact("support_relation", "a moved bowl", "supported_by_another_bowl"),
        fact("stack_structure", "a moved bowl", "one_stable_stack"),
        fact("relative_position", "a moved bowl", "above_another_bowl"),
        fact("stack_alignment", "a moved bowl", "aligned_with_other_bowls"),
    ]


def test_saved_answer_composes_units_without_false_supplement(bowls, m3_answer):
    result = match_facts(bowls, m3_answer)
    assert (result["correct"], result["required"], result["bad_extra"]) == (2, 2, 0)
    trace = result["semantic_matching"]
    assert trace["revision"] == REVISION
    assert trace["rules_sha256"] == RULES_SHA256 and len(RULES_SHA256) == 64
    assert trace["matched_required_unit_indices"] == [0, 1]
    assert trace["supplements"]


@pytest.mark.parametrize("subject", ["bowl", "bowls", "the bowls", "a moved bowl"])
def test_registered_category_role_variants(bowls, subject):
    answer = [
        dict(row, subject=subject) for row in bowls["structured_reference"]["facts"]
    ]
    assert match_facts(bowls, answer)["correct"] == 2


@pytest.mark.parametrize(
    "subject",
    [
        "fishbowl",
        "bowling",
        "rainbowls",
        "bowl1",
        "red bowl",
        "left bowl",
        "two bowls",
        "all bowls",
        "broken bowl",
    ],
)
def test_substrings_and_unstated_identity_modifiers_are_not_aliases(bowls, subject):
    answer = [
        dict(row, subject=subject) for row in bowls["structured_reference"]["facts"]
    ]
    assert match_facts(bowls, answer)["correct"] == 0


def test_bowl_word_alone_has_no_relationship_credit(bowls):
    result = match_facts(bowls, [fact("stack_alignment", "bowl", "bowl")])
    assert result["correct"] == 0
    assert result["semantic_matching"]["unresolved_facts"]


def test_above_without_alignment_does_not_complete_unit(bowls):
    assert (
        match_facts(bowls, [fact("relative_position", "bowl", "above_another_bowl")])[
            "correct"
        ]
        == 0
    )
    assert (
        match_facts(bowls, [fact("stack_structure", "bowl", "one_stable_stack")])[
            "correct"
        ]
        == 1
    )


def test_stability_and_single_count_are_both_required(bowls):
    for value in ["stable_stack", "one_stack", "stacked", "two_stable_stacks"]:
        assert (
            match_facts(bowls, [fact("stack_structure", "bowl", value)])["correct"] == 0
        )
    answer = [
        fact("stack_structure", "bowl", "one_stack"),
        fact("stack_stability", "bowl", "stable"),
    ]
    assert match_facts(bowls, answer)["correct"] == 1


def test_wrong_subjects_cannot_jointly_complete_conjunction():
    q = item(fact("stack_alignment", "red bowls", "above_and_aligned"))
    answer = [
        fact("relative_position", "red bowl", "above_another_bowl"),
        fact("stack_alignment", "blue bowl", "aligned_with_other_bowls"),
    ]
    assert match_facts(q, answer)["correct"] == 0


@pytest.mark.parametrize(
    "negative", ["not_above_another_bowl", "below_another_bowl", "beside_other_bowls"]
)
def test_opposite_position_blocks_alignment_unit(bowls, m3_answer, negative):
    answer = m3_answer + [fact("relative_position", "bowl", negative)]
    result = match_facts(bowls, answer)
    assert result["correct"] < 2
    assert result["bad_extra"] == 0
    assert result["semantic_matching"]["conflicts"]


@pytest.mark.parametrize(
    "negative", ["not_aligned", "not_stacked", "unstable", "multiple_stacks"]
)
def test_negation_cannot_be_diluted_by_positive_duplicates(bowls, m3_answer, negative):
    slot = "stack_alignment" if negative == "not_aligned" else "stack_structure"
    answer = m3_answer * 5 + [fact(slot, "bowl", negative)]
    result = match_facts(bowls, answer)
    assert result["correct"] == 1
    assert result["bad_extra"] == 0


@pytest.mark.parametrize(
    "prefix", ["not", "no", "never", "do not", "does not", "is not", "are not"]
)
@pytest.mark.parametrize("relation", ["stacked together", "stacked with other bowls"])
def test_registered_ordinary_stack_negation_blocks_positive_stack(
    bowls, m3_answer, prefix, relation
):
    answer = m3_answer + [fact("stack_structure", "bowls", prefix + " " + relation)]
    result = match_facts(bowls, answer)
    assert (result["correct"], result["bad_extra"]) == (1, 0)
    assert result["semantic_matching"]["conflicts"]
    assert not any(
        row["fact_index"] == 4
        for row in result["semantic_matching"]["unresolved_facts"]
    )


@pytest.mark.parametrize("relation", ["stacked together", "stacked with other bowls"])
def test_bare_stacking_does_not_imply_stable_single_stack(bowls, relation):
    answer = [
        fact("stack_alignment", "bowl", "above_and_aligned"),
        fact("stack_structure", "bowl", relation),
    ]
    assert match_facts(bowls, answer)["correct"] == 1


@pytest.mark.parametrize("prefix", ["do not", "does not", "is not", "are not"])
def test_auxiliary_negation_blocks_registered_alignment(bowls, m3_answer, prefix):
    answer = m3_answer + [fact("stack_alignment", "bowl", prefix + " aligned")]
    assert match_facts(bowls, answer)["correct"] == 1


@pytest.mark.parametrize("alias", ["below", "under", "underneath"])
@pytest.mark.parametrize("prefix", ["not", "is not", "are not"])
def test_negated_direction_alias_is_canonicalized_after_prefix(alias, prefix):
    q = item(fact("support_relation", "support_blocks", "below"), task="build_tower")
    answer = [
        fact("support_relation", "support_blocks", "below"),
        fact("support_relation", "support_blocks", prefix + " " + alias),
    ]
    result = match_facts(q, answer)
    assert (result["correct"], result["bad_extra"]) == (0, 0)
    assert result["semantic_matching"]["conflicts"]
    assert not result["semantic_matching"]["unresolved_facts"]


@pytest.mark.parametrize(
    "slot,negative",
    [
        ("stack_alignment", "not_above_and_aligned"),
        ("stack_structure", "not_one_stable_stack"),
    ],
)
def test_denied_conjunction_blocks_its_whole_required_unit(
    bowls, m3_answer, slot, negative
):
    result = match_facts(bowls, m3_answer + [fact(slot, "bowl", negative)])
    assert (result["correct"], result["bad_extra"]) == (1, 0)
    assert result["semantic_matching"]["conflicts"]


def test_negative_conjunction_does_not_claim_each_atom_is_false():
    q = item(fact("relative_position", "bowl", "above"))
    answer = [
        fact("relative_position", "bowl", "above"),
        fact("stack_alignment", "bowl", "not_above_and_aligned"),
    ]
    assert match_facts(q, answer)["correct"] == 1


@pytest.mark.parametrize(
    "required,candidate",
    [
        ("below", "not_above"),
        ("above", "not_below"),
        ("beside", "not_above"),
        ("beside", "not_stacked"),
    ],
)
def test_negated_direction_is_not_proof_of_a_different_direction(required, candidate):
    q = item(fact("relative_position", "bowl", required))
    assert (
        match_facts(q, [fact("relative_position", "bowl", candidate)])["correct"] == 0
    )


def test_order_and_equivalent_duplicates_do_not_change_counts(bowls, m3_answer):
    first = match_facts(bowls, m3_answer)
    duplicated = match_facts(bowls, list(reversed(m3_answer * 3)))
    assert [first[k] for k in ("correct", "required", "bad_extra")] == [
        duplicated[k] for k in ("correct", "required", "bad_extra")
    ]
    assert duplicated["semantic_matching"]["duplicate_facts"]


def test_unknown_supplement_remains_auditable_without_credit_or_false_penalty(
    bowls, m3_answer
):
    extra = fact("mystery", "bowls", "quantum_balanced_in_a_spiral")
    result = match_facts(bowls, m3_answer + [extra])
    assert (result["correct"], result["bad_extra"]) == (2, 0)
    unresolved = result["semantic_matching"]["unresolved_facts"]
    assert any(row["fact"] == extra for row in unresolved)
    assert match_facts(bowls, [extra])["correct"] == 0


@pytest.mark.parametrize(
    "changes",
    [
        {"color": "blue"},
        {"position": "right"},
        {"head_index": 2},
        {"source_color": "blue"},
        {"role": "receiver"},
    ],
)
def test_all_explicit_selector_attributes_preserved(changes):
    selector = {
        "kind": "bottle",
        "color": "red",
        "position": "left",
        "head_index": 1,
        "source_color": "red",
        "role": "source",
    }
    q = item(fact("destination", selector, "cup"), task="pour_by_language")
    wrong = dict(selector, **changes)
    assert match_facts(q, [fact("destination", wrong, "cup")])["correct"] == 0
    incomplete = dict(selector)
    incomplete.pop(next(iter(changes)))
    assert match_facts(q, [fact("destination", incomplete, "cup")])["correct"] == 0


def test_nested_selector_boolean_is_not_numeric_identity():
    q = item(
        fact(
            "binding",
            {"kind": "bowl", "head_index": 1},
            {"kind": "bottle", "head_index": 2},
        )
    )
    assert (
        match_facts(
            q,
            [
                fact(
                    "binding",
                    {"kind": "bowl", "head_index": True},
                    {"kind": "bottle", "head_index": 2},
                )
            ],
        )["correct"]
        == 0
    )


def test_source_receiver_roles_cannot_be_swapped():
    q = item(
        fact("source", "liquid_transfer", "bottle"),
        fact("receiver", "liquid_transfer", "cup"),
        task="pour_liquid_into_cup",
    )
    answer = [
        fact("source", "liquid_transfer", "cup"),
        fact("receiver", "liquid_transfer", "bottle"),
    ]
    assert match_facts(q, answer)["correct"] == 0


def test_target_dictionary_is_not_swapped_or_stripped():
    source = {"kind": "bottle", "color": "red", "position": "left"}
    target = {"kind": "bowl", "color": "blue", "position": "right"}
    q = item(fact("category_target", source, target), task="pour_by_language")
    assert match_facts(q, [fact("category_target", target, source)])["correct"] == 0
    assert (
        match_facts(q, [fact("category_target", source, {"kind": "bowl"})])["correct"]
        == 0
    )


@pytest.mark.parametrize("value", [True, "1", False, "two"])
def test_boolean_and_string_are_not_required_numeric_counts(value):
    q = item(fact("selected_quantity", "toaster", 1), task="make_toast")
    assert match_facts(q, [fact("selected_quantity", "toaster", value)])["correct"] == 0


def test_unregistered_canonical_units_retain_exact_fallback():
    q = item(fact("insertion_target", "key", "brown_base_slot"), task="insert_key")
    assert (
        match_facts(q, copy.deepcopy(q["structured_reference"]["facts"]))["correct"]
        == 1
    )
    assert match_facts(q, [fact("insertion_target", "key", "key_slot")])["correct"] == 0
    q = item(
        fact("confirm_after", "blue_button", "both_red_counts_complete"),
        task="press_by_number",
    )
    assert (
        match_facts(q, [fact("confirm_after", "blue_button", "each_phase_complete")])[
            "correct"
        ]
        == 0
    )


def test_generic_role_alias_is_not_global():
    q = item(fact("destination", "bowls", "box"), task="pack_objects_into_box")
    assert match_facts(q, [fact("destination", "a moved bowl", "box")])["correct"] == 0


def test_shared_finite_category_variants_and_articles():
    q = item(fact("material", "building_blocks", True), task="build_tower")
    assert (
        match_facts(q, [fact("material", "the building block", True)])["correct"] == 1
    )
    assert (
        match_facts(q, [fact("material", "building block fragment", True)])["correct"]
        == 0
    )


def test_explicit_all_scope_and_source_roles_are_not_removed():
    q = item(fact("destination", "all_mugs", "rack"), task="hang_mugs")
    assert match_facts(q, [fact("destination", "mug", "rack")])["correct"] == 0
    q = item(fact("destination", "source_bowl", "rack"))
    assert (
        match_facts(q, [fact("destination", "receiver_bowl", "rack")])["correct"] == 0
    )


def test_wrong_existing_strict_unit_is_one_miss_not_extra():
    q = item(fact("count", "rings", 2), task="play_tic_tac_toe")
    result = match_facts(q, [fact("count", "ring", 3)])
    assert (result["correct"], result["required"], result["bad_extra"]) == (0, 1, 0)


def test_strict_fallback_conflicting_values_cannot_be_repaired_by_duplicate():
    q = item(fact("count", "rings", 2), task="play_tic_tac_toe")
    result = match_facts(q, [fact("count", "ring", 2)] * 4 + [fact("count", "ring", 3)])
    assert result["correct"] == 0
    assert result["semantic_matching"]["conflicts"]


def test_contradictory_extra_claims_are_one_extra_per_disputed_atom(bowls, m3_answer):
    extras = [
        fact("stack_stability", "blocks", "stable"),
        fact("stack_stability", "blocks", "unstable"),
    ]
    result = match_facts(bowls, m3_answer + extras * 3)
    assert (result["correct"], result["bad_extra"]) == (2, 1)


def test_malformed_rows_are_counted_and_inputs_unmodified(bowls, m3_answer):
    before = copy.deepcopy((bowls, m3_answer))
    result = match_facts(bowls, m3_answer + [{"slot": "x"}, None])
    assert (result["correct"], result["bad_extra"], result["format_errors"]) == (
        2,
        2,
        2,
    )
    assert (bowls, m3_answer) == before
