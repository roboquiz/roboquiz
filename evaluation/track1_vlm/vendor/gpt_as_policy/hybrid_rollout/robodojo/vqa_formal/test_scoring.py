"""Independent expected-result regressions for candidate and grader failure modes."""
import copy
import json
import math
import unittest

from .aggregation import aggregate
from .cli import grade_dataset
from .judge import FixtureProvider, JudgeFailure, SemanticJudge, value_public_contract
from .kernel import score_points, score_sequence
from .parsing import parse_answer
from .schema import ContractError, EvidenceError, fingerprint, span_for, validate_item, validate_span
from .scoring import apply_evidence, grade_item


def item(kind="scalar_exact", reference=None, *, task="task", dim="A", group="A1", layout=100):
    return {"instance_id": f"{task}/{layout}/{kind}/{dim}", "task_name": task,
        "layout_id": layout, "question_id": f"{task}.{kind}.{dim}", "dimension": dim,
        "aggregation_group": group, "question_en": "Answer the requested scene fact.",
        "public_instruction_en": "Complete the task.", "scoring_type": kind,
        "eligibility": {"status": "eligible"}, "reference": reference or {"value": 4}}


def prediction(contract, answer="", status="normal"):
    return {"instance_id": contract["instance_id"], "status": status, "answer_text": answer}


def unit_item(count=2):
    return item("structured_semantic_units", {"required_units": [
        {"id": f"u{i}", "text_en": f"Fact {i} is present."} for i in range(1, count + 1)]}, dim="B", group="B1")


def units_response(answer, flags, *, extras=0):
    return {"units": [{"unit_id": f"u{i}", "correct": flag,
        "span": span_for(answer, answer) if flag else None, "reason": "fixture evidence"}
        for i, flag in enumerate(flags, 1)], "bad_extra": [
            {"span": span_for(answer, answer), "reason": "invented extra object"} for _ in range(extras)],
        "diagnostics": []}


def plan_item(*, color=False):
    ref = {"variants": [{"id": "main", "nodes": [
        {"id": "pick", "text_en": "Pick the orange block.", "action": "pick", "object": "block",
         "critical_fact_ids": ["block_color"] if color else []},
        {"id": "place", "text_en": "Place the block on the pad.", "action": "place", "object": "block", "goal": "pad"}],
        "edges": [["pick", "place"]], "optional_steps": ["verify"]}],
        "grounded_facts": [{"id": "block_color", "text_en": "The block is orange.",
            "object": "block", "attribute": "color", "value": "orange"}] if color else []}
    return item("C_plan_partial", ref, dim="C", group="C1")


def plan_responses(answer, *, reverse=False, color=None, missing_place=False,
                   contradiction=False, optional=False):
    span = span_for(answer, answer)
    attributes = {"color": color} if color else {}
    nodes = [{"id": "p1", "text_en": "Pick block", "action": "pick", "object": "block",
              "goal": None, "attributes": attributes, "span": span}]
    if not missing_place:
        nodes.append({"id": "p2", "text_en": "Place on pad", "action": "place", "object": "block",
                      "goal": "pad", "attributes": {}, "span": span})
    edges = [] if missing_place else ([["p2", "p1"]] if reverse else [["p1", "p2"]])
    if optional:
        nodes.append({"id": "check", "text_en": "Verify", "attributes": {}, "span": span})
        edges = [["p1", "check"], ["check", "p2"]]
    extraction = {"nodes": nodes, "before": edges, "diagnostics": []}
    expanded = [{**copy.deepcopy(node), "source_id": node["id"]} for node in nodes]
    matches = [{"reference_id": "pick", "predicted_id": "p1", "span": span,
                "rationale": "candidate pick", "contradicted_fact_ids": ["block_color"] if contradiction else []}]
    if not missing_place:
        matches.append({"reference_id": "place", "predicted_id": "p2", "span": span,
            "rationale": "candidate placement", "contradicted_fact_ids": []})
    matching = {"variants": [{"variant_id": "main", "predicted_nodes": expanded,
        "matches": matches, "predicted_before": edges,
        "optional_predicted_ids": ["check"] if optional else [], "diagnostics": []}]}
    return extraction, matching


class BasicGradingTests(unittest.TestCase):
    def test_scalar_negation_comparison_uncertainty_refusal_context_not_auto_correct(self):
        for answer in ("There are more than 4 digits.",
            "There are at least 4 digits.", "There are about four blocks.",
            "I cannot answer. The number 4 is just an example.",
            "Maybe four blocks.", "Four or more.", "4 is just an example."):
            with self.subTest(answer=answer):
                result = grade_item(item(), prediction(item(), answer))
                self.assertEqual((result["status"], result["score"]), ("normalization_pending", None))

    def test_non_count_prose_after_numeral_is_not_a_direct_count(self):
        for answer in ("There are 4 digits missing.", "There are 4 digits excluded.",
            "There are 4 digits absent.", "There are 4 digits in this hypothetical claim.",
            "There are 4 extremely unlikely guesses."):
            self.assertEqual(grade_item(item(), prediction(item(), answer))["status"], "normalization_pending", answer)
        self.assertEqual(grade_item(item(), prediction(item(), "There are four digit blocks."))["score"], 1)

    def test_enum_uncertainty_refusal_negation_metalanguage_not_auto_correct(self):
        contract = item("enum_exact", {"value": "blue"})
        for answer in ("The word blue is not my answer.",
            "It might be blue.", "It is probably blue.",
            "Blue is just an example.", "The blue button is on the right."):
            with self.subTest(answer=answer):
                result = grade_item(contract, prediction(contract, answer))
                self.assertEqual((result["status"], result["score"]), ("normalization_pending", None))

    def test_definite_negative_and_inability_are_candidate_zero(self):
        for contract, answer in ((item(), "There are not 4 digits."),
            (item("enum_exact", {"value": "blue"}), "I cannot tell whether it is blue."),
            (item("enum_exact", {"value": "blue"}), "It is not blue.")):
            result = grade_item(contract, prediction(contract, answer))
            self.assertEqual((result["status"], result["score"], result["candidate_invalid"]), ("scored", 0, True))

    def test_scalar_correct_word(self):
        result = grade_item(item(), prediction(item(), "There are four blocks."))
        self.assertEqual(result["score"], 1)

    def test_enum_conflicting_subject_is_not_ignored(self):
        contract = item("enum_exact", {"value": "blue"})
        self.assertEqual(grade_item(contract, prediction(contract, "The red digit blocks are blue."))["status"], "normalization_pending")

    def test_scalar_miscount_and_negative_are_normal_zero(self):
        for answer in ("6", "-4"):
            result = grade_item(item(), prediction(item(), answer))
            self.assertEqual((result["status"], result["score"]), ("scored", 0))

    def test_empty_answer_is_omission_not_api_fault(self):
        self.assertEqual(grade_item(item(), prediction(item()))["score"], 0)

    def test_multiple_numbers_need_normalization(self):
        result = grade_item(item(), prediction(item(), "Four blocks, or perhaps five."))
        self.assertIsNone(result["score"])
        self.assertEqual(result["status"], "normalization_pending")

    def test_api_missing_is_null(self):
        result = grade_item(item(), prediction(item(), status="infrastructure_missing"))
        self.assertIsNone(result["score"])
        self.assertEqual(result["status"], "infrastructure_missing")

    def test_ineligible_visibility_is_null(self):
        contract = item()
        contract["eligibility"] = {"status": "ineligible", "reason": "count cannot be established"}
        result = grade_item(contract, prediction(contract, "4"))
        self.assertEqual((result["status"], result["score"]), ("ineligible", None))

    def test_pending_truth_cannot_be_zero(self):
        contract = item()
        contract["eligibility"] = {"status": "pending", "reason": "truth not frozen"}
        self.assertEqual(grade_item(contract, prediction(contract, "4"))["status"], "pending")

    def test_enum_paraphrase_and_wrong_color(self):
        contract = item("enum_exact", {"value": "blue"})
        self.assertEqual(grade_item(contract, prediction(contract, "The blocks are blue."))["score"], 1)
        self.assertEqual(grade_item(contract, prediction(contract, "orange"))["score"], 0)

    def test_negated_enum_not_silently_accepted(self):
        contract = item("enum_exact", {"value": "blue"})
        self.assertEqual(grade_item(contract, prediction(contract, "not blue"))["status"], "normalization_pending")

    def test_enum_extracts_requested_property_not_incidental_color(self):
        contract = item("enum_exact", {"value": "cuboid"})
        answer = "The white body is rectangular."
        self.assertEqual(grade_item(contract, prediction(contract, answer))["status"], "normalization_pending")
        contract["reference"]["aliases"] = {"cuboid": ["rectangular"]}
        self.assertEqual(grade_item(contract, prediction(contract, answer))["score"], 1)

    def test_relative_direction_with_incidental_color_is_unambiguous(self):
        contract = item("enum_exact", {"value": "right"})
        self.assertEqual(grade_item(contract, prediction(contract, "The red block is right of the pad."))["score"], 1)

    def test_enum_multiple_correct_possible_symbols(self):
        contract = item("enum_exact", {"accepted_values": ["*", "+"]})
        self.assertEqual(grade_item(contract, prediction(contract, "+"))["score"], 1)

    def test_multiset_omission_and_false_positive(self):
        contract = item("multiset_f1", {"value": [1, 2, 3]})
        self.assertAlmostEqual(grade_item(contract, prediction(contract, "[1,2]"))["score"], .8)
        self.assertAlmostEqual(grade_item(contract, prediction(contract, "[1,2,3,9]"))["score"], 6 / 7)

    def test_multiset_duplicate_instances_not_deduplicated(self):
        contract = item("multiset_f1", {"value": [2, 2, 3]})
        self.assertAlmostEqual(grade_item(contract, prediction(contract, "[2,3]"))["score"], .8)

    def test_real_hidden_extra_neutral_and_unknown_extra_penalized(self):
        contract = item("multiset_f1", {"value": [1, 2], "exempt_tokens": [3]})
        self.assertEqual(grade_item(contract, prediction(contract, "[1,2,3]"))["score"], 1)
        self.assertAlmostEqual(grade_item(contract, prediction(contract, "[1,2,9]"))["score"], .8)

    def test_hidden_same_digit_does_not_steal_required_occurrence(self):
        contract = item("multiset_f1", {"value": [2, 3], "exempt_tokens": [2]})
        self.assertEqual(grade_item(contract, prediction(contract, "[2,3,2]"))["score"], 1)

    def test_true_empty_inventory_is_one_not_ineligible(self):
        contract = item("multiset_f1", {"value": []})
        self.assertEqual(grade_item(contract, prediction(contract, "[]"))["score"], 1)

    def test_category_aliases_preserve_physical_equivalence(self):
        contract = item("multiset_f1", {"value": ["action camera", "phone"],
            "token_aliases": {"action camera": ["action cam"], "phone": ["mobile phone"]}})
        self.assertEqual(grade_item(contract, prediction(contract, '["action cam","mobile phone"]'))["score"], 1)

    def test_distinct_category_inventory_deduplicates_categories(self):
        contract = item("multiset_f1", {"value": ["hammer", "pliers"], "deduplicate_categories": True})
        self.assertEqual(grade_item(contract, prediction(contract, '["hammer","hammer","pliers"]'))["score"], 1)

    def test_sequence_reverse_keeps_content_half(self):
        contract = item("sequence_pairs", {"value": [1, 2, 3]}, group="A3")
        result = grade_item(contract, prediction(contract, "[3,2,1]"))
        self.assertEqual((result["membership_f1"], result["score"]), (1, .5))

    def test_sequence_missing_pair_endpoint_keeps_coverage_explicit(self):
        result = score_sequence([1, 2, 3], [1])
        self.assertEqual(result["matched_order_pairs"], 0)
        self.assertEqual(result["score"], .25)

    def test_ambiguous_reference_pair_excluded_before_submission(self):
        result = score_sequence([1, 3, 4, 5], [1, 4, 3, 5],
            required_pairs=[[1, 3], [1, 4], [1, 5], [3, 5], [4, 5]])
        self.assertEqual(result["score"], 1)
        self.assertEqual(result["excluded_reference_pairs"], 1)
        self.assertAlmostEqual(result["reference_pair_observability_coverage"], 5 / 6)

    def test_pair_mask_does_not_make_missing_member_neutral(self):
        result = score_sequence([1, 3, 4], [1, 3], required_pairs=[[1, 3], [1, 4]])
        self.assertAlmostEqual(result["score"], .8)

    def test_inconsistent_pair_mask_rejected(self):
        with self.assertRaises(ContractError):
            score_sequence([1, 2], [1, 2], required_pairs=[[2, 1]])

    def test_two_sequences_equal_weight(self):
        contract = item("sequence_pairs", {"sequences": [[1, 2], [3, 4]]}, group="A3")
        self.assertEqual(grade_item(contract, prediction(contract, "[[1,2],[4,3]]"))["score"], .75)

    def test_empty_multi_sequence_answer_is_candidate_omission_zero(self):
        contract = item("sequence_pairs", {"sequences": [[1, 2], [3, 4]]}, group="A3")
        result = grade_item(contract, prediction(contract, ""))
        self.assertEqual((result["status"], result["score"]), ("scored", 0))

    def test_equation_partial_slots_no_solving(self):
        contract = item("equation_tokens", {"value": ["?", "-", 7, "=", 1]})
        self.assertEqual(grade_item(contract, prediction(contract, "? - 7 = 1"))["score"], 1)
        self.assertEqual(grade_item(contract, prediction(contract, "[8,\"-\",7,\"=\",1]"))["score"], .8)

    def test_equation_omitted_slot_does_not_shift_rest(self):
        contract = item("equation_tokens", {"value": ["?", "-", 7, "=", 1]})
        self.assertEqual(grade_item(contract, prediction(contract, "[null,\"-\",7,\"=\",1]"))["score"], .8)

    def test_bad_reference_count_rejected_not_candidate_fault(self):
        contract = item(reference={"value": -1})
        with self.assertRaises(ContractError):
            grade_item(contract, prediction(contract, "4"))


class CoordinateTests(unittest.TestCase):
    def setUp(self):
        self.objects = [{"id": "red", "aliases": ["red block"], "center_m": [0, 0, 0]},
                        {"id": "blue", "aliases": ["blue block"], "center_m": [1, 0, 0]}]

    def test_exact_2cm_boundary_and_outside(self):
        for offset, expected in ((.02, 1), (.020001, 0)):
            result = score_points(self.objects[:1], [{"object_id": "red", "center_m": [offset, 0, 0]}])
            self.assertEqual(result["score"], expected)

    def test_euclidean_not_per_axis(self):
        result = score_points(self.objects[:1], [{"object_id": "red", "center_m": [.015, .015, 0]}])
        self.assertEqual(result["score"], 0)

    def test_identity_not_coordinate_nearest_neighbor(self):
        result = score_points(self.objects, [{"object_id": "red", "center_m": [1, 0, 0]},
            {"object_id": "blue", "center_m": [0, 0, 0]}])
        self.assertEqual(result["score"], 0)

    def test_omission_and_extra(self):
        result = score_points(self.objects, [{"object_id": "red", "center_m": [0, 0, 0]},
            {"object_id": "green", "center_m": [2, 0, 0]}])
        self.assertAlmostEqual(result["score"], 1 / 3)
        self.assertEqual((result["missing"], result["bad_extra"]), (1, 1))

    def test_duplicate_coordinate_first_occurrence_not_best(self):
        result = score_points(self.objects[:1], [{"object_id": "red", "center_m": [1, 0, 0]},
            {"object_id": "red", "center_m": [0, 0, 0]}])
        self.assertEqual((result["score"], result["bad_extra"]), (0, 1))

    def test_exempt_coordinate_neutral(self):
        result = score_points(self.objects[:1], [{"object_id": "red", "center_m": [0, 0, 0]},
            {"object_id": "hidden", "center_m": [99, 99, 99]}], exempt_ids=["hidden"])
        self.assertEqual(result["score"], 1)

    def test_verified_exempt_coordinate_only_correct_output_is_neutral(self):
        exempt = [{"id": "hidden", "center_m": [2, 0, 0]}]
        result = score_points(self.objects[:1], [{"object_id": "red", "center_m": [0, 0, 0]},
            {"object_id": "hidden", "center_m": [2.01, 0, 0]}], exempt_objects=exempt)
        self.assertEqual((result["score"], result["neutral_exempt_outputs"]), (1, 1))
        result = score_points(self.objects[:1], [{"object_id": "red", "center_m": [0, 0, 0]},
            {"object_id": "hidden", "center_m": [3, 0, 0]}], exempt_objects=exempt)
        self.assertEqual((result["score"], result["bad_extra"]), (.5, 1))

    def test_verified_exempt_duplicate_penalized_without_cherry_picking(self):
        exempt = [{"id": "hidden", "center_m": [2, 0, 0]}]
        result = score_points(self.objects[:1], [{"object_id": "red", "center_m": [0, 0, 0]},
            {"object_id": "hidden", "center_m": [2, 0, 0]},
            {"object_id": "hidden", "center_m": [2, 0, 0]}], exempt_objects=exempt)
        self.assertEqual((result["score"], result["bad_extra"]), (.5, 1))

    def test_nonfinite_hidden_coordinate_never_bypasses_validation(self):
        for optional in ({"exempt_ids": ["hidden"]},
                         {"exempt_objects": [{"id": "hidden", "center_m": [2, 0, 0]}]}):
            with self.assertRaises(ContractError):
                score_points(self.objects[:1], [{"object_id": "hidden", "center_m": [math.nan, 0, 0]}], **optional)

    def test_wrong_frame_zero_with_diagnostic(self):
        result = score_points(self.objects[:1], [{"object_id": "red", "center_m": [0, 0, 0]}], frame="camera")
        self.assertEqual((result["score"], result["frame_valid"]), (0, False))

    def test_three_thresholds_and_coverage(self):
        result = score_points(self.objects, [{"object_id": "red", "center_m": [.015, 0, 0]}])
        self.assertEqual((result["accuracy_1cm"], result["accuracy_2cm"], result["accuracy_5cm"], result["coverage"]), (0, .5, .5, .5))

    def test_public_alias_binding_json(self):
        contract = item("point3d_2cm", {"objects": self.objects}, group="A2")
        result = grade_item(contract, prediction(contract, '{"red block":[0,0,0],"blue block":[1,0,0]}'))
        self.assertEqual(result["score"], 1)

    def test_no_identity_anonymous_coordinates_not_guessed(self):
        contract = item("point3d_2cm", {"objects": self.objects}, group="A2")
        self.assertEqual(grade_item(contract, prediction(contract, "[[0,0,0],[1,0,0]]"))["status"], "normalization_pending")

    def test_single_requested_target_accepts_bare_xyz_without_nearest_match(self):
        contract = item("point3d_2cm", {"objects": self.objects[:1],
            "exempt_objects": self.objects[1:]}, group="A2")
        self.assertEqual(grade_item(contract, prediction(contract, "[0,0,0]"))["score"], 1)
        self.assertEqual(grade_item(contract, prediction(contract, "[1,0,0]"))["score"], 0)

    def test_multiple_requested_targets_cannot_use_bare_xyz(self):
        contract = item("point3d_2cm", {"objects": self.objects}, group="A2")
        self.assertEqual(grade_item(contract, prediction(contract, "[0,0,0]"))["status"], "normalization_pending")

    def test_all_target_question_does_not_gain_identity_from_one_visible_target(self):
        contract = item("point3d_2cm", {"objects": self.objects[:1], "exempt_objects": self.objects[1:]}, group="A2")
        contract["question_en"] = "Estimate the center of every block."
        self.assertEqual(grade_item(contract, prediction(contract, "[0,0,0]"))["status"], "normalization_pending")


class SemanticJudgeTests(unittest.TestCase):
    def test_value_stage_public_contract_has_no_private_truth_keys(self):
        references = [
            ("scalar_exact", {"value": 999}),
            ("enum_exact", {"value": "orange", "accepted_values": ["orange"],
                "aliases": {"orange": ["orange"], "blue": ["blue"]}}),
            ("multiset_f1", {"value": [7, 8], "exempt_tokens": [9], "token_aliases": {"circle": ["round"]}}),
            ("sequence_pairs", {"sequences": [[1, 2], [3, 4]], "required_pairs_by_sequence": [[[1, 2]], [[3, 4]]]}),
            ("equation_tokens", {"value": ["?", "-", 7, "=", 1]}),
            ("point3d_2cm", {"objects": [{"id": "block", "aliases": ["red block"], "center_m": [.13, .27, .39]}],
                "exempt_objects": [{"id": "other", "aliases": ["blue block"], "center_m": [1, 2, 3]}]})]
        forbidden = {"reference", "center_m", "value", "accepted_values", "eligibility",
            "required_pairs", "required_pairs_by_sequence", "exempt_objects", "exempt_tokens"}
        def check(value):
            if isinstance(value, dict):
                self.assertFalse(set(value) & forbidden)
                for child in value.values():
                    check(child)
            elif isinstance(value, list):
                for child in value:
                    check(child)
        for kind, ref in references:
            with self.subTest(kind=kind):
                contract, answer = item(kind, ref), "An unsupported representation."
                provider = FixtureProvider([{"ambiguous": True, "reason": "spy fixture"}])
                SemanticJudge(provider).normalize(contract, answer)
                payload = provider.requests[0]
                self.assertEqual(payload["stage"], "normalize_value")
                check(payload)
                self.assertIn("public_alias_vocab", payload)
                self.assertIn("format_contract", payload)
        point_contract = item("point3d_2cm", references[-1][1])
        names = value_public_contract(point_contract)["public_alias_vocab"]["object_aliases"]
        self.assertEqual({entry["id"] for entry in names}, {"block", "other"})

    def test_judge_cannot_repair_coordinate_number_from_truth(self):
        contract = item("point3d_2cm", {"objects": [{"id": "red", "aliases": ["red block"],
            "center_m": [.12, .34, .56]}]}, group="A2")
        answer = "The red block is at x=0.91, y=0.82, z=0.73 meters."
        provider = FixtureProvider([{"value": [{"object_id": "red", "center_m": [.12, .34, .56]}],
            "spans": [span_for(answer, answer)], "frame": "environment_origin"}])
        result = grade_item(contract, prediction(contract, answer), judge=SemanticJudge(provider))
        self.assertEqual((result["status"], result["score"]), ("normalization_error", None))
        self.assertNotIn("reference", provider.requests[0])

    def test_judge_preserves_wrong_coordinates_as_model_zero(self):
        contract = item("point3d_2cm", {"objects": [{"id": "red", "aliases": ["red block"],
            "center_m": [.12, .34, .56]}]}, group="A2")
        answer = "The red block is at x=0.91, y=0.82, z=0.73 meters."
        provider = FixtureProvider([{"value": [{"object_id": "red", "center_m": [.91, .82, .73]}],
            "spans": [span_for(answer, answer)], "frame": "environment_origin"}])
        result = grade_item(contract, prediction(contract, answer), judge=SemanticJudge(provider))
        self.assertEqual((result["status"], result["score"]), ("scored", 0))

    def test_coordinate_cm_conversion_has_numeric_source(self):
        contract = item("point3d_2cm", {"objects": [{"id": "red", "aliases": ["red block"],
            "center_m": [.12, .34, .56]}]}, group="A2")
        answer = "Red block center is [12,34,56] cm."
        response = {"value": [{"object_id": "red", "center_m": [.12, .34, .56]}],
            "spans": [span_for(answer, answer)], "frame": "environment_origin"}
        self.assertEqual(grade_item(contract, prediction(contract, answer),
            judge=SemanticJudge(FixtureProvider([response])))["score"], 1)

    def test_judge_numeric_list_cannot_invent_unquoted_members(self):
        contract, answer = item("multiset_f1", {"value": [2, 3, 4]}), "The digits are two and three."
        response = {"value": [2, 3, 4], "spans": [span_for(answer, answer)], "frame": "environment_origin"}
        self.assertEqual(grade_item(contract, prediction(contract, answer),
            judge=SemanticJudge(FixtureProvider([response])))["status"], "normalization_error")

    def test_judge_numeric_list_cannot_invent_multiplicity(self):
        contract, answer = item("multiset_f1", {"value": [2, 2, 3]}), "The digits are 2 and 3."
        response = {"value": [2, 2, 3], "spans": [span_for(answer, answer)], "frame": "environment_origin"}
        self.assertEqual(grade_item(contract, prediction(contract, answer),
            judge=SemanticJudge(FixtureProvider([response])))["status"], "normalization_error")

    def test_scattered_numbers_cannot_become_xyz(self):
        contract = item("point3d_2cm", {"objects": [{"id": "red", "aliases": ["red block"],
            "center_m": [.12, .34, .56]}]}, group="A2")
        answer = "The red block is 0.12 meters wide; 0.34 is an example; 0.56 is another unrelated value."
        response = {"value": [{"object_id": "red", "center_m": [.12, .34, .56]}],
            "spans": [span_for(answer, answer)], "frame": "environment_origin"}
        self.assertEqual(grade_item(contract, prediction(contract, answer),
            judge=SemanticJudge(FixtureProvider([response])))["status"], "normalization_error")

    def test_coordinate_tuples_cannot_be_assigned_to_the_other_identity(self):
        contract = item("point3d_2cm", {"objects": [{"id": "red", "aliases": ["red block"], "center_m": [0, 0, 0]},
            {"id": "blue", "aliases": ["blue block"], "center_m": [1, 0, 0]}]}, group="A2")
        answer = "Red block: [0,0,0]; blue block: [1,0,0]."
        response = {"value": [{"object_id": "red", "center_m": [1, 0, 0]},
            {"object_id": "blue", "center_m": [0, 0, 0]}], "spans": [span_for(answer, answer)], "frame": "environment_origin"}
        self.assertEqual(grade_item(contract, prediction(contract, answer),
            judge=SemanticJudge(FixtureProvider([response])))["status"], "normalization_error")

    def test_quote_overlap_cannot_invent_duplicate_coordinates(self):
        contract = item("point3d_2cm", {"objects": [{"id": "red", "aliases": ["red block"], "center_m": [0, 0, 0]}]}, group="A2")
        answer = "Red block: [0,0,0]."
        response = {"value": [{"object_id": "red", "center_m": [0, 0, 0]}] * 2,
            "spans": [span_for(answer, answer)] * 2, "frame": "environment_origin"}
        self.assertEqual(grade_item(contract, prediction(contract, answer),
            judge=SemanticJudge(FixtureProvider([response])))["status"], "normalization_error")

    def test_unique_verbatim_quote_repairs_offsets_with_audit(self):
        contract, answer = unit_item(), "One fact correct, another wrong."
        response = units_response(answer, [True, False])
        response["units"][0]["span"]["start"] = 9
        response["units"][0]["span"]["end"] = 12
        result = grade_item(contract, prediction(contract, answer), judge=SemanticJudge(FixtureProvider([response])))
        self.assertEqual(result["score"], .5)
        audit = result["normalization"]["span_alignment_audit"]
        self.assertEqual((audit[0]["reported_start"], audit[0]["aligned_start"]), (9, 0))

    def test_quote_only_evidence_does_not_require_model_character_count(self):
        contract, answer = unit_item(), "One fact correct, another wrong."
        response = units_response(answer, [True, False])
        response["units"][0]["span"] = {"quote": answer}
        result = grade_item(contract, prediction(contract, answer), judge=SemanticJudge(FixtureProvider([response])))
        self.assertEqual(result["score"], .5)
        self.assertIsNone(result["normalization"]["span_alignment_audit"][0]["reported_start"])

    def test_quote_string_unit_evidence_is_aligned_without_changing_meaning(self):
        contract, answer = unit_item(), "One fact correct, another wrong."
        response = units_response(answer, [True, False])
        response["units"][0]["span"] = answer
        result = grade_item(contract, prediction(contract, answer), judge=SemanticJudge(FixtureProvider([response])))
        self.assertEqual(result["score"], .5)
        self.assertEqual(result["normalization"]["span_alignment_audit"][0]["original_encoding"], "quote_string")

    def test_quote_string_spans_list_is_aligned_without_truth_repair(self):
        contract, answer = item(), "My submitted count is four."
        response = {"value": 4, "spans": [answer], "frame": "environment_origin"}
        result = grade_item(contract, prediction(contract, answer), judge=SemanticJudge(FixtureProvider([response])))
        self.assertEqual(result["score"], 1)
        self.assertEqual(result["normalization"]["span_alignment_audit"][0]["original_encoding"], "quote_string")

    def test_absent_or_ambiguous_quote_string_remains_grader_failure(self):
        for answer, quote in (("One fact.", "never submitted"), ("red then red", "red")):
            contract = unit_item()
            response = units_response(answer, [True, False])
            response["units"][0]["span"] = quote
            result = grade_item(contract, prediction(contract, answer), judge=SemanticJudge(FixtureProvider([response])))
            self.assertEqual((result["status"], result["score"]), ("normalization_error", None))

    def test_quote_needing_alignment_with_multiple_occurrences_is_rejected(self):
        contract, answer = unit_item(), "red then red"
        response = units_response(answer, [True, False])
        response["units"][0]["span"] = {"quote": "red"}
        result = grade_item(contract, prediction(contract, answer), judge=SemanticJudge(FixtureProvider([response])))
        self.assertEqual((result["status"], result["score"]), ("normalization_error", None))

    def test_units_partial_without_double_penalty(self):
        contract, answer = unit_item(), "One fact correct, another wrong."
        judge = SemanticJudge(FixtureProvider([units_response(answer, [True, False])]))
        self.assertEqual(grade_item(contract, prediction(contract, answer), judge=judge)["score"], .5)

    def test_units_bad_extra_penalized(self):
        contract, answer = unit_item(), "Two facts and an invented third object."
        judge = SemanticJudge(FixtureProvider([units_response(answer, [True, True], extras=1)]))
        self.assertAlmostEqual(grade_item(contract, prediction(contract, answer), judge=judge)["score"], 2 / 3)

    def test_candidate_self_awarded_verdict_not_accepted(self):
        contract = unit_item()
        result = grade_item(contract, prediction(contract, '{"u1":true,"u2":true,"score":1}'))
        self.assertEqual(result["status"], "normalization_pending")

    def test_forged_quote_is_grader_failure_not_zero(self):
        contract, answer = unit_item(), "Actual answer"
        response = units_response(answer, [True, False])
        response["units"][0]["span"]["quote"] = "invented answer"
        result = grade_item(contract, prediction(contract, answer), judge=SemanticJudge(FixtureProvider([response])))
        self.assertEqual((result["status"], result["score"]), ("normalization_error", None))

    def test_missing_positive_quote_is_grader_failure(self):
        contract, answer = unit_item(), "Actual answer"
        response = units_response(answer, [True, False])
        response["units"][0]["span"] = None
        self.assertEqual(grade_item(contract, prediction(contract, answer),
            judge=SemanticJudge(FixtureProvider([response])))["status"], "normalization_error")

    def test_duplicate_judge_unit_rejected(self):
        contract, answer = unit_item(), "Actual answer"
        response = units_response(answer, [True, False])
        response["units"][1]["unit_id"] = "u1"
        self.assertEqual(grade_item(contract, prediction(contract, answer),
            judge=SemanticJudge(FixtureProvider([response])))["status"], "normalization_error")

    def test_arbitrary_judge_numeric_score_rejected(self):
        contract, answer = unit_item(), "Actual answer"
        response = units_response(answer, [True, True])
        response["score"] = 1
        self.assertEqual(grade_item(contract, prediction(contract, answer),
            judge=SemanticJudge(FixtureProvider([response])))["status"], "normalization_error")

    def test_judge_provider_fault_not_zero(self):
        contract, answer = unit_item(), "Actual answer"
        self.assertEqual(grade_item(contract, prediction(contract, answer),
            judge=SemanticJudge(FixtureProvider([JudgeFailure("timeout")])))["status"], "judge_infrastructure_error")

    def test_judge_ambiguity_preserved(self):
        contract, answer = item(), "Either four or five."
        result = grade_item(contract, prediction(contract, answer),
            judge=SemanticJudge(FixtureProvider([{"ambiguous": True, "reason": "normalizer cannot resolve representation"}])))
        self.assertEqual((result["status"], result["score"]), ("normalization_pending", None))

    def test_conflicting_candidate_is_zero_with_valid_judge_evidence(self):
        contract, answer = item(), "Either four or five."
        result = grade_item(contract, prediction(contract, answer), judge=SemanticJudge(FixtureProvider([
            {"candidate_invalid": True, "reason": "two conflicting count guesses",
             "spans": [span_for(answer, answer)]}])))
        self.assertEqual((result["status"], result["score"], result["candidate_invalid"]), ("scored", 0, True))

    def test_invalid_candidate_verdict_without_evidence_is_grader_fault(self):
        contract, answer = item(), "Either four or five."
        result = grade_item(contract, prediction(contract, answer), judge=SemanticJudge(FixtureProvider([
            {"candidate_invalid": True, "reason": "two guesses", "spans": []}])))
        self.assertEqual((result["status"], result["score"]), ("normalization_error", None))

    def test_judge_missing_value_is_not_model_omission(self):
        contract, answer = item(), "Either four or five."
        result = grade_item(contract, prediction(contract, answer),
            judge=SemanticJudge(FixtureProvider([{"spans": [], "frame": "environment_origin"}])))
        self.assertEqual((result["status"], result["score"]), ("normalization_error", None))

    def test_judge_bool_count_is_not_integer(self):
        contract, answer = item(), "Either four or five."
        result = grade_item(contract, prediction(contract, answer),
            judge=SemanticJudge(FixtureProvider([{"value": True, "spans": [span_for(answer, answer)]}])))
        self.assertEqual((result["status"], result["score"]), ("normalization_error", None))


class PlanTests(unittest.TestCase):
    def test_actual_key_quote_string_extraction_full_grading_chain(self):
        # Exact safe raw extract from diagnostic-01/request-0001; matcher is
        # explicit offline evidence. No network or private absolute path needed.
        extracted = json.loads('{"nodes": [{"id": "p1", "text_en": "Pick up the key with one hand", "action": "pick_up", "object": "key", "goal": null, "attributes": {"hand": "one hand"}, "span": "Pick up the key with one hand"}, {"id": "p2", "text_en": "transfer it to the other hand", "action": "transfer", "object": "key", "goal": "the other hand", "attributes": {"destination_hand": "the other hand"}, "span": "transfer it to the other hand"}, {"id": "p3", "text_en": "use the receiving hand to insert it into the slot and turn it", "action": "insert", "object": "key", "goal": "the slot", "attributes": {"hand": "the receiving hand"}, "span": "use the receiving hand to insert it into the slot and turn it"}, {"id": "p4", "text_en": "use the receiving hand to insert it into the slot and turn it", "action": "turn", "object": "key", "goal": null, "attributes": {"hand": "the receiving hand"}, "span": "use the receiving hand to insert it into the slot and turn it"}], "before": [["p1", "p2"], ["p2", "p3"], ["p3", "p4"]], "diagnostics": []}')
        self.assertEqual(fingerprint(extracted), '8dc65dcc972362f66d38db42e1e9bb205038d6dc479d932d054f855826f81e0a')
        answer = 'Pick up the key with one hand, transfer it to the other hand, then use the receiving hand to insert it into the slot and turn it.'
        names = ["pick", "handover", "insert", "turn"]
        contract = plan_item()
        contract["reference"] = {"variants": [{"id": "main", "nodes": [
            {"id": name, "text_en": name + " the key"} for name in names],
            "edges": [[a, b] for a, b in zip(names, names[1:])]}], "grounded_facts": []}
        matching = {"variants": [{"variant_id": "main", "predicted_nodes": [
            {**copy.deepcopy(source), "source_id": source["id"]} for source in extracted["nodes"]],
            "matches": [{"reference_id": name, "predicted_id": source["id"], "span": source["span"],
                "rationale": "fixed offline matcher", "contradicted_fact_ids": []}
                for name, source in zip(names, extracted["nodes"])],
            "predicted_before": extracted["before"], "optional_predicted_ids": [], "diagnostics": []}]}
        result = grade_item(contract, prediction(contract, answer), judge=SemanticJudge(FixtureProvider([extracted, matching])))
        self.assertEqual((result["status"], result["score"], result["matched_nodes"]), ("scored", 1, 4))
        self.assertTrue(all(row["original_encoding"] == "quote_string" for row in result["normalization"]["span_alignment_audit"]))
        altered = copy.deepcopy(extracted)
        altered["nodes"][0]["span"] = "This quote was never submitted."
        rejected = grade_item(contract, prediction(contract, answer), judge=SemanticJudge(FixtureProvider([altered, matching])))
        self.assertEqual((rejected["status"], rejected["score"]), ("normalization_error", None))

    def conveyor_macro_fixture(self, answer, selector):
        names = ["reference_match", "observe_arrival", "reach_gate", "pick_match", "basket_place"]
        edges = [["reference_match", "pick_match"], ["observe_arrival", "pick_match"],
                 ["reach_gate", "pick_match"], ["pick_match", "basket_place"]]
        contract = item("C_plan_partial", {"variants": [{"id": "main", "nodes": [
            {"id": name, "text_en": name.replace("_", " "),
             "critical_fact_ids": ["selector"] if name in ("reference_match", "pick_match") else []}
            for name in names], "edges": edges}], "grounded_facts": [
            {"id": "selector", "text_en": "Select a match to the reference image.",
             "attribute": "selector", "value": "matching reference image"}]}, dim="C", group="C1")
        source = {"id": "macro", "text_en": answer, "attributes": {"selector": selector}, "span": {"quote": answer}}
        extraction = {"nodes": [source], "before": [], "diagnostics": []}
        expanded = [{"id": name, "source_id": "macro", "text_en": name,
            "attributes": {"selector": selector}, "span": {"quote": answer}} for name in names]
        matching = {"variants": [{"variant_id": "main", "predicted_nodes": expanded,
            "matches": [{"reference_id": name, "predicted_id": name, "span": {"quote": answer},
                "rationale": "fixed macro fixture", "contradicted_fact_ids": []} for name in names],
            "predicted_before": edges, "optional_predicted_ids": [], "diagnostics": []}]}
        return contract, [extraction, matching]

    def test_one_source_selector_condition_goal_expands_five_units(self):
        answer = "Watch until an object matching the reference image arrives and is reachable, then pick that match and place it in the basket."
        contract, responses = self.conveyor_macro_fixture(answer, "matching reference image")
        result = grade_item(contract, prediction(contract, answer), judge=SemanticJudge(FixtureProvider(responses)))
        self.assertEqual((result["score"], result["matched_nodes"]), (1, 5))
        self.assertTrue(result["normalization"]["span_alignment_audit"])

    def test_wrong_conditional_selector_does_not_entail_reference_match(self):
        answer = "Watch until any object arrives and is reachable, then pick any object and place it in the basket."
        contract, responses = self.conveyor_macro_fixture(answer, "any object")
        result = grade_item(contract, prediction(contract, answer), judge=SemanticJudge(FixtureProvider(responses)))
        self.assertEqual((result["score"], result["matched_nodes"]), (.6, 3))
        self.assertEqual({binding["reference_id"] for binding in result["invalidated_material_bindings"]},
            {"reference_match", "pick_match"})

    def test_matching_cannot_repair_wrong_extracted_order(self):
        contract, answer = plan_item(), "First place the block, then pick it up."
        responses = plan_responses(answer, reverse=True)
        responses[1]["variants"][0]["predicted_before"] = [["p1", "p2"]]
        result = grade_item(contract, prediction(contract, answer),
            judge=SemanticJudge(FixtureProvider(responses)))
        self.assertEqual((result["status"], result["score"]), ("normalization_error", None))

    def test_matching_cannot_erase_known_extracted_order(self):
        contract, answer = plan_item(), "Pick the block, then place it on the pad."
        responses = plan_responses(answer)
        responses[1]["variants"][0]["predicted_before"] = []
        result = grade_item(contract, prediction(contract, answer),
            judge=SemanticJudge(FixtureProvider(responses)))
        self.assertEqual((result["status"], result["score"]), ("normalization_error", None))

    def test_content_and_order_correct(self):
        contract, answer = plan_item(), "Pick the block, then place it on the pad."
        result = grade_item(contract, prediction(contract, answer), judge=SemanticJudge(FixtureProvider(plan_responses(answer))))
        self.assertEqual((result["as_f1"], result["poa"], result["score"]), (1, 1, 1))

    def test_extraction_stage_never_receives_truth(self):
        contract, answer = plan_item(color=True), "Pick the orange block, then place it on the pad."
        provider = FixtureProvider(plan_responses(answer, color="orange"))
        grade_item(contract, prediction(contract, answer), judge=SemanticJudge(provider))
        first, second = provider.requests
        self.assertNotIn("reference", first)
        self.assertNotIn("eligibility", first)
        self.assertEqual(first["stage"], "extract_plan")
        self.assertEqual(second["reference"], contract["reference"])

    def test_wrong_order_loses_order_only(self):
        contract, answer = plan_item(), "Place then pick."
        result = grade_item(contract, prediction(contract, answer), judge=SemanticJudge(FixtureProvider(plan_responses(answer, reverse=True))))
        self.assertEqual((result["as_f1"], result["poa"], result["score"]), (1, 0, .5))

    def test_incomplete_plan_gets_partial(self):
        contract, answer = plan_item(), "Pick the block."
        result = grade_item(contract, prediction(contract, answer), judge=SemanticJudge(FixtureProvider(plan_responses(answer, missing_place=True))))
        self.assertAlmostEqual(result["score"], 1 / 3)
        self.assertEqual(result["constraint_coverage"], 0)

    def test_explicit_wrong_color_invalidates_action_once(self):
        contract, answer = plan_item(color=True), "Pick the blue block and place it on the pad."
        result = grade_item(contract, prediction(contract, answer),
            judge=SemanticJudge(FixtureProvider(plan_responses(answer, color="blue"))))
        self.assertEqual((result["predicted_nodes"], result["matched_nodes"]), (2, 1))
        self.assertEqual(len(result["invalidated_material_bindings"]), 1)
        self.assertEqual(result["score"], .25)

    def test_text_grounding_contradiction_also_invalidates(self):
        contract, answer = plan_item(color=True), "Select the wrong target."
        result = grade_item(contract, prediction(contract, answer),
            judge=SemanticJudge(FixtureProvider(plan_responses(answer, contradiction=True))))
        self.assertEqual(result["score"], .25)

    def test_incidental_noncritical_fact_does_not_penalize(self):
        contract, answer = plan_item(color=True), "Pick block and place on pad."
        contract["reference"]["variants"][0]["nodes"][0]["critical_fact_ids"] = []
        result = grade_item(contract, prediction(contract, answer),
            judge=SemanticJudge(FixtureProvider(plan_responses(answer, contradiction=True))))
        self.assertEqual(result["score"], 1)

    def test_optional_step_preserves_transitive_order(self):
        contract, answer = plan_item(), "Pick, verify, then place."
        result = grade_item(contract, prediction(contract, answer),
            judge=SemanticJudge(FixtureProvider(plan_responses(answer, optional=True))))
        self.assertEqual((result["score"], result["optional_nodes_filtered"]), (1, 1))

    def test_matching_cannot_repair_explicit_color(self):
        contract, answer = plan_item(color=True), "Pick the blue block."
        responses = list(plan_responses(answer, color="blue"))
        responses[1]["variants"][0]["predicted_nodes"][0]["attributes"]["color"] = "orange"
        result = grade_item(contract, prediction(contract, answer), judge=SemanticJudge(FixtureProvider(responses)))
        self.assertEqual((result["status"], result["score"]), ("normalization_error", None))

    def inherited_color_fixture(self, *, independent=False):
        contract = plan_item(color=True)
        contract["reference"]["variants"][0]["nodes"][1]["critical_fact_ids"] = ["block_color"]
        first = "Pick the blue block."
        second = "Place the block on the pad." if not independent else "Place digit 8 on the pad."
        answer = first + " " + second
        responses = list(plan_responses(answer, color="blue"))
        sources = responses[0]["nodes"]
        sources[0]["span"] = span_for(answer, first)
        sources[1]["span"] = span_for(answer, second)
        if not independent:
            sources[1]["attributes"] = {"color": "blue"}
            sources[1]["attribute_sources"] = {"color": {"source_id": "p1", "span": span_for(answer, "the blue block")}}
        expanded = responses[1]["variants"][0]["predicted_nodes"]
        for index, source in enumerate(sources):
            expanded[index] = {**copy.deepcopy(source), "source_id": source["id"]}
            responses[1]["variants"][0]["matches"][index]["span"] = source["span"]
        return contract, answer, responses

    def test_wrong_selected_color_inherits_through_anaphora(self):
        contract, answer, responses = self.inherited_color_fixture()
        result = grade_item(contract, prediction(contract, answer), judge=SemanticJudge(FixtureProvider(responses)))
        self.assertEqual((result["status"], result["predicted_nodes"], result["matched_nodes"], result["score"]), ("scored", 2, 0, 0))
        self.assertEqual(len(result["invalidated_material_bindings"]), 2)

    def test_inherited_selector_quote_string_keeps_source_grounding(self):
        contract, answer, responses = self.inherited_color_fixture()
        for node in (responses[0]["nodes"][1], responses[1]["variants"][0]["predicted_nodes"][1]):
            node["attribute_sources"]["color"]["span"] = "the blue block"
        result = grade_item(contract, prediction(contract, answer), judge=SemanticJudge(FixtureProvider(responses)))
        self.assertEqual((result["status"], result["matched_nodes"], result["score"]), ("scored", 0, 0))
        self.assertEqual(len(result["normalization"]["span_alignment_audit"]), 2)

    def test_independent_reidentification_does_not_inherit_color(self):
        contract, answer, responses = self.inherited_color_fixture(independent=True)
        result = grade_item(contract, prediction(contract, answer), judge=SemanticJudge(FixtureProvider(responses)))
        self.assertEqual((result["matched_nodes"], result["score"]), (1, .25))

    def test_omitted_local_provenance_retains_authoritative_source(self):
        contract, answer, responses = self.inherited_color_fixture()
        del responses[1]["variants"][0]["predicted_nodes"][1]["attribute_sources"]
        result = grade_item(contract, prediction(contract, answer), judge=SemanticJudge(FixtureProvider(responses)))
        self.assertEqual((result["status"], result["matched_nodes"], result["score"]), ("scored", 0, 0))

    def test_local_projection_cannot_hide_source_wrong_color(self):
        contract, answer = plan_item(color=True), "Pick the blue block, then place it on the pad."
        responses = list(plan_responses(answer, color="blue"))
        responses[1]["variants"][0]["predicted_nodes"][0]["attributes"] = {}
        result = grade_item(contract, prediction(contract, answer), judge=SemanticJudge(FixtureProvider(responses)))
        self.assertEqual((result["status"], result["matched_nodes"], result["score"]), ("scored", 1, .25))

    def test_inherited_selector_requires_literal_prior_quote(self):
        contract, answer, responses = self.inherited_color_fixture()
        responses[0]["nodes"][1]["attribute_sources"]["color"]["span"] = span_for(answer, "Pick")
        self.assertEqual(grade_item(contract, prediction(contract, answer), judge=SemanticJudge(FixtureProvider(responses)))["status"], "normalization_error")

    def test_independent_action_cannot_be_given_inherited_descriptor(self):
        contract, answer, responses = self.inherited_color_fixture(independent=True)
        responses[0]["nodes"][1]["attributes"] = {"color": "blue"}
        responses[0]["nodes"][1]["attribute_sources"] = {"color": {"source_id": "p1", "span": span_for(answer, "the blue block")}}
        self.assertEqual(grade_item(contract, prediction(contract, answer), judge=SemanticJudge(FixtureProvider(responses)))["status"], "normalization_error")

    def test_reference_matcher_cannot_invent_color_absent_from_source(self):
        contract, answer, responses = self.inherited_color_fixture(independent=True)
        responses[1]["variants"][0]["predicted_nodes"][1]["attributes"] = {"color": "orange"}
        self.assertEqual(grade_item(contract, prediction(contract, answer), judge=SemanticJudge(FixtureProvider(responses)))["status"], "normalization_error")

    def test_missing_node_provenance_is_grader_fault(self):
        contract, answer = plan_item(), "Pick and place."
        responses = list(plan_responses(answer))
        responses[1]["variants"][0]["predicted_nodes"][0]["source_id"] = "invented"
        self.assertEqual(grade_item(contract, prediction(contract, answer),
            judge=SemanticJudge(FixtureProvider(responses)))["status"], "normalization_error")

    def test_empty_plan_is_zero_without_judge(self):
        contract = plan_item()
        result = grade_item(contract, prediction(contract))
        self.assertEqual((result["status"], result["score"]), ("scored", 0))

    def test_macro_expansion_has_provenance_and_internal_order(self):
        contract, answer = plan_item(), "Pick and place the block on the pad."
        responses = list(plan_responses(answer))
        responses[0]["nodes"] = responses[0]["nodes"][:1]
        responses[0]["nodes"][0]["text_en"] = "Pick-and-place macro"
        responses[0]["before"] = []
        responses[1]["variants"][0]["predicted_nodes"][1]["source_id"] = "p1"
        result = grade_item(contract, prediction(contract, answer),
            judge=SemanticJudge(FixtureProvider(responses)))
        self.assertEqual((result["score"], result["matched_nodes"]), (1, 2))

    def test_equation_wrong_premise_costs_solve_even_correct_answer(self):
        contract, answer = plan_item(color=True), "Read 8-7-1=0, select 8 and place it."
        fact = contract["reference"]["grounded_facts"][0]
        fact.update({"attribute": "equation_tokens", "value": ["?", "-", 7, "=", 1]})
        responses = list(plan_responses(answer))
        attributes = {"equation_tokens": [8, "-", 7, "-", 1, "=", 0]}
        responses[0]["nodes"][0]["attributes"] = attributes
        responses[1]["variants"][0]["predicted_nodes"][0]["attributes"] = copy.deepcopy(attributes)
        result = grade_item(contract, prediction(contract, answer),
            judge=SemanticJudge(FixtureProvider(responses)))
        self.assertEqual((result["score"], result["matched_nodes"]), (.25, 1))

    def test_matcher_arbitrary_numeric_score_is_rejected(self):
        contract, answer = plan_item(), "Pick and place."
        responses = list(plan_responses(answer))
        responses[1]["score"] = 1
        self.assertEqual(grade_item(contract, prediction(contract, answer),
            judge=SemanticJudge(FixtureProvider(responses)))["status"], "normalization_error")

    def test_wrong_extra_action_lowers_content_without_duplicate_contradiction(self):
        contract, answer = plan_item(), "Pick and place, then throw a spare piece away."
        responses = list(plan_responses(answer))
        extra = {"id": "throw", "text_en": "Throw spare piece", "attributes": {}, "span": span_for(answer, answer)}
        responses[0]["nodes"].append(extra)
        responses[1]["variants"][0]["predicted_nodes"].append({**extra, "source_id": "throw"})
        result = grade_item(contract, prediction(contract, answer),
            judge=SemanticJudge(FixtureProvider(responses)))
        self.assertEqual((result["as_f1"], result["poa"], result["score"]), (.8, 1, .8))

    def test_multiple_reference_variants_chosen_as_whole(self):
        contract, answer = plan_item(), "Pick then place."
        alternative = copy.deepcopy(contract["reference"]["variants"][0])
        alternative["id"] = "alternative"
        alternative["edges"] = [["place", "pick"]]
        contract["reference"]["variants"].append(alternative)
        responses = list(plan_responses(answer))
        other = copy.deepcopy(responses[1]["variants"][0])
        other["variant_id"] = "alternative"
        responses[1]["variants"].append(other)
        result = grade_item(contract, prediction(contract, answer),
            judge=SemanticJudge(FixtureProvider(responses)))
        self.assertEqual((result["variant_id"], result["score"]), ("main", 1))
        self.assertEqual({v["variant_id"]: v["score"] for v in result["variant_scores"]}, {"main": 1, "alternative": .5})

    def test_cyclic_reference_is_configuration_failure(self):
        contract = plan_item()
        contract["reference"]["variants"][0]["edges"].append(["place", "pick"])
        with self.assertRaises(ContractError):
            validate_item(contract)


class AggregationTests(unittest.TestCase):
    def setUp(self):
        self.items = [item(task="task", dim=dim, group=group, layout=layout)
            for dim, group in (("A", "A1"), ("B", "B1"), ("C", "C1")) for layout in (100, 101)]
        self.predictions = [prediction(contract, "4") for contract in self.items]

    def grade(self, predictions=None):
        return grade_dataset({"items": self.items}, self.predictions if predictions is None else predictions,
            expected_task_count=1, expected_layouts_per_task=2)

    def test_complete_scope_official_mean(self):
        result = self.grade()["aggregate"]
        self.assertTrue(result["official_score_eligible"])
        self.assertEqual((result["A"], result["B"], result["C"]), (1, 1, 1))

    def test_missing_layout_blocks_official_score_not_reweight(self):
        result = self.grade(self.predictions[:-1])["aggregate"]
        self.assertFalse(result["official_score_eligible"])
        self.assertIsNone(result["VQA_project_composite"])
        self.assertIsNone(result["C"])

    def test_wrong_answer_zero_still_complete_scope(self):
        predictions = copy.deepcopy(self.predictions)
        predictions[0]["answer_text"] = "5"
        result = self.grade(predictions)["aggregate"]
        self.assertTrue(result["official_score_eligible"])
        self.assertEqual(result["A"], .5)

    def test_fixed_ineligible_layout_excluded_not_missing(self):
        self.items[0]["eligibility"] = {"status": "ineligible", "reason": "hidden count"}
        result = self.grade()["aggregate"]
        self.assertTrue(result["official_score_eligible"])
        self.assertEqual(result["question_scores"][0]["eligible_layouts"], 1)

    def test_whole_unscorable_group_blocks_score(self):
        for contract in self.items[:2]:
            contract["eligibility"] = {"status": "ineligible", "reason": "hidden count"}
        result = self.grade()["aggregate"]
        self.assertFalse(result["official_score_eligible"])
        self.assertIsNone(result["A"])

    def test_task_count_mismatch_blocks_official(self):
        result = grade_dataset({"items": self.items}, self.predictions,
            expected_task_count=25, expected_layouts_per_task=2)["aggregate"]
        self.assertFalse(result["official_score_eligible"])

    def test_unplanned_prediction_rejected(self):
        predictions = self.predictions + [{"instance_id": "unknown", "status": "normal", "answer_text": "4"}]
        with self.assertRaises(ContractError):
            self.grade(predictions)

    def test_omitted_question_layout_contract_blocks_reweighting(self):
        self.items = self.items[:-1]
        self.predictions = self.predictions[:-1]
        result = self.grade()["aggregate"]
        self.assertFalse(result["official_score_eligible"])
        self.assertIsNone(result["task_scores"][0]["C"])
        self.assertTrue(any(r["reason"] == "question_layout_scope_mismatch" for r in result["blocking_reasons"]))


# Included in the established suite entry point, also independently executable.
from .test_live_evidence_replay import LiveEvidenceReplayTests
from .test_assertions import CandidateAssertionTests
from .test_plan_controls import PlanControlTests


if __name__ == "__main__":
    unittest.main()
