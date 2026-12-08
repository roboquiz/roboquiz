"""Exact prior live responses are replayed offline, never resampled."""
import copy
import math
import unittest

from .judge import FixtureProvider, SemanticJudge, align_evidence_quotes, validate_attribute_sources
from .schema import EvidenceError, fingerprint, span_for
from .scoring import grade_item
from . import live_regression_fixtures as recorded


def contract(reference):
    return {"instance_id": "recorded/100/C", "task_name": "recorded", "layout_id": 100,
        "question_id": "recorded.C", "dimension": "C", "aggregation_group": "C1",
        "question_en": "Give a complete high-level plan to finish this task.",
        "scoring_type": "C_plan_partial", "eligibility": {"status": "eligible"},
        "reference": reference}


def run(reference, answer, responses):
    item = contract(reference)
    return grade_item(item, {"instance_id": item["instance_id"], "status": "normal", "answer_text": answer},
        judge=SemanticJudge(FixtureProvider(responses)))


def numeric_responses():
    extraction = copy.deepcopy(recorded.NUMERIC_INHERITANCE_EXTRACT)
    variant = recorded.NUMERIC_INHERITANCE_REFERENCE["variants"][0]
    names = ["e_solve", "e_select", "e_place", "e_reset"]
    matching = {"variants": [{"variant_id": variant["id"], "predicted_nodes": [
        {**copy.deepcopy(source), "source_id": source["id"]} for source in extraction["nodes"]],
        "matches": [{"reference_id": name, "predicted_id": source["id"], "span": source["span"],
            "rationale": "fixed offline matching after exact prior extraction", "contradicted_fact_ids": []}
            for name, source in zip(names, extraction["nodes"])],
        "predicted_before": extraction["before"], "optional_predicted_ids": [], "diagnostics": []}]}
    return [extraction, matching]


class LiveEvidenceReplayTests(unittest.TestCase):
    def test_live05_raw_hashes_are_exact(self):
        for number, raw in (("5", recorded.LIVE05_EQUATION_EXTRACT),
            ("6", recorded.LIVE05_EQUATION_MATCH), ("9", recorded.LIVE05_STACK_EXTRACT)):
            self.assertEqual(fingerprint(raw), recorded.LIVE05_RAW_RESULT_HASHES[number])

    def test_live05_equation_exact_source_text_extension_full_chain(self):
        result = run(recorded.LIVE05_EQUATION_REFERENCE, recorded.LIVE05_EQUATION_ANSWER,
            [recorded.LIVE05_EQUATION_EXTRACT, recorded.LIVE05_EQUATION_MATCH])
        self.assertEqual((result["status"], result["score"], result["matched_nodes"]), ("scored", 1, 4))
        self.assertEqual(len(result["source_span_extension_audit"]), 1)
        self.assertEqual(result["source_span_extension_audit"][0]["method"], "unique_verbatim_stage_one_text_en_extension")

    def test_source_text_extension_cannot_expand_to_unrelated_original_context(self):
        raw = copy.deepcopy(recorded.LIVE05_EQUATION_MATCH)
        raw["variants"][0]["predicted_nodes"][1]["span"] = recorded.LIVE05_EQUATION_ANSWER
        result = run(recorded.LIVE05_EQUATION_REFERENCE, recorded.LIVE05_EQUATION_ANSWER,
            [recorded.LIVE05_EQUATION_EXTRACT, raw])
        self.assertEqual((result["status"], result["score"]), ("normalization_error", None))

    def test_source_text_extension_cannot_cross_another_stage_one_source(self):
        extract, raw = copy.deepcopy(recorded.LIVE05_EQUATION_EXTRACT), copy.deepcopy(recorded.LIVE05_EQUATION_MATCH)
        extract["nodes"][1]["text_en"] = recorded.LIVE05_EQUATION_ANSWER
        raw["variants"][0]["predicted_nodes"][1]["span"] = recorded.LIVE05_EQUATION_ANSWER
        result = run(recorded.LIVE05_EQUATION_REFERENCE, recorded.LIVE05_EQUATION_ANSWER, [extract, raw])
        self.assertEqual((result["status"], result["score"]), ("normalization_error", None))

    def test_source_text_extension_cannot_rewrite_critical_attributes(self):
        raw = copy.deepcopy(recorded.LIVE05_EQUATION_MATCH)
        raw["variants"][0]["predicted_nodes"][1]["attributes"]["color"] = "blue"
        result = run(recorded.LIVE05_EQUATION_REFERENCE, recorded.LIVE05_EQUATION_ANSWER,
            [recorded.LIVE05_EQUATION_EXTRACT, raw])
        self.assertEqual((result["status"], result["score"]), ("normalization_error", None))

    def test_live05_stack_quote_alias_and_explicit_loop_scope_extraction(self):
        aligned, audit = align_evidence_quotes(recorded.LIVE05_STACK_ANSWER, recorded.LIVE05_STACK_EXTRACT, "extract_plan")
        SemanticJudge.validate_extraction(recorded.LIVE05_STACK_ANSWER, aligned)
        scopes = validate_attribute_sources(recorded.LIVE05_STACK_ANSWER, {n["id"]: n for n in aligned["nodes"]})
        self.assertEqual(len(scopes), 1)
        self.assertEqual((scopes[0]["node_id"], scopes[0]["attribute"]), ("p2", "selector"))
        self.assertEqual(sum(a["method"] == "attribute_source_quote_field_alias" for a in audit), 3)

    def test_loop_scope_only_same_sentence_literal_same_name_scalar(self):
        for prefix, separator, name, before, current in (("", ". ", "selector", "every piece", "every piece"),
            ("", "; ", "selector", "every piece", "every piece"),
            ("", ", if safe, ", "selector", "every piece", "every piece"),
            ("The phrase ", ", ", "selector", "every piece", "every piece"),
            ("", ", ", "color", "every piece", "every piece"),
            ("", ", ", "selector", "every piece", "one piece"),
            ("", ", ", "quantity", True, True)):
            answer = prefix + "For every piece" + separator + "choose a peg"
            prior = {"id": "p1", "attributes": {name: before}, "span": span_for(answer, "For every piece")}
            own = {"id": "p2", "attributes": {name: current}, "span": span_for(answer, "choose a peg"),
                "attribute_sources": {name: {"source_id": "p1", "span": span_for(answer, "every piece")}}}
            with self.subTest(answer=answer, name=name, value=current), self.assertRaises(EvidenceError):
                validate_attribute_sources(answer, {"p1": prior, "p2": own})

    def test_loop_scope_allows_exact_quantity_and_selector_without_anaphor(self):
        answer = "For each piece, choose a peg"
        prior = {"id": "p1", "attributes": {"selector": "each piece", "quantity": "each"}, "span": span_for(answer, "For each piece")}
        own = {"id": "p2", "attributes": {"selector": "each piece", "quantity": "each"}, "span": span_for(answer, "choose a peg"),
            "attribute_sources": {name: {"source_id": "p1", "span": span_for(answer, value)}
                for name, value in prior["attributes"].items()}}
        self.assertEqual(len(validate_attribute_sources(answer, {"p1": prior, "p2": own})), 2)

    def test_safe_raw_result_hashes_are_exact(self):
        for number, result in (("3", recorded.NUMERIC_INHERITANCE_EXTRACT), ("6", recorded.STACK_EXTRACT),
            ("7", recorded.STACK_MATCH), ("8", recorded.CONVEYOR_INVALID_EXTRACT)):
            self.assertEqual(fingerprint(result), recorded.RAW_RESULT_HASHES[number])

    def test_actual_numeric_selector_inheritance_full_chain(self):
        result = run(recorded.NUMERIC_INHERITANCE_REFERENCE, recorded.NUMERIC_INHERITANCE_ANSWER, numeric_responses())
        self.assertEqual((result["status"], result["score"], result["matched_nodes"]), ("scored", 1, 4))

    def test_numeric_inheritance_rejects_type_changes_bool_structures_and_nonfinite(self):
        for before, current in ((8, 8.), (True, True), ([8], [8]), ({"value": 8}, {"value": 8}),
            (math.inf, math.inf), (math.nan, math.nan)):
            responses = numeric_responses()
            responses[0]["nodes"][1]["attributes"]["number"] = before
            responses[0]["nodes"][2]["attributes"]["number"] = current
            result = run(recorded.NUMERIC_INHERITANCE_REFERENCE, recorded.NUMERIC_INHERITANCE_ANSWER, responses)
            self.assertEqual((result["status"], result["score"]), ("normalization_error", None))

    def test_numeric_inheritance_needs_exact_numeric_token_in_selector(self):
        responses = numeric_responses()
        responses[0]["nodes"][2]["attribute_sources"]["number"]["span"] = "orange"
        result = run(recorded.NUMERIC_INHERITANCE_REFERENCE, recorded.NUMERIC_INHERITANCE_ANSWER, responses)
        self.assertEqual((result["status"], result["score"]), ("normalization_error", None))

    def test_actual_macro_same_name_operation_rewrite_remains_fault(self):
        result = run(recorded.STACK_REFERENCE, recorded.STACK_ANSWER, [recorded.STACK_EXTRACT, recorded.STACK_MATCH])
        self.assertEqual((result["status"], result["score"]), ("normalization_error", None))

    def test_legal_local_projection_mock_keeps_full_31_node_chain(self):
        # Explicit mock for the corrected protocol: omit locally narrowed
        # operation fields, never rewrite the authoritative original source.
        # This is not presented as the original live matcher having passed.
        projected = copy.deepcopy(recorded.STACK_MATCH)
        source_attrs = recorded.STACK_EXTRACT["nodes"][0]["attributes"]
        for node in projected["variants"][0]["predicted_nodes"]:
            for name, value in list(node.get("attributes", {}).items()):
                if name in source_attrs and value != source_attrs[name]:
                    del node["attributes"][name]
        result = run(recorded.STACK_REFERENCE, recorded.STACK_ANSWER, [recorded.STACK_EXTRACT, projected])
        self.assertEqual((result["status"], result["score"], result["matched_nodes"]), ("scored", 1, 31))
        self.assertEqual((result["as_f1"], result["poa_effective"]), (1, 1))

    def test_actual_macro_projection_cannot_rewrite_source_constraint(self):
        changed = copy.deepcopy(recorded.STACK_MATCH)
        changed["variants"][0]["predicted_nodes"][1]["attributes"]["peg"] = "incompatible"
        result = run(recorded.STACK_REFERENCE, recorded.STACK_ANSWER, [recorded.STACK_EXTRACT, changed])
        self.assertEqual((result["status"], result["score"]), ("normalization_error", None))

    def test_actual_conveyor_unproven_inheritance_remains_fault(self):
        # matching_reference is not a prior same-name attribute, and object is
        # not a scalar in attrs. Do not invent a repair to pass the release gate.
        result = run(recorded.CONVEYOR_REFERENCE, recorded.CONVEYOR_ANSWER, [recorded.CONVEYOR_INVALID_EXTRACT])
        self.assertEqual((result["status"], result["score"]), ("normalization_error", None))


if __name__ == "__main__":
    unittest.main()
