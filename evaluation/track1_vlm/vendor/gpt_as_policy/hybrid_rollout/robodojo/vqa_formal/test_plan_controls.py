"""Global pure-loop-closure boundary tests, including exact recorded provider JSON."""
import copy
import unittest

from .judge import FixtureProvider, SemanticJudge
from .schema import fingerprint, span_for
from .scoring import grade_item
from . import live_regression_fixtures as recorded


def control_case(header="For every piece", closure="Repeat for all pieces.", *,
        match_header=True, required_closure=False, expanded_action=None, critical_color=None):
    body = "Place the piece on the tray"
    answer = header + ", " + body + ". " + closure
    selector = header.removeprefix("For ")
    closure_selector = closure.removeprefix("Repeat for ").rstrip(".")
    attrs = {"selector": selector, "quantity": selector.split()[0]}
    if critical_color:
        attrs["color"] = critical_color
    nodes = [{"id": "header", "text_en": header, "action": "iterate", "object": selector,
        "attributes": attrs, "span": span_for(answer, header)},
        {"id": "place", "text_en": body, "action": "place", "object": "piece", "attributes": {}, "span": span_for(answer, body)},
        {"id": "closure", "text_en": closure, "action": "repeat", "object": closure_selector,
        "attributes": {"selector": closure_selector, "quantity": closure_selector.split()[0]}, "span": span_for(answer, closure)}]
    required = [{"id": "scope", "text_en": "Cover all pieces", "action": "select", "object": "global_role",
        "macro_entailment_allowed": True, "acceptable_equivalents": ["for each piece"],
        "critical_fact_ids": ["color"] if critical_color else []},
        {"id": "place", "text_en": "Place each piece on the tray", "action": "place", "object": "piece"}]
    if required_closure:
        required.append({"id": "required_repeat", "text_en": closure, "action": "repeat", "object": "piece"})
    reference = {"variants": [{"id": "main", "nodes": required, "edges": [["scope", "place"]], "optional_steps": []}],
        "grounded_facts": [{"id": "color", "text_en": "The selected piece is orange", "attribute": "color", "value": "orange"}] if critical_color else []}
    item = {"instance_id": "controls/100/C", "task_name": "controls", "layout_id": 100,
        "question_id": "controls.C", "dimension": "C", "aggregation_group": "C1",
        "question_en": "Give a complete high-level plan.", "scoring_type": "C_plan_partial",
        "eligibility": {"status": "eligible"}, "reference": reference}
    extraction = {"nodes": nodes, "before": [["header", "place"], ["place", "closure"]], "diagnostics": []}
    expanded = [{**copy.deepcopy(n), "source_id": n["id"]} for n in nodes]
    if expanded_action:
        expanded[-1]["action"] = expanded_action
    matches = [{"reference_id": "place", "predicted_id": "place", "span": nodes[1]["span"], "rationale": "fixed placement", "contradicted_fact_ids": []}]
    if match_header:
        matches.insert(0, {"reference_id": "scope", "predicted_id": "header", "span": nodes[0]["span"], "rationale": "fixed whole-loop coverage", "contradicted_fact_ids": []})
    if required_closure:
        matches.append({"reference_id": "required_repeat", "predicted_id": "closure", "span": nodes[2]["span"], "rationale": "required repeat", "contradicted_fact_ids": []})
    matching = {"variants": [{"variant_id": "main", "predicted_nodes": expanded, "matches": matches,
        "predicted_before": extraction["before"], "optional_predicted_ids": [], "diagnostics": []}]}
    result = grade_item(item, {"instance_id": item["instance_id"], "status": "normal", "answer_text": answer},
        judge=SemanticJudge(FixtureProvider([extraction, matching])))
    return result


class PlanControlTests(unittest.TestCase):
    def test_exact_provider_backed_matcher_json_is_unchanged_and_full_chain_scores_one(self):
        self.assertEqual(fingerprint(recorded.PROVIDER_BACKED_STACK_MATCH), recorded.PROVIDER_BACKED_STACK_MATCH_SHA256)
        from .test_live_evidence_replay import run
        result = run(recorded.STACK_REFERENCE, recorded.LIVE05_STACK_ANSWER,
            [recorded.LIVE05_STACK_EXTRACT, recorded.PROVIDER_BACKED_STACK_MATCH])
        self.assertEqual((result["status"], result["score"], result["required_nodes"], result["predicted_nodes"], result["matched_nodes"]), ("scored", 1, 31, 31, 31))
        self.assertEqual(result["structural_loop_closures_filtered"], 1)
        self.assertEqual(len(result["normalization"]["variants"][0]["predicted_nodes"]), 32)
        self.assertEqual(result["normalization"]["variants"][0]["optional_predicted_ids"], [])

    def test_pure_closure_of_matched_scope_is_neutral(self):
        result = control_case()
        self.assertEqual((result["score"], result["predicted_nodes"], result["structural_loop_closures_filtered"]), (1, 2, 1))

    def test_role_modifiers_need_frozen_plain_scope_equivalence(self):
        result = control_case("For every movable stacking toy piece")
        self.assertEqual((result["score"], result["structural_loop_closures_filtered"]), (1, 1))

    def test_material_scope_modifiers_cannot_be_silently_dropped(self):
        result = control_case("For every red piece")
        self.assertEqual((result["score"], result["structural_loop_closures_filtered"]), (.8, 0))

    def test_identical_material_scope_can_close_without_expanding_range(self):
        result = control_case("For every red piece", "Repeat for all red pieces.")
        self.assertEqual((result["score"], result["structural_loop_closures_filtered"]), (1, 1))

    def test_changed_scope_new_target_condition_and_repeat_count_stay_extra(self):
        for closure in ("Repeat for all mugs.", "Repeat for all pieces on the wrong tray.",
            "Repeat for all pieces twice.", "Repeat for all pieces again.", "Repeat for all pieces if the board is red."):
            with self.subTest(closure=closure):
                result = control_case(closure=closure)
                self.assertEqual((result["score"], result["predicted_nodes"], result["structural_loop_closures_filtered"]), (.8, 3, 0))

    def test_repeated_physical_operation_is_still_an_extra_action(self):
        result = control_case(closure="Repeat the placement for all pieces.")
        self.assertEqual((result["score"], result["structural_loop_closures_filtered"]), (.8, 0))

    def test_expansion_cannot_disguise_physical_action_as_control(self):
        result = control_case(expanded_action="place_again")
        self.assertEqual((result["score"], result["structural_loop_closures_filtered"]), (.8, 0))

    def test_missing_or_materially_wrong_header_has_no_neutral_closure(self):
        for kwargs in ({"match_header": False}, {"header": "For every blue piece", "critical_color": "blue"}):
            result = control_case(**kwargs)
            self.assertEqual((result["score"], result["structural_loop_closures_filtered"]), (.2, 0))

    def test_required_matched_repeat_is_never_filtered_as_optional_control(self):
        result = control_case(required_closure=True)
        self.assertEqual((result["score"], result["predicted_nodes"], result["matched_nodes"], result["structural_loop_closures_filtered"]), (1, 3, 3, 0))

    def test_unmatched_newer_loop_cannot_borrow_an_older_matched_scope(self):
        from .plan_controls import neutral_loop_closures
        answer = "For every piece. For each mug. Repeat for all pieces."
        first = {"id": "p1", "text_en": "For every piece", "action": "iterate",
            "attributes": {"selector": "every piece", "quantity": "every"}, "span": span_for(answer, "For every piece")}
        second = {"id": "p2", "text_en": "For each mug", "action": "iterate",
            "attributes": {"selector": "each mug", "quantity": "each"}, "span": span_for(answer, "For each mug")}
        closure = {"id": "p3", "text_en": "Repeat for all pieces", "action": "repeat",
            "attributes": {"selector": "all pieces", "quantity": "all"}, "span": span_for(answer, "Repeat for all pieces")}
        sources = {n["id"]: n for n in (first, second, closure)}
        predicted = {n["id"]: {**n, "source_id": n["id"]} for n in (first, second, closure)}
        reference = {"scope": {"macro_entailment_allowed": True, "acceptable_equivalents": ["for each piece"]}}
        neutral, audit = neutral_loop_closures(sources, predicted, [["scope", "p1"]], reference, {"p1"})
        self.assertEqual((neutral, audit), (set(), []))


if __name__ == "__main__":
    unittest.main()
