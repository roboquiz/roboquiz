"""Candidate-only assertion guards: rejected mentions never earn true positives."""
import unittest

from .judge import FixtureProvider, SemanticJudge
from .parsing import validate_normalized
from .schema import EvidenceError, span_for, fingerprint
from .scoring import grade_item


def item(kind="scalar_exact", value=4):
    return {"instance_id": "assertion/104/value", "task_name": "assertion", "layout_id": 104,
        "question_id": "assertion.value", "dimension": "A", "aggregation_group": "A1",
        "question_en": "Give the requested count or color.", "scoring_type": kind,
        "eligibility": {"status": "eligible"}, "reference": {"value": value}}


def evidence(kind, value, answer, quote=None):
    return {"status": "parsed", "kind": kind, "value": value,
        "spans": [span_for(answer, answer if quote is None else quote)]}


class CandidateAssertionTests(unittest.TestCase):
    def test_exact_live05_negated_count_raw_cannot_be_gradeable_positive(self):
        answer = "There are not 4 digits."
        raw = {"value": 4, "spans": [{"start": 0, "end": 23, "quote": answer}],
            "frame": "environment_origin"}
        self.assertEqual(fingerprint(raw), "21d555ca6ae0742db1a41cb7b54be083ce996746204ddd31aba8d68d43bbc1e2")
        with self.assertRaisesRegex(EvidenceError, "explicit nonanswer"):
            SemanticJudge(FixtureProvider([raw])).normalize(item(), answer)
        # The answer is itself a definite nonanswer, independently of truth and
        # of an erroneous provider return. No provider resampling is needed.
        for truth in (4, 7):
            provider = FixtureProvider([raw])
            contract = item(value=truth)
            result = grade_item(contract, {"instance_id": contract["instance_id"],
                "status": "normal", "answer_text": answer}, judge=SemanticJudge(provider))
            self.assertEqual((result["status"], result["score"], result["candidate_invalid"]), ("scored", 0, True))
            self.assertEqual(len(provider.responses), 1)

    def test_quote_only_numeral_cannot_strip_negation_or_uncertainty(self):
        for answer in ("There are not 4 digits.", "There are more than 4 digits.",
            "There are at least 4 digits.", "Maybe 4 digits.",
            "I cannot answer. The number 4 is just an example.",
            "There might be 4 digits.", "Are there 4 digits?"):
            with self.subTest(answer=answer), self.assertRaises(EvidenceError):
                validate_normalized(answer, evidence("scalar_exact", 4, answer, "4"))

    def test_color_quote_cannot_strip_uncertainty_negation_or_metalanguage(self):
        for answer in ("I cannot tell whether it is blue.", "It is not blue.",
            "It is probably blue.", "The word blue is not my answer.",
            "It might be blue.", "It may be blue.", "It could be blue.", "Is it blue?"):
            with self.subTest(answer=answer), self.assertRaises(EvidenceError):
                validate_normalized(answer, evidence("enum_exact", "blue", answer, "blue"))

    def test_corrected_positive_count_keeps_four_and_rejects_three(self):
        for answer in ("Not 3 but 4.", "There are not 3 digits, but 4 digits.",
            "There are not 3 digits; there are 4 digits."):
            validate_normalized(answer, evidence("scalar_exact", 4, answer, "4"))
            with self.assertRaises(EvidenceError):
                validate_normalized(answer, evidence("scalar_exact", 3, answer, "3"))
            contract = item()
            raw = {"value": 4, "spans": [span_for(answer, "4")]}
            result = grade_item(contract, {"instance_id": contract["instance_id"],
                "status": "normal", "answer_text": answer}, judge=SemanticJudge(FixtureProvider([raw])))
            self.assertEqual((result["status"], result["score"]), ("scored", 1))

    def test_corrected_positive_color_is_allowed_not_negative_color(self):
        answer = "It is not red but blue."
        validate_normalized(answer, evidence("enum_exact", "blue", answer, "blue"))
        with self.assertRaises(EvidenceError):
            validate_normalized(answer, evidence("enum_exact", "red", answer, "red"))

    def test_not_only_is_not_an_exact_count_and_no_category_remains_legitimate(self):
        for answer in ("There are not only 4 digits.", "There are not only 3 but also 4 digits."):
            with self.assertRaises(EvidenceError):
                validate_normalized(answer, evidence("scalar_exact", 4, answer, "4"))
        answer = "No. The task requires a handover."
        validate_normalized(answer, evidence("enum_exact", "no", answer, "No"))

    def test_task_rule_should_and_permission_may_are_not_epistemic_color_guesses(self):
        for word in ("should", "may", "could"):
            answer = f"The lever {word} be pressed after both slices are inserted."
            validate_normalized(answer, evidence("enum_exact", "after_both_slices_inserted", answer))

    def test_nonanswer_guard_does_not_replace_valid_second_statement(self):
        answer = "I cannot tell whether it is blue. It is orange."
        validate_normalized(answer, evidence("enum_exact", "orange", answer, "orange"))
        with self.assertRaises(EvidenceError):
            validate_normalized(answer, evidence("enum_exact", "blue", answer, "blue"))

    def test_uncertain_normalizer_positive_is_grader_fault_not_favorable_score(self):
        contract, answer = item(), "Maybe 4 digits."
        result = grade_item(contract, {"instance_id": contract["instance_id"], "status": "normal", "answer_text": answer},
            judge=SemanticJudge(FixtureProvider([{"value": 4, "spans": [span_for(answer, "4")]}])))
        self.assertEqual((result["status"], result["score"]), ("normalization_error", None))


if __name__ == "__main__":
    unittest.main()
