"""Malformed Judge identities must be grader faults, never worker crashes."""
import copy
import unittest

from .judge import FixtureProvider, SemanticJudge
from .parsing import validate_coordinate_sources
from .schema import EvidenceError, span_for
from .scoring import grade_item
from .test_scoring import item, prediction


class CoordinateIdentityValidationTests(unittest.TestCase):
    def contract(self):
        return item("point3d_2cm", {"objects": [
            {"id": "red", "aliases": ["red block"], "center_m": [.12, .34, .56]}]}, group="A2")

    def response(self, answer, identity="red", center=None):
        return {"value": [{"object_id": identity, "center_m": center or [.12, .34, .56]}],
            "spans": [span_for(answer, answer)], "frame": "environment_origin"}

    def grade(self, answer, response):
        contract = self.contract()
        return grade_item(contract, prediction(contract, answer),
            judge=SemanticJudge(FixtureProvider([response])))

    def test_null_identity_exact_judge_result_is_null_fault(self):
        answer = "red block center: **[0.12, 0.34, 0.56] m**."
        response = self.response(answer, None)
        original = copy.deepcopy(response)
        result = self.grade(answer, response)
        self.assertEqual((result["status"], result["score"]), ("normalization_error", None))
        self.assertIn("coordinate object_id must be a nonempty string", result["reason"])
        self.assertEqual(response, original)

    def test_nonstring_identities_are_explicit_evidence_errors(self):
        answer = "red block: [0.12, 0.34, 0.56]"
        for identity in (None, 7, True, [], {}, ["red"], {"id": "red"}):
            with self.subTest(identity=identity):
                evidence = self.response(answer, identity)
                with self.assertRaisesRegex(EvidenceError, "coordinate object_id"):
                    validate_coordinate_sources(self.contract(), evidence, answer)

    def test_empty_identities_are_explicit_evidence_errors(self):
        answer = "red block: [0.12, 0.34, 0.56]"
        for identity in ("", " ", "\t\n"):
            with self.subTest(identity=identity):
                result = self.grade(answer, self.response(answer, identity))
                self.assertEqual((result["status"], result["score"]), ("normalization_error", None))

    def test_one_malformed_point_does_not_partially_score_valid_point(self):
        answer = "red block: [0.12, 0.34, 0.56]; unknown: [0.91, 0.82, 0.73]"
        response = self.response(answer)
        response["value"].append({"object_id": None, "center_m": [.91, .82, .73]})
        self.assertEqual((self.grade(answer, response)["status"],
            self.grade(answer, response)["score"]), ("normalization_error", None))

    def test_valid_canonical_identity_still_scores(self):
        answer = "red block: [0.12, 0.34, 0.56]"
        result = self.grade(answer, self.response(answer))
        self.assertEqual((result["status"], result["score"]), ("scored", 1))

    def test_valid_unknown_identity_retains_missing_plus_extra_penalty(self):
        answer = "green block: [0.12, 0.34, 0.56]"
        result = self.grade(answer, self.response(answer, "unbound:green block"))
        self.assertEqual((result["status"], result["score"], result["bad_extra"]), ("scored", 0, 1))

    def test_wrong_numeric_values_still_score_zero(self):
        answer = "red block: [0.91, 0.82, 0.73]"
        result = self.grade(answer, self.response(answer, center=[.91, .82, .73]))
        self.assertEqual((result["status"], result["score"]), ("scored", 0))

    def test_no_reported_points_remains_candidate_omission(self):
        answer = "I cannot locate the red block."
        response = {"value": [], "spans": [span_for(answer, answer)], "frame": "environment_origin"}
        result = self.grade(answer, response)
        self.assertEqual((result["status"], result["score"]), ("scored", 0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
