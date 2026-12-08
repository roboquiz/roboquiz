"""Offline lexical-format regressions; no truth-assisted normalization or API."""
import unittest

from .judge import FixtureProvider, SemanticJudge
from .schema import span_for
from .scoring import grade_item
from .test_scoring import item, prediction


class CoordinateFormatCompatibilityTests(unittest.TestCase):
    def contract(self, objects=None):
        return item("point3d_2cm", {"objects": objects or [
            {"id": "red", "aliases": ["red block"], "center_m": [.12, .34, .56]}]}, group="A2")

    def grade(self, answer, points=None, *, contract=None, quotes=None):
        response = {"value": points if points is not None else [
            {"object_id": "red", "center_m": [.12, .34, .56]}],
            "spans": [span_for(answer, quote) for quote in (quotes or [answer])],
            "frame": "environment_origin"}
        return grade_item(contract or self.contract(), prediction(contract or self.contract(), answer),
            judge=SemanticJudge(FixtureProvider([response])))

    def test_thin_space_markdown_tuple_is_explicit_xyz(self):
        answer = r"| red block | \([0.12,\,0.34,\,0.56]\) |"
        result = self.grade(answer)
        self.assertEqual((result["status"], result["score"]), ("scored", 1))

    def test_known_punctuation_whitespace_preserves_original_spans(self):
        for command in (r"\,", r"\;", r"\:", r"\!"):
            with self.subTest(command=command):
                row = "red block: [" + command + "0.12" + command + "," + command + "0.34," + command + "0.56" + command + "]"
                answer = "中文 header 🧩\n" + row + "\nend"
                result = self.grade(answer, quotes=[row])
                self.assertEqual((result["status"], result["score"]), ("scored", 1))
                span = result["normalization"]["spans"][0]
                self.assertEqual((span["start"], span["end"], span["quote"]),
                    (answer.index(row), answer.index(row) + len(row), row))

    def test_known_word_whitespace_with_explicit_boundary(self):
        for command in (r"\quad", r"\qquad"):
            with self.subTest(command=command):
                answer = "red block: [" + command + " 0.12," + command + " 0.34," + command + " 0.56]"
                self.assertEqual(self.grade(answer)["score"], 1)

    def test_mixed_spacing_signed_exponents_and_parentheses(self):
        answer = r"red block: (\! +1.2e-1\:,\;3.4e-1,\qquad 5.6e-1\,) meters."
        self.assertEqual(self.grade(answer)["score"], 1)

    def test_cm_conversion_still_uses_declared_tuple_unit(self):
        answer = r"red block: [12,\,34,\,56] cm."
        self.assertEqual(self.grade(answer)["score"], 1)

    def test_preserved_wrong_values_score_zero_without_repair(self):
        answer = r"red block: [0.91,\,0.82,\,0.73] m."
        points = [{"object_id": "red", "center_m": [.91, .82, .73]}]
        result = self.grade(answer, points)
        self.assertEqual((result["status"], result["score"]), ("scored", 0))
        self.assertEqual(result["normalization"]["value"], points)

    def test_numeric_source_still_rejects_provider_changed_value(self):
        answer = r"red block: [0.91,\,0.82,\,0.73] m."
        self.assertEqual(self.grade(answer)["status"], "normalization_error")

    def test_scattered_numbers_still_rejected(self):
        answer = r"red block width=0.12\, m; example 0.34\; and unrelated 0.56."
        self.assertEqual(self.grade(answer)["status"], "normalization_error")

    def test_reordered_xyz_still_rejected(self):
        answer = r"red block: [0.34,\,0.12,\,0.56] m."
        self.assertEqual(self.grade(answer)["status"], "normalization_error")

    def test_swapped_object_identity_still_rejected(self):
        contract = self.contract([{"id": "red", "aliases": ["red block"], "center_m": [.12, .34, .56]},
            {"id": "blue", "aliases": ["blue block"], "center_m": [.91, .82, .73]}])
        answer = r"red block: [0.12,\,0.34,\,0.56]; blue block: [0.91,\,0.82,\,0.73]."
        points = [{"object_id": "red", "center_m": [.91, .82, .73]},
            {"object_id": "blue", "center_m": [.12, .34, .56]}]
        self.assertEqual(self.grade(answer, points, contract=contract)["status"], "normalization_error")

    def test_duplicate_tuple_cannot_be_created_from_overlapping_quotes(self):
        answer = r"red block: [0.12,\,0.34,\,0.56]."
        points = [{"object_id": "red", "center_m": [.12, .34, .56]}] * 2
        self.assertEqual(self.grade(answer, points, quotes=[answer, answer])["status"], "normalization_error")

    def test_duplicate_identity_retains_first_occurrence_penalty(self):
        answer = r"red block: [0.91,\,0.82,\,0.73]; red block: [0.12,\,0.34,\,0.56]."
        points = [{"object_id": "red", "center_m": [.91, .82, .73]},
            {"object_id": "red", "center_m": [.12, .34, .56]}]
        result = self.grade(answer, points)
        self.assertEqual((result["status"], result["score"]), ("scored", 0))
        self.assertEqual(result["bad_extra"], 1)

    def test_unit_splicing_still_rejected(self):
        answer = r"red block: [12,\,34,\,56] m; unrelated length 1 cm."
        self.assertEqual(self.grade(answer)["status"], "normalization_error")

    def test_unknown_or_extended_commands_still_rejected(self):
        for command in (r"\text", r"\hspace{1em}", r"\quadder", r"\qquadxyz", r"\alpha", r"\unknown"):
            with self.subTest(command=command):
                answer = "red block: [0.12," + command + " 0.34,0.56]."
                self.assertEqual(self.grade(answer)["status"], "normalization_error")

    def test_spacing_never_joins_parts_of_a_number(self):
        answer = r"red block: [0\,.12,\,0.34,\,0.56]."
        self.assertEqual(self.grade(answer)["status"], "normalization_error")


if __name__ == "__main__":
    unittest.main(verbosity=2)
