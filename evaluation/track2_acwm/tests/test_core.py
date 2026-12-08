from __future__ import annotations

import math
import unittest

from acwm_eval.summary import describe, selected_groups


class SummaryHelpersTest(unittest.TestCase):
    def test_describe_returns_population_statistics(self) -> None:
        result = describe([1.0, 2.0, 3.0])
        self.assertEqual(result["count"], 3)
        self.assertEqual(result["mean"], 2.0)
        self.assertAlmostEqual(result["std_population"], math.sqrt(2.0 / 3.0))
        self.assertEqual(result["min"], 1.0)
        self.assertEqual(result["max"], 3.0)

    def test_describe_rejects_empty_or_nonfinite_values(self) -> None:
        for values in ([], [float("nan")], [float("inf")]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                describe(values)

    def test_selected_groups_preserves_primary_contract(self) -> None:
        self.assertEqual(selected_groups({"heldout73": False}), {"all100"})
        self.assertEqual(
            selected_groups({"heldout73": True}),
            {"heldout73", "all100"},
        )


if __name__ == "__main__":
    unittest.main()
