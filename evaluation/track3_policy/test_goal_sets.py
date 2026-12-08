import unittest

from Metrics.goal_sets import GoalSequence, merge_goal_catalog, read_goal_sets


class GoalSequenceTests(unittest.TestCase):
    def test_wrong_order_cannot_be_repaired(self):
        seq = GoalSequence({"a", "b", "c"}, ({"a"}, {"b"}, {"c"}), (5, 30, 100))
        seq.observe({0}, 1)
        seq.observe({2}, 2)
        seq.observe({1}, 3)
        seq.observe({2}, 4)
        self.assertEqual(seq.score, 5)
        self.assertEqual(seq.completed, 1)
        self.assertEqual(seq.violation["reason"], "out_of_order")

    def test_reusable_blue_button_is_not_removed(self):
        seq = GoalSequence({"button0", "button1", "button2"},
                           ({"button0", "button2"}, {"button1", "button2"}), (30, 100))
        event = seq.observe({0}, 1)
        self.assertEqual(event["next_target_objects"], ["button1", "button2"])
        self.assertEqual(seq.observe({1}, 2)["score"], 100)

    def test_simultaneous_future_completion_rejected(self):
        seq = GoalSequence({"a", "b"}, ({"a"}, {"b"}), (15, 100))
        seq.observe({0, 1}, 1)
        self.assertEqual(seq.score, 0)
        self.assertIsNotNone(seq.violation)

    def test_initial_uncovered_state_is_not_an_event(self):
        seq = GoalSequence({"cup0", "cup1", "cup2"},
                           ({"cup0"}, {"cup1"}, {"cup2"}, {"cup1"}, {"cup2"}, {"cup0"}),
                           (0, 0, 5, 15, 30, 100))
        self.assertIsNone(seq.observe(set(), 0))
        self.assertIsNone(seq.violation)
        for i in range(6):
            seq.observe({i}, i + 1)
        self.assertEqual(seq.score, 100)

    def test_missing_catalog_is_unknown(self):
        self.assertIsNone(read_goal_sets({"task": "solve_equation"}))

    def test_conflicting_catalog_rejected(self):
        seq = GoalSequence({"a", "b"}, ({"a"}, {"b"}), (15, 100))
        with self.assertRaises(ValueError):
            merge_goal_catalog([{"kind": "goal_catalog", "goal_sets": seq.catalog()},
                                {"kind": "goal_catalog", "goal_sets": {}}], {})


if __name__ == "__main__":
    unittest.main()
