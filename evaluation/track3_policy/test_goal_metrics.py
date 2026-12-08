import unittest
import json
import tempfile
from pathlib import Path

from Metrics.goal_sets import GoalSequence
from Metrics.goal_metrics import selection_metrics, stage_transition_metrics


def choice(label, time):
    return {"kind": "target_selection", "layout_label": label, "sim_time_s": time}


class GoalMetricTests(unittest.TestCase):
    def setUp(self):
        self.seq = GoalSequence({"red0", "red1", "blue"},
                                ({"red0", "blue"}, {"red1", "blue"}), (30, 100))
        self.meta = {"task": "press_by_number", "goal_sets": self.seq.catalog()}

    def test_first_differs_from_all_choices(self):
        result = selection_metrics([choice("red1", 1), choice("blue", 2)], self.meta, {})
        self.assertFalse(result["first_selection_correct"])
        self.assertEqual(result["sequential_accuracy"], 1)

    def test_blue_reuse_and_no_last_grasp_inference(self):
        event = self.seq.observe({0}, 1)
        result = stage_transition_metrics([event, choice("blue", 2)], self.meta, {})
        self.assertEqual(result["accuracy"], 1)

    def test_distractor_counts_in_denominator(self):
        result = stage_transition_metrics([self.seq.observe({0}, 1), choice("distractor", 2)], self.meta, {})
        self.assertEqual(result["denominator"], 1)
        self.assertEqual(result["accuracy"], 0)

    def test_earlier_target_is_wrong(self):
        result = stage_transition_metrics([self.seq.observe({0}, 1), choice("red0", 2)], self.meta, {})
        self.assertEqual(result["repeated_target_count"], 1)
        self.assertEqual(result["accuracy"], 0)

    def test_missing_catalog_does_not_guess_from_static_list(self):
        result = selection_metrics([choice("red0", 1)], {"task": "press_by_number"},
                                   {"press_by_number": {"objects": ["red0", "red1", "blue"]}})
        self.assertIsNone(result["first_selection_correct"])
        self.assertIsNone(result["sequential_accuracy"])

    def test_same_time_uses_log_order(self):
        event = self.seq.observe({0}, 1)
        result = stage_transition_metrics([choice("red0", 1), event, choice("blue", 1)], self.meta, {})
        self.assertEqual(result["accuracy"], 1)

    def test_loss_reopens_explicit_target(self):
        event = self.seq.observe({0}, 1)
        result = stage_transition_metrics([event, {"kind": "goal_state", "sim_time_s": 1.5,
                                                  "current_target_objects": ["red0"]},
                                           choice("red0", 2)], self.meta, {})
        self.assertEqual(result["accuracy"], 1)

    def test_no_choice_after_terminal_not_stagnation(self):
        self.seq.observe({0}, 1)
        result = stage_transition_metrics([self.seq.observe({1}, 2)], self.meta, {}, False)
        self.assertEqual(result["denominator"], 0)

    def test_serialized_episode_aggregate_preserves_wrong_distractor(self):
        from Metrics.compute_metrics import compute
        meta = dict(self.meta, kind='metadata', seed=1)
        rows = [meta, choice('red0', 0.2), self.seq.observe({0}, 1),
                choice('distractor', 2), choice('blue', 3),
                {'kind': 'episode_end', 'sim_time_s': 4}]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'env0_seed1.actions.jsonl').write_text(
                ''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
            (root / 'env0_seed1.states.jsonl').write_text(json.dumps(meta) + '\n', encoding='utf-8')
            result = root / '_result.json'
            result.write_text(json.dumps({'success_rate': 0, 'score': 30}), encoding='utf-8')
            _, _, document, _ = compute(root, result_path=result)
            aggregate = document['aggregate']
            self.assertEqual(aggregate['first_selection_accuracy'], 1)
            self.assertAlmostEqual(aggregate['all_selection_accuracy'], 2 / 3)
            self.assertEqual(aggregate['stage_transition_accuracy'], 0)
            self.assertEqual(aggregate['stage_transition_denominator'], 1)
            self.assertEqual(aggregate['wrong_target_count'], 1)
            self.assertEqual(document['schema_version'], 5)


if __name__ == '__main__':
    unittest.main()
