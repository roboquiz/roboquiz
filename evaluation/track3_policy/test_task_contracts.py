import unittest

from Metrics.task_contracts import episode_contract, TASKS


def layout(labels):
    return {'Rigid': {'test': [{'label': label} for label in labels]}}


class ContractTests(unittest.TestCase):
    def test_supported_tasks(self):
        self.assertEqual(len(TASKS), 24)

    def test_five_digit_scene_includes_fifth_digit(self):
        result = episode_contract('arrange_largest_number', layout([f'digit_{i}' for i in range(5)]))
        self.assertIn('digit_4', result['feasible_target_objects'])

    def test_equation_uses_only_actual_solutions(self):
        result = episode_contract('solve_equation', layout(['num_0', 'num_1', 'plus']),
                                  context={'equation_solutions': ['plus']})
        self.assertEqual(result['feasible_target_objects'], ['plus'])

    def test_missing_conveyor_binding_rejected(self):
        with self.assertRaises(ValueError):
            episode_contract('match_and_pick_from_conveyor', layout(['target0', 'target1']))

    def test_pack_no_orientation_requirement(self):
        result = episode_contract('pack_mixed_objects_into_box_v1', layout(list('ABCD') + ['box']),
                                  {'task_order': list('BDAC'), 'instruction': '(B), (D), (A), (C)'})
        self.assertFalse(result['orientation_required'])
        self.assertEqual(result['initial_target_objects'], ['B'])

    def test_button_both_orders_have_same_initial_targets(self):
        result = episode_contract('set_button_colors', layout(['left_button', 'right_button']),
                                  {'instruction': 'Set the left button to red and the right button to blue.'},
                                  {'start_colors': [0, 0], 'target_colors': [0, 1]})
        self.assertEqual(result['initial_target_objects'], ['left_button', 'right_button'])
        self.assertFalse(result['strict_order'])
        self.assertEqual(result['scores'], [15, 30])
        self.assertEqual(result['final_score'], 100)

    def test_all_eighteen_resolve_with_runtime_context(self):
        cases = {
            'arrange_largest_number': [f'digit_{i}' for i in range(5)],
            'build_tower': [f'block{i}' for i in range(8)], 'hang_mugs': ['mug0', 'mug1', 'mug2'],
            'imitate_sorting_sequence': [f't{i}' for i in range(5)], 'insert_key': ['key'],
            'match_and_pick_from_conveyor': ['target1'], 'pour_liquid_into_cup': ['bottle'],
            'press_by_number': ['button0', 'button1', 'button2'], 'push_T': ['t'],
            'solve_equation': ['plus'], 'stack_bowls': ['bowl0', 'bowl1', 'bowl2'],
        }
        context = {'reference_order': ['t4', 't0', 't3', 't1', 't2'],
                   'conveyor_targets': ['target1'], 'equation_solutions': ['plus']}
        for task, labels in cases.items():
            with self.subTest(task=task):
                result = episode_contract(task, layout(labels), context=context)
                self.assertEqual(set(result['feasible_target_objects']), set(labels))


if __name__ == '__main__':
    unittest.main()
