import unittest

from Metrics.equation_logic import equation_groups, solve_group


class EquationLogicTests(unittest.TestCase):
    def test_single_equation(self):
        group = equation_groups({'mat0', 'mat1', 'mat2', 'mat4', 't0', 't1', 't2'})[0]
        result = solve_group(group, {'t0': 4, 't1': 'plus', 't2': 5},
                             {9: ['num_9']}, {})
        self.assertEqual(result['missing_mat'], 'mat4')
        self.assertEqual(result['missing_list'], ['num_9'])

    def test_multiple_unordered_equations(self):
        labels = {f'q{i}_{part}{n}' for i in (0, 1, 2)
                  for part, indices in (('mat', (0, 1, 2, 4)), ('t', (0, 2, 4)))
                  for n in indices}
        groups = equation_groups(labels)
        self.assertEqual([g[0] for g in groups], ['q0', 'q1', 'q2'])
        values = {f'q{i}_t0': 3 for i in (0, 1, 2)}
        values.update({f'q{i}_t2': 2 for i in (0, 1, 2)})
        values.update({f'q{i}_t4': 5 for i in (0, 1, 2)})
        results = [solve_group(group, values, {}, {'plus': ['plus']}) for group in groups]
        self.assertEqual([r['missing_mat'] for r in results],
                         ['q0_mat1', 'q1_mat1', 'q2_mat1'])

    def test_multiple_blanks_in_one_equation_rejected(self):
        group = ('q0', ['q0_mat0', 'q0_mat1', 'q0_mat2', 'q0_mat4'],
                 ['q0_t0', 'q0_t2'])
        with self.assertRaisesRegex(ValueError, 'exactly one empty pad'):
            solve_group(group, {'q0_t0': 1, 'q0_t2': 2}, {}, {})


if __name__ == '__main__':
    unittest.main()
