import unittest
from types import SimpleNamespace
from Metrics.native_goals import NativeGoals


class NativeGoalTests(unittest.TestCase):
    def adapter(self, contract, checks):
        adapter = NativeGoals.__new__(NativeGoals)
        adapter.index = 0
        adapter.contract = contract
        adapter.feasible = set(contract['feasible_target_objects'])
        adapter.active = {}
        adapter.seen_stages = set()
        adapter.rm = SimpleNamespace(score_completed_count=[1],
            subtask_specs=[[{'id': 'score_01', 'stage_index': 1, 'checks': checks}]],
            check_once=lambda check, index, observational=True: check[0] != 'false')
        return adapter

    def test_stack_uses_two_bowl_witness_not_last_grasp(self):
        contract = {'feasible_target_objects': ['bowl0', 'bowl1', 'bowl2'], 'strict_order': False}
        checks = [('open', {}), [[('stacked', {'label_list': ['bowl0', 'bowl2']})],
                                 [('false', {'label_list': ['bowl0', 'bowl1']})]]]
        adapter = self.adapter(contract, checks)
        event = {'kind': 'subtask', 'source': 'score', 'subtask': 'score_01',
                 'event': 'completed', 'sim_time_s': 1}
        rows = adapter.on_event(event)
        self.assertEqual(rows[0]['completed_target_objects'], ['bowl0', 'bowl2'])
        self.assertEqual(rows[0]['next_target_objects'], ['bowl1'])

    def test_future_observational_completion_is_not_progress(self):
        adapter = self.adapter({'feasible_target_objects': ['a'], 'strict_order': False}, [('ok', {'label': 'a'})])
        adapter.rm.score_completed_count = [0]
        self.assertEqual(adapter.on_event({'kind': 'subtask', 'source': 'score', 'subtask': 'score_01',
                                          'event': 'completed', 'sim_time_s': 0}), [])

    def test_press_blue_reuse(self):
        contract = {'feasible_target_objects': ['button0', 'button1', 'button2'], 'strict_order': True,
                    'ordered_target_sets': [['button0', 'button2'], ['button1', 'button2']]}
        adapter = self.adapter(contract, [])
        rows = adapter.on_event({'kind': 'subtask', 'source': 'score', 'subtask': 'score_01',
                                 'event': 'completed', 'sim_time_s': 1})
        self.assertEqual(rows[0]['next_target_objects'], ['button1', 'button2'])


if __name__ == '__main__':
    unittest.main()
