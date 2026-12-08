import copy
import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch
import unittest


def reward_class():
    parser_module = ModuleType('env.reward_manager.func_parser')
    class Parser:
        def __init__(self, count):
            pass
        def reset(self):
            pass
        def initialize(self, env):
            self.env = env
    parser_module.Func_Parser = Parser
    transformer = ModuleType('utils.transformer')
    transformer.safe_deepcopy_keep_callable = copy.deepcopy
    modules = {'env.reward_manager.func_parser': parser_module, 'utils': ModuleType('utils'),
               'utils.transformer': transformer}
    path = Path(__file__).resolve().parents[2] / 'simulator/env/reward_manager/reward_manager.py'
    spec = importlib.util.spec_from_file_location('reward_manager_under_test', path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict('sys.modules', modules):
        spec.loader.exec_module(module)
    return module.RewardManager


class RewardIntegrationTests(unittest.TestCase):
    def test_prompt_lifecycle_uses_adapter_score_and_reward_and_resets(self):
        rm = reward_class()(1)
        calls = []
        rm.prompt_adapters = [SimpleNamespace(step=lambda: calls.append('step'), score=30, reward=0)]
        rm.step([0])
        self.assertEqual(calls, ['step'])
        self.assertEqual(rm.get_score(), [30])
        self.assertEqual(rm.get_reward(), [0])
        rm.prompt_adapters[0].score = 100
        rm.prompt_adapters[0].reward = 1
        self.assertEqual(rm.get_score(), [100])
        self.assertEqual(rm.get_reward(), [1])
        rm.reset()
        self.assertEqual(rm.prompt_adapters, [])
        self.assertEqual(rm.native_goal_adapters, {})

    def test_goal_event_is_written_after_source_event_without_recursion(self):
        rm = reward_class()(1)
        rows = []
        rm.set_subtask_event_sink(lambda index, row: rows.append(row), 0)
        rm.native_goal_adapters = {0: SimpleNamespace(on_event=lambda row: [{'kind': 'goal_transition'}])}
        rm._emit_subtask(0, {'kind': 'subtask'})
        self.assertEqual([row['kind'] for row in rows], ['subtask', 'goal_transition'])

    def test_final_reward_catalog_describes_native_and_prompt_without_evaluation(self):
        rm = reward_class()(1)
        rm.env = SimpleNamespace(sim=SimpleNamespace(_sim_step_counter=0, physics_dt=0.004))
        rm.check_list[0] = [[('is_stacked', {'label_list': ['bowl0', 'bowl1']})]]
        rows = []
        rm.set_subtask_event_sink(lambda index, row: rows.append(row), 0)
        rm.emit_final_reward_catalog()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['id'], 'reward_final')
        self.assertEqual(rows[0]['conditions']['ordered_checks'][0][0]['predicate'], 'is_stacked')
        self.assertFalse(rows[0]['loss_event'])
        rm.prompt_adapters = [SimpleNamespace(checks=[[('is_joint_position_below_ratio', {'label': 'button0'})]])]
        rows.clear()
        rm.emit_final_reward_catalog()
        self.assertEqual(rows[0]['definition'], 'prompt_adapter')
        self.assertEqual(rows[0]['conditions']['ordered_stage_conditions'][0][0]['predicate'],
                         'is_joint_position_below_ratio')

    def test_future_native_score_predicate_is_not_logged_at_time_zero(self):
        rm = reward_class()(1)
        rows = []
        rm.set_subtask_event_sink(lambda index, row: rows.append(row), 0)
        rm.native_goal_adapters = {0: SimpleNamespace(on_event=lambda row: [])}
        rm.score_meta[0]['mode'] = 'transition'
        rm.subtask_specs = [[dict(id='score_02', source='score', stage_index=2,
                                  checks=[('always_true', {})])]]
        rm.check_once = lambda *args, **kwargs: True
        rm._update_subtasks()
        self.assertFalse(any(row.get('event') == 'completed' for row in rows))
        rm.score_completed_count[0] = 2
        rm._update_subtasks()
        self.assertEqual(sum(row.get('event') == 'completed' for row in rows), 1)


if __name__ == '__main__':
    unittest.main()
