import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pyrualean_forecast.offline_diagnostics import (
    attach, program_unmet, policy_conclusion, observe_stop, stage_native)


class NativeReward:
    def __init__(self, env):
        self.env = env
        self.calls = 0
        self.func_parser = SimpleNamespace(pre_state=[])

    def call_func_parser(self, function, env_idx):
        return function[1]['value']

    def _mark_env_failed(self, env_idx):
        self.env.success[env_idx] = False

    def get_reward(self, final_check=True):
        self.calls += 1
        return [1.0 if self.env.condition_met and self.env.success[0] else 0.0]


class NativeEnv:
    def __init__(self):
        self.success = [True]
        self.end_flag = [False]
        self.take_action_cnt = [0]
        self.step_lim = 10
        self.condition_met = False
        self.sim = SimpleNamespace(sim=SimpleNamespace(current_time_step_index=0), common_step_counter=0)
        self.dt = .008
        self.sim_cfg = SimpleNamespace(decimation=5)
        self.reward_manager = NativeReward(self)
        self.observation_calls = 0
        self.marker = object()

    def get_obs(self):
        self.observation_calls += 1
        return {}

    def take_action_batch(self, actions):
        self.take_action_cnt[0] += 1
        self.sim.sim.current_time_step_index += 5
        self.is_episode_end()
        return self.marker

    def is_episode_end(self):
        reward = self.reward_manager.get_reward(final_check=False)
        if not self.end_flag[0]:
            if reward[0] > 1-1e-3:
                self.end_flag[0] = True
                self.success[0] = True
            elif self.take_action_cnt[0] >= self.step_lim or not self.success[0]:
                self.end_flag[0] = True
                self.success[0] = False
        return all(self.end_flag)


def native_final_judge(env, observed):
    if env.is_episode_end():
        return
    if observed:
        program_unmet(env, 0)
    env.success[0] = False
    env.is_episode_end()


class DiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.environment = patch.dict(os.environ, PYRUALEAN_DIAGNOSTIC_DIR=str(self.root))
        self.environment.start()

    def tearDown(self):
        self.environment.stop()
        self.directory.cleanup()

    def first(self):
        return json.loads((self.root/'first_cause.json').read_text())

    def test_native_violation_survives_final_judge_and_retains_branch_values(self):
        env = NativeEnv()
        attach(env)
        query_list = [('is_lift', dict(label='t', z_threshold=.01))]
        aim_num, current_num = 0, 1
        env.reward_manager._mark_env_failed(0)
        initial = (self.root/'first_cause.json').read_bytes()
        native_final_judge(env, True)
        self.assertEqual(initial, (self.root/'first_cause.json').read_bytes())
        self.assertEqual(self.first()['kind'], 'native_predicate_violation')
        self.assertEqual(self.first()['actual_branch_values']['current_num'], current_num)
        self.assertEqual(self.first()['actual_branch_values']['aim_num'], aim_num)
        self.assertFalse(env.success[0])

    def test_program_unmet_is_not_invented_lift_and_reward_count_is_unchanged(self):
        original, observed = NativeEnv(), NativeEnv()
        attach(observed)
        native_final_judge(original, False)
        native_final_judge(observed, True)
        self.assertEqual(original.reward_manager.calls, observed.reward_manager.calls)
        self.assertEqual(self.first()['kind'], 'program_ended_conditions_unmet')
        self.assertEqual(self.first()['actual_predicates'], [])
        self.assertEqual(observed.take_action_cnt, [0])
        self.assertEqual(observed.sim.sim.current_time_step_index, 0)

    def test_budget_is_normal_policy_stop_before_cleanup(self):
        env = NativeEnv()
        attach(env)
        policy_root = self.root/'episode'
        observe_stop(policy_root, 'call_budget')
        toolkit = SimpleNamespace(turn_budget_exhausted=True, finish=None)
        policy_conclusion(policy_root, 'completed', toolkit, {'errors': []})
        with patch.dict(os.environ, PYRUALEAN_DIAGNOSTIC_DIR=str(policy_root/'offline_diagnostics')):
            ending_env = NativeEnv()
            attach(ending_env)
            native_final_judge(ending_env, True)
        value = json.loads((policy_root/'offline_diagnostics/first_cause.json').read_text())
        self.assertEqual(value['kind'], 'python_call_budget')
        self.assertNotIn('API', value['kind'])

    def test_logging_adds_neither_control_nor_reward_nor_capture_and_preserves_return(self):
        original, observed = NativeEnv(), NativeEnv()
        attach(observed)
        actions = [{'left_arm_joint_state': [0.0]*6}]
        before = json.dumps(actions)
        original.take_action_batch(actions)
        returned = observed.take_action_batch(actions)
        self.assertIs(returned, observed.marker)
        self.assertEqual(before, json.dumps(actions))
        self.assertEqual(original.take_action_cnt, observed.take_action_cnt)
        self.assertEqual(original.reward_manager.calls, observed.reward_manager.calls)
        self.assertEqual(original.sim.sim.current_time_step_index, observed.sim.sim.current_time_step_index)
        self.assertEqual(observed.observation_calls, 0)

    def test_unwritable_diagnostic_root_does_not_block_native_action(self):
        bad = self.root/'regular_file'
        bad.write_text('not a directory')
        env = NativeEnv()
        with patch.dict(os.environ, PYRUALEAN_DIAGNOSTIC_DIR=str(bad)):
            attach(env)
            self.assertIs(env.take_action_batch([{}]), env.marker)
        self.assertEqual(env.take_action_cnt, [1])


if __name__ == '__main__':
    unittest.main()
