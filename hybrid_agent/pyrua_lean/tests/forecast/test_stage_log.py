"""v15 change B: read-only native criterion stage log (switch PYRUALEAN_STAGE_LOG=1)."""
from pyrualean_forecast import offline_diagnostics as od
from pyrualean_forecast import stage_log
from .test_scene_states import FakeEnv, rows


class Untouchable:
    """A native RewardManager stand-in whose evaluation methods must never be called by the log."""
    calls = []

    def __init__(self):
        self.check_list = [[[('is_lift', {'label': 'cube'})], [('is_A_in_B', {'label_A': 'cube', 'label_B': 'cup'})]]]
        self.final_check_list = [[[('all_robot_back_to_origin', {})]]]
        self.query_list = [[[[('is_pressed', {'label': 'b1'})], 1, 0]]]
        self.trigger_check_list = [[]]
        self.trigger_query_list = [[]]
        self.score_meta = [{'mode': None, 'gradient': []}]
        self.score_list = [[]]; self.score_achieved = [[]]; self.score_completed_count = [0]
        self.final_score_meta = [{'mode': None, 'gradient': []}]; self.final_score_completed_count = [0]

    def __getattr__(self, name):
        raise AttributeError(name)

    def step(self, *a, **k):
        Untouchable.calls.append('step')

    def check_once(self, *a, **k):
        Untouchable.calls.append('check_once')

    def get_reward(self, *a, **k):
        Untouchable.calls.append('get_reward'); return [1.0]

    def get_score(self, *a, **k):
        Untouchable.calls.append('get_score')

    def call_func_parser(self, *a, **k):
        Untouchable.calls.append('call_func_parser'); return 1.0

    def _mark_env_failed(self, env_idx):
        Untouchable.calls.append('_mark_env_failed')


class StagedEnv(FakeEnv):
    """take_action_batch advances the native state itself (as RewardManager.step inside it would)."""

    def __init__(self):
        super().__init__()
        self.reward_manager = Untouchable(); self.success = [True]; self.end_flag = [False]
        self.script = [lambda rm: rm.check_list[0].pop(0), lambda rm: rm.query_list[0][0].__setitem__(2, 1),
                       lambda rm: rm.check_list[0].pop(0)]

    def take_action_batch(self, actions_list):
        super().take_action_batch(actions_list)
        self.script.pop(0)(self.reward_manager)

    def is_episode_end(self):
        if self.reward_manager.check_list[0]:
            return False
        self.reward_manager.final_check_list[0].pop(0)          # what native get_reward(final_check=True) would do
        self.end_flag = [True]
        return True


def test_stage_log_reads_progress_without_calling_the_reward_manager(tmp_path, monkeypatch):
    monkeypatch.setenv('PYRUALEAN_DIAGNOSTIC_DIR', str(tmp_path)); monkeypatch.setenv(stage_log.SWITCH, '1')
    Untouchable.calls = []
    env = StagedEnv(); od.attach(env)
    for _ in range(3):
        env.take_action_batch([dict(left_arm_joint_state=[0.0] * 6, left_ee_joint_state=[1.0])])
        env.is_episode_end()
    log = rows(tmp_path / stage_log.FILE)
    assert log[0]['kind'] == 'structure' and log[0]['total_check_stages'] == 2 and log[0]['queries'][0]['aim'] == 1
    assert "is_lift" in log[0]['check_stages'][0][0] and log[0]['final_check_stages']
    progress = [r for r in log if r['kind'] == 'progress']
    assert [r['trigger'] for r in progress] == ['attach', 'after_take_action_batch', 'after_take_action_batch', 'after_take_action_batch',
                                                'after_is_episode_end']
    assert [r['completed_check_stages'] for r in progress] == [0, 1, 1, 2, 2] and progress[2]['queries'] == [dict(aim=1, current=1)]
    assert [r['derived_reward'] for r in progress] == [0.0, 0.0, 0.0, 0.0, 1.0] and progress[-1]['end_flag'] is True
    assert Untouchable.calls == []                              # no check / step / get_* / parser call by the log or its hooks


def test_failed_flag_or_query_over_aim_gives_derived_failure(tmp_path, monkeypatch):
    env = StagedEnv(); rm = env.reward_manager
    rm.check_list[0].clear(); rm.final_check_list[0].clear(); rm.query_list[0][0][2] = 2
    row = stage_log.progress(env, rm, 2)
    assert row['query_over_aim'] and row['derived_reward'] == 0.0
    rm.query_list[0][0][2] = 1; env.success = [False]
    assert stage_log.progress(env, rm, 2)['derived_reward'] == 0.0
    env.success = [True]
    assert stage_log.progress(env, rm, 2)['derived_reward'] == 1.0


def test_switch_off_writes_no_stage_log(tmp_path, monkeypatch):
    monkeypatch.setenv('PYRUALEAN_DIAGNOSTIC_DIR', str(tmp_path)); monkeypatch.delenv(stage_log.SWITCH, raising=False)
    env = StagedEnv(); od.attach(env)
    env.take_action_batch([dict(left_arm_joint_state=[0.0] * 6, left_ee_joint_state=[1.0])])
    assert not (tmp_path / stage_log.FILE).exists() and getattr(env._offline_diagnostics, 'stage', None) is None
