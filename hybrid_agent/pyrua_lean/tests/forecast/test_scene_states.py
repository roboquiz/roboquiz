"""Simulator-side scene state stream (offline_diagnostics.SceneRecorder) and its policy-side anchor lookup."""
import json
from types import SimpleNamespace

import numpy as np

from pyrualean_forecast import offline_diagnostics as od
from pyrualean_forecast import native_forecast as nf


class FakeLayout:
    def __init__(self):
        self.poses = {'cube_1': ([0.1, -0.13, 0.7775], [1.0, 0.0, 0.0, 0.0]), 'cup_2': ([-0.2, -0.23, 0.80], [0.0, 1.0, 0.0, 0.0])}
        self.object_records_by_type = {
            'Rigid': SimpleNamespace(layout_records_by_env=[[dict(inst_name='cube_1', label='cube'), dict(inst_name='cup_2', label='cup')]]),
            'Light': SimpleNamespace(layout_records_by_env=[[dict(inst_name='lamp', label='light')]])}

    def get_instance_pose(self, env_idx=0, label=None, inst_name=None, relative=True):
        position, quaternion = self.poses[inst_name]
        return np.asarray(position, np.float32), np.asarray(quaternion, np.float32)

    def get_scene_object(self, env_idx, name):
        return SimpleNamespace(prim_path='/World/envs/env_0/rigid/' + name)


class FakeEnv:
    def __init__(self):
        self.scene_manager = SimpleNamespace(layout_manager=FakeLayout())
        context = SimpleNamespace(current_time_step_index=844)
        self.sim = SimpleNamespace(sim=context, common_step_counter=842, _sim_step_counter=844, physics_dt=0.004)
        self.dt = 0.004
        self.obs_manager = SimpleNamespace(collect_interval=10)
        self.take_action_cnt = [0]
        self.step_lim = 700
        data = SimpleNamespace(joint_pos=np.zeros((1, 8)), joint_vel=np.zeros((1, 8)))
        robot = SimpleNamespace(type='target', arm_name='left_arm', gripper_joint_indices=[6, 7])
        self.robot_manager = SimpleNamespace(robot_list=[robot], robot_key=[SimpleNamespace(data=data)],
                                             get_real_endpose=lambda r: {'0': [-0.3, -0.35, 0.92, 0.707, 0.0, 0.0, 0.707]})

    def take_action_batch(self, actions_list):
        self.take_action_cnt[0] += 1
        self.sim._sim_step_counter += 10
        self.sim.sim.current_time_step_index += 10
        self.scene_manager.layout_manager.poses['cube_1'] = ([0.1, -0.13, 0.80], [1.0, 0.0, 0.0, 0.0])

    def is_episode_end(self):
        return False


def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def test_simulator_recorder_writes_metadata_then_one_row_per_action(tmp_path, monkeypatch):
    monkeypatch.setenv('PYRUALEAN_DIAGNOSTIC_DIR', str(tmp_path))
    env = FakeEnv()
    od.attach(env)
    env.take_action_batch([dict(left_arm_joint_state=[0.0] * 6, left_ee_joint_state=[1.0])])
    env.take_action_batch([dict(left_arm_joint_state=[0.1] * 6, left_ee_joint_state=[0.0])])
    meta, *states = rows(tmp_path / od.SCENE_FILE)
    assert meta['kind'] == 'metadata' and meta['quaternion_order'] == 'wxyz' and abs(meta['observation_hz'] - 25.0) < 1e-9
    assert [c['object_id'] for c in meta['candidates']] == ['cube_1', 'cup_2']                          # lights are not scene objects
    assert meta['candidates'][0]['sim_prim'] == '/World/envs/env_0/rigid/cube_1' and meta['contact_force'].startswith('not recorded')
    assert [s['action_step'] for s in states] == [0, 1, 2] and [s['trigger'] for s in states] == ['attach', 'after_take_action_batch', 'after_take_action_batch']
    assert states[0]['physics_step'] == 844 and abs(states[1]['sim_time_s'] - 854 * 0.004) < 1e-9
    cube = states[1]['objects'][0]
    assert cube['object_id'] == 'cube_1' and cube['layout_label'] == 'cube' and abs(cube['position'][2] - 0.80) < 1e-6 and cube['quaternion_wxyz'] == [1.0, 0.0, 0.0, 0.0]
    arm = states[2]['robots'][0]
    assert arm['arm'] == 'left_arm' and len(arm['joint_position']) == 8 and arm['gripper_position'] == [0.0, 0.0] and len(arm['ee_pose_xyz_wxyz']) == 7
    assert states[2]['commanded_target'][0]['left_ee_joint_state'] == [0.0] and 'physics_advanced_during_record' not in states[2]


def test_anchor_lookup_takes_the_row_of_the_anchor_step_or_reports_pending(tmp_path):
    path = tmp_path / od.SCENE_FILE
    path.write_text('\n'.join(json.dumps(x) for x in [dict(kind='metadata', frame='f'), dict(kind='state', action_step=0, objects=[]),
                                                        dict(kind='state', action_step=3, objects=[dict(object_id='a', position=[0, 0, 1])]),
                                                        dict(kind='state', action_step=5, objects=[])]) + '\n{"kind": "sta')   # torn last line
    meta, row = nf.anchor_scene_row(3, tmp_path)
    assert meta['frame'] == 'f' and row['action_step'] == 3
    assert nf.anchor_scene_row(4, tmp_path)[1]['action_step'] == 3                                     # nearest earlier (caller marks pending)
    assert nf.anchor_scene_row(9, tmp_path)[1]['action_step'] == 5
    assert nf.anchor_scene_row(3, tmp_path / 'absent') == (None, None) and nf.anchor_scene_row(None, tmp_path) == (None, None)


def test_diagnostic_wrappers_pass_extra_native_arguments_through(tmp_path, monkeypatch):
    # The classify source calls call_func_parser(check, env_idx, observational=True); the wrapper must not change the signature.
    monkeypatch.setenv('PYRUALEAN_DIAGNOSTIC_DIR', str(tmp_path))
    seen = []

    class Reward:
        def call_func_parser(self, function, env_idx, observational=False):
            seen.append(observational); return 1.0

        def _mark_env_failed(self, env_idx, reason=None):
            seen.append(reason)

        def get_reward(self, *args, **kwargs):
            return 0.0

    env = FakeEnv(); env.reward_manager = Reward()
    od.attach(env)
    assert env.reward_manager.call_func_parser(('is_lift', {}), 0, observational=True) == 1.0
    env.reward_manager._mark_env_failed(0, reason='x')
    assert seen == [True, 'x']
    assert any('is_lift' in json.dumps(p) for p in env._offline_diagnostics.predicates)
