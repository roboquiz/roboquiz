"""v15 change A: scene_states v2 (switch PYRUALEAN_SCENE_STATES_V2=1); off = the v1 stream unchanged."""
import json
from types import SimpleNamespace

import numpy as np

from pyrualean_forecast import offline_diagnostics as od
from pyrualean_forecast import scene_v2
from .test_scene_states import FakeEnv, rows


class Button:
    dof_names = ['button_joint']
    lower_joint_positions = np.array([0.0]); upper_joint_positions = np.array([0.01])

    def __init__(self):
        self.q = np.array([0.0])

    def get_joint_positions(self):
        return self.q

    def get_joint_velocities(self):
        return np.array([0.2])


class Cube:
    prim_path = '/World/envs/env_0/rigid/cube_1'

    def get_linear_velocity(self):
        return np.array([0.0, 0.0, -0.1])

    def get_angular_velocity(self):
        return np.array([0.0, 0.5, 0.0])


class Water:
    def __init__(self):
        self.points = np.array([[0.0, 0.0, 0.9], [0.01, 0.0, 0.91], [0.5, 0.5, 0.5]], np.float32)

    def get_particle_positions(self):
        return self.points, None, None


def v2_env():
    env = FakeEnv()
    layout = env.scene_manager.layout_manager
    layout.object_records_by_type['Articulation'] = SimpleNamespace(layout_records_by_env=[[dict(inst_name='button_3', label='button')]])
    layout.object_records_by_type['Fluid'] = SimpleNamespace(layout_records_by_env=[[dict(inst_name='water_4', label='water')]])
    layout.poses['button_3'] = ([0.0, 0.0, 0.75], [1.0, 0.0, 0.0, 0.0])
    objects = dict(cube_1=Cube(), cup_2=Cube(), button_3=Button(), water_4=Water())
    layout.get_scene_object = lambda env_idx, name: objects[name]
    boxes = dict(cup_2=np.array([[-0.05, -0.05, 0.85], [0.05, 0.05, 0.95]]), cube_1=np.array([[1, 1, 1], [2, 2, 2]], float),
                 button_3=np.array([[0.4, 0.4, 0.4], [0.6, 0.6, 0.6]]))
    layout.get_instance_bbox_vertices = lambda inst_name, env_idx: boxes[inst_name]
    return env, objects


def test_v2_rows_add_joints_velocities_and_fluid_summaries(tmp_path, monkeypatch):
    monkeypatch.setenv('PYRUALEAN_DIAGNOSTIC_DIR', str(tmp_path)); monkeypatch.setenv(scene_v2.SWITCH, '1')
    env, objects = v2_env()
    od.attach(env)
    objects['button_3'].q = np.array([0.0075])
    env.take_action_batch([dict(left_arm_joint_state=[0.0] * 6, left_ee_joint_state=[1.0])])
    meta, first, second = rows(tmp_path / od.SCENE_FILE)
    assert meta['version'] == second['version'] == 'scene_states_v2' and 'v2_fields' in meta and meta['fluid_every'] == 1
    assert [c['object_id'] for c in meta['candidates']] == ['cube_1', 'cup_2', 'button_3']     # v1 candidate list (fluids are not v1 candidates)
    assert {'objects', 'robots', 'commanded_target', 'action_step', 'physics_step'} <= set(second)   # v1 fields kept
    button = second['articulations']['button_3']
    assert button['joint_names'] == ['button_joint'] and abs(button['joint_ratio'][0] - 0.75) < 1e-9 and button['joint_velocities'] == [0.2]
    assert second['velocities']['cube_1'] == dict(linear_velocity=[0.0, 0.0, -0.1], angular_velocity=[0.0, 0.5, 0.0])
    water = second['fluids']['water_4']
    assert water['count'] == 3 and water['inside']['cup_2'] == 2 and water['inside']['button_3'] == 1 and water['inside']['cube_1'] == 0
    assert len(water['sha256']) == 64 and 'positions' not in json.dumps(water) and second['v2_read_ms'] >= 0


def test_slow_fluid_summary_is_thinned_and_announced(monkeypatch):
    env, _ = v2_env()
    extras = scene_v2.Extras(env)
    clock = iter(np.arange(0, 10, 0.006))
    monkeypatch.setattr(scene_v2.time, 'perf_counter', lambda: next(clock))
    updates = [extras.read(lambda e: None)[1] for _ in range(6)]
    assert any(u and u['kind'] == 'metadata_update' and u['fluid_every'] == scene_v2.FLUID_SLOW_EVERY for u in updates)


def test_switch_off_keeps_the_v1_stream(tmp_path, monkeypatch):
    monkeypatch.setenv('PYRUALEAN_DIAGNOSTIC_DIR', str(tmp_path)); monkeypatch.delenv(scene_v2.SWITCH, raising=False)
    env, _ = v2_env()
    od.attach(env)
    env.take_action_batch([dict(left_arm_joint_state=[0.0] * 6, left_ee_joint_state=[1.0])])
    meta, *states = rows(tmp_path / od.SCENE_FILE)
    assert type(env._offline_diagnostics.scene) is od.SceneRecorder
    assert meta['version'] == od.SCENE_VERSION == 'scene_states_v1' and 'v2_fields' not in meta
    assert all(set(s) == {'kind', 'version', 'unix', 'action_step', 'physics_step', 'backend_control_tick', 'sim_time_s', 'objects',
                          'robots', 'commanded_target', 'trigger'} for s in states)
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(['events.jsonl', od.SCENE_FILE])
