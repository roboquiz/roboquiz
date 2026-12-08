"""v15 change C: snapshot capture / restore / sim-side branches (switches PYRUALEAN_SNAPSHOT, PYRUALEAN_RESTORE_SNAPSHOT, ...)."""
import json
import queue
import random
import sys
from types import SimpleNamespace

import numpy as np

from pyrualean_forecast import offline_diagnostics as od
from pyrualean_forecast import snapshot, stage_log, scene_v2
from pyrualean_forecast import episode as ep


class Rigid:
    def __init__(self, p):
        self.p = np.array(p, float); self.q = np.array([1.0, 0, 0, 0]); self.v = np.zeros(3); self.w = np.zeros(3)

    def get_world_pose(self): return self.p.copy(), self.q.copy()
    def set_world_pose(self, position, orientation): self.p = np.array(position, float); self.q = np.array(orientation, float)
    def get_linear_velocity(self): return self.v.copy()
    def set_linear_velocity(self, v): self.v = np.array(v, float)
    def get_angular_velocity(self): return self.w.copy()
    def set_angular_velocity(self, w): self.w = np.array(w, float)


class Button(Rigid):
    def __init__(self):
        super().__init__([0.0, 0.0, 0.75]); self.j = np.array([0.002]); self.jv = np.array([0.0])

    def get_joint_positions(self): return self.j.copy()
    def set_joint_positions(self, j): self.j = np.array(j, float)
    def get_joint_velocities(self): return self.jv.copy()
    def set_joint_velocities(self, v): self.jv = np.array(v, float)


class Instancer:
    def __init__(self, owner): self.owner = owner
    def GetVelocitiesAttr(self):
        owner = self.owner
        return SimpleNamespace(Get=lambda: owner.vel, Set=lambda v: setattr(owner, 'vel', np.asarray(v, np.float32)))


class Water:
    def __init__(self):
        self.pos = np.array([[0.0, 0.0, 0.9], [0.01, 0, 0.9]], np.float32); self.vel = np.zeros((2, 3), np.float32)
        self.point_instancer = Instancer(self)

    def get_particle_positions(self): return self.pos.copy(), None, None
    def set_particle_positions(self, p): self.pos = np.asarray(p, np.float32)


class Entity:
    """IsaacLab Articulation stand-in: torch tensors (num_envs, dof)."""

    def __init__(self):
        import torch
        self.data = SimpleNamespace(joint_pos=torch.zeros((1, 8)), joint_vel=torch.zeros((1, 8)), joint_pos_target=torch.zeros((1, 8)))

    def write_joint_state_to_sim(self, pos, vel):
        self.data.joint_pos = pos.clone(); self.data.joint_vel = vel.clone()

    def set_joint_position_target(self, target):
        self.data.joint_pos_target = target.clone()

    def write_data_to_sim(self):
        pass


class Seq:
    def __init__(self): self.control_seq = queue.Queue()


class Env:
    def __init__(self):
        objects = dict(cube_1=Rigid([0.1, -0.1, 0.78]), button_2=Button(), water_3=Water())
        records = lambda *names: SimpleNamespace(layout_records_by_env=[[dict(inst_name=n, label=n.split('_')[0]) for n in names]])
        layout = SimpleNamespace(object_records_by_type=dict(Rigid=records('cube_1'), Articulation=records('button_2'), Fluid=records('water_3')),
                                 get_scene_object=lambda env_idx, name: objects[name])
        self.objects = objects
        self.scene_manager = SimpleNamespace(layout_manager=layout)
        robot = SimpleNamespace(type='target', arm_name='left_arm')
        control = SimpleNamespace(prev_control=[{'left_arm': {'position': [0.1] * 6}}], control_queue=[Seq()])
        self.robot_manager = SimpleNamespace(robot_list=[robot], robot_key=[Entity()], control_manager=control)
        self.reward_manager = SimpleNamespace(check_list=[[['a'], ['b']]], final_check_list=[[['f']]], query_list=[[[['q'], 1, 0]]],
                                              trigger_check_list=[[]], trigger_query_list=[[]], score_meta=[{'mode': None}],
                                              func_parser=SimpleNamespace(pre_state=[{'cube_1': [0.1, -0.1, 0.78]}], joint_ratio_transition_state=[{}]))
        self.take_action_cnt = [0]; self.success = [True]; self.end_flag = [False]
        self.support_arm_action = [1, 2]; self.query_support_times = 0
        self.sim = SimpleNamespace(_sim_step_counter=0, sim=SimpleNamespace(current_time_step_index=0))
        self.log = SimpleNamespace(actions=[], ticks=0)          # test bookkeeping (not plain data: restore leaves it alone)

    def sim_step(self, render=False):
        self.log.ticks += 1

    def take_action_batch(self, actions_list):
        self.log.actions.append(actions_list[0]); self.take_action_cnt[0] += 1
        self.objects['cube_1'].p = self.objects['cube_1'].p + np.array([0.0, 0.0, 0.01])
        self.reward_manager.check_list[0] = self.reward_manager.check_list[0][1:]

    def is_episode_end(self):
        return not self.reward_manager.check_list[0]


def fake_pxr(monkeypatch):
    monkeypatch.setitem(sys.modules, 'pxr', SimpleNamespace(Vt=SimpleNamespace(Vec3fArray=SimpleNamespace(FromNumpy=lambda a: a)),
                                                           UsdPhysics=SimpleNamespace()))


def test_capture_then_restore_round_trip(tmp_path, monkeypatch):
    fake_pxr(monkeypatch)
    env = Env(); env.take_action_cnt[0] = 25
    random.seed(7); expected = random.random(); random.seed(7)
    manifest = snapshot.capture(env, tmp_path, 25, 'periodic')
    assert manifest['step'] == 25 and set(manifest['files']) == {'physics.npz', 'logical.pkl'}
    assert 'object/cube_1/pose' in manifest['arrays'] and 'fluid/water_3/positions' in manifest['arrays'] and 'robot/0/joint_pos_target' in manifest['arrays']
    assert {'reward_manager', 'func_parser', 'task', 'counters', 'control', 'rng'} <= set(manifest['logical_sections'])
    assert 'support_arm_action' in manifest['logical_sections']['task']
    # the episode moves on
    env.take_action_batch([{}]); env.objects['button_2'].j[:] = 0.009; env.objects['water_3'].pos += 0.05
    env.robot_manager.robot_key[0].data.joint_pos[:] = 0.3; env.support_arm_action = [9]; random.random()
    env.robot_manager.control_manager.control_queue[0].control_seq.put('pending')
    folder = tmp_path / 'snapshots' / '000025_periodic'
    got, report = snapshot.restore(env, folder, tmp_path / 'restore_report.json')
    assert report['readback']['passed'] and report['final_readback']['passed'] and report['usable'], json.dumps({k: report[k] for k in ('readback', 'final_readback', 'settle', 'write_failures', 'rewrite_failures')}, default=str)
    assert env.log.ticks == snapshot.SETTLE_TICKS and report['settle']['passed']
    assert abs(env.objects['cube_1'].p[2] - 0.78) < 1e-12 and env.objects['button_2'].j[0] == 0.002
    assert np.allclose(env.objects['water_3'].pos[0], [0.0, 0.0, 0.9]) and float(env.robot_manager.robot_key[0].data.joint_pos.max()) == 0.0
    assert env.take_action_cnt == [25] and env.reward_manager.check_list == [[['a'], ['b']]] and env.support_arm_action == [1, 2]
    assert env.robot_manager.control_manager.control_queue[0].control_seq.empty() and random.random() == expected


def test_tampered_snapshot_is_refused(tmp_path):
    env = Env(); snapshot.capture(env, tmp_path, 0, 'periodic')
    folder = tmp_path / 'snapshots' / '000000_periodic'
    (folder / 'logical.pkl').write_bytes(b'x')
    try:
        snapshot.load(folder)
    except ValueError as error:
        assert 'changed' in str(error)
    else:
        raise AssertionError('tampered snapshot accepted')


def test_periodic_and_requested_snapshots_before_the_action(tmp_path, monkeypatch):
    monkeypatch.setenv(snapshot.EVERY, '2')
    env = Env(); shooter = snapshot.Snapshotter(env, tmp_path, lambda e: (_ for _ in ()).throw(e))
    snapshot.request(tmp_path, 1, 'f001'); snapshot.request(tmp_path, 1, 'f002')
    for _ in range(4):
        shooter.before_action(); env.take_action_batch([{}])
    names = sorted(p.name for p in (tmp_path / 'snapshots').iterdir())
    assert names == ['000000_periodic', '000001_forecast_f001', '000001_forecast_f002', '000002_periodic']


def test_replay_and_plan_actions(tmp_path):
    diag = tmp_path / 'src' / 'offline_diagnostics'; diag.mkdir(parents=True)
    rows = [dict(kind='metadata')] + [dict(kind='state', trigger='after_take_action_batch', action_step=k,
                                           commanded_target=[dict(left_arm_joint_state=[k] * 6)]) for k in range(1, 6)]
    (diag / od.SCENE_FILE).write_text('\n'.join(json.dumps(r) for r in rows) + '\n')
    assert [a['left_arm_joint_state'][0] for a in snapshot.replay_actions(tmp_path / 'src', 2, 2)] == [3, 4]
    np.savez(tmp_path / 'plan.npz', joint14=np.arange(28, dtype=float).reshape(2, 14))
    first = next(snapshot.plan_actions(tmp_path / 'plan.npz'))
    assert first == dict(left_arm_joint_state=[0, 1, 2, 3, 4, 5], left_ee_joint_state=[6.0], right_arm_joint_state=[7, 8, 9, 10, 11, 12],
                         right_ee_joint_state=[13.0])


def test_replay_branch_writes_its_result_and_ends(tmp_path, monkeypatch):
    fake_pxr(monkeypatch)
    env = Env(); snapshot.capture(env, tmp_path / 'orig', 0, 'periodic')
    diag = tmp_path / 'orig' / 'offline_diagnostics'; diag.mkdir(parents=True)
    rows = [dict(kind='state', trigger='after_take_action_batch', action_step=k, commanded_target=[dict(step=k)]) for k in (1, 2, 3)]
    (diag / od.SCENE_FILE).write_text('\n'.join(json.dumps(r) for r in rows) + '\n')
    env.take_action_batch([{}])
    monkeypatch.setenv(snapshot.RESTORE, str(tmp_path / 'orig' / 'snapshots' / '000000_periodic'))
    monkeypatch.setenv(snapshot.MODE, 'replay'); monkeypatch.setenv(snapshot.SOURCE, str(tmp_path / 'orig'))
    branch = tmp_path / 'branch'; branch.mkdir()
    assert snapshot.run_branch(env, branch, print) is True
    result = json.loads((branch / 'branch_result.json').read_text())
    assert result['status'] == 'completed' and result['actions_executed'] == 2 and result['episode_end'] and result['native_success']
    assert [a['step'] for a in env.log.actions[1:]] == [1, 2] and json.loads((branch / 'restore_report.json').read_text())['usable']


def test_all_switches_off_equal_the_v14_5_outputs(tmp_path, monkeypatch):
    for name in (scene_v2.SWITCH, stage_log.SWITCH, snapshot.SWITCH, snapshot.RESTORE, snapshot.MODE):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('PYRUALEAN_DIAGNOSTIC_DIR', str(tmp_path / 'offline_diagnostics'))
    from .test_scene_states import FakeEnv
    env = FakeEnv(); od.attach(env)
    env.take_action_batch([dict(left_arm_joint_state=[0.0] * 6, left_ee_joint_state=[1.0])])
    observer = env._offline_diagnostics
    assert type(observer.scene) is od.SceneRecorder and getattr(observer, 'stage', None) is None and getattr(observer, 'snapshotter', None) is None
    assert sorted(p.name for p in tmp_path.iterdir()) == ['offline_diagnostics']
    assert sorted(p.name for p in (tmp_path / 'offline_diagnostics').iterdir()) == ['events.jsonl', od.SCENE_FILE]
    assert json.loads((tmp_path / 'offline_diagnostics' / od.SCENE_FILE).read_text().splitlines()[0])['version'] == 'scene_states_v1'
    assert ep.v15_versions('abc') == dict(harness_commit='abc', scene_states_version='scene_states_v1', stage_log_version=None,
                                          snapshot_version=None, branch=None)


def test_restore_writes_velocities_as_torch_when_the_simulator_uses_torch(tmp_path, monkeypatch):
    import torch
    fake_pxr(monkeypatch)
    env = Env(); cube = env.objects['cube_1']
    cube.get_linear_velocity = lambda: torch.zeros(3); cube.get_angular_velocity = lambda: torch.zeros(3)
    seen = []
    cube.set_linear_velocity = lambda v: seen.append(type(v)); cube.set_angular_velocity = lambda v: seen.append(type(v))
    snapshot.capture(env, tmp_path, 0, 'periodic')
    _, report = snapshot.restore(env, tmp_path / 'snapshots' / '000000_periodic', tmp_path / 'r.json')
    assert seen and all(t is torch.Tensor for t in seen) and not report['write_failures']


def test_check_list_is_rebuilt_from_the_stage_log_when_not_captured(tmp_path, monkeypatch):
    fake_pxr(monkeypatch)
    env = Env()
    env.reward_manager.check_list = [[['a'], ['b'], ['c']]]
    snapshot.capture(env, tmp_path, 4, 'periodic')
    folder = tmp_path / 'snapshots' / '000004_periodic'
    import pickle
    logical = pickle.loads((folder / 'logical.pkl').read_bytes()); logical['reward_manager'].pop('check_list')
    (folder / 'logical.pkl').write_bytes(pickle.dumps(logical))
    manifest = json.loads((folder / 'manifest.json').read_text())
    manifest['files']['logical.pkl']['sha256'] = snapshot._sha(folder / 'logical.pkl'); (folder / 'manifest.json').write_text(json.dumps(manifest))
    diag = tmp_path / 'offline_diagnostics'; diag.mkdir()
    (diag / 'stage_log.jsonl').write_text('\n'.join(json.dumps(dict(kind='progress', action_step=k, completed_check_stages=c)) for k, c in ((2, 0), (3, 1), (4, 2), (9, 3))) + '\n')
    env.reward_manager.check_list = [[['a'], ['b'], ['c']]]          # the branch starts from a fresh reset
    _, report = snapshot.restore(env, folder, tmp_path / 'r.json')
    assert report['check_list_rebuilt'] == dict(rebuilt=True, completed_stages=2, remaining=1, source=str(diag / 'stage_log.jsonl'))
    assert env.reward_manager.check_list == [[['c']]]


def test_plan_branch_window_is_the_forecast_coverage_and_settle_does_not_decide(tmp_path, monkeypatch):
    fake_pxr(monkeypatch)
    env = Env(); snapshot.capture(env, tmp_path / 'orig', 0, 'forecast_f001')
    fdir = tmp_path / 'orig' / 'forecasts' / 'forecast_001'; fdir.mkdir(parents=True)
    np.savez(fdir / 'plan.npz', joint14=np.zeros((10, 14)))
    (fdir / 'result.json').write_text(json.dumps(dict(covered_s=0.08)))          # 2 control steps at 25 Hz
    assert snapshot.covered_steps(fdir / 'plan.npz') == 2
    env.reward_manager.check_list = [[['a'], ['b'], ['c'], ['d']]]
    monkeypatch.setenv(snapshot.RESTORE, str(tmp_path / 'orig' / 'snapshots' / '000000_forecast_f001'))
    monkeypatch.setenv(snapshot.MODE, 'plan'); monkeypatch.setenv(snapshot.PLAN, str(fdir / 'plan.npz')); monkeypatch.delenv(snapshot.STEPS, raising=False)
    monkeypatch.setattr(snapshot, '_frames', lambda env: {})
    env.sim_step = lambda render=False: env.objects['cube_1'].__setattr__('p', env.objects['cube_1'].p + 0.01)   # objects move while settling
    branch = tmp_path / 'b'; branch.mkdir()
    assert snapshot.run_branch(env, branch, print) is True
    result = json.loads((branch / 'branch_result.json').read_text()); report = json.loads((branch / 'restore_report.json').read_text())
    assert report['usable'] and not report['settle']['passed'] and report['settle']['decides_usable'] is False
    assert result['window_steps'] == 2 and result['actions_executed'] == 2 and result['window_source'] == 'forecast covered_s'
