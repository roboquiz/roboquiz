"""Measured PhysX frame for the three rigid-object six-task cases."""
from pathlib import Path

from .six_task_contacts import MeasuredContacts


def _values(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu()
    return value.tolist() if hasattr(value, 'tolist') else list(value)


class _EnvProxy:
    def __init__(self, env, index):
        self.env, self.index = env, index

    def __getattr__(self, name):
        if name == '_new7_tick':
            return int(self.env.sim._sim_step_counter)
        return getattr(self.env, name)

    def task_object(self, label):
        lm = self.env.scene_manager.layout_manager
        name = lm.get_instance_name(self.index, label)
        if name is None:
            raise ValueError(f'object label absent from loaded scene: {label}')
        obj = lm.get_scene_object(self.index, name)
        if obj is None:
            raise ValueError(f'object instance absent from loaded scene: {label}')
        return obj

    def measured_poses(self, labels):
        lm = self.env.scene_manager.layout_manager
        poses = {}
        for label in labels:
            pos, quat = lm.get_instance_pose(env_idx=self.index, label=label, relative=True)
            poses[label] = _values(pos) + _values(quat)
        return poses


class RigidTaskFrameProvider:
    def __init__(self, env, index, initial):
        if env.num_envs != 1 or index != 0:
            raise ValueError('six-task physical frame provider currently requires one environment')
        self.env, self.index, self.initial = env, index, initial
        self.proxy = _EnvProxy(env, index)
        output = Path(env.save_dir) / 'Metrics' / 'six_task_physics' / f'episode_{env.env_seeds[0]}'
        self.contacts = MeasuredContacts(self.proxy, tuple(initial['objects']), output)
        self.contacts.calibrate_initial_support()

    def __call__(self, index):
        if index != self.index:
            raise ValueError('physical frame index mismatch')
        now = self.env.reward_manager._subtask_time()
        lm = self.env.scene_manager.layout_manager
        poses = {}
        for label in self.initial['objects']:
            pos, quat = lm.get_instance_pose(env_idx=index, label=label, relative=True)
            poses[label] = _values(pos) + _values(quat)
        derived = self.contacts(self.proxy, {'time': now, 'poses': poses})
        return {'time': now, 'poses': poses, **derived}

    def close(self):
        self.contacts.close()
