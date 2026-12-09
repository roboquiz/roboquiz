"""Measured frame bridge for laptop, mallet button, and water mug tasks."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .six_task_provider import _EnvProxy, _values
from .six_task_contacts import MeasuredContacts
from .six_task_laptop import LaptopContacts
from .six_task_mallet import MalletContacts
from .six_task_fluid import cup_tilt_deg, liquid_retention


class ButtonCueVisual:
    """Reproduce the captured red-to-blue cue on the button cap only."""
    def __init__(self, env, button, output):
        from pxr import Gf, Sdf, UsdShade
        single = os.environ.get('SINGLE_LAYOUT') or os.environ.get('ROBOQUIZ_LAYOUT_PATH') or os.environ.get('ROBOEXAM_LAYOUT_PATH')
        if single:
            layout = Path(single)
        elif getattr(env, 'evaluation_episode_dirs', None):
            layout = Path(env.evaluation_episode_dirs[0]) / 'layout.json'
        else:
            sm = getattr(env, 'seed_manager', None)
            seed = env.env_seeds[0] if sm is not None else None
            info = (getattr(sm, 'seed_info', None) or {}).get(seed) if sm is not None else None
            if info and info.get('scene_layout'):
                layout = Path(info['scene_layout'])
            else:
                raise AttributeError('Cannot resolve episode layout for ButtonCueVisual')
        spec = json.loads((layout.parent / 'button_visual_binding.json').read_text())
        palette = spec.get('palette') or [[1.0, 0.05, 0.05], [0.05, 0.15, 1.0], [0.05, 0.8, 0.1]]
        if len(palette) != 3 or any(len(color) != 3 for color in palette):
            raise ValueError('invalid captured button cue palette')
        binding = spec['buttons'][0]
        stage = button.stage
        root = stage.GetPrimAtPath(button.usd_prim_path)
        captured_root = binding['visible_cap'].rsplit('/E_button_', 1)[0]
        runtime_root = button.usd_prim_path
        def live_path(path):
            return runtime_root + path[len(captured_root):] if path.startswith(captured_root + '/') else path
        cap_path = live_path(binding['visible_cap'])
        cap = stage.GetPrimAtPath(cap_path)
        if not cap.IsValid() or not root.IsValid():
            candidates = [str(prim.GetPath()) for prim in stage.Traverse()
                          if 'SpringButton' in str(prim.GetPath()) and
                          (str(prim.GetPath()).endswith('P_457ecac1bfb05df0') or
                           str(prim.GetPath()).endswith('SpringButton_2_1'))][:12]
            raise ValueError(
                f'captured button cap or articulation root is missing: '
                f'cap_valid={cap.IsValid()} root_valid={root.IsValid()} '
                f'captured_cap={binding["visible_cap"]} live_cap={cap_path} '
                f'root={button.usd_prim_path} '
                f'candidates={candidates}')
        root_api = UsdShade.MaterialBindingAPI(root)
        relation = root_api.GetDirectBindingRel()
        previous = [str(p) for p in relation.GetTargets()] if relation else []
        native_color = live_path(binding['native_layout_color_restoration']['native_color_material'])
        if previous and previous != [native_color]:
            raise ValueError(f'unexpected root button material binding: {previous}')
        if relation:
            relation.ClearTargets(True)
        material_path = live_path(binding['material'])
        shader_path = live_path(binding['shader'])
        material = UsdShade.Material.Define(stage, material_path)
        shader = UsdShade.Shader.Define(stage, shader_path)
        shader.CreateIdAttr('UsdPreviewSurface')
        color_input = shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f)
        color_input.Set(Gf.Vec3f(*palette[0]))
        shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(0.8)
        shader.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(0.0)
        shader.CreateInput('opacity', Sdf.ValueTypeNames.Float).Set(1.0)
        shader.CreateInput('emissiveColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0, 0, 0))
        shader.CreateInput('specularColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.04, 0.04, 0.04))
        shader.CreateInput('useSpecularWorkflow', Sdf.ValueTypeNames.Int).Set(1)
        shader.CreateOutput('surface', Sdf.ValueTypeNames.Token)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
        UsdShade.MaterialBindingAPI.Apply(cap).Bind(
            material, UsdShade.Tokens.strongerThanDescendants)
        self.color_input = color_input
        self.cue_color = palette[1]
        (output / 'button_visual_runtime_binding.json').write_text(json.dumps({
            'captured_visible_cap': binding['visible_cap'], 'visible_cap': cap_path,
            'material': material_path,
            'root_binding_removed': previous, 'palette': palette,
            'source': str(layout.parent / 'button_visual_binding.json')}, indent=2) + '\n')

    def set_cue(self):
        from pxr import Gf
        self.color_input.Set(Gf.Vec3f(*self.cue_color))


def reset_button_to_captured_upper(env, button, output):
    """Match the dataset's measured initial joint ratio of 1.0."""
    from pxr import UsdPhysics
    info = button.get_all_joints_info()
    if len(info) != 1:
        raise ValueError('expected one physical button prismatic joint')
    upper = float(next(iter(info.values()))['upper'])
    before = float(next(iter(info.values()))['position'])
    targets = {}
    for joint_prim, drive_type in button._iter_drive_joint_prims():
        api = UsdPhysics.DriveAPI.Get(joint_prim, drive_type)
        attr = api.GetTargetPositionAttr()
        targets[str(joint_prim.GetPath())] = {'before': attr.Get(), 'after': upper}
        attr.Set(upper)
    if len(targets) != 1:
        raise ValueError(f'expected one button drive target, found {len(targets)}')
    button.set_current_joint_positions([upper])
    import torch
    button._articulation_view.set_joint_position_targets(
        torch.tensor([[upper]], dtype=torch.float32))
    for _ in range(5):
        env.sim_step(render=False)
    after = float(next(iter(button.get_all_joints_info().values()))['position'])
    (output / 'button_joint_runtime_initialization.json').write_text(json.dumps({
        'before': before, 'requested_upper': upper, 'after_50_physics_steps': after,
        'drive_targets': targets}, indent=2) + '\n')
    if after < upper - 0.001:
        raise ValueError('button failed to remain near captured initial upper joint limit')


class AdvancedTaskFrameProvider:
    def __init__(self, env, index, initial):
        if env.num_envs != 1 or index != 0:
            raise ValueError('six-task physical frame provider currently requires one environment')
        self.env, self.index, self.initial = env, index, initial
        self.proxy = _EnvProxy(env, index)
        output = Path(env.save_dir) / 'Metrics' / 'six_task_physics' / f'episode_{env.env_seeds[0]}'
        output.mkdir(parents=True, exist_ok=True)
        if env.task_name == 'clear_keyboard_then_close_laptop':
            self.contacts = LaptopContacts(self.proxy, tuple(initial['objects']), output)
        elif env.task_name == 'hold_button_until_cue':
            button = self.proxy.task_object('button')
            reset_button_to_captured_upper(env, button, output)
            self.visual = ButtonCueVisual(env, button, output)
            self.contacts = MalletContacts(self.proxy, tuple(initial['objects']), output, initial)
        elif env.task_name == 'hold_water_mug':
            self.contacts = MeasuredContacts(self.proxy, ('cup',), output)
            self.fluid = self.proxy.task_object(initial['fluid']['label'])
        else:
            raise ValueError(f'unsupported special task {env.task_name}')
        self.contacts.calibrate_initial_support()

    def __call__(self, index):
        if index != self.index:
            raise ValueError('physical frame index mismatch')
        now = self.env.reward_manager._subtask_time()
        lm = self.env.scene_manager.layout_manager
        poses = {}
        for label in self.initial['objects']:
            if label == 'water':
                # The fluid reward uses live particle positions, not this
                # unused rigid-pose placeholder required by TaskMachine.
                poses[label] = self.initial['objects'][label]['pose']
                continue
            pos, quat = lm.get_instance_pose(env_idx=index, label=label, relative=True)
            poses[label] = _values(pos) + _values(quat)
        derived = self.contacts(self.proxy, {'time': now, 'poses': poses})
        if self.env.task_name == 'hold_water_mug':
            from pxr import UsdGeom
            points = np.asarray(self.fluid.get_particle_positions()[0], dtype=np.float32)
            info = self.initial['fluid']
            if points.shape != (info['expected_particle_count'], 3):
                raise ValueError(f'live water particle count/shape differs from episode contract: observed={points.shape}, expected={(info["expected_particle_count"], 3)}, dtype={points.dtype}')
            transform = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(
                self.fluid.point_instancer.GetPrim()), dtype=float)
            world = (np.c_[points.astype(float), np.ones(len(points))] @ transform)[:, :3]
            derived['cup_tilt_deg'] = cup_tilt_deg(poses['cup'])
            derived['liquid'] = liquid_retention(
                world, poses['cup'], info['cup_interior'],
                info['expected_particle_count'], info['tolerance'])
            derived['liquid']['source'] = 'live_native_point_instancer'
        return {'time': now, 'poses': poses, **derived}

    def close(self):
        self.contacts.close()
