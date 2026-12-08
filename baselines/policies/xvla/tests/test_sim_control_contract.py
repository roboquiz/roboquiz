"""Exercise the checkout's pure interpolation method without importing Isaac/rollout."""
import ast
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def interpolation_method():
    source=Path(__file__).resolve().parents[4]/'src/eval_client/eval_env.py'
    if not source.is_file():pytest.skip('Requires the parent RoboDojo checkout')
    tree=ast.parse(source.read_text())
    methods=[node for node in ast.walk(tree) if isinstance(node,ast.FunctionDef) and node.name=='process_control_info']
    assert len(methods)==1
    scope={'np':np,'deepcopy':deepcopy}
    exec(compile(ast.fix_missing_locations(ast.Module(body=methods,type_ignores=[])),str(source),'exec'),scope)
    return scope['process_control_info']


def test_actual_simulator_consumes_each_25hz_target_as_10_joint_substeps():
    robot=SimpleNamespace(type='target',arm_name='left_arm',gripper_name='left_ee',
                          ee_type='gripper',gripper_scale=[0,1],gripper_move={'mimic':[0,-1,1]})
    manager=SimpleNamespace(robot_list=[robot],process_name=lambda name:name+'_joint_state',
        get_joint=lambda robot,env_idx_list:{0:[0.,0.]},
        get_end_effector_real_val=lambda robot,env_idx_list:{0:[0.,1.]})
    control={'left_arm_joint_state':{'position':[9.,18.]},
             'left_ee_joint_state':{'position':[.9,.1]}}
    dt=.004;freq=25
    env=SimpleNamespace(robot_manager=manager,obs_manager=SimpleNamespace(collect_interval=1/(dt*freq)))
    method=interpolation_method();sequence=method(env,control,0)
    assert len(sequence)==10 and len(sequence)*dt==pytest.approx(.04)
    np.testing.assert_allclose([p['left_arm_joint_state']['position'] for p in sequence],
                               [[i,2*i] for i in range(1,9)]+[[9,18],[9,18]])
    np.testing.assert_allclose([p['left_ee_joint_state']['position'] for p in sequence],
                               [[i*.1,1-i*.1] for i in range(1,9)]+[[.9,.1],[.9,.1]])
    assert control['left_arm_joint_state']['position']==[9.,18.]
