import copy
import json

import numpy as np
import pytest

from pyrualean_forecast.compiler import compile_prefix,InsufficientPlan
from pyrualean_forecast.contracts import Snapshot
from .test_native_optional import make,MOVE,FixtureClient


def hold(duration=7.68,method='hold_current_pose'):
    return dict(method=method,kwargs=dict(duration_s=duration))


def test_default5s_condition_is128_measured_pose_and_gripper_commands(tmp_path):
    env,tool=make(tmp_path,extended=False)
    env.q['left']=[.1]*6;env.g['left']=.3;env.g['right']=.7
    snapshot=Snapshot.capture(env,{})
    plan=compile_prefix(snapshot,[hold()],5.12,{a:[0.]*6 for a in ('left','right')})
    assert plan.covered_controls==128 and len(plan.joint_targets)==128
    assert plan.deterministic_controls==0
    assert plan.metadata['available_condition_controls']==192
    assert plan.metadata['requested_coverage_complete']
    expected=[.1]*6+[.3]+[0.]*6+[.7]
    assert np.allclose(plan.joint_targets,np.tile(expected,(128,1)))
    assert plan.metadata['condition_segments'][0]['kind']=='explicit_hold_hypothesis'
    assert not env.actions;plan.verify()


def test_insufficient_bare_move_refused_before_model_service(tmp_path):
    env,tool=make(tmp_path,extended=True,enabled=True)
    before=FixtureClient.calls
    result=tool.execute_tool('predict_video',dict(action_plan=[MOVE]))
    assert result.result['error_code']=='insufficient_plan'
    assert result.result['requested_controls']==128
    assert 0<result.result['available_controls']<128
    assert not result.images and FixtureClient.calls==before
    assert tool.windows_used==0 and not env.actions


def test_unknown_current_targets_not_assumed_and_last_actual_command_is_bound(tmp_path,monkeypatch):
    from pyrualean_forecast import tool as module
    monkeypatch.setattr(module,'export_video',lambda path,*a,**kw:path.write_bytes(b'FIXTURE'))
    env,tool=make(tmp_path,extended=True,enabled=True)
    before=FixtureClient.calls
    failure=tool.execute_tool('predict_video',dict(action_plan=[hold(method='hold_current_targets')]))
    assert 'unverifiable_current_targets' in failure.result['error']
    assert FixtureClient.calls==before and not env.actions
    tool.execute_tool('python',dict(code="robo.set_gripper('right',1)"))
    prior=copy.deepcopy(env.actions);step=env.step_count
    predicted=tool.execute_tool('predict_video',dict(action_plan=[hold(method='hold_current_targets')]))
    assert 'error' not in predicted.result and predicted.result['covered_controls']==128
    plan=tool._active_plan
    expected=[v for arm in ('left','right') for key in (arm+'_arm_joint_state',arm+'_ee_joint_state') for v in prior[-1][key]]
    assert np.allclose(plan.joint_targets,np.tile(expected,(128,1)))
    assert env.actions==prior and env.step_count==step


def test_explicit_hold_extension_remains_same_snapshot_plan_and_retires_after_real_move(tmp_path,monkeypatch):
    from pyrualean_forecast import tool as module
    monkeypatch.setattr(module,'export_video',lambda path,*a,**kw:path.write_bytes(b'FIXTURE'))
    env,tool=make(tmp_path,extended=True,enabled=True)
    first=tool.execute_tool('predict_video',dict(action_plan=[hold()])).result
    assert first['covered_controls']==128
    extended=tool.execute_tool('extend_prediction',dict(prediction_id=first['prediction_id'])).result
    assert extended['covered_controls']==192 and extended['covered_horizon_s']==7.68
    assert extended['plan_hash']==first['plan_hash']
    assert extended['initial_snapshot_hash']==first['initial_snapshot_hash']
    assert not env.actions
    tool.execute_tool('python',dict(code="robo.move_to([.2,-.15,.95],arm='right',pitch=90,gripper=-1)"))
    assert env.step_count>0 and tool.active_prediction is None
    assert 'error' in tool.execute_tool('extend_prediction',dict(prediction_id=first['prediction_id'])).result


def test_declared5s_hold_does_not_implicitly_authorize7s_extension(tmp_path,monkeypatch):
    from pyrualean_forecast import tool as module
    monkeypatch.setattr(module,'export_video',lambda path,*a,**kw:path.write_bytes(b'FIXTURE'))
    env,tool=make(tmp_path,extended=True,enabled=True)
    first=tool.execute_tool('predict_video',dict(action_plan=[hold(5.12)])).result
    calls=FixtureClient.calls
    refused=tool.execute_tool('extend_prediction',dict(prediction_id=first['prediction_id']))
    assert 'No additional explicit condition' in refused.result['error']
    assert FixtureClient.calls==calls and not env.actions
