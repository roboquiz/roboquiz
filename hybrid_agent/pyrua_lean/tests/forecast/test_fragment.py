"""Offline v12 reference/execution tests; fixtures are not method-effect evidence."""
import copy
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from pyrualean.arms import ArmToolkit
from pyrualean_forecast.contracts import Snapshot
from pyrualean_forecast.fragment import FragmentToolkit
from pyrualean_forecast.fragment_compiler import compile_fragment, normalize_fragment
from pyrualean_forecast.fragment_prompt import build
from pyrualean_forecast.tool import install
from .test_adaptive_duration import StrideFourClient
from .test_native_optional import make, MOVE
from .test_stage_gate import choice, deliver, execute, selected
from .test_prompt_integration import native_prompt

CLOSE=dict(method='set_gripper',kwargs=dict(arm='right',gripper=1),id='close')
OPEN=dict(method='set_gripper',kwargs=dict(arm='right',gripper=-1),id='release')
LIFT=copy.deepcopy(MOVE);LIFT['kwargs']['gripper']=0;LIFT['id']='lift'


def setup(tmp_path,monkeypatch,enabled=True):
    from pyrualean_forecast import tool as module
    monkeypatch.setattr(module,'export_video',lambda path,*a,**k:path.write_bytes(b'OFFLINE_FIXTURE'))
    env,raw=make(tmp_path,extended=False)
    t=FragmentToolkit(raw.robo,arm='cells',workspace=tmp_path/'v12',max_turns=100,
        images='on-demand',feedback='pure',prediction_enabled=enabled,acwm_config={},client_factory=StrideFourClient)
    return env,t


def compile_for(env,t,calls,**kw):
    return compile_fragment(Snapshot.capture(env,{}),calls,t.native._tools['move_pose'].args[1],**kw)


def submit(t,calls,**kw):
    return t.execute_tool('submit_stage',dict(action_plan=calls,stage_selection=choice(True),**kw))


def test_complete_close_lift_reference_contains_both_actions_no_fixed_tail(tmp_path,monkeypatch):
    env,t=setup(tmp_path,monkeypatch)
    p=compile_for(env,t,[CLOSE,LIFT]);p.verify()
    seg=p.metadata['condition_segments'];assert len(seg)==2
    assert seg[0]['control_end_exclusive']==10
    assert seg[1]['control_start']==10 and seg[1]['control_end_exclusive']>10
    assert p.covered_controls==sum(x['control_end_exclusive']-x['control_start'] for x in seg)
    assert p.covered_controls/25==p.metadata['required_full_horizon_s']
    assert p.metadata['full_condition_plan_covered'] and not p.metadata['full_native_feedback_execution_predicted']
    assert p.deterministic_controls==2 and p.covered_controls>p.deterministic_controls
    assert not p.metadata['post_action_observation']['declared']
    assert all(x['reference']['future_feedback_observed'] is False for x in seg)
    assert env.step_count==0 and not env.actions
    assert np.allclose(p.joint_targets[:10,13],0)
    assert np.any(p.joint_targets[10:p.covered_controls,7:13]!=p.joint_targets[0,7:13])


def test_descend_release_retreat_is_not_one_trigger_action(tmp_path,monkeypatch):
    env,t=setup(tmp_path,monkeypatch)
    retreat=copy.deepcopy(LIFT);retreat['id']='retreat';retreat['kwargs']['xyz'][2]=.98
    p=compile_for(env,t,[LIFT,OPEN,retreat])
    ids=[x['source_instruction']['id'] for x in p.metadata['source_instruction_coverage']]
    assert ids==['lift','release','retreat']
    assert p.metadata['full_condition_plan_covered'] and p.covered_controls>20
    assert not env.actions


def test_short_partial_horizon_and_no_future_sample_do_not_invent_tail(tmp_path,monkeypatch):
    env,t=setup(tmp_path,monkeypatch)
    p=compile_for(env,t,[LIFT,OPEN],preview_mode='partial',horizon_s=1.)
    assert p.covered_controls==25 and p.metadata['truncated']
    with pytest.raises(ValueError,match='preview_mode=partial'):compile_for(env,t,[LIFT],horizon_s=1)
    r=submit(t,[CLOSE],preview_mode='partial',horizon_s=.04)
    assert not r.result['forecast_available'] and r.result['valid_future_frame_count']==0
    assert t.windows_used==0 and len(r.images)==3 and not env.actions


def test_cap_reports_full_required_time_and_suffix_without_changing_plan(tmp_path,monkeypatch):
    env,t=setup(tmp_path,monkeypatch)
    calls=[dict(method='set_gripper',kwargs=dict(arm='right',gripper=1 if i%2==0 else -1),id=str(i)) for i in range(12)]
    p=compile_for(env,t,calls,max_horizon_s=1.28,window_budget=1)
    assert p.metadata['required_full_horizon_s']==4.8 and p.covered_controls==32
    assert not p.metadata['full_condition_plan_covered'] and len(p.metadata['uncovered_instructions'])==9
    assert p.metadata['split_after_instruction_id']=='2'
    assert p.metadata['uncovered_instructions'][0]['control_start']==32
    assert len(p.spec['calls'])==12 and len(p.ee20)==32
    long=compile_for(env,t,[CLOSE,dict(method='hold_last_target',kwargs=dict(until_s=20))])
    assert long.metadata['required_full_horizon_s']==20 and long.covered_controls==192
    assert 'model_horizon_limit' in long.metadata['limiting_reasons']
    assert not env.actions


def test_compile_boundary_reports_unknown_suffix_not_full_plan(tmp_path,monkeypatch):
    env,t=setup(tmp_path,monkeypatch)
    bad=copy.deepcopy(LIFT);bad['kwargs']['xyz']=[100,100,100]
    p=compile_for(env,t,[CLOSE,bad,OPEN])
    assert p.covered_controls==10 and p.metadata['required_full_horizon_s'] is None
    assert not p.metadata['full_condition_plan_covered']
    assert len(p.metadata['uncovered_instructions'])==2
    assert p.metadata['uncovered_instructions'][0]['source_instruction_id']=='lift'
    assert not env.actions


@pytest.mark.parametrize('enabled',[True,False])
def test_predict_never_acts_review_before_native_execution_and_feedback_stops_changed_suffix(tmp_path,monkeypatch,enabled):
    env,t=setup(tmp_path/'new',monkeypatch,enabled)
    ref,raw=make(tmp_path/'raw',extended=False)
    r=submit(t,[CLOSE,LIFT]);assert 'error' not in r.result,r.result
    pid=r.result['plan_id'];assert env.step_count==0 and t._cell_index==0
    assert len(r.images)==(6 if enabled else 3)
    assert 'later model request' in execute(t,pid).result['error']
    deliver(t,r,1)
    result=execute(t,pid);assert 'error' not in result.result,result.result
    raw.execute_tool('python',dict(code="robo.set_gripper('right',1)"))
    assert env.actions==ref.actions and t._cell_index==1
    e=result.result['registered_fragment_execution']
    assert len(e['calls'])==1 and len(e['pending_calls'])==1 and not e['prediction_suffix_valid']
    assert e['actual_client_actions']==5 and not e['forecast_only_holds_executed']
    assert t.active_prediction is None
    new=submit(t,[LIFT]);assert new.result['plan_id']!=pid
    assert 'current stage' in execute(t,pid).result['error']
    assert env.step_count==5


def test_matching_reference_executes_full_confirmed_native_fragment_in_one_cell(tmp_path,monkeypatch):
    env,t=setup(tmp_path/'new',monkeypatch)
    ref,raw=make(tmp_path/'raw',extended=False)
    close=copy.deepcopy(CLOSE);close['reference']=dict(gripper_steps=5)
    lift=copy.deepcopy(LIFT);lift['reference']=dict(settle_steps=0)
    r=submit(t,[close,lift]);assert r.result['forecast_available'],r.result
    deliver(t,r,1);result=execute(t,r.result['plan_id'])
    raw.execute_tool('python',dict(code="robo.set_gripper('right',1)\nrobo.move_to(**"+repr(LIFT['kwargs'])+")"))
    e=result.result['registered_fragment_execution']
    assert len(e['calls'])==2 and not e['pending_calls'],result.result
    assert env.actions==ref.actions and t._cell_index==raw._cell_index==1
    assert e['prediction_suffix_valid']


def test_model_feedback_exposes_temporal_resolution_and_generated_window_range(tmp_path,monkeypatch):
    env,t=setup(tmp_path,monkeypatch)
    calls=[dict(method='set_gripper',kwargs=dict(arm='right',gripper=1 if i%2==0 else -1),id=str(i)) for i in range(8)]
    r=submit(t,calls);assert r.result['forecast_available'],r.result
    assert r.result['required_full_horizon_s']==3.2 and r.result['actual_forecast_s']==3.2
    assert r.result['native_temporal_resolution_s']==.16
    assert r.result['autoregressive_windows']==3
    assert r.result['generated_condition_time_ranges_s']==[[1.28,3.2]]
    assert r.result['valid_frame_timestamps_s'][-1]==3.2 and r.result['cutoff_control']==80
    assert not env.actions


def test_unknown_branch_refused_without_partial_real_execution(tmp_path,monkeypatch):
    env,t=setup(tmp_path,monkeypatch)
    bad=copy.deepcopy(CLOSE);bad['if']='holding'
    r=submit(t,[bad,LIFT]);assert 'error' in r.result and not env.actions
    assert t.calls_used==0
    with pytest.raises(ValueError):normalize_fragment([dict(method='while',kwargs={})])


def test_decision_format_error_names_extra_field_and_can_recover_same_review(tmp_path,monkeypatch):
    env,t=setup(tmp_path,monkeypatch)
    r=submit(t,[CLOSE,LIFT]);deliver(t,r,1)
    args=dict(plan_id=r.result['plan_id'],decision='execute',basis='Image coverage inspected.',accept_evidence_limits=True)
    error=t.execute_tool('execute_plan',dict(args,stage_selection=choice(False)))
    assert 'Remove extra fields: stage_selection' in error.result['error'] and env.step_count==0
    too_long=t.execute_tool('execute_plan',dict(args,basis='x'*401))
    assert 'exceeds400 characters' in too_long.result['error'] and env.step_count==0
    ok=t.execute_tool('execute_plan',args)
    assert 'error' not in ok.result and env.step_count>0 and t._cell_index==1


def test_v10_schema_unchanged_and_v12_b_c_share_prompt_schema(tmp_path,monkeypatch):
    _,old=selected(tmp_path/'old',monkeypatch)
    assert hashlib.sha256(json.dumps(old.get_tools_spec(),sort_keys=True).encode()).hexdigest()=='e06adcde52112347ccff9cdfdf0ad1cdddaccc91ae82bd8c11d97028c59344a6'
    _,b=setup(tmp_path/'B',monkeypatch,False);_,c=setup(tmp_path/'C',monkeypatch)
    assert b.get_tools_spec()==c.get_tools_spec()
    s=next(x for x in c.get_tools_spec() if x['name']=='submit_stage')
    assert s['input_schema']['properties']['action_plan']['maxItems']==12
    prompts=[];nudges=[]
    from pyrualean import openai_runtime
    for condition in ['B','C']:
        stub=SimpleNamespace(ArmToolkit=ArmToolkit,build_prompt=lambda:native_prompt())
        old=install(stub,condition=condition,acwm_config={} if condition=='C' else None,
            out=tmp_path/condition,prompt_variant='integrated',interface_profile='complete_fragment_v12')
        try:prompts.append(stub.build_prompt());nudges.append(openai_runtime.NUDGE_TEXT)
        finally:openai_runtime.NUDGE_TEXT=old[2]
    assert prompts[0]==prompts[1]==build(native_prompt()) and nudges[0]==nudges[1]
    assert 'Only one\nnative deterministic prefix' not in prompts[0]
    assert 'default5.12s' not in prompts[0]
