"""Native outcome parity and v13 continuation; fake environments are not SR evidence."""
import copy
import json
from types import SimpleNamespace

import pytest

from pyrualean.arms import ArmToolkit
from pyrualean_forecast.continuation import ContinuationToolkit, split_rules
from pyrualean_forecast.continuation_prompt import build
from pyrualean_forecast.tool import install
from .test_adaptive_duration import StrideFourClient
from .test_fragment import CLOSE, LIFT, OPEN
from .test_native_optional import make
from .test_prompt_integration import native_prompt
from .test_stage_gate import choice, deliver, execute


def setup(tmp_path, monkeypatch, enabled=True):
    from pyrualean_forecast import tool as module
    monkeypatch.setattr(module,'export_video',lambda path,*a,**k:path.write_bytes(b'OFFLINE_FIXTURE'))
    env,raw=make(tmp_path,extended=False)
    t=ContinuationToolkit(raw.robo,arm='cells',workspace=tmp_path/'v13',max_turns=100,
        images='on-demand',feedback='pure',prediction_enabled=enabled,acwm_config={},client_factory=StrideFourClient)
    return env,t


def submit(t,calls,predict=True):
    return t.execute_tool('submit_stage',dict(action_plan=calls,stage_selection=choice(predict)))


def confirm(t,r,index=1):
    assert 'error' not in r.result,r.result
    deliver(t,r,index)
    return execute(t,r.result['plan_id'])


@pytest.mark.parametrize('enabled',[False,True])
def test_early_close_continues_full_fragment_exactly_like_native_with_no_tail(tmp_path,monkeypatch,enabled):
    env,t=setup(tmp_path/'new',monkeypatch,enabled)
    ref,raw=make(tmp_path/'raw',extended=False)
    plan=[CLOSE,LIFT,dict(id='tail',method='hold_last_target',kwargs=dict(until_s=4.))]
    r=submit(t,plan);assert env.step_count==0
    assert 'later model request' in execute(t,r.result['plan_id']).result['error']
    result=confirm(t,r);e=result.result['registered_fragment_execution']
    raw.execute_tool('python',dict(code="robo.set_gripper('right',1)\nrobo.move_to(**"+repr(LIFT['kwargs'])+")"))
    assert e['disposition']=='completed' and len(e['calls'])==2 and not e['pending_calls'],result.result
    assert env.actions==ref.actions and t._cell_index==raw._cell_index==1
    assert e['calls'][0]['actual_control_steps']==5 and not e['calls'][0]['native_feedback']['holding']
    assert not e['strict_reference_match'] and not e['prediction_suffix_valid']
    assert not e['forecast_only_holds_executed'] and env.step_count<100 and t.active_prediction is None
    assert 'native_fragment_continuation_v13'==e['version']


def test_real_start_drift_recompiles_different_hash_but_continues(tmp_path,monkeypatch):
    env,t=setup(tmp_path,monkeypatch)
    original=t.robo.set_gripper
    def drift(*args,**kw):
        result=original(*args,**kw)
        env.q['right'][0]+=.001
        return result
    monkeypatch.setattr(t.robo,'set_gripper',drift)
    close=dict(copy.deepcopy(CLOSE),reference=dict(gripper_steps=5))
    result=confirm(t,submit(t,[close,LIFT]));e=result.result['registered_fragment_execution']
    assert e['calls'][0]['commands_and_timing_match_reference']
    assert not e['calls'][0]['remaining_reference_commands_unchanged']
    assert e['calls'][0]['continuation_reason']=='confirmed_native_sequence_continues'
    assert len(e['calls'])==2 and e['disposition']=='completed',e
    assert not e['prediction_suffix_valid']


@pytest.mark.parametrize('enabled',[False,True])
def test_explicit_checkpoint_pauses_then_new_real_registration_can_continue(tmp_path,monkeypatch,enabled):
    env,t=setup(tmp_path,monkeypatch,enabled)
    close=dict(copy.deepcopy(CLOSE),review_after=True)
    first=submit(t,[close,LIFT]);e=confirm(t,first).result['registered_fragment_execution']
    assert e['stop_reason']=='declared_intermediate_review' and len(e['calls'])==1 and len(e['pending_calls'])==1
    assert env.step_count==5 and t._cell_index==1
    assert 'error' in execute(t,first.result['plan_id']).result
    fresh=submit(t,[LIFT],predict=False)
    assert fresh.result['plan_id']!=first.result['plan_id'] and not fresh.result['forecast_available']
    result=confirm(t,fresh,2);e=result.result['registered_fragment_execution']
    assert e['disposition']=='completed' and len(e['calls'])==1 and t._cell_index==2
    assert env.step_count>5


@pytest.mark.parametrize('enabled',[False,True])
def test_holding_is_checked_only_when_explicitly_required(tmp_path,monkeypatch,enabled):
    env,t=setup(tmp_path,monkeypatch,enabled)
    lift=dict(copy.deepcopy(LIFT),requires=[dict(instruction_id='close',field='holding',equals=True)])
    e=confirm(t,submit(t,[CLOSE,lift])).result['registered_fragment_execution']
    assert e['stop_reason']=='declared_precondition_unmet' and len(e['calls'])==1
    assert env.step_count==5 and e['pending_calls'][0]['id']=='lift'
    assert e['stop_detail'][0]['observed'] is False


@pytest.mark.parametrize('enabled',[False,True])
def test_native_unreachable_failure_stops_following_release_without_controls(tmp_path,monkeypatch,enabled):
    env,t=setup(tmp_path,monkeypatch,enabled)
    bad=copy.deepcopy(LIFT);bad['kwargs']['xyz']=[100.,100.,100.]
    r=submit(t,[CLOSE,bad,OPEN]);result=confirm(t,r);e=result.result['registered_fragment_execution']
    assert e['stop_reason']=='native_ik_error',e
    assert env.step_count==5 and len(e['calls'])==2 and len(e['pending_calls'])==1
    assert e['calls'][1]['actual_control_steps']==0 and e['pending_calls'][0]['id']=='release'


def test_native_blocked_feedback_stops_even_with_unchanged_high_level_plan(tmp_path,monkeypatch):
    env,t=setup(tmp_path,monkeypatch,False);env.slow=True
    e=confirm(t,submit(t,[LIFT,OPEN])).result['registered_fragment_execution']
    assert e['disposition']=='paused' and e['stop_reason'] in ('native_blocked','native_move_not_reached')
    assert len(e['calls'])==1 and e['pending_calls'][0]['id']=='release'


def test_native_exception_kept_and_no_successor_call(tmp_path,monkeypatch):
    env,t=setup(tmp_path,monkeypatch)
    def fail(**kw):raise RuntimeError('NATIVE_FIXTURE_FAILURE')
    monkeypatch.setattr(t.robo,'move_to',fail)
    r=confirm(t,submit(t,[CLOSE,LIFT,OPEN]));e=r.result['registered_fragment_execution']
    assert 'NATIVE_FIXTURE_FAILURE' in r.result['exception']
    assert e['stop_reason']=='native_exception' and env.step_count==5 and len(e['calls'])==2


def test_native_episode_end_prevents_next_action(tmp_path,monkeypatch):
    env,t=setup(tmp_path,monkeypatch)
    original=t.robo.set_gripper
    def end(*a,**kw):
        out=original(*a,**kw);t.robo._truncated=True;return out
    monkeypatch.setattr(t.robo,'set_gripper',end)
    r=confirm(t,submit(t,[CLOSE,LIFT]));e=r.result['registered_fragment_execution']
    assert e['stop_reason']=='native_episode_end' and r.result['episode_finished']=='truncated'
    assert env.step_count==5 and len(e['calls'])==1


def test_changed_confirmed_parameters_stop_before_remaining_call(tmp_path,monkeypatch):
    env,t=setup(tmp_path,monkeypatch)
    r=submit(t,[CLOSE,LIFT]);record=t._registered_plans[r.result['plan_id']]
    original=t.robo.set_gripper
    def change(*a,**kw):
        out=original(*a,**kw)
        record['bound_content']['executable_native_calls'][1]['kwargs']['xyz'][0]+=.01
        return out
    monkeypatch.setattr(t.robo,'set_gripper',change)
    e=confirm(t,r).result['registered_fragment_execution']
    assert e['stop_reason']=='confirmed_plan_content_changed' and env.step_count==5 and len(e['calls'])==1


def test_reference_recompile_failure_alone_does_not_replace_native_execution(tmp_path,monkeypatch):
    env,t=setup(tmp_path,monkeypatch)
    r=submit(t,[CLOSE,LIFT])
    from pyrualean_forecast import continuation
    def fail(*a,**kw):raise ValueError('FORECAST_REFERENCE_FIXTURE_ONLY')
    monkeypatch.setattr(continuation,'compile_fragment',fail)
    e=confirm(t,r).result['registered_fragment_execution']
    assert e['disposition']=='completed' and len(e['calls'])==2
    assert not e['prediction_suffix_valid'] and e['calls'][0]['remaining_reference_recompile_error']=='FORECAST_REFERENCE_FIXTURE_ONLY'


def test_v13_b_c_share_rules_schema_prompt_and_v12_unchanged(tmp_path,monkeypatch):
    _,b=setup(tmp_path/'B',monkeypatch,False);_,c=setup(tmp_path/'C',monkeypatch,True)
    assert b.get_tools_spec()==c.get_tools_spec()
    prompts=[]
    from pyrualean import openai_runtime
    for condition in ['B','C']:
        stub=SimpleNamespace(ArmToolkit=ArmToolkit,build_prompt=lambda:native_prompt())
        old=install(stub,condition=condition,acwm_config={} if condition=='C' else None,
            out=tmp_path/condition,prompt_variant='integrated',interface_profile='native_continuation_v13')
        try:prompts.append(stub.build_prompt())
        finally:openai_runtime.NUDGE_TEXT=old[2]
    assert prompts[0]==prompts[1]==build(native_prompt())
    assert 'NOT your confirmed' in prompts[0] and 'Changed timing or remaining controls stop' not in prompts[0]
    from pyrualean_forecast.fragment import NOTE
    assert 'execution returns fresh feedback before that suffix' in NOTE


@pytest.mark.parametrize('bad',[
    dict(review_after='yes'),
    dict(requires=[dict(instruction_id='future',field='holding',equals=True)]),
    dict(requires=[dict(instruction_id='close',field='new_scene_rule',equals=True)]),
])
def test_undeclared_future_or_invalid_rules_refused_before_execution(bad):
    with pytest.raises(ValueError):split_rules([CLOSE,dict(copy.deepcopy(LIFT),**bad)])
