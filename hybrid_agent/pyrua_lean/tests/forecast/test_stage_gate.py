"""v10 interface fixtures, never natural adoption, prediction quality or SR."""
import base64
import copy
import json
from types import SimpleNamespace

import pytest

from pyrualean.arms import ArmToolkit
from pyrualean.openai_runtime import run_openai_agent
from pyrualean_forecast.stage_gate import SelectedStageToolkit, normalize_selection
from pyrualean_forecast.stage_prompt import build
from pyrualean_forecast.tool import install
from .test_adaptive_duration import StrideFourClient
from .test_native_optional import make, MOVE
from .test_prediction_batch_barrier import call
from .test_prompt_integration import native_prompt


def choice(wants=False, **kw):
    return dict(key_physical_node=True,prediction_applicable=True,request_prediction=wants,
        effect_kind='grasp_follow',observable_check='Does the held object follow without slipping?',
        selection_basis='Check uncertain physical consequence before choosing this action.',
        execute_until='Return from the current native method and inspect real feedback.',
        stop_before='',**kw)


def selected(tmp_path,monkeypatch,enabled=True):
    from pyrualean_forecast import tool as module
    monkeypatch.setattr(module,'export_video',lambda path,*a,**k:path.write_bytes(b'OFFLINE_FIXTURE'))
    env,raw=make(tmp_path,extended=False)
    tool=SelectedStageToolkit(raw.robo,arm='cells',workspace=tmp_path/'v10_ws',max_turns=100,
        images='on-demand',feedback='pure',prediction_enabled=enabled,acwm_config={},client_factory=StrideFourClient)
    return env,tool


def submit(tool,wants=True,plan=None):
    return tool.execute_tool('submit_stage',dict(action_plan=plan or [MOVE,
        dict(method='hold_last_target',kwargs=dict(until_s=1.))],stage_selection=choice(wants)))


def deliver(tool,result,index=1):
    body=dict(messages=[dict(role='user',content=[dict(type='image_url',image_url=dict(
        url='data:image/png;base64,'+base64.b64encode(png).decode())) for png in result.images])])
    tool.acknowledge_visual_request(body,index)


def execute(tool,pid):
    return tool.execute_tool('execute_plan',dict(plan_id=pid,decision='execute',
        basis='Evidence reviewed; retain the grounded action within returned limitations.',accept_evidence_limits=True))


def test_required_choice_and_boundaries_refuse_all_code_but_count_native_attempts(tmp_path,monkeypatch):
    env,t=selected(tmp_path,monkeypatch)
    code="robo.set_gripper('right',1) # stage_selection: request_prediction=false"
    missing=t.execute_tool('python',dict(code=code))
    bad=choice();bad.pop('execute_until')
    malformed=t.execute_tool('python',dict(code=code,stage_selection=bad))
    selected_true=t.execute_tool('python',dict(code=code,stage_selection=choice(True)))
    assert all(r.result['declaration_refused'] and r.result['not_executed'] for r in (missing,malformed,selected_true))
    assert env.step_count==0 and len(env.actions)==0 and t._cell_index==3 and len(t.turns)==3
    assert all(x['env_steps']==0 for x in t.turns)
    t.max_turns=3
    exhausted=t.execute_tool('python',dict(code=code))
    assert t.turn_budget_exhausted and 'call budget exhausted' in exhausted.result['error']
    assert t._cell_index==3 and env.step_count==0


def test_explicit_false_safe_prefix_is_native_and_pending_lift_is_not_compiled_or_queued(tmp_path,monkeypatch):
    env,t=selected(tmp_path/'v10',monkeypatch)
    reference,native=make(tmp_path/'native',extended=False)
    code="robo.set_gripper('right',1)"
    s=choice();s.update(execute_until='Return real closing feedback.',stop_before='Lift the object after fresh feedback.')
    before=StrideFourClient.calls
    result=t.execute_tool('python',dict(code=code,stage_selection=s))
    native_result=native.execute_tool('python',dict(code=code))
    assert env.actions==reference.actions and t._cell_index==native._cell_index==1
    assert t.calls_used==0 and StrideFourClient.calls==before
    assert {k:v for k,v in result.result.items() if k!='elapsed_s'}=={k:v for k,v in native_result.result.items() if k!='elapsed_s'}
    count=env.step_count
    future=submit(t)
    assert 'error' not in future.result and env.step_count==count
    assert future.result['execution_boundary']['pending_action_not_compiled_or_queued']
    events=[json.loads(x) for x in t.events.read_text().splitlines()]
    bypass=next(e for e in events if e['type']=='direct_native_path_completed')
    assert not bypass['registered_gate_covered'] and not bypass['unannotated']


@pytest.mark.parametrize('enabled',[True,False])
def test_same_tools_and_later_review_requirement_in_real_only_and_forecast(tmp_path,monkeypatch,enabled):
    env,t=selected(tmp_path,monkeypatch,enabled)
    count=StrideFourClient.calls
    r=submit(t);assert 'error' not in r.result,r.result
    pid=r.result['plan_id']
    assert env.step_count==0 and t._cell_index==0 and len(r.images)==(6 if enabled else 3)
    assert r.result['forecast_available']==enabled
    assert StrideFourClient.calls-count==(1 if enabled else 0)
    assert 'later model request' in execute(t,pid).result['error']
    deliver(t,r,0) # Same request is not a later decision.
    assert 'later model request' in execute(t,pid).result['error']
    deliver(t,r,1)
    result=execute(t,pid);assert 'error' not in result.result,result.result
    assert env.step_count>0 and t._cell_index==1
    assert not result.result['registered_plan_execution']['forecast_only_holds_executed']
    assert 'retired' in execute(t,pid).result['error']


def test_schema_prompt_and_nudge_are_identical_between_conditions(tmp_path,monkeypatch):
    _,b=selected(tmp_path/'B',monkeypatch,False);_,c=selected(tmp_path/'C',monkeypatch,True)
    assert b.get_tools_spec()==c.get_tools_spec()
    assert {x['name'] for x in b.get_tools_spec()}=={'python','finish','submit_stage','execute_plan'}
    py=next(x for x in b.get_tools_spec() if x['name']=='python')
    assert 'stage_selection' in py['input_schema']['required']
    for name in ['execute_until','stop_before']:assert name in py['input_schema']['properties']['stage_selection']['required']
    native=native_prompt();shown=[];nudges=[]
    from pyrualean import openai_runtime
    for condition in ['B','C']:
        stub=SimpleNamespace(ArmToolkit=ArmToolkit,build_prompt=lambda:native)
        old=install(stub,condition=condition,acwm_config={} if condition=='C' else None,
            out=tmp_path/condition,prompt_variant='integrated',interface_profile='selected_stage_v10')
        try:shown.append(stub.build_prompt());nudges.append(openai_runtime.NUDGE_TEXT)
        finally:openai_runtime.NUDGE_TEXT=old[2]
    assert shown[0]==shown[1]==build(native) and nudges[0]==nudges[1]
    assert 'Missing declarations still execute' not in shown[0]


def test_logic_not_forced_into_physical_prediction_and_no_forecast_choice_is_legal(tmp_path,monkeypatch):
    s=choice(False);s.update(effect_kind='computation',key_physical_node=False,prediction_applicable=False,
        observable_check='',selection_basis='Only compute a geometric distance.',execute_until='Finish this computation.')
    assert normalize_selection(s)==s
    env,t=selected(tmp_path,monkeypatch)
    r=t.execute_tool('python',dict(code='print(7+5)',stage_selection=s))
    assert r.result['stdout'].strip()=='12' and env.step_count==0 and t.calls_used==0
    s['request_prediction']=True
    with pytest.raises(ValueError,match='applicable physical'):normalize_selection(s)


def test_failed_anchor_only_prediction_never_passes_selected_gate_and_can_be_revised(tmp_path,monkeypatch):
    env,t=selected(tmp_path,monkeypatch)
    r=submit(t,plan=[dict(method='set_gripper',kwargs=dict(arm='right',gripper=1))])
    assert r.result['review_type']=='forecast_failed' and not r.result['forecast_available']
    assert r.result['valid_future_frame_count']==0 and t.windows_used==0
    assert len(r.images)==3 and env.step_count==0
    deliver(t,r);pid=r.result['plan_id']
    assert 'failed' in execute(t,pid).result['error']
    new=submit(t,wants=False);deliver(t,new,2)
    assert 'current stage' in execute(t,pid).result['error']
    assert 'error' not in execute(t,new.result['plan_id']).result
    assert env.step_count>0


def test_changed_stale_and_retired_plans_cannot_reuse_old_review(tmp_path,monkeypatch):
    env,t=selected(tmp_path,monkeypatch)
    r=submit(t);deliver(t,r);pid=r.result['plan_id']
    changed=copy.deepcopy(MOVE);changed['kwargs']['xyz'][0]+=.01
    new=submit(t,plan=[changed,dict(method='hold_last_target',kwargs=dict(until_s=1.))])
    assert 'current stage' in execute(t,pid).result['error']
    assert 'later model request' in execute(t,new.result['plan_id']).result['error']
    deliver(t,new,2);count=env.step_count
    t._registered_plans[new.result['plan_id']]['bound_content']['stage_selection']['stop_before']='mutated'
    assert 'changed' in execute(t,new.result['plan_id']).result['error'] and env.step_count==count
    third=submit(t);deliver(t,third,3);env.step_count+=1
    assert 'Stale' in execute(t,third.result['plan_id']).result['error']


@pytest.mark.parametrize('enabled',[True,False])
@pytest.mark.parametrize('review_first',[True,False])
def test_real_and_forecast_review_batch_barrier_actual_png_receipt_and_native_followup(tmp_path,monkeypatch,enabled,review_first):
    env,t=selected(tmp_path,monkeypatch,enabled)
    requests=[]
    stage=call('submit_stage',dict(action_plan=[MOVE,dict(method='hold_last_target',kwargs=dict(until_s=1.))],
        stage_selection=choice(True)),'stage')
    action=call('python',dict(code="robo.set_gripper('right',1)",stage_selection=choice(False)),'unsafe')
    finish=call('finish',dict(status='failure',summary='OFFLINE_FIXTURE'),'finish')
    def transport(url,body,timeout):
        requests.append(copy.deepcopy(body))
        if len(requests)==1:
            calls=[stage,action,finish] if review_first else [action,finish,stage]
        elif len(requests)==2:
            assert env.step_count==0 and t._cell_index==0 and t.finish is None
            record=t._registered_plans[t._current_stage_id]
            assert record['review']['delivery_receipt'] is None
            assert 'later model request' in execute(t,t._current_stage_id).result['error']
            import hashlib
            images={hashlib.sha256(base64.b64decode(x['image_url']['url'].split(',',1)[1])).hexdigest()
                for m in body['messages'] if isinstance(m.get('content'),list)
                for x in m['content'] if x.get('type')=='image_url'}
            assert set(record['review']['required_image_hashes'])<=images
            calls=[call('execute_plan',dict(plan_id=t._current_stage_id,decision='execute',basis='Retain after review.',accept_evidence_limits=True),'go')]
        else:
            assert env.step_count>0 and t._cell_index==1
            calls=[finish]
        return 200,dict(model='OFFLINE_FIXTURE',choices=[dict(finish_reason='tool_calls',message=dict(content=None,tool_calls=calls))])
    run_openai_agent('fixture',[],t,model='fixture',base_url='http://fixture',api_key=None,
        max_turns=100,budget_s=60,out_dir=tmp_path/'runtime',nudges=20,transport=transport)
    assert len(requests)==3 and t._cell_index==1
    events=[json.loads(x) for x in (tmp_path/'runtime/openai_events.jsonl').read_text().splitlines()]
    assert sum(x.get('type')=='prediction_batch_barrier' for x in events)==2
    assert t.calls_used==(1 if enabled else 0)


def test_invalid_stage_tools_have_finite_attempt_allowance(tmp_path,monkeypatch):
    env,t=selected(tmp_path,monkeypatch);t.max_stage_tool_attempts=2
    for _ in range(3):r=t.execute_tool('submit_stage',{})
    assert 'allowance exhausted' in r.result['error'] and env.step_count==0 and t._stage_tool_attempts==3
