"""Offline interface proof, not natural tool adoption or ACWM effectiveness."""
import base64
import copy
import json

import pytest

from pyrualean.openai_runtime import run_openai_agent
from pyrualean_forecast.registered_plan import RegisteredPlanToolkit
from .test_native_optional import FixtureClient, MOVE, make
from .test_prediction_batch_barrier import call


def registered(tmp, enabled=True):
    env, raw = make(tmp, extended=False)
    tool = RegisteredPlanToolkit(raw.robo, arm='cells', workspace=tmp/'registered_ws',
        max_turns=100, images='on-demand', feedback='pure', prediction_enabled=enabled,
        acwm_config={}, client_factory=FixtureClient)
    return env, tool


def register(tool, plan=None):
    result = tool.execute_tool('register_plan', dict(action_plan=plan or [MOVE]))
    assert 'error' not in result.result, result.result
    return result.result['plan_id']


def test_resolves_defaults_and_executes_native_without_hypothetical_hold(tmp_path):
    env, tool = registered(tmp_path/'v8')
    old, native = make(tmp_path/'native', extended=False)
    move = dict(method='move_to', kwargs=dict(xyz=[.2,-.15,.95],pitch=90))
    pid = register(tool, [move, dict(method='hold_last_target',kwargs=dict(until_s=7.68))])
    bound = tool._registered_plans[pid]['bound_content']
    assert set(bound['executable_native_call']['kwargs']) == {'xyz','arm','path','gripper','pitch','yaw','roll'}
    assert env.step_count == 0 and tool.calls_used == 0
    result = tool.execute_tool('execute_plan', dict(plan_id=pid))
    native.execute_tool('python', dict(code='robo.move_to([.2,-.15,.95],pitch=90)'))
    assert env.actions == old.actions and tool._cell_index == native._cell_index == 1
    assert not result.result['registered_plan_execution']['forecast_only_holds_executed']
    assert 'Consumed' in tool.execute_tool('execute_plan', dict(plan_id=pid)).result['error']


def test_stale_and_mutated_registrations_refused_and_direct_python_still_works(tmp_path):
    env, tool = registered(tmp_path)
    pid = register(tool)
    tool.execute_tool('python', dict(code="robo.set_gripper('right',1)"))
    count = env.step_count
    assert 'Stale' in tool.execute_tool('execute_plan', dict(plan_id=pid)).result['error']
    assert env.step_count == count
    pid = register(tool)
    tool._registered_plans[pid]['bound_content']['action_plan'][0]['kwargs']['xyz'][0] += .01
    assert 'changed' in tool.execute_tool('execute_plan', dict(plan_id=pid)).result['error']
    assert env.step_count == count


def test_unknown_feedback_program_is_refused_before_actions(tmp_path):
    env, tool = registered(tmp_path)
    result = tool.execute_tool('register_plan', dict(action_plan=[MOVE,dict(method='set_gripper',kwargs=dict(arm='right',gripper=1))]))
    assert 'future-feedback' in result.result['error'] and env.step_count==0
    assert tool.calls_used==0


def test_baseline_registry_has_no_prediction_tools(tmp_path):
    env, tool = registered(tmp_path, enabled=False)
    assert {x['name'] for x in tool.get_tools_spec()} == {'python','finish','register_plan','execute_plan'}
    pid = register(tool)
    assert 'unavailable' in tool.execute_tool('predict_plan',dict(plan_id=pid)).result['error']
    assert env.step_count==0


@pytest.mark.parametrize('predict_first', [True, False])
def test_actual_prediction_pixels_required_before_explicit_execution(tmp_path,monkeypatch,predict_first):
    from pyrualean_forecast import tool as module
    monkeypatch.setattr(module,'export_video',lambda path,*a,**k:path.write_bytes(b'OFFLINE_FIXTURE'))
    env, tool = registered(tmp_path)
    pid = register(tool, [MOVE,dict(method='hold_last_target',kwargs=dict(until_s=5.12))])
    predict = call('predict_plan',dict(plan_id=pid,reason='offline delivery proof'),'predict')
    execute = call('execute_plan',dict(plan_id=pid),'execute')
    finish = call('finish',dict(status='failure',summary='fixture'),'finish')
    requests=[]
    def transport(url, body, timeout):
        requests.append(copy.deepcopy(body))
        if len(requests)==1:
            calls=[predict,execute] if predict_first else [execute,predict]
        elif len(requests)==2:
            assert env.step_count==0 and tool._cell_index==0
            record=tool._registered_plans[pid]
            assert record['visual_receipt'] is None  # Not acknowledged until successful response.
            hashes=record['forecast']['image_hashes']
            import hashlib
            actual={hashlib.sha256(base64.b64decode(x['image_url']['url'].split(',',1)[1])).hexdigest()
                    for m in body['messages'] if isinstance(m.get('content'),list)
                    for x in m['content'] if x.get('type')=='image_url'}
            assert len(hashes)==3 and set(hashes)<=actual
            assert 'not delivered' in tool.execute_tool('execute_plan',dict(plan_id=pid)).result['error']
            calls=[execute]
        else:
            assert env.step_count>0 and tool._cell_index==1
            calls=[finish]
        return 200,dict(model='OFFLINE_FIXTURE',choices=[dict(finish_reason='tool_calls',message=dict(content=None,tool_calls=calls))])
    run_openai_agent('fixture', [], tool, model='fixture',base_url='http://fixture',api_key=None,
        max_turns=100,budget_s=60,out_dir=tmp_path/'runtime',nudges=20,transport=transport)
    assert len(requests)==3 and tool.calls_used==1
    receipt=tool._registered_plans[pid]['visual_receipt']
    assert receipt['request_index']==2 and receipt['model_request_accepted']
    events=[json.loads(x) for x in (tmp_path/'runtime/openai_events.jsonl').read_text().splitlines()]
    assert any(x['type']=='prediction_batch_barrier' and x['tool']=='execute_plan' for x in events)


def test_gripper_native_feedback_and_python_budget_are_preserved(tmp_path):
    env, tool=registered(tmp_path/'v8')
    reference, native=make(tmp_path/'native',extended=False)
    env.block=reference.block=.4
    pid=register(tool,[dict(method='set_gripper',kwargs=dict(arm='right',gripper=1))])
    tool.execute_tool('execute_plan',dict(plan_id=pid))
    native.execute_tool('python',dict(code="robo.set_gripper('right',1)"))
    assert env.actions==reference.actions and env.g==reference.g
    assert tool._cell_index==1
    pid=register(tool)
    tool.max_turns=1
    count=env.step_count
    result=tool.execute_tool('execute_plan',dict(plan_id=pid))
    assert tool.turn_budget_exhausted and env.step_count==count
    assert 'call budget exhausted' in result.result['error']


def test_extension_requires_its_new_panels_to_be_delivered(tmp_path,monkeypatch):
    from pyrualean_forecast import tool as module
    monkeypatch.setattr(module,'export_video',lambda path,*a,**k:path.write_bytes(b'OFFLINE_FIXTURE'))
    env, tool=registered(tmp_path)
    pid=register(tool,[MOVE,dict(method='hold_last_target',kwargs=dict(until_s=7.68))])
    def deliver(result,index):
        parts=[dict(type='image_url',image_url=dict(url='data:image/png;base64,'+base64.b64encode(png).decode()))
               for png in result.images]
        tool.acknowledge_visual_request(dict(messages=[dict(role='user',content=parts)]),index)
    first=tool.execute_tool('predict_plan',dict(plan_id=pid))
    deliver(first,1)
    extended=tool.execute_tool('extend_prediction',dict(prediction_id=first.result['prediction_id']))
    assert extended.images and tool._registered_plans[pid]['visual_receipt'] is None
    assert 'not delivered' in tool.execute_tool('execute_plan',dict(plan_id=pid)).result['error']
    assert env.step_count==0
    deliver(extended,2)
    assert 'error' not in tool.execute_tool('execute_plan',dict(plan_id=pid)).result
    assert env.step_count>0
