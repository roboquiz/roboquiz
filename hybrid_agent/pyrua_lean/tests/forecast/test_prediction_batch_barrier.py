"""Scripted offline routing fixtures, not natural agent calls or task gains."""
import copy
import json
import pytest

from pyrualean.openai_runtime import run_openai_agent
from .test_native_optional import make, MOVE


def call(name, arguments, identifier):
    return dict(id=identifier,type='function',function=dict(name=name,arguments=json.dumps(arguments)))


@pytest.mark.parametrize('prediction_first',[True,False])
def test_mixed_batch_never_executes_action_before_next_visual_request(tmp_path,monkeypatch,prediction_first):
    from pyrualean_forecast import tool as module
    monkeypatch.setattr(module,'export_video',lambda path,*a,**k:path.write_bytes(b'OFFLINE_FIXTURE'))
    env,toolkit=make(tmp_path,extended=True,enabled=True)
    requests=[]
    action=call('python',dict(code="robo.move_to([.22,-.15,.95],arm='right',pitch=90,gripper=-1)"),'action')
    predict=call('predict_video',dict(action_plan=[MOVE,dict(method='hold_last_target',kwargs=dict(until_s=3.))],horizon_s=3.,reason='offline fixture'),'forecast')
    finish=call('finish',dict(status='failure',summary='offline fixture'),'finish')
    def transport(url,body,timeout):
        requests.append(copy.deepcopy(body))
        if len(requests)==1:
            calls=[predict,action,finish] if prediction_first else [action,finish,predict]
        elif len(requests)==2:
            assert env.step_count==0 and toolkit.finish is None
            images=[x['image_url']['url'] for m in body['messages'] if isinstance(m.get('content'),list)
                    for x in m['content'] if x.get('type')=='image_url']
            assert len(images)==3 and all(x.startswith('data:image/png;base64,') for x in images)
            errors=[m['content'] for m in body['messages'] if m.get('role')=='tool']
            assert sum('prediction_observation_barrier' in x for x in errors)==2
            calls=[action]
        else:
            assert env.step_count>0
            calls=[finish]
        return 200,dict(model='OFFLINE_FIXTURE',choices=[dict(finish_reason='tool_calls',message=dict(content=None,tool_calls=calls))])
    run_openai_agent('fixture',[],toolkit,model='fixture',base_url='http://fixture',api_key=None,
                     max_turns=100,budget_s=60,out_dir=tmp_path/'runtime',nudges=20,transport=transport)
    assert len(requests)==3 and toolkit.calls_used==1 and env.step_count>0
    events=[json.loads(x) for x in (tmp_path/'runtime/openai_events.jsonl').read_text().splitlines()]
    assert sum(x.get('kind')=='prediction_batch_barrier' or x.get('type')=='prediction_batch_barrier' for x in events)==2


def test_baseline_native_action_and_finish_batch_is_unchanged(tmp_path):
    env,toolkit=make(tmp_path,extended=True,enabled=False)
    requests=[]
    def transport(url,body,timeout):
        requests.append(body)
        return 200,dict(choices=[dict(finish_reason='tool_calls',message=dict(content=None,tool_calls=[
            call('python',dict(code="robo.move_to([.22,-.15,.95],arm='right',pitch=90,gripper=-1)"),'move'),
            call('finish',dict(status='failure',summary='offline fixture'),'finish')]))])
    run_openai_agent('fixture',[],toolkit,model='fixture',base_url='http://fixture',api_key=None,
                     max_turns=100,budget_s=60,out_dir=tmp_path/'runtime',nudges=20,transport=transport)
    assert len(requests)==1 and env.step_count>0 and toolkit.finish is not None
