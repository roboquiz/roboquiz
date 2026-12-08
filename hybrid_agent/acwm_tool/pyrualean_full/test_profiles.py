"""Behavioral checks for the upstream-aligned path, with no model/network/simulator."""
import copy
import json
from .profiles import resolve_profile, runtime_options, episode_prompt, policy_remaining, watchdog_seconds


def test_upstream_profile_matches_adapter_and_legacy_stays_reproducible():
    from .config import PYRUA_LEAN_ROOT
    import yaml
    cfg = yaml.safe_load((PYRUA_LEAN_ROOT/'integrations/xpolicylab/PyRUA_Lean/deploy.yml').read_text())
    p = resolve_profile()
    assert (p['python_cells'],p['wall_seconds'],p['nudges']) == (cfg['max_turns'],cfg['budget_s'],cfg['openai_options']['nudges'])
    assert (p['model'],p['reasoning_effort'],p['images'],p['feedback'],p['primitives']) == ('gpt-6-astra','high','on-demand','pure','no-vla')
    assert p['episode_requests'] is None and p['history']=='full'
    assert p['request_timeout_s']==900 and p['http_timeout_cap_s'] is None
    assert policy_remaining(p,100,650)==5400 and watchdog_seconds(p)>5400+600
    old=resolve_profile('legacy_compact_v2',provider='openai',reasoning_effort='medium')
    assert (old['python_cells'],old['wall_seconds'],old['episode_requests'],old['nudges'])==(40,1800,60,2)
    assert policy_remaining(old,100,650)==1250


def test_native_prompt_matches_upstream_and_does_not_add_blanket_home_instruction():
    from pyrualean.play import build_prompt
    from pyrualean.robots import get_adapter
    class Card:
        max_env_steps=600
        def render(self):return 'Task: insert the key.'
    p=resolve_profile();adapter=get_adapter('robodojo_xpl_rgb');card=Card()
    actual=episode_prompt(card,adapter,p)
    expected=build_prompt('cells',card,budget_s=5400,max_programs=None,images='on-demand',feedback='pure',guides=False,budget_mode='calls',adapter=adapter,primitives='no-vla')
    assert actual==expected
    assert 'return both arms home before calling finish' not in actual
    assert card.render() not in episode_prompt(card,adapter,p,include_card=False)


class Toolkit:
    def __init__(self):
        from types import SimpleNamespace
        self.robo=SimpleNamespace(_reported_success=lambda:False)
        self.turn_budget_exhausted=False;self.finish=None;self.calls=[];self.turns=[]
    def get_tools_spec(self):
        return [dict(name=n,description=n,input_schema=dict(type='object',properties={})) for n in ['python','finish']]
    def execute_tool(self,name,args):
        from pyrualean.arms import ArmResult
        self.calls.append((name,args))
        self.turns.append(dict(tool=name))
        if name=='finish':self.finish=args
        return ArmResult(dict(ok=True,stdout='2\n' if name=='python' else ''))


def response(message):
    return 200,dict(choices=[dict(message=message,finish_reason='tool_calls' if message.get('tool_calls') else 'stop')],usage={})


def call(name,args):
    return dict(role='assistant',content=None,tool_calls=[dict(id='call_'+name,type='function',function=dict(name=name,arguments=json.dumps(args)))])


def test_text_gets_nudge_then_tools_run_but_explicit_success_does_not_get_nudge(tmp_path):
    from pyrualean.openai_runtime import run_openai_agent,NUDGE_TEXT
    toolkit=Toolkit();seen=[]
    replies=[dict(role='assistant',content='A small offset remains.'),call('python',{'code':'print(1+1)'}),call('finish',{'status':'failure','summary':'test'})]
    def post(url,body,timeout):
        seen.append(copy.deepcopy(body))
        return response(replies[len(seen)-1])
    result=run_openai_agent('test',[],toolkit,model='test',base_url='https://example.invalid/v1',api_key=None,max_turns=100,budget_s=5400,out_dir=tmp_path/'chain',transport=post,**runtime_options(resolve_profile()))
    assert len(seen)==3 and seen[1]['messages'][-1]['content']==NUDGE_TEXT
    assert [n for n,_ in toolkit.calls]==['python','finish']
    assert result['options']['nudges']==20
    events=[json.loads(x) for x in (tmp_path/'chain/openai_events.jsonl').read_text().splitlines()]
    assert sum(e['type']=='nudge' for e in events)==1
    toolkit=Toolkit();seen=[]
    def finish_first(url,body,timeout):
        seen.append(body)
        return response(call('finish',{'status':'success','summary':'looks done'}))
    run_openai_agent('test',[],toolkit,model='test',base_url='https://example.invalid/v1',api_key=None,max_turns=100,budget_s=5400,out_dir=tmp_path/'finish',transport=finish_first,**runtime_options(resolve_profile()))
    assert len(seen)==1 and toolkit.finish['status']=='success'


def test_configured_twenty_nudges_reach_twenty_first_reply(tmp_path):
    from pyrualean.openai_runtime import run_openai_agent
    requests=[]
    def post(url,body,timeout):
        requests.append(1);return response(dict(role='assistant',content='An offset remains.'))
    run_openai_agent('test',[],Toolkit(),model='test',base_url='https://example.invalid/v1',api_key=None,max_turns=100,budget_s=5400,out_dir=tmp_path,transport=post,**runtime_options(resolve_profile()))
    events=[json.loads(x) for x in (tmp_path/'openai_events.jsonl').read_text().splitlines()]
    assert len(requests)==21 and sum(e['type']=='nudge' for e in events)==20


def test_full_history_retains_old_views_and_nudges_while_review_still_requires_scores(tmp_path):
    from .history import prepare_full_history
    body=dict(messages=[dict(role='user',content=[dict(type='image_url',image_url={'url':'first'})]),
        *[dict(role='assistant',content=str(i)) for i in range(8)],dict(role='user',content='Continue using python or finish.')],
        tools=[dict(type='function',function={'name':'score_candidates'})],tool_choice='auto')
    original=copy.deepcopy(body)
    (tmp_path/'review_images.json').write_text(json.dumps(dict(active_hashes=['a'])))
    prepared,policy=prepare_full_history(body,tmp_path)
    assert body==original and prepared['messages']==original['messages']
    assert prepared['tool_choice']['function']['name']=='score_candidates'
    assert policy['compacted_messages']==0 and policy['historical_images_omitted']==0


def test_episode_entry_wires_profile_with_historical_freeze_present_without_gpu_or_api(tmp_path,monkeypatch):
    """Exercise the entrypoint, including old protocol loading, rather than only its settings helper."""
    import sys
    from contextlib import contextmanager
    from types import SimpleNamespace
    from . import episode as e,openai_transport as transport
    run=tmp_path/'run';run.mkdir();job=tmp_path/'job';job.mkdir()
    (run/'sample_manifest.json').write_text(json.dumps({'cases':[{'case_key':'dev','split':'development','member':{'task':'push_T'}}]}))
    (run/'preliminary_protocol_frozen_v2.json').write_text(json.dumps({'episode_names':{'none':'historical_identity'}}))
    recorded={}
    monkeypatch.setattr(e,'RUN',run);monkeypatch.setattr(e,'JOB',job)
    monkeypatch.setattr(e,'GPU_UUID','profile-entry-test-'+tmp_path.name)
    monkeypatch.setattr(e,'check_budget',lambda *_:None)
    monkeypatch.setattr(e.fcntl,'flock',lambda *_:None)
    monkeypatch.setattr(e.signal,'signal',lambda *_:None)
    monkeypatch.setattr(e.subprocess,'check_output',lambda argv,**kw:f'{e.GPU_UUID}, 0' if '--query-gpu=uuid,memory.used' in argv else '')
    toolkit=SimpleNamespace(conclude=lambda:None,solved=lambda:False,episode_over=lambda:False)
    @contextmanager
    def simulator(*args,**kwargs):yield toolkit
    monkeypatch.setattr(e,'simulator',simulator)
    monkeypatch.setattr(e,'NativeBackend',lambda _:SimpleNamespace(env_steps=lambda:0,episode_over=lambda:False))
    class Robot:
        def __init__(self,*args,**kw):recorded['robot']=kw
        def _stop_episode(self,*args):pass
    card=SimpleNamespace(images={},max_env_steps=600)
    adapter=SimpleNamespace(robot_cls=Robot,host_module=lambda:SimpleNamespace(dump_card=lambda *_:card))
    monkeypatch.setattr(e,'get_adapter',lambda _:adapter)
    class Arm:
        def __init__(self,*args,**kw):self.turns=[];self.finish=None;recorded['arm']=kw
        def get_tools_spec(self):return []
    monkeypatch.setattr(e,'ArmToolkit',Arm)
    monkeypatch.setattr(e,'episode_prompt',lambda *args,**kw:'Native prompt')
    class Transport:
        requests=0;episode_limit_hit=False
        def __init__(self,*args,**kw):recorded['transport']=kw
        def _post(self,*args,**kw):return {}
        def close(self):pass
    monkeypatch.setattr(transport,'OpenAITransport',Transport)
    def runtime(*args,**kw):recorded['runtime']=kw;return {'status':'completed'}
    monkeypatch.setattr(e,'run_openai_agent',runtime)
    monkeypatch.setattr(sys,'argv',['episode','--name','new_identity','--case-key','dev','--condition','native'])
    try:
        assert e.main()==0
    finally:
        from pathlib import Path
        Path('/tmp/idle-gpu-'+e.GPU_UUID+'.lock').unlink(missing_ok=True)
    assert recorded['robot']['primitives']=='no-vla'
    assert recorded['arm']['max_turns']==100 and recorded['arm']['feedback']=='pure'
    assert recorded['transport']['episode_request_limit'] is None and recorded['transport']['history_policy']=='full'
    assert recorded['runtime']['nudges']==20 and recorded['runtime']['max_turns']==100
    assert recorded['runtime']['budget_s']==5400 and recorded['runtime']['extra_body']['reasoning_effort']=='high'
    saved=json.loads((run/'episodes/new_identity/episode_result.json').read_text())
    assert saved['shared_policy']['schema']=='upstream_native_online_v1'
    assert saved['episode_profile']['name']=='upstream_robodojo_v1'
