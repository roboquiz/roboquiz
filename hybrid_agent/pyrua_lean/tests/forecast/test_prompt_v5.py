import copy
import json
from types import SimpleNamespace

from pyrualean.arms import ArmToolkit
from pyrualean import openai_runtime
from pyrualean.openai_runtime import run_openai_agent
from pyrualean_forecast.tool import install,C_NUDGE_TEXT,PREDICTION_NOTE,tool_spec,PredictionLimits
from .test_native_optional import make


def test_C_nudge_lists_available_optional_tools_B_nudge_and_native_budget_unchanged(tmp_path):
    original=openai_runtime.NUDGE_TEXT
    play=SimpleNamespace(ArmToolkit=ArmToolkit,build_prompt=lambda *a,**k:'ORIGINAL_NATIVE_PROMPT')
    saved=install(play,condition='B',acwm_config=None,out=tmp_path/'B')
    assert openai_runtime.NUDGE_TEXT==original
    play.ArmToolkit,play.build_prompt=saved[:2]
    env,toolkit=make(tmp_path/'C',extended=True,enabled=True)
    saved=install(play,condition='C',acwm_config={},out=tmp_path/'C_install')
    requests=[]
    def transport(url,body,timeout):
        requests.append(copy.deepcopy(body))
        if len(requests)==1:
            return 200,dict(choices=[dict(message=dict(content='Need more calculation'),finish_reason='stop')])
        return 200,dict(choices=[dict(message=dict(content='',tool_calls=[dict(id='finish',type='function',
            function=dict(name='finish',arguments=json.dumps(dict(status='failure',summary='engineering fixture'))))]),finish_reason='tool_calls')])
    try:
        assert openai_runtime.NUDGE_TEXT==C_NUDGE_TEXT
        assert play.build_prompt().startswith(PREDICTION_NOTE.strip())
        assert play.build_prompt().endswith('ORIGINAL_NATIVE_PROMPT')
        run_openai_agent('fixture',[],toolkit,model='fixture',base_url='http://fixture',api_key=None,
            max_turns=100,budget_s=30,out_dir=tmp_path/'runtime',nudges=20,transport=transport)
        nudge=requests[1]['messages'][-1]['content']
        assert all(x in nudge for x in ('python','predict_video','extend_prediction','finish'))
        assert 'not required' in nudge
        assert len(requests)==2 and not env.actions
        assert requests[0]['tool_choice']=='auto'
    finally:
        play.ArmToolkit,play.build_prompt=saved[:2];openai_runtime.NUDGE_TEXT=saved[2]
    assert openai_runtime.NUDGE_TEXT==original


def test_schema_explains_kwargs_without_changing_execution_contract():
    schema=tool_spec(PredictionLimits())
    item=schema['input_schema']['properties']['action_plan']['items']
    assert item['properties']['method']['enum']==['move_to','set_gripper','hold_current_pose','hold_current_targets','hold_last_target']
    desc=item['properties']['kwargs']['description']
    assert all(word in desc for word in ('duration_s','until_s','metres','degrees','absolute seconds','verified last'))
    assert schema['input_schema']['required']==['action_plan']
    assert '0.04' not in PREDICTION_NOTE
    assert 'Format examples, not task solutions or results' in schema['description']
