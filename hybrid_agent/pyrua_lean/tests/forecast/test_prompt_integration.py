"""Prompt intervention preserves executable/physical contracts and the B boundary."""
import re
from types import SimpleNamespace

from pyrualean import play
from pyrualean.arms import ArmToolkit
from pyrualean.prompt import TaskCard
from pyrualean_forecast.prompt_integration import integrated, sections, save_audit, FOOTER_C
from pyrualean_forecast.tool import install, PREDICTION_NOTE


def native_prompt():
    card=TaskCard(suite='OFFLINE_FIXTURE',task='OFFLINE_FIXTURE',seed=0,
        task_language='Offline formatting fixture only',object_names=[],
        robot='robodojo_xpl_rgb',max_env_steps=800)
    return play.build_prompt('cells',card,budget_s=5400,max_programs=None,
        images='on-demand',feedback='pure',primitives='no-vla')


def test_integrated_C_preserves_native_API_scoring_card_and_all_physical_numbers(tmp_path):
    native=native_prompt();original=PREDICTION_NOTE.strip()+'\n\n'+native
    shown=integrated(native,True);before,after=sections(native),sections(shown)
    for name in ('api','scoring','task_card'):assert before[name]['sha256']==after[name]['sha256']
    marker='# Operating knowledge for RoboDojo:'
    old_knowledge=native.split(marker,1)[1].split('# Task card',1)[0]
    new_knowledge=shown.split(marker,1)[1].split('# Task card',1)[0]
    assert re.findall(r'[-+]?\d+(?:\.\d+)?',old_knowledge)==re.findall(r'[-+]?\d+(?:\.\d+)?',new_knowledge)
    assert 'through ONE tool' not in shown
    assert shown.endswith(FOOTER_C) and 'foresight_footer' in after
    assert 'A model does not run inside a Python cell' in shown
    audit=save_audit(tmp_path,native,shown,original,'integrated','C')
    assert abs(audit['length_ratio']-1)<=.03 and audit['message_role']=='user'
    assert not audit['system_message_added']


def test_original_C_is_byte_identical_and_integrated_B_has_no_unavailable_prediction_docs(tmp_path):
    native=native_prompt();stub=SimpleNamespace(ArmToolkit=ArmToolkit,build_prompt=lambda:native)
    original_tools=install(stub,condition='C',acwm_config={},out=tmp_path/'original')
    try:assert stub.build_prompt()==PREDICTION_NOTE.strip()+'\n\n'+native
    finally:
        from pyrualean import openai_runtime
        openai_runtime.NUDGE_TEXT=original_tools[2]
    shown=integrated(native,False)
    assert 'predict_video' not in shown and 'extend_prediction' not in shown
    assert sections(shown)['api']['sha256']==sections(native)['api']['sha256']
    save_audit(tmp_path/'B',native,shown,native,'integrated','B')
