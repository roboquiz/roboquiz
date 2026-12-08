"""v9 duration/coverage fixtures; no real API, GPU or episode outcomes."""
import json
import numpy as np
import pytest

from pyrualean_forecast.adaptive_duration import compile_adaptive, AdaptiveRegisteredPlanToolkit
from pyrualean_forecast.protocol import capability
from pyrualean_forecast.contracts import CAMS, Snapshot
from .test_native_optional import make, MOVE


def current(tmp_path):
    env,tool=make(tmp_path,extended=False)
    return env,Snapshot.capture(env,{}),tool.robo._backend.toolkit._tools['move_pose'].args[1]


def hold(seconds):return [dict(method='hold_current_pose',kwargs=dict(duration_s=seconds))]


@pytest.mark.parametrize('seconds,expected,windows',[(1.,25,1),(6.4,160,5),(10.,192,6)])
def test_full_declared_condition_not_five_second_minimum_or_cutoff(tmp_path,seconds,expected,windows):
    env,snapshot,home=current(tmp_path)
    p=compile_adaptive(snapshot,hold(seconds),home)
    p.verify()
    assert p.covered_controls==expected and len(p.ee20)//32==windows
    assert p.metadata['available_condition_controls']==round(seconds*25)
    assert p.metadata['partial']==(seconds>7.68)
    assert p.spec['calls'][0]['kwargs']['duration_s']==seconds
    assert env.step_count==0
    if seconds==1:
        assert p.metadata['request_shortened'] and p.metadata['hidden_tail_hold_controls']==7
        assert p.metadata['full_condition_plan_covered']
    if seconds==6.4:assert p.metadata['expanded_beyond_reference']
    if seconds==10:
        assert p.metadata['uncovered_declared_control_ranges']==[[192,250]]
        assert 'model_horizon_limit' in p.metadata['coverage_reasons']


def test_explicit_reference_is_not_partial_unless_partial_selected(tmp_path):
    _,s,home=current(tmp_path)
    assert compile_adaptive(s,hold(6.4),home,horizon_s=5.12).covered_controls==160
    partial=compile_adaptive(s,hold(6.4),home,horizon_s=2.56,preview_mode='partial')
    assert partial.covered_controls==64
    assert partial.metadata['uncovered_declared_control_ranges']==[[64,160]]
    assert 'explicit_partial_preview' in partial.metadata['coverage_reasons']
    full=compile_adaptive(s,hold(6.4),home)
    assert partial.plan_id==full.plan_id  # Same full condition, distinct coverage/content.
    assert partial.content_hash!=full.content_hash


def test_resource_and_native_allowance_are_explicit_partial_ranges(tmp_path):
    env,s,home=current(tmp_path)
    p=compile_adaptive(s,hold(6.4),home,window_budget=1)
    assert p.covered_controls==32 and 'remaining_window_allowance' in p.metadata['coverage_reasons']
    env.step_count=480;s=Snapshot.capture(env,{})
    p=compile_adaptive(s,hold(1.),home)
    assert p.covered_controls==20 and 'native_action_allowance' in p.metadata['coverage_reasons']


def test_native_prefix_and_long_hold_keep_feedback_boundary_and_uncovered_tail(tmp_path):
    env,s,home=current(tmp_path)
    p=compile_adaptive(s,[MOVE,dict(method='hold_last_target',kwargs=dict(until_s=10.))],home)
    assert p.metadata['available_condition_controls']==250 and p.covered_controls==192
    assert p.metadata['feedback_boundary_not_simulated']
    assert p.metadata['source_instruction_coverage'][1]['coverage']=='partially_covered'
    assert env.step_count==0
    with pytest.raises(ValueError,match='future_feedback_branch'):
        compile_adaptive(s,[MOVE,dict(method='set_gripper',kwargs=dict(arm='right',gripper=1))],home)


class StrideFourClient:
    calls=0
    def __init__(self,*args):self.cap=capability('OFFLINE_STRIDE_FOUR',1,list(range(4,33,4)),{})
    def predict(self,snapshot,plan,history,out,**kwargs):
        type(self).calls+=1;out.mkdir()
        offsets=[0]+list(range(4,plan.covered_controls+1,4))
        (out/'metadata.json').write_text(json.dumps(dict(display_offsets=offsets)))
        frames={c:np.stack([np.full((256,320,3) if i==0 else (128,160,3),o%255,np.uint8)
                            for o in offsets]) for i,c in enumerate(CAMS)}
        return frames,[]


def toolkit(tmp_path,monkeypatch):
    from pyrualean_forecast import tool as module
    monkeypatch.setattr(module,'export_video',lambda path,*a,**k:path.write_bytes(b'OFFLINE_FIXTURE'))
    env,raw=make(tmp_path,extended=False)
    tool=AdaptiveRegisteredPlanToolkit(raw.robo,arm='cells',workspace=tmp_path/'v9_ws',max_turns=100,
        images='on-demand',feedback='pure',prediction_enabled=True,acwm_config={},client_factory=StrideFourClient)
    return env,tool


def test_valid_one_second_displays_only_actual_native_samples_not_padding(tmp_path,monkeypatch):
    env,tool=toolkit(tmp_path,monkeypatch)
    result=tool.execute_tool('predict_video',dict(action_plan=hold(1.)))
    assert 'error' not in result.result
    assert result.result['actual_valid_horizon_s']==1.
    assert result.result['valid_future_frame_count']==6
    assert result.result['last_visual_horizon_s']==.96
    assert result.result['panel_timestamps_s']==[0.,.16,.32,.48,.64,.8,.96]
    assert result.result['hidden_tail_hold_controls']==7
    assert tool.windows_used==1 and env.step_count==0


def test_no_future_sample_does_not_count_anchor_as_success_or_reserve_windows(tmp_path,monkeypatch):
    env,tool=toolkit(tmp_path,monkeypatch)
    before=StrideFourClient.calls
    result=tool.execute_tool('predict_video',dict(action_plan=hold(.12)))
    assert not result.images and not result.result['forecast_available']
    assert result.result['valid_future_frame_count']==0
    assert StrideFourClient.calls==before and tool.windows_used==0 and env.step_count==0


def test_registered_preview_mode_passes_through_without_retyping_action(tmp_path,monkeypatch):
    env,tool=toolkit(tmp_path,monkeypatch)
    registered=tool.execute_tool('register_plan',dict(action_plan=[MOVE,dict(method='hold_last_target',kwargs=dict(until_s=10.))]))
    assert 'error' not in registered.result
    result=tool.execute_tool('predict_plan',dict(plan_id=registered.result['plan_id'],preview_mode='partial',horizon_s=1.))
    assert 'error' not in result.result
    assert result.result['covered_controls']==25 and result.result['partial']
    assert result.result['registered_plan_id']==registered.result['plan_id'] and env.step_count==0
