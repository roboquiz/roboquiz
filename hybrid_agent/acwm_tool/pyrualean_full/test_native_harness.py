"""Complete-unit execution and actual outgoing review binding qualification."""
import json,threading
from types import SimpleNamespace
import numpy as np
import pytest
from pyrualean_full.test_native_semantics import Env,Primitives,HOME,spec_for
from pyrualean_full.native_harness import NativeHorizonToolkit

def harness(tmp_path):
    class RGBEnv(Env):
        def get_obs(self):
            result=super().get_obs();result.update(instruction='test',vision={c:dict(color=np.zeros((16,16,3),np.uint8)) for c in ('cam_head','cam_left_wrist','cam_right_wrist')});return result
    class Robo:
        ON_MOTION_IMAGES=()
        def _summary_dict(self):return {}
    h=NativeHorizonToolkit.__new__(NativeHorizonToolkit)
    h.env=RGBEnv();h.native=SimpleNamespace(_primitives=Primitives(h.env),state=SimpleNamespace(record=lambda *a:None))
    h.robo=Robo();h.home=HOME;h.condition='none';h.out=tmp_path;h.bundles={};h.preview_index=0;h.selected=None
    h.preview_images=set();h.model_reviewed=set();h.current_review_hashes=set();h.events=tmp_path/'decision_events.jsonl'
    h.active_review_summary=None;h._lock=threading.RLock()
    return h

def proposals():
    return dict(subgoal='test full motion',candidates=[dict(steps=[dict(op='grip',arm='right',command='close'),spec_for([x,-.1,.15,.1,.05,0.])]) for x in (.2,.3,.4)])

def scores(bid):return dict(bundle_id=bid,assessments=[dict(candidate_id=c,score=1,evidence='equal') for c in 'ABC'])

def sent(h):
    p=h.out/'requests';p.mkdir(exist_ok=True)
    (p/'request_00001.json').write_text(json.dumps(dict(id=1,kind='generation',images=[dict(sha256=x) for x in h.current_review_hashes])))
    call=dict(function=dict(name='score_candidates',arguments=json.dumps(scores(h.active_review_summary['bundle_id']))))
    value=dict(status=200,compatible_response=dict(choices=[dict(message=dict(tool_calls=[call]))]))
    (p/'response_00001.json').write_text(json.dumps(value))

def test_one_score_executes_all_primitives_without_remote_continuation(tmp_path):
    h=harness(tmp_path);preview=h._preview_candidates(proposals());bid=preview.result['bundle_id']
    with pytest.raises(RuntimeError,match='not yet been sent'):h._score_candidates(scores(bid))
    assert h.env.step_n==0
    sent(h);r=h._score_candidates(scores(bid));assert r.result['harness_selected_id']=='A'
    assert r.result['candidate_complete'] and r.result['policy_decisions_inside_candidate']==0
    assert len(r.result['operations'])==2 and r.result['native_actions']>2
    assert r.result['operations'][0]['issued_controls']<10
    assert not h.current_review_hashes and h.active_review_summary is None and h.selected is None
    assert 'continuation_id' not in r.result
    events=[json.loads(x) for x in h.events.read_text().splitlines()]
    assert sum(e['type']=='preview' for e in events)==1
    assert sum(e['type']=='execution' for e in events)==1
    assert not any(e['type']=='continuation_preview' for e in events)
    assert any(e['type']=='forecast_timeline_retired' for e in events)
    before=h.env.step_n
    with pytest.raises(ValueError,match='Retired'):h._score_candidates(scores(bid))
    assert h.env.step_n==before

def test_input_count_or_failed_generation_does_not_prove_model_review(tmp_path):
    h=harness(tmp_path);p=h._preview_candidates(proposals());sent(h)
    path=tmp_path/'requests/response_00001.json';x=json.loads(path.read_text());x['status']=None;path.write_text(json.dumps(x))
    with pytest.raises(RuntimeError,match='not yet been sent'):h._score_candidates(scores(p.result['bundle_id']))
    assert h.env.step_n==0

def test_client_budget_is_checked_before_preview_or_movement(tmp_path):
    h=harness(tmp_path);old=h.env.get_status;h.env.get_status=lambda:dict(old(),step_limit=1)
    with pytest.raises(ValueError,match='client has 1 remaining'):h._preview_candidates(proposals())
    assert h.env.step_n==0

def test_long_review_always_displays_initial_and_final_frame():
    from pyrualean_full.adaptive_foresight import keyframes
    p=SimpleNamespace(ee20=np.zeros((192,20)),boundaries=[dict(body_end=i*16,end=(i+1)*16) for i in range(12)])
    indices=keyframes(p)
    assert len(indices)==8 and indices[0]==0 and indices[-1]==48 and indices==sorted(indices)


def test_display_anchor_is_true_GT_and_all_future_pixels_remain_model_outputs():
    from pyrualean_full.adaptive_foresight import anchor_display_frames
    cameras=('cam_head','cam_left_wrist','cam_right_wrist')
    snapshot=SimpleNamespace(images={c:np.full((480,640,3),21+i,np.uint8) for i,c in enumerate(cameras)})
    raw={c:np.full((9,256,320,3) if i==0 else (9,128,160,3),111+i,np.uint8) for i,c in enumerate(cameras)}
    displayed=anchor_display_frames(snapshot,raw)
    for i,c in enumerate(cameras):
        assert np.all(displayed[c][0]==21+i)
        np.testing.assert_array_equal(displayed[c][1:],raw[c][1:])
        assert np.all(raw[c][0]==111+i)


def test_ndarray_sdk_home_compile_and_native_feedback_are_serializable(tmp_path):
    h=harness(tmp_path)
    h.home={a:np.asarray(q,np.float64) for a,q in h.home.items()}
    previous=h.env.get_obs
    def sdk_obs():
        result=previous()
        result['state']={key:np.asarray(value,np.float32) for key,value in result['state'].items()}
        return result
    h.env.get_obs=sdk_obs
    p=h._preview_candidates(proposals());sent(h);r=h._score_candidates(scores(p.result['bundle_id']))
    assert r.result['candidate_complete']
    directory=next((tmp_path/'decisions').iterdir())
    snapshot=json.loads((directory/'snapshot.json').read_text())
    assert isinstance(snapshot['native_home']['left'],list)
    compiles=[json.loads(s) for s in (directory/'operation_compiles.jsonl').read_text().splitlines()]
    execution=[json.loads(s) for s in (directory/'execution.jsonl').read_text().splitlines()]
    assert len(compiles)==2 and all(isinstance(c['home']['right'],list) for c in compiles)
    assert execution and all(isinstance(x['native_observed_state']['right_arm_joint_state'],list) for x in execution)
