"""Optional prediction is a policy choice; execution remains score-only."""
from types import SimpleNamespace
import json
import numpy as np
import pytest
from .test_native_harness import harness,proposals,scores,sent
from .optional_foresight import OptionalForesightToolkit
from .acwm_api import CAMS

def optional(tmp_path):
    h=harness(tmp_path);h.__class__=OptionalForesightToolkit;h.condition='optional';h.acwm_config='unused';h.real_history=object();return h

def decision(bid,use=False):return dict(**scores(bid),prediction_decision=dict(use_acwm=use,reason='Uncertain contact' if use else 'Clear-space motion; current geometry is sufficient'))

def test_explicit_skip_executes_without_constructing_or_calling_ACWM(tmp_path,monkeypatch):
    monkeypatch.setattr('pyrualean_full.optional_foresight.ACWMClient',lambda *_:pytest.fail('Skipped branch called ACWM'))
    h=optional(tmp_path);p=h._preview_candidates(proposals());bid=p.result['bundle_id']
    assert not p.result['ACWM_called'] and h.active_review_summary['optional_foresight_pending'];sent(h)
    r=h._score_candidates(decision(bid));assert r.result['candidate_complete'] and r.result['harness_selected_id']=='A'
    assert r.result['foresight_decision']['use_acwm'] is False

def test_actual_prediction_retires_real_only_review_then_executes_same_compiled_plan(tmp_path,monkeypatch):
    calls=[]
    class Client:
        def __init__(self,*_):pass
        def predict(self,s,p,h,out):
            calls.append(p.plan_id);out.mkdir(parents=True)
            n=len(p.ee20)//4+1
            return {c:np.full((n,*hw,3),177,np.uint8) for c,hw in zip(CAMS,[(256,320),(128,160),(128,160)])},[dict(model_id='test')]
    monkeypatch.setattr('pyrualean_full.optional_foresight.ACWMClient',Client)
    h=optional(tmp_path);preview=h._preview_candidates(proposals());bid=preview.result['bundle_id'];old=set(h.current_review_hashes)
    r=h._predict_candidates(dict(bundle_id=bid,reason='Uncertain grasp'))
    assert h.env.step_n==0 and len(calls)==3 and r.result['ACWM_called'] and set(h.current_review_hashes)!=old
    assert not h.active_review_summary['optional_foresight_pending']
    with pytest.raises(ValueError,match='match evidence'):h._score_candidates(decision(bid,False))
    sent(h);execution=h._score_candidates(decision(bid,True));assert execution.result['candidate_complete']
    selected=json.loads((h.bundles[bid]['directory']/'selection.json').read_text())
    assert selected['plan_id']==h.bundles[bid]['plans'][h.bundles[bid]['mapping']['A']].plan_id

def test_prediction_failure_is_explicit_and_partial_predictions_cannot_be_scored(tmp_path,monkeypatch):
    class Client:
        def __init__(self,*_):pass
        def predict(self,*_):raise RuntimeError('service unavailable')
    monkeypatch.setattr('pyrualean_full.optional_foresight.ACWMClient',Client)
    h=optional(tmp_path);bid=h._preview_candidates(proposals()).result['bundle_id'];old=set(h.current_review_hashes)
    with pytest.raises(RuntimeError,match='ACWM failed'):h._predict_candidates(dict(bundle_id=bid,reason='contact'))
    assert set(h.current_review_hashes)==old and h.env.step_n==0
    with pytest.raises(ValueError,match='One prediction'):h._predict_candidates(dict(bundle_id=bid,reason='retry'))
    with pytest.raises(ValueError,match='match evidence'):h._score_candidates(decision(bid,True))
    sent(h);r=h._score_candidates(decision(bid,False));assert r.result['foresight_decision']['foresight_status']=='failed'

def test_hypothetical_prediction_cannot_be_claimed_when_skipped(tmp_path):
    h=optional(tmp_path);bid=h._preview_candidates(proposals()).result['bundle_id']
    with pytest.raises(ValueError,match='match evidence'):h._score_candidates(decision(bid,True))
    assert h.env.step_n==0
