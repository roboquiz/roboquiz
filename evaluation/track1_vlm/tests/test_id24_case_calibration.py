import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from agentbench.contracts import InitialSnapshot
from agentbench.id24 import case_calibration as calibration
from agentbench.id24 import oracle
from agentbench.id24.instructions import model_instruction
from agentbench.initial_scene import SceneFactMissing
from agentbench.storage import fingerprint
from agentbench import datapaths

ROOT = Path(__file__).parents[1]

@pytest.fixture(scope='module')
def cases():
    return json.loads((datapaths.contract("scenes/unibench-id24-v1.json")).read_text())['cases']

@pytest.fixture
def case(cases):
    return next(c for c in cases if c['task_name']=='set_button_colors' and c['layout_id']==0)


def snapshot(case, tmp_path):
    return InitialSnapshot('new-runtime-episode',case['task_name'],case['layout_id'],tmp_path,
        {'instruction':model_instruction(case)['text'],'images':[{'view':v,'sha256':str(i)*64,'path':v+'.png'} for i,v in enumerate(calibration.VIEWS,1)]},
        {'measured':'current'}, {'id24_case_id':case['case_id'],'id24_case_contract_sha256':fingerprint(case)})


@pytest.mark.needs_data
def test_full_frozen_table_has_120_cases_13_exclusions_and_no_cached_gold(cases):
    assert datapaths.pinned_file(calibration.PATH)
    rows=[calibration.case_calibration(c) for c in cases]
    assert len(rows)==120
    assert sum(len(r['excluded_questions']) for r in rows)==13
    assert sum(r['origin']['scope']=='vqa_only_native_init_false' for r in rows)==4
    forbidden={'reference','structured_reference','canonical_plan','center_m','pose','count','order','digit','symbol'}
    def inspect(value):
        if isinstance(value,dict):
            assert not forbidden.intersection(value)
            for child in value.values(): inspect(child)
        elif isinstance(value,list):
            for child in value: inspect(child)
    for row in rows:
        for field in ('traits','observations'): inspect(row[field])
        assert all(type(v['value']) in (str,bool) for v in row['traits'])


@pytest.mark.needs_data
def test_receipt_exact_current_episode_and_images(case,tmp_path):
    snap=snapshot(case,tmp_path)
    receipt=calibration.automatic_receipt(case,snap)
    assert receipt['current_episode_human_review'] is False
    assert receipt['cached_numeric_answers'] is False
    assert calibration.verify_automatic_receipt(receipt,case,snap)==receipt
    for key in ('episode_id','snapshot_sha256','table_sha256','prior_evidence_sha256','implementation_sha256'):
        changed=copy.deepcopy(receipt);changed[key]='tampered'
        with pytest.raises(ValueError,match='receipt_changed'): calibration.verify_automatic_receipt(changed,case,snap)
    altered=copy.deepcopy(snap);altered.public['images'][0]['sha256']='f'*64
    with pytest.raises(ValueError,match='receipt_changed'): calibration.verify_automatic_receipt(receipt,case,altered)


@pytest.mark.needs_data
def test_source_and_table_changes_fail_closed(case,tmp_path,monkeypatch):
    changed=copy.deepcopy(case);changed['instruction']['text']+=' changed'
    with pytest.raises(ValueError):calibration.case_calibration(changed)
    table=tmp_path/'table.json';table.write_text(calibration.PATH.read_text()+' ')
    monkeypatch.setattr(calibration,'PATH',table)
    with pytest.raises(ValueError,match='table_changed'):calibration.case_calibration(case)


def test_prior_observability_requires_current_actor_and_synchronized_mask():
    scene=SimpleNamespace(automatic_calibration={'observations':[
        dict(label='digit_0',view='cam_head',trait='readable',value=True),
        dict(label='digit_0',view='cam_left_wrist',trait='readable',value=False),
        dict(label='digit_0',view='cam_right_wrist',trait='readable',value=False)]})
    scene.require=lambda label: {'semantic':{}}
    def current(value): return lambda *args:value
    assert calibration.calibrated_visibility(scene,'digit_0','any','readable',current(True)) is True
    assert calibration.calibrated_visibility(scene,'digit_0','any','readable',current(False)) is False
    assert calibration.calibrated_visibility(scene,'digit_0','any','readable',current(None)) is None
    assert calibration.calibrated_visibility(scene,'digit_0','cam_left_wrist','readable',current(True)) is False
    def missing(label): raise SceneFactMissing('missing actual actor',labels=[label])
    scene.require=missing
    with pytest.raises(SceneFactMissing):calibration.calibrated_visibility(scene,'digit_0','any','readable',current(True))


@pytest.mark.needs_data
def test_semantics_never_replace_current_pose_or_conflicting_state(case,tmp_path):
    snap=snapshot(case,tmp_path)
    scene=SimpleNamespace(snapshot=snap,provenance={},objects={label:{'semantic':{},'pose':[1,2,3,1,0,0,0]} for label in ('left_button','right_button')})
    scene.require=lambda label:scene.objects[label]
    calibration.apply_case_calibration(scene,case)
    assert scene.objects['left_button']['semantic']['color']=='red'
    assert scene.objects['left_button']['pose']==[1,2,3,1,0,0,0]
    scene.objects['left_button']['semantic']['color']='blue'
    with pytest.raises(SceneFactMissing,match='conflicts'):calibration.apply_case_calibration(scene,case)


@pytest.mark.needs_data
def test_automatic_does_not_read_store_wait_or_publish_human_review(case,tmp_path,monkeypatch):
    # Real source compiler, qualifier and public formatting; IO scene is stubbed.
    from test_id24_oracle import SceneFixture
    class Scene(SceneFixture):
        def __init__(self,*args):
            super().__init__(*args)
            self.objects={label:{'semantic':{}} for label in self.objects}
        def require(self,label):return self.objects[label]
    monkeypatch.setattr(oracle,'ID24SceneFacts',Scene)
    def forbidden(*args,**kwargs):raise AssertionError('human-store/wait called')
    monkeypatch.setattr(oracle,'QualificationStore',forbidden)
    snap=snapshot(case,tmp_path)
    adapter=oracle.ID24SnapshotOracle({'cases':[case]},[],tmp_path/'unused',automatic=True,sleep=forbidden)
    questions,items=adapter.build(snap)
    receipt=adapter.last_report['automatic_calibration']
    assert adapter.last_visual_review is None and adapter.last_report['dispatch_ready']
    assert all(i['eligibility_proof']['review_sha256'] is None for i in items)
    assert all(i['eligibility_proof']['automatic_calibration_sha256']==fingerprint(receipt) for i in items)
    assert all(i['initial_truth_provenance']['automatic_calibration_sha256']==fingerprint(receipt) for i in items)
    assert 'automatic_calibration' not in json.dumps(questions)
    with pytest.raises(ValueError,match='does_not_wait'):oracle.ID24SnapshotOracle({'cases':[case]},[],tmp_path,automatic=True,wait_seconds=1)
    with pytest.raises(Exception,match='does_not_accept'):adapter.build(snap,qualification={})


@pytest.mark.needs_data
def test_default_strict_does_not_load_calibration(case,tmp_path,monkeypatch):
    from test_id24_oracle import SceneFixture
    monkeypatch.setattr(oracle,'ID24SceneFacts',SceneFixture)
    monkeypatch.setattr(oracle,'apply_case_calibration',lambda *args:pytest.fail('automatic calibration used in strict mode'))
    adapter=oracle.ID24SnapshotOracle({'cases':[case]},[])
    _,items=adapter.build(snapshot(case,tmp_path))
    assert 'automatic_calibration' not in adapter.last_report
    assert all('automatic_calibration_sha256' not in i['eligibility_proof'] for i in items)
