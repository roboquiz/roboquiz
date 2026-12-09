"""Conveyor candidate scope is complete before actual frame visibility counts."""
import copy
import json

import pytest

from agentbench.id24 import oracle
from agentbench.id24.asset_geometry import compile_case_geometry
from agentbench.id24.questions import build_questions, compile_measured_reference
from agentbench.initial_scene import SceneFactMissing
from agentbench.qualification import fullsnapshot_binding
from agentbench.storage import fingerprint, case_digest
from agentbench.structured_scoring import grade_structured_item
from test_id24_oracle import snapshot
from datapkg import scene_cases

pytestmark = pytest.mark.needs_data

CASES = [c for c in scene_cases()
         if c['task_name'] == 'match_and_pick_from_conveyor']
QID = 'match_and_pick_from_conveyor.revised.visible_candidate_count'


def declared(case):
    """The episode manifest's start-pose labels (ID/S), else the layout.json stream (V/B/REC RoboQuiz episodes)."""
    facts = case['source_facts']
    return sorted(facts.get('initial_object_poses') or facts['conveyor_inventory']['labels'])


def fixture(tmp_path, case):
    """Synthetic frame loader fixture with pinned assets; no physical claim."""
    scene = oracle.ID24SceneFacts.__new__(oracle.ID24SceneFacts)
    scene.case_record, scene.task_name = copy.deepcopy(case), case['task_name']
    scene.snapshot = snapshot(tmp_path, case)
    scene.instruction = scene.snapshot.public['instruction']
    scene.id24_binding = dict(case_contract_sha256=case_digest(case), native_step_id=0,
        source_task_sha256=case['runtime']['task_source']['sha256'],
        image_sha256=[r['sha256'] for r in scene.snapshot.public['images']])
    assets = compile_case_geometry(case)['assets']
    scene.assets_geometry = {(a['kind'],a['category'],a['category_idx']):a for a in assets}
    asset = next(a for a in assets if a['kind']=='Rigid')
    scene.objects, scene.measured_truth, bound, rows = {}, {'objects':{}}, {}, []
    for n,label in enumerate(declared(case)):
        config = dict(label=label,category=asset['category'],category_idx=asset['category_idx'],
                      relative_plane='conveyor/conveyor/0',scale=[1,1,1])
        pose = [n*.1,0,1,1,0,0,0]  # Independent of frozen source coordinates.
        meta = {'fixture':'captured metadata'}
        scene.objects[label] = dict(kind='Rigid',category=asset['category'],category_idx=asset['category_idx'],
            instance_config=config,metadata=meta,scale=[1,1,1],pose=pose,semantic={})
        scene.measured_truth['objects'][label] = dict(exists=True,pose=pose[:])
        bound[label] = dict(captured_metadata_sha256=fingerprint(meta),captured_config_sha256=fingerprint(config),
            asset_sha256=asset['asset_sha256'],metadata_sha256=asset['metadata_sha256'])
        rows.append(copy.deepcopy(config))
    scene.snapshot.private['layout'] = {'Rigid':{asset['category']:rows}}
    scene.snapshot_asset_binding = dict(files_verified=True,case_contract_sha256=case_digest(case),objects=bound)
    scene.source_proof = {'snapshot_sha256':fullsnapshot_binding(scene.snapshot)}
    scene.provenance = {'scene_facts_sha256':fingerprint(scene.objects)}
    scene.queried_traits,scene.queried_capabilities = set(),set()
    scene.visual_review,scene.visual_receipt = None,{'verified':True}
    scene.visual = {'cameras':{view:{'synchronization':{'status':'captured'},'objects':{
        label:{'status':'captured','visible_pixel_count':900 if label=='target0' else 0}
        for label in scene.objects}} for view in ('cam_head','cam_left_wrist','cam_right_wrist')}}
    return scene


@pytest.mark.parametrize('case',CASES,ids=lambda c:c['case_id'].split('/')[-1])
def test_five_declared_initial_actors_one_visible_not_five_and_source_coordinates_unused(tmp_path,case):
    scene=fixture(tmp_path,case)
    result=compile_measured_reference(case,scene,QID)
    assert result['reference']=={'value':1}
    assert len(result['requirements']['visibility_inventory'])==5
    proof=result['measurement_proof']
    assert proof['declared_labels']==declared(case)
    assert proof['source_coordinates_used'] is False and proof['future_trajectory_read'] is False
    assert proof['snapshot_sha256']==fullsnapshot_binding(scene.snapshot)
    changed=copy.deepcopy(case)
    changed['source_facts']['initial_object_poses']={label:None for label in proof['declared_labels']}
    scene.case_record=changed
    scene.snapshot_asset_binding['case_contract_sha256']=case_digest(changed)
    assert scene.conveyor_candidate_inventory()[1]['objects']==proof['objects']


@pytest.mark.parametrize('change',['missing_actor','extra_actor','missing_layout','extra_layout','plane','category',
    'scale','absent_pose','invalid_pose','changed_pose','metadata','config','asset_sha','receipt','readback_conflict'])
def test_missing_or_conflicting_inventory_is_engineering_pending_not_a_smaller_count(tmp_path,change):
    scene=fixture(tmp_path,CASES[0]);label='target0';obj=scene.objects[label]
    layout=next(iter(scene.snapshot.private['layout']['Rigid'].values()))
    if change=='missing_actor':del scene.objects[label]
    elif change=='extra_actor':scene.objects['extra']=copy.deepcopy(obj)
    elif change=='missing_layout':layout[:]=[x for x in layout if x['label']!=label]
    elif change=='extra_layout':layout.append(dict(layout[0],label='extra'))
    elif change=='plane':obj['instance_config']['relative_plane']='Ground'
    elif change=='category':next(x for x in layout if x['label']==label)['category']='unbound'
    elif change=='scale':obj['scale']=[2,1,1]
    elif change=='absent_pose':scene.measured_truth['objects'][label]['exists']=False
    elif change=='invalid_pose':obj['pose'][:]=[float('nan')]*7;scene.measured_truth['objects'][label]['pose']=obj['pose'][:]
    elif change=='changed_pose':scene.measured_truth['objects'][label]['pose'][0]+=1
    elif change=='metadata':obj['metadata']['changed']=True
    elif change=='config':obj['instance_config']['unbound']=True
    elif change=='asset_sha':scene.snapshot_asset_binding['objects'][label]['asset_sha256']='0'*64
    elif change=='receipt':scene.snapshot_asset_binding['files_verified']=False
    elif change=='readback_conflict':scene.id24_binding['conveyor_candidate_labels']=['target0']
    with pytest.raises(SceneFactMissing) as error:scene.conveyor_candidate_inventory()
    assert error.value.labels==[]


def test_oracle_private_proof_public_contract_gold_roundtrip_and_missing_visibility(tmp_path,monkeypatch):
    case=CASES[0];scene=fixture(tmp_path,case)
    monkeypatch.setattr(oracle,'ID24SceneFacts',lambda *_:scene)
    adapter=oracle.ID24SnapshotOracle({'cases':[case]},[])
    questions,items=adapter.build(scene.snapshot)
    item=next(i for i in items if i['question_id']==QID)
    assert item['eligibility']['status']=='eligible'
    proof=item['initial_truth_provenance']['measurement_proof']
    assert adapter.last_report['measurement_proofs'][QID]==proof
    assert 'measurement_proof' not in json.dumps(questions)
    assert [{k:v for k,v in q.items() if k!='images'} for q in questions]==build_questions(case)['public_questions']
    grade=grade_structured_item(item,dict(instance_id=item['instance_id'],status='normal',answer_text='{"count":1}'))
    assert grade['format_compliant'] and grade['score']==1
    scene.visual['cameras']['cam_head']['objects']['other0']['status']='unavailable'
    _,items=adapter.build(scene.snapshot)
    item=next(i for i in items if i['question_id']==QID)
    assert item['eligibility']['status']=='pending'
    assert item['reference']=={}
