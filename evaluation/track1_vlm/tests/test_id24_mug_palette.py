"""ID24 black-mug inventory never widens the frozen relation vocabulary."""
import copy
from pathlib import Path

import pytest

from agentbench.id24 import oracle
from agentbench.id24.questions import _objects, compile_measured_reference
from agentbench.initial_perception import runtime_mug_relation_public, select_mug_color_pair
from agentbench.initial_scene import SceneFactMissing
from agentbench.qualification import fullsnapshot_binding
from agentbench.storage import fingerprint, case_digest
from test_id24_oracle import snapshot
from datapkg import scene_cases

pytestmark = pytest.mark.needs_data

ROOT=Path(__file__).parents[1]
CASES=[c for c in scene_cases() if c['task_name']=='hang_mugs']
QID='hang_mugs.revised.mug_relative_position'


def fixture(tmp_path,case):
    scene=oracle.ID24SceneFacts.__new__(oracle.ID24SceneFacts)
    snap=snapshot(tmp_path,case)
    scene.case_record,scene.snapshot,scene.task_name,scene.instruction=case,snap,case['task_name'],snap.public['instruction']
    scene.id24_binding=dict(case_contract_sha256=case_digest(case),native_step_id=0,
        source_task_sha256=case['runtime']['task_source']['sha256'],image_sha256=[r['sha256'] for r in snap.public['images']])
    # CPU fixture colors stand for verified current traits, never source gold.
    colors={2:'black',4:'white',5:'bright yellow'}
    scene.objects={label:dict(kind='Rigid',category='mug',category_idx=obj['category_idx'],semantic={'color':colors[obj['category_idx']]})
        for label,obj in _objects(case).items() if obj.get('category')=='mug'}
    scene.queried_traits,scene.queried_capabilities=set(),set()
    scene.visual_review=None;scene.visual_receipt={'verified':True}
    scene.visual={'cameras':{view:{'synchronization':{'status':'captured'},'objects':{label:{'status':'captured','visible_pixel_count':400} for label in scene.objects}}
        for view in ('cam_head','cam_left_wrist','cam_right_wrist')}}
    scene.projected=lambda label:[{2:180,4:340,5:450}[scene.objects[label]['category_idx']],250]
    scene.source_proof={'snapshot_sha256':fullsnapshot_binding(snap)}
    scene.provenance={'scene_facts_sha256':fingerprint(scene.objects)}
    return scene


@pytest.mark.parametrize('case',CASES,ids=lambda c:c['case_id'].split('/')[-1])
def test_same_asset_palette_all_five_cases_and_supported_pair_contract(tmp_path,case):
    scene=fixture(tmp_path,case)
    original=copy.deepcopy(scene.objects)
    pair,proof=scene.mug_color_pair()
    assert [color for _,color in pair]==['bright yellow','white']
    assert set(proof['complete_current_color_inventory'].values())=={'black','white','bright yellow'}
    assert len(proof['excluded_palette_labels'])==1
    assert scene.objects==original
    result=compile_measured_reference(case,scene,QID)
    assert result['reference']['value']=='right'
    assert 'bright yellow mug' in result['public_runtime_fields']['question_en']
    assert 'white mug' in result['public_runtime_fields']['question_en']
    assert all((label,'color') in scene.queried_traits for label in scene.objects)
    # The legacy compiler stays strict and unchanged.
    with pytest.raises(SceneFactMissing,match='asset_semantic_trait_missing:color'):select_mug_color_pair(scene)


@pytest.mark.parametrize('failure',['missing','unknown','duplicate','confusable','invisible','overlap'])
def test_unknown_or_ambiguous_inventory_does_not_become_arbitrary_gold(tmp_path,failure):
    scene=fixture(tmp_path,CASES[0])
    labels={obj['semantic']['color']:label for label,obj in scene.objects.items()}
    if failure=='missing':scene.objects[labels['black']]['semantic'].pop('color')
    elif failure=='unknown':scene.objects[labels['black']]['semantic']['color']='unknown purple pattern'
    elif failure=='duplicate':scene.objects[labels['black']]['semantic']['color']='white'
    elif failure=='confusable':scene.objects[labels['black']]['semantic']['color']='cream'
    elif failure=='invisible':scene.visual['cameras']['cam_head']['objects'][labels['white']]['visible_pixel_count']=0
    else:scene.projected=lambda _:[100,100]
    with pytest.raises(SceneFactMissing):scene.mug_color_pair()


def test_real_oracle_carries_dynamic_contract_and_private_inventory_proof(tmp_path,monkeypatch):
    case=CASES[0];scene=fixture(tmp_path,case)
    monkeypatch.setattr(oracle,'ID24SceneFacts',lambda *_:scene)
    adapter=oracle.ID24SnapshotOracle({'cases':[case]},[],question_ids=[QID])
    questions,items=adapter.build(scene.snapshot)
    assert items[0]['eligibility']['status']=='eligible'
    assert runtime_mug_relation_public(questions[0])
    assert items[0]['initial_truth_provenance']['measurement_proof']['complete_current_color_inventory']
    assert adapter.last_report['measurement_proofs'][QID]
    assert 'complete_current_color_inventory' not in str(questions)
