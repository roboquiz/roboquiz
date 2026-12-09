"""Current rigid measurements refine only the ID24 mirror-axis answer."""
import copy
import json
from pathlib import Path

import pytest

from agentbench.id24 import oracle
from agentbench.id24.asset_geometry import _asset, _case, compile_case_geometry
from agentbench.id24.questions import _objects, build_questions, compile_measured_reference
from agentbench.initial_scene import SceneFactMissing
from agentbench.qualification import fullsnapshot_binding
from agentbench.storage import fingerprint, read_json, case_digest
from agentbench.structured_scoring import grade_structured_item
from test_id24_oracle import snapshot
from agentbench import datapaths
from datapkg import scene_cases

pytestmark = pytest.mark.needs_data

ROOT = Path(__file__).parents[1]
CASES = [c for c in scene_cases() if c['task_name'] == 'mirror_pair_layout']


def measured_fixture(snap, case):
    """CPU file-loader fixture; uses real pinned metadata, no physical claim."""
    scene = oracle.ID24SceneFacts.__new__(oracle.ID24SceneFacts)
    scene.case_record, scene.snapshot, scene.task_name = case, snap, case['task_name']
    scene.instruction = snap.public['instruction']
    scene.id24_binding = dict(case_contract_sha256=case_digest(case), native_step_id=0,
        source_task_sha256=case['runtime']['task_source']['sha256'], image_sha256=[r['sha256'] for r in snap.public['images']])
    scene.objects, scene.queried_traits, scene.queried_capabilities = {}, set(), set()
    scene.assets_geometry = {(a['kind'], a['category'], a['category_idx']): a for a in compile_case_geometry(case)['assets']}
    assets = {(a['kind'], a['category'], a['category_idx']): a for row in _case(case)['assets'] for a in [_asset(row['asset_id'])]}
    bound = {}
    for label, src in _objects(case).items():
        kind, category, index = src['asset'].split('/'); key = kind, category, int(index)
        asset = assets[key]
        config = dict(category=category, category_idx=int(index), scale=[1., 1., 1.])
        meta = copy.deepcopy(asset['metadata'])
        scene.objects[label] = dict(kind=kind, category=category, category_idx=int(index), metadata=meta,
            instance_config=config, scale=config['scale'][:], semantic={'kind': 'board' if label == 'axis' else 'block'},
            verified_semantic_traits=['kind'] if label == 'axis' else [], pose=src['pose'], center_verified=True)
        bound[label] = dict(captured_metadata_sha256=fingerprint(meta), captured_config_sha256=fingerprint(config),
            asset_sha256=asset['asset_sha256'], metadata_sha256=asset['metadata_sha256'])
    scene.snapshot_asset_binding = dict(files_verified=True, case_contract_sha256=case_digest(case), objects=bound)
    scene.source_proof = {'snapshot_sha256': fullsnapshot_binding(snap)}
    scene.provenance = {'scene_facts_sha256': fingerprint(scene.objects)}
    scene.visual_review = None
    scene.visual_receipt = {'verified': True}
    scene.visual = {'cameras': {view: {'synchronization': {'status': 'captured'}, 'objects': {
        label: {'status': 'captured', 'visible_pixel_count': 400} for label in scene.objects}}
        for view in ('cam_head', 'cam_left_wrist', 'cam_right_wrist')}}
    return scene


@pytest.mark.parametrize('case', CASES, ids=lambda c:c['case_id'].split('/')[-1])
def test_all_five_cases_use_current_bound_dimensions_without_kind_override(tmp_path, case):
    scene = measured_fixture(snapshot(tmp_path, case), case)
    original = copy.deepcopy(scene.objects)
    proof = scene.mirror_axis_geometry()
    assert proof['measurements']['axis']['scaled_local_extents_m'] == pytest.approx([.3748, .0654, .02])
    assert proof['measurements']['reference_short']['scaled_local_extents_m'] == pytest.approx([.0966, .0504, .014])
    assert proof['snapshot_asset_binding_sha256'] == fingerprint(scene.snapshot_asset_binding)
    assert proof['checks'] == {'unique_longest_task_object': True, 'more_elongated_than_every_short_board': True}
    assert scene.objects == original and scene.trait('axis', 'kind') == 'board'
    result = compile_measured_reference(case, scene, 'mirror_pair_layout.revised.mirror_axis')
    assert result['measurement_proof'] == proof
    assert result['requirements']['visible'] == [{'label': 'axis', 'view': 'any'}]
    # Changing future target positions cannot affect this initial geometry rule.
    case2 = copy.deepcopy(case)
    for doc in case2['source_documents'].values():
        if isinstance(doc, dict) and 'targets' in doc:
            doc['targets'] = {'ignored': 'not read by geometry'}
    scene.case_record = case2
    scene.snapshot_asset_binding['case_contract_sha256'] = case_digest(case2)
    assert scene.mirror_axis_geometry()['measurements'] == proof['measurements']
    assert scene.objects == original


@pytest.mark.parametrize('change', ['receipt', 'role', 'metadata', 'config', 'scale', 'unverified_kind', 'ambiguous_length', 'shorter_axis'])
def test_unbound_or_nonunique_geometry_stays_an_engineering_error(tmp_path, change):
    case = copy.deepcopy(CASES[0]); scene = measured_fixture(snapshot(tmp_path, case), case)
    if change == 'receipt': scene.snapshot_asset_binding['files_verified'] = False
    elif change == 'role':
        for doc in case['source_documents'].values():
            if isinstance(doc, dict) and 'objects' in doc and 'axis' in doc['objects']: doc['objects']['axis']['role'] = 'movable'
        scene.snapshot_asset_binding['case_contract_sha256'] = case_digest(case)
    elif change == 'metadata': scene.objects['axis']['metadata']['geometry'] = {}
    elif change == 'config': scene.objects['axis']['instance_config']['category_idx'] = 1
    elif change == 'scale': scene.objects['axis']['scale'] = [.1, 1, 1]
    elif change == 'unverified_kind': scene.objects['axis']['verified_semantic_traits'] = []
    else:
        scene.assets_geometry[('Rigid','block',0)]['local_bbox_max'][0] = .1874 if change == 'ambiguous_length' else -.17
        if change == 'ambiguous_length':
            scene.assets_geometry[('Rigid','block',1)]['local_bbox_max'][0] = .3265
    with pytest.raises(SceneFactMissing, match='mirror_axis_'):
        scene.mirror_axis_geometry()


def adapter_items(tmp_path, monkeypatch, *, hidden=False):
    case = CASES[0]; snap = snapshot(tmp_path, case)
    scene = measured_fixture(snap, case)
    if hidden:
        for cam in scene.visual['cameras'].values(): cam['objects']['axis']['visible_pixel_count'] = 0
    monkeypatch.setattr(oracle, 'ID24SceneFacts', lambda *_: scene)
    adapter = oracle.ID24SnapshotOracle({'cases':[case]}, [])
    questions, items = adapter.build(snap)
    return adapter, questions, next(i for i in items if i['question_id'].endswith('mirror_axis'))


def test_oracle_saves_private_measurement_proof_and_keeps_public_contract(tmp_path, monkeypatch):
    adapter, questions, item = adapter_items(tmp_path, monkeypatch)
    assert item['eligibility']['status'] == 'eligible'
    proof = item['initial_truth_provenance']['measurement_proof']
    assert adapter.last_report['measurement_proofs'][item['question_id']] == proof
    assert 'measurement_proof' not in json.dumps(questions)
    frozen = build_questions(CASES[0])['public_questions']
    assert [q['question_en'] for q in questions] == [q['question_en'] for q in frozen]


def test_invisible_axis_remains_ineligible_even_with_verified_geometry(tmp_path, monkeypatch):
    _, _, item = adapter_items(tmp_path, monkeypatch, hidden=True)
    assert item['eligibility']['status'] == 'ineligible'


@pytest.mark.parametrize('answer,expected', [('long_board',1),('long board',1),('the long wooden board',1),('short board',0),('board',0),('long board or short board',0),('mug',0)])
def test_mirror_scoped_natural_language_aliases_preserve_long_short_distinction(tmp_path, monkeypatch, answer, expected):
    _, _, item = adapter_items(tmp_path, monkeypatch)
    result = grade_structured_item(item, dict(instance_id=item['instance_id'],status='normal',answer_text=json.dumps({'value':answer})))
    assert result['format_compliant'] and result['score'] == expected


@pytest.mark.parametrize('value,expected', [('mug',1),('cup',1),('the white cup',1),('handled cup',1),
    ('cup with a handle',1),('bowl',0),('bottle',0),('cup or bowl',0),('mug and bottle',0)])
def test_actual_mug_carrier_has_scoped_cup_aliases_and_rejects_wrong_types(value, expected):
    from test_id24_questions import MeasuredScene
    from agentbench.structured_reference import compile_item
    case = next(c for c in read_json(datapaths.contract("scenes/unibench-id24-v1.json"))['cases'] if c['task_name']=='hold_water_mug')
    scene = MeasuredScene(case)
    scene.trait = lambda label, trait: 'mug'
    qid = 'hold_water_mug.revised.carrier_type'
    result = compile_measured_reference(case, scene, qid)
    item = next(i for i in build_questions(case)['private_items'] if i['question_id']==qid)
    item['reference'] = result['reference']
    item['eligibility'] = {'status':'eligible','reason':'synthetic_scorer_fixture'}
    item = compile_item(item)
    grade = grade_structured_item(item,dict(instance_id=item['instance_id'],status='normal',answer_text=json.dumps({'value':value})))
    assert grade['format_compliant'] and grade['score']==expected
    scene.trait = lambda label, trait: 'bowl'
    assert 'aliases' not in compile_measured_reference(case, scene, qid)['reference']


@pytest.mark.parametrize('case', CASES, ids=lambda c:c['case_id'].split('/')[-1])
def test_mirror_plan_real_actor_aliases_all_five_cases(case):
    from test_id24_plan_equivalence import answer, grade
    item = next(i for i in build_questions(case)['private_items'] if i['dimension']=='C')
    inventory = item['reference']['canonical_plan']['inventory']
    assert {x['id'] for x in inventory} == {'loose_block','loose_short'}
    assert next(x for x in inventory if x['id']=='loose_short')['aliases']==['short plank','short wooden plank']
    original = answer(item)
    assert grade(item, original)['score']==1
    for term in ('short plank','the short wooden plank','short board'):
        a = copy.deepcopy(original)
        for n in a['steps']:
            if n['object']['kind']=='short_board': n['object']['kind']=term
        assert grade(item,a)['score']==1, term
    for term in ('long board','reference short board'):
        a = copy.deepcopy(original)
        for n in a['steps']:
            if n['object']['kind']=='short_board': n['object']['kind']=term
        assert grade(item,a)['score']<1, term
    wrong = copy.deepcopy(original)
    wrong['steps'][1]['object']={'kind':123}
    assert grade(item,wrong)['score']<1
    wrong = copy.deepcopy(original)
    wrong['steps'][-1]['object']={'kind':'loose pair'}
    assert grade(item,wrong)['score']==1


def test_mirror_plan_absent_actual_actor_is_not_a_gold_guess(tmp_path):
    case=CASES[0]; scene=measured_fixture(snapshot(tmp_path,case),case)
    del scene.objects['loose_short']
    with pytest.raises(SceneFactMissing,match='mirror_plan_current_actor_missing'):
        compile_measured_reference(case,scene,'mirror_pair_layout.revised.complete_plan')


def test_mirror_actor_role_guard_is_content_only_and_not_any_reference_word():
    from agentbench.id24.plan_equivalence import contradictory_actor
    from test_id24_plan_equivalence import answer,grade
    item = next(i for i in build_questions(CASES[0])['private_items'] if i['dimension']=='C')
    for obj in ('the reference short board', {'kind':'fixed block'}, {'name':'reference_short'}, {'kind':'short board','group':'reference_pair'}):
        assert contradictory_actor('mirror_pair_layout',{'action':'place','object':obj})
        assert not contradictory_actor('other_task',{'action':'place','object':obj})
    for obj in ('loose short board matching the reference', {'kind':'short plank','group':'loose_pair'},'short board'):
        assert not contradictory_actor('mirror_pair_layout',{'action':'place','object':obj})
    candidate = answer(item)
    candidate['steps'][1]['object']={'kind':'short plank','group':'reference_pair'}
    result=grade(item,candidate)
    assert 0 < result['score'] < 1 and result['format_compliant']
    # Old unmarked v3 continues its original semantics.
    old=copy.deepcopy(item);old.pop('id24_plan_policy')
    assert grade(old,candidate)['score']==1
    candidate=answer(item)
    candidate['steps'][1]['object']={'kind':'loose short board matching the reference'}
    # The guard must not reject a later mention of the reference. The existing
    # selector matcher still decides whether that longer wording is recognized.
    assert grade(item,candidate)['score']==grade(old,candidate)['score']


def test_absent_mirror_actor_leaves_oracle_pending_not_visual_ineligible(tmp_path,monkeypatch):
    case=CASES[0];snap=snapshot(tmp_path,case);scene=measured_fixture(snap,case)
    del scene.objects['loose_short']
    monkeypatch.setattr(oracle,'ID24SceneFacts',lambda *_:scene)
    adapter=oracle.ID24SnapshotOracle({'cases':[case]},[],question_ids=['mirror_pair_layout.revised.complete_plan'])
    _,items=adapter.build(snap)
    assert items[0]['eligibility']['status']=='pending'
    assert 'mirror_plan_current_actor_missing' in items[0]['truth_error']['reason']
