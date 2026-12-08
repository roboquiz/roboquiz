"""Opt-in lexical repairs preserve schema, identity and old v3 behavior."""
import copy
import json

import pytest

from agentbench.id24.questions import build_questions, _objects
from agentbench.id24.word_equivalence import bind_item, normalize_answer
from agentbench.storage import fingerprint
from agentbench.structured_reference import compile_item
from agentbench.structured_scoring import grade_structured_item
from datapkg import scene_cases

pytestmark = pytest.mark.needs_data

CASES = scene_cases()


def item(task, suffix, layout=0, reference=None):
    case = next(c for c in CASES if c['task_name']==task and c['layout_id']==layout)
    result = next(i for i in build_questions(case)['private_items'] if i['question_id'].endswith('.'+suffix))
    if reference is not None:
        result['reference']=copy.deepcopy(reference)
        result.pop('id24_word_policy',None)
        result=compile_item(bind_item(result))
    result['eligibility']={'status':'eligible','reason':'synthetic_scorer_test_only'}
    return result


def grade(i, answer):
    text=answer if isinstance(answer,str) else json.dumps(answer)
    return grade_structured_item(i,dict(instance_id=i['instance_id'],status='normal',answer_text=text))


def plan(i):
    v=i['reference']['canonical_plan']['variants'][0]
    return {'steps':[{k:copy.deepcopy(x) for k,x in n.items()if k in {'id','action','object','goal','parameters'}}for n in v['nodes']],
            'dependencies':copy.deepcopy(v['edges']),'order':'parallel'}


@pytest.mark.parametrize('layout',range(5))
def test_outlier_all_five_inventory_types_and_only_present_mug_alias(layout):
    case=next(c for c in CASES if c['task_name']=='find_category_outlier' and c['layout_id']==layout)
    objects=_objects(case);kinds=[o['asset'].split('/')[1] for o in objects.values()]
    assert set(kinds)<={'mug','block','bottle'}
    i=item('find_category_outlier','candidate_categories',layout,{'value':kinds})
    answer={'values':['the blue cup' if k=='mug' else k for k in kinds]}
    assert grade(i,answer)['score']==1
    assert ('mug' in i['reference'].get('token_aliases',{}))==('mug'in kinds)
    target=next(o['asset'].split('/')[1] for o in objects.values() if o['role']=='outlier')
    for suffix in ('outlier_category','outlier_target'):
        i=item('find_category_outlier',suffix,layout,{'value':target})
        for alias in ('cup','the cup','handled cup','drinking cup'):
            assert grade(i,{'value':alias})['score']==(1 if target=='mug' else 0)


@pytest.mark.parametrize('task,suffix,canonical,good,bad',[
    ('place_between_references','movable_category','figurine','toy figure','toy figure or bowl'),
    ('place_between_references','movable_category','figurine','small statue','not a small statue'),
    ('place_between_references','movable_category','figurine','statuette','bowl'),
    ('fold_clothes','garment_initial_state','unfolded','not folded','not unfolded'),
    ('fold_clothes','garment_initial_state','unfolded','not folded','not not folded'),
    ('insert_key','key_initial_state','on the table','resting on the tabletop','inserted in the lock'),
    ('pack_mixed_objects_into_box_v1','box_initial_state','open','opened','not opened'),
    ('hold_button_until_cue','contact_part','mallet_head','head of the mallet','handle of the mallet'),
    ('hold_button_until_cue','release_signal','color_change','colour change','no colour change'),
    ('hold_button_until_cue','release_signal','color_change','change in the button color','change in the sound'),
])
def test_exact_enum_equivalences_and_contradictory_phrases(task,suffix,canonical,good,bad):
    i=item(task,suffix,reference={'value':canonical})
    assert grade(i,{'value':good})['score']==1
    assert grade(i,{'value':bad})['score']==0
    assert grade(i,{'value':good,'explanation':'extra'})['score']==0
    assert grade(i,'```json\n'+json.dumps({'value':good})+'\n```')['score']==0


def test_loudspeaker_is_only_speaker_not_bowl():
    i=item('place_between_references','reference_categories',reference={'value':['bowl','speaker']})
    assert grade(i,{'values':['bowl','loudspeaker']})['score']==1
    assert grade(i,{'values':['speaker','loudspeaker']})['score']<1


@pytest.mark.parametrize('task,suffix,before,after',[
    ('build_tower','construction_targets','wooden_boards','wooden planks'),
    ('fold_clothes','folded_goal','garment','clothing'),
])
def test_b_subject_equivalence_keeps_slot_value_part_and_plural_constraints(task,suffix,before,after):
    i=item(task,suffix);answer={'facts':[copy.deepcopy(u['canonical_fact'])for u in i['reference']['required_units']]}
    target=next(x for x in answer['facts']if x['subject']==before);target['subject']=after
    assert grade(i,answer)['score']==1
    bad=copy.deepcopy(answer);next(x for x in bad['facts']if x['subject']==after)['subject']='short '+after
    normalized,trace=normalize_answer(i,bad)
    assert not trace and normalized==bad
    target['slot']='unrelated_slot'
    normalized,_=normalize_answer(i,answer)
    assert any(x['slot']=='unrelated_slot' for x in normalized['facts'])
    for fact in answer['facts']:
        fact['value']='wrong_result'
    assert grade(i,answer)['score']<1


@pytest.mark.parametrize('layout',range(5))
@pytest.mark.parametrize('task,suffix,path,target,alias',[
    ('clear_keyboard_then_close_laptop','complete_plan',('parameters','target','kind'),'mouse_mat','mouse pad'),
    ('hold_button_until_cue','complete_plan',('parameters','contact_part'),'mallet_head','head of the mallet'),
    ('hold_button_until_cue','complete_plan',('parameters','until'),'color_change','change in the button color'),
    ('place_between_references','complete_plan',('object','kind'),'figurine','small statue'),
    ('store_tools_in_toolbox','plan',('object','category'),'wrench','spanner'),
    ('store_tools_in_toolbox','plan',('object','category'),'tape_measure','measuring tape'),
])
def test_c1_field_specific_aliases_across_five_programs(layout,task,suffix,path,target,alias):
    i=item(task,suffix,layout);answer=plan(i);changed=0
    for node in answer['steps']:
        value=node
        for k in path[:-1]:value=value.get(k,{})if isinstance(value,dict)else{}
        if value.get(path[-1])==target:value[path[-1]]=alias;changed+=1
    assert changed
    result=grade(i,answer)
    assert result['score']==1 and result['format_compliant']
    assert result['answer_sha256']==fingerprint(json.dumps(answer))
    assert len(result['id24_word_normalizations'])==changed
    legacy=copy.deepcopy(i);legacy.pop('id24_word_policy')
    assert grade(legacy,answer)['score']<1
    # Negation is not stripped, and no missing field is filled.
    bad=copy.deepcopy(answer)
    for node in bad['steps']:
        value=node
        for k in path[:-1]:value=value.get(k,{})if isinstance(value,dict)else{}
        if value.get(path[-1])==alias:value[path[-1]]='not '+alias
    assert grade(i,bad)['score']<1
    normalized,trace=normalize_answer(i,bad)
    assert not trace and normalized==bad


def test_policy_tampering_and_non_id24_items_are_rejected():
    i=item('clear_keyboard_then_close_laptop','complete_plan');a=plan(i)
    for field,value in [('table_sha256','0'*64),('case_contract_sha256','0'*64),('reference_sha256','0'*64)]:
        bad=copy.deepcopy(i);bad['id24_word_policy'][field]=value
        assert grade(bad,a)['status']=='structured_reference_error'
    bad=copy.deepcopy(i);bad['instance_id']='old-native/100000'
    assert grade(bad,a)['status']=='structured_reference_error'


def test_normalization_never_touches_ids_goals_actions_numbers_dependencies_or_unknown_fields():
    i=item('hold_button_until_cue','complete_plan');a=plan(i)
    a['steps'][0].update(id='colour change',action='colour change',goal='colour change')
    a['steps'][0]['parameters']['unknown']='colour change'
    a['unknown']='colour change';a['dependencies']=[['colour change','head of the mallet']]
    normalized,changes=normalize_answer(i,a)
    assert normalized==a and not changes
    assert grade(i,a)['score']==0


def test_target_absent_from_reference_does_not_gain_an_alias_or_normalization():
    i=item('place_between_references','movable_category',reference={'value':'bottle'})
    assert 'id24_word_policy' not in i
    assert grade(i,{'value':'small statue'})['score']==0


@pytest.mark.parametrize('layout',range(5))
@pytest.mark.parametrize('alias',('orange-red','orange red','red-orange','red orange'))
def test_reviewed_orange_digit_color_accepts_compound_shade_only(layout,alias):
    i=item('arrange_largest_number','digit_color',layout,reference={'value':'orange'})
    result=grade(i,{'value':alias})
    assert result['score']==1 and result['format_compliant']
    assert result['id24_word_normalizations']==[{'path':['value'],'from':alias,'to':'orange'}]
    assert grade(i,{'value':alias,'explanation':'extra'})['score']==0
    assert grade(i,'```json\n'+json.dumps({'value':alias})+'\n```')['score']==0


@pytest.mark.parametrize('bad',('red','blue','not orange-red','orange or red','red and blue'))
def test_orange_shade_alias_does_not_accept_wrong_negated_or_uncertain_color(bad):
    i=item('arrange_largest_number','digit_color',2,reference={'value':'orange'})
    assert grade(i,{'value':bad})['score']==0


@pytest.mark.parametrize('other',('red','blue','yellow'))
def test_orange_compound_shade_rule_is_absent_for_other_reference_colors(other):
    i=item('arrange_largest_number','digit_color',reference={'value':other})
    assert 'id24_word_policy' not in i
    normalized,changes=normalize_answer(i,{'value':'orange-red'})
    assert normalized=={'value':'orange-red'} and not changes
    assert grade(i,normalized)['score']==0


@pytest.mark.parametrize('layout,block_count',list(enumerate((2,1,0,2,1))))
@pytest.mark.parametrize('alias',('rectangular cuboid','rectangular prism','cuboid'))
def test_outlier_whole_block_shape_alias_is_bound_to_frozen_inventory(layout,block_count,alias):
    case=next(c for c in CASES if c['task_name']=='find_category_outlier' and c['layout_id']==layout)
    objects=_objects(case)
    blocks=[o for o in objects.values() if o['asset'].split('/')[1]=='block']
    assert len(blocks)==block_count
    assert all(o['asset']=='Rigid/block/00002' and o['metadata_sha256']=='b5ebf53ce713dde2182bcb7c2c7e6d22f27ff9116ae7f2a0f252cddc35c16fa4' for o in blocks)
    kinds=[o['asset'].split('/')[1] for o in objects.values()]
    i=item('find_category_outlier','candidate_categories',layout,{'value':kinds})
    assert grade(i,{'values':[alias if k=='block' else k for k in kinds]})['score']==1
    target=next(o['asset'].split('/')[1] for o in objects.values() if o['role']=='outlier')
    for suffix in ('outlier_category','outlier_target'):
        i=item('find_category_outlier',suffix,layout,{'value':target})
        answer={'value':alias}
        assert grade(i,answer)['score']==(1 if target=='block' else 0)
        assert grade(i,{**answer,'explanation':'extra'})['score']==0
        assert grade(i,'```json\n'+json.dumps(answer)+'\n```')['score']==0
        for bad in ('not '+alias,'sphere','mug','bottle'):
            if bad != target:
                assert grade(i,{'value':bad})['score']==0
