import base64,copy,hashlib,json
from io import BytesIO
from PIL import Image
import pytest
from pyrualean_full.visual_memory import prepare_semantic_history,MAX_IMAGES

def image(n):
    b=BytesIO();Image.new('RGB',(8,8),(n%256,n//256,0)).save(b,format='PNG');raw=b.getvalue()
    return dict(type='image_url',image_url=dict(url='data:image/png;base64,'+base64.b64encode(raw).decode())),hashlib.sha256(raw).hexdigest()

def add(messages,cid,kind,start,count,bundle=None,error=False):
    name='preview_candidates' if kind=='candidate_review' else 'score_candidates' if kind=='real_checkpoint' else 'python'
    pics=[image(start+i) for i in range(count)]
    messages.extend([dict(role='assistant',content='unchanged reasoning',tool_calls=[dict(id=cid,function=dict(name=name,arguments='{}'))]),
        dict(role='tool',tool_call_id=cid,content=json.dumps(dict(visual_batch=dict(kind=kind,bundle_id=bundle),bundle_id=bundle,**({'error':'unresolved'} if error else {})))),
        dict(role='user',content=[dict(type='text',text=f'Images returned by tool call {cid} (images); they are not part of the text result.'),*[x[0] for x in pics]])])
    return [x[1] for x in pics]

def strip_images(body):
    result=copy.deepcopy(body)
    for m in result['messages']:
        if isinstance(m.get('content'),list):m['content']=[c for c in m['content'] if c['type']!='image_url']
    return result

def test_old_branches_retire_by_semantic_bundle_not_hash_and_all_active_abc_remain(tmp_path):
    messages=[dict(role='user',content=[dict(type='text',text='task'),*[image(i)[0] for i in range(3)]])]
    old=add(messages,'old','candidate_review',10,9,bundle='old')
    # Footer/ID changed -> completely different hashes, same retired bundle.
    changed=add(messages,'old_relabel','candidate_review',30,9,bundle='old')
    for i in range(5):add(messages,f'real_{i}','real_checkpoint',50+i*3,3)
    add(messages,'crop','real_evidence',90,3)
    add(messages,'err','real_exception',100,3,error=True)
    active=add(messages,'active','candidate_review',110,9,bundle='active')
    (tmp_path/'review_images.json').write_text(json.dumps(dict(all_hashes=old+active,active_hashes=active,review_summary=dict(bundle_id='active',requires_score=True))))
    body=dict(messages=messages,tools=[dict(function=dict(name='score_candidates'))])
    out,audit=prepare_semantic_history(body,tmp_path)
    assert strip_images(out)['messages']==strip_images(body)['messages']
    assert len(out['messages'])==len(body['messages']) and len([x for x in audit['kept'] if x['kind']=='candidate_review'])==9
    assert not set(old+changed)&{x['sha256'] for x in audit['kept']}
    assert audit['images_after']==MAX_IMAGES==24 and audit['compacted_messages']==0
    assert out['tool_choice']['function']['name']=='score_candidates'
    # Source archive/payload object was never modified.
    assert len(body['messages'][3]['content'])==10

def test_completed_execution_retires_every_candidate_and_resolves_older_error(tmp_path):
    messages=[dict(role='user',content=[dict(type='text',text='task'),image(0)[0]])]
    add(messages,'preview','candidate_review',10,9,bundle='old')
    add(messages,'exception','real_exception',30,2,error=True)
    add(messages,'executed','real_checkpoint',40,3)
    (tmp_path/'review_images.json').write_text(json.dumps(dict(active_hashes=[],review_summary=None)))
    out,audit=prepare_semantic_history(dict(messages=messages),tmp_path)
    assert audit['images_after']==4 and not any(x['kind'] in ('candidate_review','real_exception') for x in audit['kept'])
    assert 'tool_choice' not in out

def test_optional_foresight_keeps_tool_choice_auto_with_bound_future_images(tmp_path):
    messages=[dict(role='user',content=[dict(type='text',text='task')])]
    active=add(messages,'compile','candidate_review',10,9,bundle='current')
    path=tmp_path/'review_images.json'
    summary=dict(bundle_id='current',requires_score=True,optional_foresight_mode=True,optional_foresight_pending=True)
    path.write_text(json.dumps(dict(all_hashes=active,active_hashes=active,review_summary=summary)))
    body=dict(messages=messages,tools=[dict(function=dict(name=x)) for x in ('predict_candidates','score_candidates')],tool_choice='auto')
    out,audit=prepare_semantic_history(body,tmp_path)
    assert out['tool_choice']=='auto' and audit['images_after']==9
    # The future review replaces real-only panels under the same bundle identity.
    future=add(messages,'predict','candidate_review',30,9,bundle='current')
    summary['optional_foresight_pending']=False
    path.write_text(json.dumps(dict(all_hashes=active+future,active_hashes=future,review_summary=summary)))
    out,audit=prepare_semantic_history(body,tmp_path)
    assert out['tool_choice']=='auto'
    assert {x['sha256'] for x in audit['kept']}==set(future)

def test_active_review_missing_a_candidate_panel_fails_before_model_request(tmp_path):
    messages=[dict(role='user',content=[dict(type='text',text='task')])]
    active=add(messages,'p','candidate_review',10,8,bundle='current')
    (tmp_path/'review_images.json').write_text(json.dumps(dict(active_hashes=active+[image(99)[1]],review_summary=dict(bundle_id='current'))))
    with pytest.raises(ValueError,match='Active review'):prepare_semantic_history(dict(messages=messages),tmp_path)


def test_mixed_on_demand_crop_and_fresh_checkpoint_keep_their_separate_roles(tmp_path):
    messages=[dict(role='user',content=[dict(type='text',text='task'),image(0)[0]])]
    add(messages,'previous','real_checkpoint',10,3)
    current=add(messages,'home_and_crop','real_checkpoint',20,4)
    result=json.loads(messages[-2]['content']);result['visual_batch']['image_roles']=['real_evidence','real_checkpoint','real_checkpoint','real_checkpoint']
    messages[-2]['content']=json.dumps(result)
    out,audit=prepare_semantic_history(dict(messages=messages),tmp_path)
    kept={x['sha256']:x['kind'] for x in audit['kept']}
    assert kept[current[0]]=='real_evidence'
    assert all(kept[x]=='real_checkpoint' for x in current[1:])
    assert sum(x['kind']=='real_checkpoint' for x in audit['kept'])==6
