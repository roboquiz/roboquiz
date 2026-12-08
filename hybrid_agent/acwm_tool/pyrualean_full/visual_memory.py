"""Image-only semantic retirement; raw archives and every text/call stay intact.

Bounds are structural allowances, not a learned optimum: initial three cameras,
two three-camera execution checkpoints, one three-image on-demand batch, one
unresolved three-image error batch, plus all nine active A/B/C review panels.
"""
import base64,copy,hashlib,json,re
from pathlib import Path
from io import BytesIO
from PIL import Image

LIMITS=dict(initial=3,real_checkpoint=6,real_evidence=3,real_exception=3,candidate_review=9)
MAX_IMAGES=sum(LIMITS.values())
MAX_PIXELS=(MAX_IMAGES-LIMITS['candidate_review'])*640*480+LIMITS['candidate_review']*1280*568
MAX_IMAGE_BYTES=64*1024*1024

def _image_sha(item):
    url=item['image_url']['url']
    if not url.startswith('data:image/') or ';base64,' not in url:raise ValueError('Visual memory requires literal images')
    return hashlib.sha256(base64.b64decode(url.split(';base64,',1)[1],validate=True)).hexdigest()


def prepare_semantic_history(body,episode):
    body=copy.deepcopy(body);messages=body['messages'];episode=Path(episode)
    policy=json.loads((episode/'review_images.json').read_text()) if (episode/'review_images.json').exists() else {}
    known_previews=set(policy.get('all_hashes',[]))
    active=set(policy.get('active_hashes',[]));summary=policy.get('review_summary') or {}
    active_id=summary.get('bundle_id');results={};calls={};batches=[];images=[]
    for mi,m in enumerate(messages):
        for c in m.get('tool_calls',[]):calls[c['id']]=(c.get('function') or {}).get('name')
        if m.get('role')=='tool':
            try:value=json.loads(m.get('content') or '{}')
            except (ValueError,TypeError):value={}
            results[m.get('tool_call_id')]=value
        content=m.get('content')
        if not isinstance(content,list):continue
        entries=[(ci,c) for ci,c in enumerate(content) if c.get('type')=='image_url']
        if not entries:continue
        text='\n'.join(c.get('text','') for c in content if c.get('type')=='text')
        match=re.search(r'Images returned by tool call (\S+) \(',text)
        cid=match.group(1) if match else None;result=results.get(cid,{})
        visual=result.get('visual_batch') or {};name=calls.get(cid)
        # Semantic ownership by tool-call/bundle beats hash identity: a changed
        # footer cannot make a retired branch a new valid observation.
        if mi==0:kind='initial'
        elif name in ('preview_candidates','continue_selected') or visual.get('kind')=='candidate_review':kind='candidate_review'
        elif visual.get('kind') in ('real_checkpoint','real_exception','real_evidence'):kind=visual['kind']
        elif name=='score_candidates':kind='real_checkpoint'
        elif 'error' in result or 'exception' in result:kind='real_exception'
        else:kind='real_evidence'
        roles=visual.get('image_roles')
        if roles is not None and len(roles)!=len(entries):raise ValueError('Visual role/image count mismatch')
        roles=roles or [kind]*len(entries)
        if any(r not in LIMITS for r in roles):raise ValueError('Unknown semantic image role')
        grouped={}
        for (ci,c),role in zip(entries,roles):
            grouped.setdefault(role,[]).append(dict(message=mi,content=ci,sha256=_image_sha(c)))
        for role,items in grouped.items():
            batch=dict(message=mi,call_id=cid,kind=role,bundle_id=visual.get('bundle_id',result.get('bundle_id')),images=items)
            batches.append(batch);images.extend(items)
    keep={};reasons={}
    def retain(batch,maximum,reason):
        # Real on-demand calls may return extra crops; keep the latest up to three
        # in their original order and report exactly which were retired.
        eligible=[x for x in batch['images'] if batch['kind']=='initial' or x['sha256'] not in known_previews]
        for x in eligible[-maximum:]:
            key=(x['message'],x['content']);keep[key]=x;reasons[key]=reason
    initial=[b for b in batches if b['kind']=='initial']
    if initial:
        if len(initial[0]['images'])>LIMITS['initial']:raise ValueError('Initial task reference exceeds qualified three-camera bound')
        retain(initial[0],3,'initial_task_reference')
    checkpoints=[b for b in batches if b['kind']=='real_checkpoint']
    for b in checkpoints[-2:]:retain(b,3,'latest_two_real_execution_checkpoints')
    evidence=[b for b in batches if b['kind']=='real_evidence']
    if evidence:retain(evidence[-1],3,'latest_on_demand_real_evidence')
    exceptions=[b for b in batches if b['kind']=='real_exception' and (not checkpoints or b['message']>=checkpoints[-1]['message'])]
    if exceptions:retain(exceptions[-1],3,'latest_unresolved_real_exception')
    reviews=[b for b in batches if b['kind']=='candidate_review' and b['bundle_id']==active_id and active]
    found=set()
    for b in reviews:
        for x in b['images']:
            if x['sha256'] in active:
                key=(x['message'],x['content']);keep[key]=x;reasons[key]='current_scoring_round_all_candidates';found.add(x['sha256'])
    if active and found!=active:raise ValueError('Active review image set missing or lacks matching semantic bundle ownership')
    if len(active)>9 or len(keep)>MAX_IMAGES:raise ValueError('Qualified visual-memory bound exceeded')
    kept=[];retired=[]
    ownership={(x['message'],x['content']):b for b in batches for x in b['images']}
    for mi,m in enumerate(messages):
        if not isinstance(m.get('content'),list):continue
        filtered=[]
        for ci,c in enumerate(m['content']):
            if c.get('type')!='image_url':filtered.append(c);continue
            key=(mi,ci);owner=ownership[key]
            item=dict(message=mi,content=ci,sha256=_image_sha(c),kind=owner['kind'],bundle_id=owner['bundle_id'])
            if key in keep:filtered.append(c);kept.append(dict(**item,reason=reasons[key]))
            else:retired.append(item)
        m['content']=filtered
    if active and summary.get('requires_score',True) and not summary.get('optional_foresight_mode',False) and any((t.get('function') or {}).get('name')=='score_candidates' for t in body.get('tools',[])):
        body['tool_choice']={'type':'function','function':{'name':'score_candidates'}}
    image_bytes=0;pixels=0;dimensions=[]
    for m in messages:
        for part in m.get('content',[]) if isinstance(m.get('content'),list) else []:
            if part.get('type')!='image_url':continue
            raw=base64.b64decode(part['image_url']['url'].split(';base64,',1)[1],validate=True)
            image_bytes+=len(raw)
            with Image.open(BytesIO(raw)) as im:
                pixels+=im.width*im.height;dimensions.append([im.width,im.height])
    if pixels>MAX_PIXELS or image_bytes>MAX_IMAGE_BYTES:raise ValueError('Visual payload exceeds measured fixed-camera qualification bound')
    return body,dict(history='full_text_semantic_images_v1',image_only_retirement=True,
        compacted_messages=0,text_and_tool_calls_unchanged=True,raw_archive_unchanged=True,
        historical_images_omitted=len(retired),images_before=len(images),images_after=len(kept),
        qualified_max_images=MAX_IMAGES,image_payload_bytes=image_bytes,image_pixels=pixels,dimensions=dimensions,
        qualified_max_pixels=MAX_PIXELS,qualified_max_image_bytes=MAX_IMAGE_BYTES,
        actual_chat_request_bytes=len(json.dumps(body,ensure_ascii=False).encode()),role_allowances=LIMITS,active_bundle_id=active_id,
        active_preview_hashes=sorted(active),kept=kept,retired=retired)
