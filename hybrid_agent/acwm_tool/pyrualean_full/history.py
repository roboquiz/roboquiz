"""One bounded, identical image/history policy across providers and horizon groups."""
import base64,copy,hashlib,json
from pathlib import Path

def message_key(message):
    return tuple(c.get('id','') for c in message.get('tool_calls',[])) or ('text',json.dumps(message.get('content'),sort_keys=True))


def prepare_full_history(body, episode):
    """Keep native history verbatim; only the ACWM review protocol can require scoring."""
    body = copy.deepcopy(body)
    review = Path(episode) / "review_images.json"
    active = json.loads(review.read_text()).get("active_hashes", []) if review.exists() else []
    if active and json.loads(review.read_text()).get('review_summary',{}).get('requires_score',True) and any((x.get('function') or {}).get('name') == 'score_candidates' for x in body.get('tools', [])):
        body['tool_choice'] = {'type': 'function', 'function': {'name': 'score_candidates'}}
    return body, dict(history="full", historical_images_omitted=0, compacted_messages=0,
        active_preview_hashes=sorted(active), native_messages_unchanged=True)

def prepare_history(body,episode,*,replay_frozen=False,assistant_metadata=None):
    body=copy.deepcopy(body);episode=Path(episode)
    omitted=0;compacted_messages=0;active=set()
    if not replay_frozen:
        # The native runtime retains tool calls but discards provider metadata.
        # DeepSeek thinking-mode multi-turn requests require this exact field.
        body["messages"]=[dict(m,reasoning_content=(assistant_metadata or {}).get(message_key(m),m.get("reasoning_content","") or ""))
            if m.get("role")=="assistant" else m for m in body["messages"]] if assistant_metadata is not None else body["messages"]
        # Keep task-card images and recent real views, plus the active preview.
        # All groups share this history policy; old prediction panels are never
        # silently treated as current observations.
        review=episode/"review_images.json"
        policy=json.loads(review.read_text()) if review.exists() else dict(all_hashes=[],active_hashes=[])
        known=set(policy["all_hashes"]);active=set(policy["active_hashes"])
        active_blocks={}
        for message in body["messages"]:
            if isinstance(message.get("content"),list):
                for item in message["content"]:
                    if item.get("type")=="image_url":
                        raw_image=base64.b64decode(item["image_url"]["url"].split(";base64,",1)[1],validate=True)
                        sha=hashlib.sha256(raw_image).hexdigest()
                        if sha in active:active_blocks[sha]=item
        assistant_indices=[i for i,m in enumerate(body["messages"]) if m.get("role")=="assistant"]
        compacted_messages=0
        context_file=episode/"session_context.json"
        if len(assistant_indices)>3 and context_file.exists():
            cut=assistant_indices[-3];compacted_messages=cut-1
            summary=context_file.read_text()[:12000]
            body["messages"]=[body["messages"][0],dict(role="user",content="Earlier dialogue compacted under the shared episode policy. Python variables and cell files persist. Public execution summary:\n"+summary),*body["messages"][cut:]]
        if active:
            present=set()
            for message in body["messages"]:
                if isinstance(message.get("content"),list):
                    for item in message["content"]:
                        if item.get("type")=="image_url":present.add(hashlib.sha256(base64.b64decode(item["image_url"]["url"].split(";base64,",1)[1])).hexdigest())
            missing=[active_blocks[h] for h in sorted(active-present) if h in active_blocks]
            body["messages"].append(dict(role="user",content=[dict(type="text",text="Active review to decide next; labels and evidence kind are authoritative:\n"+json.dumps(policy.get("review_summary"),ensure_ascii=False)),*missing]))
        raw_images=[];hashed={}
        for mi,m in enumerate(body["messages"]):
            if isinstance(m.get("content"),list):
                for ci,c in enumerate(m["content"]):
                    if c.get("type")=="image_url":
                        raw_image=base64.b64decode(c["image_url"]["url"].split(";base64,",1)[1],validate=True)
                        sha=hashlib.sha256(raw_image).hexdigest();hashed[(mi,ci)]=sha
                        if sha not in known:raw_images.append((mi,ci))
        retained=set(raw_images[:3]+raw_images[-6:]);messages=[];omitted=0
        for mi,m in enumerate(body["messages"]):
            if not isinstance(m.get("content"),list):messages.append(m);continue
            content=[]
            for ci,c in enumerate(m["content"]):
                sha=hashed.get((mi,ci))
                if sha and (sha in known and sha not in active or sha not in known and (mi,ci) not in retained):
                    content.append(dict(type="text",text="Historical image omitted by shared context budget; retain its tool text and current observations."));omitted+=1
                else:content.append(c)
            messages.append(dict(m,content=content))
        body["messages"]=messages
    if active and any((x.get('function') or {}).get('name')=='score_candidates' for x in body.get('tools',[])):
        body['tool_choice']={'type':'function','function':{'name':'score_candidates'}}
    return body,dict(real_image_limit=9,historical_images_omitted=omitted,compacted_messages=compacted_messages,
        retained_assistant_turns=3,active_preview_hashes=sorted(active),frozen_replay=replay_frozen)
