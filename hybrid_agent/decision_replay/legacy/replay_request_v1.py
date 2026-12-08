"""Source-byte-bound CPU request preparation; explicit qualification gate before send."""
import argparse,base64,copy,hashlib,json,time
from pathlib import Path

def sha(raw):return hashlib.sha256(raw).hexdigest()
def wire(value):
    if isinstance(value,dict):
        if value.get('type')=='image_ref':
            data=Path(value['path']).read_bytes()
            assert sha(data)==value['sha256'] and len(data)==value['bytes']
            return {'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(data).decode()}}
        return {k:wire(v) for k,v in value.items()}
    if isinstance(value,list):return [wire(v) for v in value]
    return value

def prepare(case,condition,panels,out):
    c=json.loads(Path(case).read_text());consumer=c.get('successful_consumer')or c['consumer']
    archived=json.loads(Path(consumer['request']['path']).read_text());body=wire(archived['request'])
    assert sha(json.dumps(body,ensure_ascii=False).encode())==archived['request_sha256']
    modifications=[]; targets=c['panel_sha256'];before=copy.deepcopy(body)
    if condition!='archived':
        mapping={s:Path(panels)/f'{i}.png' for i,s in enumerate(targets)}
        for mi,message in enumerate(body['messages']):
            if not isinstance(message.get('content'),list):continue
            touched=False
            for pi,part in enumerate(message['content']):
                if part.get('type')!='image_url':continue
                data=base64.b64decode(part['image_url']['url'].split(';base64,',1)[1]);digest=sha(data)
                if digest not in mapping:continue
                replacement=mapping[digest].read_bytes()
                part['image_url']['url']='data:image/png;base64,'+base64.b64encode(replacement).decode()
                modifications.append(dict(message_index=mi,part_index=pi,before=digest,after=sha(replacement),path=str(mapping[digest])))
                touched=True
            if touched and condition=='blank':
                message['content'][0]['text']+=' Future visual evidence is unavailable in this reply; blank future tiles carry no predicted observation. The REAL +0.00s tile is the unchanged real observation.'
        assert len(modifications)==len(targets), 'target forecast image binding is ambiguous'
        # Prove all unchanged history/observations by exact structure equality
        masked=copy.deepcopy(body)
        for m in modifications:
            mi,pi=m['message_index'],m['part_index'];masked['messages'][mi]['content'][pi]=before['messages'][mi]['content'][pi]
            if condition=='blank':masked['messages'][mi]['content'][0]=before['messages'][mi]['content'][0]
        assert masked==before
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    # Store image references rather than duplicate base64 source history.
    from pyrualean_forecast.gateway import audit_body
    blobs=out/'image_blobs';blobs.mkdir();audit,images=audit_body(body,blobs)
    (out/'prepared_request.json').write_text(json.dumps(audit,ensure_ascii=False))
    proof=dict(case_id=c['case_id'],condition=condition,source_request=consumer['request'],source_body_sha256=archived['request_sha256'],
        prepared_body_sha256=sha(json.dumps(body,ensure_ascii=False).encode()),model=body['model'],route=consumer['route'],
        modifications=modifications,unchanged_history_and_real_observations_exact=True,new_network_requests=0)
    (out/'preparation.json').write_text(json.dumps(proof,indent=2));return body,proof

def send(out,qualification,usage_root):
    out=Path(out);q=json.loads(Path(qualification).read_text())
    assert q.get('passed') is True and q.get('A0_label_frozen') is True and q.get('GT_verified') is True
    proof=json.loads((out/'preparation.json').read_text());assert q['case_id']==proof['case_id']
    body=wire(json.loads((out/'prepared_request.json').read_text()))
    assert sha(json.dumps(body,ensure_ascii=False).encode())==proof['prepared_body_sha256']
    from pyrualean_forecast.gateway import GatewayTransport,EMPTY_USAGE
    root=Path(usage_root);root.mkdir(parents=True,exist_ok=True)
    if not (root/'api_usage.json').exists():
        with (root/'api_usage.json').open('x') as f:json.dump(dict(EMPTY_USAGE,purpose='independent_decision_replay_pilot'),f)
    assert json.loads((root/'api_usage.json').read_text())['requests']<64
    assert not (out/'requests').exists(), 'new attempt identity required for retry'
    tr=GatewayTransport(out/'requests',split='development',route=proof['route'],usage_root=root,local_usage=None,deadline=time.time()+900)
    original=tr.opener
    class ExactOpener:
        def open(self,request,timeout):
            assert sha(request.data)==proof['prepared_body_sha256'] and request.full_url==tr.endpoint
            return original.open(request,timeout=timeout)
    tr.opener=ExactOpener();tr(tr.endpoint,body,600)
    responses=list((out/'requests').glob('response_*.json'));assert len(responses)==1
    result=json.loads(responses[0].read_text())
    (out/'send_summary.json').write_text(json.dumps(dict(actual_requests=tr.requests,status=result['status'],response_path=str(responses[0]),
        shared_slot_directory=str(tr.slot_dir),qualification=qualification,api_usage_root=str(root)),indent=2))
    print(json.dumps(dict(condition=proof['condition'],status=result['status'],response_path=str(responses[0]))))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--case');p.add_argument('--condition',choices=['archived','blank','gt']);p.add_argument('--panels');p.add_argument('--out',required=True);p.add_argument('--send',action='store_true');p.add_argument('--qualification');p.add_argument('--usage-root');a=p.parse_args()
    if a.send:send(a.out,a.qualification,a.usage_root)
    else:prepare(a.case,a.condition,a.panels,a.out)
