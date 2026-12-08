"""Paired, non-executing image interventions on one frozen actual decision."""
import argparse,base64,hashlib,json
from pathlib import Path
import numpy as np
from .config import RUN,ENDPOINT
from .foresight import panels,current_frames
from .transport import AuditedTransport
from .selection import assessment_from_call
from pyrualean_acwm.planning import CAMS,Snapshot

def load_frames(d,index):
    result=None
    for p in sorted((d/f'preview_{index}').glob('window_*.npz')):
        with np.load(p,allow_pickle=False) as a:part={c:a[c].copy() for c in CAMS}
        result=part if result is None else {c:np.concatenate((result[c],part[c][1:])) for c in CAMS}
    return result

def rehydrate(x,replacements):
    if isinstance(x,dict):
        if x.get('type')=='image_ref':
            raw=replacements.get(x['sha256'],Path(x['path']).read_bytes())
            return dict(type='image_url',image_url=dict(url='data:image/png;base64,'+base64.b64encode(raw).decode()))
        return {k:rehydrate(v,replacements) for k,v in x.items()}
    if isinstance(x,list):return [rehydrate(v,replacements) for v in x]
    return x

def interaction(d):
    for p in sorted(d.glob('plan_*/plan.json')):
        steps=json.loads(p.read_text())['spec']['steps']
        for i,s in enumerate(steps):
            if s['op']=='move' and s['xyz'][2]<=.86:return True
            if s['op']=='grip' and any(x['op']=='move' for x in steps[i+1:]):return True
    return False

def selected(response,bundle,*,validate=True):
    for c in (response or {}).get('choices',[]):
        for t in (c.get('message') or {}).get('tool_calls',[]):
            result=assessment_from_call(t.get('function') or {},bundle,allow_legacy=True,validate=validate)
            if result:return result
    return None


def main():
    p=argparse.ArgumentParser();p.add_argument('--episode',required=True);args=p.parse_args()
    episode=RUN/'episodes'/args.episode;result=json.loads((episode/'episode_result.json').read_text())
    if result['condition']!='h384':raise RuntimeError('Prespecified diagnostics use h384 episodes only')
    out=RUN/'diagnostics'/args.episode;out.mkdir(parents=True,exist_ok=False)
    candidates=[]
    for d in sorted((episode/'decisions').glob('*')):
        if not (d/'selection.json').exists():continue
        b=json.loads((d/'bundle.json').read_text())
        if b['effective_mode']=='synthetic':candidates.append((d,b))
    if not candidates:
        (out/'result.json').write_text(json.dumps(dict(status='NO_SYNTHETIC_SELECTION',reason='No actual synthetic review was selected; not replaced with a successful case.'))+'\n');return
    chosen=next(((d,b) for d,b in candidates if interaction(d)),candidates[0]);d,b=chosen
    actual=json.loads((d/'selection.json').read_text());source=None
    for rp in sorted((episode/'requests').glob('response_*.json')):
        raw_record=json.loads(rp.read_text());response=raw_record.get('compatible_response',raw_record.get('response'))
        choice=selected(response,b['bundle_id'],validate=False)
        if choice and all(choice.get(k)==actual[k] for k in ('candidate_id','scores','evidence','reason')):
            req=rp.with_name(rp.name.replace('response_','request_'));record=json.loads(req.read_text())
            if set(b['image_hashes']).issubset({x['sha256'] for x in record['images']}):source=record;break
    if source is None:raise RuntimeError('No literal request bound to selected decision')
    source_body=source['request'];original={label:load_frames(d,b['mapping'][label]) for label in 'ABC'}
    variants={};image_records={}
    for mode in ('proper_replay','proper_replay_repeat','current_pixels','cyclic_misbound','terminal_only'):
        directory=out/mode;directory.mkdir();replacements={}
        for li,label in enumerate('ABC'):
            frames=original[label]
            if mode=='current_pixels':frames={c:np.repeat(v[:1],len(v),axis=0) for c,v in frames.items()}
            elif mode=='cyclic_misbound':
                other=original['ABC'[(li+1)%3]]
                frames={c:np.concatenate((frames[c][:1],other[c][1:])) for c in CAMS}
            elif mode=='terminal_only':
                frames={c:np.concatenate((v[:1],np.repeat(v[-1:],len(v)-1,axis=0))) for c,v in frames.items()}
            blobs=panels(frames,label,b['bundle_id'],directory,synthetic=True)
            for j,raw in enumerate(blobs):replacements[b['image_hashes'][li*3+j]]=raw
        if mode.startswith('proper_replay') and any(hashlib.sha256(raw).hexdigest()!=sha for sha,raw in replacements.items()):
            raise RuntimeError('Proper replay panels differ from actually sent pixels')
        body=rehydrate(source_body,replacements)
        transport=AuditedTransport(directory/'requests',split=result['split'],purpose='frozen_image_intervention_'+mode,replay_frozen=True)
        status,response=transport(ENDPOINT,body,120)
        decision=selected(response,b['bundle_id'])
        variants[mode]=dict(http_status=status,choice=decision,valid_selection=decision is not None,
            changed_from_actual=decision['candidate_id']!=actual['candidate_id'] if decision else None,
            replacement_sha256={k:hashlib.sha256(v).hexdigest() for k,v in replacements.items()})
    # Compare executed prefix to the counterfactual chosen plan, without executing it.
    execution=[json.loads(l) for l in (d/'execution.jsonl').read_text().splitlines()] if (d/'execution.jsonl').exists() else []
    with np.load(d/f'plan_{actual["candidate_index"]}'/'actions.npz',allow_pickle=False) as a:real=a['joint14']
    for v in variants.values():
        if not v['choice']:continue
        index=b['mapping'][v['choice']['candidate_id']]
        with np.load(d/f'plan_{index}'/'actions.npz',allow_pickle=False) as a:other=a['joint14']
        diff=np.flatnonzero(np.max(np.abs(real-other),axis=1)>1e-8)
        first=int(diff[0]) if len(diff) else None
        v['first_different_control_index']=first
        v['actual_execution_reached_divergence']=any(e['action_index']==first and e.get('post_observation_available') for e in execution) if first is not None else False
    proper=variants['proper_replay']['choice'];repeat=variants['proper_replay_repeat']['choice']
    report=dict(status='MEASURED',source_request_id=source['id'],source_request_sha256=source['request_sha256'],
        bundle_id=b['bundle_id'],decision_directory=str(d),prespecified_first_task_interaction=interaction(d),
        actual_selection=actual,production_choice_consistent=actual['selected_is_max_score'],variants=variants,counterfactuals_executed=False,
        identical_image_replays_agree=(proper['candidate_id']==repeat['candidate_id']) if proper and repeat else None,
        stochasticity_caveat='Production sampling settings are retained. Repeated proper-image decisions measure replay variability; a single changed choice cannot alone establish a pixel effect.',
        causal_scope='same actual state, frozen candidates, request text and displayed initial pixels; only future tile pixels intervened. Current-pixels repeats the actual original t0 reconstruction to avoid a VAE/preprocessing confound. Selection changes do not establish success-rate benefit.')
    (out/'result.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(dict(episode=args.episode,status=report['status'],choices={k:(v['choice'] or {}).get('candidate_id') for k,v in variants.items()})),flush=True)

if __name__=='__main__':main()
