import os
"""Compute track-specific review scores from archived measurements; no inference.

Run with --prepare to extract compact inputs from the local audit caches once.
Subsequent runs use only committed sufficient statistics and frozen anchors.
"""
import argparse, csv, hashlib, json, math
from collections import defaultdict
from pathlib import Path
from statistics import mean
import numpy as np
from aggregate_track_results import profile
from audit_acwm_results import mmd

ROOT=Path(os.environ.get('ROBOEXAM_DATA_ROOT') or os.environ.get('ROBOEXAM_PAPER_ROOT') or Path(__file__).resolve().parents[1])
OUT=ROOT/'data/composite_scores_20261114'
TAGS=list('GRFPTM')+['Overall']
POLICIES=['G05','HyVLA','XVLA','Pi_05','OpenDM']
WORLDS=['motus','ctrl_world','lingbot_va','pelican_sim','irasim']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def js(p):return json.loads(p.read_text())
def dump(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def gm(v):return math.exp(mean(math.log(x) for x in v if x>0))
def scalar(x):return x if isinstance(x,(float,int)) and math.isfinite(x) else None

def prepare():
    OUT.mkdir(exist_ok=True)
    ep=js(ROOT/'data/track_results_20261112/episodes.json')
    policy=Path(os.environ.get('ROBOEXAM_POLICY_BUNDLE', './data/policy.json'))
    ref=Path(os.environ.get('ROBOEXAM_HYBRID_EPISODES', './data/hybrid_episodes.jsonl'))
    idx={(r['model'],r['case_id'].lower()):r for r in ep}
    records=[]
    for model,v in js(policy)['models'].items():
        for r in v['episodes']:
            key=(model,f"{r['task'].lower()}/{r['split']}/{r['episode']}")
            base=idx[key];met=r['metrics'];gr=met.get('grasp_stability',{});tr=met.get('transport_stability',{})
            kin=met.get('kinematics',{}).get('both_arms',{})
            records.append(dict(model=model,case_id=key[1],task=base['task'],setting=base['setting'],tags=base['tags'],
                subtask=base['subtask'],grasp_num=gr.get('established_grasps',0),
                grasp_den=gr.get('established_grasps',0)+gr.get('grasp_invalid_count',0),
                transport_num=tr.get('stable_transport_count',0),
                transport_den=tr.get('stable_transport_count',0)+tr.get('unstable_transport_count',0),
                sparc=scalar(kin.get('sparc_mean')),jerk=scalar(kin.get('jerk_rms_mean_m_s3'))))
    for line in ref.read_text().splitlines():
        r=json.loads(line);model='ours_'+r['condition'];base=idx[model,r['case_key'].lower()];met=r['metrics']
        gr=met['grasp_stability'];tr=met['transport_stability']
        records.append(dict(model=model,case_id=r['case_key'],task=base['task'],setting=base['setting'],tags=base['tags'],
            subtask=base['subtask'],grasp_num=gr.get('numerator',0),grasp_den=gr.get('denominator',0),
            transport_num=tr.get('numerator',0),transport_den=tr.get('denominator',0),
            sparc=scalar(met['sparc_mean']['value']),jerk=scalar(met['jerk_rms_mean_m_s3']['value'])))
    dump(OUT/'execution_inputs.json',records)
    cache=Path(os.environ.get('ROBOEXAM_ACWM_CACHE', './data/acwm_inputs'))
    snap=js(cache/'snapshot.json');audit=js(ROOT/'data/acwm_results_20261112/audit.json')
    # A3 is a distribution statistic. Recompute it for each tag from cached
    # features, selecting one logical case per source episode within each tag.
    feature_sources=[];world={}
    gt={}
    for cid,z in snap['gt_features'].items():
        p=cache/z['archive'];assert sha(p)==z['sha256'];gt[cid]=np.load(p)['feature'].reshape(-1)
        feature_sources.append(dict(path=str(p),sha256=z['sha256']))
    for model in WORLDS:
        rows=sorted(snap['models'][model]['cases'],key=lambda r:r['id']);pred={}
        for r in rows:
            z=r['prediction_feature'];p=cache/z['archive'];assert sha(p)==z['sha256']
            pred[r['id']]=np.load(p)['feature'].reshape(-1)
            feature_sources.append(dict(path=str(p),sha256=z['sha256']))
        world[model]={}
        for tag in TAGS:
            rs=[r for r in rows if tag=='Overall' or tag in audit['membership'][r['id']]]
            selected={}
            for r in rs:selected.setdefault(r['parent'],r['id'])
            ids=sorted(selected.values());a3=mmd([pred[c] for c in ids],[gt[c] for c in ids])
            frozen=audit['models'][model]['overall' if tag=='Overall' else 'capability']
            raw=dict(frozen if tag=='Overall' else frozen[tag]);raw.update(jepa=a3['jepa'],jepa_n=len(ids))
            if tag=='Overall':assert abs(a3['jepa']-audit['models'][model]['source_deduplicated_A3']['jepa'])<1e-10
            world[model][tag]=raw
    dump(OUT/'prediction_inputs.json',world)
    dump(OUT/'source_manifest.json',dict(sources=[dict(path=str(p),sha256=sha(p)) for p in [policy,ref,cache/'snapshot.json',ROOT/'data/track_results_20261112/summary.json']],features=feature_sources))

def event_scope(rows,num,den):
    cells=defaultdict(lambda:[0,0])
    for r in rows:
        if r[den]:cells[r['setting'],r['task']][0]+=r[num];cells[r['setting'],r['task']][1]+=r[den]
    by=defaultdict(list)
    for (setting,task),(n,d) in cells.items():by[setting].append(n/d)
    val=mean(mean(v) for v in by.values()) if by else None
    return val,dict(events=sum(r[den] or 0 for r in rows),task_cells=len(cells))

def compute():
    rows=js(OUT/'execution_inputs.json');pred=js(OUT/'prediction_inputs.json')
    summary=js(ROOT/'data/track_results_20261112/summary.json')['models']
    # Anchors are locked once. Adding models or evaluating a tag never refits them.
    ap=OUT/'anchors.json'
    if not ap.exists():
        exe={}
        for model in POLICIES:
            rs=[dict(r,roughness=-r['sparc'] if r['sparc'] is not None else None) for r in rows if r['model']==model]
            exe[model]={k:profile(rs,k)['Overall']['value'] for k in ['roughness','jerk']}
        dump(ap,dict(definition='Geometric mean of the five frozen baseline overall values; fixed for every tag and future model.',
            T2={k:gm([pred[m]['Overall'][k] for m in WORLDS]) for k in ['psnr','ssim','mmse','a4','a6','jepa','position_mm','rotation_deg']},
            T3={k:gm([exe[m][k] for m in POLICIES]) for k in ['roughness','jerk']}))
    anchors=js(ap);result={'T1':{},'T2':{},'T3':{}}
    for model,s in summary.items():
        if not s.get('vqa_by_tag'):continue
        result['T1'][model]={tag:dict(score=100*(.7*s['vqa_by_tag'][tag]['Subtask']['value']+.3*s['vqa_by_tag'][tag]['VQA']['value']),subtask=100*s['vqa_by_tag'][tag]['Subtask']['value'],vqa=100*s['vqa_by_tag'][tag]['VQA']['value']) for tag in TAGS}
    for model,scopes in pred.items():
        result['T2'][model]={}
        for tag,r in scopes.items():
            normalized={k:(anchors['T2'][k]/(max(0,r[k])+anchors['T2'][k]) if k in ['mmse','position_mm','rotation_deg'] else max(0,r[k])/(max(0,r[k])+anchors['T2'][k])) for k in anchors['T2']}
            video=mean(normalized[k] for k in ['psnr','ssim','mmse','a4'])
            feature=mean(normalized[k] for k in ['jepa','a6'])
            action=mean(normalized[k] for k in ['position_mm','rotation_deg'])
            result['T2'][model][tag]=dict(score=100*mean([video,feature,action]),video=100*video,feature=100*feature,action=100*action,raw=r,normalized=normalized)
    for model in POLICIES+['ours_B','ours_C']:
        rs=[dict(r,roughness=-r['sparc'] if r['sparc'] is not None else None) for r in rows if r['model']==model]
        result['T3'][model]={}
        for tag in TAGS:
            scoped=[r for r in rs if tag=='Overall' or tag in r['tags']]
            grasp,gn=event_scope(scoped,'grasp_num','grasp_den');transport,tn=event_scope(scoped,'transport_num','transport_den')
            assert grasp is not None and transport is not None
            interaction=mean([grasp,transport])
            rough=profile(scoped,'roughness')['Overall']['value'];jerk=profile(scoped,'jerk')['Overall']['value']
            motion=mean(anchors['T3'][k]/(v+anchors['T3'][k]) for k,v in [('roughness',rough),('jerk',jerk)])
            progress=profile(scoped,'subtask')['Overall']['value']
            assert abs(progress-summary[model]['subtask'][tag]['value'])<1e-12
            # Progress gates diagnostic quality: a smooth but zero-progress
            # group earns zero. TSR is never included as an extra score term.
            score=100*progress*(.5+.25*interaction+.25*motion)
            result['T3'][model][tag]=dict(score=score,subtask=100*progress,interaction=100*interaction,motion=100*motion,
                grasp=grasp,transport=transport,roughness=rough,jerk=jerk,grasp_coverage=gn,transport_coverage=tn)
    for track,models in result.items():
        for model,scopes in models.items():
            for tag,r in scopes.items():assert 0<=r['score']<=100,(track,model,tag)
    dump(OUT/'scores.json',result)
    for track,models in result.items():print(track,{m:round(v['Overall']['score'],2) for m,v in models.items()})

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');a=parser.parse_args()
    if a.prepare:prepare()
    compute()
