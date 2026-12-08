"""Reproduce T3 process diagnostics from archived episode measurements.

No inference or simulation. Run --prepare --policy-export PATH once to extract
event inputs; subsequent runs require only committed files. --check recomputes
all statistics and compares them with the committed result without writing.
"""
import argparse
import csv
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(os.environ.get('ROBOEXAM_DATA_ROOT') or os.environ.get('ROBOEXAM_PAPER_ROOT') or Path(__file__).resolve().parents[1])
OUT = ROOT / 'data/t3_diagnostics_20261115'
MODELS = ['G05', 'HyVLA', 'XVLA', 'Pi_05', 'OpenDM']
SETTINGS = ['ID', 'V', 'S', 'B', 'REC']
METRICS = ['grasp', 'transport', 'sparc', 'negative_jerk']

def read(path):
    return json.loads(path.read_text())

def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + '\n')

def finite(x):
    return isinstance(x, (int, float, bool)) and np.isfinite(x)

def prepare(path):
    native = read(path)
    rows = []
    for model in MODELS:
        for e in native['models'][model]['episodes']:
            m = e['metrics']; selection = m['selection']; grasp = m['grasp_stability']
            stage = m['stage_transition']; events = e.get('event_metrics', {})
            kin = m.get('kinematics', {}).get('both_arms', {})
            setting = dict(id='ID', visual='V', semantic='S', behavior='B', recovery='REC')[e['split']]
            case_split = e['split']
            first = selection.get('first_selection_correct')
            rows.append(dict(model=model, task=e['task'], setting=setting,
                case_id=f"{e['task'].lower()}/{case_split}/{e['episode']}",
                success=int(e['success']), subtask=e['score_0to100']/100,
                first=int(first) if isinstance(first, bool) else None,
                all_num=selection.get('sequential_correct_count', 0), all_den=selection.get('evaluable_selection_count', 0),
                grasp_num=grasp.get('established_grasps', 0),
                grasp_den=grasp.get('established_grasps', 0)+grasp.get('grasp_invalid_count', 0),
                drops=grasp.get('drop_count', 0), releases=grasp.get('release_count', 0),
                stage_num=stage.get('reasonable_transition_count', 0), stage_den=stage.get('denominator', 0),
                local_once=events.get('local_success_once'), local_end=events.get('local_success_at_end'),
                retention=events.get('completed_goal_retention'), sparc=kin.get('sparc_mean'), jerk=kin.get('jerk_rms_mean_m_s3')))
    for r in rows:
        for k,v in list(r.items()):
            if k not in ['model','task','setting','case_id']:
                r[k] = float(v) if finite(v) else None
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/'event_inputs.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    dump(OUT/'source_manifest.json', dict(source_path=str(path), source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        ziyi_reference_commit='6d6b05a4664baceb1864bc04d6c398aaf43a1bc8',
        definition='Minimal scalar extraction of frozen native policy episode measurements; missing values remain empty.', rows=len(rows)))

def load_rows():
    rows=list(csv.DictReader((OUT/'event_inputs.csv').open()))
    for r in rows:
        for k in r:
            if k not in ['model','task','setting','case_id']:
                r[k]=float(r[k]) if r[k] else None
        r['grasp']=r['grasp_num']/r['grasp_den'] if r['grasp_den'] else None
        den=r['drops']+r['releases']
        r['transport']=r['releases']/den if den else None
        r['negative_jerk']=-r['jerk'] if r['jerk'] is not None else None
    return rows

def parts(r,k):
    pairs={'all':('all_num','all_den'),'grasp':('grasp_num','grasp_den'),'stage':('stage_num','stage_den')}
    if k in pairs:
        n,d=pairs[k];return r[n],r[d]
    if k=='drop':return r['drops'],r['drops']+r['releases']
    return (r[k],1) if r[k] is not None else (0,0)

def task_cells(rows,k):
    cells=defaultdict(lambda:np.zeros(2))
    for r in rows:cells[r['model'],r['task'],r['setting']]+=np.array(parts(r,k))
    return {key:dict(numerator=float(v[0]),denominator=float(v[1]),value=float(v[0]/v[1])) for key,v in cells.items() if v[1]>0}

def codes(x):return np.unique(x,return_inverse=True)[1]

def residualize(a,g1,g2):
    a=np.array(a,dtype=float,copy=True)
    for _ in range(70):
        old=a.copy()
        for g in [g1,g2]:
            count=np.bincount(g)
            for j in range(a.shape[1]):a[:,j]-=np.bincount(g,weights=a[:,j])[g]/count[g]
        if np.max(np.abs(old-a))<1e-10:break
    return a

def associations(rs,ks):
    a=rankdata(np.array([[r[k] for k in ks]+[r['success']] for r in rs]),axis=0)
    z=residualize(a,codes([r['model'] for r in rs]),codes([r['case_id'] for r in rs]))
    return np.corrcoef(z.T)[:-1,-1]

def valid(rows,ks):return [r for r in rows if all(r[k] is not None and np.isfinite(r[k]) for k in ks)]

def compute(rows):
    # Cross-check the extracted input against two independently archived paper files.
    episode={(r['model'],r['case_id'].lower()):r for r in read(ROOT/'data/track_results_20261112/episodes.json') if r['track']=='T3'}
    execution={(r['model'],r['case_id'].lower()):r for r in read(ROOT/'data/composite_scores_20261114/execution_inputs.json') if r['model'] in MODELS}
    for r in rows:
        key=r['model'],r['case_id'];e=episode[key];x=execution[key]
        assert r['success']==e['success'] and abs(r['subtask']-e['subtask'])<1e-12
        for k in ['grasp_num','grasp_den','sparc','jerk']:
            assert r[k]==x[k] or (r[k] is not None and x[k] is not None and abs(r[k]-x[k])<1e-12),(key,k)
        assert r['releases']==x['transport_num']
        assert r['drops']+r['releases']==x['transport_den']
    result=dict(episodes=len(rows), models=MODELS, condition_profiles=[], shifts={}, associations={}, contrasts=[])
    for k in ['success','subtask','first','all','grasp','drop','stage','local_once','local_end','retention']:
        cells=task_cells(rows,k)
        for m in MODELS:
            for s in SETTINGS:
                vals=[v for (model,task,setting),v in cells.items() if model==m and setting==s]
                result['condition_profiles'].append(dict(model=m,setting=s,metric=k,
                    value=100*float(np.mean([v['value'] for v in vals])) if vals else None,
                    tasks=len(vals),denominator=float(sum(v['denominator'] for v in vals))))
    rng=np.random.default_rng(20261115)
    for setting,k in [('V','grasp'),('REC','first')]:
        cells=task_cells(rows,k);per={}
        for m in MODELS:
            tasks=sorted({t for model,t,s in cells if model==m and (m,t,'ID') in cells and (m,t,setting) in cells})
            per[m]={t:100*(cells[m,t,setting]['value']-cells[m,t,'ID']['value']) for t in tasks}
        tasks=sorted(set.intersection(*(set(v) for v in per.values())))
        arr=np.array([[per[m][t] for m in MODELS] for t in tasks])
        bs=arr[rng.integers(0,len(tasks),(10000,len(tasks)))].mean(axis=(1,2))
        result['shifts'][setting]=dict(metric=k,tasks=tasks,mean=float(arr.mean()),ci95=np.quantile(bs,[.025,.975]).tolist(),
            model_means=dict(zip(MODELS,arr.mean(0).tolist())),task_deltas=dict(zip(tasks,arr.tolist())),
            per_model_matched={m:dict(tasks=len(v),mean=float(np.mean(list(v.values())))) for m,v in per.items()})
    ordinary=[r for r in rows if r['setting']!='REC'];tasks=sorted({r['task'] for r in ordinary})
    assert len(ordinary)==2400
    rng=np.random.default_rng(20261117)
    for k in METRICS:
        rs=valid(ordinary,[k]);ts=sorted({r['task'] for r in rs});by=[[r for r in rs if r['task']==t] for t in ts]
        bs=[]
        for _ in range(1000):
            sample=[r for i in rng.integers(0,len(ts),len(ts)) for r in by[i]]
            bs.append(float(associations(sample,[k])[0]))
        loo={m:float(associations([r for r in rs if r['model']!=m],[k])[0]) for m in MODELS}
        lot=[float(associations([r for r in rs if r['task']!=t],[k])[0]) for t in ts]
        result['associations'][k]=dict(n=len(rs),tasks=len(ts),rho=float(associations(rs,[k])[0]),ci95=np.quantile(bs,[.025,.975]).tolist(),
            leave_one_model_out=loo,leave_one_task_range=[min(lot),max(lot)],including_REC=float(associations(valid(rows,[k]),[k])[0]))
    rng=np.random.default_rng(2026111502)
    for ks in [['grasp','transport'],['sparc','negative_jerk']]:
        rs=valid(ordinary,ks);ts=sorted({r['task'] for r in rs});by=[[r for r in rs if r['task']==t] for t in ts]
        base=associations(rs,ks);bs=[]
        for _ in range(1500):
            sample=[r for i in rng.integers(0,len(ts),len(ts)) for r in by[i]]
            a=associations(sample,ks);bs.append(float(a[0]-a[1]))
        result['contrasts'].append(dict(metrics=ks,n=len(rs),rho=base.tolist(),difference=float(base[0]-base[1]),ci95=np.quantile(bs,[.025,.975]).tolist()))
    failures=[r for r in ordinary if not r['success']]
    result['failure_progress']=dict(episodes=len(failures),nonzero_subtask=sum(r['subtask']>0 for r in failures))
    result['method']=dict(condition_bootstrap=10000,condition_seed=20261115,association_bootstrap=1000,association_seed=20261117,
        contrast_bootstrap=1500,contrast_seed=2026111502,cluster='task',model_roster='fixed',adjustment='rank transform, then additive case and model fixed effects')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--policy-export',type=Path);p.add_argument('--check',action='store_true');a=p.parse_args()
    if a.prepare:
        if a.policy_export is None:p.error('--prepare requires --policy-export')
        prepare(a.policy_export)
    result=compute(load_rows())
    if a.check:
        expected=read(OUT/'summary.json')
        assert result==expected,'Recomputed results differ from summary.json'
        print('PASS: frozen inputs, task-matched responses, adjusted associations and sensitivity checks reproduced.')
    else:
        dump(OUT/'summary.json',result)
        print('Wrote T3 diagnostics:',result['episodes'],'episodes;', {k:round(v['mean'],3) for k,v in result['shifts'].items()})
