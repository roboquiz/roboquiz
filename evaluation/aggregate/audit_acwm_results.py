"""Aggregate archived ACWM sufficient statistics and cached features; no inference.

Inputs are produced by collect_acwm_results.py on the metrics host. Large feature
and video assets stay outside the paper repository. A3 groups by dataset source
episode identity rather than the legacy source-file path.
"""
import argparse, csv, hashlib, json, math, os, re
from collections import Counter
from pathlib import Path
import numpy as np

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def pooled(rows):
    n=sum(r['frames'] for r in rows)
    out=dict(cases=len(rows),frames=n,arm_frames=2*n,
             psnr=sum(r['psnr']*r['frames'] for r in rows)/n,
             ssim=sum(r['ssim']*r['frames'] for r in rows)/n,
             mmse=sum(r['mmse_num'] for r in rows)/sum(r['mmse_den'] for r in rows),
             a4=sum(r['a4'] for r in rows)/len(rows),a6=sum(r['a6'] for r in rows)/len(rows))
    for kind,unit,key in [('position','mm','position_mm'),('rotation','deg','rotation_deg')]:
        numerator=denominator=0
        for r in rows:
            for arm in r['B']['arms'].values():
                z=arm[kind];assert z['N_invalid']==0
                numerator+=z['all_frame_metrics']['MAE_'+unit]*z['N_valid'];denominator+=z['N_valid']
        assert denominator==2*n
        out[key]=numerator/denominator
    return out

def mmd(x,y):
    x=np.asarray(x,dtype=np.float64);y=np.asarray(y,dtype=np.float64)
    xx=(x@x.T)**2;yy=(y@y.T)**2;xy=(x@y.T)**2
    m=len(x);n=len(y)
    d=(xx.sum()-np.trace(xx))/(m*(m-1))+(yy.sum()-np.trace(yy))/(n*(n-1))-2*xy.mean()
    return dict(n=n,m=m,mmd_squared=float(d),jedi=100*float(d),jepa=math.exp(-40*float(d)))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('inputs',type=Path);ap.add_argument('task_table',type=Path);ap.add_argument('output',type=Path);a=ap.parse_args()
    d=json.loads((a.inputs/'snapshot.json').read_text()); a.output.mkdir(parents=True,exist_ok=True)
    members={r['subset'].replace('/','__')+f"__episode_{r['episode_index']:06d}":r for r in d['index']['members']}
    ids=sorted(members); assert len(ids)==600
    tags={}
    for line in a.task_table.read_text().splitlines():
        cells=line.split('&')
        if len(cells)==8 and any('checkmark' in c for c in cells[1:7]):
            task=cells[0].strip().lower().replace(' ','_')
            # Internal T is the paper's S (Order & stages); keep archived keys stable.
            tags[task]=[tag for tag,cell in zip('GRFPTM',cells[1:7]) if 'checkmark' in cell]
    assert len(tags)==24
    membership={};conditional={}
    for cid in ids:
        r=members[cid];t=r['task'].lower();ts=tags[t].copy()
        if t=='solve_equation':
            c=d['conditional'][cid]; n=len(c['task_ground_truth']['equations']);eligible=n==3
            conditional[cid]=dict(equation_count=n,M=eligible,source_mapping=c['source_mapping'])
            if not eligible:ts.remove('M')
        if t=='set_button_colors':
            c=d['conditional'][cid];v=c['validation'];raw=v['raw_rule_recomputation'];final=raw['final_rule_report']
            assert raw['passed'] and final['success']
            events=[e for e in final['events'] if e['event']=='button_cycle']; assert len(events)==raw['verified_button_cycles']
            target=final['colors'];initial=[]
            for i,label in enumerate(['left_button','right_button']):
                es=[e for e in events if e['label']==label]
                start=(target[i]-len(es))%3
                assert all(e['color']==(start+j+1)%3 for j,e in enumerate(es))
                initial.append(start)
            eligible=all(x!=y for x,y in zip(initial,target))
            conditional[cid]=dict(initial_colors=initial,target_colors=target,M=eligible,verified_cycles=len(events),
                                 source_mapping=c['source_mapping'],method='Reverse complete native button-cycle events from the validated GT terminal color state; full raw-rule audit passed.')
            if not eligible:ts.remove('M')
        membership[cid]=ts
    parent_ids={cid:members[cid]['source_episode_id'] for cid in ids}
    selected={}
    for cid in ids:selected.setdefault(parent_ids[cid],cid)
    selected_ids=sorted(selected.values()); assert len(selected_ids)==526
    report=dict(models={},membership=membership,conditional_membership=conditional,
                a3_selection=dict(rule='lexicographically first logical case per EVALUATION_INDEX source_episode_id',selected_ids=selected_ids,parents=len(selected_ids),legacy_file_parents=600),
                inputs=dict(snapshot_sha256=sha(a.inputs/'snapshot.json'),task_table_sha256=sha(a.task_table)),
                source_index_stale_irasim=True)
    gt=[]
    for cid in ids:
        q=d['gt_features'][cid];p=a.inputs/q['archive'];assert sha(p)==q['sha256'];gt.append(np.load(p)['feature'].reshape(-1))
    gt=np.stack(gt)
    csvrows=[];sample_times={}
    for model,x in d['models'].items():
        rows=sorted(x['cases'],key=lambda r:r['id']);assert [r['id'] for r in rows]==ids
        assert all(r['prediction_present'] for r in rows)
        assert x['B']['reader_sha256']=='1632a7bc566ffedc1c8c5615aa51c814c2a89d8933068bcb8daa5cb7dd5af9f9'
        overall=pooled(rows);assert overall['frames']==119463 and overall['arm_frames']==238926
        for ak,k in [('A1','psnr'),('A2','ssim'),('A5','mmse'),('A4','a4'),('A6','a6')]:
            old=x['A']['groups']['ALL'][ak];assert old['N_scored']==600 and abs(overall[k]-old['score'])<1e-9
        br=x['B']['pooled'][model]['common016']['ALL']
        for kind,unit,key in [('position','mm','position_mm'),('rotation','deg','rotation_deg')]:
            old=sum(arm[kind]['all_frame_metrics']['MAE_'+unit]*arm[kind]['N_valid'] for arm in br['arms'].values())/sum(arm[kind]['N_valid'] for arm in br['arms'].values())
            assert abs(overall[key]-old)<1e-9
        features=[];sample_checks=0
        for r in rows:
            q=r['prediction_feature'];p=a.inputs/q['archive'];assert sha(p)==q['sha256'];features.append(np.load(p)['feature'].reshape(-1))
            if 'errors_sample' in r:
                q=r['errors_sample'];p=a.inputs/q['archive'];assert sha(p)==q['sha256'];z=np.load(p)
                times=z['time']
                assert np.allclose(times,np.arange(1,len(times)+1)*.16,atol=1e-8,rtol=0)
                if r['id'] in sample_times:assert np.allclose(times,sample_times[r['id']],atol=1e-8,rtol=0)
                else:sample_times[r['id']]=times
                for k in ['position','rotation']:
                    arr=z[k+('_mm' if k=='position' else '_deg')];mask=z[k+'_valid']
                    assert int(mask.sum())==r['B']['N_arm_frames']
                    assert abs(float(arr[mask].mean())-pooled([r])[k+('_mm' if k=='position' else '_deg')])<1e-7
                sample_checks+=1
            vals=pooled([r]);csvrows.append(dict(model=model,id=r['id'],task=r['task'],family=r['family'],parent=r['parent'],tags=''.join(membership[r['id']]),**vals))
        features=np.stack(features)
        legacy=mmd(features,gt); old=x['A']['A3_sets']['ALL']['result']
        assert abs(legacy['mmd_squared']-old['mmd_squared'])<1e-6,(model,legacy,old)
        ii=[ids.index(cid) for cid in selected_ids];corrected=mmd(features[ii],gt[ii])
        scopes={'ALL':rows,**{f: [r for r in rows if r['family']==f] for f in ['ID','V','S','B','REC']}}
        groups={}
        for scope,rs in scopes.items():
            chosen={}
            for r in rs:chosen.setdefault(r['parent'],r['id'])
            ix=[ids.index(cid) for cid in sorted(chosen.values())]
            groups[scope]=dict(**pooled(rs),**mmd(features[ix],gt[ix]))
            source_scope='ALL' if scope=='ALL' else 'family/'+scope
            for ak,k in [('A1','psnr'),('A2','ssim'),('A5','mmse'),('A4','a4'),('A6','a6')]:
                assert abs(groups[scope][k]-x['A']['groups'][source_scope][ak]['score'])<1e-9
            sb=x['B']['pooled'][model]['common016'][source_scope]
            assert sb['N_arm_frames']==groups[scope]['arm_frames']
            for kind,unit,key in [('position','mm','position_mm'),('rotation','deg','rotation_deg')]:
                value=sum(arm[kind]['N_valid']*arm[kind]['all_frame_metrics']['MAE_'+unit] for arm in sb['arms'].values())/sb['N_arm_frames']
                assert abs(value-groups[scope][key])<1e-9
        capability={tag:pooled([r for r in rows if tag in membership[r['id']]]) for tag in 'GRFPTM'}
        task={t:pooled([r for r in rows if r['task']==t]) for t in sorted({r['task'] for r in rows})}
        good=[r for r in rows if r['task'] not in ['pour_liquid_into_cup','hang_mugs','stack_bowls','push_T','find_category_outlier']]
        report['models'][model]=dict(overall=overall,scopes=groups,capability=capability,tasks=task,
            legacy_A3=legacy,source_deduplicated_A3=corrected,reader_qualified19=pooled(good),B_error_sample_checks=sample_checks,
            generation_sample=x['generation_sample'],acceptance=x['acceptance'])
        print(model,overall,'A3',legacy['jepa'],'->',corrected['jepa'])
    (a.output/'audit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    (a.output/'source_manifest.json').write_text(json.dumps(dict(sources=d['sources'],root=os.environ.get('ROBOEXAM_ACWM_METRICS_ROOT', './data/acwm_offline'),note='Read-only archive. No model, reader, or simulator reruns. Root manifest predates completed IRASim reports.'),indent=2)+'\n')
    with (a.output/'cases.csv').open('w', newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(csvrows[0]),lineterminator='\n');w.writeheader();w.writerows(csvrows)
    print('tag counts',Counter(tag for tags in membership.values() for tag in tags))

if __name__=='__main__':main()
