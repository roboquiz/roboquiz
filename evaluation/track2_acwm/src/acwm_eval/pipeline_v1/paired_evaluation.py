"""Paired existing-prediction adapter. Frozen readers/scorers remain separate."""
import argparse,json
from pathlib import Path
from .artifacts import ref,load,read,checked,write,empty_output,array_sha
from .contracts import spec_load,validate_rgb_time

def input_arrays(row,spec):
    import numpy as np
    v=np.load(checked({'path':row['rgb'],'sha256':row['rgb_sha256']}))
    t=np.load(checked({'path':row['times'],'sha256':row['times_sha256']}))
    validate_rgb_time(v,t,spec['profile'])
    return v,t

def budget_check(spec):
    rows=read(Path(spec['run'])/'resource_usage.json')['jobs']
    used=sum(r.get('GPU_bound_seconds',0) for r in rows if any(r['identity'].startswith(p) for p in spec['budget']['cumulative_scope_prefixes']))
    if used>=spec['budget']['new_GPU_seconds']:raise ValueError('P3+P4 cumulative budget exhausted')
    return used

def prepare(a):
    import numpy as np
    from PIL import Image,ImageDraw
    spec=spec_load(a.spec);out=empty_output(a.output)
    q=load(spec['P3_qualification']);rows=[];pairs=[];sources={}
    assert q['pipeline_execution']=='PASS'
    times=np.array(q['physical_time'],dtype=np.float64);np.save(out/'times.npy',times)
    canvas=Image.new('RGB',(960,560),'white');draw=ImageDraw.Draw(canvas)
    for j,b in enumerate(spec['branches']):
        vr=load(spec['P3_prediction_verifications'][b]);assert vr['pipeline_execution']=='PASS'
        pr=load(vr['result'])
        assert pr['checkpoint_digest']=='694ffcd955ed7292ce546bb7784c4063e5912f3e2673fdaa3c45b4f356d6aee5'
        assert pr['frames']==spec['profile']['frame_count'] and pr['chunks']==6 and pr['future_gt_used'] is False
        assert np.allclose(pr['physical_time'],times,atol=1e-8,rtol=0)
        sources[b]={'GT':q['rows'][b]['array'],'prediction':pr['prediction'],'verified_prediction':spec['P3_prediction_verifications'][b]}
        vids={}
        for role,binding in [('gt',q['rows'][b]['array']),('prediction',pr['prediction'])]:
            p=checked(binding);video=np.load(p);validate_rgb_time(video,times,spec['profile'])
            sid=b+'_'+role
            row={'id':sid,'task':spec['paired_task'],'role':role,'status':'READY','rgb':str(p),'rgb_sha256':binding['sha256'],
                 'rgb_array_sha256':array_sha(video),'times':str(out/'times.npy'),'times_sha256':ref(out/'times.npy')['sha256'],
                 'times_array_sha256':array_sha(times),'shape':list(video.shape),'dtype':str(video.dtype)}
            rows.append(row);vids[role]=video
            y=0 if role=='gt' else 280
            canvas.paste(Image.fromarray(video[0]),(j*320,y));draw.text((j*320+5,y+258),sid,fill='black')
        pairs.append({'id':b,'task':spec['paired_task'],'gt_id':b+'_gt','prediction_id':b+'_prediction',
                      'initial_array_equal':bool(np.array_equal(vids['gt'][0],vids['prediction'][0]))})
    canvas.save(out/'initial.png')
    # Reuse old stack results by hash; never recalculate a successful old pipeline.
    for binding in spec['stack_bowls_baseline'].values():checked(binding)
    result={'pipeline_execution':'PASS','schema':'acwm_public_inputs_v1','spec':ref(a.spec),'expected_samples':2*len(spec['branches']),
            'rows':rows,'pairs':pairs,'expected_pairs':len(spec['branches']),'profile':spec['profile'],'evidence_scope':spec['evidence_scope'],
            'prediction_status':spec['prediction_status'],'historical_stack':spec['stack_bowls_baseline']}
    write(out/'sources.json',sources);write(out/'inputs.json',result)
    return {'pipeline_execution':'PASS','inputs':ref(out/'inputs.json'),'pairs':pairs,'initial':ref(out/'initial.png')}

def panel_pages(video,times,render,out,prefix):
    import numpy as np
    from PIL import Image,ImageDraw
    pages=[]
    for start in range(0,len(video),9):
        canvas=Image.new('RGB',(1920,840),'white');d=ImageDraw.Draw(canvas)
        for k,i in enumerate(range(start,min(start+9,len(video)))):
            x=(k%3)*640;y=(k//3)*280
            canvas.paste(Image.fromarray(video[i]),(x,y))
            canvas.paste(Image.fromarray(render(i)),(x+320,y))
            d.text((x+5,y+258),prefix+' f='+str(i)+' t='+format(times[i],'.2f'),fill='black')
        p=out/(prefix+'_'+str(start//9)+'.jpg');canvas.save(p,quality=95);pages.append(ref(p))
    return pages

def mask_pages(a):
    import numpy as np,cv2
    spec=spec_load(a.spec);pkg=read(a.inputs);out=empty_output(a.output);m=read(a.reads)
    assert m['inputs']==ref(a.inputs)
    lookup={x['id']:x for x in pkg['rows']};rows=[]
    colors=np.array([[0,255,0],[255,80,0],[80,120,255]])
    for record in m['rows']:
        item=lookup[record['id']];assert item['role']=='gt'
        v,t=input_arrays(item,spec);z=np.load(checked(record['artifact']));logits=z['logits']
        def render(i):
            im=v[i].copy()
            for j,col in enumerate(colors):
                mask=logits[i,j]>0
                im[mask]=(.6*im[mask]+.4*col).astype(np.uint8)
            return im
        pages=panel_pages(v,t,render,out,item['id'])
        rows.append({'id':item['id'],'frames':len(v),'pages':pages,'mask_artifact':record['artifact']})
    write(out/'pages.json',{'pipeline_execution':'PASS','mask_manifest':ref(a.reads),'rows':rows})
    return {'pipeline_execution':'PASS','pages':ref(out/'pages.json')}

def score(a):
    import numpy as np,cv2
    from acwm_eval.openloop_ab import pixel_metrics,motion_smoothness,subject_consistency,rmfa
    spec=spec_load(a.spec);pkg=read(a.inputs);out=empty_output(a.output)
    assert pkg['spec']==ref(a.spec)
    look={r['id']:r for r in pkg['rows']};records={};mr=read(a.reads) if a.reads else {}
    for name,binding in mr.items():
        m=load(binding);assert m['inputs']==ref(a.inputs)
        records[name]={r['id']:r for r in m['rows']}
        assert len(records[name])==len(m['rows'])
        for r in m['rows']:checked(r['artifact'])
    review=read(a.review) if a.review else None
    if review:
        assert review['mask_manifest']==mr['mask'] and review['reviewer_type']=='AI_GPT'
    reviews={r['id']:r for r in review['rows']} if review else {}
    p=spec['protocol'];rows=[]
    def get(name,sid):
        r=records[name][sid];return np.load(checked(r['artifact'])),r
    for pair in pkg['pairs']:
        gid,pid=pair['gt_id'],pair['prediction_id'];g,t=input_arrays(look[gid],spec);v,pt=input_arrays(look[pid],spec)
        assert np.array_equal(t,pt)
        row={'id':pair['id'],'task':pair['task'],'A1_A2_A5':pixel_metrics(g,v,eta=p['eta']),'future_frames':len(g)-1}
        for name in ['A4','A6']:
            if name not in records:continue
            row[name]={}
            for sid in [gid,pid]:
                z,r=get(name,sid)
                if name=='A4':
                    video=g if sid==gid else v
                    value=motion_smoothness(video,z['middle'])
                    idx=int(np.argmin([x['ssim'] for x in value['per_triple']]))
                    k=idx+2
                    page=np.concatenate([video[k-1],video[k],video[k+1],z['middle'][idx]],axis=1)
                    dest=out/(sid+'_worst_VFI.jpg');cv2.imwrite(str(dest),cv2.cvtColor(page,cv2.COLOR_RGB2BGR))
                    value['worst_triple_review']=ref(dest);value['worst_middle_frame']=k
                else:value=subject_consistency(z['features'],dynamic_degree=r['motion']['dynamic_degree'],gamma=p['gamma'])
                row[name][sid]=value
        if 'flow' in records and 'mask' in records:
            # Canonical paired protocol: use only future-to-future pairs, never condition-frame flow.
            first=p['B2_first_pair_index'];n=len(range(0,len(g)-1-first-p['window_pairs']+1,p['stride_pairs']))
            row['B2']={'status':'READOUT_PENDING','score':None,'expected_windows':n}
            if reviews.get(gid,{}).get('decision')!='ACCEPTED_ESTIMATED_FULLFRAME':
                row['B2'].update(status='DEFERRED_VALIDITY',reason=reviews.get(gid,{}).get('reason','mask review missing'),
                    windows=[{'start_pair':i,'status':'READOUT_PENDING','score':None} for i in range(0,len(g)-1-first-p['window_pairs']+1,p['stride_pairs'])])
            else:
                gz,_=get('flow',gid);pz,_=get('flow',pid);mz,_=get('mask',gid)
                expected_time=np.stack([t[:-1],t[1:]],axis=-1)
                for z in [gz,pz]:
                    assert z['flow'].shape==(len(t)-1,128,160,2)
                    assert np.array_equal(z['pair_timestamps'],expected_time)
                assert np.array_equal(mz['times'],t) and mz['mask'].dtype==bool
                expected=np.stack([cv2.resize(x.astype(np.uint8),(160,128),interpolation=cv2.INTER_NEAREST).astype(bool) for x in mz['mask_rgb']])
                assert np.array_equal(expected,mz['mask'])
                assert np.array_equal(mz['mask_rgb'],(mz['logits']>0).any(axis=1))
                gf=gz['flow'][first:];pf=pz['flow'][first:];mask=mz['mask'][first:]
                kwargs={k:p[k] for k in ['tau','floor','window_pairs','stride_pairs']}
                b=rmfa(gf,pf,mask,**kwargs);active=b.pop('active_mask')
                dest=out/(pair['id']+'_B2_active.npz');np.savez_compressed(dest,active=active)
                b.update(expected_windows=n,active_mask=ref(dest),first_source_pair=[1,2],
                    reader_validity='ESTIMATED_GT_MASK_FULLFRAME_AI_COARSE_NOT_PIXEL_GT')
                assert len(b['windows'])==n
                controls={}
                for name,f in [('GT_self',gf),('analytic_zero_flow',np.zeros_like(gf))]:
                    x=rmfa(gf,f,mask,**kwargs);x.pop('active_mask');controls[name]=x
                assert all(abs(x['score']-100)<1e-9 for x in controls['GT_self']['windows'] if x['status']=='MEASURED')
                b['controls']=controls;row['B2']=b
        rows.append(row)
    result={'pipeline_execution':'PASS','spec':ref(a.spec),'inputs':ref(a.inputs),'reader_manifests':mr,
            'review':ref(a.review) if a.review else None,'rows':rows,'expected_pairs':len(spec['branches']),
            'historical_stack':spec['stack_bowls_baseline'],'A3':'NOT_RUN_NONINDEPENDENT_BRANCHES',
            'scope':'one PushT initial condition, three correlated action branches; no cross-task macro-average'}
    write(out/'result.json',result)
    return {'pipeline_execution':'PASS','result':ref(out/'result.json'),'rows':[{k:v for k,v in r.items() if k in ['id','future_frames']} for r in rows]}

def probe(a):
    import numpy as np,cv2,torch
    from acwm_eval.openloop_b_readers import CoTrackerReader
    spec=spec_load(a.spec);pkg=read(a.inputs);out=empty_output(a.output)
    assert torch.cuda.device_count()==1;budget_check(spec)
    tracker=CoTrackerReader(load(spec['assets']));rows=[]
    for item in pkg['rows']:
        if item['id'] not in spec['B1_probe']['row_ids']:continue
        v,t=input_arrays(item,spec);queries=np.array(spec['B1_probe']['initial_queries_xy'],np.float32)
        z=tracker.track(v,queries);dest=out/(item['id']+'.npz')
        np.savez_compressed(dest,**{k:x for k,x in z.items() if isinstance(x,np.ndarray)})
        valid=z['reader_valid'];assert valid.shape==(len(v),len(queries)) and not z['interpolated'].any()
        def render(i):
            im=v[i].copy()
            for j,col in enumerate([(0,255,0),(0,128,255)]):
                xy=z['raw_xy'][i,j]
                if np.isfinite(xy).all():
                    pt=tuple(np.rint(xy).astype(int))
                    cv2.circle(im,pt,4,col if valid[i,j] else (255,0,0),1)
                    cv2.putText(im,str(j)+' '+format(float(z['visibility_probability'][i,j]),'.2f'),
                                (pt[0]+4,pt[1]),cv2.FONT_HERSHEY_SIMPLEX,.3,col,1)
            return im
        pages=panel_pages(v,t,render,out,item['id'])
        cov=valid[1:].mean(axis=0).tolist()
        longest=[]
        for j in range(2):
            best=cur=0
            for x in valid[1:,j]:
                cur=0 if x else cur+1;best=max(best,cur)
            longest.append(best)
        rows.append({'id':item['id'],'raw':ref(dest),'expected_all_points':int(valid.size),'expected_future_points':int(valid[1:].size),
              'readable_future_points':int(valid[1:].sum()),'future_coverage_by_arm':cov,
              'longest_missing_run_by_arm':longest,'pages':pages,
              'coverage_gate':all(x>=spec['B1_probe']['future_coverage_gate_for_C1'] for x in cov),
              'same_material_semantic_review':'PENDING_AI_DIAGNOSTIC','B1_score':None,
              'score_status':'READOUT_PENDING_GT_MATERIAL_LABELS_NOT_QUALIFIED'})
    result={'pipeline_execution':'PASS','spec':ref(a.spec),'inputs':ref(a.inputs),'rows':rows,
           'C1_coverage_gate':all(r['coverage_gate'] for r in rows),'C1_semantic_gate':'PENDING_REVIEW',
           'old_stack_readout_not_rerun':True,'reader':'frozen_cotracker3-scaled-offline-raw-v1'}
    write(out/'result.json',result);return {'pipeline_execution':'PASS','result':ref(out/'result.json'),'coverage':[{k:v for k,v in r.items() if k in ['id','future_coverage_by_arm','coverage_gate']} for r in rows]}

def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','read','mask-pages','score','probe'])
    p.add_argument('--spec',required=True);p.add_argument('--output',required=True)
    p.add_argument('--inputs');p.add_argument('--reads');p.add_argument('--review');p.add_argument('--reader')
    a=p.parse_args()
    if a.command=='read':
        budget_check(spec_load(a.spec))
        from .readers import run
        result=run(a)
    else:result={'prepare':prepare,'mask-pages':mask_pages,'score':score,'probe':probe}[a.command](a)
    print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
