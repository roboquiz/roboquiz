"""Frozen formulas, complete registered denominators, independent pose recomputation."""
import argparse,csv
def mean_complete(values):
 return sum(values)/len(values) if values and all(v is not None for v in values) else None
from pathlib import Path
from .common import read,write,ref,checked

def score(c,manifest,out,ids=None):
 import numpy as np
 from acwm_eval.action_following_v2 import compare,independent_audit,summarize
 from acwm_eval.openloop_ab import pixel_metrics,jepa_similarity,motion_smoothness,subject_consistency
 out=Path(out);out.mkdir();m=read(manifest);expected=[r['id'] for r in c['cases'] if ids is None or r['id'] in ids]
 results=[];task_arrays={};task_gt_arrays={};features={}
 for sid in expected:
  paths=m['rows'][sid];p=read(checked(paths['prediction']));raw={key:np.load(checked(p[key]),mmap_mode='r') for key in ['GT','prediction']}
  ee=np.load(checked(p['actual_ee']));times=ee['time'];assert len(times)==p['N_frames']
  b=read(checked(paths['B1']));poses={key:np.load(checked(b['lanes'][key]['artifact']))['pose'] for key in ['GT','prediction']}
  stats,errors=compare(ee['pose'],poses['prediction'],times,times);independent_audit(ee['pose'],poses['prediction'],errors)
  gtstats,gterr=compare(ee['pose'],poses['GT'],times,times);independent_audit(ee['pose'],poses['GT'],gterr)
  relative,relerr=compare(poses['GT'],poses['prediction'],times,times);independent_audit(poses['GT'],poses['prediction'],relerr)
  epath=out/(sid+'_errors.npz');np.savez_compressed(epath,**errors)
  task=p['task'];task_arrays.setdefault(task,[]).append(errors);task_gt_arrays.setdefault(task,[]).append(gterr)
  row={'id':sid,'task':task,'B1_actual_EE':stats,'B1_reader_to_reader':relative,'GT_reader_error':gtstats,'errors':ref(epath),'N_frames':p['N_frames'],'N_available_future':p['N_available_future'],'input_status':p['input_status'],'A':{}}
  indices=c['metrics']['A_sample_rows'];views={'head':(slice(0,256),slice(0,320)),'left_wrist':(slice(256,384),slice(0,160)),'right_wrist':(slice(256,384),slice(160,320))}
  a_available=bool(np.load(checked(p['availability']))[indices].all());row['A_status']='COMPLETE' if a_available else 'UNAVAILABLE_INPUT'
  for view,(h,w) in views.items():
   g=raw['GT'][indices,h,w].copy();v=raw['prediction'][indices,h,w].copy()
   row['A'][view]=pixel_metrics(g,v,eta=c['metrics']['eta']) if a_available else None
  # Self control checks formula wiring without neural reruns or new scientific samples.
  g=raw['GT'][indices,:256].copy();v=raw['prediction'][indices,:256].copy();self_=pixel_metrics(g,g,eta=c['metrics']['eta']);assert self_['psnr']==100 and abs(self_['ssim']-1)<1e-12 and self_['mmse']==0
  for kind in ['A3','A4','A6']:
   r=read(checked(paths[kind]));values={}
   for lane,video in [('GT',g),('prediction',v)]:
    if r['lanes'][lane]['artifact'] is None:values[lane]=None;continue
    z=np.load(checked(r['lanes'][lane]['artifact']));details=r['lanes'][lane]['details']
    if kind=='A3':features.setdefault(task,{}).setdefault(lane,[]).append(z['feature']);values[lane]={'raw_norm':details['raw_norm']}
    elif kind=='A4':values[lane]=motion_smoothness(video,z['middle'])
    else:values[lane]=subject_consistency(z['features'],dynamic_degree=details['dynamic_degree'],gamma=c['metrics']['gamma'])
   row[kind]=values
  results.append(row);write(out/(sid+'.json'),row);print('SCORE_PASS',sid,flush=True)
 taskrows=[]
 keys=['position_mm','rotation_deg','position_valid','rotation_valid']
 for task in c['tasks']:
  rr=[r for r in results if r['task']==task]
  if not rr:continue
  joined={k:np.concatenate([a[k] for a in task_arrays[task]]) for k in keys};jgt={k:np.concatenate([a[k] for a in task_gt_arrays[task]]) for k in keys}
  t={'task':task,'N_registered':3 if ids is None else len(rr),'N_scored':len(rr),'B1':summarize(**joined),'GT_reader_error':summarize(**jgt),'A_views':{}}
  for view in views:
   vals=[r['A'][view] for r in rr]
   if any(v is None for v in vals):
    t['A_views'][view]={'A1_PSNR_dB':None,'A2_SSIM':None,'A5_MMSE':None,'status':'UNAVAILABLE_INPUT','N_registered':len(rr),'N_complete':sum(v is not None for v in vals)};continue
   t['A_views'][view]={'A1_PSNR_dB':float(np.mean([v['psnr'] for v in vals])),'A2_SSIM':float(np.mean([v['ssim'] for v in vals])),'A5_MMSE':sum(v['mmse_numerator'] for v in vals)/sum(v['mmse_denominator'] for v in vals)}
  f=features[task];t['A3']=jepa_similarity(f['prediction'],f['GT']) if len(rr)>=2 and len(f.get('prediction',[]))==len(rr) else {'status':'INSUFFICIENT_COMPLETE_INPUT','jepa_similarity':None,'N_registered':len(rr),'N_complete':len(f.get('prediction',[]))}
  for kind in ['A4','A6']:
   t[kind]={lane:{k:(float(np.mean([r[kind][lane][k] for r in rr])) if all(r[kind][lane] is not None for r in rr) else None) for k in (['score','interpolation_ssim'] if kind=='A4' else ['score','raw','dynamic_degree','gate'])} for lane in ['GT','prediction']}
  t['B1_position_MAE_mm']=float(np.mean(joined['position_mm'])) if joined['position_valid'].all() else None
  t['B1_rotation_MAE_deg']=float(np.mean(joined['rotation_deg'])) if joined['rotation_valid'].all() else None
  t['B1_observed_position_MAE_mm']=float(np.mean(joined['position_mm'][joined['position_valid']])) if joined['position_valid'].any() else None
  t['B1_observed_rotation_MAE_deg']=float(np.mean(joined['rotation_deg'][joined['rotation_valid']])) if joined['rotation_valid'].any() else None
  t['B1_position_coverage']=float(joined['position_valid'].mean());t['N_available_future']=sum(r['N_available_future'] for r in rr)
  taskrows.append(t)
 full=len(expected)==len(c['cases']);total=sum(r['B1_actual_EE']['N_arm_frames'] for r in results)
 assert len(results)==len(expected) and total==sum(2*(x['record']['frames']-1) for x in c['cases'] if x['id'] in expected)
 result={'pipeline_execution':'PASS','N_registered':len(expected),'N_scored':len(results),'N_future_arm_frames':total,'visual_gate_filtering':False,'independent_SciPy_audit':'PASS','task_rows':taskrows,'rows':results,'A_scope':c['metrics']['A_scope'],'evidence_scope':'cross-task engineering and reader-based model errors; not generated-domain reader validation; GT-reconditioned32 forecasts, not episode-open-loop','A3_limit':'3 episodes/task, same demo families possible, unbiased similarity can exceed1; no stable ranking claim','input_manifest':ref(manifest)}
 write(out/'result.json',result)
 fields=['task','N','B1_pos_mm','B1_rot_deg','left_pos_mm','right_pos_mm','A1_PSNR','A2_SSIM','A3_JEPA','A4_smooth','A5_MMSE','A6_consistency','A6_raw','A6_motion_weight','GT_reader_pos_mm','B1_observed_pos_mm','B1_observed_rot_deg','B1_coverage']
 with (out/'scores.csv').open('w') as f:
  w=csv.writer(f);w.writerow(fields)
  for t in taskrows:
   arms=t['B1']['arms'];gt=t['GT_reader_error']['arms'];av=t['A_views']['head'];vals=[t['task'],t['N_scored'],t['B1_position_MAE_mm'],t['B1_rotation_MAE_deg'],arms['left']['position']['all_frame_metrics']['MAE_mm'],arms['right']['position']['all_frame_metrics']['MAE_mm'],av['A1_PSNR_dB'],av['A2_SSIM'],t['A3']['jepa_similarity'],t['A4']['prediction']['score'],av['A5_MMSE'],t['A6']['prediction']['score'],t['A6']['prediction']['raw'],t['A6']['prediction']['gate'],np.mean([gt[a]['position']['all_frame_metrics']['MAE_mm'] for a in ['left','right']]),t['B1_observed_position_MAE_mm'],t['B1_observed_rotation_MAE_deg'],t['B1_position_coverage']];w.writerow(vals)
 print({'pipeline_execution':'PASS','samples':len(results),'arm_frames':total})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--manifest',required=True);p.add_argument('--output',required=True);p.add_argument('--ids',nargs='+');a=p.parse_args();score(read(a.config),a.manifest,a.output,a.ids)
