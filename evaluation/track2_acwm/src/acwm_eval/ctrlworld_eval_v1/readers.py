"""RGB-only readers; no gate or privileged state is supplied to neural readers."""
import argparse,sys,time,traceback
from pathlib import Path
from .common import read,write,sha,ref,checked

def run(c,ids,kind,out):
 import numpy as np,torch
 assert torch.cuda.device_count()==1;torch.set_num_threads(2);out=Path(out);out.mkdir(parents=True);results=[]
 if kind=='B1':
  assert sha(c['anypos_checkpoint'])==c['anypos_sha256'];sys.path.insert(0,c['anypos_upstream'])
  from acwm_eval.anypos_frozen_loader_v1 import load_anypos
  torch.manual_seed(2027)
  net,load_audit=load_anypos(c);write(out/'B1_load.json',load_audit)
  rot=[3,4,5,6,7,8,12,13,14,15,16,17]
  assert torch.equal(net.train_mean[rot],torch.zeros(12)) and torch.equal(net.train_std[rot],torch.ones(12));net.cuda().eval()
  mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None];std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
 else:
  from acwm_eval.openloop_readers import JepaReader,VFIReader,DinoReader,DynamicRaftReader
  assets=read(c['assets_config']);arena=assets['sources']['worldarena']['root']
  if kind=='A3':reader=JepaReader(assets)
  elif kind=='A4':reader=VFIReader(assets,arena)
  elif kind=='A6':reader=(DinoReader(assets),DynamicRaftReader(assets,arena))
  else:raise ValueError(kind)
 for sid in ids:
  begin=time.time();dest=out/sid;dest.mkdir()
  try:
   p=read(Path(c['output_root'])/'predictions'/sid/'result.json');assert p['pipeline_execution']=='PASS' and p['checkpoint_sha256']==c['checkpoint_model_sha256']
   rec={'id':sid,'task':p['task'],'reader':kind,'source_result':ref(Path(c['output_root'])/'predictions'/sid/'result.json'),'lanes':{}}
   if kind=='B1':rec['reader_load']=ref(out/'B1_load.json')
   for lane,key in [('GT','GT'),('prediction','prediction')]:
    frames=np.load(checked(p[key]),mmap_mode='r')
    if kind=='B1':
     available=np.load(checked(p['availability'])) if lane=='prediction' else np.ones(len(frames),bool)
     rows=np.flatnonzero(available);pose=np.full((len(frames),18),np.nan,np.float32)
     with torch.inference_mode():
      for start in range(0,len(rows),4):
       ix=rows[start:start+4];x=torch.from_numpy(frames[ix,:256].copy()).cuda().float().permute(0,3,1,2)/255
       x=torch.nn.functional.interpolate(x,size=(518,518),mode='bilinear',align_corners=False,antialias=True)
       with torch.autocast('cuda',dtype=torch.bfloat16):y=net((x-mean)/std)
       pose[ix]=y.float().cpu().numpy()
     arrays={'pose':pose,'available':available};assert arrays['pose'].shape==(p['N_frames'],18)
     details={'nonfinite_components':int((~np.isfinite(arrays['pose'])).sum()),'rows':rows.tolist(),'N_missing_input':int((~available).sum())}
    else:
     if lane=='prediction' and not np.load(checked(p['availability']))[c['metrics']['A_sample_rows']].all():
      rec['lanes'][lane]={'status':'UNAVAILABLE_INPUT','reason':'A window contains unpredicted frames due to invalid commands','artifact':None,'input':p[key]};continue
     v=frames[c['metrics']['A_sample_rows'],:256].copy()
     if kind=='A3':
      r=reader.extract(v);arrays={k:x for k,x in r.items() if isinstance(x,np.ndarray)};details={k:x for k,x in r.items() if not isinstance(x,np.ndarray)}
     elif kind=='A4':arrays={'middle':reader.reconstruct(v)};details={}
     else:arrays={'features':reader[0].extract(v)};details=reader[1].measure(v,fps=1/c['metrics']['A_physical_dt'])
     assert all(np.isfinite(x).all() for x in arrays.values())
    fn=dest/(lane+'.npz');np.savez_compressed(fn,**arrays);rec['lanes'][lane]={'artifact':ref(fn),'details':details,'input':p[key]}
   rec.update(pipeline_execution='PASS',seconds=time.time()-begin);write(dest/'result.json',rec);results.append({'id':sid,'result':ref(dest/'result.json'),'pipeline_execution':'PASS'});print('READER_PASS',kind,sid,flush=True)
  except Exception as e:
   write(dest/'failure.json',{'error':repr(e),'traceback':traceback.format_exc()});results.append({'id':sid,'pipeline_execution':'FAIL','reason':repr(e)});print('READER_FAIL',kind,sid,repr(e),flush=True)
 ok=len(results)==len(ids) and all(x['pipeline_execution']=='PASS' for x in results)
 write(out/'result.json',{'pipeline_execution':'PASS' if ok else 'FAIL','reader':kind,'N_registered':len(ids),'rows':results,'N_pass':sum(x['pipeline_execution']=='PASS' for x in results)})
 assert ok
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--ids',nargs='+',required=True);p.add_argument('--reader',choices=['B1','A3','A4','A6'],required=True);p.add_argument('--output',required=True);a=p.parse_args();run(read(a.config),a.ids,a.reader,a.output)
