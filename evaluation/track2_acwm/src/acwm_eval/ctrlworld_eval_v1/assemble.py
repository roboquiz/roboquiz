"""Resolve explicit completed worker artifacts; never select attempts by score."""
import argparse
from pathlib import Path
from .common import read,write,ref,checked

def assemble(config,workers,output,ids):
 import numpy as np
 c=read(config);expected=[r['id'] for r in c['cases'] if not ids or r['id'] in ids];rows={s:{} for s in expected}
 for s in expected:
  p=Path(c['output_root'])/'predictions'/s/'result.json';r=read(p);assert r['pipeline_execution']=='PASS';rows[s]['prediction']=ref(p)
  assert r['checkpoint_sha256']==c['checkpoint_model_sha256']
  for key in ['GT','prediction','availability','actual_ee','comparison','overview']:checked(r[key])
  av=np.load(checked(r['availability']));gt=np.load(checked(r['GT']),mmap_mode='r');pred=np.load(checked(r['prediction']),mmap_mode='r');n=r['N_frames']
  assert gt.shape==pred.shape==(n,384,320,3) and gt.dtype==pred.dtype==np.uint8
  assert av.shape==(n,) and av.dtype==bool and av[0];np.testing.assert_array_equal(gt[0],pred[0])
  kept=[]
  for seg in r['segments']:
   start=seg['start'];assert seg['history_rows']==[max(0,start-i*5) for i in range(6,0,-1)]+[start]
   assert seg['command_rows']==list(range(start,start+32)) and seg['target_rows']==list(range(start+1,start+33))
   assert not seg['future_GT_in_model_input'] and seg['GT_reconditioned'] and seg['seed']==0 and seg['denoise_steps']==25
   kept.extend(seg['kept_target_rows'])
  assert kept==(np.flatnonzero(av[1:])+1).tolist() and len(kept)==r['N_available_future']
  checked(r['source_input'])
  for key in ['B1','A3','A4','A6']:
   found=[Path(w)/key/s/'result.json' for w in workers if (Path(w)/key/s/'result.json').exists()]
   assert len(found)==1,(s,key,'expected one explicit readout',found)
   rr=read(found[0]);assert rr['pipeline_execution']=='PASS' and rr['id']==s and rr['reader']==key
   assert rr['source_result']==rows[s]['prediction']
   for lane in rr['lanes'].values():
    if lane.get('artifact'):checked(lane['artifact'])
   rows[s][key]=ref(found[0])
 write(Path(output),{'pipeline_execution':'PASS','N_registered':len(expected),'rows':rows,'workers':workers,'config':ref(config)})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--workers',nargs='+',required=True);p.add_argument('--output',required=True);p.add_argument('--ids',nargs='*');a=p.parse_args();assemble(a.config,a.workers,a.output,a.ids)
