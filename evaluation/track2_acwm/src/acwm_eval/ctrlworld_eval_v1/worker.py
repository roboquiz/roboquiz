"""Serial subprocess stages per allocated GPU; readers never share import state."""
import argparse,os,subprocess,sys
from pathlib import Path
from .common import read,write,ref

def execute(config,inputs,ids,kind,out):
 c=read(config);out=Path(out);out.mkdir(parents=True);base=["--config",config,"--ids",*ids];statuses=[]
 stages=['predict','B1','A3','A4','A6'] if kind=='pilot' else ['predict'] if kind=='predict' else ['B1','A3','A4','A6']
 for step in stages:
  dest=out/step
  if step=='predict':cmd=[c['ctrl_python'],'-m','acwm_eval.ctrlworld_eval_v1.predict',*base,'--inputs',inputs,'--output',str(dest)]
  else:cmd=[c['metric_python'],'-m','acwm_eval.ctrlworld_eval_v1.readers',*base,'--reader',step,'--output',str(dest)]
  code=subprocess.run(cmd).returncode;statuses.append({'stage':step,'exit':code,'result':ref(dest/'result.json') if (dest/'result.json').exists() else None})
  write(out/'progress.json',{'stages':statuses})
  if code:break
 ok=len(statuses)==len(stages) and all(s['exit']==0 for s in statuses)
 write(out/'result.json',{'pipeline_execution':'PASS' if ok else 'FAIL','ids':ids,'kind':kind,'stages':statuses});assert ok
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--inputs',required=True);p.add_argument('--ids',nargs='+',required=True);p.add_argument('--kind',choices=['pilot','predict','read'],required=True);p.add_argument('--output',required=True);a=p.parse_args();execute(a.config,a.inputs,a.ids,a.kind,a.output)
