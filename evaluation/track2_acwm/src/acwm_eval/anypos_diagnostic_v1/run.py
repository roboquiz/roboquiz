import os
"""Unconditional, user-authorized diagnostic; never changes gate decisions."""
import argparse,sys,subprocess
from pathlib import Path
import numpy as np
from acwm_eval.visual_gate_v1.common import read,write,sha,rgb
from acwm_eval.visual_gate_v1.trajectory import differences
from acwm_eval.visual_gate_v1.anypos import EXPECTED

def checked_config(path):
 c=read(path)
 for p,h in {**c["input_sha256"],**c["source_sha256"]}.items():assert sha(p)==h,p
 base=read(c["base_config"]);f=read(c["freeze"])
 for p,h in f["source_sha256"].items():assert sha(p)==h,p
 assert sha(base["anypos_checkpoint"])==EXPECTED
 for row in base["cohort"]:rgb(row)
 up=base["anypos_upstream"]
 assert subprocess.check_output(["git","-C",up["path"],"rev-parse","HEAD"],text=True).strip()==up["commit"]
 assert not subprocess.check_output(["git","-C",up["path"],"status","--porcelain","--untracked-files=no"],text=True).strip()
 return c,base

def infer(path,output):
 import torch
 c,base=checked_config(path);out=Path(output);out.mkdir()
 decisions={}
 for p in c["decisions"]:
  for r in read(p)["rows"]:
   if not r["synthetic"]:decisions[r["id"]]=r
 assert set(decisions)=={r["id"] for r in base["cohort"]}
 old=read(c["reuse_anypos"]);poses={}
 assert old["checkpoint_sha256"]==EXPECTED
 todo=[]
 for row in base["cohort"]:
  i=row["id"];o=old["readouts"].get(i)
  if o:
   assert sha(o["path"])==o["sha256"] and o["source_sha256"]==row["file_sha256"]
   z=np.load(o["path"]);assert z["pose"].shape==(49,18) and np.array_equal(z["time"],row["physical_time"])
   poses[i]={**o,"reused":True,"gate":decisions[i]["overall"]}
  else:todo.append(row)
 assert {r["id"] for r in todo}==set(c["infer_ids"])
 if todo:
  sys.path.insert(0,base["anypos_upstream"]["path"])
  from idm.idm import IDM
  torch.manual_seed(2027)
  net=IDM(model_name="dino",dinov2_name=(os.environ.get("ROBOQUIZ_DINOV2_DIR") or os.environ.get("ROBOEXAM_DINOV2_DIR", "facebook/dinov2-with-registers-base")),freeze_dinov2=False,output_dim=18)
  state=torch.load(base["anypos_checkpoint"],map_location="cpu",weights_only=False)
  net.load_state_dict(state["model_state_dict"],strict=True)
  rot=[3,4,5,6,7,8,12,13,14,15,16,17]
  assert torch.equal(net.train_mean[rot],torch.zeros(12)) and torch.equal(net.train_std[rot],torch.ones(12))
  net.cuda().eval()
  mean=torch.tensor([.485,.456,.406],device="cuda")[None,:,None,None]
  std=torch.tensor([.229,.224,.225],device="cuda")[None,:,None,None]
  with torch.inference_mode():
   for row in todo:
    frames,t=rgb(row);values=[]
    for start in range(0,len(frames),4):
     x=torch.from_numpy(frames[start:start+4].copy()).cuda().float().permute(0,3,1,2)/255
     x=torch.nn.functional.interpolate(x,size=(518,518),mode="bilinear",align_corners=False,antialias=True)
     with torch.autocast("cuda",dtype=torch.bfloat16):y=net((x-mean)/std)
     values.append(y.float().cpu().numpy())
    y=np.concatenate(values);assert y.shape==(len(t),18)
    dest=out/(row["id"]+".npz");np.savez_compressed(dest,pose=y,time=t)
    poses[row["id"]]={"path":str(dest),"sha256":sha(dest),"source_sha256":row["file_sha256"],"gate":decisions[row["id"]]["overall"],"frames":len(t),"reused":False}
 pairs=[]
 for group in sorted({r["group"] for r in base["cohort"]}):
  ids=[group+"_reference",group+"_prediction"];u,v=[np.load(poses[i]["path"]) for i in ids]
  assert np.array_equal(u["time"],v["time"])
  stats,d,ang,valid=differences(u["pose"][1:],v["pose"][1:])
  dest=out/(group+"_diff.npz")
  np.savez_compressed(dest,position_m=d,rotation_deg=ang,valid=valid,time=u["time"][1:])
  pairs.append({"group":group,"reference_gate":decisions[ids[0]]["overall"],"prediction_gate":decisions[ids[1]]["overall"],"status":"UNGATED_DIAGNOSTIC_ONLY","result":stats,"diff_path":str(dest),"diff_sha256":sha(dest)})
 result={"pipeline_execution":"PASS","mode":"USER_AUTHORIZED_UNGATED_DIAGNOSTIC","checkpoint_sha256":EXPECTED,"freeze_sha256":sha(c["freeze"]),"N_videos_all":6,"N_pairs_all":3,"N_pairs_diagnostic":len(pairs),"N_formal_eligible_pairs":old["N_pairs_evaluable"],"formal_B1_qualification":False,"readouts":poses,"pairs":pairs,"input_sha256":c["input_sha256"],"limitations":["Ungated reader-to-reader differences include model mismatch and reader errors; not a qualified action-following score.","Finite output is not evidence of visible/correct end-effector identity.","Heldout004 already used; no tuning or new independent validation claim."]}
 assert len(poses)==6 and len(pairs)==3
 write(out/"new_gt_readouts.json",{"readouts":{i:v for i,v in poses.items() if i.endswith("_reference") and not v["reused"]}})
 write(out/"result.json",result)

def main():
 p=argparse.ArgumentParser()
 p.add_argument("stage",choices=["infer","deliver"]);p.add_argument("--config",required=True);p.add_argument("--output",required=True)
 p.add_argument("--readouts");p.add_argument("--new-oracle")
 a=p.parse_args()
 if a.stage=="infer":infer(a.config,a.output)
 else:
  from .delivery import deliver
  deliver(a.config,a.readouts,a.new_oracle,a.output)
if __name__=="__main__":main()
