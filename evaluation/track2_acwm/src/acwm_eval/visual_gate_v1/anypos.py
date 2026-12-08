import os
"""Fixed fresh-v4 AnyPos on original RGBs admitted by all four gates."""
import argparse,sys
from pathlib import Path
import numpy as np
import torch
from .common import read,write,sha,rgb
from .trajectory import differences
EXPECTED="c1c1e01a420c7dde7254ec9612d96f0deeb70c6e6bc1f35c99e8cf2f58c9e5e7"
def main():
 p=argparse.ArgumentParser()
 for n in ["config","decisions","output"]:p.add_argument("--"+n,required=True)
 p.add_argument("--additional-decisions");a=p.parse_args();c=read(a.config);out=Path(a.output);out.mkdir()
 ds=read(a.decisions);rows=ds["rows"]
 if a.additional_decisions:
  other=read(a.additional_decisions);assert other["freeze_sha256"]==ds["freeze_sha256"];rows+=other["rows"]
 decisions={r["id"]:r for r in rows if not r["synthetic"]}
 assert set(decisions)=={r["id"] for r in c["cohort"]}
 passed=[r for r in c["cohort"] if decisions[r["id"]]["overall"]=="PASS"]
 assert sha(c["anypos_checkpoint"])==EXPECTED
 poses={}
 if passed:
  import os; sys.path.insert(0, (os.environ.get("ROBOQUIZ_ANYPOS_REPO") or os.environ.get("ROBOEXAM_ANYPOS_REPO", "./third_party/AnyPos")))
  from idm.idm import IDM
  torch.manual_seed(2027)
  net=IDM(model_name="dino",dinov2_name=(os.environ.get("ROBOQUIZ_DINOV2_DIR") or os.environ.get("ROBOEXAM_DINOV2_DIR", "facebook/dinov2-with-registers-base")),freeze_dinov2=False,output_dim=18)
  state=torch.load(c["anypos_checkpoint"],map_location="cpu",weights_only=False)
  net.load_state_dict(state["model_state_dict"],strict=True)
  rot=[3,4,5,6,7,8,12,13,14,15,16,17]
  assert torch.equal(net.train_mean[rot],torch.zeros(12)) and torch.equal(net.train_std[rot],torch.ones(12))
  net.cuda().eval()
  mean=torch.tensor([.485,.456,.406],device="cuda")[None,:,None,None]
  std=torch.tensor([.229,.224,.225],device="cuda")[None,:,None,None]
  with torch.inference_mode():
   for row in passed:
    frames,t=rgb(row);values=[]
    for start in range(0,len(frames),4):
     x=torch.from_numpy(frames[start:start+4].copy()).cuda().float().permute(0,3,1,2)/255
     x=torch.nn.functional.interpolate(x,size=(518,518),mode="bilinear",align_corners=False,antialias=True)
     with torch.autocast("cuda",dtype=torch.bfloat16):y=net((x-mean)/std)
     values.append(y.float().cpu().numpy())
    y=np.concatenate(values);assert y.shape==(len(t),18)
    dest=out/(row["id"]+".npz");np.savez_compressed(dest,pose=y,time=t)
    poses[row["id"]]={"path":str(dest),"sha256":sha(dest),"source_sha256":row["file_sha256"],"gate":"PASS","frames":len(t)}
 pairs=[]
 for group in sorted({r["group"] for r in c["cohort"]}):
  ids=[group+"_reference",group+"_prediction"]
  rec={"group":group,"reference_gate":decisions[ids[0]]["overall"],"prediction_gate":decisions[ids[1]]["overall"],"result":None}
  if all(i in poses for i in ids):
   u,v=[np.load(poses[i]["path"]) for i in ids];assert np.array_equal(u["time"],v["time"])
   stats,d,ang,valid=differences(u["pose"][1:],v["pose"][1:])
   np.savez_compressed(out/(group+"_diff.npz"),position_m=d,rotation_deg=ang,valid=valid,time=u["time"][1:])
   rec.update(status="CONDITIONAL_READER_TO_READER",result=stats)
  else:rec.update(status="NOT_EVALUABLE",reason="four-gate PASS required on both original clips")
  pairs.append(rec)
 controls={}
 for i,pred in poses.items():
  if i.endswith("_reference"):
   y=np.load(pred["path"])["pose"][1:];stats,_,_,_=differences(y,y)
   controls[i]={"role":"GT self-pair numerical engineering control, not ACWM score","result":stats}
 write(out/"result.json",{"pipeline_execution":"PASS","checkpoint_sha256":EXPECTED,"freeze_sha256":ds["freeze_sha256"],"N_pairs_all":len(pairs),"N_pairs_evaluable":sum(r["result"] is not None for r in pairs),"pairs":pairs,"readouts":poses,"controls":controls,"raw_gate_conditioning_only":True,"gate_qualification":ds["qualification"],"formal_B1_qualification":False,"limitations":["stack_bowls AnyPos GT task-level threshold previously not passed","visual gates do not prove pose accuracy","conditional errors are not an all-cohort score"],"definition":{"future_frames_only":True,"rotation":"raw columns 1/2; Gram-Schmidt; SO3 geodesic","primary":"same physical timestamp","NDTW":"mean arms (Euclidean/.1m + angle/pi), min monotonic DP, /max lengths; diagnostic only"}})
if __name__=="__main__":main()
