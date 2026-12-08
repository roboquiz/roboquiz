import os
"""Fixed fresh-v4 pose diagnostic for all six corrected-scale videos; no gate filtering."""
import argparse,sys,json,subprocess
from pathlib import Path
import numpy as np
from acwm_eval.visual_gate_v1.common import read,write,sha,rgb
from acwm_eval.visual_gate_v1.trajectory import differences
from acwm_eval.visual_gate_v1.anypos import EXPECTED

def inputs(config):
 c=read(config)
 for p,h in c["hashes"].items():assert sha(p)==h,p
 base=read(c["base_config"]);f=read(c["freeze"])
 for p,h in f["source_sha256"].items():assert sha(p)==h,p
 assert sha(base["anypos_checkpoint"])==EXPECTED
 up=base["anypos_upstream"]
 assert subprocess.check_output(["git","-C",up["path"],"rev-parse","HEAD"],text=True).strip()==up["commit"]
 assert not subprocess.check_output(["git","-C",up["path"],"status","--porcelain","--untracked-files=no"],text=True).strip()
 old=read(c["old_readouts"]);assert old["checkpoint_sha256"]==EXPECTED
 pred=read(c["predictions"]);assert pred["N_registered"]==pred["N_completed"]==6
 rows=[r for r in base["cohort"] if r["lane"]=="reference"]
 for r in pred["rows"]:
  rows.append({"id":r["identity"],"group":r["group"],"seed":r["seed"],"source_array":r["prediction"],"file_sha256":r["prediction_sha256"],"shape":[49,256,320,3],"physical_time":r["physical_time"],"lane":"prediction"})
 assert len(rows)==9
 for r in rows:rgb(r)
 return c,base,old,rows

def infer(config):
 import torch
 c,base,old,rows=inputs(config);out=Path(c["inference_output"]);out.mkdir();poses={}
 for r in rows[:3]:
  rec=old["readouts"][r["id"]];assert rec["source_sha256"]==r["file_sha256"] and sha(rec["path"])==rec["sha256"]
  z=np.load(rec["path"]);assert z["pose"].shape==(49,18) and np.array_equal(z["time"],r["physical_time"])
  poses[r["id"]]={**rec,"reused":True}
 assert torch.cuda.device_count()==1
 sys.path.insert(0,base["anypos_upstream"]["path"])
 from idm.idm import IDM
 torch.manual_seed(2027)
 net=IDM(model_name="dino",dinov2_name=(os.environ.get("ROBOQUIZ_DINOV2_DIR") or os.environ.get("ROBOEXAM_DINOV2_DIR", "facebook/dinov2-with-registers-base")),freeze_dinov2=False,output_dim=18)
 state=torch.load(base["anypos_checkpoint"],map_location="cpu",weights_only=False);net.load_state_dict(state["model_state_dict"],strict=True)
 rot=[3,4,5,6,7,8,12,13,14,15,16,17]
 assert torch.equal(net.train_mean[rot],torch.zeros(12)) and torch.equal(net.train_std[rot],torch.ones(12))
 net.cuda().eval()
 mean=torch.tensor([.485,.456,.406],device="cuda")[None,:,None,None];std=torch.tensor([.229,.224,.225],device="cuda")[None,:,None,None]
 with torch.inference_mode():
  for r in rows[3:]:
   frames,t=rgb(r);values=[]
   for start in range(0,len(frames),4):
    x=torch.from_numpy(frames[start:start+4].copy()).cuda().float().permute(0,3,1,2)/255
    x=torch.nn.functional.interpolate(x,size=(518,518),mode="bilinear",align_corners=False,antialias=True)
    with torch.autocast("cuda",dtype=torch.bfloat16):y=net((x-mean)/std)
    values.append(y.float().cpu().numpy())
   y=np.concatenate(values);assert y.shape==(49,18)
   dest=out/(r["id"]+".npz");np.savez_compressed(dest,pose=y,time=t)
   poses[r["id"]]={"path":str(dest),"sha256":sha(dest),"source_sha256":r["file_sha256"],"frames":49,"reused":False,"gate":"NOT_RUN"}
 pairs=[]
 for r in rows[3:]:
  gt=r["group"]+"_reference";a=np.load(poses[gt]["path"]);b=np.load(poses[r["id"]]["path"])
  assert np.array_equal(a["time"],b["time"])
  stats,d,ang,valid=differences(a["pose"][1:],b["pose"][1:])
  dest=out/(r["id"]+"_diff.npz");np.savez_compressed(dest,position_m=d,rotation_deg=ang,valid=valid,time=a["time"][1:])
  pairs.append({"id":r["id"],"group":r["group"],"seed":r["seed"],"reference":gt,"status":"UNGATED_DIAGNOSTIC","result":stats,"diff_path":str(dest),"diff_sha256":sha(dest)})
 inputs(config)
 write(out/"result.json",{"pipeline_execution":"PASS","checkpoint_sha256":EXPECTED,"N_unique_videos":9,"N_new_videos":6,"N_reused_GT":3,"N_pairs":6,"N_future_arm_frames":576,"formal_B1_qualified":False,"new_predictions_gate_status":"NOT_RUN","readouts":poses,"pairs":pairs,"rows":rows})
 print(json.dumps({"pipeline_execution":"PASS","N_pairs":6}))

def deliver(config):
 import matplotlib
 matplotlib.use("Agg")
 import matplotlib.pyplot as plt
 from PIL import Image,ImageDraw
 from acwm_eval.anypos_diagnostic_v1.delivery import encode_frames,audit_pose
 c,base,old,rows=inputs(config);out=Path(c["delivery_output"]);out.mkdir()
 result=read(Path(c["inference_output"])/"result.json");assert result["N_pairs"]==6
 poses={};videos={};sources=dict(c["hashes"])
 for r in rows:
  z=result["readouts"][r["id"]];assert sha(z["path"])==z["sha256"];sources[z["path"]]=z["sha256"]
  poses[r["id"]]=np.load(z["path"])["pose"];videos[r["id"]]=rgb(r)[0]
 oracle={}
 for p in c["oracle_results"]:
  for i,v in read(p)["rows"].items():
   z=np.load(Path(p).parent/(i+".npz"))
   assert np.array_equal(z["predicted_pose"],poses[i]);oracle[i]=z["actual_pose"]
   sources[str(Path(p).parent/(i+".npz"))]=sha(Path(p).parent/(i+".npz"))
 summaries=[]
 for p in result["pairs"]:
  assert sha(p["diff_path"])==p["diff_sha256"];sources[p["diff_path"]]=p["diff_sha256"]
  a=poses[p["reference"]][1:];b=poses[p["id"]][1:]
  if p["result"]["invalid_arm_frames"]==0:audit_pose(a,b,p["result"])
  else:raise ValueError("invalid pose frames require explicit audit handling; no dropped denominator")
  summaries.append({"id":p["id"],"group":p["group"],"seed":p["seed"],**p["result"]})
 t=np.array(rows[0]["physical_time"]);allmedia=[]
 # A single synchronized six-video overview, using source arrays, no re-encoding inference.
 order=[next(r["id"] for r in rows[3:] if r["group"]==g and r["seed"]==s) for g in ["001","002","004"] for s in [2027,2028]]
 gridframes=[]
 for f in range(49):
  im=Image.new("RGB",(640,864),"white");draw=ImageDraw.Draw(im)
  for j,i in enumerate(order):
   x=(j%2)*320;y=(j//2)*288
   im.paste(Image.fromarray(videos[i][f]),(x,y+32));draw.text((x+4,y+3),f"{i.split('_scale20_')[1]} | {t[f]:.2f}s",fill="black")
  gridframes.append(np.asarray(im))
  if f in [0,8,24,48]:im.save(out/f"six_predictions_frame{f:02d}.jpg",quality=93)
 allmedia.append(encode_frames(gridframes,out/"six_predictions.mp4",1/.24))
 for g in ["001","002","004"]:
  ids=[g+"_reference"]+[i for i in order if "_"+g+"_" in i]
  fig=plt.figure(figsize=(12,9.6),dpi=100);gs=fig.add_gridspec(4,6,height_ratios=[2,1,1,1],hspace=.48)
  ims=[];cursors=[]
  for j,i in enumerate(ids):
   ax=fig.add_subplot(gs[0,2*j:2*j+2]);ims.append(ax.imshow(videos[i][0]));ax.axis("off");ax.set_title(["GT","new seed2027","new seed2028"][j])
  for xyz in range(3):
   for arm in range(2):
    ax=fig.add_subplot(gs[xyz+1,3*arm:3*arm+3]);dim=arm*9+xyz
    ax.plot(t,oracle[ids[0]][:,dim]*1000,color="gray",ls=":",label="actual GT")
    for j,i in enumerate(ids):ax.plot(t,poses[i][:,dim]*1000,color=["#2876b7","#db6646","#319955"][j],label=["AnyPos GT","AnyPos seed2027","AnyPos seed2028"][j])
    ax.set_ylabel(("L " if arm==0 else "R ")+"XYZ"[xyz]+" (mm)");ax.set_xlabel("Physical time (s)");ax.grid(alpha=.2)
    cursors.append(ax.axvline(0,color="black",alpha=.5))
    if xyz==0:ax.legend(fontsize=7)
  title=fig.suptitle(g+" | UNGATED RGB-only AnyPos diagnostic; not qualified B1")
  mov=[]
  for f in range(49):
   for j,i in enumerate(ids):ims[j].set_data(videos[i][f])
   for ln in cursors:ln.set_xdata([t[f],t[f]])
   title.set_text(g+f" | t={t[f]:.2f}s | ungated AnyPos, not qualified B1")
   fig.canvas.draw();mov.append(np.asarray(fig.canvas.buffer_rgba())[...,:3].copy())
  fig.savefig(out/(g+"_trajectory.png"));plt.close(fig)
  allmedia.append(encode_frames(mov,out/(g+"_trajectory.mp4"),1/.24))
 for p,h in sources.items():assert sha(p)==h,p
 lines=["# 六条新预测的 AnyPos 诊断","","旧 GT 的 AnyPos 和实际 EE 读数复用；六条新预测全部保留，不以 gate 筛选。曲线差异包含 reader 误差，不是正式 B1。","","|组/seed|左位置 MAE mm|右位置 MAE mm|左旋转 MAE 度|右旋转 MAE 度|","|---|---:|---:|---:|---:|"]
 for s in summaries:
  a=s["arms"];lines.append(f'|{s["group"]}/{s["seed"]}|{a["left"]["position_MAE_mm"]:.2f}|{a["right"]["position_MAE_mm"]:.2f}|{a["left"]["rotation_MAE_deg"]:.2f}|{a["right"]["rotation_MAE_deg"]:.2f}|')
 lines+=["",f"![六条新预测同步总览]({out}/six_predictions.mp4)"]
 for g in ["001","002","004"]:lines+=["",f"## {g}：GT 与两个新 seed","",f"![同步轨迹]({out}/{g}_trajectory.mp4)"]
 (out/"preview.md").write_text("\n".join(lines)+"\n")
 write(out/"result.json",{"pipeline_execution":"PASS","N_pairs":6,"N_future_arm_frames":576,"independent_SciPy_audit":"PASS","formal_B1_qualified":False,"pairs":summaries,"media":allmedia,"sources":sources,"outputs":{str(p):sha(p) for p in out.iterdir() if p.is_file()}})
 print(json.dumps({"pipeline_execution":"PASS","N_pairs":6}))
def main():
 p=argparse.ArgumentParser();p.add_argument("mode",choices=["infer","deliver"]);p.add_argument("--config",required=True);a=p.parse_args()
 (infer if a.mode=="infer" else deliver)(a.config)
