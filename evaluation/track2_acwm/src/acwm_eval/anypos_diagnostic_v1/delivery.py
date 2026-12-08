"""Read-only evidence, independent pose audit, synchronized RGB/trajectory movies."""
import subprocess
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation
from PIL import Image,ImageDraw
from acwm_eval.visual_gate_v1.common import read,write,sha,rgb
from .run import checked_config

def audit_pose(a,b,stats):
 a=np.asarray(a,np.float64).reshape(-1,2,9);b=np.asarray(b,np.float64).reshape(-1,2,9)
 def mat(z):
  x=z[...,3:6];x=x/np.linalg.norm(x,axis=-1,keepdims=True)
  y=z[...,6:9]-(z[...,6:9]*x).sum(-1,keepdims=True)*x
  y=y/np.linalg.norm(y,axis=-1,keepdims=True)
  return np.stack([x,y,np.cross(x,y)],-1)
 ra,rb=mat(a),mat(b);d=np.linalg.norm(a[...,:3]-b[...,:3],axis=-1)*1000
 ang=np.degrees(Rotation.from_matrix((ra.swapaxes(-2,-1)@rb).reshape(-1,3,3)).magnitude()).reshape(-1,2)
 assert np.isfinite(d).all() and np.isfinite(ang).all()
 assert stats["N_arm_frames"]==d.size and stats["invalid_arm_frames"]==0
 for j,arm in enumerate(["left","right"]):
  vals={"position_MAE_mm":d[:,j].mean(),"position_RMSE_mm":np.sqrt((d[:,j]**2).mean()),"position_P95_mm":np.quantile(d[:,j],.95),"rotation_MAE_deg":ang[:,j].mean(),"rotation_P95_deg":np.quantile(ang[:,j],.95)}
  for k,v in vals.items():assert np.isclose(v,stats["arms"][arm][k],atol=1e-7,rtol=1e-9),(arm,k,v)
 return d,ang

def encode_frames(frames,path,fps):
 h,w=frames[0].shape[:2]
 with open(str(path)+".ffmpeg.log","wb") as log:
  proc=subprocess.Popen(["ffmpeg","-hide_banner","-loglevel","error","-n","-f","rawvideo","-pix_fmt","rgb24","-s",f"{w}x{h}","-r",str(fps),"-i","-","-an","-c:v","libx264","-preset","fast","-crf","19","-pix_fmt","yuv420p","-movflags","+faststart",str(path)],stdin=subprocess.PIPE,stderr=log)
  for f in frames:proc.stdin.write(np.ascontiguousarray(f).tobytes())
  proc.stdin.close();assert proc.wait()==0
 meta=__import__("json").loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0","-show_entries","stream=nb_read_frames,width,height","-of","json",str(path)]))
 assert int(meta["streams"][0]["nb_read_frames"])==49
 return {"path":str(path),"sha256":sha(path),"frames":49,"fps":fps}

def deliver(config,readouts,new_oracle,output):
 c,base=checked_config(config);res=read(readouts);out=Path(output);out.mkdir()
 rows={r["id"]:r for r in base["cohort"]}
 old_oracle=read(c["reuse_oracle"]);new=read(new_oracle)
 oracle={**old_oracle["rows"],**new["rows"]}
 assert set(oracle)=={g+"_reference" for g in ["001","002","004"]}
 data={};truth={};audit={}
 for i,p in res["readouts"].items():
  assert sha(p["path"])==p["sha256"]
  z=np.load(p["path"]);data[i]=z["pose"]
  assert np.array_equal(z["time"],rows[i]["physical_time"]) and z["pose"].shape==(49,18)
 for i in oracle:
  folder=Path(c["reuse_oracle"]).parent if i in old_oracle["rows"] else Path(new_oracle).parent
  z=np.load(folder/(i+".npz"));truth[i]=z["actual_pose"]
  assert np.array_equal(z["predicted_pose"],data[i])
  audit_pose(data[i][1:],truth[i][1:],oracle[i]["metrics"])
  for p,h in oracle[i]["sources"].items():assert sha(p)==h
  audit[i]={"position_rotation_independent_recompute":"PASS","npz_sha256":sha(folder/(i+".npz"))}
 gate={};quality={};qwen={}
 for p in c["decisions"]:
  gate.update({r["id"]:r for r in read(p)["rows"] if not r["synthetic"]})
 for p in c["perceptual"]:quality.update({i:r for i,r in read(p)["rows"].items() if i in rows})
 for p in c["qwen"]:qwen.update({i:r for i,r in read(p)["rows"].items() if i in rows})
 evidence={}
 media={}
 for i,row in rows.items():
  frames,t=rgb(row)
  media[i]=encode_frames(frames,out/(i+".mp4"),1/float(t[1]-t[0]))
  evidence[i]={"decision":gate[i],"quality_mean":quality[i]["quality_mean"],"motion_raw":quality[i]["motion_raw"],"nonpass_chunks":[{"indices":s["indices"],"times":s["physical_time"],"parsed":s.get("parsed"),"raw_reply":s["reply"]} for s in qwen[i]["chunks"] if s.get("parsed",{}).get("integrity")!="PASS"]}
  indices=[0,4,5,6,7,8,24,34,35,48]
  sheet=Image.new("RGB",(320*5,280*2),(255,255,255));draw=ImageDraw.Draw(sheet)
  for n,j in enumerate(indices):
   x=(n%5)*320;y=(n//5)*280;sheet.paste(Image.fromarray(frames[j]),(x,y))
   draw.text((x+5,y+257),f'{i} frame {j} / {t[j]:.2f}s',fill=(0,0,0))
  sheet.save(out/(i+"_keyframes.jpg"))
 pair_summaries=[]
 for pair in res["pairs"]:
  g=pair["group"];ref=g+"_reference";pred=g+"_prediction";t=np.array(rows[ref]["physical_time"])
  u,v=data[ref],data[pred];d,ang=audit_pose(u[1:],v[1:],pair["result"])
  assert sha(pair["diff_path"])==pair["diff_sha256"]
  dr=np.load(pair["diff_path"]);assert np.allclose(dr["position_m"]*1000,d) and np.allclose(dr["rotation_deg"],ang,atol=1e-7)
  fig,ax=plt.subplots(2,2,figsize=(12,6),sharex=True)
  for j,arm in enumerate(["left","right"]):
   ax[0,j].plot(t[1:],d[:,j],color="#c52d32");ax[0,j].set_title(arm+" arm: AnyPos(GT) vs AnyPos(ACWM)")
   ax[0,j].set_ylabel("Position difference (mm)")
   ax[1,j].plot(t[1:],ang[:,j],color="#c52d32");ax[1,j].set_ylabel("Rotation difference (deg)");ax[1,j].set_xlabel("Physical time (s)")
   for z in ax[:,j]:z.grid(alpha=.25)
  fig.suptitle(g+" | UNGATED diagnostic, not a qualified B1 score");fig.tight_layout()
  fig.savefig(out/(g+"_differences.png"),dpi=130);plt.close(fig)
  # RGB frames above six world-coordinate plots. No unverified camera projection.
  fig=plt.figure(figsize=(12.8,10.8),dpi=100)
  gs=fig.add_gridspec(4,2,height_ratios=[2.2,1,1,1],hspace=.38,wspace=.18)
  orig=[rgb(rows[x])[0] for x in [ref,pred]];images=[]
  for j,i in enumerate([ref,pred]):
   ax=fig.add_subplot(gs[0,j]);images.append(ax.imshow(orig[j][0]));ax.axis("off")
   ax.set_title(i+" | original gate: "+gate[i]["overall"])
  cursors=[]
  for xyz in range(3):
   for arm in range(2):
    ax=fig.add_subplot(gs[xyz+1,arm]);dim=arm*9+xyz
    ax.plot(t,truth[ref][:,dim]*1000,color=".5",ls=":",label="actual GT EE")
    ax.plot(t,u[:,dim]*1000,color="#1875bd",lw=1.6,label="AnyPos(GT)")
    ax.plot(t,v[:,dim]*1000,color="#d34836",lw=1.6,label="AnyPos(ACWM)")
    cursors.append(ax.axvline(0,color="k",alpha=.5));ax.grid(alpha=.2)
    ax.set_ylabel(("Left" if arm==0 else "Right")+" "+"XYZ"[xyz]+" (mm)")
    ax.set_xlim(t[0],t[-1]);ax.set_xlabel("Physical time (s)")
    if xyz==0:ax.legend(fontsize=8,loc="best")
  title=fig.suptitle("");fig.subplots_adjust(top=.94,bottom=.06)
  def frames_iter():
   for k in range(len(t)):
    for j in range(2):images[j].set_data(orig[j][k])
    for line in cursors:line.set_xdata([t[k],t[k]])
    title.set_text(f"{g} | frame {k}/48, t={t[k]:.2f}s | UNGATED AnyPos diagnostic (no training/tuning)")
    fig.canvas.draw()
    a=np.asarray(fig.canvas.buffer_rgba())[...,:3].copy()
    if k==24:Image.fromarray(a).save(out/(g+"_trajectory_preview.jpg"))
    yield a
  # stream rather than keeping all figure frames in RAM
  it=frames_iter();first=next(it)
  import itertools
  class Frames:
   def __getitem__(self,j):assert j==0;return first
   def __iter__(self):return itertools.chain([first],it)
  video=encode_frames(Frames(),out/(g+"_trajectory.mp4"),1/float(t[1]-t[0]));plt.close(fig)
  pair_summaries.append({**pair,"trajectory_video":video,"independent_recompute":"PASS"})
 old_intact={p:sha(p)==h for p,h in c["input_sha256"].items()};assert all(old_intact.values())
 write(out/"gate_evidence.json",evidence)
 files={str(p):sha(p) for p in out.iterdir() if p.is_file()}
 write(out/"result.json",{"pipeline_execution":"PASS","mode":"UNGATED_DIAGNOSTIC","N_videos_all":6,"N_pairs_all":3,"N_diagnostic_pairs":3,"N_formal_eligible_pairs":0,"GT_oracle":oracle,"pairs":pair_summaries,"media":media,"audit":audit,"old_inputs_unchanged":old_intact,"new_source_sha256":c["source_sha256"],"output_sha256":files,"formal_B1_qualification":False})
