"""Read-only saved-prediction diagnostics and GT overlays; never changes trained reader."""
import argparse,collections,csv,json,math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from .data import checked,ref
from .record import write
from .runtime import errors,stats
def decoded_rot(x):
 a=x[...,3:6];a=a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-9)
 b=x[...,6:9];b=b-(a*b).sum(-1,keepdims=True)*a;b=b/np.maximum(np.linalg.norm(b,axis=-1,keepdims=True),1e-9)
 return np.stack([a,b,np.cross(a,b)],-1)
def uv(x,K,W):
 camera=np.linalg.inv(W)@np.r_[x,1.]
 if camera[2]<=0:return None
 u=K@camera[:3];p=u[:2]/u[2]
 if not np.isfinite(p).all():return None
 return tuple(np.round(p).astype(int))
def render(row,output,selection):
 import cv2,av
 import matplotlib
 matplotlib.use("Agg")
 import matplotlib.pyplot as plt
 cv2.setNumThreads(1);z=np.load(checked(row["result"]));m=np.load(checked(row["cache_meta"]));pred=z["pred"].reshape(-1,2,9);gt=z["target"].reshape(-1,2,9)
 t=z["times"];xyz=z["xyz_m"]*1000;ang=z["rotation_deg"];n=len(t)
 name=row["task"]+"_"+str(row["episode_index"])+"_"+selection
 frames=[];path=output/(name+".mp4");overview_idx=np.unique(np.r_[np.linspace(0,n-1,4,dtype=int),int(np.nanargmax(np.nan_to_num(xyz.max(-1),nan=1e10,posinf=1e10)))])
 # Index chosen before visual review: uniform samples plus highest numeric error, labelled diagnostic.
 fps=4
 with checked(row["cache"]).open("rb") as f,av.open(str(path),"w") as movie:
  stream=movie.add_stream("libx264",rate=fps);stream.width=640;stream.height=560;stream.pix_fmt="yuv420p";stream.thread_count=1
  for i in range(n):
   off,size=m["offset"][i];f.seek(int(off));b=f.read(int(size));im=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR)
   frame=cv2.resize(im,(640,512));K=z["intrinsic"].copy();K[:2]*=2;W=z["world_from_camera"][i]
   for a,arm in enumerate(["L","R"]):
    for values,color,kind in [(gt,(40,220,40),"GT"),(pred,(40,70,250),"Pred")]:
     cur=uv(values[i,a,:3],K,W)
     if cur:
      if kind=="GT":cv2.circle(frame,cur,7,color,2)
      else:cv2.drawMarker(frame,cur,color,cv2.MARKER_CROSS,17,2)
      cv2.putText(frame,arm+kind,(cur[0]+8,cur[1]-8),cv2.FONT_HERSHEY_SIMPLEX,.4,color,1)
     track=[uv(values[j,a,:3],K,z["world_from_camera"][i]) for j in range(max(0,i-20),i+1)]
     for p,q in zip(track,track[1:]):
      if p and q:cv2.line(frame,p,q,color,1)
   canvas=np.zeros((560,640,3),np.uint8);canvas[:512]=frame
   cv2.putText(canvas,f"{row['task']} ep{row['episode_index']} t={t[i]:.2f}s",(8,530),cv2.FONT_HERSHEY_SIMPLEX,.47,(255,255,255),1)
   cv2.putText(canvas,f"L {xyz[i,0]:.1f}mm/{ang[i,0]:.1f}deg | R {xyz[i,1]:.1f}mm/{ang[i,1]:.1f}deg",(8,551),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1)
   if i in overview_idx:frames.append(canvas.copy())
   vf=av.VideoFrame.from_ndarray(canvas,format="bgr24")
   for packet in stream.encode(vf):movie.mux(packet)
  for packet in stream.encode():movie.mux(packet)
 grid=np.full((560*math.ceil(len(frames)/2),1280,3),28,np.uint8)
 for j,im in enumerate(frames):grid[(j//2)*560:(j//2+1)*560,(j%2)*640:(j%2+1)*640]=im
 cv2.imwrite(str(output/(name+".jpg")),grid,[cv2.IMWRITE_JPEG_QUALITY,90])
 fig,axes=plt.subplots(4,2,figsize=(12,10),sharex=True)
 for a,arm in enumerate(["left","right"]):
  for k,axis in enumerate(["x","y","z"]):
   axes[k,a].plot(t,gt[:,a,k],label="GT",color="green",lw=1);axes[k,a].plot(t,pred[:,a,k],label="Pred",color="crimson",lw=1);axes[k,a].set_ylabel(axis+" (m)");axes[k,a].grid(alpha=.2)
  axes[0,a].set_title(arm);axes[0,a].legend()
  axes[3,a].plot(t,xyz[:,a],label="XYZ mm",color="crimson");axes[3,a].axhline(20,color="gray",ls="--");axes[3,a].set_ylabel("XYZ error (mm)");axes[3,a].set_xlabel("Physical time (s)")
 fig.suptitle(name+" | green GT / red prediction");fig.tight_layout();fig.savefig(output/(name+"_curves.png"),dpi=120);plt.close(fig)
 return {"task":row["task"],"episode_index":row["episode_index"],"selection":selection,"video":ref(path),"overview":ref(output/(name+".jpg")),"curves":ref(output/(name+"_curves.png")),"overview_indices":overview_idx.tolist(),"playback_note":"uniform4fps preview, true physical timestamps printed; curves use exact times","AI_visual_review":"PENDING"}
def main():
 p=argparse.ArgumentParser();p.add_argument("--evaluation",required=True);p.add_argument("--data",required=True);p.add_argument("--output",required=True);a=p.parse_args()
 ev=json.loads(Path(a.evaluation).read_text());d=json.loads(checked(ev["data"]).read_text());assert ref(a.data)==ev["data"]
 out=Path(a.output);out.mkdir(exist_ok=False);plots=out/"visuals";plots.mkdir();report={};allrows=ev["rows"];independent_checks=[]
 train=collections.defaultdict(list)
 for r in d["rows"]:
  if r["split"]=="train":
   with np.load(checked(r["cache_meta"])) as z:train[r["task"]].append(z["target"])
 trees={};means={}
 def feat(x):return np.concatenate([x[:,:3]/.02,x[:,3:]/np.radians(10)],-1)
 for task,arr in train.items():
  y=np.concatenate(arr).reshape(-1,2,9);means[task]=y.mean(0).reshape(1,18)
  trees[task]=[(cKDTree(feat(y[:,arm])),y[:,arm].copy()) for arm in range(2)]
 for split in ["train_diagnostic","val","test"]:
  for task in sorted(train):
   rr=[r for r in allrows if r["split"]==split and r["task"]==task];ps=[];gs=[];moves=[];outframe=[];nearxyz=[];nearrot=[]
   for r in rr:
    z=np.load(checked(r["result"]));x,ang,bad=errors(z["pred"],z["target"])
    np.testing.assert_allclose(x,z["xyz_m"],atol=1e-8,rtol=1e-6);np.testing.assert_allclose(ang,z["rotation_deg"],atol=1e-6,rtol=1e-6)
    # A distinct float64 SciPy SO(3) calculation checks the saved float32 trace-based formula.
    pp=z["pred"].astype("float64").reshape(-1,2,9);gg=z["target"].astype("float64").reshape(-1,2,9)
    rp=decoded_rot(pp);rg=decoded_rot(gg)
    independent_ang=np.degrees((Rotation.from_matrix(rp.reshape(-1,3,3)).inv()*Rotation.from_matrix(rg.reshape(-1,3,3))).magnitude()).reshape(-1,2)
    independent_xyz=np.sqrt(((pp[:,:,:3]-gg[:,:,:3])**2).sum(-1))
    delta_xyz=float(np.max(np.abs(independent_xyz-z["xyz_m"])))
    delta_rotation=float(np.max(np.abs(independent_ang-z["rotation_deg"])))
    assert delta_xyz<1e-6 and delta_rotation<.1,(r["episode_index"],delta_xyz,delta_rotation)
    gate=((independent_xyz<=.02)&(independent_ang<=10));original=((z["xyz_m"]<=.02)&(z["rotation_deg"]<=10))
    independent_checks.append({"episode_index":r["episode_index"],"split":split,"max_xyz_difference_m":delta_xyz,"max_rotation_difference_deg":delta_rotation,"threshold_boundary_disagreement_frames":int((gate!=original).sum())})
    ps.append(z["pred"]);gs.append(z["target"]);moves.append(z["moving"])
    outside=np.zeros_like(z["moving"])
    for i,y in enumerate(z["target"].reshape(-1,2,9)):
     for arm in range(2):
      q=uv(y[arm,:3],z["intrinsic"],z["world_from_camera"][i]);outside[i,arm]=q is None or not (0<=q[0]<320 and 0<=q[1]<256)
    outframe.append(outside)
   pred=np.concatenate(ps);gt=np.concatenate(gs);moving=np.concatenate(moves);outside=np.concatenate(outframe);x,ang,bad=errors(pred,gt)
   metric=stats(x,ang,bad,pred,gt);expected=ev["tasks"][split][task];assert metric==expected
   for arm,name in enumerate(["left","right"]):
    item=metric[name];ok=(x[:,arm]<=.02)&(ang[:,arm]<=10)
    for label,mask in [("moving",moving[:,arm]),("stationary",~moving[:,arm]),("out_of_frame",outside[:,arm]),("in_frame",~outside[:,arm])]:
     item[label]={"frames":int(mask.sum()),"joint_pass_rate":float(ok[mask].mean()) if mask.any() else None,"xyz_mean_mm":float(x[mask,arm].mean()*1000) if mask.any() else None,"rotation_mean_deg":float(ang[mask,arm].mean()) if mask.any() else None}
    tree,yy=trees[task][arm];target=gt.reshape(-1,2,9)[:,arm];_,nn=tree.query(feat(target),workers=1);near=yy[nn]
    nx,na,_=errors(np.tile(near,(1,2)),np.tile(target,(1,2)))
    support=(nx[:,0]<=.02)&(na[:,0]<=10);item["has_near_train_pose_fraction"]=float(support.mean())
    item["error_with_near_train_pose"]={"frames":int(support.sum()),"pass_rate":float(ok[support].mean()) if support.any() else None}
    item["error_without_near_train_pose"]={"frames":int((~support).sum()),"pass_rate":float(ok[~support].mean()) if (~support).any() else None}
   base=np.repeat(means[task],len(gt),0);bx,ba,bb=errors(base,gt)
   report.setdefault(split,{})[task]={"reader":metric,"train_mean_pose_baseline":stats(bx,ba,bb,base,gt),"nearest_pose_note":"KD-tree weighted XYZ/Rot6D candidate, checked20mm/10deg; diagnostic approximate search, not visibility or causal proof"}
 selected=[]
 for task in sorted(train):
  rr=sorted([r for r in allrows if r["split"]=="test" and r["task"]==task],key=lambda r:r["episode_index"])
  selected.append((rr[0],"stable_first_test"))
 # Exactly3 numeric counterexamples chosen globally; does not change test scores/qualification.
 worst=sorted([r for r in allrows if r["split"]=="test"],key=lambda r:max(r["metrics"][a0]["xyz_mm_max"] or float("inf") for a0 in ["left","right"]),reverse=True)[:3]
 for row in worst:
  if not any(row["episode_index"]==r["episode_index"] for r,_ in selected):selected.append((row,"worst_xyz_diagnostic"))
 visuals=[]
 for r,why in selected:
  visuals.append(render(r,plots,why));print(json.dumps({"rendered":r["task"],"episode":r["episode_index"]}),flush=True)
 write(out/"result.json",{"pipeline_execution":"PASS","evaluation":ref(a.evaluation),"data":ev["data"],"independent_saved_error_recomputation":"PASS","scipy_float64_checks":independent_checks,"tasks":report,"visuals":visuals,"AI_visual_review":"PENDING","boundary":"All GT known-scene; same demonstration families across split, clean success. Nearest pose and out-of-frame are diagnostic, not independent occlusion labels; no generated-domain validity."})
 with (out/"test_summary.csv").open("w") as f:
  wr=csv.writer(f);wr.writerow(["task","arm","frames","joint_pass_rate","xyz_p50_mm","xyz_p95_mm","rotation_p95_deg","moving_frames","moving_pass_rate","train_pose_support","qualified"])
  for t,r in report["test"].items():
   for arm,v in r["reader"].items():wr.writerow([t,arm,v["frames"],v["joint_pass_rate"],v["xyz_mm_p50"],v["xyz_mm_p95"],v["rotation_deg_p95"],v["moving"]["frames"],v["moving"]["joint_pass_rate"],v["has_near_train_pose_fraction"],v["qualified"]])
if __name__=="__main__":main()
