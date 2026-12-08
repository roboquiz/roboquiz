"""Post-score counterexample diagnostics; saved predictions only, no reader changes."""
import argparse,json,collections
from pathlib import Path
import numpy as np
from .data import checked,ref
from .record import write
from .diagnostics import render,uv

def intervals(mask,times):
 idx=np.flatnonzero(mask)
 groups=np.split(idx,np.flatnonzero(np.diff(idx)>1)+1) if len(idx) else []
 return [{"start_s":float(times[g[0]]),"end_s":float(times[g[-1]]),"frames":len(g)} for g in groups]

def main():
 p=argparse.ArgumentParser();p.add_argument("--evaluation",required=True);p.add_argument("--output",required=True);a=p.parse_args()
 ev=json.loads(Path(a.evaluation).read_text());out=Path(a.output);out.mkdir(exist_ok=False);visuals=out/"visuals";visuals.mkdir()
 rows=[r for r in ev["rows"] if r["split"]=="test"]
 selected={}
 for task in ["stack_bowls","insert_tubes","classify_objects_by_language"]:
  rr=[r for r in rows if r["task"]==task]
  selected[task]=max(rr,key=lambda r:max(r["metrics"][arm]["xyz_mm_max"] for arm in ["left","right"]))
 details=[];media=[]
 for task,row in selected.items():
  z=np.load(checked(row["result"]));pred=z["pred"].reshape(-1,2,9);gt=z["target"].reshape(-1,2,9);times=z["times"]
  item={"task":task,"episode_index":row["episode_index"],"selection":"largest_xyz_error_in_test_task_diagnostic_only","frames":len(times),"result":row["result"],"arms":{}}
  for arm,name in enumerate(["left","right"]):
   xyz=z["xyz_m"][:,arm]*1000;ang=z["rotation_deg"][:,arm];bad=(xyz>20)|(ang>10)
   largest=np.argsort(xyz)[-5:][::-1]
   a1=pred[:,arm,3:6];a2=pred[:,arm,6:9];norm=np.linalg.norm(a1,axis=-1);u=a1/np.maximum(norm[:,None],1e-9)
   orth=np.linalg.norm(a2-(u*a2).sum(-1,keepdims=True)*u,axis=-1)
   frames=[]
   for i in largest:
    K=z["intrinsic"];W=z["world_from_camera"][i];pg=uv(gt[i,arm,:3],K,W);pp=uv(pred[i,arm,:3],K,W)
    cam_error=np.linalg.inv(W)[:3,:3]@(pred[i,arm,:3]-gt[i,arm,:3])
    frames.append({"sample_index":int(i),"source_index":int(z["source_index"][i]),"time_s":float(times[i]),"xyz_error_mm":float(xyz[i]),"rotation_error_deg":float(ang[i]),"gt_world_xyz":gt[i,arm,:3].tolist(),"pred_world_xyz":pred[i,arm,:3].tolist(),"gt_pixel":list(map(int,pg)) if pg else None,"pred_pixel":list(map(int,pp)) if pp else None,"camera_xyz_error_mm":(cam_error*1000).tolist(),"rotation_column_norm":float(norm[i]),"rotation_orthogonal_norm":float(orth[i])})
   item["arms"][name]={"failed_frames":int(bad.sum()),"failure_intervals":intervals(bad,times),"largest_xyz_frames":frames,"zero_or_negative_dt":int((np.diff(times)<=0).sum())}
  details.append(item)
  if task=="stack_bowls":media.append(render(row,visuals,"worst_task_xyz_diagnostic"))
 write(out/"result.json",{"pipeline_execution":"PASS","evaluation":ref(a.evaluation),"details":details,"visuals":media,"scope":"Post-score diagnostics on fixed saved results only; no new inference, no tuning or qualification change. Projected point in frame is not a visibility label."})
if __name__=="__main__":main()
