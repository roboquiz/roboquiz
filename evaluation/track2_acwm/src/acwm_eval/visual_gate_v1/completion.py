"""Independent CPU completion checks, including SciPy pose-error recomputation."""
import argparse
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .common import read,write,sha

def matrices(p):
 p=np.asarray(p,dtype=np.float64).reshape(-1,2,9)
 u=p[...,3:6];v=p[...,6:9];n=np.linalg.norm(u,axis=-1,keepdims=True)
 u=u/np.maximum(n,1e-12);v=v-(u*v).sum(-1,keepdims=True)*u
 m=np.linalg.norm(v,axis=-1,keepdims=True);v=v/np.maximum(m,1e-12)
 good=(n[...,0]>1e-8)&(m[...,0]>1e-8)&np.isfinite(p).all(-1)
 return p[...,:3],np.stack([u,v,np.cross(u,v)],axis=-1),good

def verify_metrics(a,b,stats):
 aa,ra,va=matrices(a);bb,rb,vb=matrices(b);good=va&vb
 assert stats["N_frames"]==len(aa) and stats["N_arm_frames"]==good.size
 assert stats["valid_arm_frames"]==int(good.sum()) and stats["invalid_arm_frames"]==int((~good).sum())
 for j,name in enumerate(["left","right"]):
  g=good[:,j];s=stats["arms"][name];assert s["valid_frames"]==int(g.sum())
  if not g.any():
   assert all(s[k] is None for k in ["position_MAE_mm","position_RMSE_mm","position_P95_mm","rotation_MAE_deg","rotation_P95_deg"]);continue
  distance=np.linalg.norm(aa[g,j]-bb[g,j],axis=1)*1000
  angles=np.degrees((Rotation.from_matrix(ra[g,j]).inv()*Rotation.from_matrix(rb[g,j])).magnitude())
  vals={"position_MAE_mm":distance.mean(),"position_RMSE_mm":np.sqrt((distance**2).mean()),
        "position_P95_mm":np.quantile(distance,.95),"rotation_MAE_deg":angles.mean(),"rotation_P95_deg":np.quantile(angles,.95)}
  for k,v in vals.items():assert np.isclose(s[k],v,rtol=1e-7,atol=5e-6),(name,k,s[k],v)
 return int(good.sum())

def main():
 p=argparse.ArgumentParser()
 for n in ["config","freeze","development","holdout","anypos","oracle","output"]:p.add_argument("--"+n,required=True)
 a=p.parse_args();c=read(a.config);f=read(a.freeze)
 for path,digest in {**f["references"],**f["source_sha256"],**f["weights"]}.items():assert sha(path)==digest,path
 decision_rows=[];audit_refs={getattr(a,n):sha(getattr(a,n)) for n in ["config","freeze","development","holdout","anypos","oracle"]}
 for dp in [a.development,a.holdout]:
  d=read(dp);assert d["pipeline_execution"]=="PASS" and d["freeze_sha256"]==sha(a.freeze)
  for path,digest in d["references"].items():assert sha(path)==digest,path
  inputs=read(next(k for k in d["references"] if k.endswith("inputs_v1/result.json")))["rows"]
  assert {x["id"] for x in inputs}=={x["id"] for x in d["rows"]}
  assert sum(d["all_inputs"]["counts"].values())==len(inputs)
  for x in d["rows"]:
   values=list(x["gates"].values())
   want="FAIL" if "FAIL" in values else "PASS" if set(values)=={"PASS"} else "UNKNOWN"
   assert want==x["overall"]
   if not x["synthetic"]:decision_rows.append(x)
 ids=[x["id"] for x in decision_rows];assert len(ids)==len(set(ids))==6
 assert set(ids)=={x["id"] for x in c["cohort"]}
 decisions={x["id"]:x for x in decision_rows};pose=read(a.anypos);oracle=read(a.oracle)
 passed={i for i,x in decisions.items() if x["overall"]=="PASS"}
 assert set(pose["readouts"])==passed and pose["N_pairs_all"]==3 and len(pose["pairs"])==3
 assert pose["freeze_sha256"]==sha(a.freeze) and not pose["formal_B1_qualification"]
 cohort={x["id"]:x for x in c["cohort"]}
 arrays={}
 for ident,ref in pose["readouts"].items():
  assert sha(ref["path"])==ref["sha256"] and ref["source_sha256"]==cohort[ident]["file_sha256"]
  z=np.load(ref["path"]);assert np.array_equal(z["time"],cohort[ident]["physical_time"])
  assert z["pose"].shape==(49,18);arrays[ident]=z["pose"]
 pair_count=0;valid_arm_frames=0
 for pair in pose["pairs"]:
  rr=pair["group"]+"_reference";pp=pair["group"]+"_prediction"
  assert pair["reference_gate"]==decisions[rr]["overall"] and pair["prediction_gate"]==decisions[pp]["overall"]
  if {rr,pp}<=passed:
   assert pair["result"] is not None;pair_count+=1
   valid_arm_frames+=verify_metrics(arrays[rr][1:],arrays[pp][1:],pair["result"])
  else:assert pair["result"] is None and pair["status"]=="NOT_EVALUABLE"
 assert pair_count==pose["N_pairs_evaluable"]
 for ident,v in pose["controls"].items():verify_metrics(arrays[ident][1:],arrays[ident][1:],v["result"])
 for ident,v in oracle["rows"].items():
  assert ident.endswith("_reference") and ident in passed
  if v["status"]=="ACTUAL_EE_DIAGNOSTIC":
   z=np.load(Path(a.oracle).parent/(ident+".npz"))
   assert np.array_equal(z["predicted_pose"],arrays[ident])
   verify_metrics(z["predicted_pose"][1:],z["actual_pose"][1:],v["metrics"])
   for path,digest in v["sources"].items():assert sha(path)==digest,path
 u=read(c["output_root"]+"/resource_usage.json")
 assert u["new_RTX4090_GPU_bound_seconds"]<c["gpu_seconds_budget"]
 assert len({x["identity"] for x in u["jobs"]})==len(u["jobs"])
 write(a.output,{"pipeline_execution":"PASS","N_original_videos":6,"N_pairs_all":3,"N_pairs_evaluable":pair_count,
   "original_gate_rows":decision_rows,"independent_SciPy_pose_check":"PASS","pair_valid_arm_frames_checked":valid_arm_frames,
   "all_frozen_hashes":"PASS","full_denominator":"PASS","only_gate_PASS_inferred":"PASS",
   "qualified_action_following":False,"reader_validity":"LIMITED_DEVELOPMENT_COUNTEREXAMPLES_PERSIST",
   "references":audit_refs,"RTX4090_bound_seconds_before_audit":u["new_RTX4090_GPU_bound_seconds"]})
if __name__=="__main__":main()
