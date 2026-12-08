"""One owned A800 job: audited cache -> exact-resume probe -> fixed-final train -> heldout eval."""
import argparse,json,os,subprocess,sys,time,traceback,hashlib,math
from pathlib import Path
from acwm_eval.anypos_v2.record import write,sha
from acwm_eval.anypos_v2.data import ref
from . import data
def main():
 p=argparse.ArgumentParser();p.add_argument("--spec",required=True);a=p.parse_args();spec=Path(a.spec);s=json.loads(spec.read_text());r=Path(s["run"]);begin=time.monotonic()
 assert (r/"provenance/governance/run_claim.json").is_file()
 out=r/"pipeline_v1";out.mkdir(exist_ok=False)
 write(out/"environment.json",{"python":sys.executable,"versions":{k:__import__("importlib.metadata",fromlist=["version"]).version(k) for k in ["torch","transformers","numpy","pyarrow","av","h5py"]},"CUDA_VISIBLE_DEVICES":os.environ.get("CUDA_VISIBLE_DEVICES"),"source_commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()})
 def state(stage,**kw):
  z={"stage":stage,"time":time.time(),"elapsed_seconds":time.monotonic()-begin,**kw};(r/"recovery_current.json").write_text(json.dumps(z,indent=2)+"\n");print(json.dumps(z),flush=True)
 def command(name,args,result):
  command_dir=out/name;command_dir.mkdir()
  write(command_dir/"command.json",{"argv":args,"cwd":os.getcwd(),"expected_result":str(result)})
  state(name)
  tick=time.monotonic()
  with (command_dir/"stdout.log").open("x") as log:
   p=subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,timeout=max(60,s["limits"]["a800_gpu_seconds"]-(time.monotonic()-begin)))
  write(command_dir/"exit.json",{"exit_status":p.returncode,"elapsed_seconds":time.monotonic()-tick})
  assert p.returncode==0,(name,"inspect saved stdout and exit")
  z=json.loads(result.read_text());assert z["pipeline_execution"]=="PASS"
  return z
 try:
  state("CPU_INPUT_AUDIT");aud=data.audit(spec,r/"audit_v1")
  state("CPU_RGB_CACHE");cache=data.cache(spec,r/"audit_v1/result.json",r/"cache_v1")
  n=cache["sampled_frames"]["train"]
  assert n>0
  recipe=dict(schema_version="benchmark2027.anypos.clean2400.v5.recipe.v1",spec=ref(spec),data=ref(r/"cache_v1/result.json"),epochs=2,steps=2*math.ceil(n/256),expected_images=2*n,microbatch=64,effective_batch=256,workers=8,learning_rate=0.0002142857142857143,backbone_lr_multiplier=.1,weight_decay=.01,precision="bf16_autocast_fp32_master",optimizer="AdamW",loss="SmoothL1_beta.01_xyz_train_standardized_rot6d_raw",scheduler="cosine_10pct_warmup",gradient_clip=1,save_interval=800,segment_seconds=12000,seed=2027,sampler="two_complete_uniform_frame_permutations_seed2027_plus_epoch",checkpoint_selection="fixed_final_only",init="pretrained_DINOv2_fresh_seeded_head",deterministic_algorithms=True,cublas_workspace_config=":4096:8",output_dim=18)
  recipepath=r/"recipe_resolved_v1.json";write(recipepath,recipe)
  base=[sys.executable,"-u","-m","acwm_eval.anypos_clean2400_v5.runtime"]
  probe=command("probe",base+["probe","--spec",str(spec),"--data",str(r/"cache_v1/result.json"),"--output",str(r/"probe_a800_v1")],r/"probe_a800_v1/result.json")
  assert probe["full_model_optimizer_rng_next_update_equal"]
  write(r/"resource_estimate_actual_probe_v1.json",{"train_frames":n,"expected_images":2*n,"effective_updates":recipe["steps"],"probe_images_per_second":probe["images_per_second"],"estimated_train_seconds":2*n/probe["images_per_second"],"peak_allocated_MiB":probe["peak_allocated_MiB"],"not_a_guarantee":True})
  resume=None
  for k in range(1,4):
   td=r/("train_a800_v%d"%k);args=base+["train","--spec",str(spec),"--data",str(r/"cache_v1/result.json"),"--recipe",str(recipepath),"--output",str(td)]
   if resume:args+=["--resume",resume]
   train=command("train_segment_%d"%k,args,td/"result.json")
   if train["status"]=="FIXED_FINAL":break
   assert train["status"]=="CONTINUATION";resume=train["checkpoint"]["path"]
  assert train["status"]=="FIXED_FINAL" and train["images_seen"]==2*n
  ev=r/"eval_a800_v1"
  evaluation=command("heldout_evaluation",base+["evaluate","--spec",str(spec),"--data",str(r/"cache_v1/result.json"),"--recipe",str(recipepath),"--checkpoint",train["checkpoint"]["path"],"--output",str(ev)],ev/"result.json")
  # Independent float64 recomputation; do not change the stored training/evaluation formula.
  import numpy as np
  from scipy.spatial.transform import Rotation
  maxxyz=maxang=0.;N=0
  def rot(x):
   a=x[...,3:6];b=x[...,6:9];u=a/np.linalg.norm(a,axis=-1,keepdims=True);v=b-(u*b).sum(-1,keepdims=True)*u;v/=np.linalg.norm(v,axis=-1,keepdims=True)
   return np.stack([u,v,np.cross(u,v)],-1)
  for row in evaluation["rows"]:
   z=np.load(row["result"]["path"]);pred=z["pred"].astype("float64").reshape(-1,2,9);gt=z["target"].astype("float64").reshape(-1,2,9)
   xyz=np.linalg.norm(pred[...,:3]-gt[...,:3],axis=-1);ang=np.degrees((Rotation.from_matrix(rot(pred).reshape(-1,3,3)).inv()*Rotation.from_matrix(rot(gt).reshape(-1,3,3))).magnitude()).reshape(-1,2)
   maxxyz=max(maxxyz,float(np.max(abs(xyz-z["xyz_m"]))));maxang=max(maxang,float(np.max(abs(ang-z["rotation_deg"]))));N+=xyz.size
  assert maxxyz<1e-6 and maxang<.1,(maxxyz,maxang)
  write(r/"independent_numerical_audit_v1.json",{"status":"PASS","arm_frames":N,"max_XYZ_difference_m":maxxyz,"max_rotation_difference_deg":maxang,"no_score_correction":True})
  write(r/"result.json",{"pipeline_execution":"PASS","qualification":"TRAINING_FIXED_FINAL_AND_HELDOUT_GT_EVALUATION","checkpoint":train["checkpoint"],"train":ref(td/"result.json"),"evaluation":ref(ev/"result.json"),"recipe":ref(recipepath),"dataset":s["data_root"],"generated_domain":"NOT_QUALIFIED_BY_THIS_TRAINING_RUN","old_v4_preserved":True,"adoption_in_existing_baseline_scores":"NOT_CHANGED","formal_archive_status":"PENDING_CLOSEOUT","parent":s["parent_run"]})
  state("TRAINING_AND_GT_EVAL_COMPLETE_CLOSEOUT_PENDING",checkpoint=train["checkpoint"],sampled_frames=cache["sampled_frames"])
  return 0
 except Exception as e:
  write(out/"failure.json",{"exception":type(e).__name__,"message":str(e),"traceback":traceback.format_exc(),"elapsed_seconds":time.monotonic()-begin,"currency_cost":None})
  state("FAILED_DIAGNOSE_SAVED_CHAIN",error=str(e));raise
 finally:
  write(out/"resource_usage.json",{"allocated_A800_count":1,"job_bound_seconds":time.monotonic()-begin,"GPU_compute_vs_allocated":"job allocation includes CPU cache preparation; not labelled pure kernel time","currency_cost":None,"historical_v4_GPU_hours_reference":2.12790521674686,"historical_reference_not_reset_or_recharged":True})
if __name__=="__main__":raise SystemExit(main())
