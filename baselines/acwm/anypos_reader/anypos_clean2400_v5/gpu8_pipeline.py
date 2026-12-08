"""Only the owned 8-A800 job: exact-resume probe, fixed-final DDP train, GT evaluation."""
import argparse,json,os,subprocess,sys,time,traceback
from pathlib import Path
from .data import ref
from .record import write
def main():
 p=argparse.ArgumentParser();p.add_argument("--spec",required=True);p.add_argument("--prepared-result");a=p.parse_args();sp=Path(a.spec);s=json.loads(sp.read_text());r=Path(s["run"]);out=r/"gpu8_pipeline_v1";out.mkdir(exist_ok=False);begin=time.monotonic()
 ready=json.loads(Path(a.prepared_result or r/"prepare_cpu_v1/result.json").read_text());assert ready["pipeline_execution"]=="PASS" and ready["spec"]==ref(sp)
 recipe=Path(ready["recipe"]["path"]);data=Path(ready["cache"]["path"])
 def state(stage,**kw):
  z={"stage":stage,"time":time.time(),"elapsed_seconds":time.monotonic()-begin,**kw};(r/"recovery_current.json").write_text(json.dumps(z,indent=2)+"\n");print(json.dumps(z),flush=True)
 def run(name,args,result,env=None):
  d=out/name;d.mkdir();write(d/"command.json",{"argv":args,"env_delta":env or {}});state(name)
  e=os.environ.copy();e.update(env or {});tick=time.monotonic()
  with (d/"stdout.log").open("x") as f:p=subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,env=e,timeout=max(30,2700-(time.monotonic()-begin)))
  write(d/"exit.json",{"exit_status":p.returncode,"seconds":time.monotonic()-tick});assert p.returncode==0,(name,"inspect exact saved stdout")
  v=json.loads(result.read_text());assert v["pipeline_execution"]=="PASS";return v
 base=[sys.executable,"-u","-m","torch.distributed.run","--standalone","--nnodes=1","--nproc_per_node=8","-m","acwm_eval.anypos_clean2400_v5.ddp","--spec",str(sp),"--data",str(data),"--recipe",str(recipe)]
 try:
  probe=run("ddp8_probe",base+["--output",str(r/"probe_ddp8_v1"),"--probe"],r/"probe_ddp8_v1/result.json")
  assert probe["full_model_optimizer_per_rank_rng_next_update_equal"]
  rec=json.loads(recipe.read_text());write(r/"resource_estimate_actual_probe_v1.json",{"expected_images":rec["expected_images"],"N_updates":rec["steps"],"probe_effective_images_per_second":probe["effective_images_per_second"],"estimated_train_seconds":rec["expected_images"]/probe["effective_images_per_second"],"A800s":8,"not_a_guarantee":True})
  train=run("ddp8_train",base+["--output",str(r/"train_ddp8_v1")],r/"train_ddp8_v1/result.json");assert train["status"]=="FIXED_FINAL" and train["images_seen"]==rec["expected_images"]
  ev=r/"eval_a800_v1";evaluation=run("heldout_GT_evaluation",[sys.executable,"-u","-m","acwm_eval.anypos_clean2400_v5.runtime","evaluate","--spec",str(sp),"--data",str(data),"--recipe",str(recipe),"--checkpoint",train["checkpoint"]["path"],"--output",str(ev)],ev/"result.json",{"CUDA_VISIBLE_DEVICES":"0"})
  write(r/"result.json",{"pipeline_execution":"PASS","qualification":"FIXED_FINAL_TRAINING_AND_HELDOUT_GT_EVALUATION","checkpoint":train["checkpoint"],"training":ref(r/"train_ddp8_v1/result.json"),"evaluation":ref(ev/"result.json"),"recipe":ref(recipe),"dataset":s["data_root"],"world_size":8,"global_batch":256,"generated_domain":"NOT_QUALIFIED_BY_GT_TRAINING","adoption_in_existing_scores":"UNCHANGED_V4","formal_archive_status":"PENDING_CLOSEOUT","parent_run":s["parent_run"]})
  state("TRAINING_AND_GT_EVAL_COMPLETE_CLOSEOUT_PENDING",checkpoint=train["checkpoint"])
 except Exception:
  write(out/"failure.json",{"traceback":traceback.format_exc(),"wall_seconds":time.monotonic()-begin,"currency_cost":None});state("FAILED_SAVED_CHAIN");raise
if __name__=="__main__":main()
