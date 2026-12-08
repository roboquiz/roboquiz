"""Validate fixed-final delivery and summarize all saved GT denominators."""
import argparse,collections,datetime,json,subprocess
from pathlib import Path
import numpy as np
from .data import checked,ref,ROT
from .record import write,sha
from .runtime import errors,stats

def main():
 p=argparse.ArgumentParser();p.add_argument("--run",required=True);p.add_argument("--review-json",required=True);a=p.parse_args();r=Path(a.run);out=r/"delivery_v1";out.mkdir(exist_ok=False)
 paths={n:r/n/"result.json" for n in ["train_a800_v1","eval_a800_v1","diagnostics_v1","failure_details_v1","continuation_v1"]}
 data={n:json.loads(v.read_text()) for n,v in paths.items()}
 assert all(v["pipeline_execution"]=="PASS" for v in data.values())
 tr=data["train_a800_v1"];ev=data["eval_a800_v1"];di=data["diagnostics_v1"]
 assert tr["status"]=="FIXED_FINAL" and tr["step"]==3160 and tr["images_seen"]==808536 and tr["strict_reload_equal"]
 assert checked(tr["checkpoint"])==checked(ev["checkpoint"]);checked(ev["spec"]);checked(ev["recipe"])
 cache=json.loads(checked(ev["data"]).read_text());audit=json.loads(checked(cache["audit"]).read_text())
 assert cache["sampled_frames"]=={"train":404268,"val":51277,"test":50953}
 assert np.array_equal(np.asarray(cache["training_mean"])[ROT],np.zeros(12)) and np.array_equal(np.asarray(cache["training_std"])[ROT],np.ones(12))
 for item in audit["sources"].values():checked(item)
 init=json.loads((r/"train_a800_v1/initialization.json").read_text());assert init["RoboTwin_checkpoint_loaded"] is False and init["backbone_strict_tensor_equal"]
 assert init["head_sha256"]=="b6dbe6f2ba90ee40208d684dc61a800c4fe1f23f15d9555add31e6e11f9862c7"
 groups=collections.Counter(x["split"] for x in cache["rows"]);assert dict(groups)=={"train":1993,"val":252,"test":255}
 counts=collections.Counter();episodes=collections.Counter()
 ps=[];gs=[];ms=[];episode_pass=[]
 for row in ev["rows"]:
  z=np.load(checked(row["result"]));assert len(z["pred"])==row["frames"]
  counts[row["split"]]+=row["frames"];episodes[row["split"]]+=1
  x,ang,bad=errors(z["pred"],z["target"]);np.testing.assert_allclose(x,z["xyz_m"]);np.testing.assert_allclose(ang,z["rotation_deg"])
  if row["split"]=="test":
   ps.append(z["pred"]);gs.append(z["target"]);ms.append(z["moving"])
   episode_pass.append(all(v["qualified"] for v in row["metrics"].values()))
 assert dict(counts)=={"train_diagnostic":4702,"val":51277,"test":50953}
 assert dict(episodes)=={"train_diagnostic":25,"val":252,"test":255}
 pred=np.concatenate(ps);gt=np.concatenate(gs);moving=np.concatenate(ms);xyz,ang,bad=errors(pred,gt)
 joint=(xyz<=.02)&(ang<=10)&(~bad);test=ev["tasks"]["test"]
 qualified=[t for t,v in test.items() if all(s["qualified"] for s in v.values())]
 failed=[t for t in test if t not in qualified]
 macro=float(np.mean([v[k]["joint_pass_rate"] for v in test.values() for k in ["left","right"]]))
 pooled={"frames":len(pred),"arm_frames":int(joint.size),"joint_pass_count":int(joint.sum()),"joint_micro":float(joint.mean()),"joint_macro_task_arm":macro,"invalid_arm_frames":int(bad.sum()),"moving_arm_frames":int(moving.sum()),"moving_joint_pass":float(joint[moving].mean()),"stationary_joint_pass":float(joint[~moving].mean()),"xyz_over_50mm_arm_frames":int((xyz>.05).sum()),"xyz_over_100mm_arm_frames":int((xyz>.1).sum()),"rotation_over_90deg_arm_frames":int((ang>90).sum()),"per_arm":stats(xyz,ang,bad,pred,gt),"qualified_tasks":qualified,"unqualified_tasks":failed,"episode_statistical_pass_count":sum(episode_pass),"episode_count":len(episode_pass)}
 review=json.loads(a.review_json);assert review["reviewer"]=="AI_GPT" and not review["human_ground_truth"]
 for row in review["items"]:
  checked(row["overview"])
  if "curves" in row:checked(row["curves"])
 write(out/"AI_visual_review.json",review)
 # Actual runtime bytes still match the formal training commit; later commits added diagnostics only.
 train_exit=json.loads((r/"jobs/benchmark2027_anypos_v4_train_a800_v1/exit.json").read_text())
 runtime="src/metrics/acwm/src/acwm_eval/anypos_v2/runtime.py"
 import hashlib
 current=Path.cwd()/runtime;old=subprocess.check_output(["git","show",train_exit["code_commit"]+":"+runtime])
 assert hashlib.sha256(old).hexdigest()==sha(current)
 terminal={}
 for name in ["train_a800_v1","eval_a800_v1","diagnostics_v1","continuation_v1","failure_details_v1"]:
  p0=r/"jobs"/("benchmark2027_anypos_v4_"+name)/"exit.json";ex=json.loads(p0.read_text());assert ex["exit_status"]==0;terminal[name]=ref(p0)
 ledger=[json.loads(v) for v in (r/"resource_usage.jsonl").read_text().splitlines()]
 gpu=[{"identity":v["identity"],"seconds":v["A800_GPU_bound_seconds"],"exit":v["exit_status"],"peak_MiB":v["peak_device_memory_MiB"]} for v in ledger if v["A800_GPU_bound_seconds"]]
 sec=sum(x["seconds"] for x in gpu);assert sec<43200
 bytes_before=sum(p.stat().st_size for p in r.rglob("*") if p.is_file())
 metadata={"schema_version":"benchmark2027.anypos.v4fresh.delivery.v1","pipeline_execution":"PASS","reader_validity":"TASK_LIMITED_KNOWN_SCENE_GT","decision":"RETAIN_FIXED_CHECKPOINT_WITH_SCENE_AND_VISIBILITY_LIMITS","completed_at":datetime.datetime.now(datetime.timezone.utc).isoformat(),"run_id":r.name,"training":ref(paths["train_a800_v1"]),"evaluation":ref(paths["eval_a800_v1"]),"diagnostics":ref(paths["diagnostics_v1"]),"failure_details":ref(paths["failure_details_v1"]),"AI_visual_review":ref(out/"AI_visual_review.json"),"checkpoint":tr["checkpoint"],"initialization":init,"sampled_frame_counts":dict(counts),"episode_counts":dict(episodes),"test_summary":pooled,"thresholds":ev["thresholds"],"all25_tasks_trained":True,"whole_episode_layout_split":True,"exact_prior_indomain_episode_overlap":0,"source_demo_families_disjoint":False,"terminal_job_evidence":terminal,"runtime_matches_formal_training_commit":True,"float64_error_check":{"max_xyz_difference_m":max(v["max_xyz_difference_m"] for v in di["scipy_float64_checks"]),"max_rotation_difference_deg":max(v["max_rotation_difference_deg"] for v in di["scipy_float64_checks"]),"threshold_boundary_disagreements":sum(v["threshold_boundary_disagreement_frames"] for v in di["scipy_float64_checks"])},"resource":{"A800_GPU_bound_seconds":sec,"A800_GPU_hours":sec/3600,"attempts":gpu,"budget_seconds":43200,"currency_cost":None,"historical_run_ledgers":"unchanged; not combined with RTX4090 hours"},"run_bytes_before_delivery":bytes_before,"scope":"Known25-scene clean-success GT test only; shared demonstration families. Task aggregate criteria do not guarantee every episode/frame. No independent human visibility labels; AI observations are diagnostic. RGB single-frame csx-dino regression, not DAD or temporal tracking. No generated-domain/formal B1 qualification. No test-driven retuning."}
 write(r/"experiment_metadata.json",metadata);write(out/"result.json",metadata)
 prior=json.loads((r/"recovery_latest.json").read_text())
 recovery={"schema_version":"benchmark2027.anypos.v4fresh.recovery.v2","updated_at":metadata["completed_at"],"run":str(r),"stage":"TRAIN_EVAL_DIAGNOSTIC_COMPLETE","pipeline_execution":"PASS","reader_validity":metadata["reader_validity"],"metadata":ref(r/"experiment_metadata.json"),"prior_recovery_snapshot":str(r/"recovery_training_start_v1.json"),"checkpoint":tr["checkpoint"],"next":"Complete documentation and scoped registration; preserve task-limited result. Any improvement/new training requires prospective development and new evaluation protocol; no reuse of this test for independent validation.","currency_cost":None,"prior_jobs":prior["prior_jobs"]}
 write(r/"recovery_completion_v1.json",recovery);write(r/"recovery_latest.json",recovery)
 print(json.dumps({"pipeline_execution":"PASS","test_summary":pooled,"A800_GPU_hours":sec/3600,"metadata":ref(r/"experiment_metadata.json")}),flush=True)
if __name__=="__main__":main()
