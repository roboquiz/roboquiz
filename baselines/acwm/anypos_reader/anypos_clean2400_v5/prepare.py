"""CPU-only preparation; frozen labels and full source video intervals."""
import argparse,json,math,time,traceback
from pathlib import Path
from . import data
from .data import ref
from .record import write
def main():
 p=argparse.ArgumentParser();p.add_argument("--spec",required=True);p.add_argument("--attempt",type=int,default=1);a=p.parse_args();sp=Path(a.spec);s=json.loads(sp.read_text());r=Path(s["run"]);assert (r/"provenance/governance/run_claim.json").is_file()
 out=r/("prepare_cpu_v%d"%a.attempt);out.mkdir(exist_ok=False);begin=time.monotonic()
 try:
  aud=data.audit(sp,r/("audit_v%d"%a.attempt));print(json.dumps({"stage":"AUDIT_PASS","sampled_frames":aud["sampled_frames"],"tasks":aud["tasks"]}),flush=True)
  cache=data.cache(sp,r/("audit_v%d/result.json"%a.attempt),r/("cache_v%d"%a.attempt));n=cache["sampled_frames"]["train"]
  recipe=dict(schema_version="benchmark2027.anypos.clean2400.v5.ddp8.recipe.v1",spec=ref(sp),data=ref(r/("cache_v%d/result.json"%a.attempt)),epochs=2,steps=2*math.ceil(n/256),expected_images=2*n,effective_batch=256,local_microbatch=32,microbatch=64,workers=8,world_size=8,learning_rate=0.0002142857142857143,backbone_lr_multiplier=.1,weight_decay=.01,precision="bf16_autocast_fp32_master",optimizer="AdamW",loss="SmoothL1_beta.01_xyz_train_standardized_rot6d_raw",scheduler="cosine_10pct_warmup",gradient_clip=1,save_interval=800,seed=2027,checkpoint_selection="fixed_final_only",init="pretrained_DINOv2_fresh_seeded_head",deterministic_algorithms=True,cublas_workspace_config=":4096:8",output_dim=18,sampler="two_complete_uniform_frame_permutations_seed2027_plus_epoch; eight rank shards; final uneven batch weighted exactly",augmentation="same distribution; deterministic independent rank streams")
  rp=r/("recipe_resolved_v%d.json"%a.attempt);write(rp,recipe)
  write(out/"result.json",{"pipeline_execution":"PASS","spec":ref(sp),"audit":ref(r/("audit_v%d/result.json"%a.attempt)),"cache":ref(r/("cache_v%d/result.json"%a.attempt)),"recipe":ref(rp),"sampled_frames":cache["sampled_frames"],"wall_seconds":time.monotonic()-begin,"GPU_seconds":0,"currency_cost":None})
 except Exception:
  write(out/"failure.json",{"traceback":traceback.format_exc(),"wall_seconds":time.monotonic()-begin,"GPU_seconds":0});raise
if __name__=="__main__":main()
