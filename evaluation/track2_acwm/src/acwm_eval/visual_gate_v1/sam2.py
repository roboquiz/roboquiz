"""SAM2 primary whole-arm masks plus a separate fixed local observability proxy."""
import argparse
from pathlib import Path
import numpy as np
import torch
from .common import read,write,sha,rgb
from .sam_compare import sam2_run,local_prompts,sheets
from acwm_eval.sam2_gt_reader import EstimatedGTMaskReader

def local_support(masks):
 assert masks.ndim==4 and masks.shape[1]==2
 visible=(masks.sum((2,3))>=4)
 initial=[i+1 if visible[0,i] else None for i in range(2)]
 return initial,visible.tolist()

def reused(row,entry,times,nobjects):
 assert entry["id"]==row["id"] and entry["source_sha256"]==row["file_sha256"],"wrong RGB binding"
 assert sha(entry["mask_path"])==entry["mask_sha256"]
 z=np.load(entry["mask_path"],allow_pickle=False)
 assert np.array_equal(z["times"],times)
 assert np.array_equal(z["ids"],np.arange(1,nobjects+1))
 masks=z["masks"]
 assert masks.dtype==bool and masks.shape==(len(times),nobjects,*row["shape"][1:3])
 return masks,{"reused":True,"mask_path":entry["mask_path"],"mask_sha256":entry["mask_sha256"]}

def main():
 p=argparse.ArgumentParser()
 for n in ["config","inputs","output"]:p.add_argument("--"+n,required=True)
 a=p.parse_args();c=read(a.config);data=read(a.inputs);spec=c["sam2_execution"]
 for path,digest in c["execution_files"].items():assert sha(path)==digest,path
 out=Path(a.output);out.mkdir();assert torch.cuda.device_count()==1
 torch.backends.cuda.matmul.allow_tf32=False;torch.set_float32_matmul_precision("highest")
 legacy=read(spec["legacy_config"]);cache={}
 if data["split"]=="development":
  for mode,ref in spec["reuse"].items():
   d=read(ref["path"]);assert sha(ref["path"])==ref["sha256"]
   assert d["pipeline_execution"]=="PASS" and d["input_sha256"]==sha(a.inputs)
   assert d["method"]=="sam2_"+mode and d["precision"]=="float32_no_autocast_TF32_off"
   cache[mode]={r["id"]:r for r in d["rows"]}
 reader=None;results={};new=0;reuse=0
 for row in data["rows"]:
  frames,times=rgb(row);dest=out/row["id"];dest.mkdir();parts={}
  for mode,prompts in [("whole",legacy["prompts"]),("local",local_prompts())]:
   if row["id"] in cache.get(mode,{}):
    masks,ref=reused(row,cache[mode][row["id"]],times,len(prompts));reuse+=1
   else:
    if reader is None:reader=EstimatedGTMaskReader(read(legacy["qualification"]),legacy["weight"])
    logits,_=sam2_run(reader,frames,prompts,mode=="whole")
    assert logits.shape==(len(frames),len(prompts),*frames.shape[1:3]) and np.isfinite(logits).all()
    masks=logits>0;target=dest/mode;target.mkdir()
    np.savez_compressed(target/"logits.npz",logits=logits)
    np.savez_compressed(target/"masks.npz",masks=masks,times=times,ids=[x["object_id"] for x in prompts])
    sheets(frames,masks,times,target)
    ref={"reused":False,"mask_path":str(target/"masks.npz"),"mask_sha256":sha(target/"masks.npz"),
         "logits_path":str(target/"logits.npz"),"logits_sha256":sha(target/"logits.npz")}
    new+=1
   parts[mode]={**ref,"area_per_frame":masks.sum((2,3)).tolist()}
   if mode=="local":initial,visible=local_support(masks)
  results[row["id"]]={"source_sha256":row["file_sha256"],"initial_ids_left_right":initial,
    "visibility":visible,"parts":parts,"minimum_mask_pixels":4,
    "mask_logit_threshold":0,"no_probability_claim":True,"domain":row["lane"],
    "initialization":"fixed RGB prompts; whole=legacy boxes/points; local=registered housing positive/forearm negative",
    "role":"local mask support proxy only; whole mask never enters EEF decision"}
  write(dest/"result.json",results[row["id"]]);torch.cuda.empty_cache()
 write(out/"result.json",{"pipeline_execution":"PASS","method":"sam2_primary_with_local_proxy_v1",
  "input_sha256":sha(a.inputs),"config_sha256":sha(a.config),"split":data["split"],
  "rows":results,"N_all":len(results),"new_video_method_runs":new,"reused_video_method_runs":reuse,
  "whole_masks_not_eef_gate":True,"qualified_action_following":False})
if __name__=="__main__":main()
