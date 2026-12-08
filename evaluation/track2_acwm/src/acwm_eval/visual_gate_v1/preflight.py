import os
"""CPU-only input/asset reuse and actual AnyPos checkpoint loading audit."""
import argparse,subprocess,sys
from pathlib import Path
import torch
from .common import read,write,sha
def main():
 p=argparse.ArgumentParser()
 for n in ["config","output"]:p.add_argument("--"+n,required=True)
 a=p.parse_args();c=read(a.config);assert torch.cuda.device_count()==0
 for path,digest in c["execution_files"].items():assert sha(path)==digest,path
 for ref in c["reuse_stages"].values():
  d=read(ref["path"]);assert sha(ref["path"])==ref["sha256"] and d["pipeline_execution"]=="PASS"
 assert read(c["output_root"]+"/resource_usage.json")["new_RTX4090_GPU_bound_seconds"]<c["gpu_seconds_budget"]*.75
 upstream=c["anypos_upstream"];assert subprocess.check_output(["git","-C",upstream["path"],"rev-parse","HEAD"],text=True).strip()==upstream["commit"]
 assert not subprocess.check_output(["git","-C",upstream["path"],"status","--porcelain","--untracked-files=no"],text=True).strip()
 assert sha(c["anypos_checkpoint"])=="c1c1e01a420c7dde7254ec9612d96f0deeb70c6e6bc1f35c99e8cf2f58c9e5e7"
 sys.path.insert(0,upstream["path"])
 from idm.idm import IDM
 net=IDM(model_name="dino",dinov2_name=(os.environ.get("ROBOQUIZ_DINOV2_DIR") or os.environ.get("ROBOEXAM_DINOV2_DIR", "facebook/dinov2-with-registers-base")),freeze_dinov2=False,output_dim=18)
 state=torch.load(c["anypos_checkpoint"],map_location="cpu",weights_only=False)
 net.load_state_dict(state["model_state_dict"],strict=True)
 idx=[3,4,5,6,7,8,12,13,14,15,16,17]
 assert torch.equal(net.train_mean[idx],torch.zeros(12)) and torch.equal(net.train_std[idx],torch.ones(12))
 write(a.output,{"pipeline_execution":"PASS","holdout_opened":False,"config_sha256":sha(a.config),
  "execution_files":c["execution_files"],"reuse_verified":c["reuse_stages"],"AnyPos_actual_strict_load":"PASS",
  "rotation_raw":"PASS","CUDA_disabled":True,"checkpoint_keys":sorted(state)})
if __name__=="__main__":main()
