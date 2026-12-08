import argparse,sys
from pathlib import Path
import numpy as np
import torch
from .common import read,write,sha,rgb
from acwm_eval.perceptual import import_official_module,git_head
def main():
 p=argparse.ArgumentParser();p.add_argument("--config",required=True);p.add_argument("--inputs",required=True);p.add_argument("--output",required=True);p.add_argument("--runtime",required=True);a=p.parse_args()
 c=read(a.config);data=read(a.inputs);out=Path(a.output);out.mkdir()
 assert git_head(Path(c["worldarena"]))==c["worldarena_commit"]
 rt=read(a.runtime)
 for k in ["musiq","vfimamba"]:assert sha(rt[k]["path"])==rt[k]["sha256"]
 vq=Path(c["worldarena"])/"video_quality"
 iq=import_official_module(vq,"imaging_quality")
 model=iq.MUSIQ(pretrained_model_path=rt["musiq"]["path"]).cuda().eval()
 scores={}
 with torch.inference_mode():
  for x in data["rows"]:
   frames,t=rgb(x);vals=[]
   for f in frames:
    v=model(torch.from_numpy(f.copy()).permute(2,0,1)[None].float().cuda()/255)
    vals.append(float(v.item())/100)
   scores[x["id"]]={"quality_mean":float(np.mean(vals)),"quality_per_frame":vals,"quality_p05":float(np.quantile(vals,.05))}
 del model;torch.cuda.empty_cache()
 ms=import_official_module(vq,"motion_smoothness_metrics")
 motion=ms.MotionSmoothnessMetric(Path(rt["vfimamba"]["path"]),"cuda")
 with torch.inference_mode():
  for x in data["rows"]:
   frames,t=rgb(x);triples=[]
   for i in range(0,len(frames)-2,2):
    diff=float(np.mean(np.abs(frames[i].astype(np.float32)-frames[i+2].astype(np.float32))))
    val=None if diff<1 else motion._compute_scores(list(frames[i:i+3]))
    triples.append({"frame_indices":[i,i+1,i+2],"time":t[i:i+3].tolist(),"raw_diff":diff,"score":val,"skipped":diff<1})
   valid=[v["score"] for v in triples if v["score"] is not None]
   row={**scores[x["id"]],"motion_raw":float(np.mean(valid)) if valid else None,"motion_upstream_empty_value":0 if not valid else None,"motion_triples":triples}
   write(out/(x["id"]+".json"),row);scores[x["id"]]=row
 write(out/"result.json",{"pipeline_execution":"PASS","input_sha256":sha(a.inputs),"worldarena_commit":c["worldarena_commit"],"rows":scores,"weights":{str(p):sha(p) for p in [Path(rt["musiq"]["path"]),Path(rt["vfimamba"]["path"])]}})
if __name__=="__main__":main()
