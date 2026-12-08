"""Bounded development-only SAM2 replay and prompt-matched SAM3 comparison."""
import argparse,contextlib,sys,time
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image,ImageDraw
from .common import read,write,sha,rgb
from acwm_eval.sam2_gt_reader import EstimatedGTMaskReader,lossless_decode

def local_prompts():
 return [{"object_id":1,"points_xy":[[49,148],[44,185]],"labels":[1,0]},
         {"object_id":2,"points_xy":[[280,150],[284,186]],"labels":[1,0]}]

def sheets(frames,masks,times,dest):
 colors=np.array([[30,240,80],[255,90,35],[80,140,255]])
 for start in range(0,len(frames),8):
  im=Image.new("RGB",(1280,1120),(30,30,30));dr=ImageDraw.Draw(im)
  for j,i in enumerate(range(start,min(start+8,len(frames)))):
   raw=frames[i];ov=raw.copy()
   for k in range(masks.shape[1]):
    mask=masks[i,k];ov[mask]=(.6*ov[mask]+.4*colors[k]).astype(np.uint8)
   x=j%2*640;y=j//2*280
   im.paste(Image.fromarray(raw),(x,y));im.paste(Image.fromarray(ov),(x+320,y))
   dr.text((x+4,y+258),f"f{i} {times[i]:.2f}s raw | mask",fill="white")
  im.save(dest/f"overlay_{start:03d}.jpg",quality=94)

def sam2_run(reader,frames,prompts,whole):
 if whole:return reader.estimate(frames,prompts)["logits"],None
 with torch.inference_mode():
  with lossless_decode(reader.module):
   state=reader.model.init_state(frames,offload_video_to_cpu=True,offload_state_to_cpu=False,async_loading_frames=False)
  for p in prompts:
   reader.model.add_new_points_or_box(state,frame_idx=0,obj_id=p["object_id"],points=np.asarray(p["points_xy"],np.float32),labels=np.asarray(p["labels"],np.int32),normalize_coords=True)
  logits=[]
  for i,ids,m in reader.model.propagate_in_video(state,start_frame_idx=0):
   assert i==len(logits) and list(ids)==[1,2]
   logits.append(m[:,0].float().cpu().numpy())
  return np.stack(logits),None

def sam3_run(predictor,row,frames,prompts):
 cap=cv2.VideoCapture(row["video"]);decoded=[]
 while True:
  ok,f=cap.read()
  if not ok:break
  decoded.append(cv2.cvtColor(f,cv2.COLOR_BGR2RGB))
 cap.release();assert np.array_equal(np.stack(decoded),frames),"SAM3 decoded input differs"
 with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
  session=predictor.handle_request({"type":"start_session","resource_path":row["video"]})["session_id"]
  predictor.handle_request({"type":"add_prompt","session_id":session,"frame_index":0,"text":"robot gripper"})
  for _ in predictor.handle_stream_request({"type":"propagate_in_video","session_id":session,"propagation_direction":"forward","start_frame_index":0,"max_frame_num_to_track":None}):pass
  for p in prompts:
   # Upstream tracker represents boxes as first two point labels 2,3.
   pts=np.asarray(p["points_xy"],float);labels=p["labels"]
   if "box_xyxy" in p:
    pts=np.concatenate([np.asarray(p["box_xyxy"],float).reshape(2,2),pts])
    labels=[2,3]+labels
   pts=pts/np.array([frames.shape[2],frames.shape[1]])
   first=predictor.handle_request({"type":"add_prompt","session_id":session,"frame_index":0,"points":pts.tolist(),"point_labels":labels,"obj_id":p["object_id"]})
  raw={0:first["outputs"]}
  for v in predictor.handle_stream_request({"type":"propagate_in_video","session_id":session,"propagation_direction":"forward","start_frame_index":0}):
   raw[int(v["frame_index"])]=v["outputs"]
  assert set(raw)==set(range(len(frames)))
  masks=np.zeros((len(frames),len(prompts),*frames.shape[1:3]),bool);records=[]
  for i,v in sorted(raw.items()):
   ids=list(v["out_obj_ids"]);records.append({"frame":i,"ids":[int(z) for z in ids],"initialization_scores":np.asarray(v["out_probs"]).tolist()})
   for k,p in enumerate(prompts):
    if p["object_id"] in ids:masks[i,k]=v["out_binary_masks"][ids.index(p["object_id"])]
  predictor.handle_request({"type":"close_session","session_id":session})
 return masks,records

def main():
 p=argparse.ArgumentParser()
 for n in ["config","inputs","runtime","comparison","output"]:p.add_argument("--"+n,required=True)
 p.add_argument("--method",choices=["sam2_whole","sam2_local","sam3_whole"],required=True)
 a=p.parse_args();cfg=read(a.config);spec=read(a.comparison);data=read(a.inputs)
 assert data["split"]=="development" and sha(a.inputs)==spec["input_sha256"]
 out=Path(a.output);out.mkdir();assert torch.cuda.device_count()==1
 torch.backends.cuda.matmul.allow_tf32=False;torch.set_float32_matmul_precision("highest")
 legacy=read(spec["legacy_config"]);assert sha(spec["legacy_config"])==spec["legacy_config_sha256"]
 assert sha(legacy["qualification"])==legacy["qualification_sha256"]
 prompts=local_prompts() if a.method=="sam2_local" else legacy["prompts"]
 if a.method.startswith("sam2"):
  reader=EstimatedGTMaskReader(read(legacy["qualification"]),legacy["weight"])
 else:
  rt=read(a.runtime)
  for k in ["sam3","bpe"]:assert sha(rt[k]["path"])==rt[k]["sha256"]
  sys.path.insert(0,str(Path(cfg["worldarena"])/"video_quality/processing/sam3"))
  from sam3.model.sam3_video_predictor import Sam3VideoPredictor
  reader=Sam3VideoPredictor(checkpoint_path=rt["sam3"]["path"],bpe_path=rt["bpe"]["path"],async_loading_frames=False)
 results=[]
 for row in data["rows"]:
  if row["synthetic"]:continue
  frames,times=rgb(row);dest=out/row["id"];dest.mkdir();started=time.monotonic()
  if a.method.startswith("sam2"):
   logits,extra=sam2_run(reader,frames,prompts,a.method=="sam2_whole");assert np.isfinite(logits).all()
   masks=logits>0;np.savez_compressed(dest/"logits.npz",logits=logits)
  else:masks,extra=sam3_run(reader,row,frames,prompts)
  assert masks.shape==(len(frames),len(prompts),*frames.shape[1:3])
  f=dest/"masks.npz";np.savez_compressed(f,masks=masks,times=times,ids=[v["object_id"] for v in prompts])
  sheets(frames,masks,times,dest)
  rec={"id":row["id"],"lane":row["lane"],"source_sha256":row["file_sha256"],"mask_path":str(f),"mask_sha256":sha(f),"shape":list(masks.shape),"nonempty_frames":masks.any((2,3)).sum(0).tolist(),"area_per_frame":masks.sum((2,3)).tolist(),"seconds":time.monotonic()-started,"outputs":extra}
  write(dest/"result.json",rec);results.append(rec);torch.cuda.empty_cache()
 write(out/"result.json",{"pipeline_execution":"PASS","method":a.method,"split":"development","N_all":len(results),"rows":results,"prompts":prompts,"comparison_sha256":sha(a.comparison),"input_sha256":sha(a.inputs),"frozen_sam2_adapter_sha256":sha(Path(__file__).parents[1]/"sam2_gt_reader.py"),"precision":"float32_no_autocast_TF32_off" if a.method.startswith("sam2") else "official_SAM3_BF16_TF32_off","scope":"estimated RGB masks on explicit GT/ACWM domains; no simulator pixel truth; no accuracy claim from mask presence","review_status":"AI_REVIEW_PENDING"})
if __name__=="__main__":main()
