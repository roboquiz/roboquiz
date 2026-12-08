import argparse,sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageDraw
from .common import read,write,sha,rgb
def main():
 p=argparse.ArgumentParser();p.add_argument("--config",required=True);p.add_argument("--inputs",required=True);p.add_argument("--output",required=True);p.add_argument("--limit",type=int);p.add_argument("--runtime",required=True);a=p.parse_args()
 c=read(a.config);data=read(a.inputs);out=Path(a.output);out.mkdir()
 sys.path.insert(0,str(Path(c["worldarena"])/"video_quality/processing/sam3"))
 from sam3.model.sam3_video_predictor import Sam3VideoPredictor
 rt=read(a.runtime)
 for k in ["sam3","bpe"]:assert sha(rt[k]["path"])==rt[k]["sha256"]
 predictor=Sam3VideoPredictor(checkpoint_path=rt["sam3"]["path"],bpe_path=rt["bpe"]["path"],async_loading_frames=False)
 results={}
 with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
  for x in data["rows"][:a.limit]:
   frames,t=rgb(x);dest=out/x["id"];dest.mkdir()
   session=predictor.handle_request({"type":"start_session","resource_path":x["video"]})["session_id"]
   # Upstream tracker point refinement requires cached detector outputs for EVERY subsequent frame.
   predictor.handle_request({"type":"add_prompt","session_id":session,"frame_index":0,"text":"robot gripper"})
   for warm in predictor.handle_stream_request({"type":"propagate_in_video","session_id":session,"propagation_direction":"forward","start_frame_index":0,"max_frame_num_to_track":None}):
    pass
   for oid,pts in [(1,[[49/320,148/256],[44/320,185/256]]),(2,[[280/320,150/256],[284/320,186/256]])]:
    first=predictor.handle_request({"type":"add_prompt","session_id":session,"frame_index":0,"points":pts,"point_labels":[1,0],"obj_id":oid})
   outputs={0:first["outputs"]}
   for result in predictor.handle_stream_request({"type":"propagate_in_video","session_id":session,"propagation_direction":"forward","start_frame_index":0}):
    outputs[int(result["frame_index"])]=result["outputs"]
   assert set(outputs)==set(range(len(frames))),"incomplete SAM frame sequence"
   raw=[]
   for i,v in sorted(outputs.items()):
    masks=np.asarray(v["out_binary_masks"]);ids=np.asarray(v["out_obj_ids"]);probs=np.asarray(v["out_probs"])
    np.savez_compressed(dest/f"masks_{i:03d}.npz",ids=ids,masks=masks,probs=probs,boxes=v["out_boxes_xywh"])
    objs=[]
    for oid,mask,prob in zip(ids,masks,probs):
     yy,xx=np.where(mask.squeeze())
     objs.append({"id":int(oid),"probability":float(prob),"area":len(xx),"centroid_xy":[float(xx.mean()),float(yy.mean())] if len(xx) else None})
    raw.append({"frame":i,"time":float(t[i]),"objects":objs})
   initial=raw[0]["objects"];sideids=[]
   for side in [0,1]:
    candidates=[o for o in initial if o["centroid_xy"] is not None and int(o["centroid_xy"][0]>=frames.shape[2]/2)==side]
    sideids.append(max(candidates,key=lambda o:o["probability"])["id"] if candidates else None)
   series=[]
   for r in raw:
    series.append([any(o["id"]==ident and o["probability"]>=.5 and o["area"]>=4 for o in r["objects"]) if ident is not None else False for ident in sideids])
   for start in range(0,len(frames),16):
    im=Image.new("RGB",(1280,1120));dr=ImageDraw.Draw(im)
    for j,i in enumerate(range(start,min(start+16,len(frames)))):
     ov=frames[i].copy();m=np.load(dest/f"masks_{i:03d}.npz")
     for oid,mask in zip(m["ids"],m["masks"]):
      color=np.array([255,70,40]) if int(oid) not in sideids else np.array([30,240,80])
      ov[mask.squeeze()]=(.55*ov[mask.squeeze()]+.45*color).astype(np.uint8)
     xx=j%4*320;yy=j//4*280;im.paste(Image.fromarray(ov),(xx,yy));dr.text((xx+3,yy+258),f"f{i} vis={series[i]}",fill="white")
    im.save(dest/f"overlay_{start:03d}.jpg",quality=94)
   rec={"initial_ids_left_right":sideids,"raw":raw,"visibility":series,"initialization":"fixed first-frame RGB positive gripper / negative forearm points; no test prompt adaptation","probability_threshold":.5,"minimum_mask_pixels":4,"raw_scores_not_interpolated":True}
   write(dest/"result.json",rec);results[x["id"]]=rec
   predictor.handle_request({"type":"close_session","session_id":session})
   torch.cuda.empty_cache()
 write(out/"result.json",{"pipeline_execution":"PASS","input_sha256":sha(a.inputs),"rows":results,"checkpoint_sha256":sha(rt["sam3"]["path"]),"prompt":"fixed image-normalized points arm_r2"})
if __name__=="__main__":main()
