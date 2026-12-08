"""CPU comparison of frozen mask outputs; agreement is not pixel accuracy."""
import argparse,subprocess
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from .common import read,write,sha,rgb
METHODS=["sam2_whole","sam3_whole","sam2_local","sam3_local"]
COLORS=np.array([[30,240,80],[255,90,35],[80,140,255]])
def overlay(frame,masks):
 image=frame.copy()
 for i,m in enumerate(masks):image[m]=(.6*image[m]+.4*COLORS[i]).astype(np.uint8)
 return image
def main():
 p=argparse.ArgumentParser()
 for k in ["inputs","sam2-whole","sam3-whole","sam2-local","sam3-local","output"]:p.add_argument("--"+k,required=True)
 a=p.parse_args();out=Path(a.output);out.mkdir()
 paths={k:getattr(a,k) for k in METHODS};ds={k:read(v) for k,v in paths.items()}
 records=[]
 for row in read(a.inputs)["rows"]:
  if row["synthetic"]:continue
  frames,t=rgb(row);masks={}
  for method in METHODS[:-1]:
   z=next(v for v in ds[method]["rows"] if v["id"]==row["id"])
   assert z["source_sha256"]==row["file_sha256"] and sha(z["mask_path"])==z["mask_sha256"]
   d=np.load(z["mask_path"]);assert np.array_equal(d["times"],t);masks[method]=d["masks"]
  old=Path(a.sam3_local).parent/row["id"];m=np.zeros((len(frames),2,*frames.shape[1:3]),bool)
  for i in range(len(frames)):
   z=np.load(old/f"masks_{i:03d}.npz");ids=z["ids"].tolist()
   for j,oid in enumerate([1,2]):
    if oid in ids:m[i,j]=z["masks"][ids.index(oid)]
  masks["sam3_local"]=m
  agree={}
  for target in ["whole","local"]:
   x,y=masks["sam2_"+target],masks["sam3_"+target];assert x.shape==y.shape
   intersection=(x&y).sum((2,3));union=(x|y).sum((2,3));vals=np.divide(intersection,union,out=np.full(intersection.shape,np.nan),where=union>0)
   agree[target]={"meaning":"inter-method IoU agreement, NOT truth accuracy","mean_by_object":np.nanmean(vals,axis=0).tolist(),"both_empty_frame_object_count":int((union==0).sum()),"frame_iou":[[None if not np.isfinite(v) else float(v) for v in line] for line in vals]}
  dest=out/row["id"];dest.mkdir();movie=[]
  for i,f in enumerate(frames):
   canvas=Image.new("RGB",(1600,280),(30,30,30));draw=ImageDraw.Draw(canvas)
   for k,(name,pixels) in enumerate([("original",f)]+[(name,overlay(f,masks[name][i])) for name in METHODS]):
    canvas.paste(Image.fromarray(pixels),(320*k,24));draw.text((320*k+3,5),f"{name} f{i} {t[i]:.2f}s",fill="white")
   movie.append(np.asarray(canvas))
  # Fixed diagnostic indices; no result-based sample selection.
  fixed=[0,8,16,24,32,40,48];sheet=Image.new("RGB",(1600,len(fixed)*280))
  for j,i in enumerate(fixed):sheet.paste(Image.fromarray(movie[i]),(0,j*280))
  sheet.save(dest/"comparison.jpg",quality=95)
  cmd=["ffmpeg","-v","error","-f","rawvideo","-pix_fmt","rgb24","-s","1600x280","-r","25/6","-i","pipe:0","-c:v","libx264","-crf","18","-pix_fmt","yuv420p","-threads","2",str(dest/"comparison.mp4")]
  subprocess.run(cmd,input=np.stack(movie).tobytes(),check=True)
  records.append({"id":row["id"],"lane":row["lane"],"agreement":agree,"all_frame_object_nonempty":{k:m.any((2,3)).sum(0).tolist() for k,m in masks.items()},"visuals":{"image":str(dest/"comparison.jpg"),"image_sha256":sha(dest/"comparison.jpg"),"video":str(dest/"comparison.mp4"),"video_sha256":sha(dest/"comparison.mp4")}})
 write(out/"result.json",{"pipeline_execution":"PASS","N_all":len(records),"rows":records,"fixed_visual_frames":[0,8,16,24,32,40,48],"reference_pixel_truth":False,"method_difference":"SAM2 float32 vs SAM3 official BF16; same original decoded RGB and registered points/boxes","references":{v:sha(v) for v in [a.inputs,*paths.values()]}})
if __name__=="__main__":main()
