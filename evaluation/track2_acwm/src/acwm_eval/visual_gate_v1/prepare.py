import argparse,subprocess
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from .common import read,write,sha,rgb,selected
def sheets(a,t,out):
 for start in range(0,len(a),16):
  canvas=Image.new("RGB",(1280,4*280),(20,20,20));d=ImageDraw.Draw(canvas)
  for j,i in enumerate(range(start,min(start+16,len(a)))):
   x=(j%4)*320;y=(j//4)*280
   canvas.paste(Image.fromarray(a[i]),(x,y))
   d.text((x+4,y+257),f"frame {i}  {t[i]:.2f} s",fill="white")
  canvas.save(out/f"frames_{start:03d}.jpg",quality=95)
def video(a,p):
 cmd=["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{a.shape[2]}x{a.shape[1]}","-r","25/6","-i","pipe:0","-c:v","libx264rgb","-crf","0","-preset","fast","-threads","2",str(p)]
 subprocess.run(cmd,input=a.tobytes(),check=True)
def main():
 p=argparse.ArgumentParser();p.add_argument("--config",required=True);p.add_argument("--output",required=True);p.add_argument("--split",required=True);p.add_argument("--freeze");p.add_argument("--controls",action="store_true");a=p.parse_args()
 cfg=read(a.config);out=Path(a.output);out.mkdir()
 rows=[]
 for x in selected(cfg,a.split,a.freeze):
  arr,t=rgb(x);variants={"original":arr}
  if a.controls and x["lane"]=="reference":
   import cv2
   variants["blur8"]=np.stack([cv2.GaussianBlur(f,(0,0),8) for f in arr])
   z=arr.copy();z[1::2]=0;variants["black_flash"]=z
   z=arr.copy();z[len(z)//2:,:,:100]=0;z[len(z)//2:,:,220:]=0;variants["arm_region_loss"]=z
   variants["static"]=np.repeat(arr[:1],len(arr),axis=0)
  for name,frames in variants.items():
   ident=x["id"] if name=="original" else x["id"]+"_"+name;dst=out/ident;dst.mkdir()
   if name=="original":npy=Path(x["source_array"])
   else:npy=dst/"rgb.npy";np.save(npy,frames,allow_pickle=False)
   video(frames,dst/"video.mp4");sheets(frames,t,dst)
   rows.append({**x,"id":ident,"synthetic":name!="original","control":name,"source_array":str(npy),"file_sha256":sha(npy),"shape":list(frames.shape),"video":str(dst/"video.mp4"),"video_sha256":sha(dst/"video.mp4"),"overview_dir":str(dst)})
 write(out/"result.json",{"pipeline_execution":"PASS","split":a.split,"rows":rows,"denominator":len(rows),"source_config_sha256":sha(a.config),"holdout_opened":a.split=="holdout"})
if __name__=="__main__":main()
