import argparse,json,re
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from .common import read,write,sha,rgb
PROMPT="""Assess only the visual structural integrity of the two robot arms and grippers in these consecutive frames, not task success, bowl arrangement, action correctness, or whether motion is desirable. Normal rigid motion, self-occlusion behind another intact part, a gripper holding an object, or crossing the image boundary do not by themselves mean broken anatomy. Mark a defect only for clear severe blur that obscures robot structure, broken/disconnected/melted arm structure, or an arm/gripper unnaturally disappearing without plausible occlusion or leaving the view. Black/missing frames are a defect. Do not assume a video is real or generated. If insufficiently clear, use UNKNOWN. Return one JSON object only: {"integrity":"PASS"|"FAIL"|"UNKNOWN","defect":"none"|"blur"|"broken"|"disappearing"|"missing_frame"|"uncertain","local_frame_indices":[0],"reason":"brief concrete visual evidence"}."""
def main():
 p=argparse.ArgumentParser();p.add_argument("--config",required=True);p.add_argument("--inputs",required=True);p.add_argument("--output",required=True);p.add_argument("--limit",type=int);a=p.parse_args()
 c=read(a.config);data=read(a.inputs);out=Path(a.output);out.mkdir()
 from transformers import Qwen3VLForConditionalGeneration,AutoProcessor
 model=Qwen3VLForConditionalGeneration.from_pretrained(c["qwen"],torch_dtype=torch.bfloat16,attn_implementation="sdpa",local_files_only=True).cuda().eval()
 processor=AutoProcessor.from_pretrained(c["qwen"],local_files_only=True)
 write(out/"protocol.json",{"prompt":PROMPT,"model":c["qwen"],"dtype":"bfloat16","do_sample":False,"max_new_tokens":256,"chunk_frames":8,"overlap":1,"attn_implementation":"sdpa"})
 results={}
 with torch.inference_mode():
  for x in data["rows"][:a.limit]:
   frames,t=rgb(x);dest=out/x["id"];dest.mkdir();parts=[]
   for start in range(0,len(frames)-1,7):
    indices=list(range(start,min(start+8,len(frames))))
    content=[{"type":"text","text":PROMPT}]
    for j,i in enumerate(indices):content.extend([{"type":"text","text":f"local_frame={j}, video_frame={i}, time={t[i]:.2f}s"},{"type":"image","image":Image.fromarray(frames[i])}])
    messages=[{"role":"user","content":content}]
    text=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
    ins=processor(text=[text],images=[Image.fromarray(frames[i]) for i in indices],padding=True,return_tensors="pt").to("cuda")
    seq=model.generate(**ins,max_new_tokens=256,do_sample=False)
    reply=processor.batch_decode(seq[:,ins.input_ids.shape[1]:],skip_special_tokens=True)[0]
    try:
     parsed=json.loads(re.search(r"\{.*\}",reply,re.S).group())
     assert parsed["integrity"] in ["PASS","FAIL","UNKNOWN"] and isinstance(parsed["local_frame_indices"],list)
     assert all(isinstance(j,int) and 0<=j<len(indices) for j in parsed["local_frame_indices"])
    except Exception:parsed={"integrity":"UNKNOWN","defect":"parse_error","reason":"invalid structured reply","local_frame_indices":[]}
    part={"indices":indices,"physical_time":t[indices].tolist(),"reply":reply,"parsed":parsed}
    write(dest/f"chunk_{start:03d}.json",part);parts.append(part)
   states=[p["parsed"]["integrity"] for p in parts]
   state="FAIL" if "FAIL" in states else "PASS" if all(v=="PASS" for v in states) else "UNKNOWN"
   results[x["id"]]={"arm_integrity":state,"chunks":parts}
   write(dest/"result.json",results[x["id"]])
 write(out/"result.json",{"pipeline_execution":"PASS","input_sha256":sha(a.inputs),"protocol_sha256":sha(out/"protocol.json"),"rows":results})
if __name__=="__main__":main()
