import argparse,json,re
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from .common import read,write,sha,rgb
PROMPT='You are checking whether robot structure is visually stable, not whether the task or commanded action is correct. The ANCHOR image is frame 0 of THIS SAME VIDEO, not a separate ground-truth video. Then there are N indexed consecutive frames. Inspect EVERY indexed frame separately. Compared with the anchor and adjacent frames, check for melting/shape changes, duplicated or detached robot segments, an arm or gripper turning into a different structure, severe blur that prevents reading the structure, and disappearance unexplained by ordinary occlusion or the camera boundary. Merely rotating/translating an intact arm, self-occlusion, holding an object, or moving outside the field of view is not a defect. Bowls are irrelevant. Use FAIL only for a clear visible structural defect, PASS for clearly intact structure, UNKNOWN if insufficiently clear. Do not assess only the first image. Return ONLY JSON: {"states":["PASS","FAIL","UNKNOWN"],"reason":"short evidence with indexed frame numbers"}. The states array MUST contain exactly N entries in indexed-frame order; each entry must be PASS, FAIL, or UNKNOWN. The example array is a schema example, not an answer.'
def main():
 p=argparse.ArgumentParser();p.add_argument("--config",required=True);p.add_argument("--inputs",required=True);p.add_argument("--output",required=True);p.add_argument("--limit",type=int);a=p.parse_args()
 c=read(a.config);data=read(a.inputs);out=Path(a.output);out.mkdir()
 from transformers import Qwen3VLForConditionalGeneration,AutoProcessor
 model=Qwen3VLForConditionalGeneration.from_pretrained(c["qwen"],torch_dtype=torch.bfloat16,attn_implementation="sdpa",local_files_only=True).cuda().eval()
 processor=AutoProcessor.from_pretrained(c["qwen"],local_files_only=True)
 write(out/"protocol.json",{"prompt":PROMPT,"model":c["qwen"],"dtype":"bfloat16","do_sample":False,"max_new_tokens":256,"chunk_frames":8,"overlap":1,"anchor":"same-video frame0","method_version":"arm_r2","attn_implementation":"sdpa"})
 results={}
 with torch.inference_mode():
  for x in data["rows"][:a.limit]:
   frames,t=rgb(x);dest=out/x["id"];dest.mkdir();parts=[]
   for start in range(0,len(frames)-1,7):
    indices=list(range(start,min(start+8,len(frames))))
    content=[{"type":"text","text":PROMPT+f" N={len(indices)}. ANCHOR follows:"},{"type":"image","image":Image.fromarray(frames[0])}]
    for j,i in enumerate(indices):content.extend([{"type":"text","text":f"local_frame={j}, video_frame={i}, time={t[i]:.2f}s"},{"type":"image","image":Image.fromarray(frames[i])}])
    messages=[{"role":"user","content":content}]
    text=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
    ins=processor(text=[text],images=[v["image"] for v in content if v["type"]=="image"],padding=True,return_tensors="pt").to("cuda")
    assert len(ins["image_grid_thw"])==len(indices)+1,"anchor/image token count mismatch"
    seq=model.generate(**ins,max_new_tokens=256,do_sample=False)
    reply=processor.batch_decode(seq[:,ins.input_ids.shape[1]:],skip_special_tokens=True)[0]
    try:
     parsed=json.loads(re.search(r"\{.*\}",reply,re.S).group())
     assert len(parsed["states"])==len(indices) and all(v in ["PASS","FAIL","UNKNOWN"] for v in parsed["states"])
     parsed["integrity"]="FAIL" if "FAIL" in parsed["states"] else "PASS" if all(v=="PASS" for v in parsed["states"]) else "UNKNOWN"
     parsed["local_frame_indices"]=[i for i,v in enumerate(parsed["states"]) if v!="PASS"]
    except Exception:parsed={"integrity":"UNKNOWN","defect":"parse_error","reason":"invalid structured reply","local_frame_indices":[]}
    part={"indices":indices,"physical_time":t[indices].tolist(),"reply":reply,"parsed":parsed}
    write(dest/f"chunk_{start:03d}.json",part);parts.append(part)
   states=[p["parsed"]["integrity"] for p in parts]
   state="FAIL" if "FAIL" in states else "PASS" if all(v=="PASS" for v in states) else "UNKNOWN"
   results[x["id"]]={"arm_integrity":state,"chunks":parts}
   write(dest/"result.json",results[x["id"]])
 write(out/"result.json",{"pipeline_execution":"PASS","input_sha256":sha(a.inputs),"protocol_sha256":sha(out/"protocol.json"),"rows":results})
if __name__=="__main__":main()
