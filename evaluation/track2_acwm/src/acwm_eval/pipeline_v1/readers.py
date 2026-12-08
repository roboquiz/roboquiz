"""GPU stages consume only bound public RGB/time, never HDF5 or oracle."""
import time
from pathlib import Path
from .artifacts import ref,sha,load,read,write,checked,empty_output,cache_key
from .contracts import spec_load,validate_rgb_time,public_input
from .bindings import controls,make_reader

def selected_mask_frames(mask_rgb,logits):
    import numpy as np
    area=(logits>0).sum((2,3)).astype(float)
    change=np.max(np.abs(np.diff(area,axis=0)),axis=1)
    relative=area/np.maximum(area[:1],1)
    return sorted(set([0,len(mask_rgb)//2,len(mask_rgb)-1,int(np.argmax(change))+1,
                       int(np.unravel_index(np.argmin(relative),relative.shape)[0])]))

def mask_panel(video,times,result,selected,path,sid):
    import numpy as np
    import cv2
    panels=[]
    colors=np.array([[0,255,0],[255,80,0],[80,120,255]])
    for i in selected:
        overlay=video[i].copy()
        for j in range(len(result["object_ids"])):
            m=result["logits"][i,j]>0;col=colors[j%len(colors)]
            overlay[m]=(.6*overlay[m]+.4*col).astype(np.uint8)
            cs,_=cv2.findContours(m.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay,cs,-1,col.tolist(),1)
        header=np.full((22,video.shape[2]*2,3),255,np.uint8)
        cv2.putText(header,sid+" frame "+str(i)+" t="+format(times[i],".2f"),(3,15),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,0),1)
        panels.append(np.concatenate([header,np.concatenate([video[i],overlay],axis=1)],axis=0))
    cv2.imwrite(str(path),cv2.cvtColor(np.concatenate(panels,axis=0),cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,95])

def run(args):
    import numpy as np
    import torch
    import cv2
    spec=spec_load(args.spec);package=read(args.inputs)
    if package["spec"]!=ref(args.spec): raise ValueError("prepared spec mismatch")
    assert torch.cuda.device_count()==1
    jobs=read(Path(spec["run"])/"resource_usage.json")["jobs"]
    used=sum(j.get("GPU_bound_seconds",0) for j in jobs if j["identity"].startswith("benchmark2027_mf_"))
    if used>=spec["budget"]["new_GPU_seconds"]: raise ValueError("registered GPU budget exhausted")
    out=empty_output(args.output);name=args.reader
    ready=[public_input(r) for r in package["rows"] if r["status"]=="READY"]
    if name=="mask":
        review=read(args.review)
        if review["inputs"]!=ref(args.inputs) or review["reviewer_type"]!="AI_GPT":
            raise ValueError("initial prompt review binding")
        allowed=set(review["accepted_ids"])
        ready=[r for r in ready if r["id"] in allowed]
        prompts=load(spec["sam_config"])["prompts"]
        torch.backends.cuda.matmul.allow_tf32=False
        torch.set_float32_matmul_precision("highest")
    else: allowed=None
    reader=make_reader(name,spec);rows=[]
    for item in ready:
        checked({"path":item["rgb"],"sha256":item["rgb_sha256"]})
        checked({"path":item["times"],"sha256":item["times_sha256"]})
        video=np.load(item["rgb"]);times=np.load(item["times"])
        validate_rgb_time(video,times,spec["profile"])
        variants=["original"] if name=="mask" else spec["protocol"]["controls_gpu"]
        for control in variants:
            start=time.time();v=controls(video,control);sid=item["id"]
            record={"id":sid,"task":item["task"],"control":control,"reader":name,
                    "rgb_sha256":item["rgb_sha256"],"times_sha256":item["times_sha256"],
                    "cache_key":cache_key(rgb_sha256=item["rgb_sha256"],times_sha256=item["times_sha256"],
                       role=item["role"]+":"+control,recipe=spec["profile"],
                       protocol={"metric":spec["protocol"],"reader":name,"assets":spec["assets"],"sam":spec["sam_config"]},
                       bindings=spec["bindings"])}
            dest=out/(sid+"_"+control+".npz")
            if name=="A3":
                result=reader.extract(v)
                arrays={k:x for k,x in result.items() if isinstance(x,np.ndarray)}
                record["raw_norm"]=result["raw_norm"]
            elif name=="A4":
                arrays={"middle":reader.reconstruct(v)}
            elif name=="A6":
                arrays={"features":reader[0].extract(v)}
                record["motion"]=reader[1].measure(v,fps=1/spec["profile"]["dt"])
            elif name=="flow":
                result=reader.sequence(v,times)
                arrays={k:x for k,x in result.items() if isinstance(x,np.ndarray)}
                record["units"]=result["units"]
                assert result["finite"].all()
            elif name=="mask":
                result=reader.estimate(v,prompts)
                mask=result["robot_mask"]
                h,w=spec["profile"]["flow_hw"]
                small=np.stack([cv2.resize(m.astype(np.uint8),(w,h),interpolation=cv2.INTER_NEAREST).astype(bool) for m in mask])
                arrays={"logits":result["logits"],"mask_rgb":mask,"mask":small,"times":times,"object_ids":result["object_ids"]}
                selected=selected_mask_frames(mask,result["logits"])
                page=out/(sid+"_review.jpg");mask_panel(video,times,result,selected,page,sid)
                record.update(estimated_GT=True,simulator_GT=False,review_status="PENDING_SAMPLED_AI_REVIEW",
                              review_page=ref(page),review_frames=selected,
                              object_area_rgb=(result["logits"]>0).sum((2,3)).tolist(),
                              mask_area=small.sum((1,2)).tolist())
            else: raise ValueError(name)
            for k,a in arrays.items():
                if not np.isfinite(a).all(): raise ValueError("nonfinite reader array "+k)
            np.savez_compressed(dest,**arrays)
            record.update(artifact=ref(dest),array_shapes={k:list(v.shape) for k,v in arrays.items()},
                          elapsed_seconds=time.time()-start)
            write(out/(sid+"_"+control+"_record.json"),record);rows.append(record)
            print(name,sid,control,"saved",flush=True)
    result={"schema":"acwm_readout_v1","reader":name,"spec":ref(args.spec),"inputs":ref(args.inputs),
            "expected_samples":package["expected_samples"],"processed_samples":len(ready),"calls":len(rows),
            "rows":rows,"excluded":[{"id":r["id"],"reason":r.get("reason","initial prompt incompatible")} for r in package["rows"] if r["id"] not in {x["id"] for x in ready}],
            "frozen_bindings":spec["bindings"],"evidence_scope":spec["evidence_scope"]}
    write(out/"result.json",result)
    return {k:v for k,v in result.items() if k not in ("rows","frozen_bindings")}
