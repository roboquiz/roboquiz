"""Task-independent staged execution; score never runs readers."""
from pathlib import Path
from .artifacts import read as json_read, write, ref, sha, load, checked, empty_output
from .contracts import spec_load,public_input,validate_rgb_time
from .registry import METRICS

def plan(args):
    spec=spec_load(args.spec)
    samples=sum(len(c["episodes"]) for c in spec["tasks"].values())
    return {"schema":"acwm_execution_plan_v1","spec":ref(args.spec),"tasks":len(spec["tasks"]),
            "samples":samples,"metrics":spec["metrics"],"estimated_new_gpu_seconds":samples*50,
            "gpu_budget_seconds":spec["budget"]["new_GPU_seconds"],
            "legacy_use":"hash-bound historical evidence only; no cross-subset substitution",
            "reader_calls":{"A3":samples*2,"A4":samples*2,"A6":samples*2,"flow":samples*2,"mask":samples},
            "sample_selection":{t:{"subset":c["subset"],"episodes":c["episodes"]} for t,c in spec["tasks"].items()},
            "status":"READY_TO_PREPARE","models_loaded":False}

def prepare(args):
    import traceback
    import numpy as np
    from PIL import Image,ImageDraw
    from .adapters.curated_v3 import prepare_episode
    from .adapters.legacy_manifest import verify_legacy
    spec=spec_load(args.spec);out=empty_output(args.output)
    reuse=verify_legacy(spec);write(out/"legacy_verification.json",reuse)
    rows=[];bindings=[];initial=[]
    previous=json_read(args.resume) if args.resume else {"rows":[]}
    if args.resume and previous["spec"]!=ref(args.spec): raise ValueError("resume spec differs")
    prior={r["id"]:r for r in previous["rows"] if r["status"]=="READY"}
    prior_bindings={r["id"]:r for r in json_read(Path(args.resume).parent/"source_bindings.json")} if args.resume else {}
    for task,cfg in spec["tasks"].items():
        for episode in cfg["episodes"]:
            sid=task+"_"+str(episode)
            try:
                if sid in prior:
                    item=prior[sid];binding=prior_bindings[sid]
                    checked({"path":item["rgb"],"sha256":item["rgb_sha256"]})
                    checked({"path":item["times"],"sha256":item["times_sha256"]})
                    validate_rgb_time(np.load(item["rgb"]),np.load(item["times"]),spec["profile"])
                else:
                    item,binding=prepare_episode(spec,task,episode,out)
            except Exception as exc:
                item={"id":sid,"task":task,"status":"INELIGIBLE_INPUT" if "INELIGIBLE_INPUT:" in str(exc) else "ENGINEERING_ERROR","reason":str(exc)}
                (out/(sid+"_failure.txt")).write_text(traceback.format_exc())
                rows.append(item);continue
            rows.append(public_input(item));bindings.append(binding)
            rgb=np.load(item["rgb"],mmap_mode="r")
            initial.append((sid,np.array(rgb[0])))
            write(out/(sid+"_ready.json"),{"public":item,"binding":binding})
    sheets=[]
    for start in range(0,len(initial),8):
        batch=initial[start:start+8];w=spec["profile"]["width"];h=spec["profile"]["height"]
        canvas=Image.new("RGB",(w*2,(h+24)*4),"white");draw=ImageDraw.Draw(canvas)
        for n,(sid,frame) in enumerate(batch):
            x=n%2*w;y=n//2*(h+24);canvas.paste(Image.fromarray(frame),(x,y))
            draw.text((x+3,y+h+4),sid,fill="black")
        dest=out/("initial_"+str(start//8)+".jpg");canvas.save(dest,quality=95)
        sheets.append({"file":ref(dest),"ids":[s for s,_ in batch]})
    write(out/"initial_review.json",sheets)
    result={"schema":"acwm_public_inputs_v1","spec":ref(args.spec),"profile":spec["profile"],
            "expected_samples":sum(len(c["episodes"]) for c in spec["tasks"].values()),"rows":rows,
            "evidence_scope":spec["evidence_scope"],"prediction_status":spec["prediction_status"],
            "parent_inputs":ref(args.resume) if args.resume else None,"reused_samples":len(prior)}
    write(out/"source_bindings.json",bindings);write(out/"inputs.json",result)
    return {"expected":result["expected_samples"],"ready":sum(r["status"]=="READY" for r in rows),
            "input_manifest":ref(out/"inputs.json"),"errors":[r for r in rows if r["status"]!="READY"]}

def read(args):
    from .readers import run
    return run(args)

def score(args):
    from .scoring import run
    return run(args)

def verify(args):
    from .reporting import verify as run
    return run(args)

def report(args):
    from .reporting import report as run
    return run(args)
