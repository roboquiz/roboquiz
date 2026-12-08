"""Postconditions and unchanged official B3 scoring for the registered prediction branches."""
from pathlib import Path
import json,sys
from .artifacts import checked,load,read,ref,write,empty_output
from .service_prediction import ah

def verify(result,output):
    import numpy as np
    r=read(result);out=empty_output(output);b=load(r["binding"]);q=load(r["qualification"])
    assert r["pipeline_execution"]=="PASS" and q["gate"]["status"]=="PASS"
    v=np.load(checked(r["prediction"]),allow_pickle=False);a=np.load(checked(b["actions"]),allow_pickle=False);chain=load(r["chain"])
    assert v.shape==(49,256,320,3) and v.dtype==np.uint8 and ah(v)==r["prediction_array_sha256"]
    assert a.shape==(48,14) and a.dtype==np.float32 and ah(a)==r["actions_sha256"]
    assert r["checkpoint_digest"]=="694ffcd955ed7292ce546bb7784c4063e5912f3e2673fdaa3c45b4f356d6aee5"
    assert r["future_gt_used"] is False and r["physical_time"]==b["physical_time"] and len(chain)==6
    root=Path(result).parent;assembled=[]
    for i,c in enumerate(chain):
        x=np.load(root/("chunk_%03d"%i)/"prediction.npy");act=np.load(root/("chunk_%03d"%i)/"action.npy")
        assert x.shape==(9,512,640,3) and x.dtype==np.uint8 and ah(x)==c["output_sha256"]
        assert np.array_equal(act,a[i*8:(i+1)*8]) and ah(act)==c["action_sha256"]
        nxt=x[-1].copy();nxt[256:,320:]=0;assert ah(nxt)==c["next_condition_sha256"]
        if i:assert c["input_condition_sha256"]==chain[i-1]["next_condition_sha256"]
        sm=c["service_metadata"];assert sm["sampling_seed"]==2027+1009*i and sm["future_condition_input_nonzero_count"]==0
        assert sm["action_sha256"]==c["action_sha256"] and sm["condition_frame_sha256"]==c["input_condition_sha256"]
        assert c["future_gt_used"] is False
        assembled.append(x[:,:256,:320] if i==0 else x[1:,:256,:320])
    assert np.array_equal(np.concatenate(assembled),v)
    report={"pipeline_execution":"PASS","result":ref(result),"prediction":r["prediction"],"binding":r["binding"],"qualification":r["qualification"],
         "shape":list(v.shape),"dtype":str(v.dtype),"chunk_chain":"PASS","future_gt_used":False,"frames":49,"chunks":6,"score_computed":False}
    write(out/"verification.json",report);return report

def score(registry,qualification,upstream,output):
    import numpy as np,cv2
    out=empty_output(output);reg=read(registry);q=read(qualification);assert q["gate"]["status"]=="PASS"
    for binding in q["source_bindings"].values():checked(binding)
    sys.path.insert(0,str(Path(upstream)/"src"))
    from worldsimprobe.common.video import read_video_rgb,time_aligned_video_mse
    from worldsimprobe.evaluation.task1_action_calibration.oracle_ratio import score_task1_oracle_ratio
    rows={}
    for branch,entry in reg.items():
        audit=load(entry["verification"]);assert audit["pipeline_execution"]=="PASS"
        r=load(audit["result"]);assert r["qualification"]==ref(qualification)
        v=np.load(checked(r["prediction"]),allow_pickle=False);assert v.shape==(49,256,320,3)
        assert r["physical_time"]==q["physical_time"]
        movie=out/(branch+".avi");writer=cv2.VideoWriter(str(movie),cv2.VideoWriter_fourcc(*"FFV1"),25.,(320,256));assert writer.isOpened()
        for frame in v:writer.write(cv2.cvtColor(frame,cv2.COLOR_RGB2BGR))
        writer.release();decoded,_=read_video_rgb(movie);assert np.array_equal(decoded,v)
        rows[branch]={"audit":entry["verification"],"result":audit["result"],"movie":ref(movie)}
    assert set(rows)=={"original","small","large"}
    timing={"frame_timestamps_sec":q["physical_time"]}
    measures={name:time_aligned_video_mse(Path(rows["original"]["movie"]["path"]),Path(rows[name]["movie"]["path"]),timing,timing) for name in ["small","large"]}
    assert all(v["frames"]==49 for v in measures.values())
    score=score_task1_oracle_ratio(small_mse=measures["small"]["mse"],large_mse=measures["large"]["mse"],simulator_small_mse=q["GT_small"],simulator_large_mse=q["GT_large"])
    result={"pipeline_execution":"PASS","metric":"B3_LAC","task":"push_T","episode":106,"seed":2027,
        "N_registered_groups":1,"N_scored_groups":1,"N_registered_prediction_branches":3,"N_completed_prediction_branches":3,
        "GT_qualification":ref(qualification),"score":score,"prediction_distances":measures,"rows":rows,
        "source_bindings":q["source_bindings"],"scope":"one indomain initial state, fixed EMA; native low-dimensional response calibration; not task-success or causal-reliability proof",
        "formal_split":"NOT_RUN","model_prediction_count":3,"new_reference_trials":0}
    write(out/"result.json",result);return result
def main():
    import argparse
    p=argparse.ArgumentParser();s=p.add_subparsers(dest="mode",required=True)
    a=s.add_parser("verify")
    for k in ["result","output"]:a.add_argument("--"+k,required=True)
    a=s.add_parser("score")
    for k in ["registry","qualification","upstream","output"]:a.add_argument("--"+k,required=True)
    a=vars(p.parse_args());mode=a.pop("mode");print(json.dumps((verify if mode=="verify" else score)(**a)))
