"""Bounded local Cosmos replay; only initial RGB, registered actions and public instruction reach the service."""
import json,sys,hashlib,subprocess,time
from pathlib import Path
from .artifacts import ref,checked,load,read,write,empty_output
def ah(x):
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def replay(attempt):
    import numpy as np
    from PIL import Image
    m=read(attempt);b=load(m["binding"]);q=load(m["qualification"])
    assert q["gate"]["status"]=="PASS"
    for path,sha in m["code"].items():checked({"path":path,"sha256":sha})
    actions=np.load(checked(b["actions"]),allow_pickle=False);assert actions.shape==(48,14) and actions.dtype==np.float32
    images=np.load(checked(b["initial"]),allow_pickle=False)
    sys.path.insert(0,m["service_root"]+"/src")
    from evaluation.acwm_closed_loop.packed_observation import pack_condition
    from evaluation.acwm_closed_loop.service_client import ACWMServiceClient
    images={k:np.asarray(Image.fromarray(images[k]).resize((320,256),Image.Resampling.BILINEAR)) for k in ("cam_head","cam_left_wrist","cam_right_wrist")}
    initial=pack_condition(images);out=empty_output(m["output"])
    write(out/"input_contract.json",{"binding":m["binding"],"actions_hash":ah(actions),"initial_hash":ah(initial),
          "public_instruction":m["instruction"],"seed":2027,"future_gt_used":False,"physical_time":b["physical_time"]})
    client=ACWMServiceClient("ws://127.0.0.1:19311",model_id="acwm-cosmos-ema-v1",token_file=m["token_file"],checkpoint_digest=m["checkpoint_digest"])
    current=initial;history=[];chain=[];head=[]
    client.reset(initial,seed=2027,state_source="gt_initial",instruction=m["instruction"])
    try:
        for i,action in enumerate(actions.reshape(6,8,14)):
            d=out/("chunk_%03d"%i);d.mkdir();start=time.time()
            payload=client.predict(action,history_frames=current[None],history_actions=np.asarray(history,dtype=np.float32).reshape((-1,8,14)),
                    instruction=m["instruction"],sampling_seed=2027+1009*i)
            frames=np.asarray(payload["future_frames"]);assert frames.shape==(9,512,640,3) and frames.dtype==np.uint8
            np.save(d/"prediction.npy",frames);np.save(d/"action.npy",action)
            meta=dict(payload.get("metadata",{}));nxt=frames[-1].copy();nxt[256:,320:]=0
            assert meta["sampling_seed"]==2027+1009*i and meta["action_sha256"]==ah(action)
            assert meta["condition_frame_sha256"]==ah(current) and meta["future_condition_input_nonzero_count"]==0
            item={"chunk_index":i,"input_condition_sha256":ah(current),"action_sha256":ah(action),"output_sha256":ah(frames),
                  "next_condition_sha256":ah(nxt),"service_metadata":meta,"elapsed_seconds":time.time()-start,"future_gt_used":False}
            write(d/"metadata.json",item);chain.append(item)
            head.append(frames[:,:256,:320] if i==0 else frames[1:,:256,:320])
            history.append(action);current=nxt
            print(json.dumps({"chunk":i,"seconds":item["elapsed_seconds"]}),flush=True)
    finally:client.trial_end()
    video=np.concatenate(head);assert video.shape==(49,256,320,3)
    np.save(out/"prediction_cam_head.npy",video);write(out/"chain.json",chain)
    for path,sha in m["code"].items():checked({"path":path,"sha256":sha})
    result={"pipeline_execution":"PASS","identity":m["identity"],"checkpoint_digest":m["checkpoint_digest"],"seed":2027,
          "binding":m["binding"],"qualification":m["qualification"],"frames":49,"actions":48,"chunks":6,
          "physical_time":b["physical_time"],"prediction":ref(out/"prediction_cam_head.npy"),"prediction_array_sha256":ah(video),
          "chain":ref(out/"chain.json"),"actions_sha256":ah(actions),"code_postcheck":"PASS","future_gt_used":False,
          "scope":"fixed EMA 4090 execution; not a metric score or bitwise A800 equivalence"}
    write(out/"result.json",result);return {"pipeline_execution":"PASS","identity":m["identity"],"frames":49}
def prepare(config,qualification,bindings,output):
    import shutil,numpy as np
    cfg=read(config);q=read(qualification);assert q["gate"]["status"]=="PASS"
    out=empty_output(output);old=Path(cfg["template_runtime"])
    code=read(old/"code_manifest.json")
    for path,sha in code.items():checked({"path":path,"sha256":sha})
    profile=read(old/"profile.json")
    assert profile["deployment"]["checkpoint_digest"]==cfg["checkpoint_digest"]
    code[str(Path(__file__).resolve())]=ref(__file__)["sha256"]
    rows=[]
    for branch,binding in bindings.items():
        b=read(binding);assert b["pipeline_execution"]=="PASS";checked(b["actions"]);checked(b["initial"])
        assert np.load(b["actions"]["path"]).shape==(48,14)
        identity=cfg["identity_prefix"]+"_"+branch+"_v1"
        j=Path(cfg["runtime_root"])/identity;j.mkdir()
        shutil.copy2(old/"profile.json",j/"profile.json")
        destination=Path(cfg["prediction_root"])/identity
        manifest={"identity":identity,"parent":Path(qualification).parent.name,"reason":"preregistered qualified c01 original/small/large fixed EMA prediction",
           "binding":ref(binding),"qualification":ref(qualification),"code":code,"checkpoint_digest":cfg["checkpoint_digest"],
           "service_root":cfg["service_root"],"instruction":cfg["instruction"],"token_file":str(j/"gateway.token"),"output":str(destination)}
        write(j/"attempt.json",manifest)
        (j/"run_replay.py").write_text("from acwm_eval.pipeline_v1.service_prediction import replay\nimport json\nprint(json.dumps(replay("+repr(str(j/"attempt.json"))+")))\n")
        combo=(old/"run_combo.sh").read_text().replace(str(old),str(j))
        combo=combo.replace('export PYTHONPATH="','export PYTHONPATH="'+cfg["package_source"]+':')
        assert str(j) in combo and cfg["package_source"] in combo
        (j/"run_combo.sh").write_text(combo)
        write(j/"source_binding.json",{"template_profile":ref(old/"profile.json"),"profile":ref(j/"profile.json"),
              "template_launcher":ref(old/"run_combo.sh"),"launcher":ref(j/"run_combo.sh"),"AIHC":False})
        assert (j/"profile.json").read_bytes()==(old/"profile.json").read_bytes()
        rows.append({"identity":identity,"runtime":str(j),"result":str(destination/"result.json"),"attempt":ref(j/"attempt.json"),"launcher":ref(j/"run_combo.sh")})
    write(out/"registry.json",{"pipeline_execution":"PASS","config":ref(config),"qualification":ref(qualification),"rows":rows,"new_predictions":0})
    return {"pipeline_execution":"PASS","prepared":len(rows),"AIHC":0}
def main():
    import argparse
    p=argparse.ArgumentParser();s=p.add_subparsers(dest="mode",required=True)
    a=s.add_parser("replay");a.add_argument("--attempt",required=True)
    a=s.add_parser("prepare")
    for k in ["config","qualification","bindings","output"]:a.add_argument("--"+k,required=True)
    args=vars(p.parse_args());mode=args.pop("mode")
    if mode=="prepare":args["bindings"]=read(args["bindings"])
    print(json.dumps((prepare if mode=="prepare" else replay)(**args)))
