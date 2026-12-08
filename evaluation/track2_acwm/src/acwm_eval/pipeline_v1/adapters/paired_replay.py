"""P3 paired-input audit. Privileged state remains on reference qualification side."""
from pathlib import Path
import json
from ..artifacts import ref, checked, load, write, empty_output

def inspect_episode(item):
    import h5py
    import numpy as np
    directory=Path(item["directory"]);m=load(item["manifest"])
    bindings={}
    for name in ["trajectory_hdf5","layout","runtime_resolved_config","scene_manifest","capture_contract"]:
        source=m["artifacts"][name];path=directory/Path(source["path"]).name
        bindings[name]=ref(path)
        if bindings[name]["sha256"]!=source["sha256"]:raise ValueError("source binding "+name)
    datasets={};summary={}
    with h5py.File(bindings["trajectory_hdf5"]["path"],"r") as f:
        def visit(name,obj):
            if isinstance(obj,h5py.Dataset):
                datasets[name]={"shape":list(obj.shape),"dtype":str(obj.dtype)}
        f.visititems(visit)
        for key in datasets:
            if any(s in key.lower() for s in ["valid","time_seconds","tick_index"]) and len(datasets[key]["shape"])<=2:
                x=np.asarray(f[key])
                if x.size and np.issubdtype(x.dtype,np.number):
                    summary[key]={"min":float(x.min()),"max":float(x.max()),"count":int(x.size),
                                  "nonzero":int(np.count_nonzero(x))}
        timeline=np.asarray(f["timeline/sim_time_seconds"])
        summary["sample_time"]={"n":len(timeline),"start":float(timeline[0]),"end":float(timeline[-1]),
                                "reversed":int(np.sum(np.diff(timeline)<0)),"duplicates":int(np.sum(np.diff(timeline)==0))}
    provenance=m["environment_provenance"];runtime=json.loads(Path(bindings["runtime_resolved_config"]["path"]).read_text())
    repo=Path(provenance["runtime_task_config"]["path"]).parents[3]
    existing={}
    for key,entry in provenance.items():
        if isinstance(entry,dict) and "path" in entry and "sha256" in entry:
            p=Path(entry["path"]);existing[key]={"path":str(p),"exists":p.is_file(),"expected_sha256":entry["sha256"]}
            if p.is_file():existing[key].update(actual_sha256=ref(p)["sha256"])
    return {"task":item["task"],"episode":item["episode"],"subset":"indomain","bindings":bindings,
            "datasets":datasets,"stream_summary":summary,"source_assets":existing,"runtime_repo":str(repo),
            "sim":runtime["sim"],"seed":m["scene_seed"],"instruction":m["instruction"],
            "initial_object_poses":m["initial_object_poses"],"terminal_validation":m["validation"],
            "event_telemetry":m["capture_profile"]["event_telemetry"],
            "execution":{k:v for k,v in m["execution"].items() if k not in ["action_attempts","skill_instances"]},
            "action_attempts":[{k:v for k,v in a.items() if k in ["kind","phase","start_sample_index","end_sample_index","start_sim_step","end_sim_step","active_arms"]} for a in m["execution"]["action_attempts"]],
            "robot_source_commit":m["robodojo_source"]["commit"],"pipeline_source_commit":m["pipeline_source"]["commit"],
            "reference_only":True,"contact_qualification":"MISSING" if not m["capture_profile"]["event_telemetry"]["enabled"] else "REQUIRES_ACTUAL_VALIDATION"}
def audit(spec_path,output):
    spec=json.loads(Path(spec_path).read_text());out=empty_output(output)
    for binding in spec["frozen_dependencies"].values():checked(binding)
    rows=[inspect_episode(item) for item in spec["inventory"]]
    result={"identity":spec["identity"],"spec":ref(spec_path),"pipeline_execution":"PASS",
            "rows":rows,"new_predictions":0,"reference_replays":0,"AIHC":0,
            "qualification":"AUDIT_ONLY_NOT_PAIR_QUALIFIED","budgets":spec["budgets"]}
    write(out/"audit.json",result)
    return {"pipeline_execution":"PASS","tasks":[r["task"] for r in rows],"new_predictions":0}

def audit_replay(directory,output):
    import numpy as np
    import h5py
    from PIL import Image,ImageDraw
    d=Path(directory);out=empty_output(output);r=json.loads((d/"result.json").read_text())
    checked(r["rgb"]);cfg=load(r["config"]);requested=json.loads((d/"requested_commands.json").read_text())
    applied=json.loads((d/"applied_commands.json").read_text());contacts=json.loads((d/"contact.json").read_text())
    assert r["pipeline_execution"]=="PASS" and len(requested)==len(applied)==len(contacts)==cfg["horizon_ticks"]
    rgb=np.load(checked(r["rgb"]),allow_pickle=False)
    for name in ["cam_head","cam_left_wrist","cam_right_wrist"]:
        x=rgb[name];assert x.shape==(cfg["frames"],480,640,3) and x.dtype==np.uint8
    assert np.allclose(r["physical_time"],np.arange(cfg["frames"])*.24,atol=1e-9,rtol=0)
    assert np.allclose([x["physical_time"] for x in contacts],np.arange(1,cfg["horizon_ticks"]+1)*.004,atol=1e-9,rtol=0)
    with h5py.File(checked(cfg["bindings"]["hdf5"]),"r") as f:
        source={k:np.asarray(f["control/applied/"+k]) for k in f["control/applied"]}
    maximum=0.;maximum_requested=0.;gripper_difference=0.
    mapping={name:name+"_joint_state" for name in ["left_arm","left_ee","right_arm","right_ee"]}
    assert set(requested[0])==set(mapping.values()),set(requested[0])
    branch=cfg["branches"][r["branch"]]
    for tick,req in enumerate(requested):
        index=min(tick,len(source["left_arm_joint_state"])-1)
        if branch.get("hold_after_tick") is not None:index=min(index,branch["hold_after_tick"]-1)
        for name in mapping:
            target=source[name+"_joint_state"][index].copy()
            if name==cfg["perturbation"]["arm"] and cfg["perturbation"]["start_tick"]<=tick<cfg["perturbation"]["end_tick"]:
                target[cfg["perturbation"]["joint_index"]]+=branch.get("delta_rad",0)
            maximum_requested=max(maximum_requested,float(np.max(np.abs(np.asarray(req[mapping[name]]["position"])-target))))
            assert np.array_equal(np.asarray(req[mapping[name]]["velocity"]),source[name+"_joint_velocity"][index])
        for arm in cfg["arms"]:
            full=np.r_[req[mapping[arm]]["position"],req[mapping[arm.replace("_arm","_ee")]]["position"]]
            actual=np.asarray(applied[tick][arm])[0]
            maximum=max(maximum,float(np.max(np.abs(full[:6]-actual[:6]))))
            gripper_difference=max(gripper_difference,float(np.max(np.abs(full[6:]-actual[6:]))))
            # Native MetaControl rate limits against actual gripper state then applies the X5 mimic.
            assert abs(actual[7]-actual[6])<=1e-6
    assert maximum_requested==0
    assert maximum<=1e-6,("native applied target differs",maximum)
    rows=json.loads((d/"object_poses.json").read_text())
    assert len(rows)==cfg["frames"]
    preview=Image.new("RGB",(320*4,240*2),"white");draw=ImageDraw.Draw(preview)
    ids=np.linspace(0,len(rgb["cam_head"])-1,8,dtype=int)
    for n,i in enumerate(ids):
        preview.paste(Image.fromarray(rgb["cam_head"][i]).resize((320,240)),((n%4)*320,(n//4)*240))
        draw.text(((n%4)*320+4,(n//4)*240+4),f'{i} t={r["physical_time"][i]:.2f}',fill="red")
    preview.save(out/"overview.jpg")
    report={"pipeline_execution":"PASS","source":ref(d/"result.json"),"config":ref(d/"config.json"),
            "artifacts":{p.name:ref(p) for p in d.iterdir() if p.is_file() and p.suffix in [".json",".npz"]},
            "frames":cfg["frames"],"ticks":cfg["horizon_ticks"],"maximum_applied_position_difference":maximum,
            "maximum_requested_source_difference":maximum_requested,"native_gripper_requested_applied_difference":gripper_difference,
            "gripper_contract":"unchanged MetaControl process_gripper_val rate limit20percent plus mimic1,0; difference retained, not treated as source arm mismatch","task_success":r["task_success"],
            "contact_positive_control":r["max_robot_object_force_N"]>1e-4,
            "complete_pair_qualification":False,"scope":"reference engineering only",
            "costcurrency":None}
    write(out/"verification.json",report)
    return {k:report[k] for k in ["pipeline_execution","task_success","contact_positive_control","maximum_applied_position_difference"]}
