"""P3 reference qualification using unchanged native WSP distances and gates."""
import argparse,json,sys
from pathlib import Path
from .artifacts import checked,load,ref,write,empty_output,read,array_sha
from .paired_gates import b3_gate,c3_physical_gate

def b3(original,repeat,small,large,upstream,output):
    import numpy as np
    from PIL import Image
    import cv2
    out=empty_output(output)
    sys.path.insert(0,str(Path(upstream)/"src"))
    from worldsimprobe.common.video import read_video_rgb,time_aligned_video_mse
    from worldsimprobe.evaluation.task1_action_calibration.oracle_ratio import score_task1_oracle_ratio
    dirs=dict(original=Path(original),repeat=Path(repeat),small=Path(small),large=Path(large))
    rows={};snapshots=[];times=None
    for name,d in dirs.items():
        result=read(d/"result.json");cfg=load(result["config"]);raw=np.load(checked(result["rgb"]),allow_pickle=False)["cam_head"]
        video=np.stack([np.asarray(Image.fromarray(f).resize((320,256),Image.Resampling.BILINEAR)) for f in raw])
        assert video.shape==(49,256,320,3) and video.dtype==np.uint8
        t=result["physical_time"]
        assert np.allclose(t,np.arange(49)*.24,atol=1e-9,rtol=0)
        if times is None:times=t
        assert t==times
        movie=out/(name+".avi");w=cv2.VideoWriter(str(movie),cv2.VideoWriter_fourcc(*"FFV1"),25.,(320,256));assert w.isOpened()
        for f in video:w.write(cv2.cvtColor(f,cv2.COLOR_RGB2BGR))
        w.release();decoded,_=read_video_rgb(movie);assert np.array_equal(decoded,video)
        np.save(out/(name+".npy"),video)
        snap=read(d/"initial_state.json");snapshots.append(snap)
        rows[name]={"result":ref(d/"result.json"),"movie":ref(movie),"array":ref(out/(name+".npy")),
                    "initial_state":ref(d/"initial_state.json"),"requested":ref(d/"requested_commands.json"),
                    "applied":ref(d/"applied_commands.json"),"task_success":result["task_success"],"array_sha256":array_sha(video)}
    same=all(s==snapshots[0] for s in snapshots)
    equal=read(dirs["original"]/"requested_commands.json")==read(dirs["repeat"]/"requested_commands.json") and read(dirs["original"]/"applied_commands.json")==read(dirs["repeat"]/"applied_commands.json")
    timing={"frame_timestamps_sec":times}
    measures={name:time_aligned_video_mse(Path(rows["original"]["movie"]["path"]),Path(rows[name]["movie"]["path"]),timing,timing) for name in ["small","large","repeat"]}
    assert all(v["frames"]==49 for v in measures.values())
    ds,dl,dn=[measures[k]["mse"] for k in ["small","large","repeat"]]
    gate=b3_gate(successes=[rows[k]["task_success"] for k in ["original","small","large"]],same_initial=same,repeat_actions_equal=equal,small=ds,large=dl,noise=dn)
    result={"pipeline_execution":"PASS","gate":gate,"rows":rows,"measurements":measures,"same_exported_initial":same,
            "repeat_actions_equal":equal,"GT_small":ds,"GT_large":dl,"repeat_noise":dn,
            "official_self_control":score_task1_oracle_ratio(small_mse=ds,large_mse=dl,simulator_small_mse=ds,simulator_large_mse=dl),
            "source_bindings":{name:ref(Path(upstream)/name) for name in ["src/worldsimprobe/common/video.py","src/worldsimprobe/evaluation/task1_action_calibration/oracle_ratio.py"]},
            "physical_time":times,"new_predictions":0,"scope":"native GT gate only; model action binding still required; internal PhysX warmstart not serialized"}
    write(out/"qualification.json",result)
    return {k:result[k] for k in ["pipeline_execution","gate","same_exported_initial","repeat_actions_equal","GT_small","GT_large","repeat_noise"]}

def c3(replay,positive,output):
    import numpy as np
    from scipy.spatial.transform import Rotation
    d=Path(replay);out=empty_output(output);r=read(d/"result.json");cfg=load(r["config"]);rows=read(d/"contact.json")
    pos=read(Path(positive)/"result.json");setup=read(d/"contact_setup.json");start=read(d/"initial_state.json")["objects"]
    translation={};rotation={}
    # Native rigid transforms are xyzw; task poses are wxyz.
    for i,label in enumerate(cfg["dynamic_labels"]):
        trace=np.asarray([x["object_transforms"][i] for x in rows])
        origin=np.asarray(start[label])
        translation[label]=float(np.max(np.linalg.norm(trace[:,:3]-origin[:3],axis=1)))
        rot=Rotation.from_quat(trace[:,3:7]);r0=Rotation.from_quat(origin[[4,5,6,3]])
        rotation[label]=float(np.max((r0.inv()*rot).magnitude()))
    force=max(x["max_robot_object_force_N"] for x in rows)
    other=max(x["max_robot_other_force_N"] for x in rows) if all("max_robot_other_force_N" in x for x in rows) else None
    gate=c3_physical_gate(contacts_enabled=setup["disabled"] is False,observed_ticks=len(rows),expected_ticks=cfg["horizon_ticks"],
        positive_contact_control=pos["max_robot_object_force_N"]>1e-4,robot_target_force=force,robot_other_force=other,
        target_translation=max(translation.values()),target_rotation=max(rotation.values()))
    result={"pipeline_execution":"PASS","gate":gate,"source":ref(d/"result.json"),"contact":ref(d/"contact.json"),
            "positive":ref(Path(positive)/"result.json"),"max_robot_target_force_N":force,"max_robot_other_force_N":other,
            "translation_m":translation,"rotation_rad":rotation,"new_predictions":0}
    write(out/"qualification.json",result);return result

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="mode",required=True)
    b=sub.add_parser("b3")
    for name in ["original","repeat","small","large","upstream","output"]:b.add_argument("--"+name,required=True)
    c=sub.add_parser("c3")
    for name in ["replay","positive","output"]:c.add_argument("--"+name,required=True)
    a=vars(p.parse_args());mode=a.pop("mode");print(json.dumps((b3 if mode=="b3" else c3)(**a)))
