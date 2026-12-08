"""Post-hoc identity/execution/video audit; never feeds evaluation data to policy."""
import argparse
import hashlib
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image
import yaml

from .gateway import DEFAULT_RUN
from .planning import CAMS,FrozenPlan,digest


def write_video(path,frames):
    with av.open(str(path),"w") as output:
        from fractions import Fraction
        stream=output.add_stream("libx264",rate=Fraction(25,4))
        stream.width=frames.shape[2];stream.height=frames.shape[1];stream.pix_fmt="yuv420p"
        for array in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(array,format="rgb24")):output.mux(packet)
        for packet in stream.encode():output.mux(packet)


def decode_video(path):
    with av.open(str(path)) as source:
        count=0
        for frame in source.decode(video=0):
            assert frame.width>0 and frame.height>0
            count+=1
    assert count>0
    return dict(path=str(path),frames=count,bytes=path.stat().st_size)


def verify(out):
    summary=json.loads((out/"loop_result.json").read_text())
    assert summary["status"] in ("PASS_INTEGRATION_NONCONTACT","PASS_DEGRADED_REAL_ONLY")
    case=json.loads((out/"case.json").read_text())
    loaded=json.loads((out/"actual_layout_loading.json").read_text())
    assert loaded["sha256"]==case["layout_sha256"]
    assert hashlib.sha256(Path(case["runtime"]).read_bytes()).hexdigest()==case["runtime_sha256"]
    runtime=json.loads(Path(case["runtime"]).read_text())
    top=yaml.safe_load((out/"bench/env_cfg/arx_x5.yml").read_text())
    for name in ("sim","scene","camera","robot"):
        expected=runtime[name]
        if name=="sim":expected.update(device="cuda:0",seed=[0]);expected["scene"]["num_envs"]=1
        if name=="robot":
            for robot in expected["robots"]:robot["need_planner"]=False
        actual=yaml.safe_load((out/"bench/env_cfg"/name/(top["config"][name]+".yml")).read_text())
        assert actual==expected,"Staged runtime config mismatch: "+name
    assert yaml.safe_load((out/"bench/task/RoboDojo/config"/(case["member"]["task"]+".yml")).read_text())==runtime["task_env"]
    checks=[]
    for result in summary["decisions"]:
        d=out/result.get("decision_directory",f'decision_{result["index"]:02d}')
        snapshot=json.loads((d/"snapshot.json").read_text())
        pixels={c:np.asarray(Image.open(d/(c+".png")).convert("RGB")) for c in CAMS}
        fingerprint=digest(dict(state=snapshot["state"],step=snapshot["status"].get("step"),
            instruction=snapshot["instruction"],grips=snapshot["grips"],
            images={c:hashlib.sha256(p.tobytes()).hexdigest() for c,p in pixels.items()}))
        assert fingerprint==snapshot["fingerprint"]
        plans=[];previews=[]
        for i in range(3):
            p=d/f"plan_{i}";manifest=json.loads((p/"plan.json").read_text())
            with np.load(p/"actions.npz",allow_pickle=False) as saved:
                plan=FrozenPlan(manifest["plan_id"],manifest["snapshot_hash"],manifest["spec"],
                    saved["joint14"].copy(),saved["nominal_ee20"].copy(),manifest["active_steps"])
                np.testing.assert_allclose(saved["action_timestamps"],np.arange(1,33)/25,atol=0,rtol=0)
            plan.verify();assert plan.snapshot_hash==fingerprint;plans.append(plan)
            if result.get("effective_mode",result["mode"])!="without":
                folder=d/f"preview_{i}"
                with np.load(folder/"prediction.npz",allow_pickle=False) as archive:
                    metadata=json.loads(str(archive["metadata"].item()));frames={c:archive[c].copy() for c in CAMS}
                assert metadata["plan_id"]==plan.plan_id and metadata["snapshot_hash"]==fingerprint
                assert metadata["action_sha256"]==hashlib.sha256(plan.ee20.tobytes()).hexdigest()
                assert metadata["steps"]==25 and metadata["seed"]==0 and metadata["checkpoint_step"]==50000
                for camera,shape in zip(CAMS,[(9,256,320,3),(9,128,160,3),(9,128,160,3)]):
                    assert frames[camera].shape==shape and frames[camera].dtype==np.uint8
                    video=folder/(camera+".mp4")
                    if not video.exists():write_video(video,frames[camera])
                    assert decode_video(video)["frames"]==9
                previews.append(frames)
        assert len({p.joint_targets.tobytes() for p in plans})==3
        choice=json.loads((d/"choice.json").read_text())
        selected=plans[choice["choice"]["candidate_index"]]
        assert selected.plan_id==result["selected_plan_id"]
        trace=[json.loads(line) for line in (d/"execution.jsonl").read_text().splitlines()]
        assert len(trace)==result["native_actions"]==result.get("requested_prefix_steps",8)
        for i,event in enumerate(trace):
            assert event["plan_id"]==selected.plan_id and event["index"]==i
            np.testing.assert_array_equal(event["native_action"],selected.joint_targets[i])
            assert abs(event["actual_dt_s"]-.04)<1e-6
            assert max(event["position_error_m"])<=.005 and max(event["rotation_error_deg"])<=.5
        audit=dict(decision=result["index"],snapshot_verified=True,all_three_plan_hashes_verified=True,
            exact_frozen_prefix_verified=True,native_actions=len(trace),actual_25hz=True,
            max_position_tracking_error_m=max(max(e["position_error_m"]) for e in trace),
            max_rotation_tracking_error_deg=max(max(e["rotation_error_deg"]) for e in trace),
            display_permutation=choice["display_permutation"],effective_mode=choice.get("effective_mode",result["mode"]))
        if previews:
            audit["action_condition_sensitivity_future_mae_255"]={c:[
                float(np.abs(previews[i][c][1:].astype(float)-previews[j][c][1:]).mean())
                for i,j in [(0,1),(0,2),(1,2)]] for c in CAMS}
            # Every fourth native action aligns with one future prediction frame.
            prediction=previews[choice["choice"]["candidate_index"]]
            audit["shadow_alignment_by_time_s"]={}
            for index in range(1,min(8,len(trace)//4)+1):
                metrics={}
                for c in CAMS:
                    predicted=prediction[c][index].astype(float)
                    actual=np.asarray(Image.open(d/f"executed_{index*4-1:02d}_{c}.png").resize(
                        (predicted.shape[1],predicted.shape[0]),Image.Resampling.BILINEAR)).astype(float)
                    mse=float(np.square(predicted-actual).mean())
                    metrics[c]=dict(mae_255=float(np.abs(predicted-actual).mean()),
                        psnr_db=float(10*np.log10(255**2/max(mse,1e-12))))
                audit["shadow_alignment_by_time_s"][f"{index*.16:.2f}"]=metrics
        checks.append(audit)
    native=[decode_video(p) for p in sorted((out/"bench/eval_result").rglob("*.mp4"))]
    assert len(native)==3
    report=dict(passed=True,scope="identity, exact execution, clock, full video decode, post-hoc pixel diagnostics only",
        exact_source_layout_and_staged_runtime_verified=True,
        decisions=checks,native_videos=native,native_task_success=summary.get("native_task_success"),
        method_effectiveness_claimed=False,
        limitations="Pixel metrics include static background and VAE error; they do not establish useful action ranking or contact validity.")
    target=out/"verification.json";version=1
    while target.exists():
        version+=1;target=out/f"verification_{version:02d}.json"
    with target.open("x") as stream:stream.write(json.dumps(report,indent=2)+"\n")
    return report


def main():
    parser=argparse.ArgumentParser();parser.add_argument("name");args=parser.parse_args()
    report=verify(DEFAULT_RUN/args.name)
    print(json.dumps(dict(passed=report["passed"],decisions=len(report["decisions"]),native_videos=len(report["native_videos"]))))


if __name__=="__main__":main()
