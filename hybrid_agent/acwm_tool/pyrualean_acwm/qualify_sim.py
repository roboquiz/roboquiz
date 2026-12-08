"""Actual observation/FK/action-clock qualification; no success-rate claim."""
import argparse
import json
import time
import traceback

import numpy as np
from PIL import Image
from pyrualean.hosts import robodojo_kinematics as kin

from .gateway import DEFAULT_RUN
from .planning import Snapshot,joint14,nominal_ee20,measured_ee20,pose_errors,compile_move,execute_prefix
from .sim import simulator


def main():
    p=argparse.ArgumentParser();p.add_argument("--gpu",type=int,default=0);p.add_argument("--name",required=True)
    p.add_argument("--boot-timeout",type=int,default=300);args=p.parse_args()
    out=DEFAULT_RUN/args.name;out.mkdir(parents=True,exist_ok=False)
    started=time.time();result=dict(status="BOOT_ERROR")
    try:
        with simulator(out,gpu=args.gpu,boot_timeout=args.boot_timeout,_prepared=True) as toolkit:
            env=toolkit._primitives.env;grips={"left":1.,"right":1.}
            snapshot=Snapshot.capture(env,grips)
            for arm in kin.ARMS:
                if float(snapshot.state[arm+"_ee_joint_state"][0])<.9:raise RuntimeError("Initial known-open gripper contract failed")
            initial=nominal_ee20(joint14(snapshot.state,grips));measured=measured_ee20(snapshot.state,grips)
            position,angle=pose_errors(initial,measured)
            if max(position)>.001 or max(angle)>.5:raise RuntimeError("FK/SDK frame calibration failed")
            xyz=kin.tcp(kin.fk("right",snapshot.state["right_arm_joint_state"]))+np.array([0,.02,.02])
            plan=compile_move(snapshot,dict(label="small free-space forward/up motion",arm="right",xyz=xyz.tolist(),path="auto"))
            plan.save(out/"plan")
            def record(i,obs,event):
                for cam in snapshot.images:Image.fromarray(obs["vision"][cam]["color"]).save(out/f"actual_{i:02d}_{cam}.png")
            trace,_=execute_prefix(env,snapshot,plan,steps=8,record=record)
            result=dict(status="PASS",initial_position_error_m=position,initial_rotation_error_deg=angle,
                        trace=trace,max_position_tracking_error_m=max(max(x["position_error_m"]) for x in trace),
                        measured_clock_verified=all("actual_dt_s" in x and abs(x["actual_dt_s"]-.04)<1e-6 for x in trace),
                        scope="initial frame, eight free-space actions; does not qualify contact dynamics")
    except Exception as exc:result.update(error=type(exc).__name__+": "+str(exc),traceback=traceback.format_exc()[-3500:])
    result["wall_s"]=time.time()-started
    out.mkdir(exist_ok=True,parents=True);(out/"qualification.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k!="trace"}),flush=True)
    return 0 if result["status"]=="PASS" else 1


if __name__=="__main__":raise SystemExit(main())
