"""Real VLM→frozen plans→LingBot predictions→choice→native execution loop."""
import argparse
import json
from pathlib import Path
import time
import traceback

import numpy as np
from PIL import Image

from .agent import propose,rank
from .gateway import DEFAULT_RUN,GatewayChat
from .planning import Snapshot,StalePlanError,compile_move,execute_prefix,plain,pose_errors,joint14,nominal_ee20,measured_ee20,CAMS
from .sim import simulator
from .world_model import LingbotClient,comparison_sheet


def current_only(snapshot,plans):
    frames={c:np.repeat(np.asarray(Image.fromarray(snapshot.images[c]).resize((320,256) if c==CAMS[0] else (160,128)))[None],9,axis=0) for c in CAMS}
    return [dict(frames=frames) for _ in plans]


def obtain_previews(world,snapshot,plans,d,mode,failure_policy):
    if mode=="without":return current_only(snapshot,plans),"without"
    try:
        return [world.preview(snapshot,p,d/f"preview_{i}") for i,p in enumerate(plans)],mode
    except Exception as exc:
        # Never show a partial, stale or misbound prediction as real evidence.
        (d/"preview_failure.json").write_text(json.dumps(dict(error=type(exc).__name__+": "+str(exc),
            policy=failure_policy,partial_previews_discarded=True),indent=2)+"\n")
        if failure_policy!="real-only" or mode=="shuffled":raise
        return current_only(snapshot,plans),"without"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name",required=True);parser.add_argument("--mode",choices=["correct","without","shuffled"],default="correct")
    parser.add_argument("--gpu",type=int,default=0);parser.add_argument("--case",type=int,default=0)
    parser.add_argument("--decisions",type=int,default=2);parser.add_argument("--world-model-url",default="http://127.0.0.1:19390")
    parser.add_argument("--prefix-steps",type=int,default=8,help="Native commands before real re-observation; 32 only for full-window shadow qualification")
    parser.add_argument("--candidate-file",type=Path)
    parser.add_argument("--preview-failure",choices=["stop","real-only"],default="real-only")
    args=parser.parse_args()
    if not 1<=args.decisions<=50:parser.error("decisions must be between 1 and 50")
    if not 1<=args.prefix_steps<=32:parser.error("prefix-steps must be between 1 and 32")
    out=DEFAULT_RUN/args.name
    if Path(args.name).name!=args.name or args.name in (".",".."):parser.error("name must be a single new directory name")
    # Reserve atomically outside the failure handler, which may only write our
    # own attempt. Reusing an identity must never overwrite an old result.
    out.mkdir(parents=True,exist_ok=False)
    started=time.time();summary=dict(status="BOOT_ERROR",mode=args.mode,decisions=[])
    client=GatewayChat();world=LingbotClient(args.world_model_url)
    try:
        with simulator(out,case_index=args.case,gpu=args.gpu,boot_timeout=300,_prepared=True) as toolkit:
            summary["status"]="RUNNING";summary["phase"]="initial_snapshot"
            env=toolkit._primitives.env;grips={"left":1.,"right":1.}
            decision=0;stale_retries=0
            while decision<args.decisions:
                suffix=f"_stale_retry{stale_retries}" if stale_retries else ""
                d=out/f"decision_{decision:02d}{suffix}";d.mkdir()
                snapshot=Snapshot.capture(env,grips)
                initial_nominal=nominal_ee20(joint14(snapshot.state,grips));actual=measured_ee20(snapshot.state,grips)
                position,angle=pose_errors(initial_nominal,actual)
                if max(position)>.001 or max(angle)>.5:raise RuntimeError("Observed SDK/FK frame mismatch")
                images=[]
                for camera,pixels in snapshot.images.items():
                    path=d/(camera+".png");Image.fromarray(pixels).save(path);images.append(path)
                (d/"snapshot.json").write_text(json.dumps(dict(state=snapshot.state,status=snapshot.status,grips=grips,
                    instruction=snapshot.instruction,fingerprint=snapshot.fingerprint),indent=2)+"\n")
                summary["phase"]="proposal"
                if args.candidate_file and decision==0:
                    specs=json.loads(args.candidate_file.read_text());proposal_response=None
                else:
                    errors=[]
                    for proposal_attempt in range(3):
                        try:
                            specs,proposal_response=propose(client,snapshot,images,feedback="; ".join(errors[-2:]))
                            plans=[compile_move(snapshot,spec) for spec in specs]
                            if len({p.joint_targets.tobytes() for p in plans})!=3:raise ValueError("Duplicate candidate action windows")
                            break
                        except (ValueError,KeyError,RuntimeError) as exc:
                            errors.append(str(exc))
                            (d/"proposal_failures.json").write_text(json.dumps(errors,indent=2)+"\n")
                            if proposal_attempt==2:raise
                (d/"candidate_specs.json").write_text(json.dumps(specs,indent=2)+"\n")
                (d/"proposal_response.json").write_text(json.dumps(proposal_response,indent=2)+"\n")
                summary["phase"]="compile"
                plans=[compile_move(snapshot,spec) for spec in specs]
                if len({p.joint_targets.tobytes() for p in plans})!=3:raise RuntimeError("Duplicate candidate action windows")
                for i,p in enumerate(plans):p.save(d/f"plan_{i}")
                summary["phase"]="preview"
                previews,effective_mode=obtain_previews(world,snapshot,plans,d,args.mode,args.preview_failure)
                permutation=[1,2,0] if effective_mode=="shuffled" else [0,1,2]
                sheet=comparison_sheet([previews[i] for i in permutation],plans,d/"candidate_comparison.png",synthetic=effective_mode!="without")
                if effective_mode=="without":
                    # Display explicitly identifies real-only control; do not pass off repeated images as predictions.
                    from PIL import ImageDraw
                    im=Image.open(sheet);ImageDraw.Draw(im).rectangle((0,0,im.width,24),fill="black")
                    ImageDraw.Draw(im).text((5,5),"CURRENT REAL OBSERVATION ONLY - NO PREDICTIONS",fill="white");im.save(sheet)
                summary["phase"]="rank"
                rank_errors=[]
                for rank_attempt in range(3):
                    try:
                        choice,response=rank(client,snapshot,plans,sheet,effective_mode);break
                    except (ValueError,KeyError,RuntimeError) as exc:
                        rank_errors.append(str(exc))
                        (d/"rank_failures.json").write_text(json.dumps(rank_errors,indent=2)+"\n")
                        if rank_attempt==2:raise
                (d/"choice.json").write_text(json.dumps(dict(choice=choice,response=response,display_permutation=permutation,
                       production_binding_enforced=effective_mode!="shuffled",effective_mode=effective_mode),indent=2)+"\n")
                selected=plans[choice["candidate_index"]]
                def record(i,obs,event):
                    for camera in CAMS:Image.fromarray(obs["vision"][camera]["color"]).save(d/f"executed_{i:02d}_{camera}.png")
                    with (d/"execution.jsonl").open("a") as stream:stream.write(json.dumps(event)+"\n")
                summary["phase"]="execute"
                try:trace,grips=execute_prefix(env,snapshot,selected,steps=args.prefix_steps,record=record)
                except StalePlanError as exc:
                    (d/"stale_replan.json").write_text(json.dumps(dict(error=str(exc),executed_actions=0,next="fresh_observation_and_recompile"),indent=2)+"\n")
                    stale_retries+=1
                    if stale_retries>2:raise
                    continue
                actual_clock=all(abs(e.get("actual_dt_s",-1)-.04)<1e-6 for e in trace)
                # This qualifies only a declared measured-state proxy error, never rewrites the training labels.
                max_position=max(max(e["position_error_m"]) for e in trace)
                max_rotation=max(max(e["rotation_error_deg"]) for e in trace)
                result=dict(index=decision,selected_plan_id=selected.plan_id,selected_candidate=choice["candidate_index"],
                    native_actions=len(trace),actual_clock_25hz=actual_clock,max_position_tracking_error_m=max_position,
                    proxy_position_within_5mm=max_position<=.005,mode=args.mode,effective_mode=effective_mode,
                    decision_directory=d.name,requested_prefix_steps=args.prefix_steps,
                    max_rotation_tracking_error_deg=max_rotation,proxy_rotation_within_half_degree=max_rotation<=.5)
                (d/"result.json").write_text(json.dumps(result,indent=2)+"\n");summary["decisions"].append(result)
                if not actual_clock:raise RuntimeError("Actual action clock did not pass")
                if max_position>.005:raise RuntimeError("Nominal EE proxy tracking exceeds 5mm qualification bound; stop before another model-guided decision")
                if max_rotation>.5:raise RuntimeError("Nominal EE rotation proxy exceeds 0.5 degree qualification bound")
                decision+=1;stale_retries=0
                if toolkit.episode_over():break
            summary["status"]="PASS_DEGRADED_REAL_ONLY" if any(x["mode"]!=x["effective_mode"] for x in summary["decisions"]) else "PASS_INTEGRATION_NONCONTACT"
            summary["native_task_success"]=toolkit.solved()
            summary["method_effectiveness_claimed"]=False
    except Exception as exc:
        if summary["status"]=="RUNNING":summary["status"]="FAILED_"+summary.get("phase","unknown").upper()
        summary.update(error=type(exc).__name__+": "+str(exc),traceback=traceback.format_exc()[-3500:])
    summary["wall_s"]=time.time()-started
    out.mkdir(exist_ok=True,parents=True);(out/"loop_result.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary),flush=True)
    return 0 if summary["status"] in ("PASS_INTEGRATION_NONCONTACT","PASS_DEGRADED_REAL_ONLY") else 1


if __name__=="__main__":raise SystemExit(main())
