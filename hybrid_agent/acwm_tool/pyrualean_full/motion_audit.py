"""Observation-only command/SDK audit. No tracking threshold alters execution."""
import json,time
import numpy as np
from PIL import Image
from pyrualean_acwm.planning import CAMS,plain,nominal_ee20,measured_ee20,pose_errors

def install(toolkit,out):
    env=toolkit._primitives.env;original=env.step;index=0;probe=None
    def step(action):
        nonlocal index,probe
        before=dict(env.get_status());pre=env.get_obs();forecast=getattr(toolkit,'_full_forecast',None)
        operation=getattr(toolkit,'_full_operation',None)
        # Prespecified first executed low-height move, not chosen by model outcome.
        if probe is None and operation and operation.get('op')=='move' and operation['xyz'][2]<=.86:
            probe=dict(start_step=int(before['step']),frames={c:[] for c in CAMS},commands=[],measured=[])
            for c in CAMS:Image.fromarray(np.asarray(pre['vision'][c]['color'],np.uint8)).save(out/('tracking_probe_'+c+'_initial.png'))
            (out/'tracking_probe.json').write_text(json.dumps(dict(rule='first executed move whose target TCP z <= .86m',
                operation=operation,anchor_client_step=before['step'],forecast_id=forecast['plan_id'] if forecast else None),indent=2)+'\n')
        obs,reward,done,info=original(action);after=dict(env.get_status());index+=1
        row=np.array([*action['left_arm_joint_state'],action['left_ee_joint_state'][0],
                      *action['right_arm_joint_state'],action['right_ee_joint_state'][0]],dtype=float)
        event=dict(index=index,client_before=before,client_after=after,command_joint14=row.tolist(),
            origin_tool=getattr(toolkit,'_full_active_tool',None),actual_joint_state={a:plain(obs['state'][a+'_arm_joint_state']) for a in ('left','right')},
            actual_measured_gripper_opening={a:float(obs['state'][a+'_ee_joint_state'][0]) for a in ('left','right')},
            no_tracking_gate=True,time_unix=time.time())
        valid=int(after['step'])==int(before['step'])+1
        event['post_observation_available']=valid
        if valid:
            measured=measured_ee20(obs['state'],dict(left=float(row[6]),right=float(row[13])))
            nominal=nominal_ee20(row);pos,rot=pose_errors(nominal,measured)
            event.update(nominal_issued_EE20=nominal.tolist(),SDK_link6_EE20_with_commanded_gripper=measured.tolist(),
                position_error_m=pos,rotation_error_deg=rot,actual_dt_s=after['simulation_time_s']-before['simulation_time_s'])
            if forecast:
                k=int(before['step'])-forecast['anchor_step']
                if 0<=k<len(forecast['ee20']):
                    p,r=pose_errors(forecast['ee20'][k],measured)
                    event.update(forecast_id=forecast['plan_id'],forecast_relative_action=k,
                        forecast_EE20=forecast['ee20'][k].tolist(),forecast_position_error_m=p,forecast_rotation_error_deg=r,
                        issued_vs_forecast_joint_max_rad=float(np.max(np.abs(row[[*range(6),*range(7,13)]]-forecast['joint14'][k,[*range(6),*range(7,13)]]))))
            if probe is not None and len(probe['commands'])<32:
                probe['commands'].append(row);probe['measured'].append(measured)
                for c in CAMS:
                    size=(320,256) if c==CAMS[0] else (160,128)
                    probe['frames'][c].append(np.asarray(Image.fromarray(np.asarray(obs['vision'][c]['color'],np.uint8)).resize(size,Image.Resampling.BILINEAR)))
                np.savez_compressed(out/'tracking_probe_actual.npz',joint14=np.asarray(probe['commands']),
                    measured_ee20=np.asarray(probe['measured']),**{c:np.asarray(f) for c,f in probe['frames'].items()})
        with (out/'physical_trace.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
        return obs,reward,done,info
    env.step=step
