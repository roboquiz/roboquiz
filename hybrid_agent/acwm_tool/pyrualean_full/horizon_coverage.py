"""Offline geometric-intent coverage; does not claim measured contact."""
import json,argparse
from pathlib import Path
import numpy as np
from .config import RUN,WINDOWS
from .openai_transport import save
from pyrualean.hosts import robodojo_kinematics as kin


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    progress=json.loads((RUN/'preliminary_openai15_progress_v2.json').read_text());groups=[]
    for condition in ('h128','h256','h384'):
        episode=RUN/'episodes'/progress['planned'][condition];rows=[];h=32*WINDOWS[condition]
        for d in sorted((episode/'decisions').glob('*')):
            if not (d/'selection.json').exists():continue
            b=json.loads((d/'bundle.json').read_text());s=json.loads((d/'selection.json').read_text())
            if b['effective_mode']!='synthetic':continue
            snapshot=json.loads((d/'snapshot.json').read_text());plan=json.loads((d/('plan_'+str(s['candidate_index']))/'plan.json').read_text())
            previous={arm:kin.tcp(kin.fk(arm,snapshot['state'][arm+'_arm_joint_state'])) for arm in ('left','right')}
            trace=[json.loads(x) for x in (d/'execution.jsonl').read_text().splitlines()] if (d/'execution.jsonl').exists() else []
            observed=sum(bool(x.get('post_observation_available')) for x in trace);strokes=[]
            for j,step in enumerate(plan['spec']['steps']):
                if step['op']!='move':continue
                arm=step['arm'];a=np.asarray(previous[arm]);z=np.asarray(step['xyz']);start=plan['boundaries'][j-1] if j else 0;end=plan['boundaries'][j]
                if a[2]<=.81 and z[2]<=.81 and np.linalg.norm(a[:2]-z[:2])>=.02:
                    strokes.append(dict(start_control=start,end_control=end,start_time_s=start/25.,end_time_s=end/25.,
                        horizon_overlap_controls=max(0,min(end,h)-start),actually_observed_overlap_controls=max(0,min(end,observed)-start)))
                previous[arm]=z
            rows.append(dict(decision=str(d),selected=s['candidate_id'],horizon_controls=h,actually_observed_controls=observed,low_horizontal_strokes=strokes,
                has_geometric_stroke=bool(strokes),horizon_reaches_stroke=any(x['horizon_overlap_controls']>0 for x in strokes),
                same_plan_reaches_stroke_by_horizon={name:any(x['start_control']<32*WINDOWS[name] for x in strokes) for name in ('h128','h256','h384')},
                actual_execution_reaches_stroke=any(x['actually_observed_overlap_controls']>0 for x in strokes)))
        groups.append(dict(condition=condition,selected_synthetic_reviews=len(rows),with_low_horizontal_intent=sum(x['has_geometric_stroke'] for x in rows),
            horizon_reaches_stroke=sum(x['horizon_reaches_stroke'] for x in rows),actual_execution_reaches_stroke=sum(x['actual_execution_reaches_stroke'] for x in rows),
            same_plan_horizon_coverage={name:sum(x['same_plan_reaches_stroke_by_horizon'][name] for x in rows) for name in ('h128','h256','h384')},
            selected_observed_controls=sum(x['actually_observed_controls'] for x in rows),
            observed_controls_beyond_original_forecast=sum(max(0,x['actually_observed_controls']-h) for x in rows),decisions=rows))
    save(args.output,dict(status='MEASURED_GEOMETRIC_INTENT',groups=groups,
        rule='Same prespecified intent rule as the causal source: both move endpoints z<=0.81m and XY distance>=0.02m. Contact force is unavailable; this is not proof of contact or success.',
        continuation_policy='A fresh preview regenerates ACWM. continue_selected uses fresh real feedback and the immutable plan, without regenerating ACWM on every <=32-control slice. Beyond-original-forecast controls are explicitly counted.',
        mechanism_changed=False,online_vlm_received_this_analysis=False))
    print(json.dumps([{k:v for k,v in x.items() if k!='decisions'} for x in groups],indent=2))


if __name__=='__main__':main()
