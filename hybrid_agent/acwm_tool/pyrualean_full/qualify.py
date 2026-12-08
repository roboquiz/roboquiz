"""Real-model prefix/continuation qualification, never an episode completion."""
import json,time
from pathlib import Path
import numpy as np
from PIL import Image
from .config import RUN
from .foresight import predict
from .plans import Plan
from pyrualean_acwm.planning import CAMS,Snapshot

def qualify_multiwindow(attempt):
    out=RUN/'qualification'/('multiwindow_'+attempt);out.mkdir(exist_ok=False)
    # Frozen development state only; no held-out inference during qualification.
    source=RUN/'episodes/dev_push_T_ID2_none_02/decisions'
    d=next(p for p in sorted(source.iterdir()) if (p/'selection.json').exists())
    a=json.loads((d/'snapshot.json').read_text())
    snapshot=Snapshot(a['state'],a['status'],a['grips'],a['instruction'],{c:np.asarray(Image.open(d/(c+'_real.png')).convert('RGB')) for c in CAMS},a['fingerprint'])
    meta=json.loads((d/'plan_0/plan.json').read_text())
    with np.load(d/'plan_0/actions.npz',allow_pickle=False) as f:
        plan=Plan(meta['plan_id'],meta['snapshot_hash'],meta['spec'],f['joint14'].copy(),f['nominal_ee20'].copy(),tuple(meta['boundaries']),meta['active_steps'])
    plan.verify();started=time.time()
    frames,records=predict(snapshot,plan,3,out/'three_windows')
    first,one=predict(snapshot,plan,1,out/'one_window')
    for c in CAMS:
        if len(frames[c])!=25 or not np.array_equal(frames[c][:9],first[c]):raise RuntimeError('Common first window differs')
    for w in (1,2):
        with np.load(out/f'three_windows/window_{w-1}.npz',allow_pickle=False) as p:
            import hashlib
            for c in CAMS:
                if records[w]['input_image_sha256'][c]!=hashlib.sha256(p[c][-1].tobytes()).hexdigest():raise RuntimeError('Predicted RGB continuation mismatch')
    result=dict(status='PASS',attempt=attempt,source_development_decision=str(d),frames_by_horizon=[9,17,25],
        native_actions_by_horizon=[32,64,96],rate_hz=25,steps=25,window_seeds=[0,1,2],
        first_window_identical=True,later_conditions='previous predicted RGB only; no future ground truth',
        seconds=time.time()-started,qualification_only=True,full_episode_success_claim=False,records=records)
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    with (RUN/'qualification/real_multiwindow.json').open('x') as f:f.write(json.dumps(result,indent=2)+'\n')
    return result
