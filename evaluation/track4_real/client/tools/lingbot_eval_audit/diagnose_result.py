"""Read-only native prediction diagnostics against installed Piper SDK limits."""
import argparse,json,sys
from pathlib import Path
import numpy as np
if __package__ in (None,''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.pi05_eval_server.adapter import LOWER,UPPER,WIRE_NAMES

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--result',required=True);p.add_argument('--observation',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();result=json.loads(Path(a.result).read_text());obs=json.loads(Path(a.observation).read_text())
    raw=np.asarray(result['wireFutureActions']);current=np.asarray(obs['joint14'])
    assert raw.ndim==2 and raw.shape[1]==14 and np.isfinite(raw).all()
    bounded=np.clip(raw,LOWER,UPPER);changed=raw!=bounded
    joints=[i for i in range(14) if i not in [6,13]];grip=[6,13]
    delta=np.abs(raw-current)
    out={k:result[k] for k in ['model','checkpoint','checkpointStep','trainingStage','loadSec','inferenceSec','rawShape','peakAllocatedBytes','peakReservedBytes','finite','hardwareCommandsSent']}
    out.update(futureRows=len(raw),rawJointOutOfBoundsValues=int(changed[:,joints].sum()),
        rawGripperOutOfBoundsValues=int(changed[:,grip].sum()),
        maxJointExceedanceRadians=float(np.abs(raw-bounded)[:,joints].max()),
        maxGripperExceedanceMetres=float(np.abs(raw-bounded)[:,grip].max()),
        firstTargetMaxJointDeltaRadians=float(delta[0,joints].max()),
        maxJointDeltaFromObservationRadians=float(delta[:,joints].max()),
        rawGripperMinMetres=raw[:,grip].min(axis=0).tolist(),rawGripperMaxMetres=raw[:,grip].max(axis=0).tolist(),
        boundsSource='tools/pi05_eval_server/adapter.py: installed Piper SDK0.6.1 defaults; gripper0..0.08m',
        rawOutOfBounds=[dict(step=int(t),index=int(i),name=WIRE_NAMES[i],raw=float(raw[t,i]),lower=float(LOWER[i]),upper=float(UPPER[i])) for t,i in np.argwhere(changed)],
        hardwareReady=False,diagnosticsOnly=True,rawActionsUnmodified=True)
    Path(a.output).write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items() if k!='rawOutOfBounds'},ensure_ascii=False))

if __name__=='__main__':main()
