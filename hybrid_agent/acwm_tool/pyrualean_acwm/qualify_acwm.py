"""One recorded-control replay qualification, not online planning evidence."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
import urllib.request

import av
import numpy as np
from PIL import Image
import pyarrow.parquet as pq

from .lingbot_service import CODE, DATA, RUN, JOB, CAMS


def main():
    p=argparse.ArgumentParser();p.add_argument("--url",default="http://127.0.0.1:19390");p.add_argument("--name",default="qualification_acwm_replay_02");args=p.parse_args()
    row = next(json.loads(line) for line in (DATA/"test_index.jsonl").read_text().splitlines()
               if (json.loads(line)["case_id"]=="push_T/id/episode_000001"))
    out=RUN/args.name;out.mkdir(exist_ok=False)
    table=pq.read_table(DATA/row["parquet"])
    actions=np.asarray(table["action"].to_pylist(),np.float32)[:32]
    valid=np.asarray(table["action_valid"].to_numpy(),bool)[:32]
    assert valid.all() and actions.shape==(32,20)
    data={}
    for cam,hw in zip(CAMS,[(256,320),(128,160),(128,160)]):
        with av.open(str(DATA/row["videos"][cam])) as video:frame=next(video.decode(video=0)).to_ndarray(format="rgb24")
        data[cam]=np.asarray(Image.fromarray(frame).resize((hw[1],hw[0]),Image.Resampling.BILINEAR))
    metadata=dict(plan_id="qualification_recorded_controls_"+hashlib.sha256(actions.tobytes()).hexdigest(),
        snapshot_hash=hashlib.sha256(b"".join(a.tobytes() for a in data.values())).hexdigest(),
        instruction=row["instruction"],model_condition_semantics="recorded_measured_next_EE20; offline replay qualification only")
    buf=BytesIO();np.savez_compressed(buf,metadata=json.dumps(metadata),actions=actions,**data)
    request=urllib.request.Request(args.url+"/predict",buf.getvalue(),headers={"Content-Type":"application/octet-stream","Authorization":"Bearer "+(JOB/"acwm.token").read_text().strip()})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request,timeout=180) as response:raw=response.read()
    (out/"prediction.npz").write_bytes(raw)
    sys.path.insert(0,str(CODE))
    from benchmark2027.scripts.evaluate_fdm_videos import write_video,tshape
    with np.load(BytesIO(raw),allow_pickle=False) as archive:
        result=json.loads(str(archive["metadata"].item()));frames=[archive[c] for c in CAMS]
        assert all(a.shape[0]==9 for a in frames)
        videos={cam:write_video(out/(cam+".mp4"),parts) for cam,parts in zip(CAMS,frames)}
        Image.fromarray(tshape([a[-1] for a in frames])).save(out/"predicted_last_frame.png")
    result.update(scope="HTTP backend single recorded-control window; no policy/action-selection claim",source_case=row,videos=videos,passed=True)
    (out/"result.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:result[k] for k in ["passed","frames_per_camera","seconds","checkpoint_step","cuda_peak_allocated_bytes"]}))


if __name__=="__main__":main()
