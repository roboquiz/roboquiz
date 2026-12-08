"""Selected HDF5 RGB/time only. Privileged contents never reach GPU readers."""
from pathlib import Path
import json
from ..artifacts import sha, array_sha, ref
from ..contracts import validate_rgb_time

def prepare_episode(spec,task,episode,out):
    import h5py
    import numpy as np
    import cv2
    cfg=spec["tasks"][task];profile=spec["profile"]
    source=Path(spec["dataset"])/task/cfg["subset"]/("episode_"+str(episode))
    mp=source/"episode_manifest.json"
    m=json.loads(mp.read_text())
    entry=m["artifacts"]["trajectory_hdf5"]
    hp=source/Path(entry["path"]).name
    if sha(hp)!=entry["sha256"]: raise ValueError("source HDF hash mismatch")
    with h5py.File(hp,"r") as f:
        t=np.asarray(f["timeline/sim_time_seconds"],dtype=np.float64)
        if not np.isfinite(t).all() or not (np.diff(t)>=0).all(): raise ValueError("source timeline invalid")
        targets=profile["start_seconds"]+np.arange(profile["frame_count"])*profile["dt"]
        indices=np.array([int(np.argmin(abs(t-x))) for x in targets])
        if len(np.unique(indices))!=len(targets) or np.max(abs(t[indices]-targets))>profile["time_tolerance"]:
            raise ValueError("INELIGIBLE_INPUT: requested real time window unavailable")
        v=f["vision/"+profile["camera"]+"/jpeg"]
        frames=[]
        for i in indices:
            bgr=cv2.imdecode(np.asarray(v[i],dtype=np.uint8),cv2.IMREAD_COLOR)
            if bgr is None: raise ValueError("JPEG decode failure")
            rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
            frames.append(cv2.resize(rgb,(profile["width"],profile["height"]),interpolation=cv2.INTER_AREA))
        video=np.stack(frames); times=t[indices]
        duplicate_checks=[]
        for n,i in enumerate(indices):
            ties=np.flatnonzero(t==t[i])
            for j in ties:
                if j==i: continue
                other=cv2.cvtColor(cv2.imdecode(np.asarray(v[j],dtype=np.uint8),cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
                other=cv2.resize(other,(profile["width"],profile["height"]),interpolation=cv2.INTER_AREA)
                if not np.array_equal(other,video[n]):
                    raise ValueError("INELIGIBLE_INPUT: ambiguous RGB at duplicate selected timestamp")
                duplicate_checks.append({"selected":int(i),"duplicate":int(j),"RGB_equal":True})
    validate_rgb_time(video,times,profile)
    sid=task+"_"+str(episode)
    rp=out/(sid+".npy");tp=out/(sid+"_times.npy")
    np.save(rp,video);np.save(tp,times)
    item={"id":sid,"task":task,"role":"simulation_reference","rgb":str(rp),"rgb_sha256":sha(rp),
          "times":str(tp),"times_sha256":sha(tp),"rgb_array_sha256":array_sha(video),
          "times_array_sha256":array_sha(times),"shape":list(video.shape),"dtype":str(video.dtype),"status":"READY"}
    binding={"id":sid,"subset":cfg["subset"],"manifest":ref(mp),"hdf5":ref(hp),
             "indices":indices.tolist(),"actual_times":times.tolist(),"recipe":profile,
             "source_duplicate_time_indices":np.flatnonzero(np.diff(t)==0).tolist(),"selected_duplicate_RGB_checks":duplicate_checks,
             "source_group":m.get("source",m.get("provenance",{})),
             "source_group_status":"raw provenance only, no independent-source claim"}
    return item,binding
