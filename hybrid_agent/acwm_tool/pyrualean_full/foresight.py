"""Multi-window prediction and neutral, fixed-size visual evidence panels."""
import hashlib,json,urllib.request
from io import BytesIO
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from .config import JOB
from pyrualean_acwm.planning import CAMS


def predict(snapshot,plan,windows,out,url="http://127.0.0.1:19391"):
    plan.verify()
    if snapshot.fingerprint!=plan.snapshot_hash:raise ValueError("Initial snapshot/plan binding mismatch")
    out.mkdir(parents=True,exist_ok=False)
    rgb={c:np.asarray(Image.fromarray(snapshot.images[c]).resize((320,256) if c==CAMS[0] else (160,128),Image.Resampling.BILINEAR)) for c in CAMS}
    frames=None;records=[]
    for w in range(windows):
        action=plan.ee20[w*32:(w+1)*32]
        metadata=dict(plan_id=plan.plan_id+f":window{w}",base_plan_id=plan.plan_id,snapshot_hash=snapshot.fingerprint,
            instruction=snapshot.instruction,window_index=w,condition_kind="current_real_RGB" if w==0 else "prior_predicted_RGB",
            model_condition_semantics="nominal_link6_FK_future_joint_targets; measured_next_EE_training_proxy")
        stream=BytesIO();np.savez_compressed(stream,actions=action,metadata=json.dumps(metadata),**rgb)
        request=urllib.request.Request(url+"/predict",stream.getvalue(),headers={"Content-Type":"application/octet-stream",
            "Authorization":"Bearer "+(JOB/"acwm.token").read_text().strip()})
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request,timeout=120) as response:raw=response.read(12_000_000)
        path=out/f"window_{w}.npz";path.write_bytes(raw)
        with np.load(BytesIO(raw),allow_pickle=False) as archive:
            info=json.loads(str(archive["metadata"].item()));parts={c:archive[c].copy() for c in CAMS}
        assert info["plan_id"]==metadata["plan_id"] and info["base_plan_id"]==plan.plan_id and info["snapshot_hash"]==snapshot.fingerprint
        assert info["action_sha256"]==hashlib.sha256(action.tobytes()).hexdigest()
        assert info["steps"]==25 and info["seed"]==w and info["window_index"]==w and info["checkpoint_step"]==50000
        for c,shape in zip(CAMS,[(9,256,320,3),(9,128,160,3),(9,128,160,3)]):
            assert parts[c].shape==shape and parts[c].dtype==np.uint8
            assert info["input_image_sha256"][c]==hashlib.sha256(rgb[c].tobytes()).hexdigest()
        if frames is None:frames=parts
        else:frames={c:np.concatenate([frames[c],parts[c][1:]],axis=0) for c in CAMS}
        rgb={c:parts[c][-1] for c in CAMS};records.append(info)
    (out/"metadata.json").write_text(json.dumps(records,indent=2)+"\n")
    return frames,records


def current_frames(snapshot,windows=1):
    return {c:np.repeat(np.asarray(Image.fromarray(snapshot.images[c]).resize((320,256) if c==CAMS[0] else (160,128),Image.Resampling.BILINEAR))[None],8*windows+1,axis=0) for c in CAMS}


def panels(frames,candidate_id,bundle_id,out,*,synthetic):
    # Identical image geometry and four displayed times in every horizon/control.
    n=len(frames[CAMS[0]]);indices=[round((n-1)*f) for f in [0,1/3,2/3,1]]
    head=Image.new("RGB",(640,568),"black");wrist=Image.new("RGB",(640,312),"black");crop=Image.new("RGB",(640,568),"black")
    dh,dw,dc=ImageDraw.Draw(head),ImageDraw.Draw(wrist),ImageDraw.Draw(crop)
    kind="SYNTHETIC" if synthetic else "CURRENT REAL ONLY; NO FUTURE"
    for i,k in enumerate(indices):
        x,y=(i%2)*320,(i//2)*284
        dh.text((x+3,y+3),f"{kind} {candidate_id} t={k*.16:.2f}s" if synthetic else f"{kind} {candidate_id}",fill="white")
        head.paste(Image.fromarray(frames[CAMS[0]][k]),(x,y+26))
        dc.text((x+3,y+3),f"{kind} {candidate_id} workspace t={k*.16:.2f}" if synthetic else f"{kind} {candidate_id} workspace",fill="white")
        # Fixed ROI shared by every candidate/mode; sourced only from its RGB.
        crop.paste(Image.fromarray(frames[CAMS[0]][k][64:192,80:240]).resize((320,256)),(x,y+26))
        both=np.concatenate([frames[CAMS[1]][k],frames[CAMS[2]][k]],axis=1)
        x,y=(i%2)*320,(i//2)*156
        dw.text((x+3,y+3),f"{candidate_id}: LEFT wrist | RIGHT wrist t={k*.16:.2f}" if synthetic else f"{candidate_id}: CURRENT wrists",fill="white")
        wrist.paste(Image.fromarray(both),(x,y+26))
    output=[]
    for name,image in [("head",head),("wrists",wrist),("workspace",crop)]:
        # Footer binds even repeated real-only panels to this specific review.
        ImageDraw.Draw(image).text((4,image.height-12),bundle_id[:12],fill="white")
        path=out/f"{candidate_id}_{name}.png";image.save(path);output.append(path.read_bytes())
    return output
