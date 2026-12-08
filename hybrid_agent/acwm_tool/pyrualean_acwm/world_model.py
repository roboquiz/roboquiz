"""Client, provenance validation and VLM-readable ACWM comparison sheets."""
from io import BytesIO
import hashlib
import json
import os
from pathlib import Path
import urllib.request

import numpy as np
from PIL import Image, ImageDraw

from .planning import CAMS, ACTION_SEMANTICS


class LingbotClient:
    def __init__(self,url=None,token_file="./runs/jobs"):
        self.url,self.token_file=url or os.environ.get("PYRUALEAN_ACWM_URL","http://172.17.137.68:19390"),Path(token_file)
    def preview(self,snapshot,plan,root):
        plan.verify()
        if snapshot.fingerprint!=plan.snapshot_hash:raise ValueError("Snapshot/plan mismatch")
        data={}
        for cam,hw in zip(CAMS,[(256,320),(128,160),(128,160)]):
            data[cam]=np.asarray(Image.fromarray(snapshot.images[cam]).resize((hw[1],hw[0]),Image.Resampling.BILINEAR))
        metadata=dict(plan_id=plan.plan_id,snapshot_hash=plan.snapshot_hash,instruction=snapshot.instruction,model_condition_semantics=ACTION_SEMANTICS)
        stream=BytesIO();np.savez_compressed(stream,metadata=json.dumps(metadata),actions=plan.ee20,**data)
        request=urllib.request.Request(self.url+"/predict",stream.getvalue(),headers={"Content-Type":"application/octet-stream","Authorization":"Bearer "+self.token_file.read_text().strip()})
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(request,timeout=120) as response:raw=response.read(12_000_000)
        root=Path(root);root.mkdir(parents=True,exist_ok=False);(root/"prediction.npz").write_bytes(raw)
        with np.load(BytesIO(raw),allow_pickle=False) as archive:
            info=json.loads(str(archive["metadata"].item()));frames={cam:archive[cam].copy() for cam in CAMS}
        if info["plan_id"]!=plan.plan_id or info["snapshot_hash"]!=snapshot.fingerprint:raise RuntimeError("Stale/misbound ACWM response")
        if info["action_sha256"]!=hashlib.sha256(plan.ee20.tobytes()).hexdigest():raise RuntimeError("ACWM returned a different action window")
        if info["steps"]!=25 or info["seed"]!=0 or info["checkpoint_step"]!=50000:raise RuntimeError("ACWM inference protocol changed")
        for cam,hw in zip(CAMS,[(256,320),(128,160),(128,160)]):
            if frames[cam].shape!=(9,*hw,3) or frames[cam].dtype!=np.uint8:raise RuntimeError("Wrong ACWM frame geometry")
        (root/"prediction.json").write_text(json.dumps(info,indent=2)+"\n")
        return dict(metadata=info,frames=frames)


def comparison_sheet(previews,plans,path,*,synthetic=True):
    """Every candidate uses the same three-camera layout and simulated timestamps."""
    indices=[0,2,4,8]
    sheet=Image.new("RGB",(320*len(indices),410*len(previews)),(22,22,22));draw=ImageDraw.Draw(sheet)
    for row,(preview,plan) in enumerate(zip(previews,plans)):
        for col,index in enumerate(indices):
            views=preview["frames"]
            # This display layout mirrors LingBot: wrists above head.
            canvas=np.concatenate((np.concatenate((views[CAMS[1]][index],views[CAMS[2]][index]),axis=1),views[CAMS[0]][index]),axis=0)
            sheet.paste(Image.fromarray(canvas),(col*320,row*410+26))
            label=f"SYNTHETIC candidate {row}  t={index*.16:.2f}s" if synthetic else f"CURRENT REAL ONLY - candidate {row}"
            draw.text((col*320+4,row*410+3),label,fill="white")
    sheet.save(path)
    return Path(path)
