"""Generate all three camera streams, with separate autoregressive latent states."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import torch
import imageio.v2 as imageio
from torchvision.transforms.functional import resize
from diffusers import AutoencoderKL, PNDMScheduler
from omegaconf import OmegaConf
from common import build_model, decode_frames, sha256, save_json, CAMERAS, VENDOR

def main(a):
    rank=int(os.environ.get('RANK',0));world=int(os.environ.get('WORLD_SIZE',1));local=int(os.environ.get('LOCAL_RANK',0))
    torch.cuda.set_device(local);torch.set_num_threads(4);device=torch.device('cuda',local)
    root=Path(a.prepared);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((root/'manifest.json').read_text())
    checkpoint=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    cfg=OmegaConf.create(checkpoint['config'])
    assert checkpoint['provenance']['normalization_sha256']==manifest['normalization_sha256'], 'Training/evaluation normalization mismatch'
    model=build_model(cfg);model.load_state_dict(checkpoint['ema'],strict=True)
    model=model.to(device).eval().requires_grad_(False)
    vae=AutoencoderKL.from_pretrained(a.vae,subfolder='vae',local_files_only=True).to(device).eval().requires_grad_(False)
    import sys
    sys.path.insert(0,str(VENDOR))
    from sample.pipeline_trajectory2videogen import Trajectory2VideoGenPipeline
    pipe=Trajectory2VideoGenPipeline(vae=vae,transformer=model,scheduler=PNDMScheduler.from_pretrained(
        str(VENDOR/'pretrained_models/scheduler'),beta_start=.0001,beta_end=.02,beta_schedule='linear'))
    pipe.set_progress_bar_config(disable=True)
    groups={}
    for r in manifest['records']:
        key=r['key'].rsplit('/',1)[0]
        if a.episode and key!=a.episode:continue
        groups.setdefault(key,{})[r['camera']]=r
    assert groups, 'No matching episodes'
    checkpoint_sha=sha256(a.checkpoint)
    vae_dir=Path(a.vae)/'vae'
    vae_hashes={p.name:sha256(p) for p in sorted(list(vae_dir.glob('*.safetensors'))+list(vae_dir.glob('*.bin')))}
    assert vae_hashes==checkpoint['provenance']['vae_weights'], 'VAE differs from training latent cache'
    assert sha256(vae_dir/'config.json')==checkpoint['provenance']['vae_config_sha256']
    signature=dict(checkpoint_sha256=checkpoint_sha,manifest_sha256=sha256(root/'manifest.json'),
        vae_config_sha256=sha256(Path(a.vae)/'vae/config.json'),steps=a.steps,seed=a.seed,frames=a.frames,mode='independent_camera_autoregression')
    for index,(key,cameras) in enumerate(groups.items()):
        if index%world!=rank:continue
        assert set(cameras)==set(CAMERAS), (key,'Missing camera streams')
        for camera,r in cameras.items():
            dest=out/(r['key']+'.mp4');report=dest.with_suffix('.json');dest.parent.mkdir(parents=True,exist_ok=True)
            if report.exists() and dest.exists():
                assert json.loads(report.read_text())['signature']==signature,'Output belongs to a different run'
                continue
            n=r['frames'] if a.frames==0 else min(r['frames'],a.frames)
            assert n>=2
            with np.load(root/r['arrays']) as arrays:
                actions=arrays['actions'].copy();valid_starts=set(map(int,arrays['valid_starts']))
            # Check each consumed transition through 16-frame valid windows.
            covered=set(j for s in valid_starts for j in range(s,s+15))
            assert all(j in covered for j in range(n-1)), (key,'Invalid interior controls; refuse to bridge gaps')
            frame=next(decode_frames(r['video'],r['from_timestamp'],0,1))
            seed=(a.seed+int(hashlib.sha256(r['key'].encode()).hexdigest()[:8],16))%(2**31)
            with torch.inference_mode():
                torch.manual_seed(seed)
                x=resize(torch.from_numpy(frame).permute(2,0,1).unsqueeze(0).to(device).float()/255,[256,320],antialias=True)*2-1
                state=vae.encode(x).latent_dist.sample().mul_(vae.config.scaling_factor).unsqueeze(0)
                temp=dest.with_suffix('.partial.mp4');written=0
                writer=imageio.get_writer(temp,fps=25,codec='libx264',quality=8,macro_block_size=16)
                try:
                    for offset in range(0,n-1,15):
                        rows=np.minimum(np.arange(offset+1,offset+16),n-1)
                        control=torch.from_numpy(actions[rows].copy()).unsqueeze(0).to(device)
                        pred,latent=pipe(control,mask_x=state,video_length=16,height=256,width=320,
                            num_inference_steps=a.steps,guidance_scale=1.,device=device,
                            generator=torch.Generator(device=device).manual_seed(seed+offset//15),output_type='both')
                        assert torch.isfinite(pred).all() and torch.isfinite(latent).all()
                        assert torch.equal(latent[:,:1],state)
                        length=min(15,n-1-offset)
                        pixels=((pred[0,:length+1].clamp(-1,1)+1)*127.5).round().byte().permute(0,2,3,1).cpu().numpy()
                        for pixel in pixels[0 if offset==0 else 1:]:writer.append_data(pixel);written+=1
                        state=latent[:,-1:].clone()
                        save_json(out/f'progress_rank{rank}.json',dict(key=key,camera=camera,frames=written,total=n))
                finally:writer.close()
                assert written==n
                import av
                with av.open(str(temp)) as container:assert sum(1 for _ in container.decode(video=0))==n
                temp.replace(dest)
            save_json(report,dict(signature=signature,source=r,frames=n,fps=25,seed=seed,complete=True))
            print('COMPLETE',r['key'],n,flush=True)
    save_json(out/f'done_rank{rank}.json',dict(complete=True,world=world,rank=rank))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepared',required=True);p.add_argument('--checkpoint',required=True,help='Use export.py inference checkpoint')
    p.add_argument('--vae',required=True);p.add_argument('--output',required=True);p.add_argument('--episode')
    p.add_argument('--steps',type=int,default=50);p.add_argument('--frames',type=int,default=0,help='0 = full episode')
    p.add_argument('--seed',type=int,default=20261113);main(p.parse_args())
