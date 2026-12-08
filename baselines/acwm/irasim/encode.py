import argparse
import json
import os
from pathlib import Path
import numpy as np
import torch
from diffusers import AutoencoderKL
from torchvision.transforms.functional import resize
from common import decode_frames, sha256, save_json

def main(a):
    rank=int(os.environ.get('RANK',0)); world=int(os.environ.get('WORLD_SIZE',1));local=int(os.environ.get('LOCAL_RANK',0))
    torch.set_num_threads(4);torch.cuda.set_device(local)
    root=Path(a.prepared); cache=Path(a.cache);cache.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((root/'manifest.json').read_text())
    vae=AutoencoderKL.from_pretrained(a.vae,subfolder='vae',local_files_only=True).cuda().eval().requires_grad_(False)
    vae_dir=Path(a.vae)/'vae'
    weight_files=sorted(list(vae_dir.glob('*.safetensors'))+list(vae_dir.glob('*.bin')))
    assert weight_files, 'VAE weights are missing'
    signature=dict(manifest_sha256=sha256(root/'manifest.json'),vae_weights={p.name:sha256(p) for p in weight_files},
                   vae_config_sha256=sha256(vae_dir/'config.json'), scaling_factor=float(vae.config.scaling_factor),
                   posterior='sample',base_seed=3407,shape=[4,32,40],resize='torchvision bilinear antialias')
    if world>1:torch.distributed.init_process_group('nccl')
    if rank==0:
        if (cache/'signature.json').exists(): assert json.loads((cache/'signature.json').read_text())==signature
        else: save_json(cache/'signature.json',signature)
    if world>1:torch.distributed.barrier()
    assert json.loads((cache/'signature.json').read_text())==signature
    for i,r in enumerate(manifest['records']):
        if i%world!=rank:continue
        dest=cache/(r['key']+'.pt');dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():
            assert torch.load(dest,map_location='cpu',mmap=True,weights_only=True).shape==(r['frames'],4,32,40)
            continue
        video=Path(r['video'])
        assert video.stat().st_size==r['video_bytes'] and video.stat().st_mtime_ns==r['video_mtime_ns']
        torch.manual_seed(3407+i);parts=[];batch=[]
        def encode(batch):
            x=resize(torch.from_numpy(np.stack(batch)).permute(0,3,1,2).cuda().float()/255,[256,320],antialias=True)*2-1
            with torch.inference_mode():z=vae.encode(x).latent_dist.sample()*vae.config.scaling_factor
            assert torch.isfinite(z).all()
            return z.cpu()
        for frame in decode_frames(video,r['from_timestamp'],0,r['frames']):
            batch.append(frame)
            if len(batch)==a.batch:parts.append(encode(batch));batch=[]
        if batch:parts.append(encode(batch))
        z=torch.cat(parts);assert z.shape==(r['frames'],4,32,40)
        temp=dest.with_suffix('.tmp');torch.save(z,temp);temp.replace(dest)
        print('ENCODED',rank,r['key'],r['frames'],flush=True)
    # No final collective: ranks finish independently after potentially hours of encoding.
    if world>1:torch.distributed.destroy_process_group()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepared',required=True);p.add_argument('--cache',required=True)
    p.add_argument('--vae',required=True);p.add_argument('--batch',type=int,default=16);main(p.parse_args())
