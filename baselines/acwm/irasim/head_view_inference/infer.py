"""Fresh held-out clips and closed-loop latent rollouts for visual review."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import imageio.v2 as imageio
import numpy as np
import torch
import torch.distributed as dist
from torchvision.transforms.functional import resize
from diffusers import AutoencoderKL, PNDMScheduler
from omegaconf import OmegaConf
BUNDLE = Path(__file__).resolve().parent
sys.path.insert(0, str((BUNDLE/'assets').resolve()))
from unibench_data import BASE, video_frames

sys.path.insert(0, str(BASE/'IRASim'))
from models import get_models
from sample.pipeline_trajectory2videogen import Trajectory2VideoGenPipeline

TASKS = ['build_tower', 'pack_mixed_objects_into_box_v1', 'push_T',
         'fold_clothes', 'stack_bowls', 'pour_liquid_into_cup']
ROLLOUT_TASKS = set(TASKS[:3])


def save_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2)); temporary.replace(path)


def encode_video(path, tensor):
    frames = ((tensor.detach().cpu().clamp(-1, 1)+1)*127.5).round().to(torch.uint8).permute(0, 2, 3, 1).numpy()
    temporary = path.with_name(path.stem+'.tmp.mp4')
    imageio.mimwrite(temporary, frames, fps=25, macro_block_size=16,
                    codec='libx264', quality=8, ffmpeg_params=['-movflags', '+faststart'])
    temporary.replace(path)


def make_cases(manifest):
    cases = []
    for task in TASKS:
        episodes = [e for e in manifest['episodes'] if e['split']=='val' and e['task']==task]
        # Different episodes from the original three periodic-preview examples.
        episode = episodes[1]
        chunks = 5 if task in ROLLOUT_TASKS else 1
        with np.load(BASE/'prepared'/episode['arrays']) as arrays:
            valid = arrays['valid_starts']; actions = arrays['actions']
            valid_set = set(map(int, valid))
            starts = [int(s) for s in valid if all(int(s)+15*k in valid_set for k in range(chunks))]
            assert starts, task
            candidates = sorted(starts, key=lambda s: abs(s-episode['frames']//2))[:80]
            start = max(candidates, key=lambda s: np.abs(np.diff(actions[s+1:s+15*chunks+1], axis=0)).mean())
        cases.append(dict(task=task, episode_index=episode['episode_index'], start=start,
                          chunks=chunks, frames=15*chunks+1, seed=20261109+episode['episode_index']*10))
    assert len(cases)==6 and len({c['episode_index'] for c in cases})==6
    return cases


def image_metrics(prediction, truth):
    image = ((prediction+1)/2).clamp(0, 1)
    target = ((truth+1)/2).clamp(0, 1)
    delta = image[1:]-target[1:]
    mse = delta.square().mean().item()
    moving = (target[1:]-target[:1]).abs().mean(dim=1, keepdim=True)>.05
    motion_mse = (delta.square()*moving).sum().item()/max(1, 3*moving.sum().item())
    return dict(psnr=-10*math.log10(max(mse, 1e-12)),
                motion_psnr=-10*math.log10(max(motion_mse, 1e-12)),
                moving_pixel_fraction=moving.float().mean().item())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default=str(BUNDLE/'outputs'/__import__('datetime').datetime.now().strftime('showcase_%Y%m%d_%H%M%S')))
    parser.add_argument('--checkpoint-dir', default=str(BUNDLE/'weights'))
    opts = parser.parse_args()
    rank, local_rank, world = [int(os.environ[k]) for k in ['RANK', 'LOCAL_RANK', 'WORLD_SIZE']]
    assert world==2
    torch.set_num_threads(4); torch.cuda.set_device(local_rank)
    torch.backends.cuda.matmul.allow_tf32=True; torch.backends.cudnn.allow_tf32=True
    dist.init_process_group('nccl')
    device = torch.device('cuda', local_rank)
    cfg = OmegaConf.load(BUNDLE/'config.yaml')
    out = Path(opts.output); out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((BASE/'prepared/manifest.json').read_text())
    episodes = {e['episode_index']: e for e in manifest['episodes']}
    cases = make_cases(manifest)
    if rank==0:
        save_json(out/'cases.json', dict(cases=cases, sampler='official PNDM 50 steps',
            guidance_scale=1.0, fps=25, first_frame_source='held-out real first frame latent',
            rollout_conditioning='Only the initial frame is real. Subsequent windows use the generated last latent. Controls are recorded dataset actions.',
            limitations='Qualitative held-out examples, not a benchmark or success-rate measurement.'))
    step = [240000, 300000][rank]
    checkpoint_path = Path(opts.checkpoint_dir)/f'{step:07d}.pt'
    checkpoint = torch.load(checkpoint_path, map_location='cpu', mmap=True, weights_only=True)
    assert checkpoint['step']==step
    vae = AutoencoderKL.from_pretrained(str(BASE/'pretrained/sdxl'), subfolder='vae', local_files_only=True).to(device).eval()
    vae.requires_grad_(False)
    records = []
    for key in ['model', 'ema']:
        model = get_models(cfg)
        model.load_state_dict(checkpoint[key], strict=True)
        model = model.to(device).eval(); model.requires_grad_(False)
        assert all(torch.isfinite(p).all().item() for p in model.parameters())
        scheduler = PNDMScheduler.from_pretrained(str(BASE/'IRASim/pretrained_models/scheduler'),
                    beta_start=.0001, beta_end=.02, beta_schedule='linear')
        pipeline = Trajectory2VideoGenPipeline(vae=vae, transformer=model, scheduler=scheduler)
        pipeline.set_progress_bar_config(disable=True)
        for case in cases:
            episode = episodes[case['episode_index']]; start = case['start']
            with np.load(BASE/'prepared'/episode['arrays']) as arrays:
                actions = arrays['actions'].copy()
            cached = torch.load(BASE/f"latents/{case['episode_index']:06d}.pt",
                                map_location='cpu', mmap=True, weights_only=True)
            condition = cached[start:start+1].unsqueeze(0).to(device)
            raw = np.stack(list(video_frames(episode, manifest['dataset'], start, case['frames'])))
            truth = resize(torch.from_numpy(raw).permute(0,3,1,2).to(device).float()/255,
                           [256,320], antialias=True)*2-1
            if rank==0 and key=='model':
                encode_video(out/f"{case['task']}_gt_short.mp4", truth[:16])
                if case['chunks']>1:encode_video(out/f"{case['task']}_gt_rollout.mp4", truth)
            generated = []
            # Current and EMA both get a fresh 16-frame prediction. EMA also rolls out.
            chunks = case['chunks'] if key=='ema' else 1
            with torch.no_grad():
                for chunk in range(chunks):
                    offset = start+15*chunk
                    controls = torch.from_numpy(actions[offset+1:offset+16].copy()).unsqueeze(0).to(device)
                    generator = torch.Generator(device=device).manual_seed(case['seed']+chunk)
                    prediction, latent = pipeline(controls, mask_x=condition, video_length=16,
                        height=256, width=320, num_inference_steps=50, guidance_scale=1.0,
                        device=device, generator=generator, output_type='both')
                    assert torch.isfinite(prediction).all() and torch.isfinite(latent).all()
                    assert torch.equal(latent[:,:1], condition)
                    if chunk==0:short=prediction[0].detach().clone()
                    generated.append(prediction[0] if chunk==0 else prediction[0,1:])
                    condition = latent[:,-1:].detach().clone()
                    print('INFERENCE_PROGRESS',rank,step,key,case['task'],chunk+1,chunks,flush=True)
            label = f'{step:07d}_{key}'
            short_path = out/f"{case['task']}_{label}_short.mp4"
            encode_video(short_path, short)
            entry = dict(**case, step=step, weights=key, short_video=short_path.name,
                         short_metrics=image_metrics(short, truth[:16]))
            if chunks>1:
                rollout=torch.cat(generated,dim=0);assert len(rollout)==case['frames']==76
                path=out/f"{case['task']}_{label}_rollout.mp4";encode_video(path,rollout)
                entry.update(rollout_video=path.name, rollout_metrics=image_metrics(rollout,truth))
            records.append(entry);save_json(out/f'results_rank{rank}.json',records)
        del pipeline, model
        torch.cuda.empty_cache()
    dist.barrier()
    if rank==0:
        all_records=[]
        for source_rank in range(world):all_records.extend(json.loads((out/f'results_rank{source_rank}.json').read_text()))
        assert len(all_records)==24
        assert len(list(out.glob('*.mp4')))==39
        report=dict(complete=True, cases=cases, results=all_records,
                    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    short_frames=16, rollout_frames=76, fps=25, num_inference_steps=50,
                    guidance_scale=1.0, checkpoints=[240000,300000],
                    limitations='Recorded controls and one initial real frame. Rollouts feed generated latents forward; qualitative examples do not establish physical success.')
        save_json(out/'report.json',report)
        print('INFERENCE_COMPLETE',out,flush=True)
    dist.barrier();dist.destroy_process_group()


if __name__=='__main__':main()
