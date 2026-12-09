"""Reconstructed FP32/DDP trainer; checkpoints include optimizer and per-rank RNG."""
import argparse
import copy
import json
import os
import random
import contextlib
import time
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from common import build_model, load_initial, sha256, save_json, VENDOR
from data import ThreeViewDataset
from resume_batch_sampler import ResumeBatchSampler

def main(a):
    output = Path(a.output).resolve()
    run = Path(__file__).resolve().parents[1]
    if (output == run / 'training'
            and int(os.environ.get('WORLD_SIZE', 1)) == 8
            and (run / 'handover_4gpu/ENCODE_ONLY').is_file()):
        if int(os.environ.get('RANK', 0)) == 0:
            cache = json.loads((run / 'LATENTS_COMPLETE.json').read_text())
            assert cache['camera_streams'] == 7200 and cache['frames'] == 4313961
            save_json(run / 'handover_4gpu/ENCODER_HANDOFF.json',
                      dict(cache=cache, released_before_training=True))
            print('8-GPU encoding complete; ready for 4-GPU training', flush=True)
        return
    cfg=OmegaConf.load(a.config)
    if a.steps:cfg.max_train_steps=a.steps
    if a.batch_size is not None:cfg.local_batch_size=a.batch_size
    if a.grad_accum is not None:cfg.gradient_accumulation_steps=a.grad_accum
    if a.num_workers is not None:cfg.num_workers=a.num_workers
    if a.ckpt_every is not None:cfg.ckpt_every=a.ckpt_every
    if a.val_every is not None:cfg.val_every=a.val_every
    if a.log_every is not None:cfg.log_every=a.log_every
    if a.val_batches is not None:cfg.val_batches=a.val_batches
    world=int(os.environ.get('WORLD_SIZE',1));rank=int(os.environ.get('RANK',0));local=int(os.environ.get('LOCAL_RANK',0))
    assert torch.cuda.is_available(), 'CUDA GPU required for production training'
    torch.cuda.set_device(local);torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    if world>1:dist.init_process_group('nccl')
    seed=cfg.global_seed+rank;torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    print(json.dumps(dict(rank=rank, world=world, local_rank=local,
                          device=torch.cuda.get_device_name(local), torch=torch.__version__,
                          cuda=torch.version.cuda)), flush=True)
    model=build_model(cfg).cuda(); out=Path(a.output)
    if rank==0:
        out.mkdir(parents=True,exist_ok=True)
        if not a.resume and list(out.glob('*.pt')):raise FileExistsError('Existing checkpoints; use --resume or a new output')
        OmegaConf.save(cfg,out/'config.yaml')
    if world>1:dist.barrier()
    provenance=dict(manifest_sha256=sha256(Path(a.prepared)/'manifest.json'),cache_signature_sha256=sha256(Path(a.cache)/'signature.json'),
                    normalization_sha256=json.loads((Path(a.prepared)/'manifest.json').read_text())['normalization_sha256'],
                    world_size=world,batch_size=int(cfg.local_batch_size),accumulation=int(cfg.gradient_accumulation_steps))
    cache_signature=json.loads((Path(a.cache)/'signature.json').read_text())
    provenance['vae_weights']=cache_signature['vae_weights']
    provenance['vae_config_sha256']=cache_signature['vae_config_sha256']
    ckpt = None
    if a.resume:
        ckpt = torch.load(a.resume, map_location='cpu', mmap=True, weights_only=False)
        old = ckpt['config']
        now = OmegaConf.to_container(cfg, resolve=True)
        allowed = {'max_train_steps'}
        if a.repartition_resume:
            before = ckpt['provenance']
            before_topology = (before['world_size'], before['batch_size'], before['accumulation'])
            after_topology = (world, int(cfg.local_batch_size), int(cfg.gradient_accumulation_steps))
            assert (before_topology, after_topology) == ((4, 2, 1), (8, 1, 1))
            topology_keys = {'world_size', 'batch_size', 'accumulation'}
            assert {k:v for k,v in before.items() if k not in topology_keys} == {
                k:v for k,v in provenance.items() if k not in topology_keys}
            allowed.add('local_batch_size')
            assert len(ckpt['rngs']) == before['world_size']
        else:
            assert ckpt['provenance'] == provenance, 'Resume requires identical data/cache/world/batch/accumulation'
        assert {k:v for k,v in old.items() if k not in allowed} == {
            k:v for k,v in now.items() if k not in allowed}
        model.load_state_dict(ckpt['model'], strict=True)
    elif a.init:
        init_report=load_initial(model,a.init,allow_action_reset=True)
        if rank==0:save_json(out/'initialization.json',init_report)
    # DDP broadcasts rank-zero initialization before EMA is copied.
    network=DistributedDataParallel(model,device_ids=[local]) if world>1 else model
    ema_on_cpu = bool(getattr(a, 'ema_cpu', False) or torch.cuda.get_device_properties(local).total_memory < 40 * 1024**3)
    ema=(copy.deepcopy(model).cpu() if ema_on_cpu else copy.deepcopy(model)).eval().requires_grad_(False)
    if ckpt:ema.load_state_dict(ckpt['ema'],strict=True)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg.learning_rate,weight_decay=cfg.weight_decay)
    if ckpt:opt.load_state_dict(ckpt['optimizer'])
    train=ThreeViewDataset(a.prepared,a.cache,'train');val=ThreeViewDataset(a.prepared,a.cache,'val',interval=16)
    # Four ranks with local batch two used full groups of eight. For this
    # dataset, the old padding could not complete an extra global batch.
    drop_sampler_tail = world == 8 and int(cfg.local_batch_size) == 1
    if a.repartition_resume:
        assert (len(train) + 3) // 4 // 2 == len(train) // 8
    sampler = DistributedSampler(train, num_replicas=world, rank=rank,
                                 shuffle=True, seed=cfg.global_seed, drop_last=drop_sampler_tail)
    worker_options = dict(multiprocessing_context='spawn', timeout=120) if cfg.num_workers else {}
    batch_sampler = ResumeBatchSampler(sampler, int(cfg.local_batch_size))
    batches_per_epoch = len(batch_sampler)
    assert batches_per_epoch > 0
    loader = DataLoader(train, batch_sampler=batch_sampler, num_workers=cfg.num_workers,
                        pin_memory=True, generator=torch.Generator().manual_seed(seed), **worker_options)
    epoch = ckpt['epoch'] if ckpt else 0
    position = ckpt['next_batch'] if ckpt else 0
    step = ckpt['step'] if ckpt else 0
    assert 0 <= position <= batches_per_epoch
    if a.repartition_resume:
        assert step == epoch * batches_per_epoch + position
        new_seed = (int(cfg.global_seed) + step * 8 + rank) % 2**32
        torch.manual_seed(new_seed)
        np.random.seed(new_seed)
        random.seed(new_seed)
        if rank == 0:
            save_json(out/'repartition_resume.json', dict(step=step, epoch=epoch, next_batch=position,
                      from_world=4, to_world=8, effective_batch=8, source=str(Path(a.resume).resolve()),
                      rng='deterministically reseeded for the new ranks', seed_rank0=new_seed))
            print(f'RESUMED_REPARTITION step={step} epoch={epoch} next_batch={position}', flush=True)
    sampler.set_epoch(epoch)
    batch_sampler.start_batch = position
    iterator = iter(loader)
    if ckpt and not a.repartition_resume:
        rng=ckpt['rngs'][rank];torch.set_rng_state(rng['torch']);torch.cuda.set_rng_state(rng['cuda'])
        np.random.set_state(rng['numpy']);random.setstate(rng['python'])
    del ckpt
    import sys
    sys.path.insert(0,str(VENDOR))
    from diffusion import create_mask_diffusion
    diffusion=create_mask_diffusion('',learn_sigma=False)
    def next_batch():
        nonlocal epoch,position,iterator
        if position == batches_per_epoch:
            epoch += 1
            position = 0
            sampler.set_epoch(epoch)
            batch_sampler.start_batch = 0
            iterator = iter(loader)
        batch=next(iterator);position+=1
        return batch
    def checkpoint():
        rng=dict(torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),numpy=np.random.get_state(),python=random.getstate())
        rngs=[None]*world
        if world>1:dist.all_gather_object(rngs,rng)
        else:rngs=[rng]
        if rank==0:
            payload=dict(model=model.state_dict(),ema=ema.state_dict(),optimizer=opt.state_dict(),step=step,
                epoch=epoch,next_batch=position,rngs=rngs,config=OmegaConf.to_container(cfg,resolve=True),provenance=provenance)
            path=out/f'{step:07d}.pt';temp=path.with_suffix('.tmp');torch.save(payload,temp);temp.replace(path)
            save_json(out/'latest.json',dict(checkpoint=path.name,step=step))
            for old in sorted(out.glob('[0-9]*.pt'))[:-cfg.keep_checkpoints]:old.unlink()
        if world>1:dist.barrier()
    def validate():
        if rank!=0:return
        scores={}
        if ema_on_cpu:
            model.cpu()
            torch.cuda.empty_cache()
            ema.cuda()
        try:
            # Explicitly cover each camera, independent of ordering/episode length.
            with torch.random.fork_rng(devices=[local]),torch.inference_mode():
                torch.manual_seed(cfg.global_seed)
                for camera in ['head','left_wrist','right_wrist']:
                    indices=[j for j,(i,s) in enumerate(val.samples) if val.records[i]['camera']==camera]
                    values=[]
                    for j in indices[::max(1,len(indices)//cfg.val_batches)][:cfg.val_batches]:
                        batch=val[j];x=batch['latent'].unsqueeze(0).cuda();actions=batch['action'].unsqueeze(0).cuda()
                        t=torch.randint(0,diffusion.num_timesteps,(1,),device=x.device)
                        loss=diffusion.training_losses(ema,x,t,dict(actions=actions,mask_frame_num=1))['loss'].mean()
                        values.append(float(loss))
                    assert values, camera
                    scores[camera]=sum(values)/len(values)
        finally:
            if ema_on_cpu:
                ema.cpu()
                torch.cuda.empty_cache()
                model.cuda()
        save_json(out/f'validation_{step:07d}.json',dict(step=step,loss=scores))
    model.train()
    started_at = time.monotonic()
    while step<cfg.max_train_steps:
        opt.zero_grad(set_to_none=True);loss_sum=torch.zeros((),device='cuda')
        for micro in range(cfg.gradient_accumulation_steps):
            batch=next_batch();x=batch['latent'].cuda(non_blocking=True);actions=batch['action'].cuda(non_blocking=True)
            sync=(network.no_sync() if world>1 and micro<cfg.gradient_accumulation_steps-1 else contextlib.nullcontext())
            with sync:
                t=torch.randint(0,diffusion.num_timesteps,(x.shape[0],),device=x.device)
                loss=diffusion.training_losses(network,x,t,dict(actions=actions,mask_frame_num=1))['loss'].mean()
                assert torch.isfinite(loss), 'Nonfinite loss'
                (loss/cfg.gradient_accumulation_steps).backward();loss_sum+=loss.detach()/cfg.gradient_accumulation_steps
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg.clip_max_norm,error_if_nonfinite=True)
        opt.step();step+=1
        with torch.no_grad():
            if ema_on_cpu:
                for p,q in zip(ema.parameters(),model.parameters()):
                    if q.requires_grad:p.mul_(cfg.ema_decay).add_(q.detach().cpu(),alpha=1-cfg.ema_decay)
            else:
                for p,q in zip(ema.parameters(),model.parameters()):
                    if q.requires_grad:p.mul_(cfg.ema_decay).add_(q,alpha=1-cfg.ema_decay)
        if step%cfg.log_every==0 or step==1:
            if world>1:dist.all_reduce(loss_sum)
            if rank==0:
                log=dict(step=step,epoch=epoch,loss=float(loss_sum)/world,gradient_norm=float(norm), elapsed_seconds=time.monotonic()-started_at)
                print(json.dumps(log),flush=True)
                with (out/'train.jsonl').open('a') as f:f.write(json.dumps(log)+'\n')
        if step%cfg.val_every==0:
            # All ranks wait before and after rank-zero validation.
            if world>1:dist.barrier()
            validate()
            if world>1:dist.barrier()
        if step%cfg.ckpt_every==0 or step==cfg.max_train_steps:checkpoint()
    if rank==0:save_json(out/'COMPLETE.json',dict(step=step,complete=True))
    if world>1:dist.destroy_process_group()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/threeview.yaml')
    p.add_argument('--prepared',required=True);p.add_argument('--cache',required=True);p.add_argument('--output',required=True)
    group=p.add_mutually_exclusive_group(required=True);group.add_argument('--init');group.add_argument('--resume');group.add_argument('--from-scratch',action='store_true')
    p.add_argument('--steps',type=int)
    p.add_argument('--batch-size',type=int,default=None)
    p.add_argument('--grad-accum',type=int,default=None)
    p.add_argument('--num-workers',type=int,default=None)
    p.add_argument('--ckpt-every',type=int,default=None)
    p.add_argument('--val-every',type=int,default=None)
    p.add_argument('--log-every',type=int,default=None)
    p.add_argument('--val-batches',type=int,default=None)
    p.add_argument('--ema-cpu',action='store_true',help='Keep EMA weights on CPU (auto-enabled on <40 GiB GPUs)')
    p.add_argument('--repartition-resume',action='store_true')
    args = p.parse_args()
    if args.repartition_resume and not args.resume:
        p.error('--repartition-resume requires --resume')
    main(args)
