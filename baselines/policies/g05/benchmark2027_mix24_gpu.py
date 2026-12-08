"""Bounded real G05 mix24 preflight; disposable optimizer updates precede base restart."""
from pathlib import Path
import os,json,time,copy,socket,sys,random,hashlib
from contextlib import nullcontext
import numpy as np
import torch
import torch.distributed as dist
from hydra.utils import instantiate
from benchmark2027_train import compose_config,validate_contract
from benchmark2027_data import EE20Dataset,MIX24_STATS_SHA,ee20_to_robodojo,EE20Normalizer
from benchmark2027_qualify import move
from benchmark2027_checkpoint import strict_load,save_training_bundle,load_bundle
from benchmark2027_resume import collect_rank_states,restore_training_state,capture_rng_state,restore_rng_state
from g05.utils.data.data_utils import collate_fn_pad_sequences

def config(batch):
    world=int(os.environ.get('WORLD_SIZE','16'))
    target = int(os.environ.get('G05_TARGET_GLOBAL_BATCH', '256'))
    assert target % (world*batch) == 0
    profile=os.environ.get('G05_TASK_PROFILE','benchmark2027_ee20_mix24_fm_only_100k')
    return compose_config([f'model.batch_size={batch}',f'model.grad_accumulation_steps={target//(world*batch)}'],profile=profile)

def fingerprint(value):
    records = {}
    def visit(x, name):
        if isinstance(x, torch.Tensor):
            t = x.detach().cpu().contiguous()
            records[name] = dict(shape=list(t.shape), dtype=str(t.dtype), sha256=hashlib.sha256(t.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest())
        elif isinstance(x, np.ndarray):
            records[name] = dict(shape=list(x.shape), dtype=str(x.dtype), sha256=hashlib.sha256(x.tobytes()).hexdigest())
        elif isinstance(x, dict):
            for k in sorted(x, key=str): visit(x[k], name+'/'+str(k))
        elif isinstance(x, (list, tuple)):
            for k, v in enumerate(x): visit(v, name+'/'+str(k))
        elif x is None or isinstance(x, (str, int, float, bool)):
            records[name] = x
        else:
            records[name] = dict(type=type(x).__name__)
    visit(value, '')
    return dict(sha256=hashlib.sha256(json.dumps(records,sort_keys=True).encode()).hexdigest(), entries=records)


def memory_record(out, rank, stage, **extra):
    stats = torch.cuda.memory_stats()
    result = dict(stage=stage, rank=rank, time=time.time(), allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(), peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(), inactive_split=stats.get('inactive_split_bytes.all.current'), allocator=os.environ.get('PYTORCH_CUDA_ALLOC_CONF'), **extra)
    with (out/f'memory_trace.rank{rank}.jsonl').open('a') as f: f.write(json.dumps(result)+'\n')
    return result


def cold(out,mode):
    # Each side runs in its own clean interpreter with a single visible GPU.
    torch.cuda.set_device(0)
    bundle=Path((out/'bundle_path.txt').read_text().strip())
    from omegaconf import OmegaConf
    init_seed=int(OmegaConf.load(bundle/'train_config.yaml').seed)
    random.seed(init_seed); np.random.seed(init_seed); torch.manual_seed(init_seed); torch.cuda.manual_seed_all(init_seed)
    torch.use_deterministic_algorithms(True)
    model,processor,cfg=load_bundle(bundle,'cuda:0',inference_backend=os.environ.get('G05_INFERENCE_BACKEND','pinned_fla'))
    evidence=dict(initialization_seed=init_seed, inference_seed=123, deterministic_algorithms=True, allocator=os.environ.get('PYTORCH_CUDA_ALLOC_CONF'), cublas_workspace=os.environ.get('CUBLAS_WORKSPACE_CONFIG'), checkpoint=model.initialization_audit, initial_buffers=fingerprint(dict(model.named_buffers())))
    ds=EE20Dataset(cfg.data.root,processor)
    batch=collate_fn_pad_sequences([ds[0]],padding_input_id=processor.pad_token_id)
    evidence['input']=fingerprint(batch)
    helper=model.model.fm_helper
    original_noise=helper._sample_noise
    def audited_noise(*args, **kwargs):
        noise=original_noise(*args, **kwargs)
        evidence['noise']=fingerprint(noise)
        return noise
    helper._sample_noise=audited_noise
    batch=move(batch,'cuda:0');random.seed(123);np.random.seed(123);torch.manual_seed(123);torch.cuda.manual_seed_all(123)
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        pred=model.predict_action(copy.deepcopy(batch),action_source='fm')['action'].detach().float().cpu()
    assert pred.shape==(1,32,27) and torch.isfinite(pred).all()
    np.save(out/f'{mode}_prediction.npy',pred.numpy())
    evidence['prediction']=fingerprint(pred)
    evidence['inference_backend']=model.g05_inference_backend
    evidence['kernel_plan']=model.g05_last_inference_kernel_plan
    (out/f'{mode}_evidence.json').write_text(json.dumps(evidence,indent=2))
    physical=EE20Normalizer(cfg.model.processor.stats_path,MIX24_STATS_SHA).denormalize(pred.numpy())
    poses=ee20_to_robodojo(physical);assert poses.shape==(1,32,16)
    if mode=='cold_b':
        ref=torch.from_numpy(np.load(out/'cold_a_prediction.npy'))
        prior=json.loads((out/'cold_a_evidence.json').read_text())
        comparison=dict(bitwise_equal=torch.equal(pred,ref),max_abs=float((pred-ref).abs().max()),input_equal=evidence['input']['sha256']==prior['input']['sha256'],noise_equal=evidence['noise']['sha256']==prior['noise']['sha256'],initial_buffers_equal=evidence['initial_buffers']['sha256']==prior['initial_buffers']['sha256'],kernel_plan_equal=evidence['kernel_plan']==prior['kernel_plan'])
        (out/'cold_comparison.json').write_text(json.dumps(comparison,indent=2))
        assert comparison['input_equal'] and comparison['noise_equal'] and comparison['initial_buffers_equal'] and comparison['kernel_plan_equal'], comparison
        torch.testing.assert_close(pred,ref,atol=0,rtol=0)
    (out/f'{mode}.json').write_text(json.dumps(dict(status='PASS',physical_shape=list(physical.shape),quaternion_shape=list(poses.shape),process_id=os.getpid(),reference_protocol='independent cold reloads of post-update qualification artifact; historical uncontrolled hot/cold limitation retained')))

def gpu(out,batch_size):
    from accelerate import Accelerator,InitProcessGroupKwargs
    from datetime import timedelta
    acc=Accelerator(mixed_precision='bf16',kwargs_handlers=[InitProcessGroupKwargs(timeout=timedelta(minutes=40))])
    rank=acc.process_index;local=acc.local_process_index;world=acc.num_processes
    assert world in (8,16) and torch.cuda.is_available() and torch.version.cuda=='12.8'
    torch.cuda.set_device(local);device=f'cuda:{local}'
    identity=dict(rank=rank,local_rank=local,world_size=world,host=socket.gethostname(),python=sys.executable,torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(local),visible_gpus=torch.cuda.device_count(),memory=torch.cuda.get_device_properties(local).total_memory,allocator=os.environ.get('PYTORCH_CUDA_ALLOC_CONF'),cublas_workspace=os.environ.get('CUBLAS_WORKSPACE_CONFIG'))
    (out/f'identity.rank{rank}.json').write_text(json.dumps(identity,indent=2))
    x=torch.tensor([rank+1.],device=device);dist.all_reduce(x);assert x.item()==world*(world+1)//2
    cfg=config(batch_size);validate_contract(cfg)
    assert cfg.benchmark2027_training_draft.expected_world_size == world
    accumulation=int(cfg.model.grad_accumulation_steps)
    began=time.monotonic();model=strict_load(cfg.model.model_arch,cfg.model.pretrained_ckpt,device)
    model.apply_fp32_params()
    (out/f'strict_load.rank{rank}.json').write_text(json.dumps(model.initialization_audit,indent=2))
    proc=instantiate(cfg.model.processor);proc.train();ds=EE20Dataset(cfg.data.root,proc)
    from functools import partial
    from torch.utils.data import DataLoader
    from g05.utils.common.dist import ResumableDistributedSampler
    from g05.utils.common.pytorch_utils import set_global_seed
    sampler=ResumableDistributedSampler(ds,num_replicas=world,rank=rank,seed=cfg.seed,shuffle=True,batch_size=batch_size)
    sampler.set_epoch(0);sampler.set_start_batch(0)
    loader=DataLoader(ds,batch_size=batch_size,sampler=sampler,shuffle=False,num_workers=cfg.model.num_workers,pin_memory=cfg.model.pin_memory,persistent_workers=bool(cfg.model.num_workers and cfg.model.persistent_workers),worker_init_fn=set_global_seed(cfg.seed,get_worker_init_fn=True),collate_fn=partial(collate_fn_pad_sequences,padding_input_id=proc.pad_token_id),prefetch_factor=cfg.model.get('prefetch_factor',2) if cfg.model.num_workers else None)
    loader_iter=iter(loader)
    sequence_records=[]
    def audit_sequence(module,args,kwargs):
        ids=kwargs.get('input_ids')
        record=dict(call=len(sequence_records),batch=list(ids.shape) if ids is not None else None,split_index=kwargs.get('split_index'))
        sequence_records.append(record)
        with (out/f'sequence_trace.rank{rank}.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
    sequence_hook=model.model.register_forward_pre_hook(audit_sequence,with_kwargs=True)
    assert model.model.action_expert._gradient_checkpointing == bool(cfg.model.model_arch.checkpoint_action_expert)

    # Separate fixed visual panel is diagnostic-only; memory qualification uses native shuffled training batches.
    samples=[ds[ds.episodes[((i*131+rank*17)%2400)]['dataset_from_index']] for i in range(batch_size)]
    batch=move(collate_fn_pad_sequences(copy.deepcopy(samples),padding_input_id=proc.pad_token_id),device)
    assert batch['action'].shape==(batch_size,32,27) and (batch['action'][:,:,20:]==0).all()
    assert batch['action_dim_is_pad'][:,20:].all()
    groups=model.get_optim_param_groups(lr=cfg.model.learning_rate,weight_decay=cfg.model.weight_decay,apply_decay_on_norm_and_bias=cfg.model.get('apply_decay_on_norm_and_bias',False),backbone_lr_multiplier=1.,vision_lr_multiplier=1.)
    optimizer=torch.optim.AdamW(groups,lr=cfg.model.learning_rate,betas=tuple(cfg.model.betas),eps=1e-8,weight_decay=cfg.model.weight_decay,fused=cfg.get('use_fused_optimizer',False))
    from g05.utils.training.get_scheduler import get_scheduler
    scheduler=get_scheduler(name=cfg.model.lr_scheduler_type,optimizer=optimizer,
        num_warmup_steps=5000,num_training_steps=100000,lr_min_ratio=.9,constant_end_ratio=.95)
    ddp=torch.nn.parallel.DistributedDataParallel(model,device_ids=[local],find_unused_parameters=True,gradient_as_bucket_view=True,bucket_cap_mb=128)
    memory_record(out,rank,'ddp_ready',optimizer_entries=len(optimizer.state))
    torch.manual_seed(7);model.train()
    updates=3
    losses=[];grad_history=[]
    for update in range(updates):
        optimizer.zero_grad(set_to_none=True)
        for micro in range(accumulation):
            batch=move(next(loader_iter),device)
            assert batch['action'].shape==(batch_size,32,27) and batch['action_dim_is_pad'][:,20:].all()
            with ddp.no_sync() if micro < accumulation-1 else nullcontext():
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    loss,metrics=ddp(batch)
                    loss_value=loss.item()
                    assert __import__('math').isfinite(loss_value)
                (loss/accumulation).backward()
            memory_record(out,rank,'backward_complete',update=update+1,micro=micro+1,optimizer_entries=len(optimizer.state))
            print(f'[rank{rank}] update {update+1}/{updates}, accumulation {micro+1}/{accumulation} complete',flush=True)
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.);grad_history.append(grad.detach())
        optimizer.step();scheduler.step();optimizer.zero_grad(set_to_none=True)
        losses.append(loss_value)
        memory_record(out,rank,'optimizer_complete',update=update+1,optimizer_entries=len(optimizer.state))
    torch.cuda.synchronize()
    assert all(torch.isfinite(g) for g in grad_history)
    sequence_hook.remove()
    result=dict(native_sampler=True,native_per_micro_sync=False,checkpoint_action_expert=bool(cfg.model.model_arch.checkpoint_action_expert),sequence_trace=sequence_records,status='PASS',rank=rank,loss=losses[-1],losses=losses,gradient_norm=float(grad),per_gpu_batch=batch_size,gradient_accumulation=accumulation,peak_memory=torch.cuda.max_memory_allocated(),elapsed=time.monotonic()-began,qualification_optimizer_updates=updates,steady_state_forward_verified=True,formal_optimizer_updates=0)
    (out/f'forward.rank{rank}.json').write_text(json.dumps(result,indent=2))
    from benchmark2027_diagnostics import EE20PeriodicEvaluator,EE20_PARTS
    eval_batch=move(collate_fn_pad_sequences(copy.deepcopy(samples[:1]),padding_input_id=proc.pad_token_id),device)
    assert 'samples' in eval_batch and len(eval_batch['samples']) == 1
    evaluator=EE20PeriodicEvaluator([eval_batch],None,proc,EE20_PARTS,out/'diagnostics')
    diagnostic=evaluator.evaluate(model,acc,1,eval_batch=eval_batch)
    (out/f'diagnostic.rank{rank}.json').write_text(json.dumps(diagnostic,indent=2))
    if rank==0:
        assert (out/'diagnostics/eval_snapshots/step_1.html').is_file(),'real image diagnostic snapshot missing'
    states=collect_rank_states(step=updates,epoch=0,batch_idx=updates*accumulation,action_batch_idx=updates*accumulation,cfg=cfg)
    if rank==0:
        bundle=save_training_bundle(out/'checkpoint_smoke',model=model,step=updates,cfg=cfg,optimizer=optimizer,scheduler=scheduler,epoch=0,batch_idx=updates*accumulation,action_batch_idx=updates*accumulation,rank_states=states)
        (out/'bundle_path.txt').write_text(str(bundle)+'\n')
        manifest=json.loads((bundle/'checkpoint_manifest.json').read_text())
        payload=torch.load(bundle/manifest['weights_file'],map_location='cpu',mmap=True,weights_only=True)
        for k,v in model.state_dict().items():torch.testing.assert_close(v.detach().cpu(),payload['model_state_dict'][k],atol=0,rtol=0)
        optimizer.state.clear()
        torch.cuda.empty_cache()
        rng=restore_training_state(model,optimizer,scheduler,payload,cfg)
        assert payload['step']==updates and scheduler.last_epoch==updates
        (out/'native_save_restore.json').write_text(json.dumps(dict(status='PASS',weights_equal=True,optimizer_entries=len(optimizer.state),scheduler_last_epoch=scheduler.last_epoch,rank_states=len(states),bytes=sum(item['bytes'] for item in manifest['files'].values()),formal_training_started=False),indent=2))
    dist.barrier();dist.destroy_process_group()

if __name__=='__main__':
    mode=sys.argv[1];out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
    if mode.startswith('cold_'):cold(out,mode)
    elif mode=='identity':
        local=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(local);dist.init_process_group('nccl')
        rank=dist.get_rank();world=dist.get_world_size();assert world==8 and torch.cuda.device_count()==8 and torch.version.cuda=='12.8'
        x=torch.tensor([rank+1.],device=f'cuda:{local}');dist.all_reduce(x);assert x.item()==36
        (out/f'current_identity.rank{rank}.json').write_text(json.dumps(dict(rank=rank,world_size=world,host=socket.gethostname(),gpu=torch.cuda.get_device_name(local),memory=torch.cuda.get_device_properties(local).total_memory,python=sys.executable,torch=torch.__version__,cuda=torch.version.cuda)))
        dist.destroy_process_group()
    else:
        try:
            gpu(out,int(sys.argv[3]))
        except torch.OutOfMemoryError as error:
            rank=int(os.environ.get('RANK','0'))
            proof=memory_record(out,rank,'CUDA_OOM',error=str(error))
            (out/f'oom.rank{rank}.json').write_text(json.dumps(proof,indent=2))
            (out/f'oom_memory.rank{rank}.txt').write_text(torch.cuda.memory_summary())
            raise
