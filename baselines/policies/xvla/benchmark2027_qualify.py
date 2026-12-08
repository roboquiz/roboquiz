"""Bounded qualification only: real Foundation model, no rollout/formal training."""
from __future__ import annotations
import argparse,datetime,json,os,socket,sys,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from benchmark2027_inference import fixed_fp32_inference,backend_identity
from benchmark2027 import (DEFAULT_BASE,profile,make_bridge,strict_load,save_model_only,
                           save_checkpoint,resume_full_state,prepared_loader,sha256)
from benchmark2027_data import EE20Dataset,ee20_to_robodojo


def identity():
    import accelerate,transformers
    return {'host':socket.gethostname(),'python':sys.executable,'torch':torch.__version__,
            'cuda':torch.version.cuda,'cuda_available':torch.cuda.is_available(),'visible_gpus':torch.cuda.device_count(),
            'accelerate':accelerate.__version__,'transformers':transformers.__version__,
            'pythonpath':os.environ.get('PYTHONPATH'),'training_started':False,
            'physical_node_uuid':physical_node_uuid(),'backend_at_identity':backend_identity()}


def physical_node_uuid():
    for name in ('/sys/class/dmi/id/product_uuid','/sys/devices/virtual/dmi/id/product_uuid'):
        p=Path(name)
        if p.is_file():return p.read_text().strip()
    return None


def batch_and_bridge(base=DEFAULT_BASE,model_rotation_layout=None):
    pop=profile(os.environ.get('XVLA_QUAL_PROFILE','curated25_v4'));bridge=make_bridge(base,pop,False,model_rotation_layout=model_rotation_layout)
    data=EE20Dataset(pop['root'],bridge,30)
    # Choose a fixed valid observation with a deliberately masked tail for poison checks.
    e=data.episodes[0]
    sample=data[e['dataset_from_index']+min(20,e['length']-1)]
    sample['action_mask'][-5:]=False
    sample['action'][-5:]=0
    sample['action_gripper_target'][-5:]=0
    if not sample['action_mask'].any():raise ValueError('Qualification sample has no valid action')
    return {k:v[None].cuda() for k,v in sample.items()},bridge,pop


def observation(batch):
    return {k:v for k,v in batch.items() if k not in ('action','action_mask','action_gripper_target')}


def predict(model,batch,backend_path=None):
    torch.manual_seed(23017);torch.cuda.manual_seed_all(23017)
    # This is the same context used by the deployment adapter. In particular,
    # training's benchmark=True must not choose the first FP32 convolution plan.
    with fixed_fp32_inference():
        if backend_path is not None:
            Path(backend_path).write_text(json.dumps({
                **backend_identity(),"model_weight_dtype":str(next(model.parameters()).dtype),
                "fixed_noise_seed":23017,
            },indent=2)+"\n")
        return model.generate_actions(**observation(batch),steps=10).float().cpu().numpy()


def native_args():
    name=os.environ.get('XVLA_QUAL_PROFILE','curated25_v4')
    return SimpleNamespace(models=DEFAULT_BASE,train_metas_path=profile(name)['root'],
        ee20_profile=name,qualification=True,
        learning_rate=1e-4,learning_coef=.1,weight_decay=.01,betas=[.9,.95],max_grad_norm=1.,
        iters=100000,freeze_steps=1000,warmup_steps=1000,use_lr_warmup=True,use_cosine_decay=False,min_lr_ratio=.1,
        batch_size=1,seed=0,save_interval=5000,domain_id=0,num_workers=0,
        checkpoint_mode='full_state',resume_from=None)


def real_step(model,batch,accelerator):
    from xvla.train import build_optimizer,update_group_lrs
    args=native_args()
    optim=build_optimizer(model,args.learning_rate,args.weight_decay,tuple(args.betas),args.learning_coef)
    model,optim=accelerator.prepare(model,optim)
    model.train();update_group_lrs(optim,0,args)
    loss_dict=model(**batch);loss=sum(loss_dict.values())
    if not torch.isfinite(loss):raise ValueError('Nonfinite real Foundation loss')
    accelerator.backward(loss)
    grad=accelerator.clip_grad_norm_(model.parameters(),1.)
    if not torch.isfinite(grad):raise ValueError('Nonfinite real gradient')
    optim.step();optim.zero_grad(set_to_none=True)
    return model,{'loss':float(loss.detach()),'grad_norm':float(grad),
                  'loss_components':{k:float(v.detach()) for k,v in loss_dict.items()},
                  'qualified_optimizer_updates':1,'formal_training_started':False}


def single(out):
    from accelerate import Accelerator
    assert torch.cuda.is_available() and torch.cuda.device_count()>=1 and torch.version.cuda=='12.8'
    start=time.monotonic();batch,bridge,pop=batch_and_bridge()
    model,init=strict_load(DEFAULT_BASE);model.cuda().eval()
    # Fixed random draw, no dropout: invalid NaNs must not change a real forward.
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        torch.manual_seed(73);before=model(**batch)
        poisoned={**batch,'action':batch['action'].clone(),'action_gripper_target':batch['action_gripper_target'].clone()}
        poisoned['action'][~batch['action_mask']]=float('nan')
        poisoned['action_gripper_target'][~batch['action_mask'][...,[9,19]]]=float('nan')
        torch.manual_seed(73);after=model(**poisoned)
        for k in before:torch.testing.assert_close(before[k],after[k],rtol=0,atol=0)
    accelerator=Accelerator(mixed_precision='bf16')
    model,step=real_step(model,batch,accelerator)
    model=accelerator.unwrap_model(model).eval()
    reference=predict(model,batch);np.save(out/'reference.npy',reference)
    physical=bridge.physical_actions(reference)
    packet=ee20_to_robodojo(physical)
    assert reference.shape==(1,30,20) and packet.shape==(1,30,16) and np.isfinite(packet).all()
    checkpoint=save_model_only(model,accelerator,out,1,bridge,native_args(),pop)
    result={'status':'PASS','identity':identity(),'initialization':init,'mask_poison_exact':True,
        **step,'checkpoint':str(checkpoint),'reference':str(out/'reference.npy'),
        'ee20_shape':list(reference.shape),'bridge_shape':list(packet.shape),
        'peak_gpu_gib':torch.cuda.max_memory_allocated()/2**30,'seconds':time.monotonic()-start}
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')


def reload(out,checkpoint,reference):
    # Separate Python process, local assets only; never falls back to the base processor.
    from xvla.models.processing_xvla import XVLAProcessor
    from benchmark2027_data import EE20Normalizer,EE20Processor,rotation_layout_from_contract
    checkpoint=Path(checkpoint);manifest=json.loads((checkpoint/'checkpoint_manifest.json').read_text())
    for item in manifest['files']:
        p=checkpoint/item['path']
        assert p.stat().st_size==item['bytes'] and sha256(p)==item['sha256'],p
    model,init=strict_load(checkpoint);model.cuda().eval()
    contract=json.loads((checkpoint/'ee20_contract.json').read_text())
    layout=rotation_layout_from_contract(contract)
    batch,_,_=batch_and_bridge(model_rotation_layout=layout)
    # Reload tokenizer/image processor/stats from exported checkpoint and compare actual inputs.
    pop=profile(os.environ.get('XVLA_QUAL_PROFILE','curated25_v4'))
    bridge=EE20Processor(XVLAProcessor.from_pretrained(checkpoint,local_files_only=True),
                         EE20Normalizer(checkpoint/'normalization_stats.json',contract['normalization_sha256']),
                         domain_id=contract['domain_id'],model_rotation_layout=layout)
    d=EE20Dataset(pop['root'],bridge,30);sample=d[min(20,d.episodes[0]['length']-1)]
    for key in observation(batch):torch.testing.assert_close(sample[key][None].cuda(),batch[key],rtol=0,atol=0)
    saved_inputs=Path(reference).with_name("reference_inputs.npz")
    saved_inputs_exact=False
    if saved_inputs.is_file():
        with np.load(saved_inputs) as arrays:
            current=observation(batch)
            assert set(arrays.files)==set(current)
            for key,value in current.items():
                np.testing.assert_array_equal(arrays[key],value.detach().cpu().numpy())
        saved_inputs_exact=True
    prediction=predict(model,batch,out/"reload_backend.json");expected=np.load(reference)
    # FP32 consistency uses PyTorch's published dtype defaults, not a new
    # result-selected threshold. Preserve the separate bitwise verdict.
    np.save(out/'reload_prediction.npy',prediction)
    torch.testing.assert_close(torch.from_numpy(prediction),torch.from_numpy(expected))
    ee20_to_robodojo(bridge.physical_actions(prediction))
    result={'status':'PASS','identity':identity(),'strict_reload':init,'fixed_input_inference_consistent':True,
        'fixed_input_inference_bitwise_exact':bool(np.array_equal(prediction,expected)),
        'saved_reference_inputs_exact':saved_inputs_exact,
        'criterion':'torch.testing.assert_close float32 defaults: rtol1.3e-6, atol1e-5',
        'max_absolute_difference':float(np.max(np.abs(prediction-expected))),'checkpoint_bytes':sum(p.stat().st_size for p in checkpoint.rglob('*') if p.is_file()),
        'model_only':manifest.get('model_only_inference_checkpoint',True),
        'optimizer_resume_supported':manifest.get('optimizer_resume_supported',False),
        'training_state_present':(checkpoint/'training_state').exists()}
    (out/'reload_result.json').write_text(json.dumps(result,indent=2)+'\n')


def rdma(out):
    import torch.distributed as dist
    from datetime import timedelta
    torch.cuda.set_device(int(os.environ.get('LOCAL_RANK','0')))
    dist.init_process_group('nccl',timeout=timedelta(seconds=180))
    rank=dist.get_rank();world=dist.get_world_size()
    assert world==2 and torch.cuda.device_count()==1
    hosts=[None]*world;dist.all_gather_object(hosts,physical_node_uuid())
    assert None not in hosts and len(set(hosts))==2,('Two distinct physical nodes required',hosts)
    timings=[]
    for elements in [1024,64*1024*1024]:
        value=torch.full((elements,),rank+1.,device='cuda');torch.cuda.synchronize();t=time.monotonic()
        dist.all_reduce(value);torch.cuda.synchronize();timings.append(time.monotonic()-t)
        assert torch.equal(value,torch.full_like(value,3.))
    (out/f'rank{rank}.json').write_text(json.dumps({'status':'PASS','identity':identity(),'hosts':hosts,'world_size':world,
        'allreduce_sizes_bytes':[4096,268435456],'seconds':timings,'requested_transport':os.environ.get('NCCL_NET'),
        'note':'Actual NET/IB must also be verified from NCCL logs'},indent=2)+'\n')
    dist.barrier();dist.destroy_process_group()


def distributed(out):
    from accelerate import Accelerator
    from accelerate.utils import DistributedDataParallelKwargs
    accelerator=Accelerator(mixed_precision='bf16',kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)])
    assert accelerator.num_processes==2 and torch.cuda.device_count()==1
    batch,bridge,pop=batch_and_bridge();model,init=strict_load(DEFAULT_BASE);model.cuda()
    model,step=real_step(model,batch,accelerator)
    accelerator.wait_for_everyone()
    native=accelerator.unwrap_model(model).eval()
    prediction=predict(native,batch)
    np.save(out/f'reference_rank{accelerator.process_index}.npy',prediction)
    # Counts differ across ranks to exercise the distributed valid-cell reduction.
    from xvla.models.action_hub import valid_mean
    value=torch.tensor([2.,8.],device='cuda',requires_grad=True)
    mask=torch.tensor([True,accelerator.process_index==1],device='cuda')
    loss=valid_mean(value,mask);reduced=accelerator.reduce(loss.detach(),reduction='mean')
    torch.testing.assert_close(reduced,torch.tensor(4.,device='cuda'))
    checkpoint=save_model_only(model,accelerator,out,1,bridge,native_args(),pop)
    (out/f'rank{accelerator.process_index}.json').write_text(json.dumps({'status':'PASS','identity':identity(),
        'initialization':init,'world_size':accelerator.num_processes,**step,'checkpoint':str(checkpoint),
        'distributed_unequal_valid_mean':float(reduced),'peak_gpu_gib':torch.cuda.max_memory_allocated()/2**30},indent=2)+'\n')
    accelerator.end_training()


def full_state(out):
    """Bounded one-GPU real-model replay of the next optimizer update."""
    from accelerate import Accelerator
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG')!=':4096:8':
        raise ValueError('Full-state qualification requires CUBLAS_WORKSPACE_CONFIG=:4096:8')
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    sys.path.insert(0,str(Path(__file__).resolve().parent/'xvla'))
    from xvla.train import build_optimizer,update_group_lrs
    assert torch.cuda.is_available() and torch.cuda.device_count()==1 and torch.version.cuda=='12.8'
    args=native_args()
    if args.ee20_profile!='mix24_sdk2400':
        raise ValueError('Full-state qualification must use the selected mix24 population')
    accelerator=Accelerator(mixed_precision='bf16')
    model,initialization=strict_load(DEFAULT_BASE)
    loader,bridge,pop=prepared_loader(args,model,accelerator)
    optim=build_optimizer(model,args.learning_rate,args.weight_decay,tuple(args.betas),args.learning_coef)
    model,optim=accelerator.prepare(model,optim)
    model.train()

    def update(batch,step):
        batch={key:value.to(accelerator.device,non_blocking=True) for key,value in batch.items()}
        update_group_lrs(optim,step,args)
        loss=sum(model(**batch).values())
        if not torch.isfinite(loss): raise FloatingPointError('Nonfinite qualification loss')
        accelerator.backward(loss)
        accelerator.clip_grad_norm_(model.parameters(),args.max_grad_norm)
        optim.step();optim.zero_grad()
        return loss.detach().float().cpu()

    iterator=loader.iter_from(0)
    first=next(iterator)
    first_loss=update(first,0)
    checkpoint=save_checkpoint(model,accelerator,out,1,bridge,args,pop,
                               optimizer=optim,data_loader=loader,mode='full_state')
    second=next(iterator)
    second_loss=update(second,1)
    head=list(accelerator.unwrap_model(model).transformer.action_decoder.parameters())
    expected_head=[p.detach().cpu().clone() for p in head[:2]]
    assert resume_full_state(checkpoint,accelerator,args,pop,loader)==1
    replay=next(loader.iter_from(1))
    for key in second: torch.testing.assert_close(second[key],replay[key],rtol=0,atol=0)
    replay_loss=update(replay,1)
    for expected,param in zip(expected_head,head):
        torch.testing.assert_close(expected,param.detach().cpu(),rtol=0,atol=0)
    torch.testing.assert_close(second_loss,replay_loss,rtol=0,atol=0)
    result={'status':'PASS','identity':identity(),'initialization':initialization,
            'first_loss':float(first_loss),'next_update_loss':float(second_loss),
            'next_update_replay_loss':float(replay_loss),
            'next_batch_exact':True,'next_action_head_update_exact':True,
            'checkpoint':str(checkpoint),
            'checkpoint_bytes':sum(p.stat().st_size for p in checkpoint.rglob('*') if p.is_file()),
            'peak_gpu_gib':torch.cuda.max_memory_allocated()/2**30,
            'formal_training_started':False}
    (out/'full_state_result.json').write_text(json.dumps(result,indent=2)+'\n')
    accelerator.end_training()


def full_state_replay(out,checkpoint):
    """Replay twice from one saved state without writing another large artifact."""
    from accelerate import Accelerator
    if os.environ.get('XVLA_DETERMINISTIC_TEST')=='1':
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
    sys.path.insert(0,str(Path(__file__).resolve().parent/'xvla'))
    from xvla.train import build_optimizer,update_group_lrs
    args=native_args()
    accelerator=Accelerator(mixed_precision='bf16')
    model,_=strict_load(DEFAULT_BASE)
    loader,_,pop=prepared_loader(args,model,accelerator)
    optim=build_optimizer(model,args.learning_rate,args.weight_decay,tuple(args.betas),args.learning_coef)
    model,optim=accelerator.prepare(model,optim)
    model.train()
    observations=[]
    for _ in range(2):
        step=resume_full_state(checkpoint,accelerator,args,pop,loader)
        batch=next(loader.iter_from(step))
        batch={key:value.to(accelerator.device) for key,value in batch.items()}
        rng=torch.cuda.get_rng_state().cpu().clone()
        update_group_lrs(optim,step,args)
        loss=sum(model(**batch).values())
        accelerator.backward(loss)
        accelerator.clip_grad_norm_(model.parameters(),args.max_grad_norm)
        optim.step();optim.zero_grad()
        head=next(accelerator.unwrap_model(model).transformer.action_decoder.parameters()).detach().cpu().clone()
        observations.append({'loss':loss.detach().float().cpu(),'head':head,'rng':rng})
    delta=(observations[0]['head']-observations[1]['head']).abs()
    result={'status':'PASS' if torch.equal(observations[0]['head'],observations[1]['head']) else 'NUMERIC_DIFFERENCE',
            'identity':identity(),'checkpoint':str(checkpoint),
            'rng_exact':torch.equal(observations[0]['rng'],observations[1]['rng']),
            'losses':[float(x['loss']) for x in observations],
            'loss_exact':torch.equal(observations[0]['loss'],observations[1]['loss']),
            'head_bitwise_exact':torch.equal(observations[0]['head'],observations[1]['head']),
            'head_max_absolute_difference':float(delta.max()),
            'head_mismatched_elements':int((delta!=0).sum()),
            'head_elements':delta.numel(),'formal_training_started':False}
    (out/'replay_result.json').write_text(json.dumps(result,indent=2)+'\n')
    accelerator.end_training()
    if result['status']!='PASS':
        raise AssertionError('Repeated full-state replay differed; see replay_result.json')


def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['single','reload','rdma','distributed','full_state','full_state_replay'],required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--checkpoint');p.add_argument('--reference')
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4)
    print(json.dumps({'mode':a.mode,'identity':identity(),'start_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}),flush=True)
    if a.mode=='single':single(a.out)
    elif a.mode=='reload':reload(a.out,a.checkpoint,a.reference)
    elif a.mode=='rdma':rdma(a.out)
    elif a.mode=='full_state':full_state(a.out)
    elif a.mode=='full_state_replay':full_state_replay(a.out,a.checkpoint)
    else:distributed(a.out)
    print('QUALIFICATION_PASS '+a.mode,flush=True)

if __name__=='__main__':main()
