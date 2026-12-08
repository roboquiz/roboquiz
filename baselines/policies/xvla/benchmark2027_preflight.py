"""Bounded full-topology preflight, including persistent Adam-state memory."""
import json,os,time
from pathlib import Path
import torch
import numpy as np
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs
from benchmark2027 import profile,strict_load,prepared_loader,DEFAULT_BASE,save_model_only
from benchmark2027_qualify import native_args,identity,physical_node_uuid,batch_and_bridge,predict,observation
from xvla.train import build_optimizer,update_group_lrs,set_seed


def main():
    out=Path(os.environ['XVLA_PREFLIGHT_OUT']);out.mkdir(parents=True,exist_ok=True)
    acc=Accelerator(mixed_precision='bf16',kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)])
    rank=acc.process_index;torch.cuda.set_device(acc.local_process_index)
    args=native_args();args.qualification=True;args.ee20_profile='mix24_sdk2400'
    effective_batch=int(os.environ.get('XVLA_EFFECTIVE_BATCH','256'))
    assert effective_batch in (128,256) and effective_batch % acc.num_processes==0
    args.batch_size=effective_batch//acc.num_processes;args.num_workers=4
    count=int(os.environ.get('XVLA_QUAL_UPDATES','5'))
    assert 5<=count<=20
    assert acc.num_processes in (8,16,32) and torch.cuda.device_count()==8 and torch.version.cuda=='12.8'
    set_seed(rank)
    nodes=[None]*acc.num_processes;torch.distributed.all_gather_object(nodes,physical_node_uuid())
    assert None not in nodes and len(set(nodes))==acc.num_processes//8
    timings=[]
    for size in (1024,64*1024*1024):
        value=torch.full((size,),float(rank+1),device=acc.device);torch.cuda.synchronize();t=time.monotonic()
        torch.distributed.all_reduce(value);torch.cuda.synchronize()
        assert torch.equal(value,torch.full_like(value,acc.num_processes*(acc.num_processes+1)/2))
        timings.append(time.monotonic()-t)
    del value
    model,init=strict_load(DEFAULT_BASE)
    loader,bridge,pop=prepared_loader(args,model,acc)
    optim=build_optimizer(model,args.learning_rate,args.weight_decay,tuple(args.betas),args.learning_coef)
    model,optim=acc.prepare(model,optim);model.train();records=[]
    for step in range(count):
        acc.wait_for_everyone();torch.cuda.synchronize();start=time.monotonic()
        batch=next(loader);batch={k:v.to(acc.device) for k,v in batch.items()}
        assert batch['action'].shape==(args.batch_size,30,20)
        assert batch['image_input'].shape==(args.batch_size,3,3,224,224)
        assert batch['input_ids'].shape==(args.batch_size,128)
        update_group_lrs(optim,step,args)
        loss_dict=model(**batch);loss=sum(loss_dict.values());assert torch.isfinite(loss)
        acc.backward(loss);grad=acc.clip_grad_norm_(model.parameters(),1.);assert torch.isfinite(grad)
        optim.step();optim.zero_grad(set_to_none=True);torch.cuda.synchronize()
        elapsed=time.monotonic()-start
        maximum=torch.tensor(elapsed,device=acc.device);torch.distributed.all_reduce(maximum,op=torch.distributed.ReduceOp.MAX)
        item={'completed_qualification_updates':step+1,'loss':float(loss.detach()),'gradient_norm':float(grad),'rank_seconds':elapsed,'global_step_seconds':float(maximum),'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30,'free_gib_after_update':torch.cuda.mem_get_info()[0]/2**30}
        records.append(item)
        with (out/f'steps_rank{rank}.jsonl').open('a') as f:f.write(json.dumps(item)+'\n')
        if rank==0:print('QUALIFICATION_UPDATE '+json.dumps(item),flush=True)
    native=acc.unwrap_model(model).eval()
    if rank==0:
        fixed,_,_=batch_and_bridge()
        np.savez(out/'reference_inputs.npz',**{k:v.detach().cpu().numpy() for k,v in observation(fixed).items()})
        np.save(out/'reference.npy',predict(native,fixed,out/'reference_backend.json'))
    checkpoint=save_model_only(model,acc,out,count,bridge,args,pop)
    record={'status':'PASS','identity':identity(),'rank':rank,'world_size':acc.num_processes,'population':pop,'physical_nodes':nodes,'microbatch':args.batch_size,'gradient_accumulation_steps':1,'effective_batch':effective_batch,'steps':records,'steady_seconds_per_update':sum(s['global_step_seconds'] for s in records[2:])/len(records[2:]),'allreduce_seconds':timings,'strict_initialization':init,'qualification_optimizer_updates':count,'checkpoint':str(checkpoint),'formal_training_started':False,'intranode_collective_pass':True,'inter_node_rdma_applicable':len(set(nodes))>1,'source_identity':json.loads(Path(os.environ['XVLA_SOURCE_IDENTITY']).read_text())}
    (out/f'rank{rank}.json').write_text(json.dumps(record,indent=2)+'\n')
    acc.wait_for_everyone();acc.end_training()

if __name__=='__main__':
    try:main()
    except torch.cuda.OutOfMemoryError:
        out=Path(os.environ['XVLA_PREFLIGHT_OUT']);out.mkdir(parents=True,exist_ok=True)
        (out/f'OOM-rank{os.environ.get("RANK","unknown")}.json').write_text(json.dumps({'actual_cuda_oom':True,'world_size':os.environ.get('WORLD_SIZE'),'microbatch':int(os.environ.get('XVLA_EFFECTIVE_BATCH','256'))//int(os.environ.get('WORLD_SIZE','8')),'gradient_accumulation_steps':1,'time':time.time()}))
        raise
