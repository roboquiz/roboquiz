"""Single-node DDP acceleration of the frozen v4 recipe; global batch remains 256."""
import argparse,json,math,os,time
from pathlib import Path
import numpy as np,torch,torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from .runtime import Frames,model,seed,opt,image_tensor,rngget,rngset
from .data import ref
from .record import write
def main():
 p=argparse.ArgumentParser();p.add_argument("--spec",required=True);p.add_argument("--data",required=True);p.add_argument("--recipe",required=True);p.add_argument("--output",required=True);p.add_argument("--probe",action="store_true");p.add_argument("--resume");a=p.parse_args()
 s=json.loads(Path(a.spec).read_text());d=json.loads(Path(a.data).read_text());rec=json.loads(Path(a.recipe).read_text())
 rank=int(os.environ["RANK"]);local=int(os.environ["LOCAL_RANK"]);world=int(os.environ["WORLD_SIZE"])
 assert world==8 and rec["effective_batch"]==256 and rec["local_microbatch"]==32
 torch.cuda.set_device(local);dev=torch.device("cuda",local);assert torch.cuda.is_available();req=os.environ.get("ROBOQUIZ_REQUIRE_GPU_NAME","");assert not req or req in torch.cuda.get_device_name(local)
 dist.init_process_group("nccl");seed(s["seed"]);torch.set_num_threads(4)
 out=Path(a.output)
 if rank==0:out.mkdir(exist_ok=False)
 dist.barrier()
 ds=Frames(d,"train");net,init=model(s,d);net=net.to(dev);net=DDP(net,device_ids=[local],static_graph=True)
 # Same seeded fresh initializer on every rank; rank-specific augmentation streams.
 torch.manual_seed(s["seed"]+rank);torch.cuda.manual_seed(s["seed"]+rank)
 optimizer=opt(net.module,rec["learning_rate"]);total=rec["steps"];warm=max(1,total//10)
 scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda n:max(1e-8,n/warm) if n<warm else .5*(1+math.cos(math.pi*(n-warm)/(total-warm))))
 b0=next(net.module.model.dino_model.parameters()).detach().clone();h0=net.module.model.regressor[1].weight.detach().clone()
 step=seen=epoch0=position=0
 if a.resume:
  ck=torch.load(a.resume,map_location="cpu",weights_only=False);assert ck["recipe"]==rec and ck["world_size"]==world
  net.module.load_state_dict(ck["model_state_dict"],strict=True);optimizer.load_state_dict(ck["optimizer"]);scheduler.load_state_dict(ck["scheduler"]);rngset(ck["rank_rng"][rank])
  step,seen,epoch0,position=ck["step"],ck["images_seen"],ck["epoch"],ck["position"];del ck
 if rank==0:write(out/"initialization.json",{**init,"world_size":world,"effective_batch":256,"local_microbatch":32,"augmentation":"same brightness/contrast distribution; independent deterministic rank streams; not bitwise-equivalent to single-card training"})
 def save(epoch,pos,final=False,probe=False):
  rngs=[None]*world;dist.all_gather_object(rngs,rngget())
  path=out/("probe.pt" if probe else "final.pt" if final else "step_%06d.pt"%step)
  if rank==0:
   assert not path.exists()
   torch.save({"model_state_dict":{k:v.detach().cpu().clone() for k,v in net.module.state_dict().items()},"optimizer":optimizer.state_dict(),"scheduler":scheduler.state_dict(),"step":step,"images_seen":seen,"recipe":rec,"init":init,"epoch":epoch,"position":pos,"world_size":world,"rank_rng":rngs},path)
  dist.barrier();return path
 def update(rgb,y,local_n,global_n):
  optimizer.zero_grad(set_to_none=True);x=image_tensor(rgb,dev,augment=True);y=y.to(dev)
  with torch.autocast("cuda",dtype=torch.bfloat16):
   pred=net(x);loss=torch.nn.functional.smooth_l1_loss(net.module.normalize(pred),net.module.normalize(y),beta=.01)
  assert torch.isfinite(loss);(loss*(local_n*world/global_n)).backward()
  grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1);assert torch.isfinite(grad);optimizer.step();scheduler.step()
  loss_sum=loss.detach()*local_n;dist.all_reduce(loss_sum,op=dist.ReduceOp.SUM)
  return float(loss_sum/global_n),float(grad),x
 begin=time.monotonic();times=[];losses=[];net.train();probe_path=None;probe_saved=False
 log=(out/"steps.jsonl").open("x") if rank==0 else None
 try:
  for epoch in range(epoch0,rec["epochs"]):
   order=np.random.default_rng(s["seed"]+epoch).permutation(len(ds));start=position if epoch==epoch0 else 0
   global_batches=[order[i:i+256].tolist() for i in range(start,len(ds),256)]
   local_batches=[];counts=[]
   for ids in global_batches:
    local_ids=ids[rank::world];counts.append(len(local_ids));local_batches.append(local_ids if local_ids else [ids[0]])
   loader=DataLoader(ds,batch_sampler=local_batches,num_workers=2,pin_memory=True,prefetch_factor=2)
   consumed=start
   for j,(rgb,y,indices) in enumerate(loader):
    global_n=len(global_batches[j]);n=counts[j];tick=time.monotonic()
    if a.probe and step==8:
     # Exact restored ninth update on every rank, including optimizer and per-rank RNG.
     value,grad,x=update(rgb,y,n,global_n)
     expected={k:v.detach().cpu().clone() for k,v in net.module.state_dict().items()}
     ck=torch.load(probe_path,map_location="cpu",weights_only=False)
     net.module.load_state_dict(ck["model_state_dict"],strict=True);optimizer.load_state_dict(ck["optimizer"]);scheduler.load_state_dict(ck["scheduler"]);rngset(ck["rank_rng"][rank]);del ck
     actual,grad,x=update(rgb,y,n,global_n)
     equal=value==actual and all(torch.equal(v.detach().cpu(),expected[k]) for k,v in net.module.state_dict().items())
     flag=torch.tensor(int(equal),device=dev);dist.all_reduce(flag,op=dist.ReduceOp.MIN);assert flag.item()==1,"DDP exact next-update restore mismatch"
     if rank==0:write(out/"result.json",{"pipeline_execution":"PASS","probe_only":True,"full_model_optimizer_per_rank_rng_next_update_equal":True,"world_size":world,"global_batch":256,"median_update_seconds":float(np.median(times[2:])),"effective_images_per_second":256/float(np.median(times[2:])),"peak_allocated_MiB_rank0":torch.cuda.max_memory_allocated()/2**20,"checkpoint":ref(probe_path),"init":init})
     return
    value,grad,x=update(rgb,y,n,global_n);torch.cuda.synchronize();times.append(time.monotonic()-tick);losses.append(value)
    step+=1;seen+=global_n;consumed+=global_n
    if rank==0:
     row={"step":step,"epoch":epoch,"position":consumed,"images_seen":seen,"loss":value,"gradient_norm":grad,"global_batch_actual":global_n,"rank_local_sizes":[len(global_batches[j][k::world]) for k in range(world)],"head_lr":optimizer.param_groups[1]["lr"],"update_seconds":times[-1],"elapsed_seconds":time.monotonic()-begin}
     log.write(json.dumps(row)+"\n");log.flush()
     if step%25==0:print(json.dumps(row),flush=True)
    if a.probe and step==8:probe_path=save(epoch,consumed,probe=True)
    elif not a.probe and step%rec["save_interval"]==0 and step<total:save(epoch,consumed)
   assert consumed==len(ds)
  assert not a.probe and step==total and seen==2*len(ds),(step,total,seen,len(ds))
  assert (next(net.module.model.dino_model.parameters())-b0).abs().max()>0 and (net.module.model.regressor[1].weight-h0).abs().max()>0
  final=save(rec["epochs"],0,final=True)
  # Strict final weight reload on rank 0; all ranks wait before terminal success.
  if rank==0:
   net.module.eval()
   with torch.no_grad(),torch.autocast("cuda",dtype=torch.bfloat16):expected=net.module(x).float().cpu()
   ck=torch.load(final,map_location="cpu",weights_only=False);net.module.load_state_dict(ck["model_state_dict"],strict=True);del ck
   with torch.no_grad(),torch.autocast("cuda",dtype=torch.bfloat16):actual=net.module(x).float().cpu()
   assert torch.equal(expected,actual)
   write(out/"result.json",{"pipeline_execution":"PASS","status":"FIXED_FINAL","step":step,"images_seen":seen,"world_size":world,"effective_batch":256,"checkpoint":ref(final),"recipe":ref(a.recipe),"strict_reload_equal":True,"backbone_and_head_updated":True,"wall_seconds":time.monotonic()-begin,"loss_first50":float(np.mean(losses[:50])),"loss_last50":float(np.mean(losses[-50:])),"peak_allocated_MiB_rank0":torch.cuda.max_memory_allocated()/2**20})
  dist.barrier()
 finally:
  if log:log.close()
  dist.destroy_process_group()
if __name__=="__main__":main()
