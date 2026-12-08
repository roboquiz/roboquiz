"""Frozen-recipe single-A800 fresh initialization, full continuation and GT evaluation."""
import argparse,collections,contextlib,hashlib,json,math,os,random,sys,time
from pathlib import Path
import numpy as np,torch
from torch.utils.data import Dataset,DataLoader
from .record import write,sha
from .data import ref,checked,XYZ,ROT
def seed(n):
 torch.use_deterministic_algorithms(True);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
 random.seed(n);np.random.seed(n);torch.manual_seed(n);torch.cuda.manual_seed_all(n)
def digest_tensor(t):return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def model(s,d):
 s=dict(s);d=dict(d);original_dino=s["dino"]
 if not Path(original_dino,"model.safetensors").is_file():
  restored=Path("./runs")
  d["dino_assets"]={str(restored/Path(p).name):h for p,h in d["dino_assets"].items()}
  s["dino"]=str(restored)
 sys.path.insert(0,s["upstream"]);from idm.idm import IDM
 for p,h in d["dino_assets"].items():assert sha(p)==h,p
 net=IDM(model_name="dino",dinov2_name=s["dino"],freeze_dinov2=False,output_dim=18)
 net.train_mean.copy_(torch.tensor(d["training_mean"]));net.train_std.copy_(torch.tensor(d["training_std"]))
 assert torch.equal(net.train_mean[ROT],torch.zeros(12)) and torch.equal(net.train_std[ROT],torch.ones(12))
 # Direct independent backbone reload verifies actual initializer, not just configuration flags.
 from transformers import Dinov2WithRegistersModel
 source=Dinov2WithRegistersModel.from_pretrained(s["dino"])
 assert all(torch.equal(v,source.state_dict()[k]) for k,v in net.model.dino_model.state_dict().items())
 info={"init":"pretrained_DINOv2_plus_fresh_seeded_head","RoboTwin_checkpoint_loaded":False,"backbone_strict_tensor_equal":True,
       "head_sha256":digest_tensor(net.model.regressor[1].weight),"backbone_first_tensor_sha256":digest_tensor(next(net.model.dino_model.parameters())),"output_dim":18,"raw_rot6d":True,"configured_DINO_root":original_dino,"actual_DINO_root":s["dino"],"actual_DINO_assets":d["dino_assets"]}
 del source;return net,info
def gpu():
 assert torch.cuda.device_count()==1
 assert torch.cuda.is_available(),"CUDA required";req=os.environ.get("ROBOQUIZ_REQUIRE_GPU_NAME","");assert not req or req in torch.cuda.get_device_name(0),torch.cuda.get_device_name(0)
 return torch.device("cuda:0")
def image_tensor(x,dev,augment=False):
 x=x.to(dev,dtype=torch.float32,non_blocking=True).permute(0,3,1,2)/255
 x=torch.nn.functional.interpolate(x,size=(518,518),mode="bilinear",align_corners=False,antialias=True)
 if augment:
  b=torch.empty((),device=dev).uniform_(.8,1.2);c=torch.empty((),device=dev).uniform_(.8,1.2)
  x=(x*b).clamp(0,1);u=x.mean((-2,-1),keepdim=True);x=((x-u)*c+u).clamp(0,1)
 return (x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
class Frames(Dataset):
 def __init__(self,d,split,train_diag=False):
  import cv2
  cv2.setNumThreads(1)
  self.rows=[r for r in d["rows"] if r["split"]==split];self.meta=[]
  if train_diag:
   self.rows=[next(r for r in self.rows if r["task"]==t) for t in sorted({r["task"] for r in self.rows})]
  for r in self.rows:
   with np.load(checked(r["cache_meta"])) as z:self.meta.append({k:z[k] for k in z.files})
  self.ends=np.cumsum([len(m["target"]) for m in self.meta]);self.handles=collections.OrderedDict()
 def __len__(self):return int(self.ends[-1])
 def loc(self,i):
  ep=int(np.searchsorted(self.ends,i,side="right"));return ep,int(i-(self.ends[ep-1] if ep else 0))
 def __getitem__(self,i):
  import cv2
  e,k=self.loc(i);p=self.rows[e]["cache"]["path"]
  if p not in self.handles:
   if len(self.handles)>=64:self.handles.popitem(last=False)[1].close()
   self.handles[p]=open(p,"rb")
  h=self.handles.pop(p);self.handles[p]=h;off,n=self.meta[e]["offset"][k];h.seek(int(off));b=h.read(int(n));assert len(b)==n
  im=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR);assert im is not None
  return torch.from_numpy(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)),torch.from_numpy(self.meta[e]["target"][k]),int(i)
def opt(net,lr):
 a=[];b=[]
 for n,p in net.named_parameters():(a if "dino_model" in n else b).append(p)
 return torch.optim.AdamW([{"params":a,"lr":lr*.1},{"params":b,"lr":lr}],weight_decay=.01)
def rngget():return dict(py=random.getstate(),np=np.random.get_state(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all())
def rngset(v):
 random.setstate(v["py"]);np.random.set_state(v["np"]);torch.set_rng_state(v["cpu"]);torch.cuda.set_rng_state_all(v["cuda"])
def save(p,net,optimizer,scheduler,step,seen,recipe,init,epoch,position):
 assert not Path(p).exists()
 torch.save({"model_state_dict":{k:v.detach().cpu().clone() for k,v in net.state_dict().items()},"optimizer":optimizer.state_dict(),"scheduler":scheduler.state_dict() if scheduler else None,"step":step,"images_seen":seen,"recipe":recipe,"init":init,"epoch":epoch,"position":position,"rng":rngget()},p)
def probe(spec,data,out,batch):
 s=json.loads(Path(spec).read_text());d=json.loads(Path(data).read_text());out=Path(out);out.mkdir(exist_ok=False);dev=gpu();seed(s["seed"])
 ds=Frames(d,"train");net,init=model(s,d);net.to(dev).train();o=opt(net,2.14e-4)
 batchitems=[ds[i%len(ds)] for i in range(batch)]
 x=image_tensor(torch.stack([v[0] for v in batchitems]),dev);y=torch.stack([v[1] for v in batchitems]).to(dev)
 before=net.model.regressor[1].weight.detach().clone();bp=next(net.model.dino_model.parameters()).detach().clone();times=[];losses=[];torch.cuda.reset_peak_memory_stats()
 def update():
  o.zero_grad(set_to_none=True)
  with torch.autocast("cuda",dtype=torch.bfloat16):
   pred=net(x);loss=torch.nn.functional.smooth_l1_loss(net.normalize(pred),net.normalize(y),beta=.01)
  assert torch.isfinite(loss);loss.backward();g=torch.nn.utils.clip_grad_norm_(net.parameters(),1);assert torch.isfinite(g);o.step();return float(loss.detach())
 for i in range(8):
  t=time.monotonic();losses.append(update());torch.cuda.synchronize();times.append(time.monotonic()-t)
 assert (net.model.regressor[1].weight-before).abs().max()>0 and (next(net.model.dino_model.parameters())-bp).abs().max()>0
 save(out/"probe.pt",net,o,None,8,batch*8,{"purpose":"engineering_only"},init,0,batch*8)
 # Resume exact next update from optimizer+RNG and compare full tensor equality.
 saved_model={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
 expected_loss=update();expected={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
 ck=torch.load(out/"probe.pt",map_location="cpu",weights_only=False)
 assert all(torch.equal(v,ck["model_state_dict"][k]) for k,v in saved_model.items()),"serialized weights differ"
 net.load_state_dict(ck["model_state_dict"],strict=True);o.load_state_dict(ck["optimizer"]);rngset(ck["rng"])
 assert all(torch.equal(v.detach().cpu(),saved_model[k]) for k,v in net.state_dict().items()),"restore differs"
 actual_loss=update();assert expected_loss==actual_loss
 differences={k:float((v.detach().cpu()-expected[k]).abs().max()) for k,v in net.state_dict().items() if not torch.equal(v.detach().cpu(),expected[k])}
 write(out/"reload_diagnosis.json",{"model_serialized_and_restored_bitwise_equal":True,"next_loss_equal":expected_loss==actual_loss,"next_update_differences":differences,"peak_allocated_MiB":torch.cuda.max_memory_allocated()/2**20,"median_step_seconds":float(np.median(times[2:]))})
 assert not differences,"next-update bitwise mismatch; inspect saved per-tensor diagnosis"
 write(out/"result.json",{"pipeline_execution":"PASS","spec":ref(spec),"data":ref(data),"init":init,"microbatch":batch,"median_step_seconds":float(np.median(times[2:])),"images_per_second":batch/float(np.median(times[2:])),"peak_allocated_MiB":torch.cuda.max_memory_allocated()/2**20,"losses":losses,"full_model_optimizer_rng_next_update_equal":True,"probe_not_formal_initialization":True,"checkpoint":ref(out/"probe.pt")})
def train(spec,data,recipe,out,resume=None):
 s=json.loads(Path(spec).read_text());d=json.loads(Path(data).read_text());rec=json.loads(Path(recipe).read_text());assert rec["spec"]==ref(spec) and rec["data"]==ref(data)
 out=Path(out);out.mkdir(exist_ok=False);dev=gpu();seed(s["seed"]);ds=Frames(d,"train");net,init=model(s,d);net.to(dev).train();o=opt(net,rec["learning_rate"])
 total=rec["steps"];warm=max(1,total//10)
 sch=torch.optim.lr_scheduler.LambdaLR(o,lambda n:max(1e-8,n/warm) if n<warm else .5*(1+math.cos(math.pi*(n-warm)/(total-warm))))
 step=seen=epoch0=position=0
 if resume:
  ck=torch.load(resume,map_location="cpu",weights_only=False);assert ck["recipe"]==rec
  net.load_state_dict(ck["model_state_dict"],strict=True);o.load_state_dict(ck["optimizer"]);sch.load_state_dict(ck["scheduler"]);rngset(ck["rng"])
  step,seen,epoch0,position=ck["step"],ck["images_seen"],ck["epoch"],ck["position"];init=ck["init"];del ck
 write(out/"initialization.json",init)
 begin=time.monotonic();b0=next(net.model.dino_model.parameters()).detach().clone();h0=net.model.regressor[1].weight.detach().clone()
 torch.cuda.reset_peak_memory_stats();losses=[];lastpath=None
 def checkpoint(epoch,pos,final=False):
  p=out/("final.pt" if final else "step_%06d.pt"%step);save(p,net,o,sch,step,seen,rec,init,epoch,pos);return p
 with (out/"steps.jsonl").open("x") as log:
  for epoch in range(epoch0,rec["epochs"]):
   order=np.random.default_rng(s["seed"]+epoch).permutation(len(ds))
   start=position if epoch==epoch0 else 0
   batches=[order[i:i+rec["microbatch"]].tolist() for i in range(start,len(ds),rec["microbatch"])]
   loader=DataLoader(ds,batch_sampler=batches,num_workers=rec["workers"],pin_memory=True,prefetch_factor=2)
   consumed=start;in_update=0;o.zero_grad(set_to_none=True);weighted_loss=0.;tick=time.monotonic()
   target_update=min(rec["effective_batch"],len(ds)-consumed)
   for rgb,y,idx in loader:
    x=image_tensor(rgb,dev,augment=True);y=y.to(dev,non_blocking=True);n=len(y)
    with torch.autocast("cuda",dtype=torch.bfloat16):
     pred=net(x);loss=torch.nn.functional.smooth_l1_loss(net.normalize(pred),net.normalize(y),beta=.01)
    assert torch.isfinite(loss);(loss*n/target_update).backward();in_update+=n;consumed+=n;seen+=n;weighted_loss+=float(loss.detach())*n
    if in_update==target_update:
     grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1);assert torch.isfinite(grad);o.step();sch.step();o.zero_grad(set_to_none=True);step+=1
     v=weighted_loss/in_update;losses.append(v);row={"step":step,"epoch":epoch,"position":consumed,"images_seen":seen,"loss":v,"gradient_norm":float(grad),"head_lr":o.param_groups[1]["lr"],"update_seconds":time.monotonic()-tick}
     log.write(json.dumps(row)+"\n");log.flush()
     if step%25==0:print(json.dumps({**row,"elapsed":time.monotonic()-begin}),flush=True)
     in_update=0;weighted_loss=0;tick=time.monotonic();target_update=min(rec["effective_batch"],len(ds)-consumed)
     if step%rec["save_interval"]==0 and step<total:lastpath=checkpoint(epoch,consumed)
     if time.monotonic()-begin>rec["segment_seconds"] and step<total:
      if lastpath is None or lastpath.name!="step_%06d.pt"%step:lastpath=checkpoint(epoch,consumed)
      write(out/"result.json",{"pipeline_execution":"PASS","status":"CONTINUATION","step":step,"images_seen":seen,"checkpoint":ref(lastpath),"recipe":ref(recipe)});return
   assert consumed==len(ds) and in_update==0
 assert step==total and seen==rec["epochs"]*len(ds),(step,total,seen,len(ds))
 final=checkpoint(rec["epochs"],0,True);net.eval()
 with torch.no_grad(),torch.autocast("cuda",dtype=torch.bfloat16):expect=net(x).float().cpu()
 ck=torch.load(final,map_location="cpu",weights_only=False);net.load_state_dict(ck["model_state_dict"],strict=True)
 with torch.no_grad(),torch.autocast("cuda",dtype=torch.bfloat16):actual=net(x).float().cpu()
 assert torch.equal(expect,actual)
 assert torch.equal(net.train_mean[ROT],torch.zeros(12,device=dev)) and torch.equal(net.train_std[ROT],torch.ones(12,device=dev))
 assert (next(net.model.dino_model.parameters())-b0).abs().max()>0 and (net.model.regressor[1].weight-h0).abs().max()>0
 write(out/"result.json",{"pipeline_execution":"PASS","status":"FIXED_FINAL","step":step,"images_seen":seen,"checkpoint":ref(final),"recipe":ref(recipe),"loss_first50":float(np.mean(losses[:50])),"loss_last50":float(np.mean(losses[-50:])),"strict_reload_equal":True,"backbone_and_head_updated":True,"peak_allocated_MiB":torch.cuda.max_memory_allocated()/2**20,"wall_seconds":time.monotonic()-begin})
def errors(pred,gt):
 p=pred.reshape(-1,2,9);g=gt.reshape(-1,2,9);xyz=np.linalg.norm(p[:,:,:3]-g[:,:,:3],axis=-1)
 def rot(x):
  a=x[...,3:6];b=x[...,6:9];na=np.linalg.norm(a,axis=-1,keepdims=True);u=a/np.maximum(na,1e-12);v=b-(u*b).sum(-1,keepdims=True)*u;nv=np.linalg.norm(v,axis=-1,keepdims=True);v=v/np.maximum(nv,1e-12)
  return np.stack([u,v,np.cross(u,v)],-1),(na[...,0]<1e-6)|(nv[...,0]<1e-6)|(~np.isfinite(x).all(-1))
 rp,bad=rot(p);rg,_=rot(g);trace=np.sum(rp*rg,axis=(-1,-2));ang=np.degrees(np.arccos(np.clip((trace-1)/2,-1,1)));xyz[bad]=np.inf;ang[bad]=np.inf
 return xyz,ang,bad
def stats(xyz,ang,bad,pred,gt):
 result={}
 for i,arm in enumerate(["left","right"]):
  valid=np.isfinite(xyz[:,i])&np.isfinite(ang[:,i]);success=valid&(xyz[:,i]<=.02)&(ang[:,i]<=10)
  v={"frames":len(xyz),"invalid":int((~valid).sum()),"joint_pass_count":int(success.sum()),"joint_pass_rate":float(success.mean()),"xyz_axis_mae_mm":(abs(pred.reshape(-1,2,9)[:,i,:3]-gt.reshape(-1,2,9)[:,i,:3]).mean(0)*1000).tolist()}
  for name,arr,scale in [("xyz_mm",xyz[:,i],1000),("rotation_deg",ang[:,i],1)]:
   for label,q in [("p50",.5),("p95",.95),("max",1)]:
    value=float(np.quantile(arr,q))*scale;v[name+"_"+label]=value if np.isfinite(value) else None
  v["qualified"]=bool(success.mean()>=.9 and valid.all() and np.quantile(xyz[:,i],.95)<=.03 and np.quantile(ang[:,i],.95)<=15);result[arm]=v
 return result
def evaluate(spec,data,recipe,checkpoint_path,out):
 s=json.loads(Path(spec).read_text());d=json.loads(Path(data).read_text());rec=json.loads(Path(recipe).read_text());out=Path(out);out.mkdir(exist_ok=False);dev=gpu();seed(s["seed"])
 net,init=model(s,d);ck=torch.load(checkpoint_path,map_location="cpu",weights_only=False);assert ck["step"]==rec["steps"] and ck["recipe"]==rec
 net.load_state_dict(ck["model_state_dict"],strict=True);net.to(dev).eval();del ck;rows=[];summary={}
 for split in ["train_diagnostic","val","test"]:
  ds=Frames(d,"train" if split=="train_diagnostic" else split,train_diag=split=="train_diagnostic");pred=np.empty((len(ds),18),np.float32);target=np.empty_like(pred)
  dl=DataLoader(ds,batch_size=rec["microbatch"],shuffle=False,num_workers=rec["workers"],pin_memory=True)
  with torch.no_grad():
   for rgb,y,ix in dl:
    with torch.autocast("cuda",dtype=torch.bfloat16):v=net(image_tensor(rgb,dev))
    pred[ix.numpy()]=v.float().cpu().numpy();target[ix.numpy()]=y.numpy()
  xyz,ang,bad=errors(pred,target);start=0;tasks={}
  for i,r in enumerate(ds.rows):
   end=int(ds.ends[i]);sl=slice(start,end);mp=out/(split+"_%04d.npz"%r["episode_index"])
   meta=ds.meta[i];dt=np.diff(meta["times"]);speed=np.zeros((len(dt)+1,2));rot_speed=speed.copy()
   if len(dt):
    pp=target[sl].reshape(-1,2,9);distance=np.linalg.norm(np.diff(pp[:,:,:3],axis=0),axis=-1);_,ra,_=errors(target[sl][1:],target[sl][:-1])
    speed[1:]=distance/np.maximum(dt[:,None],1e-9);rot_speed[1:]=ra/np.maximum(dt[:,None],1e-9)
   moving=(speed>.01)|(rot_speed>5)
   np.savez(mp,pred=pred[sl],target=target[sl],xyz_m=xyz[sl],rotation_deg=ang[sl],invalid=bad[sl],moving=moving,**{k:meta[k] for k in ["times","grid_index","source_index","intrinsic","world_from_camera"] if k in meta})
   rows.append({"task":r["task"],"episode_index":r["episode_index"],"split":split,"frames":end-start,"result":ref(mp),"cache":r["cache"],"cache_meta":r["cache_meta"],"metrics":stats(xyz[sl],ang[sl],bad[sl],pred[sl],target[sl])})
   tasks.setdefault(r["task"],[]).extend(range(start,end));start=end
  summary[split]={t:stats(xyz[ii],ang[ii],bad[ii],pred[ii],target[ii]) for t,ii in tasks.items()}
  print(json.dumps({"evaluated":split,"frames":len(ds)}),flush=True)
 write(out/"result.json",{"pipeline_execution":"PASS","spec":ref(spec),"data":ref(data),"recipe":ref(recipe),"checkpoint":ref(checkpoint_path),"rows":rows,"tasks":summary,"reader_validity":"TASK_LIMITED" if not all(v[a]["qualified"] for v in summary["test"].values() for a in ["left","right"]) else "QUALIFIED_KNOWN_SCENE_GT","thresholds":s["qualification"],"generated_domain":"NOT_TESTED","source_independence":"layout/episode-disjoint; shared demonstration families disclosed","complete_denominators":True})
def main():
 p=argparse.ArgumentParser();p.add_argument("stage",choices=["probe","train","evaluate"]);p.add_argument("--spec",required=True);p.add_argument("--data",required=True);p.add_argument("--output",required=True);p.add_argument("--batch",type=int,default=64);p.add_argument("--recipe");p.add_argument("--resume");p.add_argument("--checkpoint");a=p.parse_args()
 if a.stage=="probe":probe(a.spec,a.data,a.output,a.batch)
 elif a.stage=="train":train(a.spec,a.data,a.recipe,a.output,a.resume)
 else:evaluate(a.spec,a.data,a.recipe,a.checkpoint,a.output)
if __name__=="__main__":main()
