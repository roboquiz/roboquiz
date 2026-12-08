"""V4 frame/state adapter and episode/layout-disjoint split. Oracle never enters model."""
import argparse,collections,hashlib,json,os,subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import h5py,numpy as np,pyarrow.parquet as pq
from scipy.spatial.transform import Rotation
from .record import write,sha
XYZ=[0,1,2,9,10,11];ROT=[i for i in range(18) if i not in XYZ]
def ref(p):return {"path":str(p),"sha256":sha(p)}
def checked(r):
 p=Path(r["path"]);assert sha(p)==r["sha256"],p
 return p
def encode(q):
 r=Rotation.from_quat(q[:,[4,5,6,3]]).as_matrix()
 return np.concatenate([q[:,:3],r[:,:,:2].transpose(0,2,1).reshape(-1,6)],1).astype("float32")
def audit(spec,out):
 s=json.loads(Path(spec).read_text());out=Path(out);out.mkdir(exist_ok=False)
 root=Path(s["data_root"]);assert subprocess.check_output(["git","-C",s["upstream"],"rev-parse","HEAD"],text=True).strip()==s["upstream_commit"]
 assert not subprocess.check_output(["git","-C",s["upstream"],"status","--porcelain"],text=True).strip()
 src=[json.loads(x) for x in (root/"provenance/episodes.jsonl").read_text().splitlines()]
 assert len(src)==2500 and len(set(r["source_task"] for r in src))==25
 artifacts={r["path"]:r["sha256"] for r in map(json.loads,(root/"provenance/artifact_sha256.jsonl").read_text().splitlines())}
 metas={}
 for p in sorted((root/"meta/episodes").glob("*/*.parquet")):
  for r in pq.read_table(p).to_pylist():metas[r["episode_index"]]=r
 def one(r):
  pp=root/r["output"];assert sha(pp)==r["output_sha256"]
  a=pq.read_table(pp).to_pydict();ix=np.array(a["source_index"]);n=len(ix)
  assert n==r["frames"] and np.all(np.asarray(a["episode_index"])==r["episode_index"])
  with h5py.File(r["source_hdf5"]) as f:
   m=json.loads(f["metadata/json"][()].decode());identity_alias=m["episode_id"]!=r["source_episode_id"]
   t=f["timeline/sim_time_seconds"][:][ix]
   assert np.all(np.diff(t)>=0) and np.array_equal(t,np.asarray(a["source.sim_time"]))
   q=[f["state/"+arm+"_arm_real_ee_pose_world"][:][ix] for arm in ["left","right"]]
   y=np.concatenate([encode(q0) for q0 in q],1)
   state=np.asarray(a["observation.state"])[:,list(range(9))+list(range(10,19))]
   # v4 may store controller frame. Never substitute commanded action; actual captured link is authoritative.
   diff=float(np.max(abs(y-state)));assert diff<2e-6,(r["episode_index"],"actual EE versus v4 state",diff)
   state_hash=hashlib.sha256(state.tobytes()).hexdigest()
   chosen=np.arange(0,n,s["stride"]);valid=np.isfinite(y).all(1)&(~np.asarray(a["source.terminal_padding"],bool))
   chosen=chosen[valid[chosen]];assert len(chosen)>0
   intr=f["vision/cam_head/intrinsic_matrix"][:];shape=f["vision/cam_head/shape"][:]
   intr[0]*=s["rgb_size"][0]/shape[1];intr[1]*=s["rgb_size"][1]/shape[0]
   extr=f["vision/cam_head/extrinsic_matrix_opencv"][:][ix[chosen]]
   labels=out/("episode_%04d.npz"%r["episode_index"])
   np.savez(labels,target=y[chosen],times=t[chosen],source_index=ix[chosen],grid_index=chosen,intrinsic=intr,world_from_camera=extr)
   assert f["vision/cam_head/jpeg"].shape[0]>int(ix.max())
  meta=metas[r["episode_index"]];key="videos/observation.images.cam_head"
  vp="videos/observation.images.cam_head/chunk-%03d/file-%03d.mp4"%(meta[key+"/chunk_index"],meta[key+"/file_index"])
  assert abs(meta[key+"/from_timestamp"])<1e-9
  assert vp in artifacts
  return {**r,"task":r["source_task"],"episode_id":m["episode_id"],"layout_hash":m.get("layout_sha256"),"scene_instance":m.get("scene_instance_id"),"demo_family":m.get("source_demo_family_id"),"parent_episode":m.get("source_episode_id"),"labels":ref(labels),"video":{"path":str(root/vp),"sha256":artifacts[vp]},"sampled_frames":len(chosen),"total_rows":n,"padding_rows":int(np.asarray(a["source.terminal_padding"],bool).sum()),"invalid_pose_rows":int((~np.isfinite(y).all(1)).sum()),"v4_state_actual_link_max_difference":diff,"v4_state_sha256":state_hash,"identity_alias":identity_alias,"dataset_episode_id":r["source_episode_id"],"metadata_sha256":hashlib.sha256(json.dumps(m,sort_keys=True).encode()).hexdigest(),"label_definition":"same-source-index actual real EE world pose; rotation columns raw"}
 with ThreadPoolExecutor(max_workers=s["cpu_threads"]) as pool:
  rows=[]
  for r in pool.map(one,src):
   rows.append(r)
   if len(rows)%100==0:print(json.dumps({"audited":len(rows)}),flush=True)
 def key(x):return hashlib.sha256((s["split_salt"]+str(x)).encode()).hexdigest()
 tasks={}
 for task in sorted({r["task"] for r in rows}):
  rr=[r for r in rows if r["task"]==task];parent=list(range(len(rr)))
  def find(i):
   while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
   return i
  seen={}
  for i,r in enumerate(rr):
   for v in [("layout",r["layout_hash"]),("episode",r["episode_id"]),("path",str(Path(r["source_hdf5"]).resolve()))]:
    if v[1]:
     if v in seen:parent[find(i)]=find(seen[v])
     else:seen[v]=i
  groups=collections.defaultdict(list)
  for i,r in enumerate(rr):groups[find(i)].append(r)
  gg=sorted(groups.values(),key=lambda g:key(sorted(r["episode_id"] for r in g)))
  assert len(gg)>=3,(task,"insufficient distinct layout/episode groups")
  assign={"test":[],"val":[],"train":[]}
  # Stable hash greedy whole-group holdout, leave at least one group for every remaining split.
  for split in ["test","val"]:
   while gg and (len(assign[split])<10) and len(gg)> (2 if split=="test" else 1):
    assign[split].extend(gg.pop(0))
   if not assign[split]:assign[split].extend(gg.pop(0))
  assign["train"]=[r for g in gg for r in g]
  for split,items in assign.items():
   assert items
   for r in items:r["split"]=split
  for a,b in [("train","val"),("train","test"),("val","test")]:
   for field in ["layout_hash","episode_id"]:
    assert not ({r[field] for r in assign[a] if r[field]}&{r[field] for r in assign[b] if r[field]})
  fam={a:{r["demo_family"] for r in v if r["demo_family"]} for a,v in assign.items()}
  tasks[task]={"episodes":{a:len(v) for a,v in assign.items()},"frames":{a:sum(r["sampled_frames"] for r in v) for a,v in assign.items()},"layout_groups":len(groups),"train_test_demo_family_overlap":len(fam["train"]&fam["test"]),"source_independence":"episode/layout-disjoint; demo family overlap explicitly allowed"}
 train=np.concatenate([np.load(r["labels"]["path"])["target"] for r in rows if r["split"]=="train"])
 mean=np.zeros(18,np.float32);std=np.ones(18,np.float32);mean[XYZ]=train[:,XYZ].mean(0);std[XYZ]=np.maximum(train[:,XYZ].std(0),1e-4)
 weights=[p for p in Path(s["dino"]).iterdir() if p.is_file() and p.suffix in [".json",".safetensors",".bin"]]
 assets={str(p):sha(p) for p in weights};assert any(p.suffix in [".bin",".safetensors"] for p in weights)
 write(out/"result.json",{"pipeline_execution":"PASS","spec":ref(spec),"rows":rows,"tasks":tasks,"training_mean":mean.tolist(),"training_std":std.tolist(),"sampled_frames":{k:sum(r["sampled_frames"] for r in rows if r["split"]==k) for k in ["train","val","test"]},"dino_assets":assets,"sources":{x:ref(root/x) for x in ["meta/info.json","population.json","provenance/episodes.jsonl","provenance/artifact_sha256.jsonl"]},"RGB_reader_inputs_only":True,"old_test_consumption":"Prior indomain readouts not used to select this split; clean v4 trajectories; same demo families remain correlated."})
 print(json.dumps({"pipeline_execution":"PASS","tasks":tasks,"output":str(out)}),flush=True)
def cache(spec,auditpath,out,limit=None):
 import av,cv2
 cv2.setNumThreads(1);s=json.loads(Path(spec).read_text());a=json.loads(Path(auditpath).read_text());assert a["spec"]==ref(spec)
 out=Path(out);out.mkdir(exist_ok=False)
 rows=a["rows"] if limit is None else [r for r in a["rows"] if r["split"]=="train"][:limit]
 def one(r):
  v=checked(r["video"]);lab=checked(r["labels"]);z=np.load(lab);idx=z["grid_index"];wanted=set(idx.tolist());offset=[];h=hashlib.sha256();count=0;alias_rgb=[]
  dest=out/("episode_%04d.jpgpack"%r["episode_index"]);pos=0
  with av.open(str(v)) as c,dest.open("xb") as f:
   stream=c.streams.video[0];stream.thread_count=1
   for i,frame in enumerate(c.decode(stream)):
    count+=1
    if i not in wanted:continue
    im=frame.to_ndarray(format="bgr24");im=cv2.resize(im,tuple(s["rgb_size"]),interpolation=cv2.INTER_AREA)
    if r.get("identity_alias") and i in {int(idx[0]),int(idx[len(idx)//2]),int(idx[-1])}:
     k=int(np.searchsorted(idx,i))
     with h5py.File(r["source_hdf5"]) as rawf:
      raw=rawf["vision/cam_head/jpeg"][int(z["source_index"][k])]
     source=cv2.imdecode(np.asarray(raw,dtype=np.uint8),cv2.IMREAD_COLOR)
     source=cv2.resize(source,tuple(s["rgb_size"]),interpolation=cv2.INTER_AREA)
     mae=float(np.abs(source.astype(float)-im.astype(float)).mean())
     alias_rgb.append({"grid_index":i,"source_index":int(z["source_index"][k]),"mean_absolute_rgb_255":mae,"raw_jpeg_sha256":hashlib.sha256(np.asarray(raw).tobytes()).hexdigest()})
     assert mae<8,(r["episode_index"],"identity alias RGB binding mismatch",mae)
    ok,b=cv2.imencode(".jpg",im,[cv2.IMWRITE_JPEG_QUALITY,95]);assert ok
    raw=b.tobytes();f.write(raw);h.update(raw);offset.append([pos,len(raw)]);pos+=len(raw)
  assert count==r["total_rows"],(r["episode_id"],count,r["total_rows"])
  assert len(offset)==len(idx)
  meta=out/("episode_%04d.npz"%r["episode_index"])
  np.savez(meta,**{k:z[k] for k in z.files},offset=np.asarray(offset,np.int64))
  return {**r,"cache":{"path":str(dest),"sha256":h.hexdigest()},"cache_meta":ref(meta),"cache_bytes":pos,"alias_rgb_binding":alias_rgb}
 with ThreadPoolExecutor(max_workers=s["cpu_threads"]) as pool:
  got=[]
  for r in pool.map(one,rows):
   got.append(r)
   if len(got)%25==0:print(json.dumps({"cached":len(got),"bytes":sum(x["cache_bytes"] for x in got)}),flush=True)
 total=sum(r["cache_bytes"] for r in got);assert total<=s["limits"]["cache_bytes"]
 write(out/"result.json",{"pipeline_execution":"PASS","spec":ref(spec),"audit":ref(auditpath),"rows":got,"training_mean":a["training_mean"],"training_std":a["training_std"],"dino_assets":a["dino_assets"],"total_cache_bytes":total,"probe_only":limit is not None,"sampled_frames":{k:sum(r["sampled_frames"] for r in got if r["split"]==k) for k in ["train","val","test"]}})
def main():
 p=argparse.ArgumentParser();p.add_argument("stage",choices=["audit","cache"]);p.add_argument("--spec",required=True);p.add_argument("--output",required=True);p.add_argument("--audit");p.add_argument("--limit",type=int);a=p.parse_args()
 if a.stage=="audit":audit(a.spec,a.output)
 else:cache(a.spec,a.audit,a.output,a.limit)
if __name__=="__main__":main()
