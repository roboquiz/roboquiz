"""Clean2400 LeRobot v3 adapter; reuse the frozen v4 trainer and loss."""
import collections,hashlib,json,math,subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pyarrow.parquet as pq
from acwm_eval.anypos_v2.data import ref,checked,XYZ,ROT,encode
from acwm_eval.anypos_v2.record import write,sha

def source_mapping(root,r):
 p=root/r["source_mapping"]; chain=[]
 for _ in range(4):
  a=json.loads(p.read_text());chain.append(ref(p))
  if "inherited_source_mapping" not in a:return a,chain
  v=a["inherited_source_mapping"];p=Path(v["path"] if isinstance(v,dict) else v)
  if not p.is_absolute():p=root/p
 raise RuntimeError("source mapping chain depth")

def audit(spec,out):
 import h5py
 s=json.loads(Path(spec).read_text());root=Path(s["data_root"]);out=Path(out);out.mkdir(exist_ok=False)
 src=[json.loads(x) for x in (root/"SAMPLE_MAPPING.jsonl").read_text().splitlines()]
 assert len(src)==2400 and len({r["task"] for r in src})==24
 byid={r["episode_index"]:r for r in src};assert len(byid)==2400
 assert subprocess.check_output(["git","-C",s["upstream"],"rev-parse","HEAD"],text=True).strip()==s["upstream_commit"]
 assert not subprocess.check_output(["git","-C",s["upstream"],"status","--porcelain"],text=True).strip()
 evalpath=Path(s["evaluation_identity_manifest"])
 evaluation=json.loads(evalpath.read_text())["members"]
 eval_ids={r["source_episode_id"] for r in evaluation};eval_paths={str(Path(r["source_hdf5"]).resolve()) for r in evaluation}
 heldout_ids={r["episode_index"] for r in src if r["source_episode_id"] in eval_ids or str(Path(r["hdf"]).resolve()) in eval_paths}
 vk="videos/observation.images.cam_high"
 cols=["episode_index","length","data/chunk_index","data/file_index",*[vk+"/"+k for k in ["chunk_index","file_index","from_timestamp","to_timestamp"]]]
 metas={}
 for p in sorted((root/"meta/episodes").glob("*/*.parquet")):
  for m in pq.read_table(p,columns=cols).to_pylist():metas[m["episode_index"]]=m
 assert set(metas)==set(byid)
 groups=collections.defaultdict(list)
 for i,m in metas.items():groups[(m["data/chunk_index"],m["data/file_index"])].append(i)
 columns=["episode_index","frame_index","observation.state","observation.ee16","source.sim_time_seconds","source.observation_frame_index","source.rgb_frame_index","source.terminal_padding","source.diagnostic_only"]
 rows=[]
 for (ci,fi),ids in sorted(groups.items()):
  pp=root/("data/chunk-%03d/file-%03d.parquet"%(ci,fi))
  a=pq.read_table(pp,columns=columns).to_pydict();eps=np.asarray(a["episode_index"])
  for i in sorted(ids):
   r=byid[i];m=metas[i];ii=np.flatnonzero(eps==i);n=len(ii)
   assert n==m["length"]==r["frames"],(i,n,m["length"])
   take=lambda k:np.asarray(a[k])[ii]
   state=take("observation.state").astype("float32");ee=take("observation.ee16").astype("float32")
   target=state[:,list(range(9))+list(range(10,19))]
   verify=np.concatenate([encode(ee[:,:7]),encode(ee[:,8:15])],1)
   diff=float(np.max(abs(target-verify)));assert diff<2e-6,(i,"EE16/EE20 semantics",diff)
   t=take("source.sim_time_seconds").astype("float64");frame=take("frame_index").astype("int64")
   assert np.array_equal(frame,np.arange(n)) and np.allclose(np.diff(t),.04,atol=1e-8)
   mm,chain=source_mapping(root,r)
   expected_rgb=np.asarray(mm["rgb_source_frame_indices"],dtype=np.int64)
   assert len(expected_rgb)==n and np.array_equal(take("source.rgb_frame_index"),expected_rgb),(i,"RGB source mapping mismatch")
   valid=np.isfinite(target).all(1)&~take("source.terminal_padding").astype(bool)&~take("source.diagnostic_only").astype(bool)
   chosen=np.arange(0,n,s["stride"]);chosen=chosen[valid[chosen]];assert len(chosen)>0
   mm,chain=source_mapping(root,r)
   layout=None;scene=None;family=None;hdf=Path(r["hdf"])
   if hdf.exists():
    with h5py.File(hdf) as f:
     if "metadata/json" in f:
      z=f["metadata/json"][()];z=z.decode() if isinstance(z,bytes) else z;md=json.loads(z)
      layout=md.get("layout_sha256");scene=md.get("scene_instance_id");family=md.get("source_demo_family_id")
   lp=out/("episode_%04d.npz"%i)
   np.savez(lp,target=target[chosen],times=t[chosen],source_index=take("source.rgb_frame_index")[chosen],grid_index=chosen)
   vp=root/("videos/observation.images.cam_high/chunk-%03d/file-%03d.mp4"%(m[vk+"/chunk_index"],m[vk+"/file_index"]))
   assert vp.is_file();start=float(m[vk+"/from_timestamp"])*25
   assert abs(start-round(start))<1e-5
   rows.append(dict(episode_index=i,task=r["task"],episode_id=r["source_episode_id"],layout_hash=layout,scene_instance=scene,demo_family=family,source_hdf5=str(hdf),source_entry_id=r["source_entry_id"],labels=ref(lp),video={"path":str(vp),"source_mapping_chain":chain,"bytes":vp.stat().st_size},video_start_frame=round(start),total_rows=n,sampled_frames=len(chosen),EE16_EE20_max_abs_difference=diff,label_definition="same exported observation frame measured SDK EE world XYZ+column-major raw rot6D; never action[t+1]",mapping_image_alignment=mm.get("image_alignment"),geometry_available=False))
  print(json.dumps({"audited_episodes":len(rows)}),flush=True)
 def digest(v):return hashlib.sha256((s["split_salt"]+str(v)).encode()).hexdigest()
 tasks={}
 for task in sorted({r["task"] for r in rows}):
  rr=[r for r in rows if r["task"]==task];assert len(rr)==100
  par=list(range(len(rr)));seen={}
  def find(i):
   while par[i]!=i:par[i]=par[par[i]];i=par[i]
   return i
  for i,r in enumerate(rr):
   for k,v in [("layout",r["layout_hash"]),("episode",r["episode_id"]),("physical",str(Path(r["source_hdf5"]).resolve()))]:
    if not v:continue
    if (k,v) in seen:par[find(i)]=find(seen[(k,v)])
    else:seen[(k,v)]=i
  gg=collections.defaultdict(list)
  for i,r in enumerate(rr):gg[find(i)].append(r)
  groups=sorted(gg.values(),key=lambda g:digest(sorted(x["episode_id"] for x in g)))
  assert len(groups)>=2,(task,"fewer than two independent layout/episode groups")
  assign={"test":[],"val":[],"train":[]}
  # Conservatively keep any external evaluation identity collision out of training.
  retained=[]
  for group in groups:
   if any(r["episode_index"] in heldout_ids for r in group):assign["test"].extend(group)
   else:retained.append(group)
  groups=retained
  if len(gg)==2:
   if not assign["test"]:assign["test"].extend(groups.pop(0))
   assign["train"]=[r for g in groups for r in g]
   assert assign["train"] and assign["test"],(task,"no independent train/test groups")
  else:
   for split in ["test","val"]:
    while groups and len(assign[split])<10 and len(groups)>(2 if split=="test" else 1):assign[split].extend(groups.pop(0))
    if not assign[split]:assign[split].extend(groups.pop(0))
   assign["train"]=[r for g in groups for r in g]
  for split,items in assign.items():
   assert items or (split=="val" and len(gg)==2)
   for r in items:r["split"]=split
  for a,b in [("train","test"),("train","val"),("val","test")]:
   for k in ["episode_id","layout_hash","source_hdf5"]:
    assert not ({r[k] for r in assign[a] if r[k]} & {r[k] for r in assign[b] if r[k]})
  tasks[task]={"episodes":{k:len(v) for k,v in assign.items()},"frames":{k:sum(r["sampled_frames"] for r in v) for k,v in assign.items()},"source_demo_independence":"whole episode/available layout and physical source disjoint; procedural families may overlap"}
 assert all(r["split"]!="train" for r in rows if r["episode_index"] in heldout_ids)
 rows.sort(key=lambda r:r["episode_index"])
 y=np.concatenate([np.load(r["labels"]["path"])["target"] for r in rows if r["split"]=="train"])
 mean=np.zeros(18,np.float32);std=np.ones(18,np.float32);mean[XYZ]=y[:,XYZ].mean(0);std[XYZ]=np.maximum(y[:,XYZ].std(0),1e-4)
 parent=json.loads(Path(s["parent_cache_manifest"]).read_text())
 result=dict(pipeline_execution="PASS",spec=ref(spec),rows=rows,tasks=tasks,training_mean=mean.tolist(),training_std=std.tolist(),dino_assets=parent["dino_assets"],sampled_frames={k:sum(r["sampled_frames"] for r in rows if r["split"]==k) for k in ["train","val","test"]},sources={n:ref(root/n) for n in ["COMPLETE.json","SAMPLE_MAPPING.jsonl","meta/info.json","POLICY_CONSUMPTION.json"]},RGB_reader_inputs_only=True,evaluation_identity_audit={"source":ref(evalpath),"conservative_holdout_episode_indices":sorted(heldout_ids),"train_source_identity_overlap":0,"evaluation_RGB_and_pose_not_loaded":True},geometry_scope="No invented calibration; pose evaluation uses source EE labels. Projection diagnostics deferred when calibration unavailable.")
 write(out/"result.json",result);return result

def cache(spec,auditpath,out):
 import av,cv2
 cv2.setNumThreads(1);s=json.loads(Path(spec).read_text());a=json.loads(Path(auditpath).read_text());assert a["spec"]==ref(spec)
 out=Path(out);out.mkdir(exist_ok=False);groups=collections.defaultdict(list)
 for r in a["rows"]:groups[r["video"]["path"]].append(r)
 def one(item):
  path,rows=item;objects=[];wanted={}
  for r in rows:
   z=np.load(checked(r["labels"]));meta={k:z[k] for k in z.files};dest=out/("episode_%04d.jpgpack"%r["episode_index"])
   obj={"row":r,"meta":meta,"dest":dest,"handle":dest.open("xb"),"hash":hashlib.sha256(),"offset":[],"pos":0,"pts":[]}
   objects.append(obj)
   for j,ix in enumerate(meta["grid_index"]):
    global_index=r["video_start_frame"]+int(ix);assert global_index not in wanted
    wanted[global_index]=(obj,j,int(ix))
  try:
   with av.open(path) as c:
    st=c.streams.video[0];st.thread_count=1;assert abs(float(st.average_rate)-25)<1e-6
    end=max(wanted)
    for i,f in enumerate(c.decode(st)):
     if i in wanted:
      obj,j,ix=wanted[i];r=obj["row"];assert j==len(obj["offset"])
      # Index is the explicit LeRobot interval, not a guessed FPS alignment.
      physical_pts=float(f.pts*f.time_base);assert abs(physical_pts-i*.04)<1e-5,(path,i,physical_pts)
      im=cv2.resize(f.to_ndarray(format="bgr24"),tuple(s["rgb_size"]),interpolation=cv2.INTER_AREA)
      ok,buf=cv2.imencode(".jpg",im,[cv2.IMWRITE_JPEG_QUALITY,95]);assert ok;raw=buf.tobytes()
      obj["handle"].write(raw);obj["hash"].update(raw);obj["offset"].append([obj["pos"],len(raw)]);obj["pos"]+=len(raw);obj["pts"].append(physical_pts)
     if i>=end:break
  finally:
   for o in objects:o["handle"].close()
  result=[]
  for o in objects:
   r=o["row"];assert len(o["offset"])==r["sampled_frames"],(r["episode_index"],"missing cache frames")
   p=out/("episode_%04d.npz"%r["episode_index"]);np.savez(p,**o["meta"],offset=np.asarray(o["offset"],np.int64),carrier_pts=np.asarray(o["pts"]))
   result.append({**r,"cache":{"path":str(o["dest"]),"sha256":o["hash"].hexdigest()},"cache_meta":ref(p),"cache_bytes":o["pos"]})
  return result
 got=[]
 with ThreadPoolExecutor(max_workers=s["cpu_threads"]) as pool:
  for result in pool.map(one,sorted(groups.items())):
   got.extend(result);print(json.dumps({"cached_episodes":len(got),"cache_bytes":sum(r["cache_bytes"] for r in got)}),flush=True)
 assert len(got)==2400
 got.sort(key=lambda r:r["episode_index"]);total=sum(r["cache_bytes"] for r in got);assert total<s["limits"]["cache_bytes"]
 result={**a,"audit":ref(auditpath),"rows":got,"probe_only":False,"total_cache_bytes":total}
 write(out/"result.json",result);return result
