import hashlib,json
from pathlib import Path
import numpy as np
def sha(p):
 h=hashlib.sha256()
 with open(p,"rb") as f:
  for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open("x") as f:json.dump(x,f,indent=2,ensure_ascii=False,allow_nan=False);f.write("\n")
def rgb(row):
 assert sha(row["source_array"])==row["file_sha256"]
 a=np.load(row["source_array"],allow_pickle=False)
 assert a.dtype==np.uint8 and a.ndim==4 and a.shape[-1]==3
 assert list(a.shape)==row["shape"]
 t=np.asarray(row["physical_time"],float)
 assert len(t)==len(a) and np.isfinite(t).all() and (np.diff(t)>0).all()
 return a,t
def selected(cfg,split,freeze=None):
 if split=="holdout":
  assert freeze and Path(freeze).is_file(),"holdout requires frozen rule artifact"
  f=read(freeze);assert f["config"]==cfg and f["holdout_opened"] is False
  for p,h in f["source_sha256"].items():assert sha(p)==h,"source changed after freeze"
  import subprocess
  subprocess.run(["git","ls-files","--error-unmatch",str(Path(freeze).resolve())],check=True,capture_output=True)
  subprocess.run(["git","diff","--exit-code","HEAD","--",str(Path(freeze).resolve())],check=True,capture_output=True)
 return [x for x in cfg["cohort"] if x["split"]==split]
