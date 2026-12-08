import json,hashlib
from pathlib import Path

def read(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def write(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def ref(p):return {'path':str(p),'sha256':sha(p)}
def checked(r):
 p=Path(r['path']);assert sha(p)==r['sha256'],p
 return p
def case_rows(c,ids=None):return [r for r in c['cases'] if ids is None or r['id'] in ids]
def starts(n):
 assert n>32
 out=list(range(0,n-32,32))
 if out[-1]+32<n-1:out.append(n-33)
 assert out[-1]+32==n-1
 return out
