"""Input availability only, never image/output-quality filtering."""
import numpy as np

def valid_forecasts(command_valid):
 v=np.asarray(command_valid,bool);assert v.ndim==1
 edges=np.diff(np.r_[False,v,False].astype(int));beg=np.where(edges==1)[0];end=np.where(edges==-1)[0];starts=[];runs=[];available=np.zeros(len(v)+1,bool);available[0]=True
 for b,e in zip(beg,end):
  if e-b<32:continue
  ss=list(range(int(b),int(e)-31,32))
  if ss[-1]+32<e:ss.append(int(e)-32)
  starts.extend(ss);runs.append({'begin_command':int(b),'end_command_exclusive':int(e),'starts':ss})
  available[b+1:e+1]=True
 assert all(v[s:s+32].all() for s in starts)
 return starts,available,runs
