"""Pose comparison in meters/degrees; readers remain separate from score logic."""
import numpy as np
def rotations(v):
 v=np.asarray(v,dtype=np.float64);a=v[...,:3];b=v[...,3:]
 na=np.linalg.norm(a,axis=-1,keepdims=True)
 x=a/np.maximum(na,1e-12);b=b-(x*b).sum(-1,keepdims=True)*x
 nb=np.linalg.norm(b,axis=-1,keepdims=True);y=b/np.maximum(nb,1e-12)
 valid=(na[...,0]>1e-8)&(nb[...,0]>1e-8)&np.isfinite(v).all(-1)
 return np.stack([x,y,np.cross(x,y)],-1),valid
def differences(a,b):
 a=np.asarray(a,np.float64).reshape(-1,2,9);b=np.asarray(b,np.float64).reshape(-1,2,9)
 assert a.shape==b.shape
 ra,va=rotations(a[...,3:]);rb,vb=rotations(b[...,3:])
 valid=va&vb&np.isfinite(a).all(-1)&np.isfinite(b).all(-1)
 d=np.linalg.norm(a[...,:3]-b[...,:3],axis=-1)
 rel=np.swapaxes(ra,-2,-1)@rb
 angles=np.degrees(np.arccos(np.clip((np.trace(rel,axis1=-2,axis2=-1)-1)/2,-1,1)))
 result={"N_frames":len(a),"N_arm_frames":valid.size,"valid_arm_frames":int(valid.sum()),"invalid_arm_frames":int((~valid).sum()),"arms":{}}
 for j,arm in enumerate(["left","right"]):
  good=valid[:,j];pos=d[good,j];ang=angles[good,j]
  result["arms"][arm]={"N_frames":len(a),"valid_frames":int(good.sum()),"position_MAE_mm":float(pos.mean()*1000) if len(pos) else None,"position_RMSE_mm":float(np.sqrt((pos**2).mean())*1000) if len(pos) else None,"position_P95_mm":float(np.quantile(pos,.95)*1000) if len(pos) else None,"rotation_MAE_deg":float(ang.mean()) if len(ang) else None,"rotation_P95_deg":float(np.quantile(ang,.95)) if len(ang) else None}
 # Fixed diagnostic cost: mean over arms of position/.1m + angle/pi.
 # Path normalized by the larger sequence length. Same-time errors remain primary.
 if valid.all():
  rr=ra[:,None].swapaxes(-2,-1)@rb[None,:]
  theta=np.arccos(np.clip((np.trace(rr,axis1=-2,axis2=-1)-1)/2,-1,1))
  pos=np.linalg.norm(a[:,None,:,:3]-b[None,:,:,:3],axis=-1)
  cost=(pos/.1+theta/np.pi).mean(-1);dp=np.full((len(a)+1,len(b)+1),np.inf);dp[0,0]=0
  for i in range(len(a)):
   for j in range(len(b)):dp[i+1,j+1]=cost[i,j]+min(dp[i,j],dp[i,j+1],dp[i+1,j])
  result["pose_NDTW_diagnostic"]=float(dp[-1,-1]/max(len(a),len(b)))
 else:result["pose_NDTW_diagnostic"]=None
 return result,d,angles,valid
