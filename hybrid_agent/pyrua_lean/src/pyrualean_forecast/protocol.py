"""ACWM v1: physical actions, causal RGB/EE history, bound native-rate futures.

Model-specific codecs live on the server. Clients never name a checkpoint or
assume that every model returns the Lingbot nine-frame/stride-four layout.
"""
from io import BytesIO
from pathlib import Path
import hashlib,json,time,urllib.request
import numpy as np
from PIL import Image

CAMS=('cam_head','cam_left_wrist','cam_right_wrist')
SCHEMA='pyrualean.acwm.v1'
ACTION_CONTRACT='physical_EE20_absolute_column_major_rot6D_gripper01_25Hz'

def rows_at(t,count=7):
    return [max(0,t-i*5) for i in range(count-1,0,-1)]+[t]

def validate_ee(a):
    a=np.asarray(a)
    if a.dtype!=np.float32 or a.shape[-1:]!=(20,) or not np.isfinite(a).all():
        raise ValueError('finite float32 EE20 required')
    for o in (0,10):
        x,y=a[...,o+3:o+6],a[...,o+6:o+9]
        if any(np.any(v>5e-3) for v in (abs(np.linalg.norm(x,axis=-1)-1),abs(np.linalg.norm(y,axis=-1)-1),abs((x*y).sum(-1)))):
            raise ValueError('column-major rot6D must be orthonormal')
        if np.any((a[...,o+9]<-1e-5)|(a[...,o+9]>1+1e-5)):raise ValueError('physical gripper01 required')
    return a

def validate_input(p,cap):
    m=json.loads(str(p['metadata'].item()));k=cap['history_frames'];t=m['current_frame']
    if m['schema']!=SCHEMA or m['action_contract']!=ACTION_CONTRACT or m['model_id']!=cap['model_id']:
        raise ValueError('schema/model/action-contract mismatch')
    if not isinstance(t,int) or t<0 or type(m['window_index']) is not int or not 0<=m['window_index']<32 or m['seed']!=m['window_index'] or m['denoise_steps']!=25 or not m['instruction'].strip():raise ValueError('invalid time/instruction/seed/steps')
    if not np.array_equal(p['history_frame_indices'],rows_at(t,k)):raise ValueError('noncausal or wrong history indices')
    if validate_ee(p['history_state']).shape!=(k,20) or validate_ee(p['actions']).shape!=(32,20):raise ValueError('wrong EE shape')
    for field,shape,expected in [('action_valid',(32,),1),('action_mask',(32,20),1),('terminal_padding',(32,),0)]:
        if p[field].shape!=shape or not np.all(p[field]==expected):raise ValueError('invalid/masked/terminal commands refused')
    for c in CAMS:
        x=p[c]
        if x.dtype!=np.uint8 or x.ndim!=4 or x.shape[0]!=k or x.shape[-1]!=3 or min(x.shape[1:3])<1:raise ValueError('RGB history shape/dtype')
    return m

def capability(model_id,history_frames,output_offsets,audit):
    return dict(schema=SCHEMA,model_id=model_id,ready=True,action_contract=ACTION_CONTRACT,
        physical_fps=25,action_steps=32,history_frames=history_frames,history_stride=5,
        camera_order=list(CAMS),output_offsets=list(output_offsets),denoise_steps=25,
        initial_observed_frame_in_output=False,audit=audit)

class RealHistory:
    """Ring of actual SDK observations; missing real frames are never invented."""
    def __init__(self,env):
        self.env=env;self.frames={};self.original=env.step
        self.capture(env.get_obs(),int(env.get_status()['step']))
        def step(action):
            before=int(env.get_status()['step']);result=self.original(action)
            after=int(env.get_status()['step'])
            # SDK terminal auto-stop can return a cached observation: don't label it GT.
            if after==before+1:self.capture(result[0],after)
            return result
        self.wrapper=step;env.step=step

    def capture(self,obs,t):
        from .contracts import measured_ee20
        grips={a:float(np.asarray(obs['state'][a+'_ee_joint_state']).reshape(-1)[0]) for a in ('left','right')}
        state=validate_ee(measured_ee20(obs['state'],grips))
        self.frames[t]=(state.copy(),{c:np.array(obs['vision'][c]['color'],dtype=np.uint8,copy=True) for c in CAMS})
        for old in list(self.frames):
            if old<t-30:del self.frames[old]

    def at(self,t,count):
        indices=rows_at(t,count)
        if any(i not in self.frames for i in indices):raise ValueError('Missing real causal RGB/EE history; no repeated-current substitution')
        return {i:self.frames[i] for i in set(indices)}

class ACWMClient:
    def __init__(self,config):
        self.config=json.loads(Path(config).read_text()) if not isinstance(config,dict) else dict(config)
        self.url=self.config['url'].rstrip('/');self.token=Path(self.config['token_file']).read_text().strip()
        self.opener=urllib.request.build_opener(urllib.request.ProxyHandler({}));self.cap=None

    def health(self):
        req=urllib.request.Request(self.url+'/health',headers={'Authorization':'Bearer '+self.token})
        with self.opener.open(req,timeout=min(15,self.config.get('timeout_s',180))) as r:cap=json.load(r)
        if cap['schema']!=SCHEMA or cap['action_contract']!=ACTION_CONTRACT or cap['physical_fps']!=25 or cap['action_steps']!=32:
            raise ValueError('Unsupported ACWM capabilities')
        if cap['history_frames'] not in (1,7) or cap['history_stride']!=5 or cap['camera_order']!=list(CAMS):raise ValueError('Unsupported history/cameras')
        offsets=cap['output_offsets']
        if offsets not in (list(range(1,33)),list(range(4,33,4))):raise ValueError('Unsupported native future offsets')
        if cap['history_frames']==7 and offsets!=list(range(1,33)):raise ValueError('History model needs dense future frames for continuation')
        expected=self.config.get('expected_model_id')
        if expected and expected!=cap['model_id']:raise ValueError('Unexpected ACWM model identity')
        self.cap=cap;return cap

    def predict(self,snapshot,plan,history,out,*,reuse_from=None):
        plan.verify()
        if snapshot.fingerprint!=plan.snapshot_hash:raise ValueError('Stale snapshot/plan binding')
        cap=self.health();k=cap['history_frames'];out=Path(out);out.mkdir(parents=True,exist_ok=False)
        t=int(snapshot.status['step']);contexts=history.at(t,k)
        # Current history must be the actual snapshot, including all camera bytes.
        if any(not np.array_equal(contexts[t][1][c],snapshot.images[c]) for c in CAMS):raise ValueError('History/current image mismatch')
        def resized(c,x):return np.asarray(Image.fromarray(x).resize((320,256) if c==CAMS[0] else (160,128),Image.Resampling.BILINEAR))
        display={c:[resized(c,snapshot.images[c])] for c in CAMS};records=[];display_offsets=[0]
        covered=getattr(plan,'covered_controls',len(plan.ee20))
        if not any(off<=covered for off in cap['output_offsets']):
            raise ValueError('Supported deterministic prefix shorter than model native temporal resolution')
        if len(plan.ee20)%32 or not 1<=len(plan.ee20)//32<=32:raise ValueError('Expected full32-control windows')
        reused=[];computed=[];cache_open=reuse_from is not None
        reuse_from=Path(reuse_from) if reuse_from is not None else None
        if reuse_from is not None:
            prior=json.loads((reuse_from/'metadata.json').read_text())
            if prior['capabilities']['model_id']!=cap['model_id'] or prior['real_GT_reanchor_client_step']!=t:
                raise ValueError('Extension cache model/real anchor mismatch')
        for w in range(len(plan.ee20)//32):
            current=t+w*32;indices=rows_at(current,k);actions=np.asarray(plan.ee20[w*32:(w+1)*32],dtype=np.float32)
            meta=dict(schema=SCHEMA,action_contract=ACTION_CONTRACT,model_id=cap['model_id'],plan_id=plan.plan_id+f':window{w}',base_plan_id=plan.plan_id,
                snapshot_hash=snapshot.fingerprint,instruction=snapshot.instruction,window_index=w,current_frame=current,seed=w,denoise_steps=25,
                history_kind='real_GT' if w==0 else 'prior_predictions_and_planned_EE_proxy',model_condition_semantics='nominal_link6_FK_targets; observed-future-EE proxy')
            arrays=dict(metadata=np.array(json.dumps(meta)),history_frame_indices=np.asarray(indices,dtype=np.int64),
                history_state=np.asarray([contexts[i][0] for i in indices],dtype=np.float32),actions=actions,
                action_valid=np.ones(32,bool),action_mask=np.ones((32,20),bool),terminal_padding=np.zeros(32,bool),
                **{c:np.stack([contexts[i][1][c] for i in indices]) for c in CAMS})
            validate_input(arrays,cap)
            cached=False
            if cache_open and (reuse_from/f'input_{w}.npz').exists() and (reuse_from/f'window_{w}.npz').exists():
                oldraw=(reuse_from/f'input_{w}.npz').read_bytes()
                with np.load(BytesIO(oldraw),allow_pickle=False) as old:
                    oldmeta=validate_input(old,cap)
                    cached=oldmeta==meta and set(old.files)==set(arrays) and all(np.array_equal(old[x],arrays[x]) for x in arrays if x!='metadata')
                if cached:
                    raw=oldraw;response=(reuse_from/f'window_{w}.npz').read_bytes();inference_wall=0.;reused.append(w)
            if not cached:
                cache_open=False
                b=BytesIO();np.savez_compressed(b,**arrays);raw=b.getvalue();sha=hashlib.sha256(raw).hexdigest()
                req=urllib.request.Request(self.url+'/predict',raw,headers={'Content-Type':'application/octet-stream','Authorization':'Bearer '+self.token,'X-Content-SHA256':sha})
                started=time.monotonic()
                with self.opener.open(req,timeout=self.config.get('timeout_s',180)) as r:response=r.read(40_000_001)
                inference_wall=time.monotonic()-started;computed.append(w)
            sha=hashlib.sha256(raw).hexdigest();(out/f'input_{w}.npz').write_bytes(raw)
            if len(response)>40_000_000:raise ValueError('Oversized prediction response')
            (out/f'window_{w}.npz').write_bytes(response)
            with np.load(BytesIO(response),allow_pickle=False) as z:
                info=json.loads(str(z['metadata'].item()));parts={c:z[c].copy() for c in CAMS}
            if any(info.get(f)!=v for f,v in dict(schema=SCHEMA,model_id=cap['model_id'],request_sha256=sha,plan_id=meta['plan_id'],base_plan_id=plan.plan_id,snapshot_hash=snapshot.fingerprint,window_index=w,seed=w,steps=25).items()):raise ValueError('Prediction binding/identity mismatch')
            offsets=cap['output_offsets']
            if info['output_offsets']!=offsets:raise ValueError('Output time offsets changed')
            for c,hw in zip(CAMS,[(256,320),(128,160),(128,160)]):
                if parts[c].shape!=(len(offsets),*hw,3) or parts[c].dtype!=np.uint8:raise ValueError('Bad future RGB output')
            for i,off in enumerate(offsets):
                contexts[current+off]=(actions[off-1].copy(),{c:parts[c][i] for c in CAMS})
                if w*32+off<=covered:
                    display_offsets.append(w*32+off)
                    for c in CAMS:display[c].append(parts[c][i])
            info['client_inference_wall_s']=inference_wall
            info['cache_reused']=cached
            records.append(info)
        (out/'metadata.json').write_text(json.dumps(dict(capabilities=cap,windows=records,
            display_offsets=display_offsets,display_timestamps_s=[x/25 for x in display_offsets],
            covered_controls=covered,computed_controls=len(plan.ee20),
            hidden_tail_hold_controls=len(plan.ee20)-covered,
            reused_window_indices=reused,new_window_indices=computed,
            recomputation_or_new_controls_from=(min(computed)*32+1 if computed else None),
            extension_mode=('cached_window_prefix_then_generated_continuation' if reuse_from is not None else 'new_real_anchor'),
            real_GT_reanchor_client_step=t),indent=2)+'\n')
        return {c:np.stack(x) for c,x in display.items()},records
