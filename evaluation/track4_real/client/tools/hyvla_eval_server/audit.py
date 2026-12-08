"""One real-observation HyVLA inference audit; never imports ROS or publishes.

This is an episode-start observation test, not an online historical controller.
All six history slots repeat the current image exactly as the training reader
does at frame zero. No GPU access occurs until main explicitly loads the model.
"""
from __future__ import annotations

import argparse,base64,hashlib,io,json,os,sys,time
from pathlib import Path
import numpy as np
from PIL import Image

if __package__ in (None,''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.hyvla_eval_server.adapter import (wire_to_posquat16,native_to_umi,pose_to_row6d20,
                                            relative_to_absolute,posquat16_to_wire)

CAMERAS={'head_camera':'observation.images.top_head',
         'left_wrist_camera':'observation.images.hand_left',
         'right_wrist_camera':'observation.images.hand_right'}


def load_stats(path):
    # Only load the user's own local checkpoint-associated training artifact.
    import pickle
    blob=Path(path).read_bytes();raw=pickle.loads(blob)
    out={k:np.asarray(raw[k],dtype=np.float32) for k in ('qpos_mean','qpos_std','action_mean','action_std')}
    for k,v in out.items():
        expected=(20,) if k.startswith('qpos') else (25,20)
        if v.shape!=expected or not np.isfinite(v).all():raise ValueError(f'bad {k} stats shape/value {v.shape}')
        if k.endswith('std') and np.any(v<=0):raise ValueError(f'nonpositive {k}')
    out['_metadata']={k:raw.get(k) for k in ('frame_count','source_manifest','target','umi_coord_frame')}
    return out,hashlib.sha256(blob).hexdigest()


def initial_batch(observation,stats):
    import torch
    from torchvision import transforms
    wire=observation.get('eef20',observation.get('state20',observation.get('state')))
    initial=native_to_umi(wire_to_posquat16(wire))
    state=(pose_to_row6d20(initial).astype(np.float32)-stats['qpos_mean'])/(stats['qpos_std']+1e-8)
    state=np.pad(state,(0,12))
    feed={'observation.state':torch.from_numpy(state).unsqueeze(0),
          'task':[observation['prompt']]}
    sizes={}
    for key,target in CAMERAS.items():
        with Image.open(io.BytesIO(base64.b64decode(observation['images'][key],validate=True))) as im:
            rgb=im.convert('RGB');sizes[key]=list(rgb.size)
            # Exact validation VLADataset short-edge resize, before the model's
            # own aspect-preserving pad224. Current frame repeats at t=0.
            rgb=transforms.Resize(224)(rgb)
            tensor=torch.from_numpy(np.array(rgb)).permute(2,0,1).float()/255.
        feed[target]=tensor.unsqueeze(0).repeat(6,1,1,1).unsqueeze(0)
    return feed,initial,sizes


def load_real_policy(policy_type,config,checkpoint):
    """Match the real training architecture, then strictly load every key.

    train_real_converge.py explicitly deletes the action expert's unused text
    embedding/head. The save method clones both equal tied VLM embeddings;
    safetensors.load_model misreports that complete duplicate as unexpected.
    Native torch strict loading supports both names, after equality is proven.
    """
    import torch
    from safetensors.torch import load_file
    checkpoint=Path(checkpoint)
    config.pretrained_path=str(checkpoint)
    policy=policy_type(config)  # Native init enables video before weights load.
    expert=policy.model.dual_tower.expert
    for obj,name in ((expert.model,'embed_tokens'),(expert,'lm_head')):
        if hasattr(obj,name):delattr(obj,name)
    state=load_file(str(checkpoint/'model.safetensors'),device='cpu')
    tied=['model.dual_tower.vlm.model.language_model.lm_head.weight',
          'model.dual_tower.vlm.model.language_model.model.embed_tokens.weight']
    if not all(k in state for k in tied) or not torch.equal(state[tied[0]],state[tied[1]]):
        raise ValueError('checkpoint VLM tied head/embedding must both exist and be exactly equal')
    report=policy.load_state_dict(state,strict=True)
    alias_hash=hashlib.sha256(state[tied[0]].view(torch.uint8).numpy()).hexdigest()
    del state
    return policy,{'strict':True,'missingKeys':list(report.missing_keys),
        'unexpectedKeys':list(report.unexpected_keys),
        'architecture':'matches scripts/train_real_converge.py: deleted unused expert embed_tokens/lm_head before loading',
        'tiedWeightAliases':tied,'tiedWeightAliasesExactlyEqual':True,
        'tiedWeightAliasSha256':alias_hash,
        'loader':'torch.load_state_dict(strict=True), preserving both equal saved tied aliases',
        'videoEncoder':'enabled by native __init__ before weights load; no post-load modules added'}


def predict_episode_start(policy,observation,stats,device):
    """One inference using the real reader's episode-start history boundary."""
    import torch
    feed,initial,sizes=initial_batch(observation,stats)
    tensors={k:v.to(device,dtype=torch.bfloat16) if torch.is_tensor(v) else v for k,v in feed.items()}
    policy.reset();started=time.monotonic()
    with torch.inference_mode():
        first=policy.select_action(tensors)
        rows=[first]+list(policy._action_queue);policy._action_queue.clear()
        normalized=torch.cat(rows,dim=0).float().cpu().numpy()
    elapsed=time.monotonic()-started
    if normalized.shape!=(25,20) or not np.isfinite(normalized).all():
        raise ValueError(f'invalid model output {normalized.shape}')
    relative=normalized*(stats['action_std']+1e-8)+stats['action_mean']
    native=relative_to_absolute(relative,initial);wire=posquat16_to_wire(native)
    return dict(normalized=normalized,relative=relative,native=native,wire=wire,
                sizes=sizes,inferenceSec=elapsed)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hy-root',required=True);parser.add_argument('--checkpoint',required=True)
    parser.add_argument('--observation',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--device',default='cuda:0');parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--cpu-threads',type=int,default=8)
    parser.add_argument('--serve-after',action='store_true',help='After successful audit, keep loaded model for at-most-3-step diagnostic episodes')
    parser.add_argument('--host',default='127.0.0.1');parser.add_argument('--port',type=int,default=8853)
    args=parser.parse_args()
    os.environ.setdefault('HF_HUB_OFFLINE','1');os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
    os.environ.setdefault('OMP_NUM_THREADS',str(args.cpu_threads));os.environ.setdefault('MKL_NUM_THREADS',str(args.cpu_threads))
    sys.path.insert(0,str(Path(args.hy_root).resolve()))
    import torch
    torch.set_num_threads(args.cpu_threads)
    from hy_vla import HyVLA,HyVLAConfig
    checkpoint=Path(args.checkpoint).resolve();observation=json.loads(Path(args.observation).read_text())
    if 'payload' in observation:observation=observation['payload']
    stats,stats_hash=load_stats(checkpoint/'norm_stats.pkl')
    config=HyVLAConfig.from_pretrained(str(checkpoint),local_files_only=True)
    if (config.chunk_size,config.n_action_steps,config.use_video_encoder)!=(25,25,True):
        raise ValueError('requires real checkpoint chunk25 / video-encoder contract')
    initial_batch(observation,stats)  # Validate real input before model loading.
    torch.manual_seed(args.seed)
    if str(args.device).startswith('cuda'):
        torch.cuda.set_device(args.device)
        torch.cuda.manual_seed_all(args.seed);torch.cuda.reset_peak_memory_stats(args.device)
    started=time.monotonic()
    print('Loading HyVLA real checkpoint for inference-only audit',flush=True)
    policy,load_report=load_real_policy(HyVLA,config,checkpoint)
    policy=policy.to(device=args.device,dtype=torch.bfloat16).eval()
    load_sec=time.monotonic()-started
    prediction=predict_episode_start(policy,observation,stats,args.device)
    normalized,relative,native,wire=(prediction[k] for k in ('normalized','relative','native','wire'))
    elapsed,sizes=prediction['inferenceSec'],prediction['sizes']
    result={'model':'hyvla','checkpoint':str(checkpoint),'checkpointBytes':(checkpoint/'model.safetensors').stat().st_size,
        'normalizationSha256':stats_hash,'hardwareCommandsSent':0,'modelStepsExecuted':0,
        'normalizationProvenance':stats['_metadata'],
        'weightLoad':load_report,
        'observation':str(Path(args.observation).resolve()),'prompt':observation['prompt'],'inputCameraSizes':sizes,
        'observationRequestedPath':str(Path(args.observation)),
        'observationSha256':hashlib.sha256(Path(args.observation).read_bytes()).hexdigest(),
        'seed':args.seed,'loadSec':load_sec,'inferenceSec':elapsed,'rawShape':list(normalized.shape),
        'inferenceCalls':1,'predictedTargetFrames':25,'usableFutureFrames':24,
        'history':'episode-start: six repeated current RGB frames; exact training frame-zero boundary; no earlier physical history asserted',
        'imagePreprocess':'RGB/PIL shortedge224 bilinear -> tensor[0,1]; native model resize_with_pad224 ->[-1,1]',
        'actionContract':'relative wrist-frame UMI; first2matrixrows; gripperabsoluteMETRES; native T0 @ relativeTi; inverse UMI; wire first2matrixcolumns and opening/.08',
        'sourceTiming':'training current+arange25 source frames; source nominal30Hz; discard slot0 for execution',
        'normalizedOutput':normalized.tolist(),'relativeUmi20':relative.tolist(),'absoluteNativePosQuat16':native.tolist(),
        'wireAbsoluteEef20IncludingCurrent':wire.tolist(),'wireFutureActions':wire[1:].tolist(),
        'wireGripperMin':float(wire[:,[9,19]].min()),'wireGripperMax':float(wire[:,[9,19]].max()),
        'finite':bool(np.isfinite(wire).all()),'hardwareReady':False,
        'hardwareReadyReason':'No verified Piper rollout/history executor; recorded conversion audit only; no target clipping'}
    if str(args.device).startswith('cuda'):
        result['peakAllocatedBytes']=torch.cuda.max_memory_allocated(args.device)
        result['peakReservedBytes']=torch.cuda.max_memory_reserved(args.device)
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k in ('model','checkpoint','loadSec','inferenceSec','rawShape','finite','wireGripperMin','wireGripperMax','peakAllocatedBytes','peakReservedBytes','hardwareCommandsSent','hardwareReady')}),flush=True)
    if args.serve_after:
        import asyncio
        from tools.hyvla_eval_server.server import InitialChunkAdapter,serve
        adapter=InitialChunkAdapter(policy,stats,str(checkpoint),args.device,predict_episode_start,stats_hash,load_report)
        asyncio.run(serve(adapter,args.host,args.port))

if __name__=='__main__':main()
