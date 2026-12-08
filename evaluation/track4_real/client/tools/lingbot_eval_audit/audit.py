"""One captured observation audit, no ROS, sockets or hardware commands.

Explicit --run-inference is required to allocate a GPU/load weights. Default
mode only imports dependencies, validates assets, and prepares CPU inputs.
"""
import argparse, base64, copy, hashlib, io, json, os, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.lingbot_eval_audit.adapter import (
    joint14_to_native30, joint14_to_canonical16, va_initial_actions,
    normalize16, vla_to_absolute14, PIPER_TO_NATIVE30,
)

CAMERAS = ['head_camera', 'left_wrist_camera', 'right_wrist_camera']
IMAGE_KEYS = ['base_0_rgb', 'left_wrist_0_rgb', 'right_wrist_0_rgb']
VA_KEYS = ['observation.images.cam_high', 'observation.images.cam_left_wrist',
           'observation.images.cam_right_wrist']

def decode_images(obs):
    return [np.asarray(Image.open(io.BytesIO(base64.b64decode(obs['images'][k], validate=True))).convert('RGB'))
            for k in CAMERAS]

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def va(args, obs):
    import torch
    # PyTorch2.5 keeps the same FSDP2 API in the experimental namespace.
    # Single-GPU inference never invokes sharding, but frozen import needs it.
    import torch.distributed.fsdp as fsdp
    fsdp_compat = not hasattr(fsdp, 'fully_shard')
    if fsdp_compat:
        from torch.distributed._composable.fsdp import fully_shard, MixedPrecisionPolicy
        fsdp.fully_shard=fully_shard; fsdp.MixedPrecisionPolicy=MixedPrecisionPolicy
    from wan_va.configs import VA_CONFIGS
    from wan_va.wan_va_server import VA_Server
    cfg = copy.deepcopy(VA_CONFIGS['real_native30_train'])
    manifest = json.loads((Path(args.checkpoint)/'checkpoint_manifest.json').read_text())
    assert manifest['checkpoint_complete'] and manifest['step'] == 13000
    stats = json.loads(Path(args.stats).read_text())
    cfg.norm_stat = stats['norm_stat']
    cfg.wan22_pretrained_model_name_or_path = args.base_assets
    cfg.local_rank = 0; cfg.rank = 0; cfg.world_size = 1
    if torch.distributed.is_initialized():
        raise RuntimeError('Standalone audit requires uninitialized distributed runtime; FSDP is never enabled')
    if cfg.world_size != 1 or any(bool(getattr(cfg,k,False)) for k in ['fsdp','use_fsdp','enable_fsdp']):
        raise RuntimeError('Standalone audit requires world_size1 and no FSDP flags')
    cfg.save_root = str(Path(args.output).parent/'lingbot_va_native_debug')
    cfg.enable_offload = False
    images = decode_images(obs)
    native = joint14_to_native30(obs['joint14'])
    result = dict(model='lingbot_va', checkpoint=args.checkpoint,
                  checkpointStep=13000,trainingStage='intermediate; intentionally stopped at13343 of30000',
                  runtimeTorch=torch.__version__, distributedInitialized=False, worldSize=1,
                  fsdpCompatibility='real torch.distributed._composable.fsdp symbols aliased into torch.distributed.fsdp; sharding path not invoked' if fsdp_compat else 'native public FSDP2 imports; sharding path not invoked',
                  normalizationSha256=digest(args.stats), inputNative30=native.tolist(),
                  actionContract='absolute master joint and gripper native30; first14 EEF slots unavailable; Agilex seventh joints padded; raw grippers metres',
                  firstChunkPrefix='first12 rows are normalized-zero conditioning, excluded from futureActions',
                  sourceTiming='2 latent frames x 12 actions; first inference only 12 future rows; source nominal30Hz',
                  loadMode='finetuned transformer export; original frozen base VAE/T5/tokenizer; no optimizer state')
    if not args.run_inference:
        result['cpuReadiness'] = 'imports and CPU observation contract pass'
        return result
    # Build a private inference asset directory; never overwrite training data.
    merged = Path(args.output).parent/'lingbot_va_13000_merged'
    merged.mkdir(exist_ok=True)
    for name in ['vae','tokenizer','text_encoder','transformer']:
        source = (Path(args.checkpoint)/name) if name == 'transformer' else (Path(args.base_assets)/name)
        if not source.exists(): raise FileNotFoundError(source)
        dest = merged/name
        if not dest.exists(): dest.symlink_to(source, target_is_directory=True)
        if dest.resolve() != source.resolve(): raise ValueError(f'Unexpected merged asset {dest}')
    cfg.wan22_pretrained_model_name_or_path = str(merged)
    # Diffusers' ordinary loader may initialize missing checkpoint keys.
    # Require exact finetuned-transformer loading before reporting inference.
    import wan_va.wan_va_server as server_module
    from wan_va.modules.model import WanTransformer3DModel
    load_info = {}
    def strict_transformer(path, torch_dtype, torch_device, **kwargs):
        model, info = WanTransformer3DModel.from_pretrained(
            path, torch_dtype=torch_dtype, output_loading_info=True, **kwargs)
        if any(info.get(k) for k in ['missing_keys','unexpected_keys','mismatched_keys','error_msgs']):
            raise ValueError(f'Incomplete finetuned transformer load: {info}')
        load_info.update(info)
        return model.to(torch_device)
    server_module.load_transformer = strict_transformer
    t = time.monotonic(); policy = VA_Server(cfg); result['loadSec'] = time.monotonic()-t
    result['weightLoad']={'strict':True,'transformerLoadingInfo':load_info}
    t = time.monotonic(); policy._reset(prompt=obs['prompt'])
    # Match training's embodiment mask, which zeros missing channels before
    # model conditioning. Keep the full30 output layout for unnormalization.
    policy.action_mask = torch.tensor(stats['mask_by_embodiment']['agilex'], dtype=torch.bool)
    feed = {'obs':[dict(zip(VA_KEYS, images))], 'state':native[:,None,None]}
    with torch.inference_mode(): raw, _ = policy._infer(feed, frame_st_id=0)
    result['inferenceSec'] = time.monotonic()-t
    rows, future = va_initial_actions(raw)
    result.update(rawShape=list(np.asarray(raw).shape), nativeAbsolute30=rows.tolist(),
                  wireFutureActions=future.tolist(), finite=bool(np.isfinite(future).all()),
                  rawGripperMin=float(future[:,[6,13]].min()), rawGripperMax=float(future[:,[6,13]].max()),
                  initialStateUsage='Native first _infer conditions on current images + normalized-zero action prefix; input state not consumed until cache update')
    return result

def vla(args, obs):
    import torch, yaml
    from transformers import AutoTokenizer, AutoConfig
    from lerobot.common.policies.pi0.configuration_pi0 import PI0Config
    from lingbotvla.models.vla.pi0.modeling_lingbot_vla import LingbotVlaPolicy
    from lingbotvla.models.vla.pi0 import qwenvl_in_vla
    # The vendored eager vision path calls rotate_half without defining it.
    # Bind the exact upstream Qwen2.5-VL rotary operation in this process;
    # checkpoint/training source remains untouched.
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import rotate_half
    if not hasattr(qwenvl_in_vla,'rotate_half'):
        qwenvl_in_vla.rotate_half=rotate_half
    from lingbotvla.data.vla_data.transform import prepare_images, prepare_state, prepare_language
    train = yaml.safe_load(Path(args.training_config).read_text())
    raw_config = json.loads((Path(args.checkpoint)/'config.json').read_text())
    cfg = PI0Config(**raw_config)
    for k,v in {**train['model'], **train['train']}.items():
        if not hasattr(cfg,k): setattr(cfg,k,v)
    cfg.tokenizer_path=args.base_assets; cfg.attention_implementation='eager'
    cfg.vocab_size=AutoConfig.from_pretrained(args.base_assets, local_files_only=True).vocab_size
    tokenizer=AutoTokenizer.from_pretrained(args.base_assets,local_files_only=True)
    stats=json.loads(Path(args.stats).read_text())['norm_stats']
    native=joint14_to_canonical16(obs['joint14'])
    images=decode_images(obs)
    batch={'image':{k:torch.from_numpy(v.copy()).permute(2,0,1) for k,v in zip(IMAGE_KEYS,images)},
           'state':torch.from_numpy(normalize16(native,stats['observation.state'])), 'prompt':[obs['prompt']]}
    # Real reader uses the same prepare_* functions, not RobotWin14 helper.
    # Reuse the exact training processor, including its image token layout.
    from lingbotvla.models import build_processor
    processor=build_processor(args.base_assets)
    ims,im_masks,_=prepare_images(cfg,processor.image_processor,batch,use_depth_align=False)
    state=prepare_state(cfg,batch); toks, tok_masks=prepare_language(cfg,tokenizer,batch)
    result=dict(model='lingbot_vla',checkpoint=args.checkpoint,
                checkpointStep=54000,trainingStage='intermediate snapshot; training still active at audit inventory',
                runtimeTorch=torch.__version__,
                lerobotSourceCommit='0cf864870cf29f4738d3ade893e6fd13fbd7cdb5',
                eagerRotaryCompatibility='missing native rotate_half bound to transformers.models.qwen2_5_vl.modeling_qwen2_5_vl.rotate_half; original rotary math, process only',
                normalizationSha256=digest(args.stats),inputCanonical16=native.tolist(),
                actionContract='canonical16 normalized joint deltas from current puppet state; absolute gripper metres; model padding75 ignored after exact unnormalization',
                history='single current RGB frame for all3 cameras; no image history',
                promptEncoding='training prepare_language: <bos>instruction newline; max48 tokens',
                inputShapes={k:list(v.shape) for k,v in dict(images=ims,img_masks=im_masks,state=state,tokens=toks).items()})
    if not args.run_inference and not args.check_architecture:
        result['cpuReadiness']='imports, tokenizer and exact training prepare_* pass'
        return result
    from safetensors.torch import load_file
    from safetensors import safe_open
    from accelerate import init_empty_weights
    from transformers import PreTrainedModel
    t=time.monotonic()
    # Build on meta and strictly assign checkpoint tensors, avoiding randomly
    # initialized policy weights or reading unrelated base policy tensors.
    # Native source hardcodes FlashAttention2 for submodule constructors.
    # Eager uses the same weights/equations and avoids an unavailable optional
    # CUDA extension. Confine this constructor override to this audit process.
    original_from_config=PreTrainedModel._from_config.__func__
    def eager_from_config(cls,*a,**kw):
        if kw.get('attn_implementation')=='flash_attention_2':kw['attn_implementation']='eager'
        return original_from_config(cls,*a,**kw)
    PreTrainedModel._from_config=classmethod(eager_from_config)
    try:
        with init_empty_weights(include_buffers=False):
            policy=LingbotVlaPolicy(cfg,tokenizer_path=args.base_assets,eval=True)
    finally:
        PreTrainedModel._from_config=classmethod(original_from_config)
    index=json.loads((Path(args.checkpoint)/'model.safetensors.index.json').read_text())['weight_map']
    shards=sorted(set(index.values()))
    actual={}
    for name in shards:
        with safe_open(str(Path(args.checkpoint)/name),framework='pt',device='cpu') as f:
            for key in f.keys():
                if key in actual:raise ValueError(f'Duplicate checkpoint tensor {key}')
                if index.get(key)!=name:raise ValueError(f'Incorrect shard index for {key}')
                actual[key]=tuple(f.get_slice(key).get_shape())
    expected={k:tuple(v.shape) for k,v in policy.state_dict().items()}
    missing=sorted(expected.keys()-actual.keys());unexpected=sorted(actual.keys()-expected.keys())
    mismatch={k:(expected[k],actual[k]) for k in expected.keys()&actual.keys() if expected[k]!=actual[k]}
    if missing or unexpected or mismatch or set(index)!=set(actual):
        raise ValueError(f'Architecture mismatch: missing={missing}, unexpected={unexpected}, shapes={mismatch}')
    result['architecture']={'tensorCount':len(actual),'missingKeys':missing,'unexpectedKeys':unexpected,'shapeMismatches':mismatch}
    if not args.run_inference:
        result['cpuReadiness']='imports, tokenizer, training prepare_* and exact checkpoint-header architecture pass'
        return result
    weights={}
    for name in shards:
        weights.update(load_file(str(Path(args.checkpoint)/name),device='cpu'))
    incompatible=policy.load_state_dict(weights,strict=True,assign=True)
    del weights
    meta=[name for name,value in list(policy.named_parameters())+list(policy.named_buffers()) if value.is_meta]
    if meta:raise ValueError(f'Unmaterialized policy tensors: {meta}')
    policy.to(device=args.device,dtype=torch.bfloat16).eval()
    result['loadSec']=time.monotonic()-t
    result['weightLoad']={'strict':True,'missingKeys':incompatible.missing_keys,'unexpectedKeys':incompatible.unexpected_keys}
    result['attentionImplementation']='eager; constructor-only replacement of unavailable FlashAttention2, same checkpoint parameters'
    t=time.monotonic()
    with torch.inference_mode():
        output=policy.model.sample_actions(ims.unsqueeze(0).to(args.device,dtype=torch.bfloat16),
                  im_masks.unsqueeze(0).to(args.device),toks.unsqueeze(0).to(args.device),
                  tok_masks.unsqueeze(0).to(args.device),state.unsqueeze(0).to(args.device,dtype=torch.bfloat16),
                  vlm_causal=bool(getattr(cfg,'vlm_causal',False)))
    result['inferenceSec']=time.monotonic()-t
    normalized=output.squeeze(0).float().cpu().numpy()
    delta,absolute=vla_to_absolute14(normalized,obs['joint14'],stats['action'])
    result.update(rawShape=list(normalized.shape),normalizedOutput=normalized.tolist(),nativeDelta16=delta.tolist(),
                  wireFutureActions=absolute.tolist(),finite=bool(np.isfinite(absolute).all()),
                  rawGripperMin=float(absolute[:,[6,13]].min()),rawGripperMax=float(absolute[:,[6,13]].max()))
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',choices=['va','vla'],required=True)
    for field in ['source','checkpoint','base-assets','stats','observation','output']:
        p.add_argument('--'+field,required=True)
    p.add_argument('--training-config');p.add_argument('--device',default='cuda:0')
    p.add_argument('--run-inference',action='store_true')
    p.add_argument('--check-architecture',action='store_true',help='VLA CPU/meta shape comparison; never loads checkpoint tensor data')
    args=p.parse_args()
    os.environ.setdefault('HF_HUB_OFFLINE','1');os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
    sys.path.insert(0,args.source)
    import torch
    torch.manual_seed(42)
    if args.run_inference:
        torch.cuda.set_device(args.device);torch.cuda.reset_peak_memory_stats(args.device)
    obs=json.loads(Path(args.observation).read_text())
    result=(va if args.model=='va' else vla)(args,obs)
    import importlib.metadata
    result['runtimeVersions']={name:importlib.metadata.version(name) for name in ['torch','transformers','diffusers','accelerate']}
    result.update(hardwareCommandsSent=0,modelStepsExecuted=0,hardwareReady=False,
                  observation=args.observation,prompt=obs['prompt'],mode='inference' if args.run_inference else 'CPU readiness',
                  hardwareReadyReason='standalone capture inference only; no online rollout executor audited; no target clipping')
    if args.run_inference:
        result.update(peakAllocatedBytes=torch.cuda.max_memory_allocated(args.device),
                      peakReservedBytes=torch.cuda.max_memory_reserved(args.device))
    Path(args.output).parent.mkdir(parents=True,exist_ok=True)
    Path(args.output).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['normalizedOutput','nativeDelta16','nativeAbsolute30','wireFutureActions']}),flush=True)

if __name__=='__main__': main()
