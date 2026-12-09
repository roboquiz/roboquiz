"""Prepared EE20 integration points for the native X-VLA Accelerate trainer."""
from __future__ import annotations
import hashlib
import json
import os
import subprocess
import tarfile
from pathlib import Path
import torch

POLICY = Path(__file__).resolve().parent
DEFAULT_BASE = './runs'
BASE_SHA256 = '433acffc992f457b1737d35ae20f81a895521f38eadaf03c736b6c0b0af1c93e'
DATA_PARENT = Path(os.environ.get("ROBOQUIZ_DATA_ROOT") or os.environ.get("ROBOEXAM_DATA_ROOT") or "./data")
APPROVED_PROFILE = 'mix24_sdk2400'
PROFILES = {
    'mix24_sdk2400': (
        'policy_mix24_clean2400_sdk_ee20_25hz_20261025_v1',
        2400,
        1437987,
        (
            'de359c963e7efc0773b6120bdff6c8173e0747a91eb9251f3732b58d87f626b4',
            'dae41f94d9c3e464d8895a054e0a20189e328dd269d0fc84dd8193e06205659c',
        ),
    ),
    'curated25_v4': ('pi05_ee20_curated25_clean100_control25hz_gripper01_20261010_v4',2500,3035608,
                     '5b6b714d1dd32bbaa8ffd603a8ff46f304c662c0bacd0ca0b506cbd7d1527155'),
    'official26': ('pi05_ee20_official26_lerobot_v1',2600,1375816,'0629a4f59b31dc553accf591d07b96ef04cee93f3ed3495400a28f480f010843'),
}


def sha256(path):
    with Path(path).open('rb') as f:
        h = hashlib.sha256(); [h.update(b) for b in iter(lambda: f.read(1 << 20), b"")]; return h.hexdigest()


def training_code_fingerprints():
    paths=[POLICY/'benchmark2027.py',POLICY/'benchmark2027_data.py']
    paths+=sorted((POLICY/'xvla').rglob('*.py'))
    return {str(p.relative_to(POLICY)):sha256(p) for p in paths}


def profile(name):
    suffix,episodes,frames,expected = PROFILES[name]
    candidates = []
    if name == APPROVED_PROFILE:
        for env_key in ("ROBOQUIZ_TRAIN_DATA_ROOT", "ROBOEXAM_TRAIN_DATA_ROOT"):
            val = os.environ.get(env_key)
            if val:
                candidates.append(Path(val))
        candidates.extend([DATA_PARENT / 'data' / 'train', DATA_PARENT / 'train'])
    candidates.append(DATA_PARENT / suffix)
    root = next((c for c in candidates if (c / 'meta/info.json').is_file()), candidates[-1])
    info=json.loads((root/'meta/info.json').read_text())
    if (info['total_episodes'],info['total_frames'],info['fps'],info['features']['action']['shape']) != (episodes,frames,25,[20]):
        raise ValueError('Wrong frozen training population')
    stats=root/('meta/consumption_stats_ee20_affine.v1.json' if name==APPROVED_PROFILE else 'meta/stats.json')
    allowed = {expected} if isinstance(expected, str) else set(expected or ())
    if allowed and sha256(stats) not in allowed:
        raise ValueError('Wrong frozen normalization statistics')
    return {'name':name,'root':str(root),'episodes':episodes,'frames':frames,'fps':25,
            'stats':str(stats),'stats_sha256':sha256(stats),'info_sha256':sha256(root/'meta/info.json'),
            'held_out':False,'all_episodes_training':True}


def strict_load(directory):
    from xvla.models.modeling_xvla import XVLA
    from safetensors import safe_open
    if Path(directory).resolve() == Path(DEFAULT_BASE).resolve() and sha256(Path(directory)/'model.safetensors') != BASE_SHA256:
        raise ValueError('Foundation weights differ from the pinned official LFS SHA256')
    model,info=XVLA.from_pretrained(directory,local_files_only=True,output_loading_info=True,torch_dtype=torch.float32)
    if any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):
        raise ValueError(f'Non-strict pretrained load: {info}')
    if model.action_mode!='ee6d' or model.action_space.dim_action!=20:
        raise ValueError('The confirmed Foundation EE6D action head is required')
    # Verify actual action head bytes, not only the loader return code.
    state=model.state_dict()
    checked=[]
    with safe_open(str(Path(directory)/'model.safetensors'),framework='pt',device='cpu') as f:
        for key in f.keys():
            if key.startswith(('transformer.action_encoder.','transformer.action_decoder.')):
                if not torch.equal(state[key].cpu(),f.get_tensor(key)):
                    raise ValueError('Loaded action-head tensor differs from checkpoint: '+key)
                checked.append(key)
    if not checked:
        raise ValueError('No pretrained action-head tensors checked')
    return model,{'loading_info':info,'action_head_exact_tensors':checked,
                  'num_actions':model.num_actions,'action_mode':model.action_mode,
                  'parameters':sum(p.numel() for p in model.parameters())}


def make_bridge(base, population, training=False, domain_id=0,model_rotation_layout=None):
    from xvla.models.processing_xvla import XVLAProcessor
    from benchmark2027_data import EE20Normalizer,EE20Processor
    layout_args={} if model_rotation_layout is None else {'model_rotation_layout':model_rotation_layout}
    native=XVLAProcessor.from_pretrained(base,local_files_only=True)
    if population['name']==APPROVED_PROFILE:
        native.language_max_length=128
    return EE20Processor(native,
                         EE20Normalizer(population['stats'],population['stats_sha256']),training,domain_id,**layout_args)


def prepared_loader(args,model,accelerator):
    if not getattr(args,'qualification',False) and args.ee20_profile != APPROVED_PROFILE:
        raise RuntimeError('New training dataset awaits user selection; old profiles are historical qualification references only')
    from torch.utils.data import DataLoader,DistributedSampler,Sampler
    from benchmark2027_data import EE20Dataset,collate_ee20
    pop=profile(args.ee20_profile)
    bridge=make_bridge(args.models,pop,training=True,domain_id=args.domain_id)
    full_state=getattr(args,'checkpoint_mode','model_only')=='full_state'
    data=EE20Dataset(pop['root'],bridge,model.num_actions,
                     deterministic_augmentation_seed=args.seed if full_state else None)
    sampler=DistributedSampler(data,num_replicas=accelerator.num_processes,rank=accelerator.process_index,
                               shuffle=True,seed=args.seed,drop_last=True)
    if full_state:
        return ResumableEE20Loader(data,sampler,args.batch_size,args.num_workers,args.seed,
                                   accelerator.process_index),bridge,pop
    loader=DataLoader(data,batch_size=args.batch_size,sampler=sampler,num_workers=args.num_workers,
                      persistent_workers=args.num_workers>0,
                      collate_fn=collate_ee20,drop_last=True,pin_memory=True)
    if len(loader)==0: raise ValueError('Empty local training loader')
    def endless():
        epoch=0
        while True:
            sampler.set_epoch(epoch)
            yield from loader
            epoch+=1
    return endless(),bridge,pop


class EpochBatchSampler:
    """Deterministic per-rank batches, starting at an exact optimizer-update cursor."""
    def __init__(self, sampler, batch_size, epoch, start_batch=0):
        self.sampler,self.batch_size,self.epoch,self.start_batch=sampler,batch_size,epoch,start_batch
        self.batches_per_epoch=len(sampler)//batch_size
        if not 0<=start_batch<=self.batches_per_epoch:
            raise ValueError('Invalid within-epoch batch cursor')

    def __len__(self):
        return self.batches_per_epoch-self.start_batch

    def __iter__(self):
        self.sampler.set_epoch(self.epoch)
        indices=list(self.sampler)
        for batch in range(self.start_batch,self.batches_per_epoch):
            yield [(index,self.epoch) for index in indices[batch*self.batch_size:(batch+1)*self.batch_size]]


class ResumableEE20Loader:
    def __init__(self,data,sampler,batch_size,num_workers,seed,rank):
        from torch.utils.data import DataLoader
        from benchmark2027_data import collate_ee20
        self.data,self.sampler,self.batch_size=data,sampler,batch_size
        self.num_workers,self.seed,self.rank=num_workers,seed,rank
        self.steps_per_epoch=len(sampler)//batch_size
        if self.steps_per_epoch==0: raise ValueError('Empty local training loader')
        self.DataLoader,self.collate_fn=DataLoader,collate_ee20

    def cursor(self,completed_steps):
        if completed_steps<0: raise ValueError('Negative completed update count')
        return {'epoch':completed_steps//self.steps_per_epoch,
                'batch_offset':completed_steps%self.steps_per_epoch,
                'steps_per_epoch':self.steps_per_epoch,
                'sampler':'DistributedSampler(shuffle=True,drop_last=True)',
                'augmentation':'per-(seed,epoch,index) deterministic ColorJitter v1'}

    def iter_from(self,completed_steps):
        cursor=self.cursor(completed_steps)
        epoch,offset=cursor['epoch'],cursor['batch_offset']
        while True:
            batches=EpochBatchSampler(self.sampler,self.batch_size,epoch,offset)
            # DataLoader worker base-seed generation must not consume the model RNG.
            worker_generator=torch.Generator().manual_seed(self.seed+epoch*1000003+self.rank)
            loader=self.DataLoader(self.data,batch_sampler=batches,num_workers=self.num_workers,
                                   persistent_workers=False,collate_fn=self.collate_fn,
                                   pin_memory=True,generator=worker_generator)
            yield from loader
            epoch+=1
            offset=0


def save_checkpoint(model,accelerator,output,step,bridge,args,population,optimizer=None,data_loader=None,
                    mode='model_only'):
    """Atomically export inference files and, in full-state mode, Accelerate state."""
    if mode not in ('model_only','full_state'):
        raise ValueError('Unknown checkpoint mode')
    if mode=='full_state' and (optimizer is None or data_loader is None):
        raise ValueError('Full-state checkpoint requires optimizer and resumable data loader')
    if mode=='full_state' and accelerator.device.type=='cuda' and not torch.are_deterministic_algorithms_enabled():
        raise ValueError('Full-state CUDA checkpoint requires deterministic algorithms')
    if str(accelerator.distributed_type).split('.')[-1] in ('FSDP','DEEPSPEED'):
        raise ValueError('X-VLA native DDP persistence is qualified; other backends need explicit qualification')
    accelerator.wait_for_everyone()
    target=Path(output)/f'ckpt-{step}'
    stage=target.with_name(target.name+'.incomplete')
    if target.exists() or stage.exists():
        raise FileExistsError(target if target.exists() else stage)
    if accelerator.is_main_process:
        stage.mkdir(parents=True,exist_ok=False)
        native=accelerator.unwrap_model(model)
        native.save_pretrained(stage,safe_serialization=True,max_shard_size='10GB')
        bridge.save_pretrained(stage)
        config=vars(args).copy()
        (stage/'train_config.json').write_text(json.dumps(config,indent=2)+'\n')
        def revision(where):
            try:
                return subprocess.check_output(['git','-C',str(where),'rev-parse','HEAD'],text=True,stderr=subprocess.DEVNULL).strip()
            except Exception:
                return None
        def dirty_status():
            if (POLICY.parents[1] / 'policy/X_VLA').exists():
                where, rel = POLICY.parents[1], 'policy/X_VLA'
            else:
                where, rel = POLICY.parents[2], 'baselines/policies/xvla'
            try:
                return subprocess.check_output(['git','-C',str(where),'status','--porcelain','--',rel],text=True,stderr=subprocess.DEVNULL)
            except Exception:
                return None
        frozen = os.environ.get('XVLA_SOURCE_IDENTITY')
        source_identity = json.loads(Path(frozen).read_text()) if frozen else {
            'xpolicylab_commit':revision(POLICY.parents[1]),'robodojo_commit':revision(POLICY.parents[2]),
            'source_dirty':dirty_status()}
        provenance={'global_step':step,'model_only_inference_checkpoint':mode=='model_only',
                    'optimizer_resume_supported':mode=='full_state',
                    'training_started':not getattr(args,'qualification',False),
                    'qualification_artifact':bool(getattr(args,'qualification',False)),
                    'initialization':str(args.models),'population':population,
                    **source_identity,
                    'torch':torch.__version__,'cuda':torch.version.cuda,
                    'python':os.sys.executable,'training_precision':'BF16 native Accelerate',
                    'inference_precision':'FP32 native X-VLA',
                    'distributed_backend':'native Accelerate DDP', 'world_size':accelerator.num_processes,
                    'effective_batch':args.batch_size*accelerator.num_processes,
                    'deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),
                    'cudnn_deterministic':torch.backends.cudnn.deterministic,
                    'cudnn_benchmark':torch.backends.cudnn.benchmark,
                    'cublas_workspace_config':os.environ.get('CUBLAS_WORKSPACE_CONFIG')}
        if mode=='full_state':
            provenance['training_code_sha256']=training_code_fingerprints()
        (stage/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
        with tarfile.open(stage/'source_snapshot.tar.gz','w:gz') as archive:
            for f in sorted(POLICY.rglob('*')):
                if f.is_file() and '__pycache__' not in f.parts and f.suffix in ('.py','.sh','.json','.yml','.yaml','.md','.txt') and 'checkpoints' not in f.parts:
                    archive.add(f,arcname=f.relative_to(POLICY))
        if mode=='full_state':
            (stage/'data_cursor.json').write_text(json.dumps(data_loader.cursor(step),indent=2)+'\n')
            (stage/'scheduler_state.json').write_text(json.dumps({
                'kind':'step-derived X-VLA group LR; next call uses global_step',
                'next_global_step':step,
                'last_completed_group_lrs':{g['name']:g['lr'] for g in optimizer.param_groups},
            },indent=2)+'\n')
    accelerator.wait_for_everyone()
    if mode=='full_state':
        # All ranks must participate: Accelerate writes per-rank RNG, plus the
        # model/AdamW states. No optimizer or DCP state existed in older runs.
        accelerator.save_state(str(stage/'training_state'),safe_serialization=True)
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        files=[{'path':str(f.relative_to(stage)),'bytes':f.stat().st_size,'sha256':sha256(f)} for f in sorted(stage.rglob('*')) if f.is_file()]
        paths={x['path'] for x in files}
        if mode=='full_state':
            required={'training_state/model.safetensors','training_state/optimizer.bin',
                      'data_cursor.json','scheduler_state.json'}
            required.update(f'training_state/random_states_{rank}.pkl' for rank in range(accelerator.num_processes))
            if not required<=paths:
                raise RuntimeError('Incomplete Accelerate full-state checkpoint: '+str(sorted(required-paths)))
        else:
            forbidden=('training_state','optimizer','scheduler','rng','pytorch_model_fsdp','.distcp')
            if any(any(s in x['path'].lower() for s in forbidden) for x in files):
                raise RuntimeError('Forbidden resumable training state artifact')
        manifest={'global_step':step,'checkpoint_mode':mode,
                  'model_only_inference_checkpoint':mode=='model_only',
                  'optimizer_resume_supported':mode=='full_state','files':files}
        (stage/'checkpoint_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        stage.rename(target)
    accelerator.wait_for_everyone()
    return target


def save_model_only(model,accelerator,output,step,bridge,args,population):
    """Preserve the historical inference-only qualification/export contract."""
    return save_checkpoint(model,accelerator,output,step,bridge,args,population,mode='model_only')


def resume_full_state(checkpoint,accelerator,args,population,data_loader):
    """Validate the complete local checkpoint before restoring model/AdamW/RNG."""
    root=Path(checkpoint)
    error=None
    step=None
    if accelerator.is_main_process:
        try:
            manifest=json.loads((root/'checkpoint_manifest.json').read_text())
            if manifest.get('checkpoint_mode')!='full_state' or not manifest.get('optimizer_resume_supported'):
                raise ValueError('Checkpoint lacks resumable optimizer state')
            step=manifest['global_step']
            if root.name!=f'ckpt-{step}' or step<1 or step>=args.iters:
                raise ValueError('Checkpoint step/name or training horizon mismatch')
            for item in manifest['files']:
                path=root/item['path']
                if path.stat().st_size!=item['bytes'] or sha256(path)!=item['sha256']:
                    raise ValueError('Checkpoint file hash mismatch: '+item['path'])
            old=json.loads((root/'train_config.json').read_text())
            contract=('models','train_metas_path','ee20_profile','batch_size','learning_rate',
                      'learning_coef','weight_decay','betas','max_grad_norm','iters',
                      'freeze_steps','warmup_steps','use_lr_warmup','use_cosine_decay',
                      'min_lr_ratio','seed','domain_id')
            for key in contract:
                if old.get(key)!=getattr(args,key):
                    raise ValueError('Resume scientific config mismatch: '+key)
            provenance=json.loads((root/'provenance.json').read_text())
            if provenance['population']!=population or provenance['world_size']!=accelerator.num_processes:
                raise ValueError('Resume population or topology mismatch')
            if provenance.get('deterministic_algorithms')!=torch.are_deterministic_algorithms_enabled():
                raise ValueError('Resume deterministic algorithm setting mismatch')
            if provenance.get('cudnn_deterministic')!=torch.backends.cudnn.deterministic or provenance.get('cudnn_benchmark')!=torch.backends.cudnn.benchmark:
                raise ValueError('Resume cuDNN setting mismatch')
            if provenance.get('cublas_workspace_config')!=os.environ.get('CUBLAS_WORKSPACE_CONFIG'):
                raise ValueError('Resume CUBLAS workspace setting mismatch')
            if provenance.get('training_code_sha256')!=training_code_fingerprints():
                raise ValueError('Training source changed since full-state checkpoint')
            cursor=json.loads((root/'data_cursor.json').read_text())
            if cursor!=data_loader.cursor(step):
                raise ValueError('Resume sampler cursor mismatch')
            scheduler=json.loads((root/'scheduler_state.json').read_text())
            if scheduler['next_global_step']!=step:
                raise ValueError('Resume LR step mismatch')
        except Exception as exc:
            error=f'{type(exc).__name__}: {exc}'
    result=[(step,error)]
    if accelerator.num_processes>1:
        torch.distributed.broadcast_object_list(result,src=0)
    step,error=result[0]
    if error: raise RuntimeError('Full-state resume rejected: '+error)
    accelerator.load_state(str(root/'training_state'))
    accelerator.wait_for_everyone()
    return step
