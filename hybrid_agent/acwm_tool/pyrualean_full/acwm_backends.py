"""Resident adapters behind the model-independent ACWM v1 wire protocol."""
from io import BytesIO
from pathlib import Path
import hashlib,importlib.util,json,sys,time
import numpy as np
from .acwm_api import CAMS,capability

CTRL_CHECKPOINT='./checkpoints/acwm'
CTRL_SCRIPT='./baselines/third_party_clones/ctrl_world'

class CtrlWorldBackend:
    def __init__(self,options):
        cp=Path(options.get('checkpoint',CTRL_CHECKPOINT)).resolve(strict=True)
        spec=importlib.util.spec_from_file_location('qualified_ctrlworld_inference',options.get('inference_script',CTRL_SCRIPT))
        self.cli=importlib.util.module_from_spec(spec);spec.loader.exec_module(self.cli)
        manifest,checked=self.cli.verify_metadata(cp)
        item=manifest['files']['model.pt']
        if (cp/'model.pt').stat().st_size!=item['bytes'] or self.cli.sha(cp/'model.pt')!=item['sha256']:raise ValueError('CtrlWorld weight digest mismatch')
        sys.path.insert(0,str(cp/'source'))
        import torch
        if str(torch.__version__)!='2.7.1+cu128' or torch.version.cuda!='12.8':raise ValueError('Use qualified CtrlWorld environment')
        if options.get('decision_replay_platform_service'):
            from .decision_replay.branch_forecast_service import verify_platform_device
            verify_platform_device()
        else:
            from .leased_entry import verify_torch_device
            verify_torch_device()
        from ctrlworld_ee20.policy import EE20CtrlWorld
        from ctrlworld_ee20.checkpoint import materialize_nonpersistent_buffers
        from transformers import CLIPTokenizer
        torch.set_num_threads(2);self.torch=torch
        config=json.loads((cp/'config.json').read_text())
        config['text_tokenization_cache_path']=str(cp/'text_tokenization_cache.json')
        config['text_tokenization_cache_sha256']=self.cli.sha(cp/'text_tokenization_cache.json')
        model=EE20CtrlWorld(config)
        state=torch.load(cp/'model.pt',map_location='cpu',weights_only=True,mmap=True)
        restored=model.load_state_dict(state,strict=True,assign=True)
        if restored.missing_keys or restored.unexpected_keys:raise ValueError('Non-strict checkpoint load')
        materialize_nonpersistent_buffers(model)
        model.tokenizer=CLIPTokenizer.from_pretrained(str(cp/'tokenizer'),local_files_only=True)
        self.model=model.to('cuda').eval().requires_grad_(False);del state
        model.pipeline.set_progress_bar_config(disable=True)
        self.normalization=json.loads((cp/'normalization.json').read_text())
        self.decode_chunk_size=int(options.get('decode_chunk_size',8))
        if not 1<=self.decode_chunk_size<=32:raise ValueError('Invalid decode chunk size')
        self.capabilities=capability(options.get('model_id',f"ctrlworld-step{manifest['step']}-"+item['sha256'][:12]),7,range(1,33),
            dict(checkpoint=str(cp),checkpoint_step=manifest['step'],weight_sha256=item['sha256'],source_commit=manifest['source_commit'],
                 source=str(cp/'source'),strict_load=True,metadata_source_hashes_verified=len(checked),torch=str(torch.__version__),
                 cuda=torch.version.cuda,codec='head above wrists; exact frozen inference helper',GPU_UUID=str(torch.cuda.get_device_properties(0).uuid)))

    def predict(self,p,m):
        # Reuse the handoff's exact normalizer and antialiased RGB/T-shape path.
        b=BytesIO();np.savez(b,**{k:p[k] for k in p.files if k!='metadata'},prompt=np.array(m['instruction']))
        b.seek(0);rgb,condition,prompt,audit=self.cli.load_input(b,self.normalization,m['current_frame'])
        torch=self.torch;model=self.model;start=time.monotonic()
        batch=dict(condition=condition[None].to('cuda'),roles=torch.tensor([[0]*6+[1]+[2]*32],device='cuda'),
                   command_valid=torch.ones((1,32),dtype=torch.bool,device='cuda'),texts=[prompt])
        with torch.inference_mode():
            batch['latent']=model.encode(rgb)
            if tuple(batch['latent'].shape)!=(1,7,4,48,40):raise ValueError('History latent shape')
            with torch.autocast('cuda',dtype=torch.bfloat16):pred=model.infer(batch,seed=m['seed'],denoise_steps=25)
            if tuple(pred.shape)!=(1,32,4,48,40) or not torch.isfinite(pred).all():raise ValueError('Future latent invalid')
            with torch.autocast('cuda',enabled=False):decoded=model.pipeline.decode_latents(pred.float(),32,decode_chunk_size=self.decode_chunk_size)[0]
            video=((decoded.permute(1,2,3,0)+1)*127.5).round().clamp(0,255).byte().cpu().numpy()
        if video.shape!=(32,384,320,3):raise ValueError('Future T-shape output invalid')
        return dict(zip(CAMS,[video[:,:256],video[:,256:,:160],video[:,256:,160:]])),dict(seconds=time.monotonic()-start,
            checkpoint_step=self.capabilities['audit']['checkpoint_step'],causal_input_audit=audit,
            cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),native_frames=32,native_fps=25)

class LingbotBackend:
    def __init__(self,options):
        from . import service
        for option,name in [('checkpoint','CKPT'),('code','CODE'),('base','BASE'),('text_embeddings','DATA')]:
            if option in options:setattr(service,name,Path(options[option]))
        self.backend=service.Backend();audit=self.backend.audit
        self.capabilities=capability(options.get('model_id','lingbot-step50000-'+audit['expected_weight_sha256'][:12]),1,range(4,33,4),audit)

    def predict(self,p,m):
        from PIL import Image
        rgb={c:np.array(Image.fromarray(p[c][-1]).resize((320,256) if c==CAMS[0] else (160,128),Image.Resampling.BILINEAR),copy=True) for c in CAMS}
        meta=dict(plan_id=m['plan_id'],base_plan_id=m['base_plan_id'],snapshot_hash=m['snapshot_hash'],instruction=m['instruction'],
            window_index=m['window_index'],condition_kind=m['history_kind'],model_condition_semantics=m['model_condition_semantics'])
        raw=self.backend.predict(dict(metadata=np.array(json.dumps(meta)),actions=p['actions'],**rgb))
        with np.load(BytesIO(raw),allow_pickle=False) as z:
            parts={c:z[c][1:].copy() for c in CAMS};info=json.loads(str(z['metadata'].item()))
        return parts,dict(legacy_native_audit=info,seconds=info['seconds'],native_frames=8,native_fps=6.25)
