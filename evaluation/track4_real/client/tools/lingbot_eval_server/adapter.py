"""Stateless LingBot-VLA real-checkpoint adapter using the audited native reader.

Loads weights once. Every predict uses a new observation; no prior predicted
state or action is fed back as a measured state. No ROS/CAN imports occur here.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np

from tools.lingbot_eval_audit.adapter import normalize16, vla_to_absolute14
from tools.pi05_eval_server.adapter import (
    _decode_rgb, state14_to_canonical16, canonical_actions_to_joint14,
)

CAMERAS=['head_camera','left_wrist_camera','right_wrist_camera']
IMAGE_KEYS=['base_0_rgb','left_wrist_0_rgb','right_wrist_0_rgb']


def decode_actions(normalized, current14, stats):
    normalized=np.asarray(normalized,dtype=np.float32)
    if normalized.shape!=(50,75) or not np.isfinite(normalized).all():
        raise ValueError('LingBot-VLA checkpoint requires finite [50,75] model actions')
    delta,raw=vla_to_absolute14(normalized,current14,stats)
    bounded,details=canonical_actions_to_joint14(delta,state14_to_canonical16(current14),official_absolute=False)
    details.update(rawJoint14Actions=raw.tolist(),nativeDelta16=delta.tolist(),
                   modelActionShape=list(normalized.shape),discardedModelPaddingSlots=list(range(16,75)))
    return bounded,details


def validate_stats(stats):
    for kind in ('observation.state','action'):
        for name in ('q01','q99'):
            v=np.asarray(stats[kind][name],dtype=float)
            if v.shape!=(16,) or not np.isfinite(v).all():raise ValueError('Invalid canonical16 statistics')
        if np.any(np.asarray(stats[kind]['q99'])<np.asarray(stats[kind]['q01'])):
            raise ValueError('Invalid quantile order')


class LingBotVLAAdapter:
    def __init__(self,source,checkpoint,base_assets,stats,training_config,device='cuda:0',seed=42):
        self.device=device;self.seed=int(seed)
        self.checkpoint=Path(checkpoint).resolve();source=Path(source).resolve()
        sys.path.insert(0,str(source))
        import torch,yaml
        from transformers import AutoTokenizer,AutoConfig,PreTrainedModel
        from lerobot.common.policies.pi0.configuration_pi0 import PI0Config
        from lingbotvla.models.vla.pi0.modeling_lingbot_vla import LingbotVlaPolicy
        from lingbotvla.models.vla.pi0 import qwenvl_in_vla
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import rotate_half
        from lingbotvla.models import build_processor
        from accelerate import init_empty_weights
        from safetensors import safe_open
        from safetensors.torch import load_file
        self.torch=torch
        if not hasattr(qwenvl_in_vla,'rotate_half'):qwenvl_in_vla.rotate_half=rotate_half
        train=yaml.safe_load(Path(training_config).read_text())
        cfg=PI0Config(**json.loads((self.checkpoint/'config.json').read_text()))
        for k,v in {**train['model'],**train['train']}.items():
            if not hasattr(cfg,k):setattr(cfg,k,v)
        cfg.tokenizer_path=base_assets;cfg.attention_implementation='eager'
        cfg.vocab_size=AutoConfig.from_pretrained(base_assets,local_files_only=True).vocab_size
        self.cfg=cfg
        self.tokenizer=AutoTokenizer.from_pretrained(base_assets,local_files_only=True)
        self.processor=build_processor(base_assets)
        raw_stats=Path(stats).read_bytes();self.stats=json.loads(raw_stats)['norm_stats'];validate_stats(self.stats)
        original=PreTrainedModel._from_config.__func__
        def eager_from_config(cls,*a,**kw):
            if kw.get('attn_implementation')=='flash_attention_2':kw['attn_implementation']='eager'
            return original(cls,*a,**kw)
        PreTrainedModel._from_config=classmethod(eager_from_config)
        try:
            with init_empty_weights(include_buffers=False):
                policy=LingbotVlaPolicy(cfg,tokenizer_path=base_assets,eval=True)
        finally:PreTrainedModel._from_config=classmethod(original)
        index=json.loads((self.checkpoint/'model.safetensors.index.json').read_text())['weight_map']
        shards=sorted(set(index.values()));actual={}
        for name in shards:
            if Path(name).name!=name:raise ValueError('Unexpected checkpoint shard path')
            with safe_open(str(self.checkpoint/name),framework='pt',device='cpu') as f:
                for key in f.keys():
                    if key in actual or index.get(key)!=name:raise ValueError('Duplicate or misindexed tensor: '+key)
                    actual[key]=tuple(f.get_slice(key).get_shape())
        expected={k:tuple(v.shape) for k,v in policy.state_dict().items()}
        if expected!=actual or set(index)!=set(actual):raise ValueError('Checkpoint architecture does not match real LingBot-VLA policy')
        weights={}
        for name in shards:weights.update(load_file(str(self.checkpoint/name),device='cpu'))
        incompatible=policy.load_state_dict(weights,strict=True,assign=True);del weights
        meta=[n for n,v in list(policy.named_parameters())+list(policy.named_buffers()) if v.is_meta]
        if meta:raise ValueError('Unmaterialized checkpoint tensors: '+repr(meta))
        self.policy=policy.to(device=device,dtype=torch.bfloat16).eval()
        cudnn_version=torch.backends.cudnn.version()
        expected_cudnn=os.environ.get('LINGBOT_EXPECTED_CUDNN_VERSION')
        if expected_cudnn and str(cudnn_version)!=expected_cudnn:
            raise RuntimeError('Managed LingBot cuDNN runtime did not load the selected coherent library set')
        self.weight_load={'strict':True,'missingKeys':incompatible.missing_keys,
            'unexpectedKeys':incompatible.unexpected_keys,'tensorCount':len(expected)}
        self.metadata={'model_name':'lingbot_vla','checkpoint':str(self.checkpoint),
            'representation':'joint','action_dim':14,'input_state_dim':14,'model_action_dim':75,
            'action_horizon':50,'source_action_dim':16,'normalization_sha256':hashlib.sha256(raw_stats).hexdigest(),
            'weightLoad':self.weight_load,'online_history_supported':True,
            'observation_history':{'required':False,'frames':1},
            'imagePreprocessing':'native prepare_images RGB3 with saved training processor; raw client images',
            'actionSemantics':'canonical16 jointdelta from current measured puppet state; absolute gripper metres',
            'gripperSemantics':'absolute metres, bounded0..0.08; all corrections retained',
            'seed':self.seed,'seed_policy':'once per reset; RNG advances per inference',
            'runtimeTorch':torch.__version__,'runtimeCudnnVersion':cudnn_version,
            'runtimeCudnnLibrary':os.environ.get('LINGBOT_CUDNN_LIBRARY'),
            'trainingStage':'selected snapshot; not asserted final',
            'attentionImplementation':'eager with official Qwen rotate_half; all checkpoint layers retained'}
        self.reset()

    def reset(self):
        self.torch.manual_seed(self.seed)
        self.last_prediction_metadata={}

    def predict(self,payload):
        from lingbotvla.data.vla_data.transform import prepare_images,prepare_state,prepare_language
        torch=self.torch
        prompt=payload.get('prompt')
        if not isinstance(prompt,str) or not prompt.strip():raise ValueError('Instruction is required')
        native=state14_to_canonical16(payload.get('state'))
        images=payload.get('images',{})
        batch={'image':{k:torch.from_numpy(_decode_rgb(images.get(c),c).copy()).permute(2,0,1)
                        for c,k in zip(CAMERAS,IMAGE_KEYS)},
               'state':torch.from_numpy(normalize16(native,self.stats['observation.state'])), 'prompt':[prompt]}
        ims,masks,_=prepare_images(self.cfg,self.processor.image_processor,batch,use_depth_align=False)
        state=prepare_state(self.cfg,batch);tokens,token_masks=prepare_language(self.cfg,self.tokenizer,batch)
        started=time.monotonic()
        with torch.inference_mode():
            output=self.policy.model.sample_actions(ims.unsqueeze(0).to(self.device,dtype=torch.bfloat16),
                masks.unsqueeze(0).to(self.device),tokens.unsqueeze(0).to(self.device),
                token_masks.unsqueeze(0).to(self.device),state.unsqueeze(0).to(self.device,dtype=torch.bfloat16),
                vlm_causal=bool(getattr(self.cfg,'vlm_causal',False)))
        normalized=output.squeeze(0).float().cpu().numpy()
        actions,details=decode_actions(normalized,payload['state'],self.stats['action'])
        self.last_prediction_metadata={**details,'inputPrompt':prompt,'modelPrompt':'<bos>'+prompt+'\n',
            'normalizedOutput':normalized.tolist(),'inferenceSeconds':time.monotonic()-started,
            'normalizationSha256':self.metadata['normalization_sha256'],'weightLoad':self.weight_load,
            'stateSource':'fresh measured puppet joints; no accumulation of predicted states'}
        return actions
