"""Reconstruct pinned AnyPos architecture; restore every trained tensor unchanged.

The upstream constructor unconditionally fetches pretrained DINO weights.
They are redundant for an inference checkpoint containing backbone and head.
Only that constructor is scoped to config-only initialization; upstream files,
forward/preprocessing/formulas, and the complete final state remain unchanged.
"""
import sys
from pathlib import Path
from unittest.mock import patch
from .ctrlworld_eval_v1.common import read,ref,sha

def load_anypos(c):
    import torch
    import transformers
    from transformers import Dinov2WithRegistersModel,Dinov2WithRegistersConfig
    sys.path.insert(0,c['anypos_upstream'])
    from idm.idm import IDM
    repo=Path(__file__).resolve().parents[2]
    manifest=read(repo/'configs/assets/anypos_v4_frozen_constructor_v1.json')
    config=repo/manifest['config_file'];assert sha(config)==manifest['config_sha256']
    spec=Dinov2WithRegistersConfig.from_json_file(str(config))
    state=torch.load(c['anypos_checkpoint'],map_location='cpu',weights_only=False)['model_state_dict']
    assert any(k.startswith('model.dino_model.') for k in state),'Requires complete trained backbone, not head-only weights'
    with patch.object(Dinov2WithRegistersModel,'from_pretrained',side_effect=lambda *a,**k:Dinov2WithRegistersModel(spec)):
        net=IDM(model_name='dino',dinov2_name=c.get('anypos_dino_source','pinned-config-only-full-state-restore'),freeze_dinov2=False,output_dim=18)
    report=net.load_state_dict(state,strict=True)
    actual=net.state_dict()
    assert set(actual)==set(state)
    assert all(actual[k].dtype==v.dtype and torch.equal(actual[k],v) for k,v in state.items())
    audit={'load':'PASS','strict':str(report),'all_parameters_and_persistent_buffers_tensor_equal':True,'N_tensors':len(state),'N_backbone_tensors':sum(k.startswith('model.dino_model.') for k in state),'architecture_config':ref(config),'upstream_config_commit':manifest['upstream_commit'],'weights_source':'complete original frozen AnyPos final.pt only','checkpoint_sha256':c['anypos_sha256'],'external_backbone_weights_loaded':False,'third_party_modified':False,'Torch':torch.__version__,'transformers':transformers.__version__}
    return net,audit
