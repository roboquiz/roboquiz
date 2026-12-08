import copy
import json
import numpy as np
import pyarrow as pa
import pytest
import torch
from hydra.utils import instantiate
from benchmark2027_data import action_chunk
from benchmark2027_joint14 import (Joint14Dataset, Joint14Normalizer, split_parts,
    ACTIVE_INTERNAL_DIMS, STATS_PATH, STATS_SHA, PARTS, VALID_COLUMNS, PAD_COLUMNS)
from benchmark2027_train import compose_config, validate_contract


def test_absolute_source_and_joint_validity_do_not_read_ee20_or_shift_again():
    raw = np.arange(56, dtype=np.float32).reshape(4,14)
    raw[1:] = np.nan
    table = pa.table({"action.joint":raw.tolist(),"action":np.full((4,20),999.).tolist(),
        "action_valid":[True,True,True,True], "action.joint_valid":[True,False,True,True],
        "source.terminal_padding":[False,False,True,False],
        "action.joint_is_pad":[False,False,False,True]})
    a, mask = action_chunk(table,0,6,VALID_COLUMNS,"action.joint",PAD_COLUMNS)
    np.testing.assert_array_equal(a[0],raw[0])
    assert mask[0].all() and not mask[1:].any() and not a[1:].any()
    assert a.shape == (6,14) and np.isfinite(a).all()


def test_native_merger_noncontiguous_joint14_slots_and_inverse():
    cfg = compose_config();merger = instantiate(cfg.model.processor.action_state_merger)
    # The native processor normally sets these from shape_meta.
    merger.action_meta = cfg.model.processor.shape_meta.action
    merger.state_meta = cfg.model.processor.shape_meta.state
    value = torch.arange(28,dtype=torch.float32).reshape(2,14)
    result = merger.forward(dict(action=split_parts(value), state=split_parts(value[:1])))
    assert result['action'].shape == (2,27)
    assert (~result['action_dim_is_pad']).nonzero().flatten().tolist() == list(ACTIVE_INTERNAL_DIMS)
    assert result['action_dim_is_pad'].sum() == 13
    torch.testing.assert_close(result['action'][:,list(ACTIVE_INTERNAL_DIMS)],value)
    assert not result['action'][:,result['action_dim_is_pad']].any()
    inverse = merger.backward(result)['action']
    torch.testing.assert_close(torch.cat([inverse[k] for k in PARTS],-1),value)


def test_absolute_normalization_roundtrip_and_reject_internal_first14():
    norm = Joint14Normalizer(STATS_PATH,STATS_SHA)
    value=np.arange(42,dtype=np.float32).reshape(3,14)/10
    np.testing.assert_allclose(norm.denormalize(norm.normalize(value)),value,atol=1e-6)
    with pytest.raises(ValueError): norm.normalize(np.zeros(27))
    with pytest.raises(ValueError): split_parts(torch.zeros(20))
    with pytest.raises(ValueError): Joint14Normalizer(STATS_PATH,'wrong')
    assert norm.stats['relative_actions'] is False


def test_joint_profile_cannot_reuse_ee20_gate_or_launch_by_default(tmp_path, monkeypatch):
    cfg=compose_config(); report=validate_contract(cfg)
    assert report['action_dim']==14 and report['internal_dim']==27
    assert report['formal_launch_blocked'] and not report['training_started']
    assert cfg.model.processor.action_state_transforms is None
    assert cfg.model.model_arch.checkpoint_action_expert
    assert cfg.model.batch_size==8 and cfg.model.grad_accumulation_steps==2
    assert cfg.benchmark2027_joint14 and not cfg.benchmark2027_ee20
    with pytest.raises(ValueError): validate_contract(cfg,formal=True)
    gate=tmp_path/'ee20_gate.json'
    gate.write_text(json.dumps(dict(status='PASS',dataset=cfg.data.root,
        normalization_sha256=STATS_SHA,action_representation='ee20_absolute_rot6d')))
    cfg.benchmark2027_training_draft.formal_training_authorized=True
    monkeypatch.setenv('G05_RUN_MODE','formal');monkeypatch.setenv('G05_CPU_GATE',str(gate))
    with pytest.raises(ValueError,match='not a joint14 qualification'):
        validate_contract(cfg,formal=True)
    legacy=compose_config(profile='benchmark2027_ee20_mix24_fm_only_100k_single8')
    assert validate_contract(legacy)['action_dim']==20


def test_checkpoint_contract_is_joint_and_preserves_resume_policy():
    from benchmark2027_checkpoint import bundle_action_contract
    cfg=compose_config();name,contract=bundle_action_contract(cfg,STATS_SHA)
    assert name=='joint14_contract.json' and contract['physical_dim']==14
    assert contract['relative_actions'] is False and contract['inactive_dimensions']==13
    assert cfg.checkpointing_steps==5000
    assert cfg.benchmark2027_training_draft.optimizer_resume_supported
    assert cfg.benchmark2027_training_draft.checkpoint_format=='native_training'


def test_27d_fm_mask_excludes_thirteen_inactive_dimensions_and_terminal():
    from g05.models.g05.helpers.fm_helper import FMHelper
    from omegaconf import OmegaConf
    h=FMHelper(OmegaConf.create(dict(time_convention='pi_convention',num_inference_steps=10,
        horizon_steps=4, action_dim=27, fm_weight=1., final_action_clip_value=None,
        flow_sig_min=.001,padding_action_weight=0.,zero_pad_action_target=True,
        joint_training=True,num_flow_samples=2,flow_sampling='beta',strict_valid_action=True)))
    dim=torch.ones(1,27,dtype=torch.bool);dim[:,list(ACTIVE_INTERNAL_DIMS)]=False
    time=torch.tensor([[False,False,True,True]])
    valid=~time[...,None]&~dim[:,None,:]
    pred=torch.where(valid,torch.ones(1,4,27),float('nan')).requires_grad_()
    target=torch.where(valid,torch.zeros_like(pred),float('nan'))
    loss=h.cal_fm_loss(pred,target,target,time,dim)
    assert torch.isfinite(loss)
    loss.backward();assert torch.isfinite(pred.grad).all() and not pred.grad[~valid].any()


def test_real_numeric_windows_and_native_processor():
    cfg=compose_config();ds=Joint14Dataset(cfg.data.root)
    assert len(ds)==1437987 and len(ds.episodes)==2400
    norm=Joint14Normalizer(STATS_PATH,STATS_SHA)
    for ep in ds.episodes[::100]:
        for idx in [ep['dataset_from_index'],ep['dataset_to_index']-1]:
            row,a,m,language,_=ds.raw(idx)
            assert a.shape==(32,14) and language and np.isfinite(a).all()
            np.testing.assert_array_equal(a[0],np.asarray(row['action.joint'],np.float32) if m[0].all() else np.zeros(14))
            n=norm.normalize(a);assert np.isfinite(n).all()
            assert not m[ep['dataset_to_index']-idx:].any()
    processor=instantiate(cfg.model.processor);processor.eval();ds.set_processor(processor)
    # Two real MP4 frames per view; no full video decode and no 3B/GPU model load.
    for index in [ds.episodes[0]['dataset_from_index'],ds.episodes[1500]['dataset_to_index']-1]:
        raw,a,mask,_,_=ds.raw(index)
        sample=ds[index]
        assert sample['action'].shape==(32,27) and sample['proprio'].shape==(1,27)
        assert sample['action_dim_is_pad'].sum()==13
        assert (~sample['action_dim_is_pad']).nonzero().flatten().tolist()==list(ACTIVE_INTERNAL_DIMS)
        valid=~sample['action_is_pad'][:,None]&~sample['action_dim_is_pad'][None]
        assert torch.isfinite(sample['action']).all() and not sample['action'][~valid].any()
        inv=processor.postprocess(dict(action=sample['action'][None],proprio=sample['proprio'][None]))['action']
        physical=torch.cat([inv[k] for k in PARTS],-1)[0].numpy()
        np.testing.assert_allclose(physical[mask.all(-1)],a[mask.all(-1)],atol=1e-6)
        assert sum(v.shape[-1] for v in inv.values())==14
        _,_,_,language,ep=ds.raw(index)
        observation=dict(images=ds.images(index-ep['dataset_from_index'],ep),
            state=split_parts(torch.tensor(raw['observation.joint'],dtype=torch.float32)[None]),
            state_is_pad=torch.zeros(1,dtype=torch.bool),image_is_pad=torch.zeros(1,dtype=torch.bool),
            idx=index,task=language,frequency=25.,embodiment='robodojo_joint14')
        request=processor.preprocess(observation)
        assert 'action' not in request
        assert (~request['action_dim_is_pad']).nonzero().flatten().tolist()==list(ACTIVE_INTERNAL_DIMS)
        obs=ds[index] # Same deterministic frozen images/transforms.
        torch.testing.assert_close(obs['action'],sample['action'],atol=0,rtol=0)
