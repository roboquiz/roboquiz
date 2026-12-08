"""CPU contracts for the queued joint14 launcher; never initialize CUDA/trainer."""
import torch
import pytest
from omegaconf import OmegaConf
from benchmark2027_joint14 import ACTIVE_INTERNAL_DIMS
from benchmark2027_joint14_gpu import config,assert_joint_batch
from benchmark2027_train import compose_config,validate_contract


def test_authorized_launch_preserves_review_scientific_fields(monkeypatch):
    monkeypatch.setenv('WORLD_SIZE','8');monkeypatch.setenv('G05_TARGET_GLOBAL_BATCH','128')
    monkeypatch.setenv('G05_TASK_PROFILE','benchmark2027_joint14_mix24_fm_only_100k_single8')
    actual=config(8);review=compose_config(profile='benchmark2027_joint14_mix24_fm_only_100k_single8')
    for key in ['data','model','tokenizer','seed','checkpointing_steps']:
        a,b=actual[key],review[key]
        assert (OmegaConf.to_container(a,resolve=True)==OmegaConf.to_container(b,resolve=True)) if OmegaConf.is_config(a) else a==b
    assert not review.benchmark2027_training_draft.formal_training_authorized
    assert actual.benchmark2027_training_draft.formal_training_authorized
    info=validate_contract(actual)
    assert info['action_dim']==14 and info['global_batch']==128 and not info['training_started']


def test_preflight_checks_exact_joint_slots_and_terminal_masks():
    pad=torch.ones(2,27,dtype=torch.bool);pad[:,list(ACTIVE_INTERNAL_DIMS)]=False
    time=torch.zeros(2,32,dtype=torch.bool);time[1,20:]=True
    action=torch.zeros(2,32,27);action[0,:,list(ACTIVE_INTERNAL_DIMS)]=1
    batch=dict(action=action,action_dim_is_pad=pad,action_is_pad=time)
    assert_joint_batch(batch,2)
    action[0,0,6]=1
    with pytest.raises(AssertionError):assert_joint_batch(batch,2)
    action[0,0,6]=0;action[1,31,0]=1
    with pytest.raises(AssertionError):assert_joint_batch(batch,2)


def test_native_positional_dataset_processor_interface():
    from benchmark2027_joint14 import Joint14Dataset
    cfg=compose_config(profile='benchmark2027_joint14_mix24_fm_only_100k_single8')
    sentinel=object()
    ds=Joint14Dataset(cfg.data.root,sentinel)
    assert ds.processor is sentinel
    row,action,mask,language,_=ds.raw(0)
    assert action.shape==mask.shape==(32,14) and language
    assert len(row['observation.joint'])==14
    named=Joint14Dataset(root=cfg.data.root,processor=sentinel)
    assert named.processor is sentinel and len(named)==len(ds)
