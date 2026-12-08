"""Scientific contract tests; intentionally no pretrained/GPU claim."""
import numpy as np
import pytest
import torch
import torch.nn as nn
from xvla.models.action_hub import EE6DActionSpace
from xvla.models.modeling_xvla import XVLA
from benchmark2027_data import action_chunk,rot6d_to_matrix,ee20_to_robodojo


def test_masked_loss_matches_native_when_valid():
    space=EE6DActionSpace()
    pred=torch.randn(2,4,20,requires_grad=True);target=torch.randn_like(pred)
    target=target.detach();target[...,[9,19]]=torch.rand(2,4,2)
    before=space.compute_loss(pred,target)
    after=space.compute_loss(pred,target,torch.ones_like(pred,dtype=torch.bool),target[...,[9,19]])
    for key in before:torch.testing.assert_close(before[key],after[key])


def test_mask_nan_empty_and_gradient():
    space=EE6DActionSpace()
    pred=torch.randn(2,4,20,requires_grad=True);target=torch.rand_like(pred)
    mask=torch.ones_like(pred,dtype=torch.bool);mask[:,2:]=False
    grip=target[...,[9,19]]
    ref=space.compute_loss(pred,target,mask,grip)
    poison=target.clone();poison[~mask]=float('nan')
    got=space.compute_loss(pred,poison,mask,grip)
    for key in ref:torch.testing.assert_close(got[key],ref[key])
    sum(got.values()).backward();assert (pred.grad[~mask]==0).all()
    empty=space.compute_loss(pred,poison,torch.zeros_like(mask),torch.full_like(grip,float('nan')))
    assert sum(empty.values()).item()==0


def test_native_forward_sanitizes_before_noise_and_attention():
    m=XVLA.__new__(XVLA);nn.Module.__init__(m)
    m.action_mode='ee6d';m.action_space=EE6DActionSpace()
    m.forward_vlm=lambda *args:{}
    class Capture(nn.Module):
        def forward(self,**kwargs):self.noisy=kwargs['action_with_noise'].clone();return self.noisy
    m.transformer=Capture()
    action=torch.rand(2,4,20);mask=torch.ones_like(action,dtype=torch.bool);mask[:,2:]=False
    args=dict(input_ids=torch.zeros(2,3,dtype=torch.long),image_input=torch.zeros(2,3,3,2,2),
        image_mask=torch.ones(2,3,dtype=torch.bool),domain_id=torch.zeros(2,dtype=torch.long),
        proprio=torch.rand(2,20),action=action,action_mask=mask,action_gripper_target=action[...,[9,19]])
    torch.manual_seed(71);before=m(**args);clean=m.transformer.noisy.clone()
    action=action.clone();action[~mask]=float('nan');args['action']=action
    torch.manual_seed(71);after=m(**args)
    assert torch.isfinite(m.transformer.noisy).all()
    assert (m.transformer.noisy[~mask]==0).all()
    torch.testing.assert_close(clean,m.transformer.noisy)
    for key in before:torch.testing.assert_close(before[key],after[key])


def test_terminal_and_exclusive_boundary():
    import pyarrow as pa
    raw=np.ones((3,20),dtype=np.float32)
    raw[-1]=np.nan
    table=pa.table({'action':raw.tolist(),'supervision.ee_valid':[True,False,True],
                    'source.terminal_padding':[False,False,True]})
    action,mask=action_chunk(table,0,5)
    assert mask[0].all() and not mask[1:].any()
    assert np.isfinite(action).all() and (action[1:]==0).all()
    end,endmask=action_chunk(table,2,30)
    assert not endmask.any() and not end.any()


def test_column_major_bridge_and_degeneracy():
    from scipy.spatial.transform import Rotation
    matrix=Rotation.from_euler('xyz',[[.3,-.4,.2],[-.2,.1,.7]]).as_matrix()
    columns=np.concatenate([matrix[:,:,0],matrix[:,:,1]],axis=-1)
    np.testing.assert_allclose(rot6d_to_matrix(columns),matrix,atol=1e-7)
    target=np.zeros((2,20),dtype=np.float32)
    target[:,3:9]=columns;target[:,13:19]=columns;target[:,[9,19]]=.7
    packet=ee20_to_robodojo(target)
    q=packet[:,3:7][:,[1,2,3,0]]
    np.testing.assert_allclose(Rotation.from_quat(q).as_matrix(),matrix,atol=1e-6)
    assert packet.shape==(2,16)
    with pytest.raises(ValueError):rot6d_to_matrix(np.zeros(6))


def test_gripper_bce_rejects_normalized_target():
    target=torch.ones(1,3,20);mask=torch.ones_like(target,dtype=torch.bool)
    with pytest.raises(ValueError):EE6DActionSpace().compute_loss(target,target,mask,torch.full((1,3,2),-1.))


def test_distributed_sampler_disjoint_and_advances_epoch():
    from torch.utils.data import DistributedSampler
    population=list(range(101))
    ranks=[DistributedSampler(population,num_replicas=2,rank=r,shuffle=True,seed=0,drop_last=True) for r in (0,1)]
    first=[list(s) for s in ranks]
    assert not set(first[0]) & set(first[1])
    for s in ranks:s.set_epoch(1)
    assert first[0]!=list(ranks[0])


def test_native_group_schedule_preserved():
    from types import SimpleNamespace
    from xvla.train import update_group_lrs
    groups=[{'name':n,'params':[torch.nn.Parameter(torch.ones(()))]} for n in ('vlm','transformer_core','soft_prompts','action_heads')]
    optim=torch.optim.AdamW(groups)
    args=SimpleNamespace(learning_rate=1e-4,learning_coef=.1,freeze_steps=1000,warmup_steps=2000,iters=100000,use_cosine_decay=False,min_lr_ratio=.1)
    update_group_lrs(optim,0,args)
    assert [g['lr'] for g in optim.param_groups]==[0.,0.,1e-5,1e-4]
    update_group_lrs(optim,1000,args)
    assert [g['lr'] for g in optim.param_groups]==[1e-5,1e-4,1e-5,1e-4]


def test_sdk_mask_combines_valid_dimensions_terminal_and_boundary():
    import pyarrow as pa
    raw=np.ones((3,20),dtype=np.float32);raw[1,4]=np.nan;raw[2]=np.nan
    dim=np.ones((3,20),dtype=bool);dim[1,4]=False
    t=pa.table({'action':raw.tolist(),'action_valid':[True,True,False],
                'action.mask':dim.tolist(),'source.terminal_padding':[False,False,True]})
    a,m=action_chunk(t,0,5)
    assert m[0].all() and m[1].sum()==19 and not m[2:].any()
    assert np.isfinite(a).all() and a[1,4]==0
