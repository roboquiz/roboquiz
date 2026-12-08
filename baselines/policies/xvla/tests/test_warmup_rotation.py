"""CPU checks for actual LR updates and the pretrained coordinate boundary."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from benchmark2027_data import (
    COLUMN_TO_MODEL,LEGACY_ROTATION_LAYOUT,MODEL_ROTATION_LAYOUT,
    EE20Normalizer,EE20Processor,ee20_to_robodojo,
    from_model_layout,rotation_layout_from_contract,to_model_layout,
)
from xvla.train import get_args_parser,update_group_lrs


def test_warmup_updates_real_optimizer_groups_without_cosine():
    groups=[{'name':n,'params':[torch.nn.Parameter(torch.ones(()))]}
            for n in ('vlm','transformer_core','soft_prompts','action_heads')]
    optim=torch.optim.AdamW(groups)
    args=SimpleNamespace(learning_rate=1e-4,learning_coef=.1,freeze_steps=1000,
                         warmup_steps=1000,iters=100000,use_lr_warmup=True,
                         use_cosine_decay=False,min_lr_ratio=.1)
    base=np.array([1e-5,1e-4,1e-5,1e-4])
    for step in (0,999):
        update_group_lrs(optim,step,args)
        np.testing.assert_allclose([g['lr'] for g in optim.param_groups],[0,0,1e-5,1e-4])
    for step,ratio in [(1000,0),(1001,.001),(1500,.5),(1999,.999),(2000,1),(50000,1),(99999,1)]:
        update_group_lrs(optim,step,args)
        np.testing.assert_allclose([g['lr'] for g in optim.param_groups],base*ratio)
    parsed=get_args_parser().parse_args(['--models','unused','--train_metas_path','unused',
                                        '--use_lr_warmup','--warmup_steps','1000'])
    assert parsed.use_lr_warmup and not parsed.use_cosine_decay


def test_rotation_matches_official_column_selection_not_matrix_rows():
    matrices=Rotation.random(128,random_state=17).as_matrix()
    external=np.zeros((128,20),dtype=np.float32)
    columns=np.concatenate([matrices[:,:,0],matrices[:,:,1]],axis=-1)
    external[:,3:9]=columns;external[:,13:19]=columns
    packed=to_model_layout(external)
    official=matrices[:,:,:2].reshape(-1,6)
    np.testing.assert_allclose(packed[:,3:9],official,atol=3e-8)
    np.testing.assert_allclose(packed[:,13:19],official,atol=3e-8)
    assert not np.allclose(packed[:,3:9],matrices[:,:2,:].reshape(-1,6))
    np.testing.assert_array_equal(from_model_layout(packed),external)
    # Every one of the 20 slots has a distinct marker, so xyz/gripper preservation
    # and both arm permutations are checked independently of rotation symmetry.
    markers=np.arange(60).reshape(3,20)
    np.testing.assert_array_equal(from_model_layout(to_model_layout(markers)),markers)
    np.testing.assert_array_equal(to_model_layout(markers)[:,[0,1,2,9,10,11,12,19]],
                                  markers[:,[0,1,2,9,10,11,12,19]])


class NativeProcessorStub:
    def __call__(self,**kwargs):
        return {'input_ids':torch.zeros(1,50,dtype=torch.long),
                'image_input':torch.zeros(1,3,3,2,2),'image_mask':torch.ones(1,3,dtype=torch.bool)}

    def save_pretrained(self,directory):
        # Real processor/tokenizer round trip is checked separately by cpu_check.
        pass


def test_processor_normalization_mask_inverse_and_quaternion_boundary(tmp_path):
    offset=np.linspace(-.4,.4,20,dtype=np.float32);scale=np.linspace(.5,2.,20,dtype=np.float32)
    offset[np.r_[3:9,13:19]]=0;scale[np.r_[3:9,13:19]]=1
    stats={k:{'q01':(-np.ones(20)).tolist(),'q99':np.ones(20).tolist(),
              'offset':offset.tolist(),'scale':scale.tolist()} for k in ('action','observation.state')}
    stats_path=tmp_path/'stats.json';stats_path.write_text(json.dumps(stats))
    norm=EE20Normalizer(stats_path)
    processor=EE20Processor(NativeProcessorStub(),norm)
    matrix=Rotation.from_euler('xyz',[.27,-.46,.83]).as_matrix()
    physical=np.linspace(-.2,.6,20,dtype=np.float32)
    physical[3:9]=np.r_[matrix[:,0],matrix[:,1]];physical[13:19]=physical[3:9]
    physical[[9,19]]=[.2,.8]
    action=np.tile(physical,(3,1));mask=np.ones((3,20),dtype=bool)
    mask[1,4]=False;mask[2]=False
    poison=action.copy();poison[~mask]=np.nan
    images=[np.zeros((2,2,3),dtype=np.uint8)]*3
    sample=processor(images,physical,'move the block',poison,mask)
    np.testing.assert_allclose(sample['proprio'],norm.normalize(physical,'observation.state')[COLUMN_TO_MODEL])
    expected=np.where(mask,norm.normalize(np.where(mask,poison,0),'action'),0)
    np.testing.assert_array_equal(sample['action'],expected[:,COLUMN_TO_MODEL])
    np.testing.assert_array_equal(sample['action_mask'],mask[:,COLUMN_TO_MODEL])
    np.testing.assert_array_equal(sample['action_gripper_target'],np.where(mask[:,[9,19]],action[:,[9,19]],0))
    assert torch.isfinite(sample['action']).all()
    generated=to_model_layout(norm.normalize(action,'action'))
    generated[:,[9,19]]=action[:,[9,19]]  # Native generated grippers are already sigmoid01.
    recovered=processor.physical_actions(generated)
    np.testing.assert_allclose(recovered,action,atol=1e-7)
    packet=ee20_to_robodojo(recovered)
    np.testing.assert_allclose(Rotation.from_quat(packet[:,[4,5,6,3]]).as_matrix(),
                               np.broadcast_to(matrix,(3,3,3)),atol=1e-6)
    target=tmp_path/'export';target.mkdir();processor.save_pretrained(target)
    contract=json.loads((target/'ee20_contract.json').read_text())
    assert contract['rotation_contract_version']==2
    assert rotation_layout_from_contract(contract)==MODEL_ROTATION_LAYOUT


def test_old_checkpoint_layout_is_explicitly_preserved():
    assert rotation_layout_from_contract({})==LEGACY_ROTATION_LAYOUT
    value=np.arange(20)
    np.testing.assert_array_equal(to_model_layout(value,LEGACY_ROTATION_LAYOUT),value)
    np.testing.assert_array_equal(from_model_layout(value,LEGACY_ROTATION_LAYOUT),value)
    with pytest.raises(ValueError):rotation_layout_from_contract({'rotation_contract_version':2})
    with pytest.raises(ValueError):rotation_layout_from_contract({'rotation_contract_version':3})
    with pytest.raises(ValueError):to_model_layout(np.zeros(16))


def test_fixed_noise_flow_and_loss_preserved_under_consistent_permutation():
    rng=np.random.default_rng(42)
    target=rng.normal(size=(2,30,20));noise=rng.normal(size=target.shape)
    prediction=rng.normal(size=target.shape);mask=rng.random(size=target.shape)>.2
    t=.37
    np.testing.assert_allclose(to_model_layout((1-t)*noise+t*target),
                               (1-t)*to_model_layout(noise)+t*to_model_layout(target))
    old=np.where(mask,(prediction-target)**2,0).sum()
    new=np.where(to_model_layout(mask),(to_model_layout(prediction)-to_model_layout(target))**2,0).sum()
    np.testing.assert_allclose(old,new)
