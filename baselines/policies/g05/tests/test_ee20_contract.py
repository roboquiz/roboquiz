import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation
from benchmark2027_data import rot6d_to_matrix,ee20_to_robodojo,mask_ar_labels
from benchmark2027_qualify import mask_contract


def test_flow_mask_poisoning_and_ar_receptive_field():
    checks=mask_contract()
    assert checks.pop("all_invalid_loss")==0
    assert all(checks.values())


def test_column_major_gram_schmidt_wxyz_random_rotations():
    r=Rotation.random(17,random_state=7)
    mat=r.as_matrix();value=np.concatenate((mat[:,:,0]*3,mat[:,:,1]+mat[:,:,0]*.3),-1)
    fixed=rot6d_to_matrix(value)
    np.testing.assert_allclose(fixed,mat,atol=1e-14)
    action=np.zeros((17,20));action[:,3:9]=value;action[:,13:19]=value
    packet=ee20_to_robodojo(action)
    restored=Rotation.from_quat(packet[:,[4,5,6,3]]).as_matrix()
    np.testing.assert_allclose(restored,mat,atol=1e-6)
    assert packet.shape==(17,16)


def test_degenerate_rotation_refuses_execution():
    with pytest.raises(ValueError):rot6d_to_matrix(np.zeros(6))
    with pytest.raises(ValueError):rot6d_to_matrix(np.array([1,0,0,2,0,0]))


def test_ar_mask_preserves_all_valid_labels_and_masks_terminal_chunk():
    labels=torch.arange(36).reshape(3,12)
    pad=torch.zeros(3,32,dtype=torch.bool);pad[1,-1]=True;pad[2]=True
    out=mask_ar_labels(labels,pad)
    assert torch.equal(out[0],labels[0]) and (out[1:]==-100).all()


def test_model_only_tied_weights_strict_roundtrip(tmp_path):
    from benchmark2027_checkpoint import export_weights,read_weights
    class Tied(torch.nn.Module):
        def __init__(self):
            super().__init__();self.a=torch.nn.Linear(5,4,bias=False);self.b=torch.nn.Linear(5,4,bias=False)
            self.b.weight=self.a.weight
    original=Tied();target=Tied();path=tmp_path/'model.safetensors'
    aliases=export_weights(original,path)
    assert aliases=={'b.weight':'a.weight'}
    target.load_state_dict(read_weights(target,path),strict=True)
    assert target.a.weight is target.b.weight
    x=torch.randn(2,5)
    torch.testing.assert_close(target.a(x),original.a(x),atol=0,rtol=0)
