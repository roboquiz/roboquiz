"""Real mix24 joint14 policy contract checks; CPU only."""
import dataclasses
import json
import types
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from openpi import transforms
from openpi.models import ee20_masking, model as model_lib
from openpi.policies import joint14_policy, policy_config
from openpi.training import config, data_loader, model_only

ROOT=Path(joint14_policy.DATASET)


def profile():
    return config.get_config("pi05_joint14_mix24_sdk_v1")


def test_joint14_recipe_and_population_stats():
    c=profile()
    assert c.batch_size==256 and c.num_train_steps==60000 and c.seed==0
    assert c.ema_decay==0.99 and c.save_interval==5000 and c.model_only_checkpoints
    assert c.model.physical_action_dim==14 and c.model.action_dim==32
    assert c.model.action_horizon==50 and c.model.max_token_len==256
    assert c.model.strict_action_mask and c.model.image_augmentation
    assert c.weight_loader.params_path=="./data/public"
    d=c.data.create(c.assets_dirs,c.model)
    assert d.action_sequence_keys==joint14_policy.SEQUENCE_KEYS
    assert d.norm_stats["state"].mean.shape==(14,)
    assert d.norm_stats["actions"].mean.shape==(14,)
    assert not d.use_quantile_norm
    source=json.loads(Path(joint14_policy.STATS).read_text())
    assert source["valid_action_rows"]==1436655
    assert source["frames"]==1437987


def test_real_joint14_loader_delta_processor_and_inverse():
    c=profile();d=c.data.create(c.assets_dirs,c.model)
    raw=data_loader.create_torch_dataset(d,50,c.model)
    transformed=data_loader.transform_dataset(raw,d)
    first=0
    final=int(raw.meta.episodes[0]["dataset_to_index"])-1
    for index in (first,final):
        sample=raw[index]
        result=transformed[index]
        assert result["state"].shape==(32,)
        assert result["actions"].shape==(50,32)
        assert result["action_loss_mask"].shape==(50,32)
        assert result["tokenized_prompt"].shape==(256,)
        assert result["image"]["base_0_rgb"].shape==(224,224,3)
        valid=(np.asarray(sample["action.joint_valid"]).reshape(-1).astype(bool)
               & np.asarray(sample["action_valid"]).reshape(-1).astype(bool)
               & ~np.asarray(sample["source.terminal_padding"]).reshape(-1).astype(bool)
               & ~np.asarray(sample["action.joint_is_pad"]).reshape(-1).astype(bool))
        np.testing.assert_array_equal(result["action_loss_mask"][:,:14],
                                      np.broadcast_to(valid[:,None],(50,14)))
        assert not result["action_loss_mask"][:,14:].any()
        assert (result["actions"][~result["action_loss_mask"]]==0).all()
        if valid[0]:
            state=np.asarray(sample["observation.joint"])
            target=np.asarray(sample["action.joint"])[0]
            delta=target.copy()
            delta[:6]-=state[:6];delta[7:13]-=state[7:13]
            expected=(delta-d.norm_stats["actions"].mean)/(d.norm_stats["actions"].std+1e-6)
            np.testing.assert_allclose(result["actions"][0,:14],expected,rtol=2e-5,atol=2e-5)
            restored=transforms.Unnormalize(d.norm_stats,epsilon=1e-6)(
                {"state":result["state"].copy(),"actions":result["actions"][:1].copy()})
            restored=transforms.AbsoluteActions(joint14_policy.DELTA_MASK)(restored)
            restored=joint14_policy.Joint14Outputs()(restored)
            np.testing.assert_allclose(restored["actions"][0],target,rtol=2e-5,atol=2e-5)
    assert not transformed[final]["action_loss_mask"][1:].any()


def test_joint14_strict_mask_removes_invalid_and_padding():
    actions=jnp.arange(2*50*32,dtype=jnp.float32).reshape(2,50,32)/100
    valid=jnp.broadcast_to(
        (jnp.arange(50)[None,:,None]<20)&(jnp.arange(32)[None,None,:]<14),
        actions.shape)
    bad=jnp.where(valid,actions,jnp.nan)
    clean,noise,mask=ee20_masking.sanitize_training(
        bad,jnp.where(valid,jnp.ones_like(actions),jnp.inf),valid,14)
    assert np.isfinite(np.asarray(clean)).all()
    assert np.isfinite(np.asarray(noise)).all()
    assert not np.asarray(mask[...,14:]).any()
    fn=jax.jit(lambda x:ee20_masking.masked_flow_loss(x,noise-clean,mask).mean())
    grad=jax.grad(fn)(jnp.zeros_like(actions))
    assert (np.asarray(grad)[~np.asarray(mask)]==0).all()



class TinyJoint(model_lib.BaseModel):
    def __init__(self):
        super().__init__(action_dim=32,action_horizon=50,max_token_len=256)
        self.gain=nnx.Param(jnp.array([0.25],dtype=jnp.float32))
    def compute_loss(self,rng,obs,actions,train=False):
        return jnp.zeros(actions.shape[:2])
    def sample_actions(self,rng,obs,**kwargs):
        return jnp.ones((obs.state.shape[0],50,32),jnp.float32)*self.gain.value[0]


@dataclasses.dataclass(frozen=True)
class TinyJointConfig(model_lib.BaseModelConfig):
    action_dim: int=32
    action_horizon: int=50
    max_token_len: int=256
    strict_action_mask: bool=True
    physical_action_dim: int=14
    image_augmentation: bool=True
    @property
    def model_type(self):
        return model_lib.ModelType.PI05
    def create(self,rng):
        return TinyJoint()
    def inputs_spec(self,*,batch_size=1):
        return profile().model.inputs_spec(batch_size=batch_size)


def test_joint14_model_only_ema_export_reload_and_exact_processor(tmp_path):
    tiny=TinyJoint()
    ema=TinyJoint()
    ema.gain.value=ema.gain.value+jnp.array(.5)
    state=types.SimpleNamespace(
        params=nnx.state(tiny),ema_params=nnx.state(ema),
        opt_state={"NEVER_SERIALIZE_OPTIMIZER":jnp.ones(100)})
    c=dataclasses.replace(profile(),model=TinyJointConfig())
    d=c.data.create(c.assets_dirs,c.model)
    source=tmp_path/"source.tar"
    source.write_bytes(b"joint14 CPU contract snapshot")
    c=dataclasses.replace(c,exp_name="joint14_cpu_fixture",
                          checkpoint_dir_override=str(tmp_path/"checkpoints"),
                          model_only_runtime_cache=str(tmp_path/"runtime"),
                          source_snapshot=str(source))
    loader=types.SimpleNamespace(data_config=lambda:d)
    model_only.save_model_only(state,loader,c,5000)
    saved=tmp_path/"checkpoints/005000"
    manifest=json.loads((saved/"checkpoint_manifest.json").read_text())
    processor=json.loads((saved/"processor_config.json").read_text())
    assert manifest["exported_parameter_set"]=="ema" and manifest["ema_decay"]==.99
    assert manifest["optimizer_resume_supported"] is False
    assert processor["format"]=="benchmark2027_joint14_processor_v1"
    assert processor["physical_action_dim"]==14
    assert processor["training_transform"].startswith("12_joint")
    assert not (tmp_path/"runtime/model_export_005000").exists()
    assert not any(x in str(f) for f in saved.rglob("*") for x in
                   ("training_state","optimizer","pytorch_model_fsdp","ocdbt"))
    restored=model_lib.restore_params(saved/"params",restore_type=np.ndarray)
    np.testing.assert_array_equal(restored["gain"],ema.gain.value)
    frozen=dataclasses.replace(c.data,
        assets=config.AssetsConfig(assets_dir=str(saved/"assets"),
                                   asset_id="benchmark2027_joint14_mix24_sdk"),
        tokenizer_path=str(saved/"tokenizer"))
    native=policy_config.create_trained_policy(dataclasses.replace(c,data=frozen),saved)
    obs={"state":np.asarray(d.norm_stats["state"].mean,dtype=np.float32),
         "images":{key:np.zeros((224,224,3),np.uint8) for key in
                   ("cam_high","cam_left_wrist","cam_right_wrist")},
         "prompt":"pick up object"}
    first=native.infer(obs)["actions"]
    second=native.infer(obs)["actions"]
    assert first.shape==(50,14)
    np.testing.assert_array_equal(first,second)
    wrong=dict(processor,physical_action_dim=20)
    (saved/"processor_config.json").write_text(json.dumps(wrong))
    with pytest.raises(ValueError,match="processor/profile"):
        policy_config.create_trained_policy(dataclasses.replace(c,data=frozen),saved)
