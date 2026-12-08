"""Bounded CPU contract checks; never a 3B training/rollout qualification."""
import dataclasses
import importlib.util
import json
import os
from pathlib import Path
import types
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from transformers import AutoTokenizer

from openpi import transforms
from openpi.models import ee20_masking, model as model_lib, pi0, tokenizer
from openpi.policies import ee20_policy as ep, ee20_contract as geom
from openpi.policies.ee20_bridge import prepare_robodojo_chunk
from openpi.shared import normalize
from openpi.training import config, data_loader, model_only, utils

P = Path(__file__).resolve().parents[1]


def load_module(name, path):
    spec=importlib.util.spec_from_file_location(name,path)
    result=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def profile(population="official26"):
    return config.get_config("pi05_ee20_"+population)


def observation(batch=2):
    return model_lib.Observation(
        images={k: jnp.zeros((batch,224,224,3)) for k in model_lib.IMAGE_KEYS},
        image_masks={k: jnp.ones(batch,dtype=bool) for k in model_lib.IMAGE_KEYS},
        state=jnp.zeros((batch,32)),
        tokenized_prompt=jnp.zeros((batch,200),dtype=jnp.int32),
        tokenized_prompt_mask=jnp.ones((batch,200),dtype=bool),
        action_loss_mask=jnp.broadcast_to(
            (jnp.arange(50)[None,:,None]<27)&(jnp.arange(32)[None,None,:]<20),(batch,50,32)))


def test_profiles_science_and_base():
    for population in ("official26","curated25_v4"):
        c=profile(population)
        assert c.batch_size==256 and c.num_train_steps==60000 and c.seed==0
        assert c.ema_decay==0.99 and c.save_interval==5000 and c.keep_period==5000
        assert c.model.action_dim==32 and c.model.physical_action_dim==20
        assert c.model.action_horizon==50 and c.model.strict_action_mask
        assert c.model.image_augmentation and c.continuity_diagnostics
        assert c.weight_loader.params_path=="./data/public"
        assert c.model_only_checkpoints and not c.resume and not c.overwrite
        d=c.data.create(c.assets_dirs,c.model)
        assert d.normalization_epsilon==0 and not d.use_quantile_norm
        assert "DeltaActions" not in str(d)


def test_mask_jit_gradient_and_invalid_payload_invariance():
    valid=observation().action_loss_mask
    actions=jnp.arange(3200,dtype=jnp.float32).reshape(2,50,32)/100
    noise=jnp.ones_like(actions)
    clean,n,mask=ee20_masking.sanitize_training(
        jnp.where(valid,actions,jnp.nan),jnp.where(valid,noise,jnp.inf),valid,20)
    assert np.isfinite(clean).all() and np.isfinite(n).all()
    assert (np.asarray(clean)[~valid]==0).all()
    fn=jax.jit(lambda pred: ee20_masking.masked_flow_loss(pred,n-clean,mask).mean())
    pred=jnp.ones_like(actions)*.2
    expected=np.square(np.asarray(pred-(n-clean))[valid]).mean()
    np.testing.assert_allclose(fn(pred),expected,rtol=2e-6)
    gradient=jax.jit(jax.grad(fn))(pred)
    assert (np.asarray(gradient)[~valid]==0).all()
    empty=jnp.zeros_like(valid)
    assert ee20_masking.masked_flow_loss(pred,n,empty).mean()==0
    with pytest.raises(ValueError):
        ee20_masking.sanitize_training(actions,noise,None,20)


class Pi0Harness:
    """Run real Pi0 loss/sampler logic with a tiny identity attention stand-in."""
    compute_loss=pi0.Pi0.compute_loss
    sample_actions=pi0.Pi0.sample_actions
    action_dim=32
    action_horizon=50
    strict_action_mask=True
    physical_action_dim=20
    image_augmentation=False
    def __init__(self, gain=0.1):
        self.gain=gain
        self.PaliGemma=types.SimpleNamespace(llm=lambda tokens,**kwargs:(tokens,None))
    def embed_prefix(self,obs):
        b=obs.state.shape[0]
        return jnp.zeros((b,1,32)),jnp.ones((b,1),bool),jnp.zeros(1,bool)
    def embed_suffix(self,obs,x,time):
        # Cross-coordinate dependence makes unmasked invalid input detectable.
        x=x+0.001*x.sum(axis=-1,keepdims=True)
        return x,jnp.ones(x.shape[:2],bool),jnp.ones(x.shape[1],bool),None
    def action_out_proj(self,x):
        return self.gain*x


def test_real_pi0_loss_masks_before_noising(monkeypatch):
    monkeypatch.setattr(model_lib,"preprocess_observation",lambda rng,obs,**kwargs:obs)
    obs=observation()
    valid=obs.action_loss_mask
    clean=jnp.ones((2,50,32))*.3
    bad=jnp.where(valid,clean,jnp.nan)
    other=jnp.where(valid,clean,1e12)
    fn=jax.jit(lambda gain,a: Pi0Harness(gain).compute_loss(
        jax.random.key(3),obs,a,train=True,return_diagnostics=True))
    a,diag=fn(.1,bad)
    b,_=fn(.1,other)
    np.testing.assert_array_equal(a,b)
    assert all(np.isfinite(v) for v in diag.values())
    np.testing.assert_array_equal(jax.grad(lambda x:fn(x,bad)[0].mean())(.1),
                                  jax.grad(lambda x:fn(x,other)[0].mean())(.1))
    with pytest.raises(ValueError):
        Pi0Harness().compute_loss(jax.random.key(0),dataclasses.replace(obs,action_loss_mask=None),clean)


def test_real_pi0_sampler_masks_padding(monkeypatch):
    monkeypatch.setattr(model_lib,"preprocess_observation",lambda rng,obs,**kwargs:obs)
    obs=dataclasses.replace(observation(),action_loss_mask=None)
    noise=jnp.ones((2,50,32))*.2
    sample=jax.jit(lambda x:Pi0Harness().sample_actions(jax.random.key(1),obs,noise=x,num_steps=3))
    a=sample(noise)
    b=sample(noise.at[...,20:].set(1e9))
    np.testing.assert_array_equal(a,b)
    assert (np.asarray(a)[...,20:]==0).all()


def test_observation_mask_survives_native_preprocessing():
    original=observation()
    restored=model_lib.Observation.from_dict(original.to_dict())
    processed=model_lib.preprocess_observation(jax.random.key(0),restored,train=False)
    np.testing.assert_array_equal(processed.action_loss_mask, original.action_loss_mask)
    assert profile().model.inputs_spec()[0].action_loss_mask.shape==(1,50,32)


@pytest.mark.parametrize("population",["official26","curated25_v4"])
def test_real_native_dataset_processor_and_temporal_boundary(population):
    c=profile(population)
    d=c.data.create(c.assets_dirs,c.model)
    raw=data_loader.create_torch_dataset(d,50,c.model)
    # Real metadata + actual video decoder on start and terminal-adjacent rows.
    start=raw[0]
    end_index=int(raw.meta.episodes[0]["dataset_to_index"])-1
    transformed=data_loader.transform_dataset(raw,d)
    for index in (0,end_index):
        source=raw[index]
        output=transformed[index]
        assert output["state"].shape==(32,) and output["actions"].shape==(50,32)
        assert output["tokenized_prompt"].shape==(200,)
        assert output["action_loss_mask"].shape==(50,32)
        assert output["image"]["base_0_rgb"].shape==(224,224,3)
        assert isinstance(source["task"],str) and not source["task"].isdigit()
        # No extra next-frame shift: first chunk element is the current stored
        # corrected action, normalized with frozen affine statistics.
        expected=(np.asarray(source["action"])[0]-d.norm_stats["actions"].mean)/d.norm_stats["actions"].std
        if output["action_loss_mask"][0,0]:
            np.testing.assert_allclose(output["actions"][0,:20],expected,rtol=1e-6,atol=1e-6)
        assert np.isfinite(output["actions"]).all()
        assert (output["actions"][~output["action_loss_mask"]]==0).all()
        assert (output["state"][20:]==0).all()
    assert not transformed[end_index]["action_loss_mask"][1:].any()
    assert np.asarray(start["action"]).shape==(50,20)


def test_mix24_sdk_real_loader_processor_and_coordinate_mask():
    c=profile("mix24_sdk_v1")
    assert c.batch_size == 256 and c.num_train_steps == 60000
    assert c.model.max_token_len == 256 and c.ema_decay == 0.99
    d=c.data.create(c.assets_dirs,c.model)
    assert d.dataset_root == ep.DATASETS["mix24_sdk_v1"]
    assert d.action_sequence_keys == ep.MIX24_SEQUENCE_KEYS
    raw=data_loader.create_torch_dataset(d,50,c.model)
    transformed=data_loader.transform_dataset(raw,d)
    for index in (0,int(raw.meta.episodes[0]["dataset_to_index"])-1):
        source=raw[index]
        output=transformed[index]
        assert output["tokenized_prompt"].shape == (256,)
        assert output["image"]["base_0_rgb"].shape == (224,224,3)
        assert output["actions"].shape == (50,32)
        valid=(np.asarray(source["action_valid"]).reshape(-1).astype(bool)
               & ~np.asarray(source["source.terminal_padding"]).reshape(-1).astype(bool)
               & ~np.asarray(source["action_is_pad"]).reshape(-1).astype(bool))
        coordinates=np.asarray(source["action.mask"]).astype(bool)
        expected=valid[:,None]&coordinates
        np.testing.assert_array_equal(output["action_loss_mask"][:,:20],expected)
        assert not output["action_loss_mask"][:,20:].any()
        assert (output["actions"][~output["action_loss_mask"]]==0).all()
        first=np.asarray(source["action"])[0]
        if expected[0].any():
            normalized=(first-d.norm_stats["actions"].mean)/d.norm_stats["actions"].std
            np.testing.assert_allclose(output["actions"][0,:20][expected[0]],
                                       normalized[expected[0]],rtol=1e-6,atol=1e-6)
    assert not transformed[index]["action_loss_mask"][1:].any()


def test_affine_rotation_identity_and_roundtrip(tmp_path):
    c=profile()
    d=c.data.create(c.assets_dirs,c.model)
    values=np.arange(20,dtype=np.float32)/12-.8
    normalized=transforms.Normalize(d.norm_stats,epsilon=0)(
        {"state":values.copy(),"actions":values[None].copy()})
    np.testing.assert_array_equal(normalized["state"][list(ep.ROTATION_DIMS)],values[list(ep.ROTATION_DIMS)])
    restored=transforms.Unnormalize(d.norm_stats,epsilon=0)(normalized)
    np.testing.assert_allclose(restored["actions"][0],values,atol=1e-6)
    normalize.save(tmp_path,d.norm_stats)
    loaded=ep.validate_norm_stats(normalize.load(tmp_path))
    for key in loaded:
        assert loaded[key].mean.dtype==np.float32
        np.testing.assert_array_equal(loaded[key].std,d.norm_stats[key].std)


def test_tokenizer_previous_lerobot_contract():
    state=np.linspace(-.8,.8,20,dtype=np.float32)
    state=np.pad(state,(0,12))
    prompt="  Pick_up\nobject  "
    actual,mask=tokenizer.PaligemmaTokenizer(200,tokenizer_path=ep.TOKENIZER).tokenize(prompt,state)
    bins=np.digitize(state,np.linspace(-1,1,257)[:-1])-1
    text="Task: Pick up object, State: "+" ".join(map(str,bins))+";\nAction: "
    reference=AutoTokenizer.from_pretrained(ep.TOKENIZER,local_files_only=True)(
        [text],padding="max_length",padding_side="right",max_length=200,truncation=True,return_tensors="np")
    np.testing.assert_array_equal(actual,reference["input_ids"][0])
    np.testing.assert_array_equal(mask,reference["attention_mask"][0].astype(bool))


def test_bridge_roundtrip_and_frame_contract():
    quat=np.array([.9,.1,.2,.3],np.float32)
    quat/=np.linalg.norm(quat)
    rotation=geom.quaternion_wxyz_to_rot6d(quat)
    action=np.zeros((50,20),np.float32)
    action[:,3:9]=rotation
    action[:,13:19]=rotation
    action[:,9]=.25; action[:,19]=.75
    poses,audit=prepare_robodojo_chunk(action)
    assert poses.shape==(50,16)
    np.testing.assert_allclose(abs(poses[:,3:7]@quat),1,atol=2e-6)
    assert audit["frame"]=="environment-local world axes"
    assert audit["extra_action_shift"]==0 and audit["target_link"]=="link6"


def test_jax_process_sampler_disjoint_and_epoch_change(monkeypatch):
    dataset=[{"x":np.array([i],np.float32)} for i in range(16)]
    monkeypatch.setattr(data_loader,"create_torch_dataset",lambda *args:dataset)
    monkeypatch.setattr(data_loader,"transform_dataset",lambda ds,*args,**kwargs:ds)
    monkeypatch.setattr(jax,"process_count",lambda:2)
    samplers=[]
    for rank in range(2):
        monkeypatch.setattr(jax,"process_index",lambda rank=rank:rank)
        # Dummy loader captures the actual per-process sampler and batch size.
        with mock.patch.object(data_loader,"TorchDataLoader") as loader:
            data_loader.create_torch_data_loader(config.DataConfig(),profile().model,50,8,shuffle=True,seed=0)
            args=loader.call_args.kwargs
            assert args["local_batch_size"]==4
            samplers.append(args["sampler"])
    a,b=map(lambda s:list(s),samplers)
    assert not set(a)&set(b) and len(set(a)|set(b))==16
    samplers[0].set_epoch(1)
    assert list(samplers[0])!=a


class Tiny(model_lib.BaseModel):
    def __init__(self):
        super().__init__(action_dim=32,action_horizon=50,max_token_len=200)
        self.kernel=nnx.Param(jnp.arange(12,dtype=jnp.float32).reshape(3,4))
        self.bf=nnx.Param(jnp.array([.25,.5],dtype=jnp.bfloat16))
    def __call__(self,x):
        return x@self.kernel.value
    def compute_loss(self,rng,obs,actions,train=False):
        return jnp.zeros(actions.shape[:2])
    def sample_actions(self,rng,obs,**kwargs):
        action=jnp.zeros((obs.state.shape[0],50,32),jnp.float32)
        return action.at[...,jnp.array([3,7,13,17])].set(self.kernel.value[0,1])

@dataclasses.dataclass(frozen=True)
class TinyConfig(model_lib.BaseModelConfig):
    action_dim: int=32
    action_horizon: int=50
    max_token_len: int=200
    strict_action_mask: bool=True
    physical_action_dim: int=20
    image_augmentation: bool=True
    @property
    def model_type(self):
        return model_lib.ModelType.PI05
    def create(self,rng):
        return Tiny()
    def inputs_spec(self,*,batch_size=1):
        return profile().model.inputs_spec(batch_size=batch_size)



@pytest.mark.parametrize("ema_enabled", [False, True])
def test_model_only_native_orbax_export_reload_and_no_optimizer(tmp_path,ema_enabled):
    tiny=Tiny()
    ema=Tiny()
    ema.kernel.value=ema.kernel.value+3
    ema.bf.value=ema.bf.value+jnp.bfloat16(.5)
    expected=ema if ema_enabled else tiny
    raw_kernel=np.asarray(tiny.kernel.value).copy()
    state=types.SimpleNamespace(params=nnx.state(tiny),
                                ema_params=nnx.state(ema) if ema_enabled else None,
                                opt_state={"NEVER_SERIALIZE_OPTIMIZER":jnp.ones(100)})
    c=dataclasses.replace(profile(),model=TinyConfig(),ema_decay=.99 if ema_enabled else None)
    data=c.data.create(c.assets_dirs,c.model)
    source=tmp_path/"source.tar"
    source.write_bytes(b"tiny CPU qualification source snapshot")
    c=dataclasses.replace(c,exp_name="cpu_fixture",checkpoint_dir_override=str(tmp_path/"checkpoints"),
                          model_only_runtime_cache=str(tmp_path/"runtime"),source_snapshot=str(source))
    loader=types.SimpleNamespace(data_config=lambda:data)
    model_only.save_model_only(state,loader,c,5000)
    saved=tmp_path/"checkpoints/005000"
    assert saved.is_dir() and not (tmp_path/"runtime/model_export_005000").exists()
    names=[str(p.relative_to(saved)) for p in saved.rglob("*")]
    assert not any(any(x in p for x in ("training_state","optimizer","pytorch_model_fsdp","ocdbt","rng_state"))
                   for p in names)
    manifest=json.loads((saved/"checkpoint_manifest.json").read_text())
    assert manifest["optimizer_updates"]==5000 and not manifest["optimizer_resume_supported"]
    assert manifest["exported_parameter_set"]==("ema" if ema_enabled else "raw")
    assert manifest["ema_decay"]==(.99 if ema_enabled else None)
    processor=json.loads((saved/"processor_config.json").read_text())
    assert processor["training_image_augmentation"] is True
    assert processor["inference_image_augmentation"] is False
    np.testing.assert_array_equal(tiny.kernel.value,raw_kernel)
    restored=model_lib.restore_params(saved/"params",restore_type=np.ndarray)
    np.testing.assert_array_equal(restored["kernel"],expected.kernel.value)
    np.testing.assert_array_equal(restored["bf"],expected.bf.value)
    assert str(restored["bf"].dtype)=="bfloat16"
    graph,st=nnx.split(tiny)
    st.replace_by_pure_dict(restored)
    reloaded=nnx.merge(graph,st)
    np.testing.assert_array_equal(expected(jnp.ones((1,3))),reloaded(jnp.ones((1,3))))
    frozen=dataclasses.replace(c.data,assets=config.AssetsConfig(assets_dir=str(saved/"assets"),
                                                              asset_id="benchmark2027_ee20"),
                               tokenizer_path=str(saved/"tokenizer"))
    deployed=frozen.create(c.assets_dirs,c.model)
    assert deployed.tokenizer_path==str(saved/"tokenizer")
    assert model_only.is_jax_safetensors(saved/"model.safetensors")
    from openpi.policies import policy_config
    deployed_config=dataclasses.replace(c,data=frozen)
    native_policy=policy_config.create_trained_policy(deployed_config,saved)
    fixed_obs={"state":np.array(data.norm_stats["state"].mean,dtype=np.float32),
               "images":{k:np.zeros((224,224,3),np.uint8)
                         for k in ("cam_high","cam_left_wrist","cam_right_wrist")},
               "prompt":"pick up object"}
    first=native_policy.infer(fixed_obs)["actions"]
    second=native_policy.infer(fixed_obs)["actions"]
    assert first.shape==(50,20)
    np.testing.assert_array_equal(first,second)
    poses,_=prepare_robodojo_chunk(first)
    assert poses.shape==(50,16)
    with pytest.raises(FileExistsError):
        model_only.save_model_only(state,loader,c,5000)
    (saved/"tokenizer/tokenizer_config.json").write_text("{}")
    with pytest.raises(ValueError,match="companion"):
        model_lib.restore_params(saved/"params",restore_type=np.ndarray)


def test_launch_guards_and_no_dryrun_gpu_init(monkeypatch):
    launch=load_module("ee20_launch",P/"benchmark2027_train.py")
    args=types.SimpleNamespace(run_id="cpu_test",action_type="ee",env_cfg_type="arx_x5",seed=0)
    for name in ("OPENPI_GLOBAL_BATCH","OPENPI_SAVE_INTERVAL","OPENPI_ROOT","NNODES","WORLD_SIZE",
                 "OPENPI_RESUME","OPENPI_OVERWRITE","OPENPI_SAVE_FULL_STATE","NODE_RANK","RANK"):
        monkeypatch.delenv(name,raising=False)
    c,identity=launch.build_config(args)
    assert identity["training_started"] is False and not Path(identity["checkpoint_root"]).exists()
    assert identity["ema_decay"]==.99 and identity["checkpoint_parameter_set"]=="ema"
    assert identity["training_image_augmentation"] and not identity["inference_image_augmentation"]
    for key,value in (("OPENPI_GLOBAL_BATCH","128"),("OPENPI_SAVE_INTERVAL","1000"),
                      ("OPENPI_RESUME","1"),("OPENPI_ROOT","./workspace")):
        monkeypatch.setenv(key,value)
        with pytest.raises(ValueError):
            launch.build_config(args)
        monkeypatch.delenv(key)


def test_exact_checkpoint_resolver_and_ee20_observation(tmp_path,monkeypatch):
    adapter=load_module("ee20_adapter",P/"model.py")
    checkpoint=tmp_path/"005000"; checkpoint.mkdir()
    (checkpoint/"assets").mkdir()
    (checkpoint/"model.safetensors").write_bytes(b"fixture")
    (checkpoint/"checkpoint_manifest.json").write_text(json.dumps({"optimizer_updates":5000}))
    cfg=dict(train_config_name="pi05_ee20_official26",model_path=str(checkpoint),checkpoint_num=5000)
    assert adapter._resolve_pi05_model_root(cfg)==checkpoint
    cfg["checkpoint_num"]=10000
    with pytest.raises(ValueError): adapter._resolve_pi05_model_root(cfg)
    raw={"state":{},"vision":{},"instruction":"pick up"}
    for arm in ("left","right"):
        raw["state"][arm+"_ee_pose"]=np.array([1,2,3,1,0,0,0],np.float32)
        raw["state"][arm+"_ee_joint_state"]=np.array([.4],np.float32)
    for camera in ("cam_high","cam_left_wrist","cam_right_wrist"):
        raw["vision"][camera]={"rgb":np.zeros((224,224,3),np.uint8)}
    encoded=adapter.encode_ee20_obs(raw)
    assert encoded["state"].shape==(20,)
    np.testing.assert_array_equal(encoded["state"][3:9],[1,0,0,0,1,0])
    model=adapter.Model.__new__(adapter.Model)
    model.ee20=True; model.last_ee20_bridge_audit={}
    model.observation_window=adapter.stack_obs([encoded])
    model._latest_env_idx_list=[7]
    action=np.tile(encoded["state"],(50,1))
    model.policy=types.SimpleNamespace(infer=lambda *a,**k:{"actions":action})
    output=model.get_action_batch()[0]
    assert len(output)==50 and output[0]["left_ee_pose"].shape==(7,)
    assert output[0]["left_ee_joint_state"][0]==pytest.approx(.4)
    assert 7 in model.last_ee20_bridge_audit


def test_native_train_step_cpu_tiny_model():
    """Exercise the native optimizer/aux wiring, never the real 3B model."""
    import optax
    class TinyTrain(model_lib.BaseModel):
        def __init__(self):
            super().__init__(action_dim=32,action_horizon=50,max_token_len=200)
            self.linear=nnx.Linear(32,32,rngs=nnx.Rngs(0))
        def compute_loss(self,rng,obs,actions,train=False,return_diagnostics=False):
            output=self.linear(actions)
            valid=obs.action_loss_mask
            loss=ee20_masking.masked_flow_loss(output,actions,valid)
            diag={"target_continuity_rms_normalized":jnp.float32(0)}
            return (loss,diag) if return_diagnostics else loss
        def sample_actions(self,rng,obs,**kwargs):
            return self.linear(jnp.zeros((obs.state.shape[0],50,32)))
    native=load_module("tiny_native_train",P/"openpi/scripts/train.py")
    tiny=TinyTrain()
    graph,params=nnx.split(tiny)
    tx=optax.adam(1e-3)
    state=utils.TrainState(step=0,params=params,model_def=graph,opt_state=tx.init(params),
                           tx=tx,ema_decay=.99,ema_params=params)
    c=profile()
    update=jax.jit(lambda state:native.train_step(
        c,jax.random.key(0),state,(observation(),jnp.ones((2,50,32),jnp.float32))))
    new,info=update(state)
    assert int(new.step)==1 and np.isfinite(info["loss"])
    assert "target_continuity_rms_normalized" in info
    assert not np.array_equal(new.params["linear"]["kernel"].value,params["linear"]["kernel"].value)
    expected_ema=.99*params["linear"]["kernel"].value+.01*new.params["linear"]["kernel"].value
    np.testing.assert_allclose(new.ema_params["linear"]["kernel"].value,expected_ema,rtol=1e-6,atol=1e-7)
    assert not np.array_equal(new.ema_params["linear"]["kernel"].value,new.params["linear"]["kernel"].value)


def test_native_entry_rejects_ee20_full_state_before_gpu(monkeypatch):
    native=load_module("guarded_native_train",P/"openpi/scripts/train.py")
    fresh_logger=native.logging.Logger("cpu-logging-guard")
    with mock.patch.object(native.logging,"getLogger",return_value=fresh_logger):
        native.init_logging()
    assert fresh_logger.handlers
    monkeypatch.setattr(native,"init_logging",lambda:None)
    monkeypatch.setattr(jax,"device_count",lambda:pytest.fail("GPU query happened before persistence guard"))
    with pytest.raises(ValueError,match="forbid full"):
        native.main(dataclasses.replace(profile(),model_only_checkpoints=False))


def test_ema_export_refuses_missing_average_before_writing(tmp_path):
    tiny=Tiny()
    state=types.SimpleNamespace(params=nnx.state(tiny),ema_params=None)
    c=dataclasses.replace(profile(),exp_name="missing_ema",
                          checkpoint_dir_override=str(tmp_path/"checkpoints"))
    with pytest.raises(ValueError,match="EMA enabled requires"):
        model_only.save_model_only(state,None,c,5000)
    assert not (tmp_path/"checkpoints").exists()


def test_native_image_augmentation_train_only_preserves_state_and_mask():
    obs=observation(batch=1)
    pixels=jnp.linspace(-.9,.9,16*16*3,dtype=jnp.float32).reshape(1,16,16,3)
    obs=dataclasses.replace(obs,images={k:pixels for k in model_lib.IMAGE_KEYS})
    train=model_lib.preprocess_observation(jax.random.key(3),obs,train=True,image_resolution=(16,16))
    eval_a=model_lib.preprocess_observation(jax.random.key(3),obs,train=False,image_resolution=(16,16))
    eval_b=model_lib.preprocess_observation(jax.random.key(17),obs,train=False,image_resolution=(16,16))
    assert any(not np.array_equal(train.images[k],obs.images[k]) for k in model_lib.IMAGE_KEYS)
    for key in model_lib.IMAGE_KEYS:
        np.testing.assert_array_equal(eval_a.images[key],obs.images[key])
        np.testing.assert_array_equal(eval_a.images[key],eval_b.images[key])
    np.testing.assert_array_equal(train.state,obs.state)
    np.testing.assert_array_equal(train.action_loss_mask,obs.action_loss_mask)
