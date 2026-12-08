import contextlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pyarrow as pa
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from benchmark2027_joint14 import (
    Joint14Normalizer, Joint14Processor, Joint14TrainingCollator,
    joint14_action_chunk, validate_contract,
)
from benchmark2027_train import make_experiment, recipe, trainer_class
from opendm.model.dm05.dm05_arch import masked_flow_inputs, masked_flow_loss

@pytest.fixture(autouse=True)
def joint_profile(monkeypatch):
    import benchmark2027_train as training
    from benchmark2027_data import MIX24
    monkeypatch.setattr(training, "DATASET", MIX24)
    for k,v in dict(DM05_ACTION_REPRESENTATION="joint14_abs",DM05_TRAIN_WORLD_SIZE="8",
                    DM05_GLOBAL_BATCH="128",DM05_MICROBATCH="8").items():monkeypatch.setenv(k,v)

@pytest.fixture
def stats(tmp_path):
    d={key:dict(q01=[-2.0]*14,q99=[2.0]*14,mean=[0.0]*14,std=[1.0]*14)
       for key in ["action.joint","observation.joint"]}
    p=tmp_path/"stats.json";p.write_text(json.dumps(d));return p

class ProcessorStub:
    pad_token_id=0
    def __init__(self):self.tokenizer=self;self.messages=None
    def convert_tokens_to_ids(self,s):return 6 if s=="<unused0>" else 7
    def apply_chat_template(self,messages,**kw):
        self.messages=messages
        return dict(input_ids=torch.tensor([[1,2,3]]),attention_mask=torch.ones(1,3,dtype=torch.long),
                    token_type_ids=torch.zeros(1,3,dtype=torch.long),pixel_values=torch.zeros(3,3,448,448))
    def save_pretrained(self,p):Path(p,"processor_stub.json").write_text("{}")

def test_joint_targets_masks_ignore_ee_columns_and_never_shift():
    action=np.arange(42,dtype=np.float32).reshape(3,14);action[1]=np.nan
    t=pa.table({"action.joint":action.tolist(),"action.joint_valid":[True,False,True],
                "source.terminal_padding":[False,False,True],
                "action":np.full((3,20),-999.0).tolist(),"action.mask":np.zeros((3,20),bool).tolist()})
    x,m=joint14_action_chunk(t,0,5)
    np.testing.assert_array_equal(x[0],action[0])
    assert m[0].all() and not m[1:].any() and np.isfinite(x).all() and (x[1:]==0).all()

def test_joint_dimension_mask_and_supervised_nan_rejection():
    x=np.ones((2,14));x[0,6]=np.nan
    m=np.ones((2,14),bool);m[0,6]=False
    t=pa.table({"action.joint":x.tolist(),"action.joint_valid":[True,True],
                "source.terminal_padding":[False,False],"action.joint_mask":m.tolist()})
    x,mask=joint14_action_chunk(t,0,2);assert x[0,6]==0 and not mask[0,6]
    t=t.drop(["action.joint_mask"])
    with pytest.raises(ValueError,match="Nonfinite"):joint14_action_chunk(t,0,2)

def test_joint_normalization_matches_native_and_roundtrips(stats,tmp_path):
    from opendm.data.transforms import Normalize,Denormalize
    n=Joint14Normalizer(stats)
    d=json.loads(stats.read_text());p=tmp_path/"native.json"
    p.write_text(json.dumps({"norm_stats":{"action":d["action.joint"]}}))
    native=Normalize(str(p),["action"],clip_to_bounds=False)
    x=np.random.default_rng(2).normal(size=(4,14)).astype(np.float32)*3
    actual=n.normalize(x,"action")
    np.testing.assert_array_equal(actual,native({"action":x.copy()})["action"])
    np.testing.assert_allclose(n.denormalize(actual),x,atol=2e-6)
    with pytest.raises(ValueError):n.normalize(np.zeros(20),"action")
    d["action.joint"]["q01"]=[-1.0]*20;stats.write_text(json.dumps(d))
    with pytest.raises(ValueError):Joint14Normalizer(stats)

def test_real_native_collator_and_14_state_bins(stats):
    p=ProcessorStub();bridge=Joint14Processor(p,Joint14Normalizer(stats))
    action=np.ones((50,14),np.float32);mask=np.ones((50,14),bool);mask[-2:]=False
    state=np.zeros(14,np.float32);state[[6,13]]=[.25,.75]
    sample=bridge([np.zeros((32,32,3),np.uint8)]*3,state,"Move the block.",action,mask)
    state_text=p.messages[0]["content"][-1]["text"];assert len(state_text.split()[1:])==14
    batch=Joint14TrainingCollator(bridge)([sample,sample])
    assert batch["action"].shape==(2,50,32)
    assert not batch["action_mask"][...,14:].any()
    assert (batch["action"][~batch["action_mask"]]==0).all()
    assert batch["_target_continuity"]["target_joint_adjacent_rad_l1"]==0

def test_native_mask_helpers_exclude_all18_padding_dimensions():
    torch.manual_seed(1)
    action=torch.randn(2,50,32);mask=torch.ones_like(action,dtype=torch.bool)
    mask[...,14:]=False;mask[1]=False
    poison=torch.where(mask,action,torch.full_like(action,float("nan")))
    noise=torch.randn_like(action);t=torch.tensor([.1,.7])
    x,u,m=masked_flow_inputs(action,mask,noise,t);y,v,_=masked_flow_inputs(poison,mask,noise,t)
    assert torch.equal(x,y) and torch.equal(u,v) and (x[~m]==0).all()
    pred=torch.randn_like(action,requires_grad=True);loss=masked_flow_loss(pred,u,m);loss.backward()
    assert torch.isfinite(loss) and (pred.grad[~m]==0).all()

def test_recipe_uses_joint_fields_without_changing_science(tmp_path,monkeypatch):
    monkeypatch.setenv("WORLD_SIZE","8")
    r=recipe();assert r["physical_action_dim"]==14 and r["internal_action_dim"]==32
    assert r["state_key"]=="observation.joint" and r["action_key"]=="action.joint"
    assert r["effective_batch"]==128 and r["max_steps"]==60000 and r["peak_lr"]==2.5e-5
    assert r["warmup_steps"]==1000 and r["decay_end"]==30000 and r["save_steps"]==5000
    assert r["full_finetuning"] and not r["relative_actions"] and not r["mem"] and not r["ema"]
    e=make_experiment(tmp_path/"inspect",2)
    assert e.trainer_config.per_device_train_batch_size==8 and e.trainer_config.gradient_accumulation_steps==2
    assert e.data_config.action_mode.value=="absolute" and not e.data_config.is_history

def test_processor_contract_rejects_ee_and_wrong_stats(stats,tmp_path):
    bridge=Joint14Processor(ProcessorStub(),Joint14Normalizer(stats))
    saved=tmp_path/"saved";bridge.save_pretrained(saved)
    assert not (saved/"ee20_contract.json").exists()
    restored=Joint14Processor.from_pretrained(ProcessorStub(),saved);assert restored.physical_dim==14
    contract=json.loads((saved/"joint14_contract.json").read_text());contract["physical_dim"]=20
    with pytest.raises(ValueError,match="another"):validate_contract(contract)
    (saved/"normalization_stats.json").write_text("{}")
    with pytest.raises(ValueError,match="normalization SHA"):Joint14Processor.from_pretrained(ProcessorStub(),saved)

def test_model_only_save_path_writes_joint_contract_and_no_training_state(stats,tmp_path,monkeypatch):
    monkeypatch.setenv("DM05_CHECKPOINT_MODE", "model_only")
    import benchmark2027_train as training

    monkeypatch.setattr(training, "source_identity", lambda: {"files": {}})
    from safetensors.torch import save_file,load_file
    p=ProcessorStub();bridge=Joint14Processor(p,Joint14Normalizer(stats))
    expected={"weight":torch.arange(4,dtype=torch.float32)}
    class Model:
        all_tied_weights_keys={}
        def save_pretrained(self,root,state_dict,**kw):
            save_file(state_dict,str(root/"model.safetensors"));(root/"config.json").write_text('{"action_dim":32}')
    model=Model();trainer=object.__new__(trainer_class())
    trainer.args=SimpleNamespace(output_dir=str(tmp_path/"native"),should_save=True,to_dict=lambda:{"save_only_model":True})
    trainer.state=SimpleNamespace(global_step=5000)
    trainer.exp_config=SimpleNamespace(qualification_only=False,action_processor=bridge)
    trainer.accelerator=SimpleNamespace(get_state_dict=lambda _:expected,unwrap_model=lambda _:model,wait_for_everyone=lambda:None)
    trainer.model=trainer.model_wrapped=model
    trainer._save_checkpoint(model,None)
    c=tmp_path/"native/checkpoint-5000"
    assert torch.equal(load_file(c/"model.safetensors")["weight"],expected["weight"])
    m=json.loads((c/"checkpoint_manifest.json").read_text())
    assert m["physical_action_dim"]==14 and m["action_representation"]=="joint14_abs"
    assert (c/"joint14_contract.json").exists() and not (c/"ee20_contract.json").exists()
    assert not any("optimizer" in str(f.relative_to(c)) or "training_state" in str(f.relative_to(c)) or ".distcp" in f.name
                   for f in c.rglob("*") if "provenance" not in f.relative_to(c).parts)

def test_joint_adapter_actions_rgb_and_evaluation_scope(monkeypatch):
    from XPolicyLab.policy.OpenDM.benchmark2027_joint14_model import Joint14Model
    from XPolicyLab.utils.process_data import get_robot_action_dim_info
    model=object.__new__(Joint14Model);model.model_cfg={};model.action_steps=10;model.diffusion_noise_seed=123
    model.robot_action_dim_info=get_robot_action_dim_info("arx_x5");model.reset()
    red=np.zeros((16,16,3),np.uint8);red[...,0]=255
    class Bridge:
        normalizer=SimpleNamespace(denormalize=lambda x:x[...,:14])
        def observation(self,images,state,text):
            assert all(np.array_equal(image,red) for image in images)
            assert state.shape==(14,) and state[6]==.25 and state[13]==.75
            assert text in ("A","B")
            return {}
    class Model:
        def inference_action(self,**kw):
            assert kw["action_mask"][...,:14].all() and not kw["action_mask"][...,14:].any()
            out=torch.zeros(1,50,32);out[...,6]=.25;out[...,13]=.75;return out
    model.bridge=Bridge();model.model=Model()
    monkeypatch.setattr(torch.Tensor,"cuda",lambda x,*a,**kw:x)
    zeros=torch.zeros
    monkeypatch.setattr(torch,"zeros",lambda *a,**kw:zeros(*a,**{**kw,"device":"cpu"}))
    monkeypatch.setattr(torch,"autocast",lambda *a,**kw:contextlib.nullcontext())
    def obs(scope):
        return dict(evaluation_id=scope,env_idx=3,instruction=scope,
                    state=dict(left_arm_joint_state=np.zeros(6),left_ee_joint_state=np.array([.25]),
                               right_arm_joint_state=np.zeros(6),right_ee_joint_state=np.array([.75])),
                    vision={c:dict(color=red) for c in ["cam_high","cam_left_wrist","cam_right_wrist"]})
    model.update_obs(obs("A"));model.update_obs(obs("B"))
    actions=model.get_action(evaluation_id="A")
    assert len(actions)==10 and actions[0]["left_arm_joint_state"].shape==(6,)
    assert "left_ee_pose" not in actions[0]
    assert len(model.get_action_batch([3],evaluation_id="B"))==1
    model.reset(evaluation_id="A");assert ("B",3) in model._observations and ("A",3) not in model._observations


def test_joint_factory_and_mem_mode_guards(monkeypatch):
    from XPolicyLab.policy.OpenDM.model import Model
    from XPolicyLab.policy.OpenDM import benchmark2027_joint14_model as module
    actual=module.Joint14Model
    with pytest.raises(ValueError,match="MEM disabled"):
        actual(dict(action_type="joint",env_cfg_type="arx_x5",history_enabled=True))
    with pytest.raises(ValueError,match="absolute"):
        actual(dict(action_type="joint",env_cfg_type="arx_x5",model_action_mode="relative"))
    with pytest.raises(ValueError,match="action_type=joint"):
        Model(dict(action_representation="joint14_abs",action_type="ee"))
    class Routed:
        def __init__(self,config):self.config=config
    monkeypatch.setattr(module,"Joint14Model",Routed)
    value=Model(dict(action_representation="joint14_abs",action_type="joint"))
    assert isinstance(value,Routed)
