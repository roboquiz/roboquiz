"""CPU controls for observing native noise without changing sampler behavior."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest
import torch

P=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("openwam_gpu_qual",P/"benchmark2027_qualify_gpu.py")
qualification=importlib.util.module_from_spec(spec)
spec.loader.exec_module(qualification)


def test_noise_observer_preserves_values_and_restores_functions(tmp_path):
    original=torch.randn
    expected=original(2,3,generator=torch.Generator().manual_seed(42))
    with qualification.observe_noise(tmp_path,"actual") as records:
        actual=torch.randn(2,3,generator=torch.Generator().manual_seed(42))
    assert torch.randn is original and torch.equal(expected,actual)
    assert len(records)==1 and records[0]["shape"]==[2,3]
    assert np.array_equal(np.load(tmp_path/records[0]["file"]),actual.reshape(-1).view(torch.uint8).numpy())


def test_noise_observer_is_restored_when_inference_raises(tmp_path):
    original=torch.randn_like
    with pytest.raises(RuntimeError):
        with qualification.observe_noise(tmp_path,"failure"):
            raise RuntimeError("controlled inference failure")
    assert torch.randn_like is original


def test_saved_asset_hook_and_native_bridge_are_real_interfaces():
    import sys
    sys.path.insert(0,str(P/"OpenWAM"))
    from openwam.model.architectures.base import BaseWAMArchitecture
    from openwam.dataloader.utils.poses import eef20_to_arms
    assert callable(BaseWAMArchitecture.save_assets_for_deployment)
    action=np.zeros((32,20),dtype=np.float32)
    action[:,3]=action[:,7]=action[:,13]=action[:,17]=1
    left,_,right,_=eef20_to_arms(action)
    assert left.shape==right.shape==(32,7)
    np.testing.assert_allclose(np.linalg.norm(left[:,3:],axis=-1),1,rtol=0,atol=1e-6)


@pytest.mark.parametrize("layout",["tokenizer/google/umt5-xxl","google/umt5-xxl"])
def test_native_export_copies_declared_tokenizer_from_both_source_layouts(tmp_path,monkeypatch,layout):
    from omegaconf import OmegaConf
    from openwam.model.video_backbone.wan import component_specs
    source=tmp_path/"source";tokenizer=source/layout;tokenizer.mkdir(parents=True)
    (tokenizer/"tokenizer.json").write_text('{"test":"exact asset bytes"}')
    cfg=OmegaConf.create(dict(model=dict(video_backbone=dict(model_path=str(source),
        components=[dict(attr="text_encoder",model_class="preserve.explicit.Class")],
        tokenizer=dict(subdir="tokenizer/google/umt5-xxl")))))
    def must_not_rediscover(_):raise AssertionError("Explicit Foundation specs must be authoritative")
    monkeypatch.setattr(component_specs,"generate_video_backbone_component_specs",must_not_rediscover)
    out=tmp_path/"export"
    component_specs.save_video_backbone_deploy_assets(str(out),cfg)
    assert (out/"tokenizer/google/umt5-xxl/tokenizer.json").read_bytes()==(tokenizer/"tokenizer.json").read_bytes()
    assert cfg.model.video_backbone.components[0].model_class=="preserve.explicit.Class"


def test_native_export_rejects_missing_declared_tokenizer(tmp_path):
    from omegaconf import OmegaConf
    from openwam.model.video_backbone.wan.component_specs import save_video_backbone_deploy_assets
    cfg=OmegaConf.create(dict(model=dict(video_backbone=dict(model_path=str(tmp_path),
        components=[],tokenizer=dict(subdir="tokenizer/google/umt5-xxl")))))
    with pytest.raises(FileNotFoundError,match="Required tokenizer"):
        save_video_backbone_deploy_assets(str(tmp_path/"out"),cfg)


def test_checkpoint_tokenizer_preflight_rejects_missing_and_empty_assets(tmp_path):
    from omegaconf import OmegaConf
    cfg=OmegaConf.create(dict(model=dict(video_backbone=dict(tokenizer=dict(subdir="tokenizer/google/umt5-xxl")))))
    with pytest.raises(FileNotFoundError):qualification.validate_tokenizer_assets(cfg,tmp_path)
    (tmp_path/"tokenizer/google/umt5-xxl").mkdir(parents=True)
    with pytest.raises(FileNotFoundError):qualification.validate_tokenizer_assets(cfg,tmp_path)
    (tmp_path/"tokenizer/google/umt5-xxl/tokenizer.json").write_text("{}")
    qualification.validate_tokenizer_assets(cfg,tmp_path)
