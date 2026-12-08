"""Normalization-population and CPU native-pipeline regression checks."""
import dataclasses
import json
import types
from pathlib import Path

import numpy as np
import pytest
from flax import nnx
import jax.numpy as jnp

from openpi import transforms
from openpi.policies import joint14_policy as jp, policy_config
from openpi.training import config, data_loader, model_only
from openpi.training.joint14_chunk_stats import iter_chunk_deltas, expected_valid_chunk_rows
from test_benchmark2027_joint14 import TinyJoint, TinyJointConfig


def v2():
    return config.get_config('pi05_' + jp.CHUNK_QUANTILE_PROFILE)


def test_chunk_statistics_match_native_delta_and_masks():
    state = np.arange(6 * 14, dtype=np.float32).reshape(6, 14) / 100
    target = state + np.arange(14, dtype=np.float32)[None, :] / 20
    valid = np.array([True, True, False, True, True, False])
    target[~valid] = np.nan
    found = {h: x for h, x in iter_chunk_deltas(state, target, valid, horizon=4)}
    expected = {h: [] for h in found}
    for start in range(len(state)):
        for h in range(4):
            if start + h >= len(state) or not valid[start+h]:
                continue
            oracle = transforms.DeltaActions(jp.DELTA_MASK)(
                {'state': state[start].copy(), 'actions': target[start+h:start+h+1].copy()})['actions'][0]
            expected[h].append(oracle)
    for h in found:
        np.testing.assert_array_equal(found[h], np.asarray(expected[h]))
        assert np.isfinite(found[h]).all()
    assert sum(map(len,found.values())) == expected_valid_chunk_rows(valid,4)
    # The old per-row statistics miss this future displacement.
    assert np.max(np.abs(found[3][:,:6])) > np.max(np.abs(found[0][:,:6]))
    with pytest.raises(ValueError,match='Nonfinite'):
        list(iter_chunk_deltas(state*np.nan,target,valid))


def test_v2_recipe_preserves_every_non_normalization_setting():
    old=config.get_config('pi05_' + jp.LEGACY_PROFILE);new=v2()
    for field in dataclasses.fields(old):
        if field.name not in ('name','data'):
            assert getattr(old,field.name)==getattr(new,field.name),field.name
    assert old.model==new.model
    a=old.data.create(old.assets_dirs,old.model);b=new.data.create(new.assets_dirs,new.model)
    assert not a.use_quantile_norm and b.use_quantile_norm
    for name in ('dataset_root','repo_id','action_sequence_keys','normalization_epsilon',
                 'cache_window_columns','video_backend','prompt_from_task'):
        assert getattr(a,name)==getattr(b,name),name
    assert [type(t) for t in a.model_transforms.inputs]==[type(t) for t in b.model_transforms.inputs]
    assert [type(t) for t in a.data_transforms.inputs]==[type(t) for t in b.data_transforms.inputs]
    assert jp.load_profile_stats(jp.LEGACY_PROFILE)['actions'].q01 is None
    s=json.loads(Path(jp.CHUNK_STATS).read_text())
    assert s['episodes']==2400 and s['state_samples']==1437987
    assert s['valid_action_rows']==1436655
    assert s['action_samples']==s['expected_action_samples']>s['valid_action_rows']
    assert [f['episode_index'] for f in s['source_parquet_files']]==list(range(2400))
    with pytest.raises(ValueError,match='q01/q99'):
        jp.validate_norm_stats(a.norm_stats,profile=jp.CHUNK_QUANTILE_PROFILE)


def test_real_native_loader_quantile_inverse_and_tail_mask():
    c=v2();d=c.data.create(c.assets_dirs,c.model)
    raw=data_loader.create_torch_dataset(d,50,c.model)
    prepared=data_loader.transform_dataset(raw,d)
    indices=[]
    for episode in (0,1100,1199):
        e=raw.meta.episodes[episode]
        start,end=int(e['dataset_from_index']),int(e['dataset_to_index'])
        indices.extend([start,start+(end-start)//2,end-1])
    for index in indices:
        sample=raw[index];out=prepared[index]
        valid=(np.asarray(sample['action.joint_valid']).reshape(-1).astype(bool)
               &np.asarray(sample['action_valid']).reshape(-1).astype(bool)
               &~np.asarray(sample['source.terminal_padding']).reshape(-1).astype(bool)
               &~np.asarray(sample['action.joint_is_pad']).reshape(-1).astype(bool))
        state=np.asarray(sample['observation.joint']);target=np.asarray(sample['action.joint'])
        delta=transforms.DeltaActions(jp.DELTA_MASK)(
            {'state':state.copy(),'actions':target.copy()})['actions']
        expected=transforms.Normalize(d.norm_stats,use_quantiles=True)(
            {'state':state.copy(),'actions':delta.copy()})
        np.testing.assert_allclose(out['state'][:14],expected['state'],rtol=1e-6,atol=1e-6)
        assert (out['state'][14:]==0).all()  # Padding order intentionally unchanged.
        np.testing.assert_allclose(out['actions'][valid,:14],expected['actions'][valid],rtol=1e-6,atol=1e-6)
        np.testing.assert_array_equal(out['action_loss_mask'][:,:14],np.broadcast_to(valid[:,None],(50,14)))
        assert not out['action_loss_mask'][:,14:].any()
        assert (out['actions'][~out['action_loss_mask']]==0).all()
        assert out['tokenized_prompt'].shape==(256,)
        assert out['image']['base_0_rgb'].shape==(224,224,3)
        inverse=transforms.Unnormalize(d.norm_stats,use_quantiles=True)(
            {'state':out['state'].copy(),'actions':out['actions'].copy()})
        inverse=transforms.AbsoluteActions(jp.DELTA_MASK)(inverse)
        inverse=jp.Joint14Outputs()(inverse)
        np.testing.assert_allclose(inverse['actions'][valid],target[valid],rtol=2e-5,atol=2e-5)
        # Same step supplied by numeric stats iterator, actual loader and transforms.
        assert np.isfinite(out['actions']).all()


def test_v2_checkpoint_freezes_quantile_assets_and_rejects_v1(tmp_path):
    base=v2();tiny=TinyJoint();ema=TinyJoint();ema.gain.value+=jnp.array(.5)
    c=dataclasses.replace(base,model=TinyJointConfig())
    d=c.data.create(c.assets_dirs,c.model)
    snapshot=tmp_path/'source.tar';snapshot.write_bytes(b'CPU normalization contract fixture')
    c=dataclasses.replace(c,exp_name='normfix_cpu_fixture',checkpoint_dir_override=str(tmp_path/'checkpoints'),
                          model_only_runtime_cache=str(tmp_path/'runtime'),source_snapshot=str(snapshot))
    state=types.SimpleNamespace(params=nnx.state(tiny),ema_params=nnx.state(ema),opt_state={'must_not_export':None})
    model_only.save_model_only(state,types.SimpleNamespace(data_config=lambda:d),c,5000)
    saved=tmp_path/'checkpoints/005000';proc=json.loads((saved/'processor_config.json').read_text())
    assert proc['profile']==jp.CHUNK_QUANTILE_PROFILE
    assert proc['normalization']=='q01_q99_after_chunk_joint_delta'
    assert proc['state_padding_before_tokenization']==32
    frozen=dataclasses.replace(c.data,assets=config.AssetsConfig(assets_dir=str(saved/'assets'),asset_id=d.asset_id),
                               tokenizer_path=str(saved/'tokenizer'))
    reloaded=policy_config.create_trained_policy(dataclasses.replace(c,data=frozen),saved)
    obs={'state':np.asarray(d.norm_stats['state'].mean,dtype=np.float32),
         'images':{k:np.zeros((224,224,3),np.uint8) for k in ('cam_high','cam_left_wrist','cam_right_wrist')},
         'prompt':'Stack the three bowls together.'}
    actual=reloaded.infer(obs)['actions']
    expected=transforms.Unnormalize(d.norm_stats,use_quantiles=True)(
        {'state':transforms.Normalize(d.norm_stats,use_quantiles=True)({'state':obs['state'].copy()})['state'],
         'actions':np.full((50,32),.75,np.float32)})
    expected=transforms.AbsoluteActions(jp.DELTA_MASK)(expected)['actions'][:,:14]
    np.testing.assert_allclose(actual,expected,rtol=2e-5,atol=2e-5)
    assert actual.shape==(50,14) and np.isfinite(actual).all()
    with pytest.raises(ValueError,match='processor/profile'):
        policy_config.create_trained_policy(dataclasses.replace(c,data=dataclasses.replace(frozen,profile=jp.LEGACY_PROFILE)),saved)
    # A v2 tag with a legacy zscore declaration is also rejected.
    proc['normalization']='zscore_after_joint_delta'
    (saved/'processor_config.json').write_text(json.dumps(proc))
    # Bypass model-only companion hash enforcement only to reach this processor check.
    from openpi.models import model as model_lib
    from unittest.mock import patch
    with patch.object(model_lib,'restore_params',return_value={'gain':np.array([.75],np.float32)}):
        with pytest.raises(ValueError,match='normalization'):
            policy_config.create_trained_policy(dataclasses.replace(c,data=frozen),saved)


def test_native_launcher_explicit_v2_dry_config(monkeypatch):
    import benchmark2027_train
    monkeypatch.setenv('OPENPI_DATA_FORMAT','benchmark2027_joint14')
    monkeypatch.setenv('OPENPI_JOINT14_PROFILE',jp.CHUNK_QUANTILE_PROFILE)
    monkeypatch.setenv('OPENPI_CHECKPOINT_MODE','full')
    c,identity=benchmark2027_train.build_config(types.SimpleNamespace(
        action_type='joint',env_cfg_type='arx_x5',seed=0,run_id='normfix_v2_cpu_dryrun_only'))
    assert identity['training_started'] is False
    assert identity['normalization']=='q01_q99'
    assert identity['data_stats_path']==jp.CHUNK_STATS
    assert identity['optimizer_resume_supported'] is True
    assert c.data.profile==jp.CHUNK_QUANTILE_PROFILE
    assert c.weight_loader.params_path=='./data/public'
    # Future launches default to repaired normalization; historical v1 remains explicit.
    monkeypatch.delenv('OPENPI_JOINT14_PROFILE')
    default,_=benchmark2027_train.build_config(types.SimpleNamespace(
        action_type='joint',env_cfg_type='arx_x5',seed=0,run_id='normfix_v2_default_dryrun_only'))
    assert default.data.profile==jp.CHUNK_QUANTILE_PROFILE
    monkeypatch.setenv('OPENPI_JOINT14_PROFILE',jp.LEGACY_PROFILE)
    legacy,_=benchmark2027_train.build_config(types.SimpleNamespace(
        action_type='joint',env_cfg_type='arx_x5',seed=0,run_id='normfix_v1_explicit_dryrun_only'))
    assert legacy.data.profile==jp.LEGACY_PROFILE


def test_server_dry_run_accepts_explicit_v2_without_loading_model(monkeypatch,capsys):
    import benchmark2027_server,sys
    monkeypatch.setenv('OPENPI_TRAIN_CONFIG_NAME','pi05_'+jp.CHUNK_QUANTILE_PROFILE)
    monkeypatch.setattr(sys,'argv',['benchmark2027_server.py','sim','stack_bowls','/not-loaded/v2/checkpoint',
                                  'arx_x5','joint','0','0','uv','6000','127.0.0.1','--dry-run'])
    benchmark2027_server.main()
    value=json.loads(capsys.readouterr().out)
    assert 'train_config_name=pi05_'+jp.CHUNK_QUANTILE_PROFILE in value['command']
    assert value['training_started'] is False and value['action_packet_width']==14
