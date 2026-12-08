"""CPU boundary qualification with synthetic poses; never a GPU/model claim."""
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import numpy as np
from omegaconf import OmegaConf
import pytest
from scipy.spatial.transform import Rotation
import torch

POLICY = Path(__file__).resolve().parents[1]
SOURCE = POLICY/'Hy-Embodied-0.5-VLA'
sys.path.insert(0, str(SOURCE))
from hy_vla.data.benchmark2027_relative import (
    EE20Geometry, RelativeEE20Processor, SOURCE_SCHEMA, W, P, columns_to_rows,
    matrix_from_6d, fit_relative_stats, digest, validate_source_contract,
)
from hy_vla.data.benchmark2027_ee20 import (
    CAMERAS, MODEL_CAMERAS, EE20Dataset, EE20Processor, ee20_to_robodojo,
    processor_from_dataset_config, processor_from_pretrained,
)

H = 25


def poses(rng, shape):
    value = np.empty(shape+(20,), np.float32)
    for off in (0, 10):
        value[..., off:off+3] = rng.normal(scale=.2, size=shape+(3,))
        r = Rotation.random(int(np.prod(shape)) or 1, random_state=rng).as_matrix().reshape(shape+(3, 3))
        value[..., off+3:off+9] = np.concatenate((r[..., :, 0], r[..., :, 1]), -1)
        value[..., off+9] = rng.uniform(size=shape)
    return value


@pytest.fixture
def fixture(tmp_path):
    rng = np.random.default_rng(42)
    root = tmp_path/'synthetic_dataset'
    (root/'meta').mkdir(parents=True)
    (root/'meta/info.json').write_text(json.dumps(dict(fps=25, features={'action':{'shape':[20]}},
                  total_episodes=1, total_frames=64, codebase_version='v3.0')))
    source = tmp_path/'source.json'
    source.write_text(json.dumps(dict(schema_version=SOURCE_SCHEMA,
        source_format='ee20_absolute_column_major_rot6d', coordinate_frame='robodojo_environment_local',
        position_unit='m', gripper_convention='normalized01', control_hz=25,
        pose_reference=dict(state='synthetic_same_calibrated_tool', action='synthetic_same_calibrated_tool'),
        dataset_root=str(root), dataset_info_sha256=digest(root/'meta/info.json'))))
    samples = []
    for n in range(12):
        state, action = poses(rng, ()), poses(rng, (H,))
        mask = np.ones((H,20), bool)
        if n % 2 == 0:
            mask[-2:] = False
            action[-2:] = np.nan
        samples.append((state, action, mask))
    stats = fit_relative_stats(iter(samples), source, tmp_path/'stats.json', H, 'a'*64)
    processor = RelativeEE20Processor(stats, source)
    cfg = OmegaConf.create(dict(representation='relative_row_umi', root=str(root),
        expected_episodes=1, expected_frames=64, action_chunk_size=H,
        policy_stats_path=str(stats), source_contract_path=str(source),
        policy_stats_sha256=digest(stats), source_contract_sha256=digest(source),
        umi_coord_frame=True, umi_gripper_space=False, img_history_size=6,
        img_history_interval=20, image_aug=False))
    return SimpleNamespace(root=root, source=source, stats=stats, processor=processor,
                           samples=samples, dataset_config=cfg)


def test_columns_are_decoded_before_row_encoding():
    r = Rotation.from_euler('xyz', [.37,-.74,1.26]).as_matrix()
    col = np.r_[2*r[:,0], 3*r[:,1]+.2*r[:,0]]
    result = columns_to_rows(col)
    np.testing.assert_allclose(result, r[:2].reshape(6), atol=1e-7)
    assert not np.allclose(result, col.reshape(2,3).T.reshape(6))
    np.testing.assert_allclose(matrix_from_6d(result, 'rows'), r, atol=1e-7)
    with pytest.raises(ValueError, match='Collinear'):
        columns_to_rows([1,0,0,2,0,0])


def test_native_official_umi_transform_oracle(fixture):
    native = runpy.run_path(str(SOURCE/'hy_vla/utils/transform_utils.py'))
    state, action, mask = fixture.samples[1]
    def quaternion_packet(x):
        output = []
        for off in (0,10):
            r = matrix_from_6d(x[...,off+3:off+9], 'columns')
            q = Rotation.from_matrix(r.reshape(-1,3,3)).as_quat().reshape(x.shape[:-1]+(4,))
            output.extend((x[...,off:off+3], q, x[...,off+9:off+10]))
        return np.concatenate(output,-1)
    s_u = native['convert_frame_robo_to_umi'](quaternion_packet(state)[None], convert_gripper=False)[0]
    a_u = native['convert_frame_robo_to_umi'](quaternion_packet(action), convert_gripper=False)
    geom = EE20Geometry(H)
    model_state, model_action = geom.state_model_view(state), geom.action_model_view(state, action, mask)
    for off, qi in ((0,0),(10,8)):
        r0 = Rotation.from_quat(s_u[qi+3:qi+7]).as_matrix()
        rt = Rotation.from_quat(a_u[:,qi+3:qi+7]).as_matrix()
        np.testing.assert_allclose(model_state[off:off+3], s_u[qi:qi+3], atol=1e-7)
        np.testing.assert_allclose(matrix_from_6d(model_state[off+3:off+9], 'rows'), r0, atol=1e-7)
        np.testing.assert_allclose(model_action[:,off:off+3], (a_u[:,qi:qi+3]-s_u[qi:qi+3])@r0, atol=1e-7)
        np.testing.assert_allclose(matrix_from_6d(model_action[:,off+3:off+9], 'rows'), r0.T@rt, atol=1e-7)
        np.testing.assert_array_equal(model_action[:,off+9], action[:,off+9])
    assert np.linalg.norm(model_action[0,:3]) > 1e-5, 'Do not anchor on first future action'


def test_batched_roundtrip_and_inverse_umi_quaternions(fixture):
    rng = np.random.default_rng(9)
    state, action = poses(rng,(12,)), poses(rng,(12,H))
    _, encoded, mask = fixture.processor.encode_sample(state, action, np.ones_like(action,bool))
    assert encoded.shape == mask.shape == (12,H,32) and not mask[...,20:].any()
    restored = fixture.processor.physical_action(encoded, state)
    np.testing.assert_allclose(restored, action, atol=2e-7, rtol=1e-6)
    packet = fixture.processor.robodojo_actions(encoded,state)
    np.testing.assert_allclose(packet[...,[7,15]], action[...,[9,19]], atol=1e-7)
    for off,qi in ((0,0),(10,8)):
        q = packet[...,qi+3:qi+7]
        actual = Rotation.from_quat(q[...,[1,2,3,0]].reshape(-1,4)).as_matrix()
        expect = matrix_from_6d(action[...,off+3:off+9],'columns').reshape(-1,3,3)
        np.testing.assert_allclose(actual,expect,atol=3e-7)


def test_invalid_nan_is_removed_before_geometry_and_padding(fixture):
    state, action, mask = fixture.samples[0]
    _, encoded, padded_mask = fixture.processor.encode_sample(state,action,mask)
    assert np.isfinite(encoded).all() and not encoded[~padded_mask].any()
    assert not padded_mask[:,20:].any()
    clean = action.copy(); clean[-2:] = np.inf
    np.testing.assert_array_equal(fixture.processor.encode_sample(state,clean,mask)[1],encoded)
    partial = mask.copy(); partial[0,3] = False
    with pytest.raises(ValueError, match='jointly valid'):
        fixture.processor.encode_sample(state,action,partial)
    with pytest.raises(ValueError, match='Nonfinite supervised'):
        fixture.processor.encode_sample(state,action,np.ones_like(mask))
    decoded = fixture.processor.physical_action(encoded,state,mask.all(-1))
    assert np.isfinite(decoded).all()


def test_stats_are_fitted_after_geometry_per_valid_train_cell(fixture):
    stats = json.loads(fixture.stats.read_text())
    geom = EE20Geometry(H)
    transformed = np.stack([geom.action_model_view(*s) for s in fixture.samples])
    masks = np.stack([s[2] for s in fixture.samples])
    expected = np.where(masks, transformed, np.nan)
    np.testing.assert_allclose(stats['action']['mean'],np.nanmean(expected,axis=0),atol=1e-12)
    np.testing.assert_allclose(stats['action']['std'],np.maximum(np.nanstd(expected,axis=0,ddof=1),1e-5),atol=1e-12)
    np.testing.assert_array_equal(stats['action']['count'], masks.sum(0))
    assert stats['action']['count'][-1][0] == 6 and stats['action']['count'][0][0] == 12
    with pytest.raises(FileExistsError):
        fit_relative_stats(fixture.samples, fixture.source, fixture.stats,H,'a'*64)
    with pytest.raises(ValueError, match='Insufficient'):
        fit_relative_stats(fixture.samples[:1],fixture.source,fixture.root/'insufficient.json',H,'a'*64)


@pytest.mark.parametrize('field,value', [('coordinate_frame','UMI'),('source_format','row_major'),
                                       ('gripper_convention','millimeters')])
def test_double_frame_and_wrong_contract_are_rejected(fixture,field,value):
    c = json.loads(fixture.source.read_text()); c[field] = value
    with pytest.raises(ValueError,match='Source must declare'):
        validate_source_contract(c)


def test_wrong_reference_hash_and_horizon_are_rejected(fixture):
    c = json.loads(fixture.source.read_text()); c['pose_reference']['action'] = 'different_tool'
    with pytest.raises(ValueError,match='SAME calibrated'):
        validate_source_contract(c)
    with pytest.raises(ValueError,match='Wrong relative normalization'):
        RelativeEE20Processor(fixture.stats,fixture.source,expected_sha='f'*64)
    with pytest.raises(ValueError,match='CURRENT raw'):
        fixture.processor.physical_action(np.zeros((H,32)))
    cfg = OmegaConf.create(OmegaConf.to_container(fixture.dataset_config))
    cfg.action_chunk_size = 50
    with pytest.raises(ValueError,match='horizons differ'):
        processor_from_dataset_config(cfg,fixture.root)
    cfg.action_chunk_size=H; cfg.umi_gripper_space=True
    with pytest.raises(ValueError,match='gripper01 unchanged'):
        processor_from_dataset_config(cfg,fixture.root)


def test_processor_standalone_save_reload_bitwise_and_legacy(fixture,tmp_path):
    target = tmp_path/'standalone'
    fixture.processor.save_pretrained(target)
    # Reload binds source provenance, but does not require source dataset access.
    restored = processor_from_pretrained(target)
    s,a,m = fixture.samples[1]
    expected = fixture.processor.encode_sample(s,a,m)
    actual = restored.encode_sample(s,a,m)
    for x,y in zip(actual,expected):
        np.testing.assert_array_equal(x,y)
    np.testing.assert_array_equal(restored.robodojo_actions(actual[1],s),fixture.processor.robodojo_actions(expected[1],s))
    cpath=target/'processor_config.json'; contract=json.loads(cpath.read_text())
    contract['umi_transform']=False; cpath.write_text(json.dumps(contract))
    with pytest.raises(ValueError,match='inconsistent'):
        processor_from_pretrained(target)
    legacy_stats=tmp_path/'legacy_stats.json'
    legacy_stats.write_text(json.dumps({k:dict(offset=[0.]*20,scale=[1.]*20) for k in ('action','observation.state')}))
    old=tmp_path/'legacy'; EE20Processor(legacy_stats).save_pretrained(old)
    cpath=old/'processor_config.json'; contract=json.loads(cpath.read_text())
    del contract['processor_type']; cpath.write_text(json.dumps(contract))
    assert not processor_from_pretrained(old).relative


def test_real_dataset_consumer_and_terminal_masks(fixture,monkeypatch):
    s,a,m=fixture.samples[1]
    row={'observation.state':torch.from_numpy(s.copy()),'action':torch.from_numpy(a.copy()),
         'task':'Synthetic CPU input only.', 'supervision.ee_valid':torch.ones(H,dtype=torch.bool),
         'source.terminal_padding':torch.zeros(H,dtype=torch.bool),'action_is_pad':torch.zeros(H,dtype=torch.bool)}
    row['source.terminal_padding'][-2]=True;row['action_is_pad'][-1]=True
    row['action'][-2:]=float('nan')
    for cam in CAMERAS:
        row['observation.images.'+cam]=torch.rand(6,3,12,16)
        row['observation.images.'+cam+'_is_pad']=torch.tensor([True]*5+[False])
    class Reader:
        def __init__(self,*args,**kwargs):
            assert kwargs['video_backend']=='pyav' and len(kwargs['delta_timestamps']['action'])==H
        def __len__(self):return 64
        def __getitem__(self,index):return row
    import lerobot.datasets.lerobot_dataset as mod
    monkeypatch.setattr(mod,'LeRobotDataset',Reader)
    ds=EE20Dataset(OmegaConf.create({'dataset':fixture.dataset_config}))
    result=ds[0]
    expected_mask=np.ones((H,20),bool);expected_mask[-2:]=False
    expected=fixture.processor.encode_sample(s,row['action'].numpy(),expected_mask)
    np.testing.assert_array_equal(result['action'].numpy(),expected[1])
    np.testing.assert_array_equal(result['observation.state'][:20].numpy(),expected[0])
    np.testing.assert_array_equal(result['ee20.reference_state'].numpy(),s)
    assert result['ee20.reference_state'].dtype==torch.float32 and result['action_mask'].dtype==torch.bool
    assert not result['action_mask'][-2:].any() and not result['action'][~result['action_mask']].any()
    for cam in MODEL_CAMERAS:
        assert not result['observation.images.'+cam][:-1].any()
    assert torch.isnan(row['action'][-2:]).all(), 'Never rewrite source reader payload'


def test_actual_serving_adapter_inverts_relative_umi(fixture,monkeypatch):
    sys.path.insert(0,str(POLICY.parents[2]))
    from XPolicyLab.policy.Hy_Embodied_05_VLA.benchmark2027_model import EE20Model
    s,a,m=fixture.samples[1]
    encoded=fixture.processor.encode_sample(s,a,m)[1]
    model=object.__new__(EE20Model)
    model.contract=dict(history_size=6,history_interval=20)
    model.processor=fixture.processor;model.execute=10;model.reset()
    original=torch.tensor
    def cpu_tensor(*args,**kwargs):
        if kwargs.get('device')=='cuda':kwargs['device']='cpu'
        return original(*args,**kwargs)
    monkeypatch.setattr(torch,'tensor',cpu_tensor)
    class FakePolicy:
        def forward_evaluate(self,batch):
            np.testing.assert_allclose(batch['observation.state'][0,:20].numpy(),fixture.processor.normalize(s,'observation.state'),atol=2e-6)
            return {'pred':original(encoded[None])}
    model.policy=FakePolicy()
    obs=dict(env_idx=5,instruction='Synthetic CPU serving fixture.',past_gripper_command01=s[[9,19]],state={},vision={})
    for off,arm in ((0,'left'),(10,'right')):
        r=matrix_from_6d(s[off+3:off+9],'columns')
        q=Rotation.from_matrix(r).as_quat()[[3,0,1,2]]
        obs['state'][arm+'_ee_pose']=np.r_[s[off:off+3],q]
    for cam in CAMERAS:
        obs['vision'][cam]={'color':np.zeros((12,16,3),np.uint8)}
    model.update_obs_batch([obs])
    chunk=model.get_action_batch([5])[0]
    packet=np.array([np.r_[x['left_ee_pose'],x['left_ee_joint_state'],x['right_ee_pose'],x['right_ee_joint_state']] for x in chunk])
    expected=ee20_to_robodojo(a[:10])
    for qi in (0,8):
        np.testing.assert_allclose(packet[:,qi:qi+3],expected[:,qi:qi+3],atol=2e-7)
        qa,qb=packet[:,qi+3:qi+7],expected[:,qi+3:qi+7]
        np.testing.assert_allclose(np.abs((qa*qb).sum(-1)),1,atol=2e-7)
        np.testing.assert_allclose(packet[:,qi+7],expected[:,qi+7],atol=1e-7)


def test_relative_policy_requires_mask_and_mutually_exclusive_config():
    from hy_vla import HyVLA, HyVLAConfig
    fake=SimpleNamespace(config=SimpleNamespace(ee20_absolute=False,ee20_relative_umi=True),
        prepare_images=lambda b:(None,None),prepare_language=lambda b:(None,None,None),
        prepare_state=lambda b:torch.zeros(1,32),prepare_action=lambda b:b['action'])
    with pytest.raises(ValueError,match='explicit action_mask'):
        HyVLA.forward(fake,{'action':torch.zeros(1,H,32)})
    with pytest.raises(ValueError,match='exactly one'):
        HyVLAConfig(ee20_absolute=True,ee20_relative_umi=True)


def test_model_only_cpu_fixture_bundles_processor_source_and_stats(fixture,tmp_path):
    from hy_vla import HyVLAConfig
    from hy_vla.benchmark2027_checkpoint import save_model_only,save_model_view_safe,validate_checkpoint
    class TinyPolicy(torch.nn.Linear):
        def save_pretrained(self,directory):
            directory.mkdir(parents=True)
            save_model_view_safe(self,directory/'model.safetensors')
            HyVLAConfig(ee20_relative_umi=True)._save_pretrained(directory)
            # Explicit fake tokenizer fixture: this checks persistence routing only.
            (directory/'tokenizer.json').write_text('{"CPU_fixture_only":true}')
    base=tmp_path/'synthetic_base';base.mkdir()
    (base/'download_identity.json').write_text('{"CPU_fixture_only":true}')
    cfg=OmegaConf.create(dict(ckpt_save_dir=str(tmp_path/'model_only'),dataset=fixture.dataset_config,
            model={'vla_model_path':str(base)},benchmark2027_qualification=True))
    policy=TinyPolicy(4,4)
    checkpoint=save_model_only(policy,cfg,0)
    manifest=validate_checkpoint(checkpoint)
    files=set(manifest['files'])
    assert {'pretrained_model/model.safetensors','pretrained_model/config.json',
            'pretrained_model/processor_config.json','pretrained_model/normalization_stats.json',
            'pretrained_model/ee20_source_contract.json','pretrained_model/tokenizer.json'}<=files
    assert not any(any(k in f for k in ('training_state','optimizer','distcp','pytorch_model_fsdp')) for f in files)
    assert manifest['qualification'] and not manifest['formal_training_started']
    loaded=processor_from_pretrained(checkpoint/'pretrained_model')
    s,a,m=fixture.samples[1]
    np.testing.assert_array_equal(loaded.robodojo_actions(loaded.encode_sample(s,a,m)[1],s),
                                  fixture.processor.robodojo_actions(fixture.processor.encode_sample(s,a,m)[1],s))
    import safetensors.torch as st
    actual=TinyPolicy(4,4);st.load_model(actual,str(checkpoint/'pretrained_model/model.safetensors'),strict=True)
    x=torch.arange(4,dtype=torch.float32)
    torch.testing.assert_close(actual(x),policy(x),atol=0,rtol=0)


def test_mix24_camera_validity_channel_mask_contract(fixture,monkeypatch):
    s,a,m=fixture.samples[1]
    fixture.dataset_config.camera_keys = ['cam_high', 'cam_left_wrist', 'cam_right_wrist']
    fixture.dataset_config.validity_key = 'action_valid'
    fixture.dataset_config.channel_mask_key = 'action.mask'
    row={'observation.state':torch.from_numpy(s.copy()),'action':torch.from_numpy(a.copy()),
         'task':'Synthetic CPU input only.', 'action_valid':torch.ones(H,dtype=torch.bool),
         'source.terminal_padding':torch.zeros(H,dtype=torch.bool),'action_is_pad':torch.zeros(H,dtype=torch.bool)}
    row['action.mask']=torch.ones(H,20,dtype=torch.bool)
    row['action.mask'][-3]=False
    row['source.terminal_padding'][-2]=True;row['action_is_pad'][-1]=True
    row['action'][-2:]=float('nan')
    for cam in ('cam_high', 'cam_left_wrist', 'cam_right_wrist'):
        row['observation.images.'+cam]=torch.rand(6,3,12,16)
        row['observation.images.'+cam+'_is_pad']=torch.tensor([True]*5+[False])
    class Reader:
        def __init__(self,*args,**kwargs):
            assert kwargs['video_backend']=='pyav' and len(kwargs['delta_timestamps']['action'])==H
        def __len__(self):return 64
        def __getitem__(self,index):return row
    import lerobot.datasets.lerobot_dataset as mod
    monkeypatch.setattr(mod,'LeRobotDataset',Reader)
    ds=EE20Dataset(OmegaConf.create({'dataset':fixture.dataset_config}))
    result=ds[0]
    expected_mask=np.ones((H,20),bool);expected_mask[-3:]=False
    expected=fixture.processor.encode_sample(s,row['action'].numpy(),expected_mask)
    np.testing.assert_array_equal(result['action'].numpy(),expected[1])
    np.testing.assert_array_equal(result['observation.state'][:20].numpy(),expected[0])
    np.testing.assert_array_equal(result['ee20.reference_state'].numpy(),s)
    assert result['ee20.reference_state'].dtype==torch.float32 and result['action_mask'].dtype==torch.bool
    assert not result['action_mask'][-2:].any() and not result['action'][~result['action_mask']].any()
    for cam in MODEL_CAMERAS:
        assert not result['observation.images.'+cam][:-1].any()
    assert torch.isnan(row['action'][-2:]).all(), 'Never rewrite source reader payload'
