"""Read-only CPU qualification of the assigned mix24 population and G05 processor."""
from pathlib import Path
import json,os,time,traceback
import numpy as np
import torch
import pyarrow.parquet as pq
from hydra.utils import instantiate
from benchmark2027_data import *
from benchmark2027_train import compose_config,validate_contract
from benchmark2027_qualify import mask_contract

def run(out):
    began=time.monotonic();out=Path(out);out.mkdir(parents=True,exist_ok=True)
    cfg=compose_config(profile='benchmark2027_ee20_mix24_fm_only_100k')
    validate_contract(cfg)
    ds=EE20Dataset(cfg.data.root);root=ds.root
    norm=EE20Normalizer(ds.stats_path,MIX24_STATS_SHA)
    export=json.loads((root/'meta/export_validation.json').read_text())
    assert export['passed'] and export['episodes']==2400 and export['scenes']==24
    components={}
    for name,expected in export['components'].items():
        actual=sha256(root/name);assert actual==expected,(name,actual,expected);components[name]=actual
    assert sha256(root/'PAYLOAD_HASHES.json')==export['payload_hash_manifest_sha256']
    payload=json.loads((root/'PAYLOAD_HASHES.json').read_text())
    files={};videos={};rows=valid_rows=0;scene_counts={};windows=[]
    previous_to=0
    for e in ds.episodes:
        assert e['dataset_from_index']==previous_to;previous_to=e['dataset_to_index']
        data=root/ds.info['data_path'].format(chunk_index=e['data/chunk_index'],file_index=e['data/file_index'])
        files[str(data.relative_to(root))]=data
        for cam in CAMERAS:
            source=ds.contract['head_camera'] if cam=='cam_head' else cam
            key='observation.images.'+source
            path=root/ds.info['video_path'].format(video_key=key,chunk_index=e[f'videos/{key}/chunk_index'],file_index=e[f'videos/{key}/file_index'])
            rel=str(path.relative_to(root));assert path.is_file() and path.stat().st_size==payload[rel]['bytes'];videos[rel]=payload[rel]
    for i,(rel,path) in enumerate(sorted(files.items())):
        assert sha256(path)==payload[rel]['sha256'],rel
        t=pq.read_table(path);d=t.to_pydict();n=t.num_rows;rows+=n
        v=np.asarray(d['action_valid'],bool).reshape(-1);terminal=np.asarray(d['source.terminal_padding'],bool).reshape(-1)
        assert np.array_equal(v,~terminal)
        a=np.asarray(d['action'],np.float32);state=np.asarray(d['observation.state'],np.float32)
        assert a.shape==(n,20) and state.shape==(n,20)
        assert np.isfinite(a[v]).all() and np.isfinite(state).all()
        mask=np.asarray(d['action.mask'],bool);assert np.array_equal(mask,np.broadcast_to(v[:,None],a.shape))
        valid_rows+=int(v.sum())
        sid=np.asarray(d['source.scene_id']).reshape(-1);assert np.unique(sid).size==1
        scene_counts[int(sid[0])]=scene_counts.get(int(sid[0]),0)+1
        ep=np.asarray(d['episode_index']);assert np.unique(ep).size==1
        e=ds.episodes[int(ep[0])];assert n==e['length']
        assert np.array_equal(d['index'],np.arange(e['dataset_from_index'],e['dataset_to_index']))
        assert np.array_equal(d['frame_index'],np.arange(n))
        np.testing.assert_allclose(d['timestamp'],np.arange(n)/25,atol=1e-4,rtol=1e-6)
        obs=np.asarray(d['source.observation_frame_index']);target=np.asarray(d['source.target_frame_index'])
        assert (target[v]>obs[v]).all()  # Source families have distinct native tick scales; no extra shift.
        for key in ('action','observation.state'):
            values=a[v] if key=='action' else state
            for start in (3,13):
                R=rot6d_to_matrix(values[:,start:start+6])
                np.testing.assert_allclose(np.linalg.det(R),1,atol=1e-5)
            normed=norm.normalize(values,key)
            np.testing.assert_array_equal(normed[:,ROTATION],values[:,ROTATION])
            assert (values[:,[9,19]]>=-1e-5).all() and (values[:,[9,19]]<=1+1e-5).all()
        for task in np.unique(d['task_index']):assert ds.tasks[int(task)] in e['tasks']
        if i%200==0:print('numeric_files',i,'frames',rows,flush=True)
    assert rows==1437987 and valid_rows==1436655 and len(scene_counts)==24 and set(scene_counts.values())=={100}
    processor=instantiate(cfg.model.processor);processor.eval();ds.set_processor(processor)
    shapes=[]
    # One representative episode per scene, three temporal positions; bounded RGB decode only.
    for e in ds.episodes[::100]:
        for local in (0,e['length']//2,e['length']-1):
            index=e['dataset_from_index']+local
            row,a,mask,lang,ep=ds.raw(index)
            assert np.isfinite(a).all() and not mask[max(0,e['length']-local):].any()
            sample=ds[index]
            assert sample['action'].shape==(32,27) and sample['proprio'].shape==(1,27)
            assert sample['action_dim_is_pad'][20:].all() and not sample['action_dim_is_pad'][:20].any()
            assert (sample['action'][:,20:]==0).all() and (sample['action'][sample['action_is_pad']]==0).all()
            assert torch.isfinite(sample['action']).all() and torch.isfinite(sample['proprio']).all()
            assert sample['samples']['command'] and isinstance(sample['samples']['command'],str)
            assert int(sample['action_is_pad'].sum())==int((~mask.all(-1)).sum())
            shapes.append(dict(index=index,episode=e['episode_index'],valid=int(mask[:,0].sum()),pixels={k:list(v.shape) for k,v in sample['pixel_values'].items()}))
        print('processor_scene',e['episode_index']//100,flush=True)
    result=dict(status='PASS',scope='CPU population/processor/mask only',dataset=str(root),normalization_sha256=MIX24_STATS_SHA,
        scenes=len(scene_counts),episodes=len(ds.episodes),frames=rows,valid_action_frames=valid_rows,
        physical_video_files=len(videos),episode_camera_views=7200,parquet_files=len(files),
        all_numeric_files_sha_verified=True,video_hashes='reuse verified immutable export credentials; file paths/sizes rechecked, bounded decode only',
        components=components,info_sha256=sha256(root/'meta/info.json'),payload_hash_manifest_sha256=sha256(root/'PAYLOAD_HASHES.json'),
        mask=mask_contract(),processor_samples=shapes,cuda_available=torch.cuda.is_available(),
        training_started=False,optimizer_updates=0,elapsed_seconds=time.monotonic()-began)
    (out/'cpu_gate.json').write_text(json.dumps(result,indent=2)+'\n')
    return result

if __name__=='__main__':
    import sys
    try:r=run(sys.argv[1]);print(json.dumps({k:v for k,v in r.items() if k!='processor_samples'},indent=2))
    except Exception:
        Path(sys.argv[1]).mkdir(parents=True,exist_ok=True)
        (Path(sys.argv[1])/'failure.txt').write_text(traceback.format_exc());raise
