"""Read-only numeric qualification and final-view statistics for a frozen full pool.

Official LeRobot/PyAV handles videos at acceptance/training time. This preparation
reuses export whole-video SHA credentials; it does not decode/re-encode media.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time
import numpy as np
import pyarrow.parquet as pq

P = Path(__file__).resolve().parent
sys.path.insert(0, str(P/'Hy-Embodied-0.5-VLA'))
from hy_vla.data.benchmark2027_relative import EE20Geometry, STATS_SCHEMA, digest, fit_relative_stats


def write(path, value):
    with path.open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')


def merge(acc, values, active):
    active = np.broadcast_to(active, values.shape)
    n, mean, m2 = acc
    nb = active.sum(0).astype(np.float64)
    mb = np.where(active, values, 0).sum(0)/np.maximum(nb, 1)
    m2b = np.where(active, (values-mb)**2, 0).sum(0)
    total = n+nb
    delta = mb-mean
    mean += delta*nb/np.maximum(total, 1)
    m2 += m2b + delta**2*n*nb/np.maximum(total, 1)
    n += nb


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a=p.parse_args(); start=time.monotonic(); a.out.mkdir(parents=True, exist_ok=True)
    assert not (a.out/'normalization_stats.json').exists(), 'Refuse population overwrite'
    info=json.loads((a.root/'meta/info.json').read_text())
    export=json.loads((a.root/'meta/export_validation.json').read_text())
    assert info['total_episodes']==2400 and info['total_frames']==1437987 and info['fps']==25
    assert export['passed'] and export['episodes']==2400 and export['scenes']==24
    for rel, sha in export['components'].items():
        assert digest(a.root/rel)==sha, ('export evidence changed', rel)
    assert digest(a.root/'PAYLOAD_HASHES.json')==export['payload_hash_manifest_sha256']
    mapping=[json.loads(l) for l in (a.root/'SAMPLE_MAPPING.jsonl').read_text().splitlines()]
    assert len(mapping)==2400 and sorted(r['episode_index'] for r in mapping)==list(range(2400))
    counts=Counter(r['task'] for r in mapping)
    assert len(counts)==24 and set(counts.values())=={100}
    # Current source payload hashes are freshly checked for all numerical+metadata
    # inputs. Immutable video SHA is inherited from export, with current size/stat.
    hashes={}
    for folder in ('data','meta'):
        for f in sorted((a.root/folder).rglob('*')):
            if f.is_file():
                hashes[str(f.relative_to(a.root))]=dict(sha256=digest(f), bytes=f.stat().st_size)
    for rel in ('SAMPLE_MAPPING.jsonl','SCENE_COUNTS.csv','PAYLOAD_HASHES.json','meta/recorded_ee20_contract.json','provenance/INVENTORY2400.v1.json'):
        f=a.root/rel; hashes[rel]=dict(sha256=digest(f),bytes=f.stat().st_size)
    videos=json.loads((a.root/'PAYLOAD_HASHES.json').read_text())
    vrefs={}
    for rel, entry in videos.items():
        if not rel.startswith('videos/'): continue
        f=a.root/rel; st=f.stat(); assert st.st_size==entry['bytes']
        vrefs[rel]=dict(sha256=entry['sha256'],bytes=st.st_size,mtime_ns=st.st_mtime_ns,
                        inode=st.st_ino,sha_verification='reused_export_full_payload_SHA')
    manifest=dict(schema='hyvla.mix24.full_training_pool.v1',root=str(a.root.resolve()),
        episodes=2400,frames=1437987,scenes=dict(counts),held_out=False,extra_split=False,
        source_payloads=hashes,video_payloads=vrefs,membership=mapping)
    write(a.out/'training_manifest.json',manifest)
    source=dict(schema_version='hyvla.native_ee20_source.v1',
        source_format='ee20_absolute_column_major_rot6d',coordinate_frame='robodojo_environment_local',
        position_unit='m',gripper_convention='normalized01',control_hz=25,
        pose_reference=dict(state='recorded_SDK_measured_EE_link',action='recorded_SDK_measured_EE_link'),
        dataset_root=str(a.root.resolve()),dataset_info_sha256=digest(a.root/'meta/info.json'),
        declared_source_contract_sha256=digest(a.root/'meta/recorded_ee20_contract.json'),
        label_semantics='SDK measured next40ms EE; recorded actual gripper target; no extra target/RGB shift',
        official_supplied_EE_request_used=False,auxiliary_relative_field_consumed=False)
    write(a.out/'ee20_source_contract.json',source)
    H=25; geom=EE20Geometry(H)
    accum={k:[np.zeros(shape),np.zeros(shape),np.zeros(shape)] for k,shape in [('observation.state',(20,)),('action',(H,20))]}
    columns=['observation.state','action','action_valid','action.mask','source.terminal_padding',
             'index','episode_index','frame_index','timestamp','source.diagnostic_only']
    windows=valid_rows=episode_count=0; continuity_error=0.; fixtures=[]
    for fi,f in enumerate(sorted((a.root/'data').rglob('*.parquet'))):
        t=pq.read_table(f,columns=columns)
        def ar(k):
            c=t[k].combine_chunks()
            if hasattr(c,'values'): return c.values.to_numpy(zero_copy_only=False).reshape(len(c),-1)
            return c.to_numpy(zero_copy_only=False)
        indices=ar('index'); np.testing.assert_array_equal(indices,np.arange(windows,windows+len(t)))
        eps=ar('episode_index'); positions=np.r_[0,np.flatnonzero(np.diff(eps))+1,len(t)]
        for lo,hi in zip(positions[:-1],positions[1:]):
            eid=int(eps[lo]); assert eid==episode_count, ('Noncontiguous/split episode payload',eid,episode_count)
            state=ar('observation.state')[lo:hi]; action=ar('action')[lo:hi]
            valid=ar('action_valid')[lo:hi].astype(bool)&~ar('source.terminal_padding')[lo:hi].astype(bool)
            mask=ar('action.mask')[lo:hi].astype(bool)&valid[:,None]
            assert np.isfinite(state).all() and np.isfinite(action[mask]).all()
            assert not ar('source.diagnostic_only')[lo:hi].any()
            np.testing.assert_array_equal(ar('frame_index')[lo:hi],np.arange(hi-lo))
            np.testing.assert_allclose(ar('timestamp')[lo:hi],np.arange(hi-lo)/25,atol=1e-4,rtol=1e-6)
            assert hi-lo==mapping[eid]['frames']
            assert int(valid.sum())==mapping[eid]['valid_frames']
            pose=np.r_[0:9,10:19]
            if len(state)>1:
                delta=np.abs(action[:-1,pose]-state[1:,pose])
                if valid[:-1].any(): continuity_error=max(continuity_error,float(delta[valid[:-1]].max()))
            # Batched stable-Welford merges use exactly the same geometry/population
            # as fit_relative_stats. Numerical agreement is checked below.
            for begin in range(0,len(state),256):
                anchors=np.arange(begin,min(begin+256,len(state)))
                ix=anchors[:,None]+np.arange(H)[None,:]; inside=ix<len(state); clip=np.minimum(ix,len(state)-1)
                m=mask[clip]&inside[...,None]
                ss=state[anchors]; aa=action[clip]
                sm=geom.state_model_view(ss); am=geom.action_model_view(ss,aa,m)
                merge(accum['observation.state'],sm,np.ones(sm.shape,bool))
                merge(accum['action'],am,m)
                if len(fixtures)<128:
                    fixtures.extend((ss[j],aa[j],m[j]) for j in range(min(len(ss),128-len(fixtures))))
            valid_rows+=int(valid.sum()); windows+=len(state); episode_count+=1
        if fi%100==0: print(json.dumps(dict(files=fi+1,episodes=episode_count,windows=windows,elapsed=time.monotonic()-start)),flush=True)
    assert windows==1437987 and episode_count==2400 and valid_rows==1436655
    # A direct scalar-fitter oracle on 128 actual windows verifies vectorized math.
    oracle=fit_relative_stats(fixtures,a.out/'ee20_source_contract.json',a.out/'scalar_oracle_stats.json',H,
        training_manifest_sha256=digest(a.out/'training_manifest.json'))
    reference=json.loads(oracle.read_text())
    oracle_acc={k:[np.zeros_like(v) for v in acc] for k,acc in accum.items()}
    for ss,aa,m in fixtures:
        merge(oracle_acc['observation.state'],geom.state_model_view(ss)[None],np.ones((1,20),bool))
        merge(oracle_acc['action'],geom.action_model_view(ss,aa,m)[None],m[None])
    result=dict(schema_version=STATS_SCHEMA,source_contract_sha256=digest(a.out/'ee20_source_contract.json'),
                horizon=H,population='valid_training_cells_only',training_manifest_sha256=digest(a.out/'training_manifest.json'))
    for key,(count,mean,m2) in accum.items():
        assert (count>=2).all()
        std=np.sqrt(np.maximum(m2,0)/(count-1)); floor=1e-4 if key=='observation.state' else 1e-5
        result[key]=dict(count=count.tolist(),mean=mean.tolist(),std=np.maximum(std,floor).tolist())
        cn,mn,mn2=oracle_acc[key]
        np.testing.assert_allclose(mn,reference[key]['mean'],atol=1e-11,rtol=1e-10)
        np.testing.assert_allclose(np.maximum(np.sqrt(np.maximum(mn2,0)/(cn-1)),floor),reference[key]['std'],atol=1e-11,rtol=1e-10)
    write(a.out/'normalization_stats.json',result)
    write(a.out/'preparation_result.json',dict(status='PASS',episodes=episode_count,frames=windows,valid_action_frames=valid_rows,
        scenes=dict(counts),held_out=False,extra_split=False,video_files=len(vrefs),next_state_pose_max_abs_error=continuity_error,
        scalar_fitter_oracle_windows=128,training_manifest_sha256=digest(a.out/'training_manifest.json'),
        source_contract_sha256=digest(a.out/'ee20_source_contract.json'),stats_sha256=digest(a.out/'normalization_stats.json'),
        actual_elapsed_seconds=time.monotonic()-start,training_started=False,GPU_qualification=False))
    print('PREPARATION_PASS',time.monotonic()-start,flush=True)

if __name__=='__main__': main()
