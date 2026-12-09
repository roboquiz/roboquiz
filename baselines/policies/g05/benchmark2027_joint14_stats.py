"""Read-only numeric audit and absolute joint14 population statistics (no videos)."""
import os
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pyarrow.parquet as pq

ROOT = (os.environ.get("ROBOQUIZ_TRAIN_DATA_ROOT") or os.environ.get("ROBOEXAM_TRAIN_DATA_ROOT", "./data/clean2400"))

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()

def build(root, output):
    root, output = Path(root).resolve(), Path(output)
    if str(root) != ROOT or output.exists():
        raise ValueError('Registered population and a fresh output directory required')
    output.mkdir(parents=True)
    info = json.loads((root/'meta/info.json').read_text())
    contract = json.loads((root/'meta/recorded_ee20_contract.json').read_text())
    assert 'actually applied Joint14 targets' in contract['auxiliary']['action.joint']
    assert info['fps'] == 25 and info['total_episodes'] == 2400
    for key in ('action.joint', 'observation.joint'):
        assert info['features'][key]['shape'] == [14]
    arrays = {'action.joint': [], 'observation.joint': []}
    files, rows, valid_count = [], 0, 0
    for i, path in enumerate(sorted((root/'data').glob('*/*.parquet'))):
        names = pq.read_schema(path).names
        columns = ['action.joint','observation.joint','action.joint_valid','action_valid',
                   'source.terminal_padding','episode_index','frame_index','index','timestamp']
        pads = [k for k in ('action.joint_is_pad',) if k in names]
        t = pq.read_table(path, columns=columns+pads)
        d = t.to_pydict()
        valid = np.asarray(d['action.joint_valid']) & np.asarray(d['action_valid']) & ~np.asarray(d['source.terminal_padding'])
        for k in pads:
            valid &= ~np.asarray(d[k], dtype=bool).reshape(-1)
        a, s = (np.asarray(d[k],dtype=np.float32) for k in ('action.joint','observation.joint'))
        assert a.shape == s.shape == (len(t),14)
        assert np.isfinite(a[valid]).all() and np.isfinite(s).all()
        assert ((s[:,[6,13]] >= -1e-5) & (s[:,[6,13]] <= 1+1e-5)).all()
        assert ((a[valid][:,[6,13]] >= -1e-5) & (a[valid][:,[6,13]] <= 1+1e-5)).all()
        # Local timestamps are already 25Hz, and global indices stay traceable.
        frame = np.asarray(d['frame_index']); timestamp = np.asarray(d['timestamp'])
        np.testing.assert_allclose(timestamp, frame/25, atol=1e-4, rtol=0)
        arrays['action.joint'].append(a[valid]); arrays['observation.joint'].append(s)
        rows += len(t); valid_count += int(valid.sum())
        files.append(dict(path=str(path.relative_to(root)),bytes=path.stat().st_size,
                          sha256=sha(path),rows=len(t),valid_rows=int(valid.sum())))
        if (i+1)%400 == 0:
            print(json.dumps(dict(files_scanned=i+1,rows=rows)),flush=True)
    assert rows == info['total_frames'] == 1437987
    meta_files = sorted((root/'meta/episodes').glob('*/*.parquet'))
    episodes = []
    for p in meta_files:
        episodes.extend(pq.read_table(p,columns=['episode_index','dataset_from_index','dataset_to_index','length']).to_pylist())
    assert len(episodes) == 2400
    end = 0
    for idx, e in enumerate(episodes):
        assert e['episode_index'] == idx and e['dataset_from_index'] == end
        assert e['dataset_to_index'] - end == e['length']; end = e['dataset_to_index']
    assert end == rows
    stats = dict(schema_version='g05.absolute_joint14.affine.v1',dataset=str(root),
                 action_representation='joint14_absolute',relative_actions=False,
                 normalization='exact pooled q01/q99 affine, no clipping',
                 action_validity='action_valid AND action.joint_valid AND NOT source.terminal_padding AND NOT action.joint_is_pad(if present)',
                 episodes=len(episodes),frames=rows,valid_action_rows=valid_count,
                 source_identity={str(p.relative_to(root)):sha(p) for p in
                     [root/'meta/info.json',root/'meta/tasks.parquet',root/'meta/recorded_ee20_contract.json',*meta_files]},
                 numeric_manifest_sha256=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest())
    for key, chunks in arrays.items():
        value = np.concatenate(chunks)
        low, high = np.quantile(value, [.01,.99], axis=0).astype(np.float32)
        stats[key] = dict(count=len(value), q01=low.tolist(),q99=high.tolist(),
                          offset=((low+high)/2).tolist(),scale=np.maximum((high-low)/2,1e-8).tolist(),
                          min=value.min(0).tolist(),max=value.max(0).tolist(),
                          mean=value.mean(0,dtype=np.float64).tolist(),std=value.std(0,dtype=np.float64).tolist())
    stats_file=output/'joint14_absolute_norm_stats.v1.json'
    stats_file.write_text(json.dumps(stats,indent=2,sort_keys=True)+'\n')
    (output/'numeric_inventory.json').write_text(json.dumps(files,indent=2)+'\n')
    result=dict(status='PASS',dataset=str(root),episodes=len(episodes),frames=rows,
                valid_action_rows=valid_count,physical_dim=14,absolute_targets=True,
                stats_path=str(stats_file),stats_sha256=sha(stats_file),
                source_unchanged=True,full_video_decode=False,training_started=False,
                gpu_qualification_started=False)
    (output/'numeric_result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)
    return result

if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default=ROOT);p.add_argument('--output',required=True)
    a=p.parse_args();build(a.root,a.output)
