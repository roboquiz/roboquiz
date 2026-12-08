"""Prepare immutable LeRobot v3 exports; normalization always comes from training."""
import argparse
import json
import shutil
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from common import CAMERAS, align_actions, sha256, save_json

def prepare(data, split, stats_path, output, evaluation=False):
    data, output = Path(data).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output/'manifest.json').exists():
        raise FileExistsError('Use a new preparation directory; manifests are immutable')
    stats = json.loads(Path(stats_path).read_text())
    quantiles = stats['features']['action']
    members = {}
    if evaluation:
        index = json.loads((data/'EVALUATION_INDEX.json').read_text())
        leaves = [(g['path'], g['task'], g['family']) for g in index['groups']]
    else:
        split = Path(split)
        lists = {s: [json.loads(line) for line in (split/f'{s}_members.jsonl').read_text().splitlines() if line.strip()] for s in ['train', 'val']}
        train_ids = {m['physical_group'] for m in lists['train']}
        val_ids = {m['physical_group'] for m in lists['val']}
        assert not train_ids & val_ids, 'Physical episode leakage between train and val'
        assert stats['training_members_sha256'] == sha256(split/'train_members.jsonl')
        for s, rows in lists.items():
            for member in rows:
                ep = int(member['episode_index'])
                assert ep not in members
                members[ep] = dict(member, split=s)
        leaves = [('', None, None)]
    records = []; found = set()
    for relative, task, family in leaves:
        leaf = data/relative
        info = json.loads((leaf/'meta/info.json').read_text())
        assert info['fps'] == 25
        for f in sorted((leaf/'meta/episodes').rglob('*.parquet')):
            for row in pq.read_table(f).to_pylist():
                ep = int(row['episode_index'])
                if not evaluation and ep not in members: continue
                member = members.get(ep, {}) if not evaluation else {}
                path = leaf/info['data_path'].format(chunk_index=row['data/chunk_index'], file_index=row['data/file_index'])
                if member.get('parquet_sha256'):
                    assert sha256(path) == member['parquet_sha256'], path
                table = pq.read_table(path)
                table = table.filter(pa.compute.equal(table['episode_index'], ep))
                n = len(table)
                assert n == row['length'] and n >= 16
                assert np.array_equal(np.asarray(table['frame_index']), np.arange(n))
                assert np.allclose(np.asarray(table['timestamp']), np.arange(n)/25, atol=5e-5)
                if member: assert n == member['frames']
                actions = np.asarray(table['action'].to_pylist(), np.float32)
                valid = np.asarray(table['action_valid'], bool) & np.asarray(table['action.mask'].to_pylist(), bool).all(1)
                valid &= ~np.asarray(table['source.terminal_padding'], bool)
                diagnostic = np.asarray(table['source.diagnostic_only'], bool)
                if not evaluation: valid &= ~diagnostic
                actions, starts = align_actions(actions, valid, quantiles['q01'], quantiles['q99'])
                assert len(starts), (relative, ep, 'No valid 16-frame windows')
                base = '/'.join(x for x in [relative, f'episode_{ep:06d}'] if x)
                arrays = output/'arrays'/f'{base}.npz'; arrays.parent.mkdir(parents=True, exist_ok=True)
                np.savez(arrays, actions=actions, valid_starts=starts)
                for camera, video_key in CAMERAS.items():
                    prefix = f'videos/{video_key}/'
                    video = leaf/info['video_path'].format(video_key=video_key, chunk_index=row[prefix+'chunk_index'], file_index=row[prefix+'file_index'])
                    assert video.is_file(), video
                    begin, end = row[prefix+'from_timestamp'], row[prefix+'to_timestamp']
                    assert abs((end-begin)*25-n) < 0.01
                    records.append(dict(key=base+'/'+camera, camera=camera, video_key=video_key,
                        video=str(video), video_bytes=video.stat().st_size, video_mtime_ns=video.stat().st_mtime_ns,
                        from_timestamp=begin, frames=n, episode_index=ep,
                        split='evaluation' if evaluation else member['split'], task=task or member['task'],
                        family=family, instruction=row['tasks'], physical_group=member.get('physical_group'),
                        diagnostic_frames=int(diagnostic.sum()), arrays=str(arrays.relative_to(output)),
                        arrays_sha256=sha256(arrays)))
                found.add(ep)
    if not evaluation: assert found == set(members), 'Missing training split members'
    if evaluation: assert len(records) == int(index['episodes'])*3
    if not evaluation:
        for name in ['train_members.jsonl','val_members.jsonl']:
            shutil.copy2(split/name,output/name)
    save_json(output/'normalization_stats.json', stats)
    manifest = dict(schema='irasim_threeview.v1', cameras=CAMERAS, dataset=str(data),
        normalization_sha256=sha256(stats_path), fps=25, num_frames=16, video_size=[256,320],
        alignment='action[t] reaches RGB[t+1]; RGB latency already fixed in canonical export',
        mode='three independent camera streams, shared model weights', records=records)
    save_json(output/'manifest.json', manifest)
    print(json.dumps({'camera_streams':len(records), 'episodes':len(records)//3, 'output':str(output)}))

if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data', required=True); p.add_argument('--split')
    p.add_argument('--stats', required=True, help='Training normalization_stats.json, never evaluation stats')
    p.add_argument('--output', required=True); p.add_argument('--evaluation', action='store_true')
    a=p.parse_args()
    if not a.evaluation and not a.split: p.error('--split is required for training')
    prepare(a.data,a.split,a.stats,a.output,a.evaluation)
