"""Success-only EE path/time efficiency against the exact recorded episode."""
import json
import re
from pathlib import Path
import numpy as np

import os
DEFAULT_REFERENCE_ROOT = (
    os.environ.get('ROBOQUIZ_EVAL_DATA_ROOT')
    or os.environ.get('ROBOEXAM_EVAL_DATA_ROOT')
    or ('./data/roboquiz/data/eval' if os.path.isdir('./data/roboquiz/data/eval') else './data/evaluation24')
)


def trajectory(times, positions):
    t = np.asarray(times, dtype=float)
    p = np.asarray(positions, dtype=float)
    if len(t) < 2 or p.shape != (len(t), 2, 3) or not np.isfinite(t).all() or not np.isfinite(p).all():
        raise ValueError('missing/nonfinite dual-arm EE samples')
    dt = np.diff(t)
    if np.any(dt <= 0) or np.any(dt > .100001):
        raise ValueError('nonmonotonic timestamps or EE sample gap > 0.1 s')
    lengths = np.linalg.norm(np.diff(p, axis=0), axis=2).sum(axis=0)
    return dict(path_length_m=float(lengths.sum()),
                arm_path_length_m=dict(zip(('left_arm', 'right_arm'), map(float, lengths))),
                duration_s=float(t[-1]-t[0]), sample_count=len(t))


def resolve_reference(root, task, seed):
    matches = []
    if not task or seed is None:
        raise ValueError('missing task/seed reference identity')
    # A seed can occur in multiple OOD variants: never silently pick one.
    root = Path(root)
    direct_dataset = (root/'meta/recorded_ee20_contract.json').exists()
    search_root = root if direct_dataset else root/task
    for contract_path in search_root.rglob('recorded_ee20_contract.json'):
        contract = json.loads(contract_path.read_text())
        dataset = contract_path.parent.parent
        by_id = {record.get('episode_id'): record for record in contract.get('records', [])
                 if record.get('task') == task}
        for mapping_path in sorted((dataset/'meta/source_mapping').glob('episode-*.json')):
            mapping = json.loads(mapping_path.read_text())
            episode_id = mapping.get('source_episode_id', mapping.get('episode_id'))
            record = by_id.get(episode_id)
            if record is None:
                continue
            index = int(mapping.get('episode_index', mapping_path.stem.rsplit('-', 1)[-1]))
            # Current batch passes each task/split dataset root. Its logged seed
            # is the local episode index for OOD; ID may log the source seed.
            source_seed = re.search(r'_seed_(\d+)\.', Path(record.get('hdf', '')).name)
            index_matches = direct_dataset and int(seed) == index
            source_seed_matches = source_seed and int(source_seed[1]) == int(seed)
            if index_matches or source_seed_matches:
                if mapping.get('source_hdf5') and Path(mapping['source_hdf5']) != Path(record['hdf']):
                    raise ValueError(f'reference HDF mismatch: {mapping_path}')
                matches.append((dataset, index, record, mapping_path))
    if len(matches) != 1:
        raise ValueError(f'reference task/seed has {len(matches)} matches; exact unique identity required')
    return matches[0]


def load_reference(root, task, seed):
    import pyarrow.parquet as pq
    dataset, index, record, mapping_path = resolve_reference(root, task, seed)
    info = json.loads((dataset/'meta/info.json').read_text())
    names = info['features']['observation.state']['names']
    indices = [[names.index(side+'_'+axis) for axis in ('x', 'y', 'z')] for side in ('left', 'right')]
    rows, files = [], []
    for path in sorted((dataset/'data').rglob('*.parquet')):
        table = pq.read_table(path, columns=['episode_index', 'observation.state', 'source.sim_time_seconds',
                                            'source.diagnostic_only'], filters=[('episode_index', '=', index)])
        part = table.to_pylist()
        if part:
            files.append(str(path)); rows.extend(part)
    # terminal_padding refers to the next-action target, not the measured observation.
    if any(row['source.diagnostic_only'] for row in rows):
        raise ValueError('reference contains diagnostic-only observations')
    result = trajectory([r['source.sim_time_seconds'] for r in rows],
                        [[[r['observation.state'][i] for i in arm] for arm in indices] for r in rows])
    result.update(episode_index=index, source_episode_id=record['episode_id'],
                  source_directory=record['directory'], mapping_file=str(mapping_path), parquet_files=files)
    return result


def efficiency_metrics(states, events, meta, success, reference_root=DEFAULT_REFERENCE_ROOT):
    result = dict(available=False, success=success, path_efficiency=None, time_efficiency=None,
                  time_to_success_s=None, reference=None,
                  definition='success only; PE=Lref/max(L,Lref); TE=Tref/max(T,Tref); dual-arm EE translation sum; simulation seconds')
    if success is not True:
        result['reason'] = 'episode failed' if success is False else 'official success unavailable'
        return result
    try:
        final_times = [float(r['sim_time_s']) for r in events
                       if r.get('event') == 'completed' and r.get('subtask') in ('reward_final', 'final_reward')
                       and isinstance(r.get('sim_time_s'), (int, float))]
        used = states
        result['endpoint_source'] = 'last_observation_of_officially_successful_episode'
        if final_times:
            end = min(final_times)
            used = [r for r in states if r['sim_time_s'] <= end + 1e-8]
            if not used:
                raise ValueError('final success event precedes first EE observation')
            if abs(used[-1]['sim_time_s']-end) > 1e-6:
                following = next((r for r in states if r['sim_time_s'] > end), None)
                if following is None or following['sim_time_s'] - used[-1]['sim_time_s'] > .100001:
                    raise ValueError('final success event cannot be interpolated from EE observations')
                before = used[-1]
                fraction = (end - before['sim_time_s']) / (following['sim_time_s'] - before['sim_time_s'])
                arms = {}
                for arm in ('left_arm', 'right_arm'):
                    p0 = np.asarray(before['arms'][arm]['ee_pose'][:3], dtype=float)
                    p1 = np.asarray(following['arms'][arm]['ee_pose'][:3], dtype=float)
                    arms[arm] = {'ee_pose': (p0 + fraction * (p1 - p0)).tolist()}
                used = [*used, {'sim_time_s': end, 'arms': arms}]
                result['endpoint_interpolated'] = True
            result['endpoint_source'] = 'final_reward_completed'
        actual = trajectory([r['sim_time_s'] for r in used],
                            [[r['arms'][a]['ee_pose'][:3] for a in ('left_arm', 'right_arm')] for r in used])
        reference = load_reference(reference_root, meta.get('task'), meta.get('seed'))
        result.update(actual=actual, reference=reference)
        if reference['path_length_m'] <= 0 or reference['duration_s'] <= 0:
            raise ValueError('reference path or duration is zero')
        result.update(available=True,
                      path_efficiency=reference['path_length_m']/max(actual['path_length_m'], reference['path_length_m']),
                      time_efficiency=reference['duration_s']/max(actual['duration_s'], reference['duration_s']),
                      time_to_success_s=actual['duration_s'])
    except (ValueError, KeyError, TypeError, OSError, ImportError) as exc:
        result['reason'] = str(exc)
    return result
