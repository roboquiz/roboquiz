"""Read-only CPU inventory/schema audit; does not decode or requalify videos.

Print JSON to stdout. Source datasets and frozen split membership are never changed.
"""
from __future__ import annotations

import os
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq


DEFAULT_ROOT = Path((os.environ.get("ROBOQUIZ_DATA_ROOT") or os.environ.get("ROBOEXAM_DATA_ROOT", "./data")))
DATASET_NAME = 'policy_mix24_clean2400_sdk_ee20_25hz_instruction_20261029_v2'
SPLIT_NAME = 'policy_acwm_mix24_clean2400_group90_10_instruction_20261029_v2'


def fingerprint(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def records(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def audit(root, split_root, *, scan_labels=False):
    info = json.loads((root / 'meta/info.json').read_text())
    inventory = json.loads((root / 'provenance/INVENTORY2400.v1.json').read_text())
    contract = json.loads((root / 'meta/recorded_ee20_contract.json').read_text())
    episodes = pq.read_table(root / 'meta/episodes/chunk-000/file-000.parquet',
        columns=['episode_index', 'length', 'tasks', 'data/chunk_index', 'data/file_index']).to_pylist()
    by_id = {int(row['episode_index']): row for row in episodes}
    lengths = np.array([row['length'] for row in episodes], dtype=np.int64)
    tasks = pq.read_table(root / 'meta/tasks.parquet').to_pylist()
    text_lookup = {int(row['task_index']): row['task'] for row in tasks}
    with (root / 'SCENE_COUNTS.csv').open() as stream:
        scenes = list(csv.DictReader(stream))
    for row in scenes:
        for key in row.keys() - {'task'}:
            row[key] = int(row[key])
        row['mean_seconds'] = row['frames'] / row['episodes'] / info['fps']
    split_rows = {name: records(split_root / f'{name}_members.jsonl')
                  for name in ('train', 'val', 'test')}
    groups = {name: {row['physical_group'] for row in rows}
              for name, rows in split_rows.items()}
    split_counts = {name: dict(episodes=len(rows), physical_groups=len(groups[name]),
        frames=sum(row['frames'] for row in rows),
        valid_action_frames=sum(row['valid_controls'] for row in rows))
        for name, rows in split_rows.items()}
    per_scene_groups = defaultdict(set)
    for row in split_rows['train'] + split_rows['val']:
        per_scene_groups[row['task']].add(row['physical_group'])
    checks = dict(episode_count_matches=len(episodes) == info['total_episodes'] == 2400,
        frames_match=int(lengths.sum()) == info['total_frames'],
        scene_balance=all(row['episodes'] == 100 for row in scenes) and len(scenes) == 24,
        state_and_action_20d=all(info['features'][key]['shape'] == [20]
            for key in ('action', 'observation.state')),
        train_val_physical_groups_disjoint=not (groups['train'] & groups['val']),
        split_covers_dataset=({row['episode_index'] for row in split_rows['train']}
            | {row['episode_index'] for row in split_rows['val']}) == set(by_id),
        split_episode_ids_disjoint=not ({row['episode_index'] for row in split_rows['train']}
            & {row['episode_index'] for row in split_rows['val']}))
    failures = []
    scan = dict(enabled=scan_labels, rows=0, valid_action_rows=0, invalid_action_rows=0,
                max_abs_action_pose_vs_next_state=None, checked_episodes=0)
    if scan_labels:
        scene_lookup = {row['mix_episode_index']: row['task'] for row in inventory['records']}
        pose_slots = np.array([*range(9), *range(10, 19)])
        max_pose_diff = 0.0
        for number, ep in enumerate(episodes, 1):
            path = root / info['data_path'].format(chunk_index=ep['data/chunk_index'],
                file_index=ep['data/file_index'])
            table = pq.read_table(path, columns=['action', 'observation.state', 'action_valid',
                'action.mask', 'frame_index', 'episode_index', 'timestamp', 'task_index'])
            state = np.asarray(table['observation.state'].to_pylist(), dtype=np.float32)
            action = np.asarray(table['action'].to_pylist(), dtype=np.float32)
            valid = np.asarray(table['action_valid'])
            mask = np.asarray(table['action.mask'].to_pylist(), dtype=bool)
            ts = np.asarray(table['timestamp'], dtype=np.float64)
            n = int(ep['length'])
            passed = (len(table) == n and action.shape == state.shape == (n, 20)
                and np.isfinite(state).all() and np.isfinite(action).all()
                and np.array_equal(np.asarray(table['frame_index']), np.arange(n))
                and np.all(np.asarray(table['episode_index']) == ep['episode_index'])
                and np.array_equal(mask, np.broadcast_to(valid[:, None], (n, 20)))
                and np.allclose(ts, np.arange(n) / 25, rtol=0, atol=2e-4)
                and all(text_lookup[int(t)] in ep['tasks'] for t in np.unique(np.asarray(table['task_index']))))
            if not passed:
                failures.append(dict(episode_index=ep['episode_index'], scene=scene_lookup[ep['episode_index']]))
            # Diagnostic only: gripper commands are intentionally not measured states.
            if len(action) > 1 and len(state) == len(action):
                eligible = valid[:-1]
                if eligible.any():
                    max_pose_diff = max(max_pose_diff, float(np.abs(
                        action[:-1][eligible][:, pose_slots] - state[1:][eligible][:, pose_slots]).max()))
            scan['rows'] += len(table)
            scan['valid_action_rows'] += int(valid.sum())
            scan['invalid_action_rows'] += int((~valid).sum())
            scan['checked_episodes'] += 1
            if number % 400 == 0:
                print(f'[AUDIT] {number}/{len(episodes)} episodes', file=sys.stderr, flush=True)
        scan['max_abs_action_pose_vs_next_state'] = max_pose_diff
        checks['all_scanned_label_schema_mask_and_time_checks'] = not failures
        checks['scanned_valid_count_matches_scene_counts'] = scan['valid_action_rows'] == sum(
            row['valid_action_frames'] for row in scenes)
    valid_count = sum(row['valid_action_frames'] for row in scenes)
    return dict(schema='cosmos3_edge_mix24_inventory.v1', dataset=str(root),
        scope='Metadata and optional CPU label checks only; no fresh full video decode or physical replay',
        passed=all(checks.values()), checks=checks, label_scan=scan, label_check_failures=failures,
        totals=dict(scenes=len(scenes), episode_records=len(episodes),
            unique_physical_groups=len(groups['train'] | groups['val']),
            instruction_texts=len(tasks), fps=info['fps'], frames=int(lengths.sum()),
            valid_action_frames=valid_count, invalid_action_frames=int(lengths.sum()) - valid_count,
            official_episodes=sum(row['official'] for row in scenes),
            self_collected_episodes=sum(row['self_collected'] for row in scenes),
            hours=float(lengths.sum() / 25 / 3600)),
        episode_length_frames_quantiles=dict(zip(('min', 'p10', 'p25', 'p50', 'p75', 'p90', 'p95', 'max'),
            np.quantile(lengths, [0, .1, .25, .5, .75, .9, .95, 1]).tolist())),
        scenes=scenes, primary_action_semantics=contract['primary_semantics'],
        coordinate_frame=contract['coordinate_frame'], rotation=contract['rotation'],
        auxiliary_action_semantics=contract['auxiliary'],
        unique_physical_groups_in_duplicate_scenes={name: len(value) for name, value in per_scene_groups.items() if len(value) < 100},
        split=dict(root=str(split_root), counts=split_counts,
            train_val_group_intersection_count=len(groups['train'] & groups['val']),
            train_test_group_intersection_count=len(groups['train'] & groups['test']),
            caveat='Frozen split declares two fold_clothes controlled train/test overlaps; do not describe those conditions as independent held-out trajectories. Test data has since been revised; revalidate its current index before use.'),
        sample_budget=dict(full2400_valid_anchor_reference=valid_count,
            train2160_valid_anchor_reference=split_counts['train']['valid_action_frames'],
            note='Draws / valid anchor count is a window-equivalent exposure, not an exact epoch under task/episode-balanced replacement sampling; overlapping chunks are not independent samples.'),
        fingerprints={name: fingerprint(root / name) for name in ('meta/info.json', 'meta/tasks.parquet',
            'COMPLETE.json', 'SCENE_COUNTS.csv', 'POLICY_CONSUMPTION.json')},
        split_fingerprints={name: fingerprint(split_root / name) for name in ('split_manifest.json',
            'train_members.jsonl', 'val_members.jsonl', 'normalization_stats.json')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT / DATASET_NAME)
    parser.add_argument('--split-root', type=Path, default=DEFAULT_ROOT / SPLIT_NAME)
    parser.add_argument('--scan-labels', action='store_true')
    args = parser.parse_args()
    result = audit(args.root, args.split_root, scan_labels=args.scan_labels)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result['passed'] else 1)
