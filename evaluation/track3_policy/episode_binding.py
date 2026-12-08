"""Load the exact scene's instruction and initialization contract."""
import hashlib
import json
import os
from pathlib import Path


def load_episode(env, env_idx, require_manifest=True):
    paths = getattr(env, 'evaluation_episode_dirs', None)
    if paths is not None:
        directory = Path(paths[env_idx])
        layout_path = directory / 'layout.json'
    elif (os.environ.get('SINGLE_LAYOUT') or os.environ.get('ROBOEXAM_LAYOUT_PATH')) and env.num_envs == 1:
        layout_path = Path(os.environ.get('SINGLE_LAYOUT') or os.environ['ROBOEXAM_LAYOUT_PATH'])
        directory = layout_path.parent
    else:
        seed_manager = getattr(env, 'seed_manager', None)
        seed = env.env_seeds[env_idx] if seed_manager is not None else None
        seed_info = getattr(seed_manager, 'seed_info', None) or {}
        info = seed_info.get(seed) or (seed_manager.get_seed_scene_info(seed) if seed_manager is not None else {})
        if info and info.get('scene_layout'):
            layout_path = Path(info['scene_layout'])
            directory = layout_path.parent
        elif not require_manifest:
            lm = env.scene_manager.layout_manager
            layout = {kind: {'loaded': lm.get_layout_records(env_idx, kind)}
                      for kind in ('Rigid', 'Articulation', 'Garment', 'Geometry')}
            return layout, {}, {}
        else:
            raise ValueError('prompt evaluation requires episode manifest alongside its loaded scene layout')
    manifest_path = directory / 'scene_manifest.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if require_manifest and not manifest:
        raise ValueError(f'missing episode instruction manifest: {manifest_path}')
    raw = layout_path.read_bytes()
    layout = json.loads(raw)
    if manifest.get('layout_sha256'):
        raw_hash = hashlib.sha256(raw).hexdigest()
        compact = json.dumps(layout, separators=(',', ':')).encode()
        compact_hash = hashlib.sha256(compact).hexdigest()
        if manifest['layout_sha256'] not in (raw_hash, compact_hash):
            raise ValueError(f'episode manifest/layout hash mismatch: {directory}')
    task = manifest.get('task_name', manifest.get('task_id'))
    if task and task != env.task_name:
        raise ValueError(f'episode task mismatch: {task} != {env.task_name}')
    initial_path = directory / 'task_initial_state.json'
    initial = json.loads(initial_path.read_text()) if initial_path.exists() else {}
    if env.task_name == 'hold_water_mug' and initial:
        # Score and reward must use the same current water-retention gate.
        # This runtime copy leaves the original episode source untouched.
        initial['fluid']['tolerance']['percentage_threshold'] = 0.80
    return layout, manifest, initial
