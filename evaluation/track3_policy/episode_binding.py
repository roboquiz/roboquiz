"""Load the exact scene's instruction and initialization contract."""
import hashlib
import json
import os
from pathlib import Path


RULE_PROFILES = frozenset(('t3', 'strict'))


def resolve_rule_profile(rule_profile=None):
    """Resolve rule profile from explicit argument or ``ROBOQUIZ_RULE_PROFILE`` (default ``'t3'``)."""
    raw = os.environ.get('ROBOQUIZ_RULE_PROFILE') if rule_profile is None else rule_profile
    profile = 't3' if raw is None or not str(raw).strip() else str(raw).strip().lower()
    if profile not in RULE_PROFILES:
        raise ValueError(f"unsupported rule_profile {raw!r}; expected one of {sorted(RULE_PROFILES)}")
    return profile


def _read_json(path):
    if path.is_file():
        return json.loads(path.read_text())
    return {}


def resolve_episode_layout_path(env, env_idx):
    """Resolve ``(episode_dir, layout_path)`` for ``env_idx`` or ``None``."""
    paths = getattr(env, 'evaluation_episode_dirs', None)
    if paths is not None:
        directory = Path(paths[env_idx])
        return directory, directory / 'layout.json'
    single = os.environ.get('SINGLE_LAYOUT') or os.environ.get('ROBOQUIZ_LAYOUT_PATH') or os.environ.get('ROBOEXAM_LAYOUT_PATH')
    if single and getattr(env, 'num_envs', 1) == 1:
        candidate = Path(single)
        if not candidate.is_dir():
            return candidate.parent, candidate
    seed_manager = getattr(env, 'seed_manager', None)
    seed = env.env_seeds[env_idx] if seed_manager is not None else None
    seed_info = getattr(seed_manager, 'seed_info', None) or {}
    info = seed_info.get(seed) or (seed_manager.get_seed_scene_info(seed) if seed_manager is not None else {})
    if info and info.get('scene_layout'):
        layout_path = Path(info['scene_layout'])
        return layout_path.parent, layout_path
    return None


def _load_manifest(directory):
    manifest = {}
    for name in ('scene_manifest.json', 'episode_manifest.json', 'RAW_B_OOD_ADMISSION.v1.json'):
        loaded = _read_json(directory / name)
        if loaded:
            manifest = dict(loaded)
            break
    if not manifest:
        return {}
    task_name = manifest.get('task_name') or manifest.get('task_id') or manifest.get('task')
    if task_name and 'task_name' not in manifest:
        manifest['task_name'] = task_name
    for override_name in ('delivery_case.json', 'evaluation_entry.v1.json'):
        override = _read_json(directory / override_name)
        instr = override.get('instruction')
        if isinstance(instr, str) and instr.strip():
            manifest['instruction'] = instr
            break
    if not manifest.get('layout_sha256'):
        probe = _read_json(directory / 'dynamic_probe.json')
        layout_sha = (probe.get('layout') or {}).get('sha256')
        if layout_sha:
            manifest['layout_sha256'] = layout_sha
    return manifest


def load_episode(env, env_idx, require_manifest=True, rule_profile=None):
    profile = resolve_rule_profile(rule_profile)
    resolved = resolve_episode_layout_path(env, env_idx)
    if resolved is None:
        if not require_manifest:
            lm = env.scene_manager.layout_manager
            layout = {kind: {'loaded': lm.get_layout_records(env_idx, kind)}
                      for kind in ('Rigid', 'Articulation', 'Garment', 'Geometry')}
            return layout, {}, {}
        raise ValueError('prompt evaluation requires episode manifest alongside its loaded scene layout')
    directory, layout_path = resolved
    manifest = _load_manifest(directory)
    if require_manifest and not manifest:
        raise ValueError(f'missing episode instruction manifest in {directory}')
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
    if env.task_name == 'hold_water_mug' and initial and profile == 't3':
        # Track 3 policy evaluation uses the 0.80 effective water-retention gate;
        # the strict profile preserves the episode source threshold (0.95).
        initial['fluid']['tolerance']['percentage_threshold'] = 0.80
    return layout, manifest, initial
