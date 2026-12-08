"""Simulator state snapshots and sim-side branches (v15 change C; plan section 4).  All behaviour is behind switches, default off.

Capture (PYRUALEAN_SNAPSHOT=1, PYRUALEAN_SNAPSHOT_EVERY=25): inside the simulator process, just before a native take_action_batch
executes (physics does not advance between two actions, so this is the state the policy last observed), a snapshot is written to
<episode>/snapshots/<step>_<reason>/ when the client step is a multiple of EVERY, or when the policy side asked for it with
<episode>/snapshot_requests/<anchor_step>_<forecast_id>.json (written at robo.forecast; invisible to the model).
Each snapshot: physics.npz (object world poses, rigid / dynamic velocities, articulation joints, fluid particle positions and
velocities, every robot articulation's joint positions / velocities / position targets), logical.pkl (reward manager lists and
counters, func_parser state, plain task attributes, controller queue and previous controls, Python / numpy / torch RNG) and
manifest.json (sha256 of both files, sizes, capture time, and everything that could not be captured).
Restore (PYRUALEAN_RESTORE_SNAPSHOT=<snapshot dir>, at attach, before the first policy action): write physics and logical state back,
read back and compare (THRESHOLDS), step physics SETTLE_TICKS times holding the robot targets and measure drift, write everything back
again and re-verify; restore_report.json.  Then PYRUALEAN_BRANCH_MODE:
  replay - re-send the original episode's commanded targets after the snapshot step (PYRUALEAN_BRANCH_SOURCE = original episode dir);
  plan   - execute a forecast's plan.npz joint14 rows (PYRUALEAN_BRANCH_PLAN), recording head / left / right wrist frames at 25 Hz;
  agent  - nothing more here: the native loop continues with the agent from the restored state.
replay / plan write branch_result.json (native verdict through is_episode_end) and end the simulator process.
Native task, reward and score code is never modified; the branch only calls the native take_action_batch / is_episode_end.
"""
import copy
import hashlib
import json
import math
import os
import pickle
import random
import time
from pathlib import Path

import numpy as np

VERSION = 'snapshot_v1'
SWITCH, EVERY = 'PYRUALEAN_SNAPSHOT', 'PYRUALEAN_SNAPSHOT_EVERY'
RESTORE, MODE, SOURCE, PLAN, STEPS = ('PYRUALEAN_RESTORE_SNAPSHOT', 'PYRUALEAN_BRANCH_MODE', 'PYRUALEAN_BRANCH_SOURCE',
                                      'PYRUALEAN_BRANCH_PLAN', 'PYRUALEAN_BRANCH_STEPS')
THRESHOLDS = dict(position_m=0.001, joint_rad=math.radians(0.5), particle_m=0.002)
SETTLE_TICKS = 5
OBJECT_TYPES = ('Rigid', 'Dynamic', 'Articulation', 'Fluid', 'Garment')
REWARD_ATTRS = ('check_list', 'final_check_list', 'query_list', 'trigger_check_list', 'trigger_query_list', 'score_list',
                'score_achieved', 'score_completed_count', 'score_meta', 'score_trigger_meta', 'final_score_list',
                'final_score_achieved', 'final_score_completed_count', 'final_score_meta', '_gated_score_lst')
COUNTER_ATTRS = ('take_action_cnt', 'success', 'end_flag')
TASK_ATTR_SKIP = set(COUNTER_ATTRS) | {'_offline_diagnostics', 'evaluation_episode_dirs'}
ARM_KEYS = ('left_arm_joint_state', 'left_ee_joint_state', 'right_arm_joint_state', 'right_ee_joint_state')


def enabled():
    return os.environ.get(SWITCH) == '1'


def every():
    return max(1, int(os.environ.get(EVERY, '25')))


def _np(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float64)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _plain_data(value, depth=0):
    if depth > 6:
        return False
    if value is None or isinstance(value, (bool, int, float, str, np.integer, np.floating)):
        return True
    if isinstance(value, np.ndarray):
        return value.dtype != object and value.size <= 100000
    if isinstance(value, (list, tuple)):
        return len(value) <= 10000 and all(_plain_data(v, depth + 1) for v in value)
    if isinstance(value, dict):
        return len(value) <= 10000 and all(isinstance(k, (str, int)) and _plain_data(v, depth + 1) for k, v in value.items())
    return False


def _records(env):
    layout = env.scene_manager.layout_manager
    for kind, records in getattr(layout, 'object_records_by_type', {}).items():
        if kind in OBJECT_TYPES:
            for record in records.layout_records_by_env[0]:
                yield kind, record['inst_name'], layout.get_scene_object(0, record['inst_name'])


def capture_physics(env):
    arrays, info, failures = {}, dict(objects={}, robots=[]), []
    for kind, name, obj in _records(env):
        entry = dict(type=kind)
        try:
            if kind == 'Garment':
                raise NotImplementedError('garment particle state is not captured in snapshot_v1')
            if kind == 'Fluid':
                arrays[f'fluid/{name}/positions'] = np.asarray(obj.get_particle_positions()[0], np.float32).reshape(-1, 3)
                velocities = obj.point_instancer.GetVelocitiesAttr().Get()
                arrays[f'fluid/{name}/velocities'] = (np.asarray(velocities, np.float32).reshape(-1, 3) if velocities is not None
                                                      else np.zeros_like(arrays[f'fluid/{name}/positions']))
            else:
                position, orientation = obj.get_world_pose()
                arrays[f'object/{name}/pose'] = np.concatenate([_np(position).reshape(-1)[:3], _np(orientation).reshape(-1)[:4]])
                if kind in ('Rigid', 'Dynamic'):
                    arrays[f'object/{name}/linear_velocity'] = _np(obj.get_linear_velocity()).reshape(-1)[:3]
                    arrays[f'object/{name}/angular_velocity'] = _np(obj.get_angular_velocity()).reshape(-1)[:3]
                if kind == 'Articulation':
                    arrays[f'object/{name}/joint_positions'] = _np(obj.get_joint_positions()).reshape(-1)
                    arrays[f'object/{name}/joint_velocities'] = _np(obj.get_joint_velocities()).reshape(-1)
                    if hasattr(obj, '_capture_drive_targets'):
                        entry['drive_targets'] = {k: (None if v is None else float(v)) for k, v in obj._capture_drive_targets().items()}
        except Exception as error:   # noqa: BLE001 - recorded, never fatal
            failures.append(dict(part='object', name=name, type=kind, error=f'{type(error).__name__}: {error}'[:300]))
        info['objects'][name] = entry
    manager = env.robot_manager
    for index, robot in enumerate(manager.robot_list):
        name = getattr(robot, 'arm_name', None) or f'robot{index}'
        try:
            data = manager.robot_key[index].data
            arrays[f'robot/{index}/joint_pos'] = _np(data.joint_pos)[0]
            arrays[f'robot/{index}/joint_vel'] = _np(data.joint_vel)[0]
            arrays[f'robot/{index}/joint_pos_target'] = _np(data.joint_pos_target)[0]
            info['robots'].append(dict(index=index, name=name, type=getattr(robot, 'type', None)))
        except Exception as error:   # noqa: BLE001
            failures.append(dict(part='robot', name=name, error=f'{type(error).__name__}: {error}'[:300]))
    sim = getattr(env, 'sim', None)
    info['counters'] = dict(take_action_cnt=list(env.take_action_cnt), sim_step_counter=getattr(sim, '_sim_step_counter', None),
                            current_time_step_index=getattr(getattr(sim, 'sim', None), 'current_time_step_index', None),
                            success=[bool(x) for x in getattr(env, 'success', [])], end_flag=[bool(x) for x in getattr(env, 'end_flag', [])])
    return arrays, info, failures


def capture_logical(env):
    logical, failures = {}, []

    def keep(section, key, value):
        try:
            pickle.dumps(value)
            logical.setdefault(section, {})[key] = copy.deepcopy(value)
        except Exception as error:   # noqa: BLE001
            failures.append(dict(part=section, name=key, error=f'{type(error).__name__}: {error}'[:300]))

    rm = getattr(env, 'reward_manager', None)
    if rm is not None:
        for attr in REWARD_ATTRS:
            if hasattr(rm, attr):
                keep('reward_manager', attr, getattr(rm, attr))
        parser = getattr(rm, 'func_parser', None)
        for key, value in (vars(parser).items() if parser is not None else []):
            if key in ('env', 'layout_manager', 'num_envs') or callable(value):
                continue
            keep('func_parser', key, value)
    for key, value in vars(env).items():
        if key.startswith('__') or key in TASK_ATTR_SKIP or not _plain_data(value):
            continue
        keep('task', key, value)
    for key in COUNTER_ATTRS:
        if hasattr(env, key):
            keep('counters', key, list(getattr(env, key)))
    control = getattr(getattr(env, 'robot_manager', None), 'control_manager', None)
    if control is not None:
        keep('control', 'prev_control', getattr(control, 'prev_control', None))
        try:
            keep('control', 'queues', [list(seq.control_seq.queue) for seq in control.control_queue])
        except Exception as error:   # noqa: BLE001
            failures.append(dict(part='control', name='queues', error=f'{type(error).__name__}: {error}'[:300]))
    rng = dict(python=random.getstate(), numpy=np.random.get_state())
    try:
        import torch
        rng['torch'] = torch.get_rng_state()
        if torch.cuda.is_available():
            rng['torch_cuda'] = torch.cuda.get_rng_state_all()
    except Exception as error:   # noqa: BLE001
        failures.append(dict(part='rng', name='torch', error=f'{type(error).__name__}: {error}'[:300]))
    keep('rng', 'state', rng)
    return logical, failures


def capture(env, episode, step, reason):
    started = time.perf_counter()
    folder = Path(episode) / 'snapshots' / f'{int(step):06d}_{reason}'
    folder.mkdir(parents=True, exist_ok=False)
    arrays, info, physics_failures = capture_physics(env)
    logical, logical_failures = capture_logical(env)
    np.savez_compressed(folder / 'physics.npz', **arrays)
    with (folder / 'logical.pkl').open('wb') as stream:
        pickle.dump(logical, stream, protocol=4)
    manifest = dict(version=VERSION, step=int(step), reason=reason, unix=time.time(), info=info,
                    files={n: dict(sha256=_sha(folder / n), bytes=(folder / n).stat().st_size) for n in ('physics.npz', 'logical.pkl')},
                    arrays=sorted(arrays), logical_sections={k: sorted(v) for k, v in logical.items()},
                    failures=physics_failures + logical_failures, capture_ms=(time.perf_counter() - started) * 1000.0)
    (folder / 'manifest.json').write_text(json.dumps(manifest, indent=2, default=str) + '\n')
    return manifest


class Snapshotter:
    """Called by the take_action_batch wrapper before the native call executes."""

    def __init__(self, env, episode, warning):
        self.env, self.episode, self.warning = env, Path(episode), warning
        self.every = every(); self.done = set(); self.handled = set()
        self.requests = self.episode / 'snapshot_requests'

    def before_action(self):
        try:
            step = int(self.env.take_action_cnt[0])
            reasons = []
            if step % self.every == 0 and ('periodic', step) not in self.done:
                reasons.append('periodic')
            if self.requests.is_dir():
                for path in sorted(self.requests.glob('*.json')):
                    if path.name in self.handled:
                        continue
                    request = json.loads(path.read_text())
                    anchor = int(request['anchor_step'])
                    if anchor <= step:
                        self.handled.add(path.name)
                        reasons.append(('forecast_' + str(request.get('forecast_id', path.stem))) + ('' if anchor == step else f'_late{step - anchor}'))
            for reason in reasons:
                self.done.add((reason, step))
                capture(self.env, self.episode, step, reason)
        except Exception as error:   # noqa: BLE001 - snapshots never change the episode
            self.warning(error)


def request(episode, anchor_step, forecast_id):
    """Policy side (robo.forecast): ask the simulator for a snapshot at this anchor step; invisible to the model."""
    folder = Path(episode) / 'snapshot_requests'
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f'{int(anchor_step):06d}_{forecast_id}.json'
    temp = folder / ('.' + path.name + '.tmp')
    temp.write_text(json.dumps(dict(version=VERSION, anchor_step=int(anchor_step), forecast_id=forecast_id, unix=time.time())))
    temp.replace(path)
    return path


def load(folder):
    folder = Path(folder)
    manifest = json.loads((folder / 'manifest.json').read_text())
    for name, meta in manifest['files'].items():
        if _sha(folder / name) != meta['sha256']:
            raise ValueError(f'snapshot file changed: {name}')
    arrays = dict(np.load(folder / 'physics.npz'))
    with (folder / 'logical.pkl').open('rb') as stream:
        logical = pickle.load(stream)
    return manifest, arrays, logical


def _like(obj, value):
    """The simulator's own array type for a setter: torch (on the object's device) when the object's getters return torch."""
    try:
        import torch
        current = obj.get_linear_velocity() if hasattr(obj, 'get_linear_velocity') else None
        if isinstance(current, torch.Tensor):
            return torch.as_tensor(np.asarray(value), dtype=current.dtype, device=current.device)
    except Exception:   # noqa: BLE001
        pass
    return value


def write_physics(env, arrays, manifest):
    applied, failures = [], []
    objects = {name: obj for _, name, obj in _records(env)}
    for key in sorted(arrays):
        parts = key.split('/')
        try:
            if parts[0] == 'object' and parts[2] == 'pose':
                obj = objects[parts[1]]; pose = arrays[key]
                obj.set_world_pose(position=pose[:3], orientation=pose[3:7])
            elif parts[0] == 'object' and parts[2] == 'linear_velocity':
                obj = objects[parts[1]]; obj.set_linear_velocity(_like(obj, arrays[key]))
            elif parts[0] == 'object' and parts[2] == 'angular_velocity':
                obj = objects[parts[1]]; obj.set_angular_velocity(_like(obj, arrays[key]))
            elif parts[0] == 'object' and parts[2] == 'joint_positions':
                objects[parts[1]].set_joint_positions(arrays[key])
            elif parts[0] == 'object' and parts[2] == 'joint_velocities':
                objects[parts[1]].set_joint_velocities(arrays[key])
            elif parts[0] == 'fluid' and parts[2] == 'positions':
                from pxr import Vt
                obj = objects[parts[1]]
                obj.set_particle_positions(np.asarray(arrays[key], np.float32))
                velocities = np.asarray(arrays.get(f'fluid/{parts[1]}/velocities', np.zeros_like(arrays[key])), np.float32)
                obj.point_instancer.GetVelocitiesAttr().Set(Vt.Vec3fArray.FromNumpy(velocities))
            else:
                continue
            applied.append(key)
        except Exception as error:   # noqa: BLE001
            failures.append(dict(key=key, error=f'{type(error).__name__}: {error}'[:300]))
    for name, entry in manifest['info']['objects'].items():
        targets = entry.get('drive_targets')
        if not targets:
            continue
        try:
            from pxr import UsdPhysics
            stage = objects[name].prim.GetStage() if hasattr(objects[name], 'prim') else None
            for path, value in targets.items():
                joint = stage.GetPrimAtPath(path) if stage is not None else None
                if value is None or joint is None or not joint.IsValid():
                    continue
                kind = objects[name]._get_joint_drive_type(joint)
                UsdPhysics.DriveAPI.Get(joint, kind).GetTargetPositionAttr().Set(value)
            applied.append(f'object/{name}/drive_targets')
        except Exception as error:   # noqa: BLE001
            failures.append(dict(key=f'object/{name}/drive_targets', error=f'{type(error).__name__}: {error}'[:300]))
    manager = env.robot_manager
    for robot in manifest['info']['robots']:
        index = robot['index']
        try:
            import torch
            entity = manager.robot_key[index]
            device = entity.data.joint_pos.device
            tensor = lambda a: torch.as_tensor(np.asarray(a)[None, :], dtype=torch.float32, device=device)
            entity.write_joint_state_to_sim(tensor(arrays[f'robot/{index}/joint_pos']), tensor(arrays[f'robot/{index}/joint_vel']))
            entity.set_joint_position_target(tensor(arrays[f'robot/{index}/joint_pos_target']))
            entity.write_data_to_sim()
            applied.append(f'robot/{index}')
        except Exception as error:   # noqa: BLE001
            failures.append(dict(key=f'robot/{index}', error=f'{type(error).__name__}: {error}'[:300]))
    return applied, failures


def write_logical(env, logical):
    applied, failures = [], []
    rm = getattr(env, 'reward_manager', None)
    for section, target in (('reward_manager', rm), ('func_parser', getattr(rm, 'func_parser', None)), ('task', env)):
        for key, value in (logical.get(section) or {}).items():
            try:
                setattr(target, key, copy.deepcopy(value)); applied.append(f'{section}.{key}')
            except Exception as error:   # noqa: BLE001
                failures.append(dict(key=f'{section}.{key}', error=f'{type(error).__name__}: {error}'[:300]))
    for key, value in (logical.get('counters') or {}).items():
        try:
            getattr(env, key)[:] = list(value); applied.append(f'counters.{key}')
        except Exception as error:   # noqa: BLE001
            failures.append(dict(key=f'counters.{key}', error=f'{type(error).__name__}: {error}'[:300]))
    control = getattr(getattr(env, 'robot_manager', None), 'control_manager', None)
    saved = logical.get('control') or {}
    if control is not None and saved:
        try:
            if saved.get('prev_control') is not None:
                control.prev_control = copy.deepcopy(saved['prev_control'])
            for seq, items in zip(control.control_queue, saved.get('queues', [])):
                while not seq.control_seq.empty():
                    seq.control_seq.get_nowait()
                for item in items:
                    seq.control_seq.put(copy.deepcopy(item))
            applied.append('control')
        except Exception as error:   # noqa: BLE001
            failures.append(dict(key='control', error=f'{type(error).__name__}: {error}'[:300]))
    rng = (logical.get('rng') or {}).get('state') or {}
    try:
        if 'python' in rng:
            random.setstate(rng['python'])
        if 'numpy' in rng:
            np.random.set_state(rng['numpy'])
        if 'torch' in rng or 'torch_cuda' in rng:
            import torch
            if 'torch' in rng:
                torch.set_rng_state(rng['torch'])
            if 'torch_cuda' in rng:
                torch.cuda.set_rng_state_all(rng['torch_cuda'])
        applied.append('rng')
    except Exception as error:   # noqa: BLE001
        failures.append(dict(key='rng', error=f'{type(error).__name__}: {error}'[:300]))
    return applied, failures


def rebuild_check_list(env, folder, manifest, logical):
    """When the snapshot could not pickle the reward manager's check_list (a check may carry a bound parser method, e.g.
    stack_bowls' select_label_by_zmin label), rebuild it: native RewardManager.step only ever pops check_list[env][0], so the list at
    the snapshot step is the freshly reset initial list without the stages the source episode's stage_log shows as completed."""
    if 'check_list' in (logical.get('reward_manager') or {}):
        return None
    log = Path(folder).parents[1] / 'offline_diagnostics' / 'stage_log.jsonl'
    if not log.exists():
        return dict(rebuilt=False, reason='check_list not captured and no stage_log in the source episode')
    completed = None
    for line in log.read_text().splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get('kind') == 'progress' and row.get('action_step') is not None and row['action_step'] <= manifest['step']:
            completed = row['completed_check_stages']
    rm = env.reward_manager
    if completed is None or completed > len(rm.check_list[0]):
        return dict(rebuilt=False, reason=f'completed={completed} for {len(rm.check_list[0])} stages')
    rm.check_list[0] = rm.check_list[0][completed:]
    return dict(rebuilt=True, completed_stages=completed, remaining=len(rm.check_list[0]), source=str(log))


def compare(saved, now):
    """Largest readback differences per category; passed when every one is within THRESHOLDS."""
    worst = dict(position_m=0.0, joint_rad=0.0, particle_m=0.0)
    missing = []
    for key, value in saved.items():
        if key not in now:
            missing.append(key); continue
        a, b = np.asarray(value, float), np.asarray(now[key], float)
        if a.shape != b.shape:
            missing.append(key); continue
        if not a.size:
            continue
        if key.endswith('/pose'):
            worst['position_m'] = max(worst['position_m'], float(np.abs(a[:3] - b[:3]).max()))
        elif key.endswith(('joint_positions', 'joint_pos')):
            worst['joint_rad'] = max(worst['joint_rad'], float(np.abs(a - b).max()))
        elif key.startswith('fluid/') and key.endswith('/positions'):
            worst['particle_m'] = max(worst['particle_m'], float(np.linalg.norm(a - b, axis=1).max()))
    passed = not missing and all(worst[k] <= THRESHOLDS[k] for k in worst)
    return dict(passed=passed, worst=worst, thresholds=THRESHOLDS, missing=missing)


def restore(env, folder, report_path):
    """Write the snapshot back, verify, settle-check, write back again and re-verify; restore_report.json."""
    manifest, arrays, logical = load(folder)
    report = dict(version=VERSION, snapshot=str(folder), snapshot_step=manifest['step'], snapshot_reason=manifest['reason'],
                  capture_failures=manifest['failures'])
    applied, failures = write_physics(env, arrays, manifest)
    lapplied, lfailures = write_logical(env, logical)
    rebuilt = rebuild_check_list(env, folder, manifest, logical)
    report.update(applied=applied + lapplied, write_failures=failures + lfailures, check_list_rebuilt=rebuilt)
    report['readback'] = compare(arrays, capture_physics(env)[0])
    drift = None
    try:
        for _ in range(SETTLE_TICKS):
            env.sim_step(render=False)
        drift = compare(arrays, capture_physics(env)[0])
    except Exception as error:   # noqa: BLE001
        drift = dict(passed=False, error=f'{type(error).__name__}: {error}'[:300])
    report['settle'] = dict(ticks=SETTLE_TICKS, **drift)
    applied, failures = write_physics(env, arrays, manifest)
    lapplied, lfailures = write_logical(env, logical)
    rebuild_check_list(env, folder, manifest, logical)
    report['rewrite_failures'] = failures + lfailures
    report['final_readback'] = compare(arrays, capture_physics(env)[0])
    rebuilt = report.get('check_list_rebuilt')
    # User 2026-11-09 ~16:10: restore correctness = zero start readback error (+ robot joints following the original inside the
    # replay window, checked offline); the settle drift is recorded for reference only (objects may legitimately be moving).
    report['settle']['decides_usable'] = False
    report['usable'] = bool(report['final_readback']['passed'] and not report['write_failures'] and (rebuilt is None or rebuilt.get('rebuilt')))
    Path(report_path).write_text(json.dumps(report, indent=2, default=str) + '\n')
    return manifest, report


def plan_actions(path, start=0):
    rows = np.load(path)['joint14']
    for row in rows[start:]:
        row = [float(x) for x in row]
        yield dict(left_arm_joint_state=row[0:6], left_ee_joint_state=[row[6]], right_arm_joint_state=row[7:13], right_ee_joint_state=[row[13]])


def replay_actions(source_episode, after_step, steps):
    rows = []
    for line in (Path(source_episode) / 'offline_diagnostics' / 'scene_states.jsonl').read_text().splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get('kind') == 'state' and row.get('trigger') == 'after_take_action_batch' and after_step < row['action_step'] <= after_step + steps:
            target = row['commanded_target']
            rows.append((row['action_step'], target[0] if isinstance(target, list) else target))
    return [target for _, target in sorted(rows, key=lambda x: x[0])]


def covered_steps(plan_path, rate_hz=25):
    """The control steps a forecast covered: result.json covered_s next to its plan.npz, at the 25 Hz control rate."""
    result = Path(plan_path).parent / 'result.json'
    try:
        covered = float(json.loads(result.read_text()).get('covered_s') or 0.0)
    except Exception:   # noqa: BLE001
        return None
    return max(1, int(round(covered * rate_hz))) if covered > 0 else None


def _frames(env):
    observation = env.get_obs_batch()[0]
    out = {}
    for key in ('cam_head', 'cam_left_wrist', 'cam_right_wrist'):
        value = (observation.get('observation') or observation).get(key) if isinstance(observation, dict) else None
        image = value.get('rgb') if isinstance(value, dict) else value
        if image is not None:
            out[key] = np.asarray(_np(image) if hasattr(image, 'detach') else image)
    return out


def run_branch(env, episode, warning):
    """At attach: restore, then the requested branch mode.  Returns True when the simulator process should end (replay / plan)."""
    folder, mode = os.environ.get(RESTORE), os.environ.get(MODE, 'agent')
    if not folder:
        return False
    episode = Path(episode)
    manifest, report = restore(env, folder, episode / 'restore_report.json')
    result = dict(version=VERSION, mode=mode, snapshot=folder, snapshot_step=manifest['step'], restore_usable=report['usable'])
    if mode == 'agent' or not report['usable']:
        if not report['usable']:
            result.update(status='restore_unusable')
            (episode / 'branch_result.json').write_text(json.dumps(result, indent=2, default=str) + '\n')
            return True
        return False
    steps = int(os.environ.get(STEPS, '100000'))
    window = None
    if mode == 'plan' and not os.environ.get(STEPS):
        # GT replay of a forecast: the window is that forecast's own coverage (covered_s at 25 Hz), not a fixed 100 steps.
        window = covered_steps(os.environ[PLAN])
        if window:
            steps = window
    if mode == 'replay':
        actions = replay_actions(os.environ[SOURCE], manifest['step'], steps)
    elif mode == 'plan':
        actions = list(plan_actions(os.environ[PLAN]))[:steps]
    else:
        raise ValueError('Unknown branch mode ' + str(mode))
    frames = {} if mode != 'plan' else {k: [v] for k, v in _frames(env).items()}
    executed, ended = 0, False
    for action in actions:
        env.take_action_batch([action])
        executed += 1
        if mode == 'plan':
            try:
                for key, image in _frames(env).items():
                    frames.setdefault(key, []).append(image)
            except Exception as error:   # noqa: BLE001
                warning(error)
        if env.is_episode_end():
            ended = True
            break
    if frames:
        np.savez_compressed(episode / 'branch_frames.npz', **{k: np.stack(v) for k, v in frames.items()})
    if not ended:
        ended = bool(env.is_episode_end())
    result.update(status='completed', actions_available=len(actions), actions_executed=executed, episode_end=ended, window_steps=steps,
                  window_source='forecast covered_s' if window else ('PYRUALEAN_BRANCH_STEPS' if os.environ.get(STEPS) else 'all'),
                  native_success=bool(env.success[0]), take_action_cnt=list(env.take_action_cnt),
                  frames=sorted(frames) if frames else None, frame_rate_hz=25 if frames else None)
    (episode / 'branch_result.json').write_text(json.dumps(result, indent=2, default=str) + '\n')
    return True
