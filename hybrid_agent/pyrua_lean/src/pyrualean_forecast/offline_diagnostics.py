"""Read-only native diagnostics. Nothing here contributes to agent/tool output.

Wrappers call their original function exactly once and preserve its return value.
No reward function, simulation step or image capture is invoked for diagnostics.
"""
from collections import deque
import ast
import functools
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import socket
import time
import uuid

VERSION = 'native_offline_cause_v1'


def plain(value, depth=0):
    if depth > 6:
        return {'missing': 'diagnostic_depth_limit'}
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, dict):
        return {str(k): plain(v, depth+1) for k, v in list(value.items())[:64]}
    if isinstance(value, (tuple, list, deque)):
        return [plain(v, depth+1) for v in list(value)[:128]]
    if hasattr(value, 'detach'):
        return plain(value.detach().cpu().tolist(), depth+1)
    if hasattr(value, 'tolist'):
        return plain(value.tolist(), depth+1)
    return {'unserialized_type': type(value).__name__}


def first_json(path, value):
    temp = path.with_name('.'+path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        with temp.open('x') as stream:
            json.dump(plain(value), stream, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temp, path)
        except FileExistsError:
            return False
        return True
    finally:
        temp.unlink(missing_ok=True)


class Journal:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.ring = deque(maxlen=3)
        self.predicates = deque(maxlen=64)
        self.warnings = []
        self.last_reward = None
        self.target = None
        self.host = socket.gethostname()
        self.pid = os.getpid()

    def warning(self, error):
        item = dict(unix=time.time(), type=type(error).__name__, message=str(error)[:300])
        self.warnings.append(item)
        try:
            with (self.root / 'warnings.jsonl').open('a') as stream:
                stream.write(json.dumps(item) + '\n')
        except Exception:
            try:
                os.write(2, b'[offline-diagnostics] write failed; original execution preserved\n')
            except Exception:
                pass

    def emit(self, kind, *, terminal=False, native=False, failure=False, **fields):
        try:
            context_path = self.root / 'policy_cell.json'
            context = json.loads(context_path.read_text()) if context_path.exists() else None
            value = dict(plain(fields))
            value.update(version=VERSION, unix=time.time(), monotonic=time.monotonic(),
                         host=self.host, pid=self.pid, kind=kind, terminal=terminal,
                         native=native, failure=failure, policy_cell=context)
            with (self.root / 'events.jsonl').open('a') as stream:
                stream.write(json.dumps(value, allow_nan=False) + '\n')
            if terminal:
                first_json(self.root / 'first_cause.json', value)
            if terminal and native:
                first_json(self.root / 'first_native_terminal.json', value)
            if failure and native:
                first_json(self.root / 'first_native_failure.json', value)
            return value
        except Exception as error:
            self.warning(error)
            return None


def journal(root=None):
    root = root or os.environ.get('PYRUALEAN_DIAGNOSTIC_DIR')
    return Journal(root) if root else None


def try_read(function):
    try:
        return plain(function())
    except Exception as error:
        return {'missing': type(error).__name__}


def clock_state(env):
    simulation = getattr(env, 'sim', None)
    context = getattr(simulation, 'sim', None)
    return dict(
        native_client_actions=plain(getattr(env, 'take_action_cnt', None)),
        native_step_limit=plain(getattr(env, 'step_lim', None)),
        raw_sim_tick=plain(getattr(context, 'current_time_step_index', None)),
        backend_control_tick=plain(getattr(simulation, 'common_step_counter', None)),
        physics_dt_config=plain(getattr(env, 'dt', None)),
        decimation=plain(getattr(getattr(env, 'sim_cfg', None), 'decimation', None)),
        EE20_action_contract_dt_s=.04,
        observation_frame=plain(getattr(getattr(env, 'capture_manager', None), 'frame_count', None)),
        missing_frame_policy='unknown; never equate video or SDK calls with executed controls')


def state_snapshot(env, objects=False):
    value = clock_state(env)
    manager = getattr(env, 'robot_manager', None)
    robots = []
    if manager is not None:
        for index, robot in enumerate(getattr(manager, 'robot_list', [])):
            if getattr(robot, 'type', None) != 'target':
                continue
            try:
                data = manager.robot_key[index].data
                item = dict(arm=getattr(robot, 'arm_name', None),
                            joint_position=try_read(lambda: data.joint_pos),
                            joint_velocity=try_read(lambda: data.joint_vel),
                            velocity_source='existing articulation state; no finite difference',
                            actual_EE_pose=try_read(lambda: manager.get_real_endpose(robot)),
                            gripper=try_read(lambda: data.joint_pos[:, robot.gripper_joint_indices]))
                robots.append(item)
            except Exception as error:
                robots.append(dict(arm=getattr(robot, 'arm_name', None), missing=type(error).__name__))
    value['robots'] = robots
    contacts = {}
    for owner_name, owner in [('env', env), ('robot_manager', manager)]:
        for key in ('contact_sensor', 'contact_sensors', 'contact_force_sensor'):
            sensor = getattr(owner, key, None)
            if sensor is None:
                continue
            sensors = sensor if isinstance(sensor, dict) else {'existing': sensor}
            for name, item in sensors.items():
                contacts[owner_name+'/'+key+'/'+str(name)] = try_read(lambda s=item: s.data.net_forces_w)
    value['contact_force'] = contacts or {'missing': 'no known existing sensor; no diagnostic sensor added'}
    if objects:
        reward = getattr(env, 'reward_manager', None)
        parser = getattr(reward, 'func_parser', None)
        initial = getattr(parser, 'pre_state', [])
        value['initial_object_state'] = try_read(lambda: initial)
        value['initial_robot_EE_pose'] = try_read(lambda: parser.robot_origin_endpose)
        current = {}
        if initial:
            for name in list(initial[0])[:32]:
                current[name] = try_read(lambda n=name: parser.layout_manager.get_instance_pose(
                    inst_name=n, env_idx=0))
        value['current_object_poses'] = current
        value['object_pose_frame'] = 'native layout_manager.get_instance_pose convention'
    return value


SCENE_VERSION = 'scene_states_v1'
SCENE_FILE = 'scene_states.jsonl'
SCENE_TYPES = ('Rigid', 'Articulation', 'Garment', 'Geometry')
SCENE_FRAME = ('environment-0 frame: world axes, origin at env 0 (layout_manager.get_instance_pose with its default relative=True; '
               'robot_manager.get_real_endpose with its default is_relative=True)')


def _physics_counter(env):
    return getattr(getattr(env, 'sim', None), '_sim_step_counter', None)


def scene_candidates(env):
    """Every layout object of environment 0: object_id (instance name), layout_label, layout type and simulator prim."""
    layout = env.scene_manager.layout_manager
    rows = []
    for kind, records in getattr(layout, 'object_records_by_type', {}).items():
        if kind not in SCENE_TYPES:
            continue
        for record in records.layout_records_by_env[0]:
            name = record['inst_name']
            prim = try_read(lambda n=name: getattr(layout.get_scene_object(0, n), 'prim_path', None))
            rows.append(dict(object_id=name, layout_label=record.get('label'), type=kind, sim_prim=prim))
    return rows


def _first_row(value):
    """(1, n) articulation tensors -> their single environment-0 row."""
    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], list):
        return value[0]
    return value


def scene_row(env, candidates, commanded=None):
    """One read-only scene state: clocks, every candidate object's pose, both arms' joints / EE pose / gripper, the commanded target."""
    before = _physics_counter(env)
    clock = clock_state(env)
    tick, dt = clock.get('raw_sim_tick'), clock.get('physics_dt_config')
    taken = clock.get('native_client_actions')
    step = int(taken[0]) if isinstance(taken, list) and taken and isinstance(taken[0], (int, float)) else taken
    layout = env.scene_manager.layout_manager
    objects = []
    for item in candidates:
        try:
            position, quaternion = layout.get_instance_pose(inst_name=item['object_id'], env_idx=0)
            objects.append(dict(object_id=item['object_id'], layout_label=item.get('layout_label'),
                                position=[float(x) for x in plain(position)][:3], quaternion_wxyz=[float(x) for x in plain(quaternion)][:4]))
        except Exception as error:
            objects.append(dict(object_id=item['object_id'], layout_label=item.get('layout_label'), missing=type(error).__name__))
    robots = []
    for robot in state_snapshot(env)['robots']:
        pose = robot.get('actual_EE_pose')
        pose = pose.get('0', pose) if isinstance(pose, dict) else pose
        robots.append(dict(arm=robot.get('arm'), joint_position=_first_row(robot.get('joint_position')),
                           joint_velocity=_first_row(robot.get('joint_velocity')), gripper_position=_first_row(robot.get('gripper')),
                           ee_pose_xyz_wxyz=_first_row(pose)))
    row = dict(kind='state', version=SCENE_VERSION, unix=time.time(), action_step=step, physics_step=tick,
               backend_control_tick=clock.get('backend_control_tick'),
               sim_time_s=(tick * dt) if isinstance(tick, (int, float)) and isinstance(dt, (int, float)) else None,
               objects=objects, robots=robots, commanded_target=plain(commanded))
    if _physics_counter(env) != before:
        row['physics_advanced_during_record'] = True     # never expected: every read above is a getter
    return row


class SceneRecorder:
    """Simulator-process scene state stream: offline_diagnostics/scene_states.jsonl, one metadata line, then one row at attach and one
    after every native take_action_batch (= one per client action step).  Reads only; physics, task code and actions are untouched."""

    def __init__(self, path, env, observer):
        self.path, self.env, self.observer = Path(path), env, observer
        try:
            self.candidates = scene_candidates(env)
        except Exception as error:
            observer.warning(error)
            self.candidates = []
        control_dt = try_read(lambda: float(env.obs_manager.collect_interval) * float(env.sim.physics_dt))
        self.write(dict(kind='metadata', version=SCENE_VERSION, unix=time.time(), source='pyrualean_forecast.offline_diagnostics.SceneRecorder '
                        '(simulator process; attached through the staged PyRUA_Lean deploy.py like the rest of offline_diagnostics)',
                        observation_hz=(1.0 / control_dt) if isinstance(control_dt, float) and control_dt > 0 else None,
                        control_dt_s=control_dt, physics_dt_s=try_read(lambda: float(env.sim.physics_dt)),
                        frame=SCENE_FRAME, quaternion_order='wxyz', position_unit='m', candidates=self.candidates,
                        row_trigger='one row at attach (before the first action) and one after every native take_action_batch',
                        fields=dict(action_step='native take_action_cnt[0] after the action = the client step the policy sees (status step)',
                                    physics_step='simulation context current_time_step_index', sim_time_s='physics_step * env.dt',
                                    objects='object_id / layout_label / position / quaternion_wxyz of every candidate',
                                    robots='per arm: joint_position, joint_velocity, gripper_position (joint positions), ee_pose_xyz_wxyz',
                                    commanded_target='the joint-target action dict just sent (arm joints and gripper command)'),
                        contact_force='not recorded: needs PhysX contact reporting, i.e. a simulator configuration change; deferred to the next frozen version',
                        metrics_states_alignment='RoboDojo Metrics states.jsonl (ROBODOJO_ACTION_LOGGING) is absent from the frozen source; '
                                                 'field names follow the native env API above', physics_writes=0, reads_only=True))
        self.record(None, trigger='attach')

    def write(self, value):
        with self.path.open('a') as stream:
            stream.write(json.dumps(plain(value), allow_nan=False) + '\n')
            stream.flush()

    def record(self, commanded, trigger='after_take_action_batch'):
        try:
            row = scene_row(self.env, self.candidates, commanded)
            row['trigger'] = trigger
            self.write(row)
        except Exception as error:
            self.observer.warning(error)


class SceneRecorderV2(SceneRecorder):
    """v15 change A (PYRUALEAN_SCENE_STATES_V2=1): the v1 stream plus articulation joints, rigid / dynamic velocities and fluid
    particle summaries under new keys (scene_v2.py); v1 fields are unchanged."""

    def __init__(self, path, env, observer):
        from . import scene_v2
        self.extras = None
        try:
            self.extras = scene_v2.Extras(env)
        except Exception as error:
            observer.warning(error)
        super().__init__(path, env, observer)

    def write(self, value):
        from . import scene_v2
        if value.get('kind') == 'metadata' and not getattr(self, '_v2_meta_done', False):
            self._v2_meta_done = True
            value = dict(value, **(self.extras.metadata() if self.extras is not None else dict(version=scene_v2.VERSION, v2_unavailable=True)))
            value['version'] = scene_v2.VERSION
        super().write(value)

    def record(self, commanded, trigger='after_take_action_batch'):
        from . import scene_v2
        try:
            row = scene_row(self.env, self.candidates, commanded)
            row['trigger'] = trigger
            row['version'] = scene_v2.VERSION
            if self.extras is not None:
                extra, update = self.extras.read(self.observer.warning)
                row.update(extra)
                if update is not None:
                    super().write(update)
            self.write(row)
        except Exception as error:
            self.observer.warning(error)


def native_lift(parser, args, local_values, result):
    """Called at original is_lift returns with the already-evaluated native data."""
    try:
        observer = getattr(parser.env, '_offline_diagnostics', None)
        if observer is not None:
            observer.predicates.append(dict(function='is_lift', arguments=plain(args), result=result,
                initial_z=plain(local_values['pre_pose'][2]), current_z=plain(local_values['pos'][2]),
                delta_z=plain(local_values['pos'][2]-local_values['pre_pose'][2]),
                threshold_z=plain(local_values['z_threshold']), comparison='delta_z > threshold_z',
                values_source='locals of the actual native predicate evaluation'))
    except Exception as error:
        if 'observer' in locals() and observer is not None:
            observer.warning(error)


def native_predicate_return(parser, name, args, scope, value):
    """Return the exact native value; retain only bounded existing local values."""
    try:
        observer = getattr(parser.env, '_offline_diagnostics', None)
        if observer is not None:
            values = {}
            for key, item in scope.items():
                if key in ('self', 'args'):
                    continue
                scalar = item is None or isinstance(item, (str, int, float, bool))
                shape = getattr(item, 'shape', None)
                small = shape is not None and len(shape) <= 1 and math.prod(shape) <= 16
                if scalar or small:
                    values[key] = plain(item)
            observer.predicates.append(dict(function=name, arguments=plain(args),
                result=plain(value), actual_native_locals=values,
                source='existing values at actual native return; no second predicate evaluation'))
            if name == 'is_lift':
                native_lift(parser, args, scope, value)
    except Exception as error:
        if 'observer' in locals() and observer is not None:
            observer.warning(error)
    return value


def instrument_returns(text):
    tree = ast.parse(text)
    target = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'Func_Parser')
    offsets, total = [], 0
    for line in text.splitlines(True):
        offsets.append(total)
        total += len(line.encode())
    raw = text.encode()
    replacements = []

    class Returns(ast.NodeVisitor):
        def __init__(self, method):
            self.method = method

        def visit_FunctionDef(self, node):
            if node is self.method:
                self.generic_visit(node)

        def visit_Return(self, node):
            start = offsets[node.lineno-1] + node.col_offset
            end = offsets[node.end_lineno-1] + node.end_col_offset
            body = raw[start:end].decode()[len('return'):].strip() or 'None'
            new = f"return _offline_native_return(self, {self.method.name!r}, args, locals(), ({body}))"
            replacements.append((start, end, new.encode()))

    for method in target.body:
        if isinstance(method, ast.FunctionDef) and method.name.startswith(('is_', 'all_', 'has_')):
            if 'args' in [arg.arg for arg in method.args.args]:
                Returns(method).visit(method)
    for start, end, replacement in sorted(replacements, reverse=True):
        raw = raw[:start] + replacement + raw[end:]
    projected = ast.parse(raw.decode())
    projected_target = next(n for n in projected.body if isinstance(n, ast.ClassDef) and n.name=='Func_Parser')

    class RemoveObserver(ast.NodeTransformer):
        def visit_Return(self, node):
            if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id=='_offline_native_return':
                node.value = node.value.args[-1]
            return node

    RemoveObserver().visit(projected_target)
    if ast.dump(target, include_attributes=False) != ast.dump(projected_target, include_attributes=False):
        raise ValueError('Native predicate AST differs beyond the diagnostic return observer')
    if not replacements:
        raise ValueError('No native predicate return sites instrumented')
    header = ('try:\n    from pyrualean_forecast.offline_diagnostics import native_predicate_return as _offline_native_return\n'
              'except Exception:\n    import sys as _offline_sys\n'
              '    print("[offline-diagnostics] predicate observer unavailable", file=_offline_sys.stderr)\n'
              '    def _offline_native_return(self, name, args, scope, value):\n        return value\n\n')
    # The pinned native parser has no future imports; refuse an unexpected layout.
    if any(isinstance(n, ast.ImportFrom) and n.module=='__future__' for n in tree.body):
        raise ValueError('Unexpected future-import layout in native parser')
    return header + raw.decode(), len(replacements)


def _attach(env):
    if getattr(env, '_offline_diagnostics', None) is not None:
        return
    observer = journal()
    if observer is None:
        return
    env._offline_diagnostics = observer
    reward = getattr(env, 'reward_manager', None)

    def wrap(owner, name, factory):
        original = getattr(owner, name, None)
        if callable(original):
            setattr(owner, name, factory(original))

    # 2026-11-08: pass every further argument through.  The classify source calls call_func_parser(check, env_idx,
    # observational=...); a (function, env_idx)-only wrapper raised TypeError on the first step of every classify episode.
    def predicate(original):
        @functools.wraps(original)
        def call(function, env_idx, *args, **kwargs):
            value = original(function, env_idx, *args, **kwargs)
            try:
                observer.predicates.append(dict(function=function[0], arguments=plain(function[1]),
                                                 env_idx=env_idx, result=plain(value)))
            except Exception as error:
                observer.warning(error)
            return value
        return call

    def failed(original):
        @functools.wraps(original)
        def call(env_idx, *args, **kwargs):
            try:
                caller = inspect.currentframe().f_back
                local_values = caller.f_locals
                context = {key: plain(local_values[key]) for key in
                           ('query_list', 'aim_num', 'current_num', 'check', 's', 'condition_check_list')
                           if key in local_values}
                observer.emit('native_predicate_violation', terminal=True, native=True, failure=True,
                    env_idx=env_idx, native_site=dict(file=caller.f_code.co_filename,
                    line=caller.f_lineno, function=caller.f_code.co_name),
                    actual_branch_values=context, actual_predicates=list(observer.predicates),
                    state=state_snapshot(env, objects=True), commanded_target=observer.target,
                    preceding_controls=list(observer.ring))
            except Exception as error:
                observer.warning(error)
            return original(env_idx, *args, **kwargs)
        return call

    def rewards(original):
        @functools.wraps(original)
        def call(*args, **kwargs):
            value = original(*args, **kwargs)
            try:
                observer.last_reward = plain(value)
            except Exception as error:
                observer.warning(error)
            return value
        return call

    if reward is not None:
        wrap(reward, 'call_func_parser', predicate)
        wrap(reward, '_mark_env_failed', failed)
        wrap(reward, 'get_reward', rewards)

    def actions(original):
        @functools.wraps(original)
        def call(actions_list, *args, **kwargs):
            before = None
            snapshotter = getattr(observer, 'snapshotter', None)
            if snapshotter is not None:
                snapshotter.before_action()
            try:
                observer.target = plain(actions_list)
                before = state_snapshot(env)
            except Exception as error:
                observer.warning(error)
            try:
                return original(actions_list, *args, **kwargs)
            finally:
                try:
                    after = state_snapshot(env)
                    value = observer.emit('native_control_boundary', before=before, after=after,
                                          commanded_target=observer.target)
                    observer.ring.append(value)
                except Exception as error:
                    observer.warning(error)
                scene = getattr(observer, 'scene', None)
                if scene is not None:
                    scene.record(observer.target)
                stage = getattr(observer, 'stage', None)
                if stage is not None:
                    stage.record('after_take_action_batch')
        return call
    wrap(env, 'take_action_batch', actions)

    def ended(original):
        @functools.wraps(original)
        def call(*args, **kwargs):
            value = original(*args, **kwargs)
            stage = getattr(observer, 'stage', None)
            if stage is not None and value:
                stage.record('after_is_episode_end', episode_end=True)
            if value:
                try:
                    success = bool(env.success[0])
                    counts = env.take_action_cnt
                    if success:
                        cause = 'native_success'
                    elif counts[0] >= env.step_lim:
                        cause = 'native_control_budget'
                    else:
                        cause = 'native_failure_unknown_branch'
                    observer.emit(cause, terminal=True, native=True, failure=not success,
                                  native_reward=observer.last_reward, native_success=success,
                                  actual_predicates=list(observer.predicates), state=state_snapshot(env, True),
                                  commanded_target=observer.target, preceding_controls=list(observer.ring))
                except Exception as error:
                    observer.warning(error)
            return value
        return call
    wrap(env, 'is_episode_end', ended)
    observer.emit('attached', state=try_read(lambda: state_snapshot(env, True)))
    try:
        from . import scene_v2
        recorder = SceneRecorderV2 if scene_v2.enabled() else SceneRecorder
        observer.scene = recorder(observer.root / SCENE_FILE, env, observer)
    except Exception as error:
        observer.warning(error)
    from . import stage_log
    if stage_log.enabled() and reward is not None:
        try:
            observer.stage = stage_log.StageLog(observer.root / stage_log.FILE, env, observer)
        except Exception as error:
            observer.warning(error)
    from . import snapshot
    if os.environ.get(snapshot.RESTORE):
        # v15 branch: restore before the first policy action; replay / plan end the simulator process when done.
        if snapshot.run_branch(env, observer.root.parent, observer.warning):
            observer.emit('branch_complete', terminal=True)
            os._exit(0)
    if snapshot.enabled():
        try:
            observer.snapshotter = snapshot.Snapshotter(env, observer.root.parent, observer.warning)
        except Exception as error:
            observer.warning(error)


def attach(env):
    try:
        _attach(env)
    except Exception:
        try:
            os.write(2, b'[offline-diagnostics] attach warning; native execution preserved\n')
        except Exception:
            pass


def program_unmet(env, env_idx):
    try:
        observer = getattr(env, '_offline_diagnostics', None)
        if observer is not None:
            observer.emit('program_ended_conditions_unmet', terminal=True, native=True, failure=True,
                          env_idx=env_idx, source='_judge_as_it_stands before its existing False assignment',
                          native_reward=observer.last_reward, actual_predicates=list(observer.predicates),
                          state=state_snapshot(env, True))
    except Exception as error:
        if 'observer' in locals() and observer is not None:
            observer.warning(error)


def policy_cell(out, call_id, tool, phase):
    try:
        root = Path(out) / 'offline_diagnostics'
        observer = Journal(root)
        value = dict(call_id=call_id, tool=tool, phase=phase, unix=time.time(), monotonic=time.monotonic())
        temp = root / ('cell.'+uuid.uuid4().hex+'.tmp')
        temp.write_text(json.dumps(value))
        temp.replace(root / 'policy_cell.json')
        observer.emit('policy_cell_'+phase, **value)
    except Exception:
        pass  # Diagnostic failure must not alter the native tool call.


def policy_conclusion(out, status, toolkit, generation):
    try:
        observer = Journal(Path(out) / 'offline_diagnostics')
        if status == 'timeout':
            kind = 'policy_wallclock'
        elif status == 'malformed':
            kind = 'malformed_tool_replies'
        elif status == 'error' or (generation or {}).get('errors'):
            kind = 'API_or_runtime_error'
        elif toolkit.turn_budget_exhausted and toolkit.finish is None:
            kind = 'python_call_budget'
        elif toolkit.finish is not None:
            kind = 'agent_finish_request'
        else:
            kind = 'program_stopped_without_finish'
        observer.emit(kind, terminal=True, native=False, status=status, finish=toolkit.finish,
                      turn_budget_exhausted=toolkit.turn_budget_exhausted,
                      errors=(generation or {}).get('errors'))
    except Exception:
        pass


def summarize(out, result, metadata):
    try:
        observer = Journal(Path(out) / 'offline_diagnostics')
        values = {name: json.loads((observer.root / (name+'.json')).read_text())
                  if (observer.root / (name+'.json')).exists() else None
                  for name in ['first_cause', 'first_native_terminal', 'first_native_failure']}
        value = dict(version=VERSION, metadata=metadata, evidence=values,
                     result_status=result.get('status'), native_success=result.get('environment_success'),
                     actual_client_actions=result.get('env_steps_total'),
                     historical_missing_reason_policy='unknown, never infer a specific native violation from false alone')
        (observer.root / 'summary.json').write_text(json.dumps(plain(value), indent=2))
        first = values['first_cause']
        (observer.root / 'summary.txt').write_text(
            f"Native success: {result.get('environment_success')}\n"
            f"First observed stop cause: {first['kind'] if first else 'unknown'}\n"
            f"Client actions: {result.get('env_steps_total')}\n"
            "Native and policy events are separate; see summary.json and events.jsonl.\n")
    except Exception as error:
        if 'observer' in locals():
            observer.warning(error)


def note_exception(out, stage, error):
    try:
        Journal(Path(out) / 'offline_diagnostics').emit(
            stage, terminal=True, error_type=type(error).__name__, message=str(error))
    except Exception:
        pass


def bind_metadata(out, metadata):
    try:
        root = Path(out)/'offline_diagnostics'
        root.mkdir(parents=True, exist_ok=True)
        first_json(root/'metadata.json', dict(version=VERSION, **metadata))
    except Exception:
        pass


def observe_stop(out, reason):
    try:
        names = {'call_budget': 'python_call_budget', 'timeout': 'policy_wallclock'}
        Journal(Path(out) / 'offline_diagnostics').emit(
            names.get(reason, 'native_stop_request'), terminal=True, stop_reason=reason,
            source='native Robo._stop_episode before its original call')
    except Exception:
        pass


def stage_native(bench, change):
    """Patch only this episode's staged files, retaining existing native branches."""
    deploy = bench / 'XPolicyLab/policy/PyRUA_Lean/deploy.py'
    before = deploy.read_text()
    text = before.replace('    model_client.call(func_name="reset")',
        '    from pyrualean_forecast.offline_diagnostics import attach\n'
        '    attach(TASK_ENV)\n    model_client.call(func_name="reset")', 1)
    needle = '    for env_idx in running:\n        task_env.success[env_idx] = False'
    if text.count(needle) != 1:
        raise ValueError('Unrecognized native final-judge source; no diagnostic patch applied')
    text = text.replace(needle, '    for env_idx in running:\n'
        '        from pyrualean_forecast.offline_diagnostics import program_unmet\n'
        '        program_unmet(task_env, env_idx)\n        task_env.success[env_idx] = False')
    change(deploy, text)
    parser = bench / 'env/reward_manager/func_parser.py'
    original = parser.read_text()
    text, returns = instrument_returns(original)
    change(parser, text)
    root = os.environ.get('PYRUALEAN_DIAGNOSTIC_DIR')
    if root:
        try:
            first_json(Path(root)/'native_source_fingerprints.json',dict(
                original_parser_sha256=hashlib.sha256(original.encode()).hexdigest(),
                instrumented_parser_sha256=hashlib.sha256(text.encode()).hexdigest(),
                parser_path=str(parser),return_sites=returns,
                native_AST_projection_exact=True,
                original_deploy_sha256=hashlib.sha256(before.encode()).hexdigest(),
                instrumented_deploy_sha256=hashlib.sha256(deploy.read_bytes()).hexdigest()))
        except Exception:
            pass
