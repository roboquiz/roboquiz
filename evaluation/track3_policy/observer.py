"""Native-observation adapter. No task/stage files or fingertip geometry."""
import json
import math
import os
import re
import time
from pathlib import Path

from .engine import ArmTracker
from .timing import optional_span


def make_contact_sampler(*args):
    # Simulator dependencies are only needed when connecting real sensors.
    from env.observation_manager.obs_manager import ContactForceSampler
    return ContactForceSampler(*args)


def plain(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu()
    if hasattr(value, 'tolist'):
        value = value.tolist()
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def object_id(category, ordinal):
    """Stable, readable public ID; simulator instance names remain internal."""
    category = re.sub(r'[^0-9A-Za-z]+', '_', str(category)).strip('_').lower() or 'object'
    return f'{category}_{ordinal}'


def available_prefix(base, stem):
    run = 1
    while True:
        suffix = '' if run == 1 else f'.run{run:02d}'
        prefix = stem + suffix
        if not (base/(prefix+'.states.jsonl')).exists() and not (base/(prefix+'.actions.jsonl')).exists():
            return prefix
        run += 1


class ActionObserver:
    def __init__(self, env):
        self.env = env
        self.timing = getattr(env, 'timing_recorder', None)
        self.config = json.loads(Path(__file__).with_name('actions.json').read_text())
        self.start_tick = int(env.sim._sim_step_counter)
        self.dt = float(env.sim.physics_dt)
        self.last_tick = {}
        self.cached = {}
        self.files = {}
        self.trackers = {}
        self.robots = {}
        for robot in env.robot_manager.robot_list:
            if robot.type == 'target' and robot.ee_type == 'gripper':
                self.robots[robot.arm_name] = robot
        lm = env.scene_manager.layout_manager
        self.candidates = {}
        for idx in env.get_running_env_idx_list():
            objects = {}
            category_counts = {}
            for kind in ('Rigid', 'Articulation', 'Garment'):
                for record in lm.get_layout_records(idx, kind):
                    name = record['inst_name']
                    category = record.get('category', 'unknown')
                    category_counts[category] = category_counts.get(category, 0) + 1
                    objects[name] = dict(
                        object_id=object_id(category, category_counts[category]),
                        inst_name=name,
                        sim_name=name,
                        layout_label=record.get('label'),
                        record_type=kind,
                        category=category,
                    )
            self.candidates[idx] = objects
        self.sampler = make_contact_sampler(env, self.robots, self.candidates,
                                            self.config['finger_links_by_robot'], [], self.config)
        env._prompt_contact_sampler = self.sampler
        base = Path(os.environ.get('ROBODOJO_ACTION_LOG_DIR', str(Path(env.save_dir)/'Metrics')))
        base.mkdir(parents=True, exist_ok=True)
        try:
            for idx, objects in self.candidates.items():
                prefix = available_prefix(base, f"env{idx}_seed{env.env_seeds[idx]}")
                state = (base/(prefix+'.states.jsonl')).open('x', encoding='utf-8', buffering=65536)
                events = (base/(prefix+'.actions.jsonl')).open('x', encoding='utf-8', buffering=1)
                self.files[idx] = (state, events)
                public_candidates = {value['object_id']: value for value in objects.values()}
                contact_errors = {
                    objects[name]['object_id']: reason
                    for name, reason in self.sampler.errors.get(idx, {}).items()
                    if name in objects
                }
                metadata = dict(kind='metadata', config=self.config, task=env.task_name,
                                seed=int(env.env_seeds[idx]), observation_hz=env.obs_manager.collect_freq,
                                physics_dt_s=self.dt, candidates=public_candidates,
                                contact_errors=contact_errors,
                                frame='environment_local_translation_world_axes', quaternion='wxyz',
                                force='rigid/articulation: pair-filtered normal force N; garment: finger-surface geometry',
                                tip_definition='held object local axis vs world +Z; geometric tilt, not task failure')
                for f in (state, events):
                    self.write(f, metadata, 'metrics_metadata_log_write_wall')
                self.trackers[idx] = {
                    name: ArmTracker(
                        self.config,
                        name,
                        lambda row, i=idx: self.write_event(i, row),
                    )
                    for name in self.robots
                }
            env.reward_manager.set_subtask_event_sink(
                lambda idx, row: self.write_event(idx, row), self.start_tick
            )
            env.reward_manager.emit_final_reward_catalog()
            print(f'[Metrics] native observation action logs: {base}', flush=True)
        except Exception:
            for fs in self.files.values():
                for f in fs:
                    f.close()
            raise

    def public_name(self, idx, sim_name):
        return self.candidates[idx].get(sim_name, {}).get('object_id', sim_name)

    def write_event(self, idx, row):
        if idx not in self.files:
            return
        row = dict(row)
        sim_name = row.get('object')
        if sim_name is not None:
            row['object'] = self.public_name(idx, sim_name)
            row['sim_name'] = sim_name
        self.write(self.files[idx][1], row, 'metrics_action_log_write_wall')
        if row.get('kind') == 'action' and row.get('event') == 'occurred' and row.get('action') in ('grasp', 'push'):
            candidate = self.candidates[idx].get(sim_name, {})
            self.write(self.files[idx][1], dict(kind='target_selection',
                layout_label=candidate.get('layout_label'), object=row.get('object'),
                sim_name=sim_name, arm=row.get('arm'), operation_id=row.get('operation_id'),
                sim_time_s=row.get('confirmed_time_s', row.get('sim_time_s'))), 'metrics_action_log_write_wall')

    def public_state(self, idx, row):
        result = dict(row)
        result['objects'] = {
            self.public_name(idx, name): dict(value, sim_name=name)
            for name, value in row['objects'].items()
        }
        result['contacts'] = {
            arm: {self.public_name(idx, name): value for name, value in objects.items()}
            for arm, objects in row['contacts'].items()
        }
        return result

    def write(self, file, row, timing_name='metrics_state_log_write_wall'):
        started = time.perf_counter_ns()
        file.write(json.dumps(plain(row), ensure_ascii=False, allow_nan=False, separators=(',', ':'))+'\n')
        if self.timing is not None:
            self.timing.record(timing_name, time.perf_counter_ns() - started,
                               start_ns=started)

    def sample(self, observations):
        env, rm = self.env, self.env.robot_manager
        tick = int(env.sim._sim_step_counter)
        t = (tick-self.start_tick)*self.dt
        for idx, obs in observations.items():
            if idx not in self.files:
                continue
            if self.last_tick.get(idx) == tick:
                obs['metric'] = self.cached[idx]
                continue
            self.last_tick[idx] = tick
            with optional_span(self.timing, 'metrics_contact_read_wall'):
                contacts, _ = self.sampler.sample(idx)
            row = dict(sim_time_s=t, physics_step=tick-self.start_tick,
                       action_step=int(env.take_action_cnt[idx]), arms={}, objects={}, contacts=contacts)
            with optional_span(self.timing, 'metrics_state_read_wall'):
                for name, robot in self.robots.items():
                    entity = rm.robot_key[rm.robot_list.index(robot)]
                    raw = plain(rm.get_end_effector_real_val(robot, [idx])[idx])
                    lo, hi = map(float, robot.gripper_scale)
                    opening = (raw[0]-lo)/(hi-lo) if raw and raw[0] is not None and hi != lo else None
                    if opening is not None and robot.gripper_move['sign'] != 1:
                        opening = 1-opening
                    row['arms'][name] = dict(
                        joint_positions=plain(rm.get_joint(robot, [idx])[idx]),
                        joint_velocities=plain(entity.data.joint_vel[idx, robot.arm_joint_indices]),
                        ee_pose=plain(rm.get_real_endpose(robot, [idx])[idx]),
                        gripper_joint_positions=raw, gripper_open_fraction=opening,
                        gripper_command=plain(obs['action'].get(rm.process_name(robot.gripper_name))))
                # Pose is needed only for held or currently contacted rigid candidates.
                relevant = {tr.hold['object'] for tr in self.trackers[idx].values() if tr.hold}
                for pairs in contacts.values():
                    for obj, pair in pairs.items():
                        norms = pair.get('finger_force_norms_n')
                        if pair.get('status') == 'available' and norms and max(norms) > 0:
                            relevant.add(obj)
                lm = env.scene_manager.layout_manager
                for obj in relevant:
                    try:
                        p, q = lm.get_instance_pose(idx, relative=True, inst_name=obj)
                        row['objects'][obj] = dict(pose=plain(p)+plain(q))
                    except Exception as exc:
                        row['objects'][obj] = dict(pose=None, reason=str(exc))
            with optional_span(self.timing, 'metrics_action_detection_wall'):
                for name, tr in self.trackers[idx].items():
                    tr.sample(t, row['arms'][name]['gripper_open_fraction'], contacts.get(name, {}), row['objects'])
            output_row = self.public_state(idx, row)
            self.write(self.files[idx][0], output_row)
            # Flush once per simulated second, plus every terminal/reset/close path.
            if int(t) != int(self.cached.get(idx, {}).get('sim_time_s', -1)):
                self.files[idx][0].flush()
            self.cached[idx] = output_row
            obs['metric'] = output_row

    def finish(self, indices=None, complete=False):
        t = (int(self.env.sim._sim_step_counter)-self.start_tick)*self.dt
        for idx in list(self.files) if indices is None else indices:
            if idx not in self.files:
                continue
            # Do not finalize an invalid grasp across an unobserved terminal gap.
            for tr in self.trackers[idx].values():
                observed_end = tr.last_t is not None and abs(t-tr.last_t) < 1e-9
                tr.finish(tr.last_t if tr.last_t is not None else t, complete and observed_end)
            for f in self.files.pop(idx):
                self.write(f, dict(kind='episode_end', sim_time_s=t, complete=complete))
                f.close()


def start(env):
    if os.environ.get('ROBODOJO_ACTION_LOGGING', '1').lower() in ('0', 'false', 'off'):
        return None
    return ActionObserver(env)


def bind_task_goals(env):
    """Called after run_reward/get_score register this episode's predicates."""
    from .task_contracts import TASKS
    from .native_goals import NativeGoals
    if env.task_name not in TASKS:
        return
    rm = env.reward_manager
    if rm.prompt_adapters:
        for idx in env.get_running_env_idx_list():
            rm.prompt_adapters[idx].step()
        return
    rm.native_goal_adapters = {idx: NativeGoals(env, idx) for idx in env.get_running_env_idx_list()}
    for idx, adapter in rm.native_goal_adapters.items():
        rm._emit_subtask(idx, dict(kind='goal_catalog', sim_time_s=rm._subtask_time(),
                                  goal_sets=adapter.contract))
