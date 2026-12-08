"""Evaluator-owned EE dataset replay with independent native feedback evidence.

This entry point accepts only a reviewed, deterministic recorded-EEF plan. It
never enables, resets or homes either arm and never contacts a policy server.
Default operation is passive. An executing process must be the evaluator's
current Client PID, with its normal holder and automatic homing released.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import threading
import time
import urllib.request

import numpy as np

from . import replay
from .ee_tracking_runtime import PassiveFeedback, assert_managed_owner
from .ee_tracking_test import validate_start


def _save(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def _json_value(value):
    return json.loads(json.dumps(value, allow_nan=False))


def rebuild_prepared_plan(prepared_path, trajectory_path):
    """Rebuild all IK and commands before any live subscriber or publisher exists."""
    prepared_bytes, trajectory_bytes = Path(prepared_path).read_bytes(), Path(trajectory_path).read_bytes()
    prepared, document = json.loads(prepared_bytes), json.loads(trajectory_bytes)
    digest = hashlib.sha256(trajectory_bytes).hexdigest()
    if prepared.get('trajectoryFileSha256') != digest:
        raise ValueError('prepared plan source SHA256 does not match the trajectory file')
    if (prepared.get('targetMode') != 'recorded-eef' or prepared.get('timeScale') != 1
            or prepared.get('initialTransitionSeconds') != 4
            or prepared.get('controlFrequencyHz') != 50):
        raise ValueError('managed replay requires recorded-eef, timeScale=1, transition=4s, command cap=50Hz')
    frames = prepared.get('selectedFrames')
    if (not isinstance(frames, list) or not frames
            or any(type(frame) is not int for frame in frames)
            or frames != list(range(frames[0], frames[-1] + 1))):
        raise ValueError('prepared selectedFrames must be consecutive original source frames')
    plan = replay.build_replay_plan(
        document, start_frame=frames[0], end_frame=frames[-1], source='recorded-eef',
        measured_joints=prepared['startMeasuredJoints'], observed_eef=prepared['initialObservedEef20'],
        time_scale=1., control_frequency=50., initial_transition_seconds=4.)
    rebuilt = _json_value(plan.as_dict())
    # Runtime timings inside solver diagnostics can differ. Compare all source,
    # target and command values, not those nondeterministic diagnostic timings.
    for key in ('sourceRows', 'jointTargets', 'targetEef20', 'startMeasuredJoints',
                'commandSamples', 'selectedFrames', 'sourceTimestampsSec', 'sourceFrame',
                'jointInterpolation', 'gripperInterpolation'):
        if rebuilt[key] != prepared.get(key):
            raise ValueError('saved plan no longer matches deterministic replay planner: ' + key)
    if (plan.bridge['provenance']['maxPositionErrorM'] != .005
            or abs(plan.bridge['provenance']['maxRotationErrorRad'] - np.deg2rad(3)) > 1e-12
            or plan.bridge['provenance']['physicalBoundsRelaxed'] is not False):
        raise ValueError('replay physical bounds or 5mm/3deg IK contract changed')
    return plan, prepared, document, {
        'trajectoryFile': str(Path(trajectory_path).resolve()), 'trajectoryFileSha256': digest,
        'preparedPlanFile': str(Path(prepared_path).resolve()),
        'preparedPlanSha256': hashlib.sha256(prepared_bytes).hexdigest(),
        'sourceMetadata': {key: value for key, value in document.items() if key != 'rows'},
        'policyInferenceUsed': False, 'benchmarkEligible': False,
    }


def _status():
    with urllib.request.urlopen('http://127.0.0.1:5054/api/rollouts/status', timeout=.75) as response:
        return json.load(response)


class OwnerGuard:
    """Check ownership off the command loop; any loss is latched, never retried."""

    def __init__(self, package, session, stop, *, status_reader=_status, clock=time.monotonic):
        self.package, self.session, self.stop = Path(package), session, stop
        self.status_reader, self.clock = status_reader, clock
        self._lock, self._done = threading.Lock(), threading.Event()
        self._checked, self._error, self._thread = None, None, None

    def _poll(self):
        assert_managed_owner(self.status_reader(), os.getpid(), self.session, str(self.package))
        with self._lock:
            self._checked = self.clock()

    def _cancel_check(self):
        if self.stop.is_set() or (self.package / 'STOP').exists():
            raise InterruptedError('managed dataset replay was stopped')

    def start(self, timeout=5.):
        deadline = self.clock() + timeout
        while True:
            self._cancel_check()
            try:
                self._poll()
                break
            except Exception:
                if self.clock() >= deadline:
                    raise
                time.sleep(.05)
        self._thread = threading.Thread(target=self._watch, daemon=True, name='dataset-replay-owner')
        self._thread.start()

    def _watch(self):
        while not self._done.wait(.25):
            try:
                self._poll()
            except Exception as exc:
                with self._lock:
                    self._error = str(exc)
                return

    def check(self):
        self._cancel_check()
        with self._lock:
            if self._error is not None:
                raise RuntimeError('evaluator ownership lost: ' + self._error)
            if self._checked is None or self.clock() - self._checked > 1.25:
                raise RuntimeError('evaluator ownership check is stale')

    def close(self):
        self._done.set()
        if self._thread is not None:
            self._thread.join(timeout=1.)


class GuardedPublisher:
    """Retain RosActionPublisher driver gates and add native/owner/stop gates."""

    def __init__(self, publisher, feedback, owner):
        self.publisher, self.feedback, self.owner = publisher, feedback, owner
        self._driver_check = publisher.check_health
        # RosActionPublisher also checks while waiting for its send slot and
        # subscribers, and immediately before each arm publication. Preserve
        # those sites while making STOP/owner/native checks effective there too.
        publisher.check_health = self.check_health

    @property
    def health(self):
        return self.publisher.health

    @property
    def publication(self):
        return self.publisher.publication

    @publication.setter
    def publication(self, value):
        self.publisher.publication = value

    def check_health(self):
        self.owner.check()
        self.feedback.check_feedback()
        self._driver_check()

    def configure_publish_frequency(self, frequency):
        self.check_health()
        self.publisher.configure_publish_frequency(frequency)

    def publish(self, action, interface):
        self.check_health()
        self.publisher.publish(action, interface)

    def run_checked(self, call):
        self.check_health()
        done, outcome = threading.Event(), {}

        def worker():
            try:
                outcome['value'] = call()
            except BaseException as exc:
                outcome['error'] = exc
            finally:
                done.set()

        threading.Thread(target=worker, daemon=True, name='dataset-replay-read-only').start()
        while not done.wait(.02):
            self.check_health()
        self.check_health()
        if 'error' in outcome:
            raise outcome['error']
        return outcome['value']


def _close_publisher(publisher):
    if publisher is None:
        return
    handles = [getattr(publisher, name, None) for name in
               ('_joint_left', '_joint_right', '_eef_left', '_eef_right')]
    handles.extend(getattr(publisher, '_health_subscribers', []))
    for handle in handles:
        if handle is not None:
            handle.unregister()


def execute_managed(plan, prepared, output, feedback, stop, *, publisher_factory=None,
                    owner_factory=OwnerGuard, clock=time.monotonic, wall=time.time, sleep=time.sleep):
    """Only explicit execution constructs an action publisher, after live checks."""
    output = Path(output).resolve()
    session, package = os.environ.get('ROBOT_EVAL_SESSION_ID'), os.environ.get('ROBOT_EVAL_PACKAGE')
    if not session or not package or output != Path(package).resolve():
        raise RuntimeError('managed replay requires the exact evaluator session output package')
    owner, publisher, progress = owner_factory(output, session, stop), None, None
    try:
        owner.start()
        owner.check()
        snapshot = feedback.snapshot()
        validate_start({'initialSnapshot': {'joint14': list(plan.start_joints),
                                            'eef20': prepared['initialObservedEef20']}}, snapshot, now=wall())
        _save(output / 'initial_snapshot.json', snapshot)
        if publisher_factory is None:
            from .client import RosActionPublisher
            publisher_factory = RosActionPublisher
        publisher = publisher_factory(control_frequency_hz=plan.control_frequency)
        checked = GuardedPublisher(publisher, feedback, owner)
        checked.check_health()
        with (output / 'client_trace.jsonl').open('a') as trace, \
                (output / 'client_command_trace.jsonl').open('x') as commands:
            execution = replay.execute_plan(plan, checked, trace, commands, clock=clock, wall=wall, sleep=sleep)
            progress = dict(execution)
            replay.wait_until(clock() + .5, checked, clock=clock, sleep=sleep)
            final = feedback.snapshot()
            execution.update(status='completed', endpointFeedback=replay.endpoint_errors(
                plan, final['joint14'], final['eef20']), driverFeedback=feedback.health.feedback_snapshot(),
                finalSnapshot=final, passiveSettleSeconds=.5)
            return execution
    except BaseException as exc:
        if progress is not None and not hasattr(exc, 'replay_progress'):
            exc.replay_progress = progress
        raise
    finally:
        owner.close()
        _close_publisher(publisher)


def compute_tracking(plan, command_path, poses):
    """Separate source EE, IK endpoint FK and every command FK from measured EE."""
    from .ee_tracking_metrics import analyze_tracking
    from .eef_trajectory import rot6d_to_matrix
    from .piper_ik import PiperIK, PIPER_DEFAULT_LOWER, PIPER_DEFAULT_UPPER
    commands = [json.loads(line) for line in Path(command_path).read_text().splitlines() if line.strip()]
    commands = [row for row in commands if row.get('commandPairPublished') is True]
    solver = PiperIK(PIPER_DEFAULT_LOWER, PIPER_DEFAULT_UPPER)
    result = {'policyInferenceUsed': False, 'benchmarkEligible': False,
              'nativeFeedbackIsExternalMetrology': False, 'arms': {},
              'referenceSource': 'recorded dataset EE, not model output',
              'initialTransitionSeparated': True, 'publishedCommandPairs': len(commands)}
    for side, qoff, poff in (('left', 0, 0), ('right', 7, 10)):
        native = list(poses[side])
        observations = ([row['ts'] for row in native], [row['xyz'] for row in native],
                        [row['rotation'] for row in native])
        comparisons = {}
        for kind in ('original_model_target', 'ik_target', 'command_fk'):
            selected = commands if kind == 'command_fk' else [row for row in commands if row['completesModelStep']]
            times, positions, rotations, segments = [], [], [], []
            for row in selected:
                index = row['modelStep']
                times.append(row['ts'])
                segments.append('initial_transition' if kind == 'command_fk' and index == 0 else 'source_trajectory')
                if kind == 'original_model_target':
                    pose = plan.target_eef[index]
                    position, rotation = pose[poff:poff + 3], rot6d_to_matrix(pose[poff + 3:poff + 9])
                else:
                    joints = row['action'] if kind == 'command_fk' else plan.joint_targets[index]
                    position, rotation = solver.forward(joints[qoff:qoff + 6])
                positions.append(position)
                rotations.append(rotation)
            comparisons[kind] = analyze_tracking(times, positions, rotations, *observations,
                                                 target_kind=kind, segments=segments)
        result['arms'][side] = {'hardwareFeedbackSource': '/puppet/end_pose_' + side,
                               'comparisons': comparisons}
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared-plan', required=True)
    parser.add_argument('--trajectory-file', required=True)
    parser.add_argument('--output-dir', default=os.environ.get('ROBOT_EVAL_PACKAGE'))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--execute-actions', action='store_true')
    mode.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    if not args.output_dir:
        parser.error('--output-dir or ROBOT_EVAL_PACKAGE is required')
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in
           ('feedback.jsonl', 'replay_result.json', 'replay_plan.json', 'client_command_trace.jsonl')):
        parser.error('use a fresh diagnostic output directory')
    result = {'status': 'preparing', 'executeActions': args.execute_actions,
              'policyInferenceUsed': False, 'benchmarkEligible': False,
              'completedSourceFrames': 0, 'publishedCommandPairs': 0,
              'hardwareArrivalVerified': False, 'startedAt': time.time()}
    plan, feedback, stop, old_signals = None, None, threading.Event(), {}
    try:
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGTERM, signal.SIGINT):
                old_signals[sig] = signal.getsignal(sig)
                signal.signal(sig, lambda *_: stop.set())
        plan, prepared, document, provenance = rebuild_prepared_plan(args.prepared_plan, args.trajectory_file)
        result.update(provenance)
        _save(output / 'replay_plan.json', {**provenance, **plan.as_dict(),
                                           'initialObservedEef20': prepared['initialObservedEef20'],
                                           'plannedAt': time.time()})
        if stop.is_set() or (output / 'STOP').exists():
            raise InterruptedError('managed dataset replay stopped before feedback subscription')
        feedback = PassiveFeedback(output / 'feedback.jsonl')
        feedback.wait_ready(5.)
        deadline = time.monotonic() + .5
        while time.monotonic() < deadline:
            if stop.is_set() or (output / 'STOP').exists():
                raise InterruptedError('managed dataset replay stopped during passive capture')
            feedback.check_feedback()
            time.sleep(.02)
        snapshot = feedback.snapshot()
        validate_start({'initialSnapshot': {'joint14': list(plan.start_joints),
                                            'eef20': prepared['initialObservedEef20']}}, snapshot)
        _save(output / 'initial_snapshot.json', snapshot)
        if args.execute_actions:
            result.update(execute_managed(plan, prepared, output, feedback, stop))
        else:
            result.update(status='dry_run_ready', measuredTrackingMetrics=None,
                          measuredTrackingNAReason='no_test_motion_published')
    except BaseException as exc:
        result.update(getattr(exc, 'replay_progress', {}))
        result.update(status='stopped' if isinstance(exc, InterruptedError) else 'failed',
                      error=str(exc), errorType=type(exc).__name__)
    finally:
        if feedback is not None:
            try:
                feedback.close()
            except Exception as exc:
                result['feedbackCloseError'] = str(exc)
        for sig, previous in old_signals.items():
            signal.signal(sig, previous)
        command_path = output / 'client_command_trace.jsonl'
        if plan is not None and feedback is not None and command_path.exists():
            try:
                _save(output / 'ee_tracking_metrics.json', compute_tracking(plan, command_path, feedback.poses))
                result['trackingMetricsStatus'] = 'computed'
            except Exception as exc:
                result.update(trackingMetricsStatus='failed', trackingMetricsError=str(exc))
        result['finishedAt'] = time.time()
        _save(output / 'replay_result.json', result)
    print(json.dumps({key: result.get(key) for key in
                      ('status', 'completedSourceFrames', 'publishedCommandPairs', 'error', 'trackingMetricsStatus')},
                     ensure_ascii=False), flush=True)
    return 0 if result['status'] in ('completed', 'dry_run_ready') and result.get('trackingMetricsStatus') != 'failed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
