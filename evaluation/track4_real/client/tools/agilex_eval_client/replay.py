"""Replay a selected native training prefix without contacting a policy server.

The default is read-only planning against current ROS feedback. Execution is
explicit, plans the entire prefix first, and uses the existing driver health
interlock. This tool does not enable motors, reset faults, or home the robot.
The evaluator owns recording, stopping, and subsequent homing.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from numbers import Integral, Real
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.agilex_eval_client.client import DriverHealthError, empty_publication
from tools.agilex_eval_client.chunk_playback import _publication, _write, wait_until
from tools.agilex_eval_client.eef_joint_bridge import PiperEefJointBridge
from tools.agilex_eval_client.eef_trajectory import _numeric_array, rot6d_to_matrix
from tools.agilex_eval_client.piper_ik import PIPER_DEFAULT_LOWER, PIPER_DEFAULT_UPPER


JOINT_INDICES = (0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12)
GRIPPER_INDICES = (6, 13)
SOURCES = ('recorded-joint', 'recorded-eef', 'fk-eef')
LOWER14 = np.r_[PIPER_DEFAULT_LOWER, 0., PIPER_DEFAULT_LOWER, 0.]
UPPER14 = np.r_[PIPER_DEFAULT_UPPER, .08, PIPER_DEFAULT_UPPER, .08]


def _positive(value, label, minimum=0., inclusive=False):
    if (isinstance(value, bool) or not isinstance(value, Real)
            or not math.isfinite(value) or (value < minimum if inclusive else value <= minimum)):
        raise ValueError(f'{label} must be finite and {">=" if inclusive else ">"} {minimum}')
    return float(value)


def validate_joint14(value, label='joint14'):
    joints = _numeric_array(value, (14,), label)
    if np.any(joints < LOWER14) or np.any(joints > UPPER14):
        raise ValueError(f'{label} exceeds Piper physical joint/gripper bounds')
    return joints


def pose_to_rot6d(pose, label='pose xyz + quaternion xyzw'):
    """Validate a native pose and convert xyzw to matrix-column rot6d."""
    pose = _numeric_array(pose, (7,), label)
    norm = float(np.linalg.norm(pose[3:]))
    if norm < 1e-12:
        raise ValueError(f'{label} has a zero quaternion')
    x, y, z, w = pose[3:] / norm
    rotation = np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ])
    return np.r_[pose[:3], rotation[:, 0], rotation[:, 1]]


def recorded_eef20(row):
    joints = validate_joint14(row['joint14'])
    return np.r_[pose_to_rot6d(row['leftPoseXyzXyzw']), joints[6] / .08,
                 pose_to_rot6d(row['rightPoseXyzXyzw']), joints[13] / .08]


def fk_eef20(joints, solver):
    joints = validate_joint14(joints)
    output = []
    for offset in (0, 7):
        xyz, rotation = solver.forward(joints[offset:offset + 6])
        output.extend(np.r_[xyz, rotation[:, 0], rotation[:, 1], joints[offset + 6] / .08])
    return _numeric_array(output, (20,), 'FK EEF20')


def select_rows(document, start_frame, end_frame):
    if (isinstance(start_frame, bool) or not isinstance(start_frame, Integral)
            or isinstance(end_frame, bool) or not isinstance(end_frame, Integral)
            or not 0 <= start_frame <= end_frame):
        raise ValueError('frame range must be nonnegative, inclusive, and ordered')
    if not isinstance(document, dict) or not isinstance(document.get('rows'), list):
        raise ValueError('trajectory must contain a rows list')
    selected = []
    for row in document['rows']:
        if not isinstance(row, dict) or isinstance(row.get('frame'), bool) or not isinstance(row.get('frame'), Integral):
            raise ValueError('every trajectory row must have an integer frame')
        if start_frame <= row['frame'] <= end_frame:
            selected.append(row)
    if [row['frame'] for row in selected] != list(range(start_frame, end_frame + 1)):
        raise ValueError('selected frames must occur exactly once, consecutively, in source order')
    previous_time = None
    for row in selected:
        stamp = _positive(row['timeSec'], 'source timestamp', inclusive=True)
        if previous_time is not None and stamp <= previous_time:
            raise ValueError('selected source timestamps must be strictly increasing')
        previous_time = stamp
        validate_joint14(row['joint14'], f'frame {row["frame"]} joint14')
        recorded_eef20(row)  # Validate both poses even when publishing recorded joints.
    return tuple(selected)


@dataclass(frozen=True)
class ReplayPoint:
    positions: tuple[float, ...]
    time_from_start: float
    source_index: int
    fraction: float
    completes_source_frame: bool


@dataclass(frozen=True)
class ReplayPlan:
    rows: tuple[dict, ...]
    joint_targets: tuple[tuple[float, ...], ...]
    target_eef: tuple[tuple[float, ...], ...]
    start_joints: tuple[float, ...]
    points: tuple[ReplayPoint, ...]
    source: str
    time_scale: float
    control_frequency: float
    initial_transition_seconds: float
    diagnostics: dict
    bridge: dict | None

    def as_dict(self):
        return {
            'schemaVersion': 1, 'targetMode': self.source, 'policyInferenceUsed': False,
            'commandInterface': 'joint', 'sourceFrame': 'native_per_arm_base',
            'sourceRows': self.rows, 'jointTargets': self.joint_targets,
            'targetEef20': self.target_eef, 'startMeasuredJoints': self.start_joints,
            'sourceTimestampsSec': [row['timeSec'] for row in self.rows],
            'selectedFrames': [row['frame'] for row in self.rows],
            'timeScale': self.time_scale, 'controlFrequencyHz': self.control_frequency,
            'initialTransitionSeconds': self.initial_transition_seconds,
            'plannedDurationSec': self.points[-1].time_from_start,
            'gripperInterpolation': 'zero_order_hold; change only at original source endpoints',
            'jointInterpolation': 'linear between consecutive original source endpoints',
            'scheduler': 'preserve source intervals; extend on delay, never catch up in bursts',
            'diagnostics': self.diagnostics, 'bridge': self.bridge,
            'commandSamples': [asdict(point) for point in self.points],
            'hardwareArrivalVerified': False,
        }


def build_replay_plan(document, *, start_frame=0, end_frame=20, source='recorded-joint',
                      measured_joints, observed_eef=None, time_scale=8., control_frequency=50.,
                      initial_transition_seconds=2., bridge=None):
    """Pure, all-or-nothing preparation; no ROS publication is possible here."""
    if source not in SOURCES:
        raise ValueError(f'unsupported replay source: {source}')
    time_scale = _positive(time_scale, 'time scale', 1., inclusive=True)
    frequency = _positive(control_frequency, 'control frequency')
    transition = _positive(initial_transition_seconds, 'initial transition seconds')
    rows = select_rows(document, start_frame, end_frame)
    start = validate_joint14(measured_joints, 'measured starting joints')
    recorded = np.asarray([row['joint14'] for row in rows], dtype=float)
    native_eef = np.asarray([recorded_eef20(row) for row in rows])
    bridge_result = None
    if source == 'recorded-joint':
        targets = recorded
        target_eef = native_eef
    else:
        bridge = bridge if bridge is not None else PiperEefJointBridge()
        target_eef = (native_eef if source == 'recorded-eef'
                      else np.asarray([fk_eef20(joints, bridge.solver) for joints in recorded]))
        bridge_result = bridge.prepare(target_eef, observed_eef, start)
        targets = np.asarray(bridge_result.joint_actions, dtype=float)
    for index, target in enumerate(targets):
        validate_joint14(target, f'planned frame {rows[index]["frame"]}')

    points, previous, cumulative = [], start.copy(), 0.
    for index, (row, target) in enumerate(zip(rows, targets)):
        duration = transition if index == 0 else (row['timeSec'] - rows[index - 1]['timeSec']) * time_scale
        # Floor keeps each subdivision at or below the requested command rate.
        # An original interval below one command period is explicitly extended.
        samples = max(1, int(math.floor(duration * frequency + 1e-10)))
        for substep in range(1, samples + 1):
            fraction = substep / samples
            command = previous + (target - previous) * fraction
            command[list(GRIPPER_INDICES)] = target[list(GRIPPER_INDICES)] if substep == samples else previous[list(GRIPPER_INDICES)]
            points.append(ReplayPoint(tuple(map(float, command)), cumulative + duration * fraction,
                                      index, fraction, substep == samples))
        cumulative += duration
        previous = target
    path = np.vstack([start, targets])[:, JOINT_INDICES]
    commands = np.vstack([start, [p.positions for p in points]])[:, JOINT_INDICES]
    diagnostics = {
        'maxInitialJointDeltaRad': float(np.max(np.abs(path[1] - path[0]))),
        'maxAdjacentSourceJointDeltaRad': float(np.max(np.abs(np.diff(recorded[:, JOINT_INDICES], axis=0)))) if len(rows) > 1 else 0.,
        'maxAdjacentPlannedJointDeltaRad': float(np.max(np.abs(np.diff(path[1:], axis=0)))) if len(rows) > 1 else 0.,
        'maxCommandJointDeltaRad': float(np.max(np.abs(np.diff(commands, axis=0)))),
        'maxDeviationFromRecordedJointRad': float(np.max(np.abs(targets[:, JOINT_INDICES] - recorded[:, JOINT_INDICES]))),
        'sourceDurationSec': float(rows[-1]['timeSec'] - rows[0]['timeSec']),
        'commandSampleCount': len(points),
        'physicalBoundsRelaxed': False, 'jointSpeedClippingApplied': False,
        'collisionOrDynamicsValidationPerformed': False,
    }
    return ReplayPlan(rows, tuple(tuple(map(float, q)) for q in targets),
                      tuple(tuple(map(float, pose)) for pose in target_eef), tuple(map(float, start)),
                      tuple(points), source, time_scale, frequency, transition, diagnostics,
                      bridge_result.as_dict() if bridge_result is not None else None)


def execute_plan(plan, publisher, trace, command_trace, *, clock=time.monotonic,
                 wall=time.time, sleep=time.sleep):
    """Publish a previously saved plan; errors never continue to later samples."""
    publisher.configure_publish_frequency(plan.control_frequency)
    anchor = last_sent = clock()
    previous_time, commands, completed = 0., 0, 0
    last_target, point = None, None
    try:
        for point in plan.points:
            publisher.publication = empty_publication()
            interval = max(point.time_from_start - previous_time, 1. / plan.control_frequency)
            deadline = max(anchor + point.time_from_start, last_sent + interval)
            wait_until(deadline, publisher, clock=clock, sleep=sleep)
            publisher.publish(point.positions, 'joint')
            if not publisher.publication['commandPairPublished']:
                raise RuntimeError('replay command pair was not fully published')
            last_sent, previous_time = clock(), point.time_from_start
            commands += 1
            last_target = list(point.positions)
            row = plan.rows[point.source_index]
            record = {
                'ts': wall(), 'interface': 'joint', 'commandInterface': 'joint',
                'replaySource': plan.source, 'policyInferenceUsed': False,
                'commandIndex': commands - 1, 'modelStep': point.source_index,
                'sourceFrame': row['frame'], 'sourceTimeSec': row['timeSec'],
                'fraction': point.fraction, 'completesModelStep': point.completes_source_frame,
                'action': last_target, 'plannedChunkTimeSec': point.time_from_start,
                'scheduleLatenessSec': max(0., last_sent - anchor - point.time_from_start),
                **_publication(publisher),
            }
            _write(command_trace, record)
            if point.completes_source_frame:
                completed += 1
                _write(trace, {
                    **record, 'step': point.source_index, 'actionDim': 14,
                    'rawAction': row['joint14'] if plan.source == 'recorded-joint' else plan.target_eef[point.source_index],
                    'rawActionDim': 14 if plan.source == 'recorded-joint' else 20,
                    'sourceRow': row, 'state': plan.start_joints, 'stateInterface': 'joint',
                    'driverFeedback': publisher.health.feedback_snapshot(),
                    'trajectory': {'mode': 'training_dataset_replay', 'gripperInterpolation': 'zero_order_hold',
                                   'playbackTimeScale': plan.time_scale, 'commandTraceIndex': commands - 1},
                })
                print(f'[replay] source_frame={row["frame"]} completed={completed}/{len(plan.rows)} '
                      f'commands={commands} elapsed={clock()-anchor:.2f}s', flush=True)
        return {'completedSourceFrames': completed, 'publishedCommandPairs': commands,
                'elapsedSec': clock() - anchor, 'lastPublishedTarget': last_target}
    except BaseException as exc:
        exc.replay_progress = {'completedSourceFrames': completed, 'publishedCommandPairs': commands,
                               'lastPublishedTarget': last_target, 'elapsedSec': clock() - anchor,
                               'lastPublication': _publication(publisher)}
        _write(trace, {'ts': wall(), 'event': 'client_stopped',
                       'reason': 'driver_health_interlock' if isinstance(exc, DriverHealthError) else 'dataset_replay_error',
                       'error': str(exc), 'policyInferenceUsed': False,
                       'completedSourceFrames': completed, 'publishedCommandPairs': commands,
                       'action': list(point.positions) if point is not None else None,
                       'sourceFrame': plan.rows[point.source_index]['frame'] if point is not None else None,
                       'lastPublishedTarget': last_target,
                       'driverFeedback': publisher.health.feedback_snapshot(), **_publication(publisher)})
        raise


def endpoint_errors(plan, actual_joints, actual_eef):
    actual_joints = _numeric_array(actual_joints, (14,), 'actual final joints')
    actual_eef = _numeric_array(actual_eef, (20,), 'actual final EEF')
    joint_error = actual_joints - plan.joint_targets[-1]
    output = {
        'actualJoint14': actual_joints.tolist(), 'actualEef20': actual_eef.tolist(),
        'jointErrorFromLastCommandRad12': joint_error[list(JOINT_INDICES)].tolist(),
        'maxJointErrorFromLastCommandRad': float(np.max(np.abs(joint_error[list(JOINT_INDICES)]))),
        'gripperErrorFromLastCommandM': joint_error[list(GRIPPER_INDICES)].tolist(),
        'eefErrorFromSourceTarget': {},
        'arrivalInterpretation': 'measured endpoint errors only; no implicit arrival or task-success threshold',
    }
    for side, offset in [('left', 0), ('right', 10)]:
        target = np.asarray(plan.target_eef[-1])
        rotation = rot6d_to_matrix(actual_eef[offset+3:offset+9]).T @ rot6d_to_matrix(target[offset+3:offset+9])
        output['eefErrorFromSourceTarget'][side] = {
            'positionErrorM': float(np.linalg.norm(actual_eef[offset:offset+3] - target[offset:offset+3])),
            'rotationErrorRad': float(np.arccos(np.clip((np.trace(rotation)-1.)/2., -1., 1.))),
        }
    return output


def _save_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def run_replay(document, *, trajectory_path, output_dir, reader, publisher=None,
               clock=time.monotonic, wall=time.time, sleep=time.sleep, **plan_options):
    """Injectable execution transaction. Plan is persisted before first command."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    provenance = {'trajectoryFile': str(Path(trajectory_path).resolve()),
                  'trajectoryFileSha256': hashlib.sha256(Path(trajectory_path).read_bytes()).hexdigest(),
                  'sourceMetadata': {key: value for key, value in document.items() if key != 'rows'},
                  'policyInferenceUsed': False}
    result = {**provenance, 'status': 'preparing', 'executeActions': publisher is not None,
              'startedAt': wall(), 'hardwareArrivalVerified': False,
              'completedSourceFrames': 0, 'publishedCommandPairs': 0}
    checked = publisher.run_checked if publisher is not None else lambda call: call()
    with (output_dir / 'client_trace.jsonl').open('a') as trace, (output_dir / 'client_command_trace.jsonl').open('a') as commands:
        try:
            measured, observed = checked(lambda: (reader.read_joint_state(), reader._eef_state()))
            plan = checked(lambda: build_replay_plan(document, measured_joints=measured,
                                                     observed_eef=observed, **plan_options))
            _save_json(output_dir / 'replay_plan.json', {**provenance, **plan.as_dict(),
                                                        'initialObservedEef20': observed, 'plannedAt': wall()})
            _write(trace, {'ts': wall(), 'event': 'dataset_replay_plan_ready',
                           'policyInferenceUsed': False, 'source': plan.source,
                           'selectedFrames': [r['frame'] for r in plan.rows],
                           'diagnostics': plan.diagnostics, 'executed': False,
                           'commandPublished': False, 'planFile': 'replay_plan.json'})
            print(f'[replay] fully planned {len(plan.rows)} frames; source={plan.source}; '
                  f'policyInferenceUsed=false; diagnostics={json.dumps(plan.diagnostics)}', flush=True)
            if publisher is None:
                result.update(status='dry_run_planned', completedSourceFrames=0, publishedCommandPairs=0)
            else:
                result.update(execute_plan(plan, publisher, trace, commands, clock=clock, wall=wall, sleep=sleep))
                # Driver retains the last target. Passive, health-checked dwell.
                wait_until(clock() + .5, publisher, clock=clock, sleep=sleep)
                actual_joints, actual_eef = checked(lambda: (reader.read_joint_state(), reader._eef_state()))
                result.update(status='completed', endpointFeedback=endpoint_errors(plan, actual_joints, actual_eef),
                              driverFeedback=publisher.health.feedback_snapshot(), passiveSettleSeconds=.5)
            return result
        except BaseException as exc:
            result.update(getattr(exc, 'replay_progress', {}))
            result.update(status='failed', error=str(exc), errorType=type(exc).__name__,
                          bridgeDiagnostics=getattr(exc, 'diagnostics', None),
                          driverFeedback=publisher.health.feedback_snapshot() if publisher is not None else None)
            _write(trace, {'ts': wall(), 'event': 'dataset_replay_failed', 'error': str(exc),
                           'policyInferenceUsed': False, 'bridgeDiagnostics': getattr(exc, 'diagnostics', None)})
            raise
        finally:
            result['finishedAt'] = wall()
            _save_json(output_dir / 'replay_result.json', result)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trajectory-file', required=True)
    parser.add_argument('--start-frame', type=int, default=0)
    parser.add_argument('--end-frame', type=int, default=20, help='inclusive final original frame')
    parser.add_argument('--source', choices=SOURCES, default='recorded-joint')
    parser.add_argument('--time-scale', type=float, default=8., help='source timestamp dilation, >= 1')
    parser.add_argument('--control-frequency', type=float, default=50.)
    parser.add_argument('--initial-transition-seconds', type=float, default=2.)
    parser.add_argument('--output-dir', default=os.environ.get('ROBOT_EVAL_PACKAGE', '.'))
    parser.add_argument('--ros-timeout', type=float, default=2.)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--execute-actions', action='store_true')
    mode.add_argument('--dry-run', action='store_true', help='read feedback and save plan only (default)')
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    document = json.loads(Path(args.trajectory_file).read_text())
    # Reject source/range/option mistakes before creating any ROS publisher.
    select_rows(document, args.start_frame, args.end_frame)
    _positive(args.time_scale, 'time scale', 1., inclusive=True)
    _positive(args.control_frequency, 'control frequency')
    _positive(args.initial_transition_seconds, 'initial transition seconds')
    from tools.agilex_eval_client.run import RosObservationReader
    from tools.agilex_eval_client.client import RosActionPublisher
    reader = RosObservationReader(timeout=args.ros_timeout)
    reader.rospy.init_node('agilex_training_prefix_replay', anonymous=True, disable_signals=True)

    def interrupted(signum, _frame):
        raise InterruptedError(f'replay stopped by signal {signum}')

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    publisher = RosActionPublisher(control_frequency_hz=args.control_frequency) if args.execute_actions else None
    try:
        result = run_replay(document, trajectory_path=args.trajectory_file, output_dir=args.output_dir,
                            reader=reader, publisher=publisher, start_frame=args.start_frame, end_frame=args.end_frame,
                            source=args.source, time_scale=args.time_scale, control_frequency=args.control_frequency,
                            initial_transition_seconds=args.initial_transition_seconds)
        print(f'[replay] {result["status"]}; result={Path(args.output_dir) / "replay_result.json"}', flush=True)
        return 0
    except Exception as exc:
        print(f'[replay] stopped {type(exc).__name__}: {exc}', flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
