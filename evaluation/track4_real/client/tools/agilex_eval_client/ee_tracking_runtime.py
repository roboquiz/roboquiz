"""Passive EE evidence and evaluator-owned, right-only tracking execution.

Importing this module or constructing PassiveFeedback cannot publish commands.
Execution is a separate explicit operation and never resets, enables or homes.
"""
from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
import signal
import threading
import time
import urllib.request

import numpy as np
from scipy.spatial.transform import Rotation

from .client import DriverHealthInterlock
from .piper_ik import PIPER_DEFAULT_LOWER, PIPER_DEFAULT_UPPER
from tools.songling_eval_orchestrator.piper_driver_runtime import measured_gripper_metres


def _finite(values, shape, label):
    array = np.asarray(values, dtype=float)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(label + ' has invalid shape or nonfinite values')
    return array


def _joint7(values):
    array = _finite(values, (7,), 'right joint command')
    if np.any(array[:6] < PIPER_DEFAULT_LOWER) or np.any(array[:6] > PIPER_DEFAULT_UPPER):
        raise ValueError('right joint command exceeds physical bounds')
    if not 0 <= array[6] <= .08:
        raise ValueError('right gripper command exceeds physical bounds')
    return array


class PassiveFeedback:
    """Subscribe to raw native pose, ROS joints and driver health, never publish.

    ``ts`` is the driver PoseStamped header; ``receivedAt`` is this subscriber's
    wall clock. Neither is claimed to be a physical CAN sampling timestamp.
    """

    def __init__(self, output_path, *, ros=None, message_types=None,
                 clock=time.monotonic, wall=time.time):
        if ros is None:
            import rospy
            ros = rospy
        if message_types is None:
            from geometry_msgs.msg import PoseStamped
            from sensor_msgs.msg import JointState
            from std_msgs.msg import String
            message_types = {'pose': PoseStamped, 'joint': JointState, 'health': String}
        self.rospy, self.message_types = ros, message_types
        self._clock, self._wall = clock, wall
        self._lock = threading.RLock()
        self._closed, self._error = False, None
        self.poses = {'left': [], 'right': []}
        self.joints = {}
        self.health = DriverHealthInterlock(clock=clock, wall=wall)
        self.subscribers = []
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._stream = path.open('x', buffering=1)
        try:
            if not ros.core.is_initialized():
                ros.init_node('agilex_ee_tracking_test', anonymous=True, disable_signals=True)
            for side in ('left', 'right'):
                for kind, topic in (('pose', '/puppet/end_pose_' + side),
                                    ('joint', '/puppet/joint_' + side),
                                    ('health', '/can_' + side + '/health_status')):
                    self.subscribers.append(ros.Subscriber(
                        topic, message_types[kind],
                        lambda msg, side=side, kind=kind: self._receive(kind, side, msg),
                        queue_size=100 if kind != 'health' else 10))
        except BaseException:
            self.close()
            raise

    def _receive(self, kind, side, msg):
        received, monotonic = self._wall(), self._clock()
        with self._lock:
            if self._closed:
                return
            row = {'kind': kind, 'side': side, 'receivedAt': received,
                   'receivedMonotonic': monotonic}
            try:
                if kind == 'health':
                    row['raw'] = msg.data
                    self.health.update(side, msg.data)
                else:
                    stamp = float(msg.header.stamp.to_sec())
                    if not math.isfinite(stamp) or stamp <= 0:
                        raise ValueError('feedback header timestamp is invalid')
                    row.update(ts=stamp, frameId=str(msg.header.frame_id))
                    if kind == 'pose':
                        p, q = msg.pose.position, msg.pose.orientation
                        xyz = _finite([p.x, p.y, p.z], (3,), 'native position')
                        quat = _finite([q.x, q.y, q.z, q.w], (4,), 'native quaternion')
                        if np.linalg.norm(quat) < 1e-10:
                            raise ValueError('native quaternion is zero')
                        row.update(xyz=xyz.tolist(), xyzw=quat.tolist(),
                                   rotation=Rotation.from_quat(quat).as_matrix().tolist())
                        self.poses[side].append(row)
                    else:
                        positions = _finite(list(msg.position[:7]), (7,), 'ROS joint feedback')
                        row.update(positions=positions.tolist(), names=list(msg.name))
                        self.joints[side] = row
            except Exception as exc:
                row['error'] = str(exc)
                self._error = f'{side} {kind} feedback: {exc}'
            try:
                self._stream.write(json.dumps(row, allow_nan=False) + '\n')
            except Exception as exc:
                self._error = 'feedback evidence write failed: ' + str(exc)

    def check_feedback(self, maxage=.25):
        self.health.check()
        now, mono = self._wall(), self._clock()
        with self._lock:
            if self._closed:
                raise RuntimeError('feedback reader is closed')
            if self._error:
                raise RuntimeError(self._error)
            for side in ('left', 'right'):
                for row in (self.poses[side][-1] if self.poses[side] else None,
                            self.joints.get(side)):
                    if row is None or not (-.1 <= now - row['ts'] <= maxage) or mono - row['receivedMonotonic'] > maxage:
                        raise RuntimeError(side + ' native pose/joint feedback is missing or stale')

    def wait_ready(self, timeout=3.):
        self.health.wait_ready(timeout)
        deadline = self._clock() + timeout
        while True:
            with self._lock:
                ready = all(self.poses[s] and s in self.joints for s in ('left', 'right'))
                error = self._error
            if ready or error or self._clock() >= deadline:
                self.check_feedback()
                return
            self.health.check()
            time.sleep(.01)

    def snapshot(self):
        self.check_feedback()
        driver = self.health.feedback_snapshot()
        result = {'joint14': [], 'eef20': [], 'capturedAt': self._wall(),
                  'poseStamps': {}, 'driverFeedback': driver}
        with self._lock:
            for side in ('left', 'right'):
                # The raw CAN health radians use exact pi/180000 conversion.
                q = _finite(driver[side]['joints'], (6,), side + ' raw CAN joints')
                grip = measured_gripper_metres(driver[side]['gripperMetres'])
                pose = self.poses[side][-1]
                matrix = np.asarray(pose['rotation'])
                result['joint14'].extend(q.tolist() + [grip])
                result['eef20'].extend(pose['xyz'] + matrix[:, 0].tolist() + matrix[:, 1].tolist() + [grip / .08])
                result['poseStamps'][side] = pose['ts']
        return result

    def close(self):
        with self._lock:
            self._closed = True
        for sub in self.subscribers:
            sub.unregister()
        self.subscribers = []
        with self._lock:
            self._stream.close()


def assert_managed_owner(status, pid, session_id, package):
    """Reject unmanaged execution and any still-active evaluator holder."""
    if not isinstance(status, dict) or not session_id or not package:
        raise RuntimeError('EE test requires an evaluator session and package')
    client, current, motion = (status.get(k) or {} for k in ('client', 'current', 'motion'))
    controller = motion.get('controller') or {}
    if client.get('owned') is not True or client.get('running') is not True or client.get('pid') != pid:
        raise RuntimeError('EE test is not the evaluator-owned running Client PID')
    if current.get('id') != session_id or current.get('status') != 'running':
        raise RuntimeError('EE test session identity or running state changed')
    if Path(str(current.get('packagePath', ''))).resolve() != Path(package).resolve():
        raise RuntimeError('EE test recording package identity changed')
    if controller.get('holding') is not False or controller.get('homing') is not False:
        raise RuntimeError('evaluator holder/home has not released command ownership')
    if any(motion.get(k) is not False for k in ('inhibited', 'emergencyStopLatched', 'stopInProgress')):
        raise RuntimeError('evaluator motion is inhibited, stopped or unverified')
    if controller.get('available') is not True:
        raise RuntimeError('evaluator arm controller is unavailable')
    if motion.get('beforeRollout') is not False or motion.get('afterRollout') is not False:
        raise RuntimeError('EE tracking diagnostic requires before/afterRollout=false')


def _status(base_url):
    with urllib.request.urlopen(base_url.rstrip('/') + '/api/rollouts/status', timeout=.75) as response:
        return json.load(response)


def execute_plan(plan, feedback, output_dir, base_url='http://127.0.0.1:5054', *,
                 clock=time.monotonic, wall=time.time, sleep=time.sleep, status_reader=None):
    """Explicit managed execution; returns failure evidence without resuming.

    All commands are validated before a ROS publisher exists. The evaluator
    owns subsequent stationary hold; this function never publishes left-arm,
    disable, reset, enable, home or base commands. STOP is an operator cancel.
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    result = {'status': 'preparing', 'success': False, 'startedAt': wall(),
              'publishedCommands': [], 'completedWaypoints': [], 'hardwareArrivalVerified': False,
              'publishedArms': [], 'policyInferenceUsed': False}
    stop, owner_stop = threading.Event(), threading.Event()
    owner_state = {'checked': None, 'error': None}
    owner_lock = threading.Lock()
    old_signals = {}
    publisher = None
    stream = None
    read_status = status_reader or (lambda: _status(base_url))
    session = os.environ.get('ROBOT_EVAL_SESSION_ID')
    package = os.environ.get('ROBOT_EVAL_PACKAGE')

    def check_owner():
        assert_managed_owner(read_status(), os.getpid(), session, package)

    def watch_owner():
        while not owner_stop.wait(.25):
            try:
                check_owner()
                with owner_lock:
                    owner_state['checked'] = clock()
            except Exception as exc:
                with owner_lock:
                    owner_state['error'] = str(exc)
                return

    def check():
        if stop.is_set() or (output / 'STOP').exists() or feedback.rospy.is_shutdown():
            raise InterruptedError('EE tracking operator stop requested')
        feedback.check_feedback()
        with owner_lock:
            if owner_state['error']:
                raise RuntimeError('evaluator ownership lost: ' + owner_state['error'])
            if owner_state['checked'] is None or clock() - owner_state['checked'] > 1.25:
                raise RuntimeError('evaluator ownership verification expired')

    try:
        if not package or not session:
            raise RuntimeError('execute requires ROBOT_EVAL_SESSION_ID and ROBOT_EVAL_PACKAGE')
        package_path = Path(package).resolve()
        if output.resolve() != package_path and package_path not in output.resolve().parents:
            raise RuntimeError('EE tracking output must be inside its evaluator package')
        start = _joint7(plan['startRightJoint7'])
        commands = plan['commands']
        waypoints = plan['waypoints']
        if not commands or not waypoints:
            raise ValueError('tracking plan is empty')
        previous = 0.
        for row in commands:
            q = _joint7(row['rightJoint7'])
            stamp = float(row['time_from_start'])
            if not math.isfinite(stamp) or stamp - previous < .02 - 1e-8:
                raise ValueError('tracking commands must preserve at least 20ms intervals')
            if q[6] != start[6]:
                raise ValueError('tracking test must keep the right gripper fixed')
            _finite(row['rightXyzM'], (3,), 'command FK xyz')
            _finite(row['rightRotation'], (3, 3), 'command FK rotation')
            if type(row['waypointIndex']) is not int or not 0 <= row['waypointIndex'] < len(waypoints):
                raise ValueError('tracking command waypoint index is invalid')
            previous = stamp
        # Initialization is owned by the evaluator; only wait for its spawn bookkeeping.
        deadline = clock() + 5.
        while True:
            try:
                check_owner()
                break
            except Exception:
                if clock() >= deadline or (output / 'STOP').exists():
                    raise
                sleep(.05)
        feedback.check_feedback()
        actual = feedback.snapshot()['joint14'][7:]
        if np.max(np.abs(np.asarray(actual[:6]) - start[:6])) > .02 or abs(actual[6] - start[6]) > .001:
            raise RuntimeError('right arm moved since plan preparation; prepare a fresh plan')
        owner_state['checked'] = clock()
        threading.Thread(target=watch_owner, daemon=True, name='ee-test-owner-check').start()
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGTERM, signal.SIGINT):
                old_signals[sig] = signal.getsignal(sig)
                signal.signal(sig, lambda signum, frame: stop.set())
        check()
        # This is the only Publisher construction in the whole module.
        publisher = feedback.rospy.Publisher('/master/joint_right', feedback.message_types['joint'],
                                             queue_size=1, tcp_nodelay=True)
        subscriber_deadline = clock() + 2.
        while publisher.get_num_connections() < 1:
            check()
            if clock() >= subscriber_deadline:
                raise RuntimeError('right Piper command subscriber unavailable')
            sleep(.01)
        stream = (output / 'commands.jsonl').open('x', buffering=1)
        start_clock, previous_sent, previous_planned = clock(), None, 0.
        result['status'] = 'running'
        for index, row in enumerate(commands):
            interval = row['time_from_start'] - previous_planned
            due = start_clock + row['time_from_start'] if previous_sent is None else previous_sent + interval
            while clock() < due:
                check()
                sleep(min(.01, max(0., due - clock())))
            check()
            message = feedback.message_types['joint']()
            message.header.stamp = feedback.rospy.Time.now()
            message.position = list(row['rightJoint7'])
            publisher.publish(message)
            previous_sent, previous_planned = clock(), row['time_from_start']
            command = copy.deepcopy(row)
            command.update(ts=wall(), monotonicTs=previous_sent, commandIndex=index,
                           commandPublished=True, feedbackAcknowledged=None,
                           elapsedSec=previous_sent-start_clock, scheduleLatenessSec=max(0., previous_sent-due))
            result['publishedCommands'].append(command)
            result['publishedArms'] = ['right']
            stream.write(json.dumps(command, allow_nan=False) + '\n')
            if row['completesWaypoint']:
                endpoint = copy.deepcopy(waypoints[row['waypointIndex']])
                endpoint.update(ts=command['ts'], waypointIndex=row['waypointIndex'], segment=row['segment'])
                result['completedWaypoints'].append(endpoint)
        # Collect independent feedback after the final command, without more motion commands.
        settle_until = clock() + .5
        while clock() < settle_until:
            check()
            sleep(min(.01, max(0., settle_until-clock())))
        result.update(status='completed', success=True, endpointFeedback=feedback.snapshot())
    except BaseException as exc:
        result.update(status='stopped' if isinstance(exc, InterruptedError) else 'failed',
                      error=str(exc), errorType=type(exc).__name__)
    finally:
        owner_stop.set()
        for sig, previous_handler in old_signals.items():
            signal.signal(sig, previous_handler)
        if publisher is not None:
            publisher.unregister()
        if stream is not None:
            stream.close()
        result.update(finishedAt=wall(), publishedCommandCount=len(result['publishedCommands']),
                      completedWaypointCount=len(result['completedWaypoints']))
        (output / 'execution_result.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    return result
