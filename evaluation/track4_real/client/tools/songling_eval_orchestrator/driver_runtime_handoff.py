#!/usr/bin/env python3
"""Reload a Piper ROS driver while preserving a continuously observed mode witness.

Receive-only until runpy starts the existing driver. No reset/enable/target or
zero-calibration commands are sent here. An old reset is never manufactured:
only its original bookkeeping can transfer, after two fresh old-driver samples
and an overlapping, independently received CAN stream prove continuity.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import runpy
import secrets
import socket
import struct
import sys
import threading
import time
import urllib.request

from tools.songling_eval_orchestrator.piper_driver_runtime import (
    PiperFrameHealth, OBSERVED_IDS, MOTOR_IDS, JOINT_IDS,
)

FEEDBACK_IDS = tuple(MOTOR_IDS) + (0x2A1,) + tuple(JOINT_IDS) + (0x2A8,)
RESET_FIELDS = ('lastModeResetAt', 'lastModeResetMonotonic', 'lastModeResetCanTimestamp')
MIT_FIELDS = ('lastMITAt', 'lastMITMonotonic')
CAN_FRAME = struct.Struct('=IB3x8s')
SO_TIMESTAMPNS = 35
SO_RXQ_OVFL = 40


class HandoffError(RuntimeError):
    pass


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def healthy_feedback(value, interface, wall, freshness=.5):
    """Validate raw evidence; old strict readiness may reject only tiny zero drift."""
    if value.get('schemaVersion') != 1 or value.get('canPort') != interface:
        raise HandoffError('old/new health identity mismatch')
    stamp = value.get('observedAt')
    if not number(stamp) or not -.1 <= wall - stamp <= freshness:
        raise HandoffError('health observedAt is missing or stale')
    if value.get('allMotorFeedbackFresh') is not True or value.get('allMotorsEnabled') is not True:
        raise HandoffError('motors must be fresh and already enabled')
    if value.get('faults') != [] or value.get('motorFaults') != []:
        raise HandoffError('driver or motor faults are present or unspecified')
    motors = value.get('motors', [])
    pairs = value.get('joints', {}).get('pairs', [])
    arm, grip = value.get('armStatus', {}), value.get('gripper', {})
    if len(motors) != 6 or len(pairs) != 3:
        raise HandoffError('incomplete feedback cohort')
    for row in motors + pairs + [arm, grip]:
        stamp = row.get('canTimestamp')
        if row.get('fresh') is not True or not number(stamp) or not -.1 <= wall - stamp <= freshness:
            raise HandoffError('raw feedback is missing or stale')
    if any(x.get('enabled') is not True or x.get('faults') != [] for x in motors):
        raise HandoffError('motor enable/fault evidence is incomplete')
    if (arm.get('ctrlMode'), arm.get('modeFeedback'), arm.get('armStatus'), arm.get('errorCode')) != (1, 1, 0, 0):
        raise HandoffError('current arm position mode/status is not verified')
    if arm.get('teachStatus') not in (0, 2):
        raise HandoffError('teaching mode is active or unknown')
    raw = grip.get('raw')
    if type(raw) is not int or not -1000 <= raw <= 80000 or grip.get('faults') != [] or grip.get('enabled') is not True:
        raise HandoffError('gripper feedback is outside the bounded zero-offset envelope')
    if value.get('joints', {}).get('fresh') is not True:
        raise HandoffError('joint cohort is not fresh')


class ContinuousHandoffMonitor(PiperFrameHealth):
    """Raw receive monitor with a sticky continuity fault, including duplicate SDK reads."""
    def __init__(self, interface, *, clock=time.monotonic, wall=time.time):
        super().__init__(interface, require_position_mode_reset=True, clock=clock, wall=wall)
        self._handoff_lock = threading.RLock()
        self.started_at = wall()
        self.first_feedback_at = None
        self.failure = None
        self._seen_stamps = {}
        self._last_received = {}
        self._transferred = False
        self._witness = None
        self._committed = False
        self._sdk_installed = False
        self._sdk_stamps = {}
        self._sdk_first_cohort = None
        self._receiver_stop = None

    def fail(self, reason):
        with self._handoff_lock:
            self.failure = self.failure or reason
            self.mark_connection_lost()

    def _continuity(self):
        if self._committed:
            return
        now = self._clock()
        if any(now - received > self.freshness_sec for received in self._last_received.values()):
            self.fail('raw feedback stream gap during handoff')
        if self.failure:
            raise HandoffError(self.failure)

    def observe(self, message):
        with self._handoff_lock:
            if self._committed:
                return super().observe(message)
            try:
                self._continuity()
                identifier, payload = message.arbitration_id, bytes(message.data)
                if (message.dlc != 8 or len(payload) != 8 or message.is_extended_id
                        or message.is_remote_frame or message.is_error_frame or getattr(message, 'is_fd', False)):
                    raise HandoffError('malformed/error CAN frame during handoff')
                stamp = message.timestamp
                if not number(stamp) or not -.1 <= self._wall() - stamp <= self.freshness_sec:
                    raise HandoffError('buffered/stale CAN source during handoff')
                if identifier not in OBSERVED_IDS:
                    return
                if (identifier == 0x151 and payload[3] == 0xAD
                        or identifier == 0x150 and payload[0] == 2
                        or identifier == 0x2A1 and (payload[0] == 2 or payload[3] == 1)):
                    raise HandoffError('MIT/teach/reset event changed the inherited mode witness')
                # Both the passive socket and SDK callback see the same frame.
                # Never let a duplicate or an older callback replace new evidence.
                previous = self._seen_stamps.get(identifier)
                if previous is not None and stamp <= previous:
                    return
                self._seen_stamps[identifier] = stamp
                if identifier in FEEDBACK_IDS:
                    self._last_received[identifier] = self._clock()
                    self.first_feedback_at = self._wall() if self.first_feedback_at is None else self.first_feedback_at
                super().observe(message)
            except (AttributeError, TypeError, ValueError, HandoffError) as exc:
                self.fail(str(exc))

    def observe_passive(self, message):
        with self._handoff_lock:
            if not self._committed:
                self.observe(message)

    def observe_sdk(self, message):
        """Commit only after two complete fresh SDK cohorts overlap passive RX."""
        with self._handoff_lock:
            if self._committed:
                return super().observe(message)
            self.observe(message)
            if self.failure:
                return
            identifier, stamp = message.arbitration_id, message.timestamp
            if identifier not in FEEDBACK_IDS:
                return
            self._sdk_stamps[identifier] = max(stamp, self._sdk_stamps.get(identifier, stamp))
            if (set(self._sdk_stamps) != set(FEEDBACK_IDS)
                    or any(not -.1 <= self._wall() - t <= self.freshness_sec for t in self._sdk_stamps.values())):
                return
            healthy_feedback(super().snapshot(), self.can_port, self._wall(), self.freshness_sec)
            if self._sdk_first_cohort is None:
                self._sdk_first_cohort = dict(self._sdk_stamps)
                return
            if not all(self._sdk_stamps[i] > self._sdk_first_cohort[i] for i in FEEDBACK_IDS):
                return
            if not self._transferred or super().snapshot()['positionModeRecoveryRequired']:
                self.fail('SDK mode witness invalid at handoff commit')
                return
            self._committed = True
            if self._receiver_stop is not None:
                self._receiver_stop.set()

    def snapshot(self, driver_enable_flag=False):
        with self._handoff_lock:
            value = super().snapshot(driver_enable_flag)
            value['driverRuntimeHandoff'] = {'committed': self._committed,
                'sdkMonitorInstalled': self._sdk_installed,
                'sdkFeedbackIds': sorted(self._sdk_stamps),
                'failure': self.failure}
            if self._sdk_installed and not self._committed:
                # Passive traffic must never authorize the new SDK driver if
                # its own receive callback has not demonstrated continuity.
                value['available'] = value['feedbackReady'] = False
            return value

    def assert_continuity(self):
        with self._handoff_lock:
            self._continuity()
            if set(self._last_received) != set(FEEDBACK_IDS):
                raise HandoffError('waiting for all raw feedback IDs')
            healthy_feedback(self.snapshot(), self.can_port, self._wall(), self.freshness_sec)

    def validate_source(self, source):
        self.assert_continuity()
        healthy_feedback(source, self.can_port, self._wall(), self.freshness_sec)
        if source['observedAt'] < self.first_feedback_at:
            raise HandoffError('source predates independently observed raw stream')
        if (source.get('requirePositionModeReset') is not True
                or source.get('positionModeRecoveryRequired') is not False
                or source.get('positionModeRecoveryObservationOnly') is not True
                or source.get('positionModeHardwareVerified') is not False):
            raise HandoffError('old mode witness is missing or requires recovery')
        for key in RESET_FIELDS:
            value = source.get(key)
            limit = self._clock() if key.endswith('Monotonic') else source['observedAt']
            if not number(value) or not 0 < value <= limit:
                raise HandoffError('invalid original reset witness: ' + key)
        # This schema doesn't publish historical MIT CAN timestamps. Accept only
        # explicitly absent MIT history, rather than guessing an ordering stamp.
        if any(key not in source or source[key] is not None for key in MIT_FIELDS):
            raise HandoffError('historical MIT timestamp evidence is incomplete')
        return {key: source[key] for key in RESET_FIELDS + MIT_FIELDS}

    def transfer(self, first, second):
        with self._handoff_lock:
            if self._transferred:
                raise HandoffError('mode witness transfer is single-use')
            one, two = self.validate_source(first), self.validate_source(second)
            if one != two or second['observedAt'] <= first['observedAt']:
                raise HandoffError('two independent source snapshots disagree or did not advance')
            if second['armStatus']['canTimestamp'] <= first['armStatus']['canTimestamp']:
                raise HandoffError('old driver raw stream did not advance')
            # Do not import old frames, freshness or gate flags. Only original
            # mode bookkeeping is copied into the independently observed stream.
            with self._lock:
                self._last_mode_reset_at = two['lastModeResetAt']
                self._last_mode_reset_monotonic = two['lastModeResetMonotonic']
                self._last_mode_reset_can_timestamp = two['lastModeResetCanTimestamp']
                self._last_mit_at = two['lastMITAt']
                self._last_mit_monotonic = two['lastMITMonotonic']
                self._last_mit_can_timestamp = None
                self._mode_recovery_required = False
                self._mode_recovery_reason = 'continuous_observation_handoff'
            self._witness = two
            self._transferred = True
            return dict(two)


class PassiveReceiver:
    def __init__(self, monitor):
        self.monitor, self.stop = monitor, threading.Event()
        monitor._receiver_stop = self.stop
        self.socket = socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
        self.socket.setsockopt(socket.SOL_CAN_RAW, 1, b''.join(struct.pack('=II', i, 0x1fffffff) for i in OBSERVED_IDS))
        self.socket.setsockopt(socket.SOL_CAN_RAW, 2, struct.pack('=I', 0x1fffffff))
        self.socket.setsockopt(socket.SOL_SOCKET, SO_TIMESTAMPNS, 1)
        self.socket.setsockopt(socket.SOL_SOCKET, SO_RXQ_OVFL, 1)
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 2 * 1024 * 1024)
        self.socket.settimeout(.05)
        self.socket.bind((monitor.can_port,))
        self.thread = threading.Thread(target=self.receive, name='piper-continuous-passive-observer', daemon=True)
        self.thread.start()

    def receive(self):
        from types import SimpleNamespace
        try:
            while not self.stop.is_set():
                try:
                    raw, ancillary, flags, _ = self.socket.recvmsg(16, socket.CMSG_SPACE(16) + socket.CMSG_SPACE(4))
                except socket.timeout:
                    with self.monitor._handoff_lock:
                        self.monitor._continuity()
                    continue
                stamp = None
                for level, kind, value in ancillary:
                    if level == socket.SOL_SOCKET and kind == SO_TIMESTAMPNS:
                        sec, nanos = struct.unpack('@ll', value)
                        stamp = sec + nanos / 1e9
                    if level == socket.SOL_SOCKET and kind == SO_RXQ_OVFL and struct.unpack('=I', value)[0]:
                        raise HandoffError('passive receive queue dropped frames')
                if flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC) or len(raw) != 16:
                    raise HandoffError('truncated passive CAN receive')
                identifier, dlc, payload = CAN_FRAME.unpack(raw)
                self.monitor.observe_passive(SimpleNamespace(arbitration_id=identifier & 0x1fffffff,
                    dlc=dlc, data=payload, timestamp=stamp, is_extended_id=bool(identifier & 0x80000000),
                    is_remote_frame=bool(identifier & 0x40000000), is_error_frame=bool(identifier & 0x20000000), is_fd=False))
                if self.monitor.failure:
                    break
        except Exception as exc:
            if not self.monitor._committed:
                self.monitor.fail(str(exc))
        finally:
            if self.monitor._committed:
                self.socket.close()

    def close(self):
        self.stop.set()
        self.thread.join(timeout=1)
        self.socket.close()


def driver_alive(pid, script):
    try:
        args = (Path('/proc') / str(pid) / 'cmdline').read_bytes().split(b'\0')
    except FileNotFoundError:
        return False
    return str(script).encode() in args


def web_health(url, side):
    with urllib.request.urlopen(url.rstrip('/') + '/api/rollouts/status', timeout=2) as response:
        state = json.load(response)
    if state.get('client', {}).get('running') or state.get('motion', {}).get('controller', {}).get('homing'):
        raise HandoffError('Client or homing is active')
    if state.get('motion', {}).get('controller', {}).get('holding'):
        raise HandoffError('old hold publisher must be stopped before driver reload')
    sample = state['motion']['controller']['driverHealth'][side]
    if sample.get('error'):
        raise HandoffError('old health subscriber reports an error')
    return sample['value']


def atomic_json(path, value):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def run_driver(monitor, script, argv):
    """Inject only the observed instance when the unmodified driver loads health."""
    original = importlib.util.module_from_spec
    used = []
    def module_from_spec(spec):
        module = original(spec)
        if spec.name == 'songling_piper_driver_runtime':
            execute = spec.loader.exec_module
            def exec_module(target):
                execute(target)
                def factory(can_port, freshness_sec=.5, **kwargs):
                    if used or can_port != monitor.can_port or kwargs.get('require_position_mode_reset') is not True or freshness_sec != monitor.freshness_sec:
                        raise HandoffError('driver monitor request differs from the continuity proof')
                    monitor.assert_continuity()
                    if not monitor._transferred or monitor.snapshot()['positionModeRecoveryRequired']:
                        raise HandoffError('mode handoff is unavailable')
                    used.append(True)
                    return monitor
                target.PiperFrameHealth = factory
                original_install = target.install_receive_monitor
                def install(piper, selected):
                    if selected is not monitor or monitor._sdk_installed:
                        raise HandoffError('unexpected SDK monitor installation')
                    monitor._sdk_installed = True
                    class SDKObserver:
                        def observe(self, message):
                            try:
                                monitor.observe_sdk(message)
                            except Exception as exc:
                                monitor.fail(str(exc))
                    return original_install(piper, SDKObserver())
                target.install_receive_monitor = install
            spec.loader.exec_module = exec_module
        return module
    importlib.util.module_from_spec = module_from_spec
    sys.argv = [str(script)] + argv
    try:
        runpy.run_path(str(script), run_name='__main__')
    finally:
        importlib.util.module_from_spec = original


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--interface', required=True, choices=['can_left', 'can_right'])
    parser.add_argument('--side', required=True, choices=['left', 'right'])
    parser.add_argument('--old-driver-pid', required=True, type=int)
    parser.add_argument('--driver-script', required=True, type=Path)
    parser.add_argument('--ready-file', required=True, type=Path)
    parser.add_argument('--go-file', required=True, type=Path)
    parser.add_argument('--web-url', default='http://127.0.0.1:5054')
    parser.add_argument('--wait-seconds', type=float, default=60.)
    parser.add_argument('driver_args', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.interface != 'can_' + args.side or not 0 < args.wait_seconds <= 60:
        parser.error('side/interface mismatch or wait must be in (0,60]')
    if args.go_file.exists() or args.ready_file.exists():
        parser.error('go/ready files must be unique, unused paths')
    if not driver_alive(args.old_driver_pid, args.driver_script):
        parser.error('expected original driver PID/script is not alive')
    monitor = ContinuousHandoffMonitor(args.interface)
    receiver = PassiveReceiver(monitor)
    nonce = secrets.token_hex(24)
    try:
        deadline = time.monotonic() + 5
        while True:
            try:
                monitor.assert_continuity()
                break
            except HandoffError:
                if monitor.failure or time.monotonic() >= deadline:
                    raise
                time.sleep(.02)
        # Allow the old 10 Hz health publisher to emit a sample after overlap began.
        time.sleep(.15)
        first = web_health(args.web_url, args.side)
        time.sleep(.15)
        second = web_health(args.web_url, args.side)
        witness = monitor.transfer(first, second)
        if not driver_alive(args.old_driver_pid, args.driver_script):
            raise HandoffError('old driver disappeared before overlap proof completed')
        evidence = {'ready': True, 'nonce': nonce, 'oldPid': args.old_driver_pid,
                    'interface': args.interface, 'startedAt': monitor.started_at,
                    'firstFeedbackAt': monitor.first_feedback_at, 'firstSource': first,
                    'secondSource': second, 'inheritedModeWitness': witness,
                    'commandsSent': False, 'readyAt': time.time()}
        atomic_json(args.ready_file, evidence)
        print(json.dumps({'ready': True, 'readyFile': str(args.ready_file), 'nonce': nonce}), flush=True)
        deadline = time.monotonic() + args.wait_seconds
        while not args.go_file.exists():
            monitor.assert_continuity()
            if time.monotonic() >= deadline:
                raise HandoffError('go deadline exceeded')
            time.sleep(.02)
        if time.monotonic() >= deadline:
            raise HandoffError('go deadline exceeded')
        go = json.loads(args.go_file.read_text())
        if go != {'nonce': nonce, 'action': 'start_driver', 'oldPid': args.old_driver_pid}:
            raise HandoffError('go file does not match one-time handoff')
        if driver_alive(args.old_driver_pid, args.driver_script):
            raise HandoffError('old driver is still alive; refusing second command subscriber')
        monitor.assert_continuity()
        atomic_json(args.ready_file.with_suffix('.started.json'), {'startedAt': time.time(), 'nonce': nonce, 'commandsSent': False})
        run_driver(monitor, args.driver_script, args.driver_args[1:] if args.driver_args[:1] == ['--'] else args.driver_args)
    finally:
        receiver.close()


if __name__ == '__main__':
    main()
