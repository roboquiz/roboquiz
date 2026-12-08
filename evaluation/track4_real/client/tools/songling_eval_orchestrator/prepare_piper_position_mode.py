#!/usr/bin/env python3
"""Explicit, supervised recovery from legacy Piper MIT mode. Never auto-homes.

Default: read-only diagnosis. Writing requires --execute and BOTH physical
confirmation flags. Reset removes motor torque: the operator must support BOTH
arms throughout recovery. This utility does not set a joint, EEF or gripper
target, calibrate zero, clear the evaluator's stop latch, or claim home success.
The explicit --allow-initial-target-limit-fault option only admits an otherwise
healthy arm's initial status=4/error=0 before its reset. Every check after that
arm's reset still requires fault-free feedback; driver/client gates are unchanged.

Vendor references:
https://github.com/agilexrobotics/piper_sdk/blob/master/piper_sdk/demo/V2/piper_ctrl_reset.py
https://github.com/agilexrobotics/piper_sdk/issues/83

Importing this module never imports ROS/CAN/SDK or connects to hardware.
"""
import argparse
import datetime
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from urllib.request import urlopen

if __package__:
    from .piper_driver_runtime import measured_gripper_metres
else:
    from piper_driver_runtime import measured_gripper_metres


ARMS = ("left", "right")
RESET = (0x150, bytes.fromhex("0200000000000000"))
ENABLE = (0x471, bytes.fromhex("0702000000000000"))


class RecoveryError(RuntimeError):
    pass


class Journal:
    def __init__(self, path):
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open("x", encoding="utf-8")
        self.lock = threading.Lock()

    def __call__(self, event, **details):
        record = dict(event=event, wallTime=time.time(), monotonic=time.monotonic(), **details)
        with self.lock:
            self.file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            self.file.flush()
            os.fsync(self.file.fileno())

    def close(self):
        self.file.close()


def assert_idle(status):
    """Require explicit physical inactivity; retained records are not motion.

    A stopped/finalized record may remain selected for scoring and audit. It
    must explicitly confirm that recording stopped; this check never clears,
    archives or edits that record. Missing/older status never grants access.
    """
    motion = status.get("motion") or {}
    controller = motion.get("controller") or {}
    current = status.get("current", "missing")
    inactive_record = (
        current is None
        or (isinstance(current, dict)
            and current.get("status") in ("client_failed", "stopped", "scored", "finalized")
            and current.get("recordingStarted") is False)
    )
    if (not inactive_record
            or (status.get("client") or {}).get("running") is not False
            or motion.get("emergencyStopLatched") is not True
            or motion.get("stopInProgress") is not False
            or controller.get("homing") is not False
            or controller.get("holding") is not False
            or motion.get("state") not in ("idle", "emergency_stopped", "home_failed")):
        raise RecoveryError("Evaluator must have no active rollout/recording/client/home/hold and its software stop latch must remain set")
    if motion.get("inhibited") is True:
        raise RecoveryError("Persistent motion inhibit is present; recovery cannot bypass it")


def _initial_target_limit_fault(health):
    """Recognize the narrow, fully observed pre-reset soft-fault exception."""
    arm = health.get("armStatus") or {}
    motors = health.get("motors") or []
    grip = health.get("gripper") or {}
    return (
        health.get("faults") == ["arm_status:4"]
        and type(arm.get("armStatus")) is int and arm["armStatus"] == 4
        and type(arm.get("errorCode")) is int and arm["errorCode"] == 0
        and health.get("motorFaults") == []
        and health.get("allMotorFeedbackFresh") is True
        and health.get("allMotorsEnabled") is True
        and len(motors) == 6
        and all(isinstance(motor, dict) and motor.get("faults") == []
                and motor.get("enabled") is True
                and type(motor.get("rawStatus")) is int and motor["rawStatus"] == 0x40
                for motor in motors)
        and grip.get("faults") == [] and grip.get("enabled") is True
        and grip.get("withinCommandRange") is True
        and type(grip.get("rawStatus")) is int and grip["rawStatus"] in (0x40, 0xC0)
    )


def driver_health(status, arm, port, now_wall, after=None, require_reset=False,
                  allow_initial_target_limit_fault=False):
    """Validate raw per-ID freshness, including kernel time after our request."""
    entry = status["motion"]["controller"].get("driverHealth", {}).get(arm, {})
    health = entry.get("value") or {}
    if health.get("schemaVersion") != 1 or health.get("canPort") != port:
        raise RecoveryError(arm + ": missing or mismatched driver health")
    observed = health.get("observedAt")
    if not isinstance(observed, (int, float)) or not 0 <= now_wall - observed <= .5:
        raise RecoveryError(arm + ": stale driver health publication")
    if health.get("enableRequestPending") is not False:
        raise RecoveryError(arm + ": legacy auto-enable is pending or state is unknown")
    initial_soft_fault = (allow_initial_target_limit_fault and after is None and not require_reset
                          and _initial_target_limit_fault(health))
    if health.get("feedbackReady") is not True or (health.get("faults") != [] and not initial_soft_fault):
        raise RecoveryError(arm + ": feedback is invalid, stale or faulted")
    motors = health.get("motors", [])
    pairs = health.get("joints", {}).get("pairs", [])
    if len(motors) != 6 or {m.get("motorId") for m in motors} != set(range(1, 7)) or len(pairs) != 3:
        raise RecoveryError(arm + ": incomplete per-motor or per-joint feedback")
    for sample in motors + pairs + [health.get("armStatus", {}), health.get("gripper", {})]:
        stamp = sample.get("canTimestamp")
        if (sample.get("fresh") is not True or not isinstance(stamp, (int, float))
                or not 0 <= now_wall - stamp <= .5 or (after is not None and stamp <= after)):
            raise RecoveryError(arm + ": feedback predates request or is stale")
    joints = health["joints"].get("radians", [])
    if len(joints) != 6 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in joints):
        raise RecoveryError(arm + ": invalid joint feedback")
    grip = health["gripper"].get("metres")
    try:
        # Validate the same small measured closed-stop offset as the driver.
        # Keep the original health/raw measurement for recovery evidence and
        # stability checks; this utility does not issue a gripper target.
        measured_gripper_metres(grip)
    except ValueError as exc:
        raise RecoveryError(arm + ": invalid gripper feedback: " + str(exc)) from exc
    if require_reset:
        reset_at = health.get("lastModeResetAt")
        if (health.get("positionModeRecoveryRequired") is not False
                or not isinstance(reset_at, (int, float)) or reset_at < after):
            raise RecoveryError(arm + ": driver has not observed this reset clearing old mode state")
    return health


def assert_recovery_capable(health):
    if (health.get("requirePositionModeReset") is not True
            or not isinstance(health.get("positionModeRecoveryRequired"), bool)
            or "lastModeResetAt" not in health or "lastModeResetMonotonic" not in health):
        raise RecoveryError("Driver lacks explicit mode-reset observation capability; upgrade it before any reset")


class Recovery:
    """Hardware-independent state machine; dependencies are injected for tests."""
    def __init__(self, status, traffic, actuator_factory, acknowledge, journal,
                 ports=None, clock=time.monotonic, wall=time.time, sleep=time.sleep,
                 timeout=8., stable_sec=.5):
        self.status, self.traffic = status, traffic
        self.actuator_factory, self.acknowledge, self.log = actuator_factory, acknowledge, journal
        self.ports = ports or {arm: "can_" + arm for arm in ARMS}
        self.clock, self.wall, self.sleep = clock, wall, sleep
        self.timeout, self.stable_sec = timeout, stable_sec

    def guard(self):
        self.traffic.check()
        status = self.status()
        assert_idle(status)
        self.traffic.check()
        return status

    def wait_state(self, arm, enabled, requested_at, reset_at):
        deadline, anchor, stable_since, last_error = self.clock() + self.timeout, None, None, "no sample"
        while self.clock() < deadline:
            status = self.guard()  # Busy evaluator or foreign commands abort immediately.
            try:
                health = driver_health(status, arm, self.ports[arm], self.wall(),
                                       after=requested_at, require_reset=False)
                if (health.get("positionModeRecoveryRequired") is not False
                        or not isinstance(health.get("lastModeResetAt"), (int, float))
                        or health["lastModeResetAt"] < reset_at):
                    raise RecoveryError(arm + ": reset acknowledgement missing")
                if any(m.get("enabled") is not enabled for m in health["motors"]):
                    raise RecoveryError(arm + ": waiting for all six motors " + ("enabled" if enabled else "disabled"))
                values = health["joints"]["radians"] + [health["gripper"]["metres"]]
                if anchor is None or any(abs(a-b) > limit for a, b, limit in zip(values, anchor, [.003]*6 + [.001])):
                    anchor, stable_since = values, self.clock()
                if self.clock() - stable_since >= self.stable_sec:
                    self.log("feedback_confirmed", arm=arm, enabled=enabled, health=health)
                    return health
            except RecoveryError as exc:
                anchor, stable_since, last_error = None, None, str(exc)
            self.sleep(.05)
        raise RecoveryError(arm + ": timed out waiting for stable fresh feedback: " + last_error)

    def run(self, execute=False, confirm_arms_supported=False, confirm_master_disconnected=False,
            allow_initial_target_limit_fault=False):
        if execute and not (confirm_arms_supported and confirm_master_disconnected):
            raise RecoveryError("Execution requires BOTH --confirm-arms-supported and --confirm-master-disconnected")
        self.log("begin", execute=execute, armsSupported=confirm_arms_supported,
                 masterDisconnected=confirm_master_disconnected, ports=self.ports,
                 allowInitialTargetLimitFault=allow_initial_target_limit_fault)
        status = self.guard()
        capabilities = {}
        initial_soft_fault_arms = set()
        for arm in ARMS:
            health = driver_health(status, arm, self.ports[arm], self.wall(),
                                   allow_initial_target_limit_fault=allow_initial_target_limit_fault)
            if health.get("faults") == ["arm_status:4"]:
                initial_soft_fault_arms.add(arm)
                self.log("initial_target_limit_fault_accepted", arm=arm, health=health,
                         scope="Only before this arm's first reset; all subsequent checks remain fault-free")
            try:
                assert_recovery_capable(health)
                capabilities[arm] = True
            except RecoveryError:
                capabilities[arm] = False
                if execute:
                    raise
        self.traffic.wait_quiet(.5)
        status = self.guard()
        self.log("preflight", status=status)
        if not execute:
            return {"success": True, "diagnosticOnly": True, "commandsSent": 0,
                    "driverRecoveryCapability": capabilities,
                    "initialTargetLimitFaultArms": sorted(initial_soft_fault_arms),
                    "recoveryReady": all(capabilities.values()),
                    "message": "Read-only checks passed; no reset/enable/target was sent"}
        actuators, reset_times, commands = {}, {}, 0
        try:
            # Factories must not send CAN frames. The concrete adapter enforces
            # a two-frame allowlist and disables SDK startup queries/threads.
            enabled_arms = set()
            for arm in ARMS:
                actuators[arm] = self.actuator_factory(arm, self.ports[arm])
            for arm in ARMS:
                status = self.guard()
                for other in ARMS:
                    assert_recovery_capable(driver_health(
                        status, other, self.ports[other], self.wall(),
                        allow_initial_target_limit_fault=(other in initial_soft_fault_arms
                                                          and other not in reset_times)))
                reset_times[arm] = self.wall()
                self.log("action_requested", arm=arm, action="reset", canId="0x150", rawHex=RESET[1].hex())
                actuators[arm].reset()
                commands += 1
                self.wait_state(arm, False, reset_times[arm], reset_times[arm])
            for arm in ARMS:
                # Both arms must remain disabled and healthy before the first
                # enable; the earlier arm must remain healthy before the next.
                status = self.guard()
                for other in ARMS:
                    health = driver_health(status, other, self.ports[other], self.wall(),
                                           after=reset_times[other], require_reset=True)
                    if any(m.get("enabled") is not (other in enabled_arms) for m in health["motors"]):
                        raise RecoveryError(other + ": motor enable state changed unexpectedly")
                requested_at = self.wall()
                self.log("action_requested", arm=arm, action="enable_all", canId="0x471", rawHex=ENABLE[1].hex())
                actuators[arm].enable()
                commands += 1
                self.wait_state(arm, True, requested_at, reset_times[arm])
                enabled_arms.add(arm)
            # A fresh stable confirmation for BOTH arms precedes software ACK.
            for arm in ARMS:
                self.wait_state(arm, True, reset_times[arm], reset_times[arm])
                self.guard()
                response = self.acknowledge(self.ports[arm])
                self.log("driver_ack", arm=arm, response=response)
                if (response.get("success") is not True or response.get("code") != "already_enabled"
                        or response.get("commandsSent") is not False):
                    raise RecoveryError(arm + ": driver refused command-free enable ACK")
            deadline = self.clock() + 2.
            while True:
                status = self.guard()
                gates = []
                for arm in ARMS:
                    health = driver_health(status, arm, self.ports[arm], self.wall(),
                                           after=reset_times[arm], require_reset=True)
                    if health.get("allMotorsEnabled") is not True:
                        raise RecoveryError(arm + ": enable state changed after ACK")
                    gates.append(health.get("driverEnableFlag") is True)
                if all(gates):
                    break
                if self.clock() >= deadline:
                    raise RecoveryError("Driver command gates did not acknowledge enabled feedback")
                self.sleep(.05)
            result = {"success": True, "diagnosticOnly": False, "commandsSent": commands,
                      "initialTargetLimitFaultArms": sorted(initial_soft_fault_arms),
                      "homePerformed": False, "softwareStopLatchPreserved": True,
                      "message": "Reset and enabled feedback confirmed; evaluator remains stopped; no target was sent"}
            self.log("complete", result=result, status=status)
            return result
        except BaseException as exc:
            self.log("failed", error=str(exc), commandsSent=commands,
                     recovery="No automatic rollback/disable/re-enable/target is attempted; keep arms supported")
            raise
        finally:
            for actuator in actuators.values():
                actuator.close()


class PassiveTraffic:
    """Receive-only observer; any unplanned control frame permanently aborts."""
    def __init__(self, ports, journal):
        import can
        self.log, self.lock = journal, threading.Lock()
        self.error, self.expected, self.buses, self.threads = None, {}, {}, []
        self.stop = threading.Event()
        try:
            for port in ports:
                self.buses[port] = can.interface.Bus(channel=port, bustype="socketcan", receive_own_messages=False)
                thread = threading.Thread(target=self._read, args=(port,), daemon=True)
                thread.start()
                self.threads.append(thread)
        except BaseException:
            self.close()
            raise

    @staticmethod
    def is_control(can_id):
        return 0x150 <= can_id <= 0x1FF or 0x470 <= can_id <= 0x4AF

    def _read(self, port):
        try:
            while not self.stop.is_set():
                msg = self.buses[port].recv(timeout=.05)
                if msg is not None:
                    self.observe(port, msg)
        except Exception as exc:
            with self.lock:
                self.error = "Passive CAN observer failed: " + str(exc)

    def observe(self, port, msg):
        if msg.is_error_frame:
            with self.lock:
                self.error = port + ": CAN error frame received"
            return
        # V2 ArmMsgFeedbackRespSetInstruction: byte 0 is the low byte of
        # the acknowledged setting ID. 0x71 acknowledges EnableArm(0x471);
        # byte 1 == 0 means no zero-calibration was performed, NOT enable
        # failure. Only accept this exact remote ACK. Local 0x476 traffic,
        # malformed frames and unrelated responses remain fail-closed.
        if (msg.arbitration_id == 0x476 and getattr(msg, "is_rx", False) is True
                and msg.dlc == 8 and len(msg.data) == 8
                and not msg.is_extended_id and not msg.is_remote_frame
                and not getattr(msg, "is_fd", False)
                and bytes(msg.data) == bytes.fromhex("7100000000000000")):
            self.log("can_response_observed", port=port, canId="0x476",
                     rawHex=bytes(msg.data).hex(), responseTo="0x471", isRx=True)
            return
        if not self.is_control(msg.arbitration_id):
            return
        key = (port, msg.arbitration_id, bytes(msg.data))
        with self.lock:
            expected = self.expected.get(key)
            valid = (expected is not None and 0 <= time.monotonic() - expected <= .5
                     and msg.dlc == 8 and len(msg.data) == 8
                     and not msg.is_extended_id and not msg.is_remote_frame
                     and getattr(msg, "is_rx", True) is False)
            if valid:
                del self.expected[key]
            else:
                self.error = "Unexpected control frame on {}: {:03X}#{}".format(port, msg.arbitration_id, bytes(msg.data).hex())
        self.log("can_control_observed", port=port, canId=hex(msg.arbitration_id),
                 rawHex=bytes(msg.data).hex(), expected=valid, isRx=getattr(msg, "is_rx", None))

    def expect(self, port, frame):
        self.check()
        with self.lock:
            if self.expected:
                raise RecoveryError("Previous allowed CAN frame has not been observed")
            self.expected[(port,) + frame] = time.monotonic()

    def check(self):
        with self.lock:
            if self.error:
                raise RecoveryError(self.error)
            if any(time.monotonic() - stamp > .5 for stamp in self.expected.values()):
                raise RecoveryError("Allowed CAN transmit was not observed; no further actions")

    def wait_quiet(self, seconds):
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            self.check()
            time.sleep(.02)
        self.check()

    def close(self):
        self.stop.set()
        for thread in self.threads:
            thread.join(.2)
        for bus in self.buses.values():
            bus.shutdown()


class SDKActuator:
    def __init__(self, arm, port, traffic, journal):
        from piper_sdk import C_PiperInterface
        self.arm, self.port, self.traffic, self.log = arm, port, traffic, journal
        self.authorized = None
        self.sdk = C_PiperInterface(can_name=port)
        self.sdk.ConnectPort(piper_init=False, start_thread=False)
        transport = self.sdk.GetCanBus()
        original_send = transport.SendCanMessage
        original_bus_send = transport.bus.send
        # Bound the actual SocketCAN write; old SDK otherwise passes no timeout.
        transport.bus.send = lambda message, timeout=None: original_bus_send(message, timeout=.2)

        def send(can_id, data, dlc=8, is_extended_id=False):
            frame = (can_id, bytes(data))
            if frame != self.authorized or frame not in (RESET, ENABLE) or dlc != 8 or is_extended_id:
                raise RecoveryError("SDK attempted an unauthorized frame")
            self.authorized = None  # Exactly one frame per explicit method call.
            self.traffic.expect(port, frame)
            self.log("can_send_requested", arm=arm, port=port, canId=hex(can_id), rawHex=bytes(data).hex())
            # Two positional arguments work across both legacy transports.
            result = original_send(can_id, data)
            self.log("can_send_result", arm=arm, result=str(result))
            if result != transport.CAN_STATUS.SEND_MESSAGE_SUCCESS:
                raise RecoveryError("SDK CAN transmit failed: " + str(result))
            return result

        transport.SendCanMessage = send

    def reset(self):
        self.authorized = RESET
        self.sdk.ResetPiper()
        if self.authorized is not None:
            raise RecoveryError("SDK reset did not send the expected frame")

    def enable(self):
        self.authorized = ENABLE
        self.sdk.EnableArm(7, 0x02)
        if self.authorized is not None:
            raise RecoveryError("SDK enable did not send the expected frame")

    def close(self):
        self.sdk.DisconnectPort()


def read_status(base_url):
    with urlopen(base_url.rstrip("/") + "/api/rollouts/status", timeout=2.) as response:
        return json.load(response)


def acknowledge_driver(port):
    # Separate process bounds an otherwise unbounded rospy ServiceProxy call.
    code = """import json, sys, rospy
from std_srvs.srv import Trigger
rospy.init_node('piper_recovery_ack', anonymous=True, disable_signals=True)
name = '/' + sys.argv[1] + '/enable_verified'
rospy.wait_for_service(name, timeout=2.)
response = rospy.ServiceProxy(name, Trigger)()
value = json.loads(response.message)
if response.success is not True: value['success'] = False
print(json.dumps(value))
"""
    result = subprocess.run([sys.executable, "-c", code, port], capture_output=True,
                            text=True, timeout=4., check=True)
    return json.loads(result.stdout.strip().splitlines()[-1])


def parser():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--execute", action="store_true", help="send reset and enable only after explicit physical confirmations")
    args.add_argument("--confirm-arms-supported", action="store_true")
    args.add_argument("--confirm-master-disconnected", action="store_true")
    args.add_argument("--allow-initial-target-limit-fault", action="store_true",
                      help="allow only initial arm status 4/error 0 with enabled, fault-free motors/gripper before reset; reset may remove holding force")
    args.add_argument("--web-url", default="http://127.0.0.1:5054")
    args.add_argument("--left-can", default="can_left")
    args.add_argument("--right-can", default="can_right")
    args.add_argument("--log", default=None)
    return args


def main(argv=None):
    args = parser().parse_args(argv)
    if args.execute and not (args.confirm_arms_supported and args.confirm_master_disconnected):
        parser().error("--execute requires both physical confirmation flags")
    if args.left_can == args.right_can:
        parser().error("left and right CAN interfaces must differ")
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    journal = Journal(args.log or Path.home() / ".cache/songling_eval_orchestrator/driver_logging_20261112" / ("position_mode_recovery_" + timestamp + ".jsonl"))
    traffic = None
    try:
        ports = dict(left=args.left_can, right=args.right_can)
        traffic = PassiveTraffic(ports.values(), journal)
        recovery = Recovery(lambda: read_status(args.web_url), traffic,
                            lambda arm, port: SDKActuator(arm, port, traffic, journal),
                            acknowledge_driver, journal, ports=ports)
        result = recovery.run(args.execute, args.confirm_arms_supported, args.confirm_master_disconnected,
                              allow_initial_target_limit_fault=args.allow_initial_target_limit_fault)
        print(json.dumps(dict(result, log=str(journal.path)), ensure_ascii=False))
        return 0
    except Exception as exc:
        journal("aborted", error=str(exc))
        print(json.dumps({"success": False, "error": str(exc), "log": str(journal.path)}, ensure_ascii=False))
        return 1
    finally:
        if traffic:
            traffic.close()
        journal.close()


if __name__ == "__main__":
    raise SystemExit(main())
