"""Passive Piper frame health; importing this module never loads ROS or CAN.

This observes the existing driver's receive callback. It never creates a CAN
interface, changes a target, enables a motor, or attempts firmware recovery.
The optional position-mode guard only records an observed reset prerequisite;
it does not verify the hardware's internal mode. Official Piper reset can remove
motor holding force and must never be inserted automatically into a home move.
"""

import copy
import math
import threading
import time


MOTOR_IDS = tuple(range(0x261, 0x267))
JOINT_IDS = (0x2A5, 0x2A6, 0x2A7)
MODE_CONTROL_IDS = (0x150, 0x151)
OBSERVED_IDS = MOTOR_IDS + (0x2A1,) + JOINT_IDS + (0x2A8,) + MODE_CONTROL_IDS
MOTOR_FAULTS = {
    0: "undervoltage", 1: "motor_overtemperature", 2: "overcurrent",
    3: "driver_overtemperature", 4: "collision", 5: "driver_error", 7: "stall",
}
GRIPPER_FAULTS = {
    0: "undervoltage", 1: "motor_overtemperature", 2: "overcurrent",
    3: "driver_overtemperature", 4: "sensor_error", 5: "driver_error",
}

# Measured closed-stop offset, as used by the reference Piper start-pose tool.
# Commands remain strictly in [0, .08]; this is not a device zero calibration.
GRIPPER_CLOSED_FEEDBACK_TOLERANCE_M = 0.001


def measured_gripper_metres(value):
    """Return a control/observation value while callers retain the raw sample."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("gripper feedback must be finite numeric metres")
    if not -GRIPPER_CLOSED_FEEDBACK_TOLERANCE_M <= value <= 0.08:
        raise ValueError(
            f"gripper feedback outside accepted range [-0.001, 0.08] metres; actual={value!r} metres "
            "(only the closed-stop 1 mm feedback offset is tolerated; command range remains [0, 0.08])")
    return max(0.0, float(value))


def feedback_unavailable_reason(health):
    """Distinguish stale data from a fresh out-of-range measurement."""
    reasons = []
    for key in ('armStatus', 'joints', 'gripper'):
        if not health.get(key, {}).get('fresh'):
            reasons.append(key + " feedback is missing or stale")
    grip = health.get('gripper', {})
    if grip.get('fresh'):
        try:
            measured_gripper_metres(grip.get('metres'))
        except ValueError as exc:
            reasons.append(str(exc))
    return '; '.join(reasons) or 'raw feedback is invalid or incomplete'


class PiperFrameHealth:
    def __init__(self, can_port, freshness_sec=0.5, clock=time.monotonic, wall=time.time,
                 require_position_mode_reset=False):
        self.can_port = can_port
        self.freshness_sec = float(freshness_sec)
        self._clock, self._wall = clock, wall
        self._lock = threading.Lock()
        self._frames = {}
        self._invalid_count = 0
        self._last_invalid = None
        self.require_position_mode_reset = bool(require_position_mode_reset)
        self._mode_recovery_required = self.require_position_mode_reset
        self._mode_recovery_reason = ("reset_not_observed_since_monitor_start"
                                      if self.require_position_mode_reset else "guard_disabled")
        self._last_mit_at = None
        self._last_mit_monotonic = None
        self._last_mode_reset_at = None
        self._last_mode_reset_monotonic = None
        self._last_mode_reset_can_timestamp = None
        self._last_mit_can_timestamp = None
        self._last_stream_frame_monotonic = None

    def _require_mode_recovery_locked(self, reason):
        if self.require_position_mode_reset:
            self._mode_recovery_required = True
            self._mode_recovery_reason = reason

    def _expire_mode_observation_locked(self, now):
        if (self._last_stream_frame_monotonic is not None
                and now - self._last_stream_frame_monotonic > self.freshness_sec):
            self._require_mode_recovery_locked("feedback_stream_interrupted")
            # A later feedback stream must not resurrect the old prerequisite.
            self._last_stream_frame_monotonic = None

    def mark_connection_lost(self):
        """Invalidate observations on a known disconnect; never send recovery."""
        with self._lock:
            self._frames.clear()
            self._last_stream_frame_monotonic = None
            self._require_mode_recovery_locked("connection_lost")

    def observe(self, message):
        """Observe full standard feedback/control frames without transmitting."""
        can_id = getattr(message, "arbitration_id", None)
        if can_id not in OBSERVED_IDS:
            return
        now, wall = self._clock(), self._wall()
        try:
            data = bytes(message.data)
            valid = (message.dlc == 8 and len(data) == 8
                     and not message.is_extended_id and not message.is_remote_frame
                     and not message.is_error_frame and not getattr(message, "is_fd", False))
        except (AttributeError, TypeError, ValueError):
            data, valid = b"", False
        with self._lock:
            self._expire_mode_observation_locked(now)
            if not valid:
                # Do not leave a previously healthy value authoritative after a
                # malformed update. This observer does not alter SDK parsing.
                self._frames.pop(can_id, None)
                self._invalid_count += 1
                self._last_invalid = {"canId": hex(can_id), "receivedAt": wall,
                                      "receivedMonotonic": now, "rawHex": data.hex()}
                if can_id in MODE_CONTROL_IDS:
                    self._require_mode_recovery_locked("malformed_mode_control_frame")
                return
            stamp = getattr(message, "timestamp", None)
            if isinstance(stamp, bool) or not isinstance(stamp, (float, int)) or not math.isfinite(stamp) or stamp <= 0:
                stamp = None
            fresh_source = stamp is not None and -0.1 <= wall - stamp <= self.freshness_sec
            # Command traffic alone cannot prove the arm feedback is connected.
            if fresh_source and can_id not in MODE_CONTROL_IDS:
                self._last_stream_frame_monotonic = now
            if can_id == 0x151 and data[3] == 0xAD:
                self._last_mit_at = wall
                self._last_mit_monotonic = now
                self._last_mit_can_timestamp = stamp
                self._require_mode_recovery_locked("mit_mode_command_observed")
            elif can_id == 0x2A1 and fresh_source and (data[0] == 0x02 or data[3] == 0x01):
                # Protocol fields: ctrl_mode=2 is teach mode; teach_status=1
                # means teaching started. Normal status cannot clear this.
                self._require_mode_recovery_locked("teach_mode_status_observed")
            elif can_id == 0x150 and data[0] == 0x02:
                # An old buffered/reset-shaped frame is not a new prerequisite.
                after_mit = (self._last_mit_can_timestamp is None
                             or (stamp is not None and stamp > self._last_mit_can_timestamp))
                if fresh_source and after_mit:
                    self._last_mode_reset_at = wall
                    self._last_mode_reset_monotonic = now
                    self._last_mode_reset_can_timestamp = stamp
                    self._last_stream_frame_monotonic = now
                    if self.require_position_mode_reset:
                        self._mode_recovery_required = False
                        self._mode_recovery_reason = "mode_reset_command_observed"
                else:
                    self._require_mode_recovery_locked("mode_reset_observation_not_fresh")
            self._frames[can_id] = {"data": data, "receivedMonotonic": now,
                                    "receivedAt": wall, "canTimestamp": stamp}

    def snapshot(self, driver_enable_flag=False):
        now, wall = self._clock(), self._wall()
        with self._lock:
            self._expire_mode_observation_locked(now)
            frames = copy.deepcopy(self._frames)
            invalid_count, last_invalid = self._invalid_count, copy.deepcopy(self._last_invalid)
            mode_observation = {
                "requirePositionModeReset": self.require_position_mode_reset,
                "positionModeRecoveryRequired": self._mode_recovery_required,
                "positionModeRecoveryReason": self._mode_recovery_reason,
                "lastMITAt": self._last_mit_at,
                "lastMITMonotonic": self._last_mit_monotonic,
                "lastModeResetAt": self._last_mode_reset_at,
                "lastModeResetMonotonic": self._last_mode_reset_monotonic,
                "lastModeResetCanTimestamp": self._last_mode_reset_can_timestamp,
                "positionModeRecoveryObservationOnly": True,
                "positionModeHardwareVerified": False,
            }

        def sample(can_id):
            frame = frames.get(can_id)
            base = {"canId": hex(can_id), "seen": frame is not None, "fresh": False,
                    "receivedMonotonic": None, "receivedAt": None,
                    "canTimestamp": None, "ageSec": None, "sourceAgeSec": None, "rawHex": None}
            if frame is None:
                return base
            age = max(0.0, now - frame["receivedMonotonic"])
            source_age = wall - frame["canTimestamp"] if frame["canTimestamp"] is not None else None
            base.update({key: frame[key] for key in ("receivedMonotonic", "receivedAt", "canTimestamp")})
            base.update(ageSec=age, sourceAgeSec=source_age, rawHex=frame["data"].hex(),
                        fresh=age <= self.freshness_sec and source_age is not None
                        and -0.1 <= source_age <= self.freshness_sec)
            return base

        motors = []
        motor_faults = []
        for index, can_id in enumerate(MOTOR_IDS, 1):
            motor = sample(can_id)
            data = frames[can_id]["data"] if can_id in frames else None
            status = data[5] if data is not None else None
            faults = [name for bit, name in MOTOR_FAULTS.items() if status is not None and status & (1 << bit)]
            motor.update(motorId=index, rawStatus=status,
                         enabled=bool(status & 0x40) if status is not None else None, faults=faults)
            motors.append(motor)
            motor_faults.extend("motor_{}:{}".format(index, name) for name in faults)

        arm_status = sample(0x2A1)
        arm = frames.get(0x2A1)
        if arm:
            data = arm["data"]
            arm_status.update(ctrlMode=data[0], armStatus=data[1], modeFeedback=data[2],
                              teachStatus=data[3], motionStatus=data[4], trajectoryNum=data[5],
                              errorCode=int.from_bytes(data[6:8], "big"))

        pairs = [sample(can_id) for can_id in JOINT_IDS]
        joint_raw = []
        for can_id in JOINT_IDS:
            data = frames[can_id]["data"] if can_id in frames else None
            joint_raw.extend([int.from_bytes(data[i:i + 4], "big", signed=True) if data else None for i in (0, 4)])
        joint_times = [pair["receivedMonotonic"] for pair in pairs if pair["seen"]]
        skew = max(joint_times) - min(joint_times) if len(joint_times) == 3 else None
        joints = {"pairs": pairs, "raw": joint_raw, "rawUnits": "0.001 degree",
                  "radians": [value * math.pi / 180000.0 if value is not None else None for value in joint_raw],
                  "fresh": all(pair["fresh"] for pair in pairs) and skew is not None and skew <= 0.05,
                  "cohortSkewSec": skew}

        gripper = sample(0x2A8)
        grip = frames.get(0x2A8)
        gripper.update(raw=None, metres=None, rawStatus=None, enabled=None, homed=None,
                       withinCommandRange=False, withinFeedbackRange=False,
                       controlMetres=None, zeroCorrectionMetres=None,
                       closedFeedbackToleranceMetres=GRIPPER_CLOSED_FEEDBACK_TOLERANCE_M, faults=[])
        if grip:
            data = grip["data"]
            raw = int.from_bytes(data[:4], "big", signed=True)
            status = data[6]
            gripper.update(raw=raw, metres=raw / 1e6, rawUnits="0.001 mm", rawStatus=status,
                           enabled=bool(status & 0x40), homed=bool(status & 0x80),
                           withinCommandRange=0 <= raw <= 80000,
                           faults=[name for bit, name in GRIPPER_FAULTS.items() if status & (1 << bit)])
            try:
                corrected = measured_gripper_metres(gripper['metres'])
                gripper.update(withinFeedbackRange=True, controlMetres=corrected,
                               zeroCorrectionMetres=corrected - gripper['metres'])
            except ValueError:
                pass

        motor_fresh = all(motor["fresh"] for motor in motors)
        enabled = motor_fresh and all(motor["enabled"] is True for motor in motors)
        faults = list(motor_faults) + ["gripper:" + item for item in gripper["faults"]]
        if arm_status.get("armStatus", 0) != 0:
            faults.append("arm_status:{}".format(arm_status["armStatus"]))
        if arm_status.get("errorCode", 0) != 0:
            faults.append("arm_error:{}".format(arm_status["errorCode"]))
        feedback_ready = (motor_fresh and arm_status["fresh"] and joints["fresh"]
                          and gripper["fresh"] and gripper["withinFeedbackRange"])
        return {"schemaVersion": 1, "canPort": self.can_port, "observedAt": wall,
                "freshnessSec": self.freshness_sec, "available": feedback_ready,
                "feedbackReady": feedback_ready, "driverEnableFlag": bool(driver_enable_flag),
                "allMotorFeedbackFresh": motor_fresh, "allMotorsEnabled": enabled,
                "motors": motors, "motorFaults": motor_faults, "faults": faults,
                "armStatus": arm_status, "joints": joints, "gripper": gripper,
                "invalidFrameCount": invalid_count, "lastInvalidFrame": last_invalid,
                "enableVerifiedSupported": False, **mode_observation}

    def enable_verified(self, driver_enable_flag=False):
        """No actuator calls: acknowledge already enabled, otherwise reject."""
        health = self.snapshot(driver_enable_flag)
        if health["positionModeRecoveryRequired"]:
            return {"success": False, "code": "position_mode_recovery_required", "commandsSent": False,
                    "message": "No valid mode-reset prerequisite has been observed since startup, "
                               "MIT mode, or loss of observation. Hardware mode is not verified. "
                               "Piper reset can remove holding force and is never sent automatically.",
                    "health": health}
        verified = health["feedbackReady"] and health["allMotorsEnabled"] and not health["faults"]
        if verified:
            return {"success": True, "code": "already_enabled", "commandsSent": False,
                    "message": "Fresh feedback already confirms six enabled motors; no command was sent.",
                    "health": health}
        return {"success": False, "code": "enable_sequence_unverified", "commandsSent": False,
                "message": "Disabled, stale or faulty feedback. Safe target-seeding and enable sequencing "
                           "have not been verified for this firmware; no command was sent.", "health": health}


def install_receive_monitor(piper, monitor):
    """Wrap the existing SDK receive callback without opening a second socket."""
    can_port = piper.GetCanBus()
    original = getattr(can_port, "callback_function", None)
    if not callable(original):
        raise RuntimeError("Piper receive callback is unavailable; per-motor health cannot be established")

    def receive(message):
        monitor.observe(message)
        return original(message)

    can_port.callback_function = receive
