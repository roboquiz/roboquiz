"""Bounded ROS joint homing and software hold for the two Piper arms.

This module never sends base, enable/disable, CAN reset, or firmware emergency
stop commands. Software hold repeats a fixed, validated target;
it is not a safety-rated emergency stop. The caller must stop the policy client
before calling hold or home so there is only one command source.
"""

from __future__ import annotations

import copy
import json
import math
import threading
import time
from collections import deque
from datetime import datetime
from typing import Any, Dict, Optional

from tools.songling_eval_orchestrator.piper_driver_runtime import (
    measured_gripper_metres, feedback_unavailable_reason,
)


DEFAULT_ARM_MOTION = {
    "enabled": False,
    "beforeRollout": True,
    "afterRollout": True,
    "homePose": None,
    "publishHz": 20.0,
    "maxJointSpeedRadSec": 0.15,
    "maxGripperSpeedMsec": 0.01,
    "timeoutSec": 30.0,
    "freshnessSec": 0.5,
    "jointToleranceRad": 0.02,
    "gripperToleranceM": 0.002,
    "maxJointTrackingErrorRad": 0.05,
    "maxGripperTrackingErrorM": 0.005,
    "requireDriverHealth": False,
}

# Installed Piper SDK defaults, identical to the policy joint14 contract.
# Kept as plain tuples so the ROS homing helper does not load model libraries.
_HOME_JOINT_LOWER = (-2.6179, 0.0, -2.967, -1.745, -1.22, -2.09439)
_HOME_JOINT_UPPER = (2.6179, 3.14, 0.0, 1.745, 1.22, 2.09439)


def _home_anchor(positions, tracking_limit):
    anchor = list(positions)
    for index, (lower, upper) in enumerate(zip(_HOME_JOINT_LOWER, _HOME_JOINT_UPPER)):
        anchor[index] = min(upper, max(lower, positions[index]))
        if abs(anchor[index] - positions[index]) > tracking_limit:
            raise ValueError(f"home joint {index + 1} feedback exceeds physical bounds by more than the tracking tolerance")
    return anchor


class PartialArmPublicationError(RuntimeError):
    def __init__(self, message, published):
        super().__init__(message)
        self.published = copy.deepcopy(published)


def _vector(value: Any, label: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 7:
        raise ValueError(f"{label} must contain six joint radians and one gripper metre value")
    if any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in value):
        raise ValueError(f"{label} must contain numeric values")
    result = [float(item) for item in value]
    if not all(math.isfinite(item) for item in result):
        raise ValueError(f"{label} contains non-finite values")
    if not 0.0 <= result[6] <= 0.08:
        raise ValueError(f"{label} gripper must be between 0 and 0.08 metres; actual={result[6]!r} metres")
    return result


def _feedback_vector(value: Any, label: str) -> list[float]:
    """Sanitize only a measured closed-gripper offset; commands use _vector."""
    if not isinstance(value, (list, tuple)) or len(value) != 7:
        return _vector(value, label)
    corrected = list(value)
    try:
        corrected[6] = measured_gripper_metres(value[6])
    except ValueError as exc:
        raise ValueError(f'{label}: {exc}') from exc
    return _vector(corrected, label)


def validate_settings(settings: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if settings is not None and not isinstance(settings, dict):
        raise ValueError("armMotion must be an object")
    result = {**copy.deepcopy(DEFAULT_ARM_MOTION), **copy.deepcopy(settings or {})}
    for key in ("enabled", "beforeRollout", "afterRollout", "requireDriverHealth"):
        if not isinstance(result[key], bool):
            raise ValueError(f"armMotion.{key} must be boolean")
    bounds = {
        "publishHz": (5.0, 50.0),
        "maxJointSpeedRadSec": (0.01, 0.3),
        "maxGripperSpeedMsec": (0.001, 0.02),
        "timeoutSec": (1.0, 120.0),
        "freshnessSec": (0.1, 2.0),
        "jointToleranceRad": (0.001, 0.1),
        "gripperToleranceM": (0.0001, 0.01),
        "maxJointTrackingErrorRad": (0.01, 0.1),
        "maxGripperTrackingErrorM": (0.001, 0.01),
    }
    for key, (low, high) in bounds.items():
        value = result[key]
        if isinstance(value, bool):
            raise ValueError(f"armMotion.{key} must be numeric")
        try:
            value = float(value)
        except (ValueError, TypeError):
            raise ValueError(f"armMotion.{key} must be numeric")
        if not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"armMotion.{key} must be between {low} and {high}")
        result[key] = value
    pose = result.get("homePose")
    if pose is not None:
        if not isinstance(pose, dict):
            raise ValueError("armMotion.homePose must be an object")
        pose["left"] = _vector(pose.get("left"), "homePose.left")
        pose["right"] = _vector(pose.get("right"), "homePose.right")
    poses = result.get('homePoseByTask', {})
    if not isinstance(poses, dict):
        raise ValueError('armMotion.homePoseByTask must be an object')
    for task_id, task_pose in poses.items():
        if task_id not in ('T1', 'T2', 'T3') or not isinstance(task_pose, dict):
            raise ValueError('homePoseByTask requires T1/T2/T3 pose objects')
        if task_pose.get('taskId') != task_id:
            raise ValueError(f'homePoseByTask.{task_id}.taskId must match its task')
        for side in ('left', 'right'):
            task_pose[side] = _vector(task_pose.get(side), f'homePoseByTask.{task_id}.{side}')
    result['homePoseByTask'] = poses
    return result


class PiperArmController:
    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.config = copy.deepcopy(config or {})
        self._state_lock = threading.Lock()
        self._publish_lock = threading.Lock()
        self._home_lock = threading.Lock()
        self._initialize_lock = threading.Lock()
        self._samples: Dict[str, Dict[str, Any]] = {}
        self._feedback_history = {side: deque(maxlen=64) for side in ("left", "right")}
        self._driver_health = {}
        self._publishers: Dict[str, Any] = {}
        self._enable_publisher = None
        self._subscribers = []
        self._rospy = None
        self._JointState = None
        self._active_cancel: Optional[threading.Event] = None
        self._active_hold_cancel: Optional[threading.Event] = None
        self._clock = time.monotonic
        self._sleep = time.sleep
        self._last_result: Optional[Dict[str, Any]] = None
        self._last_command: Optional[Dict[str, list[float]]] = None
        self._keepalive_cancel: Optional[threading.Event] = None
        self._keepalive_thread: Optional[threading.Thread] = None
        self._holding_target = None
        self._holding_error = None
        self.motion_inhibit_check = None

    def _settings(self) -> Dict[str, Any]:
        return validate_settings(self.config.get("armMotion"))

    def _ensure_ros(self) -> None:
        if self._rospy is not None:
            return
        with self._initialize_lock:
            if self._rospy is not None:
                return
            import rospy
            from sensor_msgs.msg import JointState
            from std_msgs.msg import String, Bool

            if not rospy.core.is_initialized():
                raise RuntimeError("ROS is not initialized; wait for the evaluator ROS connection")
            topics = self.config.get("robotTopics", {})
            for side in ("left", "right"):
                def receive_health(message, arm=side):
                    try:
                        payload = json.loads(message.data)
                        if not isinstance(payload, dict):
                            raise ValueError("driver health must be an object")
                        sample = {"value": payload, "received": self._clock()}
                    except (ValueError, TypeError) as exc:
                        sample = {"error": str(exc), "received": self._clock()}
                    with self._state_lock:
                        self._driver_health[arm] = sample

                can_port = self.config.get("armCanInterfaces", {}).get(side, f"can_{side}")
                self._subscribers.append(rospy.Subscriber(
                    f"/{can_port}/health_status", String, receive_health, queue_size=1,
                ))
                def receive(message, arm=side):
                    raw = None
                    try:
                        raw = list(message.position[:7])
                        values = _feedback_vector(raw, f"{arm} joint feedback")
                        sample = {"positions": values, "received": self._clock(), "rawPositions": raw,
                                  "gripperZeroCorrectionMetres": values[6] - raw[6]}
                    except (ValueError, TypeError, AttributeError) as exc:
                        sample = {"error": str(exc), "received": self._clock(), "rawPositions": raw}
                    with self._state_lock:
                        self._samples[arm] = sample
                        self._feedback_history[arm].append(copy.deepcopy(sample))

                self._subscribers.append(rospy.Subscriber(
                    topics.get(f"{side}Joint", f"/puppet/joint_{side}"),
                    JointState, receive, queue_size=1,
                ))
                # Advertising a publisher sends no actuator command. Prepare
                # connections while the page is idle to avoid stop-time setup.
                self._publishers[side] = rospy.Publisher(
                    f"/master/joint_{side}", JointState, queue_size=1, tcp_nodelay=True,
                )
            # Some Piper deployments set auto_enable=false and require a
            # latched enable flag before accepting /master/joint_* commands.
            # Publishing this only when a real motion is about to start keeps
            # the idle page inert while making the command owner explicit.
            self._enable_publisher = rospy.Publisher(
                "/enable_flag", Bool, queue_size=1, latch=True,
            )
            self._JointState = JointState
            self._rospy = rospy

    def _snapshot(self, freshness: float) -> Dict[str, Any]:
        with self._state_lock:
            samples = copy.deepcopy(self._samples)
        now = self._clock()
        for side in ("left", "right"):
            sample = samples.get(side)
            if not sample or now - sample["received"] > freshness:
                raise RuntimeError(f"{side} arm joint feedback is missing or stale")
            if sample.get("error"):
                raise RuntimeError(sample["error"])
        return samples

    def _assert_driver_ready(self, settings=None) -> None:
        settings = self._settings() if settings is None else settings
        if not settings.get("requireDriverHealth"):
            return
        with self._state_lock:
            health = copy.deepcopy(self._driver_health)
        for side in ("left", "right"):
            sample = health.get(side)
            if not sample or self._clock() - sample["received"] > settings["freshnessSec"]:
                raise RuntimeError(f"{side} Piper driver health is missing or stale; motor enable is unverified")
            if sample.get("error"):
                raise RuntimeError(f"{side} Piper driver health is invalid: {sample['error']}")
            value = sample.get("value", {})
            if value.get("schemaVersion") != 1 or value.get("allMotorFeedbackFresh") is not True:
                raise RuntimeError(f"{side} Piper motor feedback is missing or stale; motor enable is unverified")
            if value.get("motorFaults"):
                raise RuntimeError(f"{side} Piper motor fault: {value['motorFaults']}")
            if value.get("positionModeRecoveryRequired") is True:
                raise RuntimeError(
                    f"{side} Piper 位置控制初始化未完成：旧固件从 MIT/示教切回 joint 或 EEF "
                    "位置控制前，需要在双臂稳妥支撑、主臂联动断开后执行专门的模式恢复；"
                    "归位不会自动执行会失力的硬件复位")
            if value.get("allMotorsEnabled") is not True:
                raise RuntimeError(f"{side} Piper motors are not enabled; initialization must confirm physical motor enable before homing")
            if value.get("faults"):
                raise RuntimeError(f"{side} Piper feedback fault: {value['faults']}")
            if value.get("feedbackReady") is not True:
                raise RuntimeError(f"{side} Piper {feedback_unavailable_reason(value)}")
            # When auto_enable is disabled, the controller's enable publisher
            # is the command gate owner.  _publish() sends the latched true
            # flag before rechecking health, so do not reject that first
            # transition here.  A missing publisher still remains an error.
            if value.get("driverEnableFlag") is not True and self._enable_publisher is None:
                raise RuntimeError(f"{side} Piper driver command gate is disabled")

    def _wait_ready(self, freshness: float, cancel: Optional[threading.Event] = None) -> None:
        self._ensure_ros()
        deadline = self._clock() + 2.0
        error = "Piper command subscribers are not connected"
        while self._clock() < deadline:
            if cancel and cancel.is_set():
                raise RuntimeError("arm motion cancelled")
            try:
                self._snapshot(freshness)
                self._assert_driver_ready()
                if all(pub.get_num_connections() > 0 for pub in self._publishers.values()):
                    return
            except RuntimeError as exc:
                error = str(exc)
            self._sleep(0.02)
        raise RuntimeError(error)

    def status(self) -> Dict[str, Any]:
        result = {
            "available": False, "configured": bool(self.config.get("armMotion", {}).get("homePose")),
            "homing": self._home_lock.locked(), "kind": "software_hold",
            "hardwareEmergencyStop": False, "lastResult": copy.deepcopy(self._last_result),
            "holding": bool(self._keepalive_cancel and not self._keepalive_cancel.is_set()
                            and self._keepalive_thread and self._keepalive_thread.is_alive()),
            "holdingTarget": copy.deepcopy(self._holding_target),
            "holdingError": self._holding_error,
        }
        try:
            self._ensure_ros()
            self._assert_driver_ready()
            samples = self._snapshot(self._settings()["freshnessSec"])
            result["available"] = all(pub.get_num_connections() > 0 for pub in self._publishers.values())
            result["joints"] = {side: sample["positions"] for side, sample in samples.items()}
            result["holdingAtTarget"] = bool(result["holding"] and self._holding_target
                and self._near(samples, self._holding_target, self._settings()))
            result["message"] = "ROS software hold available" if result["available"] else "Piper command subscribers unavailable"
        except Exception as exc:
            result["message"] = str(exc)
        with self._state_lock:
            result["driverHealth"] = copy.deepcopy(self._driver_health)
        return result

    def capture_home(self) -> Dict[str, Any]:
        try:
            self._ensure_ros()
            freshness = self._settings()["freshnessSec"]
            deadline = self._clock() + 1.0
            samples = self._snapshot(freshness)
            stable_since = None
            stable_anchor = None
            while self._clock() < deadline:
                previous = samples
                self._sleep(0.05)
                samples = self._snapshot(freshness)
                if self._steady(samples, previous, stable_anchor):
                    stable_since = self._clock() if stable_since is None else stable_since
                    stable_anchor = copy.deepcopy(samples) if stable_anchor is None else stable_anchor
                    if self._clock() - stable_since >= 0.25:
                        break
                else:
                    stable_since = None
                    stable_anchor = None
            else:
                raise RuntimeError("initial pose cannot be captured while joint feedback is moving")
            return {"success": True, "homePose": {
                "left": samples["left"]["positions"], "right": samples["right"]["positions"],
                "capturedAt": datetime.now().astimezone().isoformat(timespec="milliseconds"),
                "source": "live_joint_feedback",
            }}
        except Exception as exc:
            return {"success": False, "error": str(exc), "code": "home_capture_failed"}

    def _publish(self, positions: Dict[str, list[float]], cancel=None, other_cancel=None) -> bool:
        # Validate the full pair before sending either arm. Feedback must never
        # bypass the command bounds, including in a fallback hold.
        with self._publish_lock:
            if self.motion_inhibit_check is not None:
                self.motion_inhibit_check()
            if (cancel and cancel.is_set()) or (other_cancel and other_cancel.is_set()):
                return False
            if self._enable_publisher is not None:
                from std_msgs.msg import Bool
                self._enable_publisher.publish(Bool(data=True))
                self._sleep(0.05)
            self._assert_driver_ready()
            positions = {side: _vector(positions[side], f"{side} command") for side in ("left", "right")}
            published = {}
            try:
                for side in ("left", "right"):
                    if self.motion_inhibit_check is not None:
                        self.motion_inhibit_check()
                    message = self._JointState()
                    message.header.stamp = self._rospy.Time.now()
                    message.name = [f"joint{index}" for index in range(7)]
                    message.position = positions[side]
                    message.velocity = [0.0] * 7
                    message.effort = [0.0] * 7
                    self._publishers[side].publish(message)
                    published[side] = positions[side]
            except Exception as exc:
                if published:
                    raise PartialArmPublicationError(str(exc), published) from exc
                raise
            self._last_command = copy.deepcopy(positions)
            return True

    def release_hold(self) -> None:
        """Release the publisher before a new command owner; never disable motors."""
        with self._publish_lock:
            if self._keepalive_cancel is not None:
                self._keepalive_cancel.set()
            if self._active_hold_cancel is not None:
                self._active_hold_cancel.set()
            self._holding_target = None
            self._last_command = None

    def _start_keepalive(self, target, cancel, settings) -> None:
        """Repeat the fixed last target until explicit ownership transfer.

        No feedback value can become a new command here. This is software target
        repetition, not a mechanical brake or a hardware enable heartbeat.
        """
        with self._publish_lock:
            if cancel.is_set():
                return
            if self._keepalive_cancel is not None:
                self._keepalive_cancel.set()
            self._keepalive_cancel = cancel
            self._holding_target = copy.deepcopy(target)
            self._holding_error = None
        def repeat():
            try:
                while not cancel.wait(1.0 / settings["publishHz"]):
                    self._assert_driver_ready(settings)
                    # A disconnected driver must not receive a leftover target
                    # when it later reconnects. Stop this owner permanently;
                    # only a new explicit home/stop can create another owner.
                    if not all(pub.get_num_connections() > 0 for pub in self._publishers.values()):
                        raise RuntimeError("fixed hold stopped: Piper command subscriber disconnected")
                    with self._state_lock:
                        received = {side: self._samples.get(side, {}).get("received")
                                    for side in ("left", "right")}
                    if any(value is None or self._clock() - value > settings["freshnessSec"]
                           for value in received.values()):
                        raise RuntimeError("fixed hold stopped: joint feedback missing or stale")
                    if not self._publish(target, cancel):
                        break
            except Exception as exc:
                with self._publish_lock:
                    if self._keepalive_cancel is cancel:
                        self._holding_error = str(exc)
                cancel.set()
        thread = threading.Thread(target=repeat, daemon=True, name="piper-fixed-target-hold")
        with self._publish_lock:
            if self._keepalive_cancel is not cancel or cancel.is_set():
                return
            self._keepalive_thread = thread
            thread.start()

    def _trusted_hold_snapshot(self, settings, cancel):
        # After policy ownership, the old home target is unusable. Check recent
        # history AND a new observation before deriving a stop target, so one
        # in-range all-zero glitch cannot immediately become a joint command.
        with self._state_lock:
            history = {side: list(self._feedback_history[side]) for side in ("left", "right")}
        first = self._snapshot(settings["freshnessSec"])
        self._sleep(0.02)
        if cancel.is_set():
            raise RuntimeError("software hold superseded by a newer stop request")
        latest = self._snapshot(settings["freshnessSec"])
        for side in ("left", "right"):
            if latest[side]["received"] <= first[side]["received"]:
                raise RuntimeError(f"{side} hold requires a new joint feedback sample")
            recent = [s for s in history[side] if first[side]["received"] - s["received"] <= .15]
            recent.extend([first[side], latest[side]])
            previous = None
            for sample in recent:
                if sample.get("error"):
                    raise RuntimeError(f"{side} recent hold feedback invalid: {sample['error']}")
                values = _vector(sample["positions"], f"{side} hold feedback")
                if previous is not None:
                    self._check_tracking({side: {"positions": values}}, {side: previous}, settings)
                previous = values
        return latest

    @staticmethod
    def _check_tracking(samples, command, settings) -> None:
        for side in command:
            for index, (actual, desired) in enumerate(zip(samples[side]["positions"], command[side])):
                limit = settings["maxJointTrackingErrorRad"] if index < 6 else settings["maxGripperTrackingErrorM"]
                if abs(actual - desired) > limit:
                    raise RuntimeError(f"{side} joint {index + 1} feedback tracking error: "
                                       f"actual={actual!r}, lastCommand={desired!r}, limit={limit!r}")

    def _stationary_start(self, settings, cancel, local_cancel):
        deadline = self._clock() + 2.0
        previous = None
        anchor = None
        stable_since = None
        while self._clock() < deadline:
            if cancel.is_set() or local_cancel.is_set():
                raise RuntimeError("arm motion cancelled")
            samples = self._snapshot(settings["freshnessSec"])
            if self._steady(samples, previous, anchor):
                stable_since = self._clock() if stable_since is None else stable_since
                anchor = copy.deepcopy(samples) if anchor is None else anchor
                if self._clock() - stable_since >= 0.25:
                    return samples
            else:
                stable_since = None
                anchor = None
            previous = samples
            self._sleep(1.0 / settings["publishHz"])
        raise RuntimeError("home requires stationary, fresh joint feedback before publishing")

    @staticmethod
    def _near(samples: Dict[str, Any], target: Dict[str, list[float]], settings: Dict[str, Any]) -> bool:
        return all(
            abs(actual - expected) <= (settings["jointToleranceRad"] if index < 6 else settings["gripperToleranceM"])
            for side in ("left", "right")
            for index, (actual, expected) in enumerate(zip(samples[side]["positions"], target[side]))
        )

    @staticmethod
    def _steady(samples, previous, anchor=None) -> bool:
        # Compare positions to the start of the entire settling window, not
        # only the preceding sample: small per-tick motion can accumulate.
        reference = anchor if anchor is not None else previous
        return previous is not None and all(
            samples[side]["received"] > previous[side]["received"]
            and all(abs(value - reference[side]["positions"][index]) <= (0.002 if index < 6 else 0.0005)
                    for index, value in enumerate(samples[side]["positions"]))
            for side in ("left", "right")
        )

    def hold(self, target=None) -> Dict[str, Any]:
        # Cancel before any potentially blocking ROS check. A home publisher
        # rechecks cancellation under this same short lock before each command.
        hold_cancel = threading.Event()
        target_source = "last_published_home_command" if target is not None else None
        with self._publish_lock:
            # A stop during our own home/hold freezes the last sent waypoint.
            # Taking one fresh-looking zero frame here used to defeat the home
            # limit again. release_hold clears this ownership before a policy
            # client starts, so its stop cannot return to an old home target.
            owns_target = self._active_cancel is not None or (
                self._keepalive_cancel is not None and not self._keepalive_cancel.is_set())
            if target is None and owns_target and self._last_command is not None:
                target = copy.deepcopy(self._last_command)
                target_source = "last_published_controller_command"
            if self._active_cancel is not None:
                self._active_cancel.set()
            if self._active_hold_cancel is not None:
                self._active_hold_cancel.set()
            if self._keepalive_cancel is not None:
                self._keepalive_cancel.set()
            self._active_hold_cancel = hold_cancel
        result = {"success": False, "kind": "software_hold", "hardwareEmergencyStop": False,
                  "stoppedConfirmed": False, "automaticHome": False}
        published = False
        try:
            settings = self._settings()
            if target is None:
                self._wait_ready(settings["freshnessSec"], hold_cancel)
                samples = self._trusted_hold_snapshot(settings, hold_cancel)
                target = {side: samples[side]["positions"] for side in ("left", "right")}
                result["targetSource"] = "stationary_check_of_measured_position"
            else:
                self._ensure_ros()
                target = {side: _vector(target[side], f"{side} last command") for side in ("left", "right")}
                if not all(pub.get_num_connections() > 0 for pub in self._publishers.values()):
                    raise RuntimeError("Piper command subscribers are not connected")
                result["targetSource"] = target_source
            result["target"] = copy.deepcopy(target)
            deadline = self._clock() + 2.0
            stable_since = None
            stable_anchor = None
            previous = None
            while self._clock() < deadline:
                if not self._publish(target, hold_cancel):
                    raise RuntimeError("software hold superseded by a newer stop request")
                published = True
                self._sleep(1.0 / settings["publishHz"])
                if hold_cancel.is_set():
                    raise RuntimeError("software hold superseded by a newer stop request")
                try:
                    samples = self._snapshot(settings["freshnessSec"])
                except RuntimeError as exc:
                    # An invalid feedback sample must never change the held
                    # target or be reported as a confirmed stop.
                    result["feedbackError"] = str(exc)
                    previous, stable_since, stable_anchor = None, None, None
                    continue
                if self._near(samples, target, settings) and self._steady(samples, previous, stable_anchor):
                    stable_since = self._clock() if stable_since is None else stable_since
                    stable_anchor = copy.deepcopy(samples) if stable_anchor is None else stable_anchor
                    if self._clock() - stable_since >= 0.25:
                        result.update(success=True, stoppedConfirmed=True,
                                      stoppedConfirmedAt=datetime.now().astimezone().isoformat(timespec="milliseconds"))
                        break
                else:
                    stable_since = None
                    stable_anchor = None
                previous = samples
            if not result["success"]:
                raise RuntimeError("software hold sent, but stationary feedback was not confirmed within 2 seconds")
        except Exception as exc:
            result.update(error=str(exc), code="arm_hold_superseded" if hold_cancel.is_set() else "arm_hold_failed")
            if isinstance(exc, PartialArmPublicationError):
                result["partialCommand"] = exc.published
            with self._state_lock:
                result["driverHealthAtFailure"] = copy.deepcopy(self._driver_health)
        finally:
            if published and not hold_cancel.is_set():
                self._start_keepalive(target, hold_cancel, settings)
            with self._publish_lock:
                if self._active_hold_cancel is hold_cancel:
                    self._active_hold_cancel = None
                    self._last_result = result
        return result

    def home(self, settings: Dict[str, Any], cancel_event: threading.Event) -> Dict[str, Any]:
        local_cancel = threading.Event()
        with self._publish_lock:
            if not self._home_lock.acquire(blocking=False):
                return {"success": False, "error": "arm homing is already active", "code": "arm_motion_busy"}
            if self._keepalive_cancel is not None:
                self._keepalive_cancel.set()
            self._last_command = None
            self._active_cancel = local_cancel
        result: Dict[str, Any] = {"success": False, "kind": "joint_home", "arrived": False, "commandCount": 0}
        try:
            settings = validate_settings(settings)
            pose = settings.get("homePose")
            if not pose:
                raise ValueError("homePose is not configured; capture the intended initial pose first")
            if cancel_event.is_set():
                raise RuntimeError("arm motion cancelled")
            self._wait_ready(settings["freshnessSec"], cancel_event)
            initial = self._stationary_start(settings, cancel_event, local_cancel)
            target = {side: pose[side] for side in ("left", "right")}
            command = {side: list(initial[side]["positions"]) for side in ("left", "right")}
            result["startFeedback"] = copy.deepcopy(command)
            result["startFeedbackRaw"] = {
                side: list(initial[side].get('rawPositions', command[side])) for side in command}
            result["startGripperZeroCorrectionsMetres"] = {
                side: command[side][6] - result['startFeedbackRaw'][side][6] for side in command}
            # A measured zero can be slightly outside the physical target
            # interval. Never publish that raw offset as the first waypoint.
            # Large discrepancies still fail before either arm is commanded.
            command = {side: _home_anchor(values, settings["maxJointTrackingErrorRad"])
                       for side, values in command.items()}
            start_command = copy.deepcopy(command)
            result["startCommand"] = copy.deepcopy(command)
            result["startCommandCorrections"] = {
                side: [value - raw for value, raw in zip(command[side], result["startFeedback"][side])]
                for side in command}
            # LAW_real move_to_pose uses a fixed start and smoothstep. Its peak
            # derivative is 1.5: account for that factor and metre/radian speeds
            # separately instead of copying its mixed-unit duration formula.
            duration = max(2.0, max(
                1.5 * abs(expected - start) / (settings["maxJointSpeedRadSec"] if index < 6
                                               else settings["maxGripperSpeedMsec"])
                for side in ("left", "right")
                for index, (start, expected) in enumerate(zip(command[side], target[side]))))
            if duration + .3 > settings["timeoutSec"]:
                raise RuntimeError(f"home trajectory requires at least {duration + .3:.2f} seconds at configured speeds")
            result.update(trajectoryProfile="piper_smoothstep", trajectoryDurationSec=duration)
            trajectory_start = self._clock()
            deadline = self._clock() + settings["timeoutSec"]
            period = 1.0 / settings["publishHz"]
            previous = None
            stable_since = None
            stable_anchor = None
            while self._clock() < deadline:
                if cancel_event.is_set() or local_cancel.is_set():
                    raise RuntimeError("arm motion cancelled")
                samples = self._snapshot(settings["freshnessSec"])
                self._assert_driver_ready(settings)
                self._check_tracking(samples, command, settings)
                if self._near(samples, target, settings) and self._steady(samples, previous, stable_anchor):
                    stable_since = self._clock() if stable_since is None else stable_since
                    stable_anchor = copy.deepcopy(samples) if stable_anchor is None else stable_anchor
                    if self._clock() - stable_since >= 0.25:
                        result.update(success=True, arrived=True, target=target)
                        break
                else:
                    stable_since = None
                    stable_anchor = None
                next_command = {}
                fraction = min(1.0, max(0.0, (self._clock() - trajectory_start) / duration))
                alpha = fraction * fraction * (3.0 - 2.0 * fraction)
                for side in ("left", "right"):
                    next_command[side] = []
                    # Advance from the preceding command, NEVER from feedback.
                    # A transient zero frame used to jump the target by 0.63rad
                    # in one 50ms tick despite maxJointSpeedRadSec=0.15.
                    for index, (last, expected) in enumerate(zip(command[side], target[side])):
                        speed = settings["maxJointSpeedRadSec"] if index < 6 else settings["maxGripperSpeedMsec"]
                        start = start_command[side][index]
                        waypoint = start + alpha * (expected - start)
                        increment = max(-speed * period, min(speed * period, waypoint - last))
                        next_command[side].append(last + increment)
                if not self._publish(next_command, local_cancel, cancel_event):
                    raise RuntimeError("arm motion cancelled")
                command = next_command
                result["lastCommand"] = copy.deepcopy(command)
                result["commandCount"] += 1
                previous = samples
                self._sleep(period)
            if not result["success"]:
                raise RuntimeError(f"home target was not reached within {settings['timeoutSec']} seconds")
        except Exception as exc:
            result.update(error=str(exc), code="arm_home_cancelled" if cancel_event.is_set() or local_cancel.is_set() else "arm_home_failed")
            if isinstance(exc, PartialArmPublicationError):
                result["partialCommand"] = exc.published
            with self._state_lock:
                result["feedbackAtFailure"] = copy.deepcopy(self._samples)
                result["driverHealthAtFailure"] = copy.deepcopy(self._driver_health)
        finally:
            if result["success"] and not cancel_event.is_set() and not local_cancel.is_set():
                self._start_keepalive(result.get("lastCommand", target), local_cancel, settings)
            with self._publish_lock:
                if self._active_cancel is local_cancel:
                    self._active_cancel = None
            self._home_lock.release()
        self._last_result = result
        return result
