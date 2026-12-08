"""Dual action-interface bridge for the real Agilex Piper evaluator.

OpenWAM's websocket server advertises its output representation in the ``ping``
response.  This module makes that advertisement a hard contract: a 20-D EEF
response is converted to two Piper ``PosCmd`` values, while a 14-D joint
response is split into two seven-joint commands.  No dimensional reshaping is
performed, and the ROS publisher is intentionally outside this dependency-free
module so that ``--dry-run`` can be exercised without moving the robot.
"""

from __future__ import annotations

import argparse
import copy
import json
import importlib.util
import threading
import time
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Mapping, Sequence

import numpy as np

from benchmarks.utils.action_conversion import rot6d_to_euler_xyz


class ActionInterface(str, Enum):
    AUTO = "auto"
    JOINT = "joint"
    EEF = "eef"


ACTION_DIMS = {ActionInterface.JOINT.value: 14, ActionInterface.EEF.value: 20}
CHUNK_CONTRACTS = {
    'joint14_chunk_v1': ('joint', 14, {'joints': 'radians', 'gripper': 'metres'}),
    'eef20_chunk_v1': ('eef', 20, {'position': 'metres', 'rotation': 'rot6d', 'gripper': 'normalized'}),
}


class ActionContractError(ValueError):
    """Raised when server metadata or an action does not match the selected mode."""


class DriverHealthError(RuntimeError):
    """Execution stopped because Piper feedback cannot authorize a command."""


class DriverHealthInterlock:
    """Read-only, latched check of the two driver's health messages."""

    def __init__(self, freshness_sec=0.5, *, clock=time.monotonic, wall=time.time):
        if not np.isfinite(freshness_sec) or freshness_sec <= 0:
            raise ValueError("driver health freshness must be positive and finite")
        self.freshness_sec = float(freshness_sec)
        self._clock, self._wall = clock, wall
        self._lock = threading.Lock()
        self._samples = {}
        self._failure = None

    def _error(self, side, sample):
        if sample is None:
            return f"{side} Piper driver health has not been received"
        value = sample['value']
        if not isinstance(value, dict) or value.get('schemaVersion') != 1:
            return f"{side} Piper driver health is malformed or unsupported"
        stamp = value.get('observedAt')
        if (isinstance(stamp, bool) or not isinstance(stamp, (int, float))
                or not np.isfinite(stamp) or not -0.1 <= self._wall() - stamp <= self.freshness_sec
                or self._clock() - sample['received'] > self.freshness_sec):
            return f"{side} Piper driver health is stale"
        if value.get('positionModeRecoveryRequired') is not False:
            return f"{side} Piper position mode recovery is required or unverified"
        for key in ('faults', 'motorFaults'):
            if not isinstance(value.get(key), list) or value[key]:
                return f"{side} Piper {key}: {value.get(key)!r}"
        for key in ('feedbackReady', 'allMotorFeedbackFresh', 'allMotorsEnabled', 'driverEnableFlag'):
            if value.get(key) is not True:
                if key == 'feedbackReady':
                    from tools.songling_eval_orchestrator.piper_driver_runtime import feedback_unavailable_reason
                    return f"{side} Piper {feedback_unavailable_reason(value)}"
                return f"{side} Piper {key} is not true"
        return None

    def update(self, side, payload):
        try:
            value = json.loads(payload) if isinstance(payload, str) else copy.deepcopy(payload)
        except (TypeError, ValueError):
            value = None
        with self._lock:
            sample = {'value': value, 'received': self._clock()}
            self._samples[side] = sample
            error = self._error(side, sample)
            if error and self._failure is None:
                self._failure = error

    @property
    def failed(self):
        with self._lock:
            return self._failure is not None

    def feedback_snapshot(self):
        """Copy received feedback for evidence; this is not an arrival ACK."""
        with self._lock:
            return {side: {
                'observedAt': sample['value'].get('observedAt'),
                'joints': copy.deepcopy(sample['value'].get('joints', {}).get('radians')),
                'gripperMetres': sample['value'].get('gripper', {}).get('metres'),
                'gripperControlMetres': sample['value'].get('gripper', {}).get('controlMetres'),
                'gripperZeroCorrectionMetres': sample['value'].get('gripper', {}).get('zeroCorrectionMetres'),
                'faults': copy.deepcopy(sample['value'].get('faults')),
                'allMotorsEnabled': sample['value'].get('allMotorsEnabled'),
            } for side, sample in self._samples.items() if isinstance(sample['value'], dict)}

    def check(self):
        with self._lock:
            if self._failure is None:
                for side in ('left', 'right'):
                    error = self._error(side, self._samples.get(side))
                    if error:
                        self._failure = error
                        break
            if self._failure is not None:
                raise DriverHealthError(self._failure)

    def wait_ready(self, timeout=2.0):
        deadline = self._clock() + timeout
        while self._clock() < deadline:
            with self._lock:
                ready = self._failure is not None or all(s in self._samples for s in ('left', 'right'))
            if ready:
                self.check()
                return
            time.sleep(0.02)
        self.check()

    def run_checked(self, read_only_call):
        """Watch health while waiting on ROS observations or server transport.

        The daemon worker must never publish commands. If health fails, its
        eventual response is discarded and cannot resume execution.
        """
        self.check()
        done = threading.Event()
        outcome = {}

        def run():
            try:
                outcome['value'] = read_only_call()
            except BaseException as exc:
                outcome['error'] = exc
            finally:
                done.set()

        threading.Thread(target=run, daemon=True, name='agilex-read-only-request').start()
        while not done.wait(0.05):
            self.check()
        self.check()
        if 'error' in outcome:
            raise outcome['error']
        return outcome['value']


def empty_publication():
    return {'commandPublished': False, 'commandPairPublished': False,
            'publishedArms': [], 'feedbackAcknowledged': None}


@dataclass(frozen=True)
class PosCmd:
    """ROS-independent mirror of ``piper_msgs/PosCmd``.

    Piper consumes metres/radians/metres at the ROS boundary; the Piper node
    performs the conversion to mm/millidegrees/µm internally.
    """

    x: float
    y: float
    z: float
    roll: float
    pitch: float
    yaw: float
    gripper: float
    mode1: int = 0
    mode2: int = 0


@dataclass(frozen=True)
class JointCmd:
    left: tuple[float, ...]
    right: tuple[float, ...]


class RosActionPublisher:
    """Small optional ROS1 publisher for Piper's two-arm command topics.

    Imports are delayed until construction, so contract tests and dry-runs do
    not require a ROS installation.  ``enabled`` must be explicitly true at
    the call site before constructing this publisher; the conversion module
    itself never publishes by default.
    """

    def __init__(
        self,
        *,
        left_joint_topic: str = "/master/joint_left",
        right_joint_topic: str = "/master/joint_right",
        left_eef_topic: str = "/puppet/pos_cmd_left",
        right_eef_topic: str = "/puppet/pos_cmd_right",
        queue_size: int = 1,
        control_frequency_hz: float = 10.0,
        driver_health_freshness_sec: float = 0.5,
        driver_health_timeout_sec: float = 2.0,
    ) -> None:
        if not np.isfinite(control_frequency_hz) or control_frequency_hz <= 0:
            raise ValueError("control_frequency_hz must be positive and finite")
        self._publish_period = 1.0 / control_frequency_hz
        self._last_published = None
        try:
            import rospy
            from sensor_msgs.msg import JointState
            from piper_msgs.msg import PosCmd as RosPosCmd
            from std_msgs.msg import String
        except ImportError as exc:  # pragma: no cover - depends on robot image
            raise RuntimeError("ROS1 sensor_msgs and piper_msgs are required for robot execution") from exc
        self._JointState = JointState
        self._RosPosCmd = RosPosCmd
        self.health = DriverHealthInterlock(driver_health_freshness_sec)
        self.publication = empty_publication()
        self._closed = False
        self._health_subscribers = []
        try:
            for side in ('left', 'right'):
                self._health_subscribers.append(rospy.Subscriber(
                    f'/can_{side}/health_status', String,
                    lambda msg, arm=side: self.health.update(arm, msg.data), queue_size=1))
            self._joint_left = rospy.Publisher(left_joint_topic, JointState, queue_size=queue_size)
            self._joint_right = rospy.Publisher(right_joint_topic, JointState, queue_size=queue_size)
            self._eef_left = rospy.Publisher(left_eef_topic, RosPosCmd, queue_size=queue_size)
            self._eef_right = rospy.Publisher(right_eef_topic, RosPosCmd, queue_size=queue_size)
            self.health.wait_ready(driver_health_timeout_sec)
        except BaseException:
            self.close()
            raise

    def check_health(self):
        if getattr(self, '_closed', False):
            raise RuntimeError('Piper command publisher is closed')
        self.health.check()

    def close(self):
        """Release this Client's ROS registrations, never motor enable or hold.

        Cleanup is idempotent and best-effort so a transport cleanup failure
        cannot mask the original rollout error or skip the remaining handles.
        """
        if getattr(self, '_closed', False):
            return
        self._closed = True
        handles = [getattr(self, name, None) for name in
                   ('_joint_left', '_joint_right', '_eef_left', '_eef_right')]
        handles.extend(getattr(self, '_health_subscribers', []))
        seen = set()
        for handle in handles:
            if handle is None or id(handle) in seen:
                continue
            seen.add(id(handle))
            try:
                handle.unregister()
            except Exception:
                pass

    def configure_publish_frequency(self, frequency_hz):
        """Select the sub-waypoint rate before the first command is published."""
        if self._last_published is not None:
            raise ActionContractError('cannot change publication rate during execution')
        if not np.isfinite(frequency_hz) or frequency_hz <= 0:
            raise ActionContractError('publication frequency must be positive and finite')
        self._publish_period = 1.0 / float(frequency_hz)

    def run_checked(self, read_only_call):
        return self.health.run_checked(read_only_call)

    def _wait_for_publish_slot(self) -> None:
        if self._last_published is not None:
            deadline = self._last_published + self._publish_period
            while True:
                self.check_health()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return
                time.sleep(min(0.05, remaining))

    def wait_for_connections(self, mode: str | ActionInterface, timeout: float = 8.0) -> dict:
        """Verify only the actual command interface before policy inference.

        This creates no commands and keeps the same driver health gates active.
        A registered subscriber is insufficient: TCPROS must finish connecting.
        """
        mode_value = mode.value if isinstance(mode, ActionInterface) else str(mode).lower()
        if mode_value == ActionInterface.JOINT.value:
            publishers = (self._joint_left, self._joint_right)
        elif mode_value == ActionInterface.EEF.value:
            publishers = (self._eef_left, self._eef_right)
        else:
            raise ActionContractError(f'cannot wait for unsupported interface {mode!r}')
        return self._require_subscribers(publishers, timeout=timeout)

    def _require_subscribers(self, publishers: Sequence[Any], timeout: float = 2.0) -> dict:
        """Fail closed if TCPROS readiness is lost; retain the per-send gate."""
        if isinstance(timeout, bool) or not np.isfinite(timeout) or timeout <= 0:
            raise ValueError('command connection timeout must be positive and finite')
        started = time.monotonic()
        deadline = started + float(timeout)
        topics = [str(getattr(pub, 'name', 'command topic')) for pub in publishers]
        while True:
            self.check_health()
            counts = [int(pub.get_num_connections()) for pub in publishers]
            now = time.monotonic()
            if all(count > 0 for count in counts):
                return {'topics': topics, 'counts': dict(zip(topics, counts)),
                        'waitedSec': now - started}
            if now >= deadline:
                break
            time.sleep(min(.05, deadline - now))
        missing = [topic for topic, count in zip(topics, counts) if count <= 0]
        raise RuntimeError(
            f'Piper TCPROS command connections were not established within {timeout:g}s: '
            + ', '.join(missing)
            + '; check ROS registration, transport handshake and driver command subscriptions'
        )

    def publish(self, action: Sequence[float] | np.ndarray, mode: str | ActionInterface) -> None:
        self.publication = empty_publication()
        self.check_health()
        mode_value = mode.value if isinstance(mode, ActionInterface) else str(mode).lower()
        if mode_value == ActionInterface.JOINT.value:
            command = joint14_to_command(action)
            self._require_subscribers((self._joint_left, self._joint_right))
            self._wait_for_publish_slot()
            for side, publisher, values in (('left', self._joint_left, command.left),
                                           ('right', self._joint_right, command.right)):
                message = self._JointState()
                message.position = list(values)
                self.check_health()
                publisher.publish(message)
                self.publication['publishedArms'].append(side)
                self.publication['commandPublished'] = True
            self.publication['commandPairPublished'] = True
            self._last_published = time.monotonic()
            return
        if mode_value == ActionInterface.EEF.value:
            left, right = eef20_to_poscmd(action)
            self._require_subscribers((self._eef_left, self._eef_right))
            self._wait_for_publish_slot()
            for side, publisher, values in (('left', self._eef_left, left), ('right', self._eef_right, right)):
                message = self._RosPosCmd()
                for field in ("x", "y", "z", "roll", "pitch", "yaw", "gripper", "mode1", "mode2"):
                    setattr(message, field, getattr(values, field))
                self.check_health()
                publisher.publish(message)
                self.publication['publishedArms'].append(side)
                self.publication['commandPublished'] = True
            self.publication['commandPairPublished'] = True
            self._last_published = time.monotonic()
            return
        raise ActionContractError(f"cannot publish unsupported interface {mode!r}")


class OpenWAMAgilexClient:
    """Transport + contract gate used by a real-robot rollout loop.

    ``publisher`` is optional and ``execute_actions`` is false by default.  A
    rollout can therefore perform reset/ping/inference and write its manifest
    without moving either arm; enabling physical execution requires both an
    explicit publisher and ``execute_actions=True``.
    """

    def __init__(
        self,
        server_url: str,
        *,
        action_interface: str | ActionInterface = ActionInterface.AUTO,
        publisher: Any | None = None,
        execute_actions: bool = False,
        timeout: float = 300.0,
    ) -> None:
        self.server_url = server_url
        self.requested_interface = action_interface
        self.publisher = publisher
        self.execute_actions = bool(execute_actions)
        if self.execute_actions and self.publisher is None:
            raise ActionContractError("execute_actions=True requires an explicit ROS publisher")
        # The robot's ROS Python environment does not necessarily carry the
        # optional ``websockets`` wheel.  Prefer the persistent transport when
        # available, but keep a stdlib RFC6455 fallback so the evaluator can
        # use the same client after sourcing the Piper workspace.
        if importlib.util.find_spec("websockets") is not None:
            from benchmarks.utils.transport import WSPolicyClient

            self.transport = WSPolicyClient(server_url, timeout=timeout)
        else:
            self.transport = _StdlibPolicyClient(server_url, timeout=timeout)
        self.interface: str | None = None
        self.last_action = None
        self.last_response = None
        self.server_metadata = {}
        self.supports_action_chunks = False
        self._chunk_episode = None
        self._next_chunk_inference = 1

    def _request(self, read_only_call):
        if self.execute_actions:
            return self.publisher.run_checked(read_only_call)
        return read_only_call()

    def __enter__(self) -> "OpenWAMAgilexClient":
        self.open()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def open(self) -> str:
        self.supports_action_chunks = False
        self.server_metadata = {}
        self._chunk_episode = None
        self._next_chunk_inference = 1
        metadata = self._request(self.transport.ping)
        self.interface = check_server_contract(metadata, self.requested_interface)
        self.server_metadata = copy.deepcopy(dict(metadata))
        protocol = metadata.get('action_chunk_protocol')
        if isinstance(protocol, str) and protocol in CHUNK_CONTRACTS:
            representation, dimension, units = CHUNK_CONTRACTS[protocol]
            dt = metadata.get('action_dt')
            if (self.interface != representation or isinstance(dt, bool)
                    or not isinstance(dt, (int, float)) or not np.isfinite(dt) or dt <= 0
                    or type(metadata.get('action_dim')) is not int or metadata['action_dim'] != dimension
                    or metadata.get('action_space') != 'absolute'
                    or metadata.get('action_units') != units
                    or (representation == 'eef' and metadata.get('action_frame') != 'per_arm_base')):
                raise ActionContractError(f'invalid absolute {representation}{dimension} chunk contract')
            self.supports_action_chunks = True
        return self.interface

    def predict_chunk(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        """Fetch a complete absolute action chunk; never publish in this call."""
        self.last_action = None
        self.last_response = None
        protocol = self.server_metadata.get('action_chunk_protocol')
        if not self.supports_action_chunks or protocol not in CHUNK_CONTRACTS:
            raise ActionContractError('server does not support a validated absolute action chunk protocol')
        representation, dimension, units = CHUNK_CONTRACTS[protocol]
        if self.interface != representation:
            raise ActionContractError('action chunk interface differs from the handshake')
        if self._chunk_episode is None:
            raise ActionContractError('reset is required before requesting an action chunk')
        request = {**dict(payload), 'return_action_chunk': True}
        # Bulk observations must not be retried after an ambiguous connection
        # loss: a retry could silently generate another stochastic chunk.
        predict = getattr(self.transport, 'predict_once', self.transport.predict)
        result = self._request(lambda: predict(request))
        self.last_response = copy.deepcopy(result) if isinstance(result, Mapping) else None
        if (not isinstance(result, Mapping) or result.get('type') != 'action_chunk'
                or result.get('action_chunk_protocol') != protocol
                or result.get('representation') != representation
                or type(result.get('action_dim')) is not int or result['action_dim'] != dimension
                or result.get('action_space') != 'absolute'
                or result.get('action_units') != units
                or (representation == 'eef' and result.get('action_frame') != 'per_arm_base')
                or isinstance(result.get('action_dt'), bool)
                or not isinstance(result.get('action_dt'), (int, float))
                or result.get('action_dt') != self.server_metadata.get('action_dt')):
            raise ActionContractError(f'invalid {representation} action chunk response')
        if (type(result.get('episodeId')) is not int or result['episodeId'] != self._chunk_episode
                or type(result.get('inferenceIndex')) is not int
                or result['inferenceIndex'] != self._next_chunk_inference
                or type(result.get('chunkIndex')) is not int or result['chunkIndex'] != 0
                or type(result.get('chunkRemaining')) is not int or result['chunkRemaining'] != 0):
            raise ActionContractError('action chunk episode or sequence changed; reset before another rollout')
        actions = result.get('actions')
        if (not isinstance(actions, list) or not actions or len(actions) > 1000
                or type(result.get('chunkLength')) is not int or result['chunkLength'] != len(actions)):
            raise ActionContractError('invalid action chunk length')
        for action in actions:
            if (not isinstance(action, list) or len(action) != dimension
                    or any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in action)):
                raise ActionContractError(f'each chunk row must contain exactly {dimension} numeric scalars')
            validate_action(action, representation)
            if representation == 'eef':
                # Validate the entire block before any publication. The planner
                # canonicalizes rot6d, while this response retains raw targets.
                from .eef_trajectory import canonicalize_eef20
                try:
                    canonicalize_eef20(action)
                except ValueError as exc:
                    raise ActionContractError(f'invalid EEF chunk pose: {exc}') from exc
                if any(not 0.0 <= action[index] <= 1.0 for index in (9, 19)):
                    raise ActionContractError('EEF chunk gripper must be normalized to [0, 1]')
        self._next_chunk_inference += 1
        return result

    def reset(self) -> Mapping[str, Any]:
        self._chunk_episode = None
        self._next_chunk_inference = 1
        result = self._request(self.transport.reset)
        if self.supports_action_chunks:
            if (not isinstance(result, Mapping) or result.get('type') != 'reset_ack'
                    or type(result.get('episodeId')) is not int):
                raise ActionContractError('action chunk reset did not return an episode identity')
            self._chunk_episode = result['episodeId']
        return result

    def predict(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        self.last_action = None
        self.last_response = None
        if self.execute_actions:
            self.publisher.publication = empty_publication()
        if self.interface is None:
            self.open()
        result = self._request(lambda: self.transport.predict(dict(payload)))
        self.last_response = copy.deepcopy(result)
        action = result.get("action")
        self.last_action = action
        if action is None:
            raise ActionContractError(f"server response has no action: {result!r}")
        validate_action(action, self.interface)
        if self.execute_actions:
            assert self.publisher is not None
            self.publisher.publish(action, self.interface)
        return result

    def close(self) -> None:
        if self.execute_actions and self.publisher.health.failed:
            # A slow socket close must not keep a faulted client alive. The
            # transport worker has no path to publish a late model response.
            threading.Thread(target=self.transport.close, daemon=True, name='agilex-transport-close').start()
            return
        self.transport.close()


class _StdlibPolicyClient:
    """One-request WebSocket fallback using the orchestrator's stdlib client."""

    def __init__(self, ws_url: str, *, timeout: float) -> None:
        self.ws_url = ws_url
        self.timeout = float(timeout)

    def _request(self, message: Mapping[str, Any]) -> Mapping[str, Any]:
        try:
            from tools.songling_eval_orchestrator.core import websocket_json_request
        except ImportError as exc:  # pragma: no cover - package layout guard
            raise RuntimeError("cannot load the stdlib WebSocket fallback") from exc
        response = websocket_json_request(self.ws_url, dict(message), timeout=self.timeout)
        if not isinstance(response, Mapping):
            raise ActionContractError(f"server returned non-object response: {response!r}")
        if response.get("type") == "error":
            raise ActionContractError(str(response.get("message") or response))
        return response

    def ping(self) -> Mapping[str, Any]:
        return self._request({"type": "ping"})

    def reset(self) -> Mapping[str, Any]:
        return self._request({"type": "reset"})

    def predict(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        return self._request({**dict(payload), "type": "obs"})

    def close(self) -> None:
        return None


def _as_flat(action: Sequence[float] | np.ndarray) -> np.ndarray:
    a = np.asarray(action, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(a)):
        raise ActionContractError("action contains NaN or infinity")
    return a


def resolve_interface(requested: str | ActionInterface, representation: str | None) -> str:
    """Resolve ``auto`` against the server's ping representation."""

    requested_value = requested.value if isinstance(requested, ActionInterface) else str(requested).lower()
    if requested_value not in {i.value for i in ActionInterface}:
        raise ActionContractError(f"unknown action interface {requested!r}; expected auto, joint, or eef")
    advertised = str(representation or "").lower()
    if requested_value == ActionInterface.AUTO.value:
        if advertised not in ACTION_DIMS:
            raise ActionContractError(
                f"server ping did not advertise a supported representation (got {representation!r})"
            )
        return advertised
    if advertised and advertised not in {requested_value, "unknown"}:
        raise ActionContractError(
            f"requested {requested_value} control but server advertises {advertised}"
        )
    return requested_value


def check_server_contract(ping_body: Mapping[str, Any], requested: str | ActionInterface = "auto") -> str:
    """Validate a server ``ping`` response and return the effective interface.

    The current OpenWAM EEF checkpoint answers ``{"type":"pong",
    "representation":"eef"}``; future joint checkpoints can advertise
    ``joint``.  If the representation is omitted, an explicit requested mode
    remains usable, but ``auto`` fails closed.
    """

    if not isinstance(ping_body, Mapping) or ping_body.get("type") not in {None, "pong"}:
        raise ActionContractError(f"invalid ping response: {ping_body!r}")
    representation = ping_body.get("representation")
    mode = resolve_interface(requested, representation)
    advertised_dim = ping_body.get("action_dim", ping_body.get("actionDim"))
    if advertised_dim is not None:
        try:
            if int(advertised_dim) != ACTION_DIMS[mode]:
                raise ActionContractError(
                    f"server advertises {advertised_dim}-D actions for {mode}; expected {ACTION_DIMS[mode]}"
                )
        except (TypeError, ValueError) as exc:
            raise ActionContractError(f"invalid server action_dim {advertised_dim!r}") from exc
    return mode


def validate_action(action: Sequence[float] | np.ndarray, mode: str | ActionInterface) -> np.ndarray:
    """Return a finite flat action only when its exact mode dimension matches."""

    mode_value = mode.value if isinstance(mode, ActionInterface) else str(mode).lower()
    if mode_value not in ACTION_DIMS:
        raise ActionContractError(f"cannot validate action for mode {mode!r}")
    a = _as_flat(action)
    expected = ACTION_DIMS[mode_value]
    if a.size != expected:
        raise ActionContractError(f"{mode_value} action must be exactly {expected}-D, got {a.size}-D")
    return a


def eef20_to_poscmd(action: Sequence[float] | np.ndarray, *, gripper_open_m: float = 0.08) -> tuple[PosCmd, PosCmd]:
    """Convert OpenWAM EEF20 ``[xyz, rot6d, grip]``×2 to Piper ``PosCmd``.

    The checkpoint's physical EEF20 convention is metres, rot6d, and an
    open-scale gripper in ``[0, 1]``.  Piper's ``PosCmd.gripper`` is the opening
    in metres.  Rotation conversion is the same extrinsic XYZ convention used
    by the OpenWAM dataloader (radians at the ROS boundary).
    """

    a = validate_action(action, ActionInterface.EEF)
    if not np.isfinite(gripper_open_m) or gripper_open_m <= 0:
        raise ActionContractError("gripper_open_m must be positive")

    def one(v: np.ndarray) -> PosCmd:
        xyz = v[:3]
        euler = rot6d_to_euler_xyz(v[3:9])
        grip = float(np.clip(v[9], 0.0, 1.0) * gripper_open_m)
        return PosCmd(
            x=float(xyz[0]), y=float(xyz[1]), z=float(xyz[2]),
            roll=float(euler[0]), pitch=float(euler[1]), yaw=float(euler[2]),
            gripper=grip,
        )

    return one(a[:10]), one(a[10:20])


def joint14_to_command(action: Sequence[float] | np.ndarray) -> JointCmd:
    a = validate_action(action, ActionInterface.JOINT)
    return JointCmd(tuple(float(v) for v in a[:7]), tuple(float(v) for v in a[7:14]))


def action_to_commands(action: Sequence[float] | np.ndarray, mode: str | ActionInterface) -> dict[str, Any]:
    """Translate a validated action into serializable dry-run commands."""

    mode_value = mode.value if isinstance(mode, ActionInterface) else str(mode).lower()
    if mode_value == ActionInterface.EEF.value:
        left, right = eef20_to_poscmd(action)
        return {"interface": mode_value, "left": asdict(left), "right": asdict(right)}
    if mode_value == ActionInterface.JOINT.value:
        joints = joint14_to_command(action)
        return {"interface": mode_value, "left": list(joints.left), "right": list(joints.right)}
    raise ActionContractError(f"unsupported action interface {mode!r}")


def _cli() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action-interface", choices=[i.value for i in ActionInterface], default="auto")
    parser.add_argument("--ping-json", help="server ping JSON; validates the mode without connecting")
    parser.add_argument("--action-json", help="one action JSON array; converts it and prints commands")
    parser.add_argument("--execute-actions", action="store_true", help="reserved for ROS publisher integration")
    args = parser.parse_args()
    if args.execute_actions:
        parser.error("ROS execution is intentionally not enabled by this pure conversion CLI")
    mode = args.action_interface
    if args.ping_json:
        mode = check_server_contract(json.loads(args.ping_json), mode)
    if args.action_json:
        if mode == ActionInterface.AUTO.value:
            parser.error("--action-interface is required with --action-json unless --ping-json resolves it")
        print(json.dumps(action_to_commands(json.loads(args.action_json), mode), sort_keys=True))
    elif args.ping_json:
        print(json.dumps({"interface": mode, "action_dim": ACTION_DIMS[mode]}))
    else:
        parser.error("provide --ping-json or --action-json")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_cli())
