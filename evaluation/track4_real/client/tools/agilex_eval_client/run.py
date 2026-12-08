"""Run one policy rollout against the Agilex Piper ROS1 topics.

The command is intentionally dry-run by default.  It still performs the
server ping/reset handshake, reads the three camera streams and proprioception,
requests actions, and appends one JSON record per action to
``$ROBOT_EVAL_PACKAGE/client_trace.jsonl``.  Add ``--execute-actions`` only
after the selected interface and checkpoint have been validated on the robot.
Servers advertising joint14_chunk_v1 or eef20_chunk_v1 support local interpolation;
its sub-waypoints are recorded separately in client_command_trace.jsonl. Complete
raw chunks are saved before publication in client_chunk_trace.jsonl.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

# When run as a file (rather than ``python -m tools.agilex_eval_client.run``),
# Python puts only this subdirectory on sys.path.  Add the repository root so
# the shared ``benchmarks.utils`` transport remains importable.
if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# ``start.sh`` sources the system ROS setup, while the Piper message package
# lives in the private Piper workspace.  Make the client self-contained when
# launched by the web orchestrator, whose subprocess environment may not have
# sourced that second setup file.
_piper_workspace = os.environ.get("PIPER_ROS_WORKSPACE")
for _workspace in (
    (Path(_piper_workspace).expanduser(),)
    if _piper_workspace
    else tuple(
        Path.home() / "cobot_magic" / name
        for name in ("Piper_ros_private-ros-noetic-1", "Piper_ros_private-ros-noetic")
    )
):
    _msg_path = _workspace / "devel/lib/python3/dist-packages"
    if _msg_path.is_dir() and str(_msg_path) not in sys.path:
        sys.path.insert(0, str(_msg_path))

from benchmarks.utils.client import build_payload
from tools.agilex_eval_client.image_preprocess import IMAGE_PREPROCESS_MODES, encode_camera_observation
from tools.agilex_eval_client.image_history import CameraHistory, PROTOCOL, augment_policy_payload
from tools.songling_eval_orchestrator.piper_driver_runtime import measured_gripper_metres
try:
    from .client import ActionInterface, DriverHealthError, OpenWAMAgilexClient, RosActionPublisher, empty_publication
except ImportError:  # direct ``python tools/agilex_eval_client/run.py`` invocation
    from tools.agilex_eval_client.client import ActionInterface, DriverHealthError, OpenWAMAgilexClient, RosActionPublisher, empty_publication


def _euler_xyz_to_rot6d(euler: np.ndarray) -> np.ndarray:
    """Pure-numpy inverse of :func:`rot6d_to_euler_xyz` (extrinsic XYZ)."""

    roll, pitch, yaw = (float(v) for v in np.asarray(euler).reshape(3))
    sx, cx = np.sin(roll), np.cos(roll)
    sy, cy = np.sin(pitch), np.cos(pitch)
    sz, cz = np.sin(yaw), np.cos(yaw)
    # R = Rz @ Ry @ Rx; first two columns are the OpenWAM rot6d channels.
    R = np.array(
        [
            [cz * cy, cz * sy * sx - sz * cx],
            [sz * cy, sz * sy * sx + cz * cx],
            [-sy, cy * sx],
        ],
        dtype=np.float64,
    )
    # rot6d stores matrix columns, rather than the row-major 3x2 view above.
    return np.concatenate([R[:, 0], R[:, 1]]).astype(np.float32)


class RosObservationReader:
    """Read one synchronized-enough observation from the live ROS topics."""

    def __init__(self, *, timeout: float = 2.0, image_preprocess: str = 'raw') -> None:
        try:
            import rospy
            from sensor_msgs.msg import CompressedImage, JointState
            from piper_msgs.msg import PosCmd
        except ImportError as exc:  # pragma: no cover - robot-only dependency
            raise RuntimeError(
                "ROS1 is required for the rollout CLI (source the Piper ROS workspace first)"
            ) from exc
        self.rospy = rospy
        self.CompressedImage = CompressedImage
        self.JointState = JointState
        self.PosCmd = PosCmd
        self.timeout = timeout
        if image_preprocess not in IMAGE_PREPROCESS_MODES:
            raise ValueError(f'unsupported image preprocessing mode: {image_preprocess}')
        self.image_preprocess = image_preprocess
        self.image_topics = {
            "head": "/camera_f/color/image_raw/compressed",
            "left_wrist": "/camera_l/color/image_raw/compressed",
            "right_wrist": "/camera_r/color/image_raw/compressed",
        }
        self._history = None
        self._history_subscribers = []
        self._history_payload = None
        self.t1_capture = None
        self._t1_subscribers = []
        self._t1_gate = None

    def start_t1_capture(self, gate) -> None:
        """Subscribe throughout T1 independently of inference/action playback."""
        from tools.agilex_eval_client.t1_observation import T1CameraCapture
        if self.t1_capture is not None:
            raise RuntimeError('T1 continuous capture was already started')
        self._t1_gate = gate
        self.t1_capture = T1CameraCapture(gate.directory.parent / 't1_observation_frames.jsonl')
        capture = self.t1_capture
        for camera, topic in self.image_topics.items():
            def callback(msg, camera=camera):
                stamp = getattr(getattr(msg, 'header', None), 'stamp', None)
                stamp = float(stamp.to_sec()) if stamp is not None else None
                capture.append(camera, bytes(msg.data), source_stamp=stamp)
            self._t1_subscribers.append(self.rospy.Subscriber(
                topic, self.CompressedImage, callback, queue_size=4, buff_size=8*1024*1024))

    def capture_first_t1_observation(self, mode, after_wall, before_wall, gate):
        """Capture new exposures while the player holds the current color."""
        from tools.agilex_eval_client.t1_observation import T1SyncError
        while True:
            rows = self.t1_capture.snapshot(timeout=self.timeout, after_wall=after_wall,
                                            before_wall=before_wall, check=gate.check)
            if self._history is None:
                images = {name: encode_camera_observation(row['data'], name, self.image_preprocess)
                          for name, row in rows.items()}
                provenance = {name: self.t1_capture.provenance(row) for name, row in rows.items()}
            else:
                # Keep the trained six-frame sampling and current-last-slot
                # identity intact. Do not stretch time or repeat colors.
                images = self._images()
                camera_keys = {'head': 'head_camera', 'left_wrist': 'left_wrist_camera',
                               'right_wrist': 'right_wrist_camera'}
                stamps = {name: self._history_payload['frames'][key][-1]['sourceStampSec']
                          for name, key in camera_keys.items()}
                if any(not isinstance(stamp, (float, int)) or not after_wall <= stamp < before_wall
                       for stamp in stamps.values()):
                    if time.time() >= before_wall:
                        raise T1SyncError('T1 native history never contained a fresh current-color frame')
                    gate.check()
                    time.sleep(.02)
                    continue
                try:
                    provenance = self.t1_capture.provenance_for_stamps(stamps)
                except T1SyncError:
                    if time.time() >= before_wall:
                        raise
                    gate.check()
                    time.sleep(.02)
                    continue
            state = self._joint_state() if mode == ActionInterface.JOINT.value else self._eef_state()
            gate.check()
            return (images, state), provenance

    def configure_policy_history(self, metadata, episode_id):
        """Subscribe only for a policy whose handshake requires real history."""
        self.close()
        requirement = metadata.get('observation_history')
        if requirement is None:
            return
        if requirement.get('protocol') != PROTOCOL or self.image_preprocess != 'raw':
            raise RuntimeError('policy camera history requires rgb_time_history_v1 and raw RGB transport')
        self._history = CameraHistory(episode_id=episode_id,
            frames=requirement.get('frames'), interval=requirement.get('interval_sec'))
        history = self._history
        for camera, topic in self.image_topics.items():
            def callback(msg, camera=camera):
                stamp = getattr(getattr(msg, 'header', None), 'stamp', None)
                stamp = float(stamp.to_sec()) if stamp is not None else None
                history.append(camera, bytes(msg.data), source_stamp=stamp)
            self._history_subscribers.append(self.rospy.Subscriber(
                topic, self.CompressedImage, callback, queue_size=4, buff_size=8*1024*1024))
        print('[client] policy requires six actual camera frames spaced20/30 physical seconds; '
              'only pre-observation episode history is padded', flush=True)

    def attach_policy_history(self, payload):
        if self._history is not None:
            if self._history_payload is None:
                raise RuntimeError('camera history was not captured with the current observation')
            payload['observation_history'] = self._history_payload
        return payload

    def close(self):
        for subscriber in self._history_subscribers:
            subscriber.unregister()
        self._history_subscribers = []
        self._history = None
        self._history_payload = None
        for subscriber in self._t1_subscribers:
            subscriber.unregister()
        self._t1_subscribers = []
        if self.t1_capture is not None:
            self.t1_capture.close()
            self.t1_capture = None
        self._t1_gate = None

    def _message(self, topic: str, message_type: Any) -> Any:
        try:
            return self.rospy.wait_for_message(topic, message_type, timeout=self.timeout)
        except Exception as exc:
            raise RuntimeError(f"timed out waiting for ROS topic {topic}") from exc

    def _images(self) -> dict[str, str]:
        if self._history is not None:
            images, self._history_payload = self._history.snapshot(
                lambda blob, camera: encode_camera_observation(blob, camera, 'raw'),
                timeout=self.timeout)
            return images
        if self.t1_capture is not None:
            rows = self.t1_capture.snapshot(timeout=self.timeout, check=self._t1_gate.check)
            return {name: encode_camera_observation(row['data'], name, self.image_preprocess)
                    for name, row in rows.items()}
        output: dict[str, str] = {}
        for name, topic in self.image_topics.items():
            msg = self._message(topic, self.CompressedImage)
            output[name] = encode_camera_observation(bytes(msg.data), name, self.image_preprocess)
        return output

    def _joint_state(self) -> list[float]:
        left = self._message("/puppet/joint_left", self.JointState)
        right = self._message("/puppet/joint_right", self.JointState)
        if len(left.position) < 7 or len(right.position) < 7:
            raise RuntimeError("Piper joint state must contain at least seven values per arm")
        raw = [float(v) for v in list(left.position[:7]) + list(right.position[:7])]
        corrected = list(raw)
        for index in (6, 13):
            corrected[index] = measured_gripper_metres(raw[index])
        self._joint_feedback = {'rawJoint14': raw, 'controlJoint14': corrected,
            'gripperZeroCorrectionsMetres': {side: corrected[index] - raw[index]
                for side, index in (('left', 6), ('right', 13))}}
        return corrected

    def _eef_state(self) -> list[float]:
        values: list[float] = []
        self._eef_feedback = {}
        for side, topic in (("left", "/puppet/end_pose_euler_left"), ("right", "/puppet/end_pose_euler_right")):
            msg = self._message(topic, self.PosCmd)
            corrected = measured_gripper_metres(float(msg.gripper))
            self._eef_feedback[side] = {'rawGripperMetres': float(msg.gripper),
                'controlGripperMetres': corrected, 'zeroCorrectionMetres': corrected - float(msg.gripper)}
            values.extend(
                [
                    float(msg.x),
                    float(msg.y),
                    float(msg.z),
                    *[float(v) for v in _euler_xyz_to_rot6d(np.array([msg.roll, msg.pitch, msg.yaw]))],
                    corrected / 0.08,
                ]
            )
        return values

    def feedback_evidence(self):
        return copy.deepcopy({'joint': getattr(self, '_joint_feedback', None),
                              'eef': getattr(self, '_eef_feedback', None)})

    def read_joint_state(self) -> list[float]:
        """Measured joints for the optional Piper IK seed/frame validation."""
        return self._joint_state()

    def read(self, mode: str) -> tuple[dict[str, str], list[float]]:
        images = self._images()
        state = self._joint_state() if mode == ActionInterface.JOINT.value else self._eef_state()
        return images, state


def _trace_path() -> Path:
    root = Path(os.environ.get("ROBOT_EVAL_PACKAGE", "."))
    root.mkdir(parents=True, exist_ok=True)
    return root / "client_trace.jsonl"


def _execution_record(publisher):
    publication = dict(publisher.publication) if publisher is not None else empty_publication()
    return {**publication, 'executed': bool(publication['commandPairPublished']),
            'executedMeaning': 'ROS command pair published; hardware execution/arrival not acknowledged'}


def _policy_response_metadata(response):
    """Keep server-reported provenance; absent legacy fields stay absent."""
    if not isinstance(response, dict):
        return None
    fields = ('type', 'representation', 'action_dim', 'episodeId', 'inferenceIndex',
              'chunkIndex', 'chunkLength', 'chunkRemaining', 'checkpoint', 'config_name',
              'model_name', 'num_inference_steps', 'action_space', 'action_units')
    return {key: copy.deepcopy(response[key]) for key in fields if key in response}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uri", required=True, help="OpenWAM websocket URI, e.g. ws://127.0.0.1:18848")
    parser.add_argument("--instruction", required=True, help="Exact per-rollout instruction sent verbatim")
    parser.add_argument("--execution-horizon", "--max-steps", type=int, default=1)
    parser.add_argument("--action-interface", choices=[i.value for i in ActionInterface], default="auto")
    parser.add_argument("--execute-actions", action="store_true", help="publish actions to Piper ROS topics")
    parser.add_argument("--dry-run", action="store_true", help="explicitly keep action publishing disabled (default)")
    parser.add_argument("--ros-timeout", type=float, default=2.0)
    parser.add_argument('--image-preprocess', choices=IMAGE_PREPROCESS_MODES, default='raw',
                        help='raw bytes (default), or audited OpenWAM RoboMIND LANCZOS RGB slots as PNG')
    parser.add_argument("--control-frequency", type=float, default=10.0,
                        help="maximum action publish rate in Hz (default: 10)")
    parser.add_argument('--chunk-playback', choices=('auto', 'step', 'interpolate', 'waypoints'), default='auto',
                        help='play complete joint/EEF chunks; waypoints requires factor 1 and zero blends, with no inserted targets')
    parser.add_argument('--chunk-interp-factor', type=int, default=5)
    parser.add_argument('--chunk-blend-steps', type=int, default=20)
    parser.add_argument('--chunk-execution-steps', type=int, default=None,
                        help='execute at most this many original waypoints per chunk, then observe and replan')
    parser.add_argument('--chunk-initial-blend-steps', type=int, default=None,
                        help='override blend substeps only for the first chunk; later chunks use --chunk-blend-steps')
    parser.add_argument('--eef-command-mode', choices=('native', 'joint-ik'), default='native',
                        help='EEF policy execution: native PosCmd or bounded Piper IK then joint interpolation')
    parser.add_argument('--eef-ik-max-position-error-m', type=float, default=.005,
                        help='explicit joint-IK position approximation budget in metres (default: 0.005); rotation cap stays 3 degrees')
    parser.add_argument('--playback-time-scale', type=float, default=1.,
                        help='slow chunk playback by this factor >=1; model action_dt stays unchanged')
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.execution_horizon <= 0:
        raise SystemExit("--execution-horizon must be positive")
    if args.execute_actions and args.dry_run:
        raise SystemExit("--execute-actions and --dry-run are mutually exclusive")
    if not np.isfinite(args.control_frequency) or args.control_frequency <= 0:
        raise SystemExit("--control-frequency must be positive and finite")
    if not np.isfinite(args.eef_ik_max_position_error_m) or args.eef_ik_max_position_error_m <= 0:
        raise SystemExit('--eef-ik-max-position-error-m must be positive and finite')
    if args.chunk_interp_factor < 1 or args.chunk_blend_steps < 0:
        raise SystemExit('chunk interpolation factor must be positive; blend steps must be nonnegative')
    if not np.isfinite(args.playback_time_scale) or args.playback_time_scale < 1:
        raise SystemExit('--playback-time-scale must be finite and >=1')
    if args.chunk_execution_steps is not None and args.chunk_execution_steps <= 0:
        raise SystemExit('--chunk-execution-steps must be positive')
    if args.chunk_initial_blend_steps is not None and args.chunk_initial_blend_steps < 0:
        raise SystemExit('--chunk-initial-blend-steps must be nonnegative')
    waypoint_only = (args.chunk_interp_factor == 1 and args.chunk_blend_steps == 0
                     and args.chunk_initial_blend_steps in (None, 0))
    if args.chunk_playback == 'waypoints' and not waypoint_only:
        raise SystemExit('waypoints playback requires --chunk-interp-factor 1, --chunk-blend-steps 0, '
                         'and --chunk-initial-blend-steps 0 (or omitted)')
    prefix_options = args.chunk_execution_steps is not None or args.chunk_initial_blend_steps is not None
    if prefix_options and args.chunk_playback == 'step':
        raise SystemExit('chunk prefix/initial blending options require complete chunk playback')
    started = time.monotonic()
    run_mode = "execute-actions" if args.execute_actions else "dry-run (no robot commands)"
    print(
        f"[client] starting mode={run_mode} max_steps={args.execution_horizon} "
        f"server={args.uri}; image_preprocess={args.image_preprocess}; "
        "waiting for ROS observations and policy handshake",
        flush=True,
    )
    # Importing/initializing ROS is intentionally deferred until after argument
    # validation, so --help and contract errors work on non-robot machines.
    reader = RosObservationReader(timeout=args.ros_timeout, image_preprocess=args.image_preprocess)
    reader.rospy.init_node("openwam_agilex_eval_client", anonymous=True, disable_signals=True)
    trace_path = _trace_path()
    instruction_hash = hashlib.sha256(args.instruction.encode("utf-8")).hexdigest()
    publisher = client = t1_gate = None
    mode = None
    step = 0
    state = None
    with trace_path.open("a", encoding="utf-8") as trace:
        try:
            publisher = RosActionPublisher(control_frequency_hz=args.control_frequency) if args.execute_actions else None
            client = OpenWAMAgilexClient(
                args.uri, action_interface=args.action_interface,
                publisher=publisher, execute_actions=args.execute_actions)
            mode = client.open()
            if publisher is not None:
                command_mode = 'joint' if mode == 'eef' and args.eef_command_mode == 'joint-ik' else mode
                try:
                    readiness = publisher.wait_for_connections(command_mode, timeout=8.)
                except DriverHealthError:
                    raise
                except Exception as exc:
                    trace.write(json.dumps({
                        'ts': time.time(), 'event': 'client_stopped',
                        'reason': 'command_connection_error', 'error': str(exc),
                        'interface': mode, 'commandInterface': command_mode,
                        **_execution_record(publisher),
                    }, ensure_ascii=False)+'\n')
                    trace.flush()
                    print(f'[client] stopped reason=command_connection_error error={exc} trace={trace_path}',
                          file=sys.stderr, flush=True)
                    return 3
                print(f'[client] command channels ready interface={command_mode}; {readiness}', flush=True)
            client.reset()
            metadata = getattr(client, 'server_metadata', {})
            if isinstance(metadata, dict) and metadata.get('observation_history') is not None:
                configure_history = getattr(reader, 'configure_policy_history', None)
                if not callable(configure_history):
                    raise RuntimeError('selected policy requires a timestamped camera-history reader')
                configure_history(metadata, client._chunk_episode)
            print(f"[client] policy ready interface={mode}", flush=True)
            bulk = getattr(client, 'supports_action_chunks', False) is True
            if prefix_options and not bulk:
                raise RuntimeError('chunk prefix/initial blending options require a complete chunk protocol')
            if args.playback_time_scale != 1 and (not bulk or args.chunk_playback == 'step'):
                raise RuntimeError('playback time scaling requires complete chunk playback')
            eef_joint_bridge = None
            if mode == 'eef' and args.eef_command_mode == 'joint-ik':
                if not bulk or args.chunk_playback == 'step':
                    raise RuntimeError('EEF joint IK requires complete chunk playback')
                from tools.agilex_eval_client.eef_joint_bridge import PiperEefJointBridge
                eef_joint_bridge = PiperEefJointBridge(
                    max_position_error_m=args.eef_ik_max_position_error_m)
                execution = 'joint waypoints without interpolation' if waypoint_only else 'joint interpolation'
                print(f'[client] EEF policy -> bounded Piper IK -> {execution}; '
                      f'position_error_cap={eef_joint_bridge.max_position_error_m * 1000:g}mm; '
                      'rotation_error_cap=3deg; model statistics unchanged; '
                      'target corrections recorded in chunk trace', flush=True)
            if args.chunk_playback in ('interpolate', 'waypoints') and not bulk:
                raise RuntimeError('complete chunk playback requires joint14_chunk_v1 or eef20_chunk_v1')
            initial_prediction = None
            t1_sync_dir = os.environ.get('ROBOT_EVAL_T1_SYNC_DIR')
            if t1_sync_dir:
                if not bulk or args.chunk_playback == 'step':
                    raise RuntimeError('T1 synchronized observation requires complete chunk playback')
                from tools.agilex_eval_client.t1_observation import T1StartGate
                t1_gate = T1StartGate(t1_sync_dir)
                prepare = lambda: t1_gate.prepare(reader, mode, metadata, client, args.instruction,
                                                   measured_joints=eef_joint_bridge is not None)
                initial_prediction = publisher.run_checked(prepare) if publisher is not None else prepare()
            else:
                print('[client] requesting first action', flush=True)
            if bulk and args.chunk_playback != 'step':
                from tools.agilex_eval_client.chunk_playback import execute_chunked_rollout
                command_trace_path = trace_path.with_name('client_command_trace.jsonl')
                playback_description = ('local chunk waypoints (no interpolation)' if waypoint_only
                                        else 'local chunk interpolation')
                print(f'[client] {playback_description} factor={args.chunk_interp_factor} '
                      f'boundary_blend_substeps={args.chunk_blend_steps}; '
                      f'initial_blend_substeps={args.chunk_initial_blend_steps if args.chunk_initial_blend_steps is not None else args.chunk_blend_steps}; '
                      f'execute_prefix={args.chunk_execution_steps if args.chunk_execution_steps is not None else "full"}; '
                      f'waypoints={args.control_frequency}Hz; '
                      f'playback_time_scale={args.playback_time_scale}; '
                      f'command_rate={args.control_frequency * args.chunk_interp_factor / args.playback_time_scale}Hz', flush=True)
                chunk_trace_path = trace_path.with_name('client_chunk_trace.jsonl')
                with command_trace_path.open('a', encoding='utf-8') as command_trace, \
                        chunk_trace_path.open('a', encoding='utf-8') as chunk_trace:
                    count = execute_chunked_rollout(
                        client, reader, publisher, trace, command_trace, instruction=args.instruction,
                        max_steps=args.execution_horizon, control_frequency=args.control_frequency,
                        interp_factor=args.chunk_interp_factor, blend_steps=args.chunk_blend_steps,
                        chunk_trace=chunk_trace, eef_joint_bridge=eef_joint_bridge,
                        time_scale=args.playback_time_scale,
                        execution_steps=args.chunk_execution_steps,
                        initial_blend_steps=args.chunk_initial_blend_steps,
                        initial_observation_prediction=initial_prediction)
                print(f'[client] completed reason=max_steps steps={count} mode={run_mode} '
                      f'trace={trace_path} commands={command_trace_path}', flush=True)
                return 0
            for step in range(args.execution_horizon):
                state = None
                client.last_action = None
                client.last_response = None
                if publisher is not None:
                    publisher.publication = empty_publication()
                    images, state = publisher.run_checked(lambda: reader.read(mode))
                else:
                    images, state = reader.read(mode)
                payload = build_payload(
                    head=images["head"],
                    left_wrist=images["left_wrist"],
                    right_wrist=images["right_wrist"],
                    prompt=args.instruction,
                    state=state,
                )
                payload = augment_policy_payload(reader, payload)
                result = client.predict(payload)
                action = result.get("action")
                record = {
                    "ts": time.time(),
                    "step": step,
                    "uri": args.uri,
                    "interface": mode,
                    "instruction": args.instruction,
                    "instructionSha256": instruction_hash,
                    "actionDim": len(action) if isinstance(action, list) else None,
                    "action": action,
                    "state": state,
                    "observationFeedback": reader.feedback_evidence(),
                    "inferenceMetadata": result.get("inferenceMetadata"),
                    "policyResponse": _policy_response_metadata(result),
                    **_execution_record(publisher),
                }
                trace.write(json.dumps(record, ensure_ascii=False) + "\n")
                trace.flush()
                completed = step + 1
                if completed == 1 or completed % 10 == 0 or completed == args.execution_horizon:
                    print(
                        f"[client] progress step={completed}/{args.execution_horizon} "
                        f"interface={mode} commandPublished={str(record['commandPublished']).lower()} "
                        f"feedbackAcknowledged=unknown "
                        f"elapsed={time.monotonic() - started:.1f}s",
                        flush=True,
                    )
        except DriverHealthError as exc:
            if getattr(exc, 'trace_recorded', False):
                print(f'[client] stopped reason=driver_health_interlock error={exc} trace={trace_path}',
                      file=sys.stderr, flush=True)
                return 2
            response = getattr(client, 'last_response', None) if client is not None else None
            record = {
                'ts': time.time(), 'event': 'client_stopped', 'reason': 'driver_health_interlock',
                'error': str(exc), 'step': step, 'uri': args.uri, 'interface': mode,
                'instruction': args.instruction, 'instructionSha256': instruction_hash,
                'action': client.last_action if client is not None else None, 'state': state,
                'policyResponse': _policy_response_metadata(response),
                'inferenceMetadata': response.get('inferenceMetadata') if isinstance(response, dict) else None,
                **_execution_record(publisher),
            }
            trace.write(json.dumps(record, ensure_ascii=False) + '\n')
            trace.flush()
            print(f"[client] stopped reason=driver_health_interlock error={exc} trace={trace_path}",
                  file=sys.stderr, flush=True)
            return 2
        except Exception as exc:
            if not getattr(exc, 'trace_recorded', False):
                raise
            # Whole-chunk planning failures already have their complete model
            # output and diagnostic reason on disk. Keep the UI log actionable.
            print(f'[client] stopped reason=chunk_playback_error error={exc} trace={trace_path}',
                  file=sys.stderr, flush=True)
            return 3
        finally:
            if publisher is not None:
                publisher.close()
            if t1_gate is not None:
                t1_gate.close()
            if client is not None:
                client.close()
            close_reader = getattr(reader, 'close', None)
            if callable(close_reader):
                close_reader()
    print(
        f"[client] completed reason=max_steps steps={args.execution_horizon} "
        f"mode={run_mode} trace={trace_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
