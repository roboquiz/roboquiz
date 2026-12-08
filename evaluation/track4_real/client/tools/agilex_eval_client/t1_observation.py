"""T1 startup synchronization and continuously sampled camera evidence.

This module never publishes actions or claims that buffered images are model
memory. The existing policy interface determines which observations it consumes.
Display events describe a submitted UI update, not a measured physical flip.
"""
from __future__ import annotations

from collections import deque
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import threading
import time
import uuid


PROTOCOL = "t1_start_sync_v1"
CAMERAS = ("head", "left_wrist", "right_wrist")


class T1SyncError(RuntimeError):
    pass


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
        raise T1SyncError(f"T1 {name} must be positive and finite")
    return float(value)


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(str(temporary), str(path))


def temporal_capability(metadata, sequence_duration):
    history = metadata.get("observation_history") or {}
    frames, interval = history.get("frames"), history.get("interval_sec")
    native_history = (type(frames) is int and frames > 1 and isinstance(interval, (float, int))
                      and not isinstance(interval, bool) and math.isfinite(interval) and interval > 0)
    window = (frames - 1) * float(interval) if native_history else 0.0
    return {
        "mode": "native_time_history" if native_history else "current_frame_only",
        "protocol": history.get("protocol") if native_history else None,
        "nativeHistoryFrames": frames if native_history else 1,
        "nativeHistoryWindowSec": window,
        "sequenceDurationSec": sequence_duration,
        "sequenceFitsNativeWindow": bool(native_history and window >= sequence_duration),
        "fullSequenceModelConsumptionVerified": False,
        "continuousCaptureIsModelMemory": False,
    }


class T1CameraCapture:
    """Bounded real-frame cache plus a 10 Hz/camera timestamp and hash journal."""
    def __init__(self, trace_path, *, clock=time.monotonic, wall=time.time, freshness=.75,
                 sample_hz=10.0, max_frames=64):
        self.clock, self.wall = clock, wall
        self.freshness = _positive(freshness, "camera freshness")
        self.sample_period = 1.0 / _positive(sample_hz, "camera sample rate")
        self.rows = {camera: deque(maxlen=max_frames) for camera in CAMERAS}
        self.last_journal = {camera: -math.inf for camera in CAMERAS}
        self.lock = threading.Lock()
        self.closed, self.error = False, None
        self.trace = Path(trace_path).open("a", encoding="utf-8", buffering=1)

    def append(self, camera, data, *, source_stamp, received_wall=None, received_monotonic=None):
        if camera not in self.rows:
            raise T1SyncError("T1 unknown camera")
        received_wall = self.wall() if received_wall is None else float(received_wall)
        received_monotonic = self.clock() if received_monotonic is None else float(received_monotonic)
        with self.lock:
            if self.closed:
                return
            try:
                source_stamp = _positive(source_stamp, "camera source timestamp")
                if not data or not math.isfinite(received_wall) or not math.isfinite(received_monotonic):
                    raise T1SyncError("T1 camera frame is empty or has invalid arrival timestamps")
                # ROS camera timestamps must share the host wall-clock domain.
                # Reject delayed packets and timestamp domains we cannot audit.
                if not -.1 <= received_wall - source_stamp <= self.freshness:
                    raise T1SyncError(f"T1 {camera} source timestamp is stale or not in host time")
                rows = self.rows[camera]
                if rows and (source_stamp <= rows[-1]["sourceStampSec"]
                             or received_monotonic <= rows[-1]["captureMonotonicSec"]):
                    return
                row = {"camera": camera, "sourceStampSec": source_stamp,
                       "captureWallTimeSec": received_wall, "captureMonotonicSec": received_monotonic,
                       "data": bytes(data)}
                rows.append(row)
                if received_monotonic - self.last_journal[camera] >= self.sample_period - 1e-8:
                    self.last_journal[camera] = received_monotonic
                    record = self.provenance(row)
                    record.update(event="camera_frame_captured", modelConsumed=False,
                                  source="actual_ROS_CompressedImage", captureOnly=True)
                    self.trace.write(json.dumps(record, allow_nan=False) + "\n")
            except Exception as exc:
                # A bad callback cannot disappear into rospy's logging only.
                self.error = str(exc)

    @staticmethod
    def provenance(row):
        return {**{k: v for k, v in row.items() if k != "data"},
                "compressedImageSha256": hashlib.sha256(row["data"]).hexdigest(),
                "compressedImageBytes": len(row["data"])}

    def snapshot(self, *, timeout=2.0, after_wall=None, before_wall=None,
                 check=lambda: None, sleep=time.sleep):
        deadline = self.clock() + timeout
        while True:
            check()
            now = self.clock()
            with self.lock:
                if self.closed:
                    raise T1SyncError("T1 camera capture closed")
                if self.error:
                    raise T1SyncError(self.error)
                selected = {}
                for camera, rows in self.rows.items():
                    row = next((r for r in reversed(rows)
                                if (after_wall is None or r["sourceStampSec"] >= after_wall)
                                and (before_wall is None or r["sourceStampSec"] < before_wall)
                                and (after_wall is None or r["captureWallTimeSec"] >= after_wall)
                                and (before_wall is None or r["captureWallTimeSec"] < before_wall)
                                and now-r["captureMonotonicSec"] <= self.freshness), None)
                    if row is not None:
                        selected[camera] = row.copy()
                if len(selected) == len(CAMERAS):
                    return selected
            if now >= deadline or (before_wall is not None and self.wall() >= before_wall):
                raise T1SyncError("T1 three fresh camera frames were not captured inside the required display window")
            sleep(min(.02, max(0., deadline-now)))

    def close(self):
        with self.lock:
            if not self.closed:
                self.closed = True
                self.trace.close()

    def provenance_for_stamps(self, stamps):
        """Locate the actual compressed source used by native history's last slot."""
        result = {}
        with self.lock:
            for camera, stamp in stamps.items():
                row = next((r for r in reversed(self.rows[camera])
                            if abs(r["sourceStampSec"] - stamp) < 1e-8), None)
                if row is None:
                    raise T1SyncError(f"T1 {camera} history source has not reached capture journal")
                result[camera] = self.provenance(row)
        return result


class T1StartGate:
    def __init__(self, directory, *, clock=time.monotonic, wall=time.time, sleep=time.sleep,
                 parent_alive=None):
        self.directory = Path(directory)
        self.clock, self.wall, self.sleep = clock, wall, sleep
        self.closed = False
        self.parent_alive = parent_alive or self._parent_alive
        try:
            self.session = json.loads((self.directory / "session.json").read_text())
        except (OSError, ValueError) as exc:
            raise T1SyncError(f"T1 session descriptor unavailable: {exc}") from exc
        if self.session.get("protocol") != PROTOCOL:
            raise T1SyncError("T1 unsupported sync protocol")
        if any(not isinstance(self.session.get(k), str) or not self.session[k] for k in ("sessionId", "nonce")):
            raise T1SyncError("T1 missing session identity")
        if type(self.session.get("parentPid")) is not int or self.session["parentPid"] <= 1:
            raise T1SyncError("T1 invalid orchestrator PID")
        self.timeout = _positive(self.session.get("timeoutSec"), "ready timeout")
        self.color_duration = _positive(self.session.get("colorDurationSec"), "color duration")
        self.sequence_duration = _positive(self.session.get("sequenceDurationSec"), "sequence duration")
        self.color_count = self.session.get("colorCount")
        if type(self.color_count) is not int or self.color_count < 1:
            raise T1SyncError("T1 color count must be a positive integer")
        if self.session.get("policyMode") != "per_color_inference_gated":
            raise T1SyncError("T1 unsupported observation policy mode")
        self.events_path = Path(str(self.session.get("displayEventsPath", "")))
        if not self.events_path.is_absolute():
            raise T1SyncError("T1 display events path must be absolute")

    @staticmethod
    def _parent_alive(pid):
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    @property
    def identity(self):
        return {k: self.session[k] for k in ("protocol", "sessionId", "nonce")}

    def _validate_identity(self, document, *, display=False):
        keys = ("sessionId", "nonce") if display else ("protocol", "sessionId", "nonce")
        if not isinstance(document, dict) or any(document.get(k) != self.session[k] for k in keys):
            raise T1SyncError("T1 sync record belongs to another session")

    def check(self):
        if self.closed or not self.parent_alive(self.session["parentPid"]):
            raise T1SyncError("T1 startup cancelled: orchestrator exited or gate closed")
        path = self.directory / "cancel.json"
        if path.exists():
            try:
                self._validate_identity(json.loads(path.read_text()))
            except (OSError, ValueError) as exc:
                raise T1SyncError("T1 cancel record is unreadable") from exc
            raise T1SyncError("T1 startup cancelled by orchestrator")

    def write(self, filename, fields):
        self.check()
        value = {**fields, **self.identity, "wallTimeSec": self.wall(), "monotonicTimeSec": self.clock()}
        atomic_json(self.directory / filename, value)
        return value

    def wait_record(self, filename):
        deadline = self.clock() + self.timeout
        while True:
            self.check()
            path = self.directory / filename
            if path.exists():
                try:
                    document = json.loads(path.read_text())
                except (OSError, ValueError) as exc:
                    raise T1SyncError(f"T1 invalid {filename}: {exc}") from exc
                self._validate_identity(document)
                self.check()
                return document
            if self.clock() >= deadline:
                raise T1SyncError(f"T1 timeout waiting for {filename}")
            self.sleep(.02)

    def wait_display(self, index):
        deadline = self.clock() + self.timeout
        while True:
            self.check()
            try:
                lines = self.events_path.read_text().splitlines(keepends=True)
            except FileNotFoundError:
                lines = []
            for line in lines:
                if not line.endswith("\n"):
                    continue  # Writer may still be appending its last event.
                try:
                    event = json.loads(line)
                except ValueError as exc:
                    raise T1SyncError("T1 malformed display event") from exc
                if event.get("type") in ("player_error", "player_closed"):
                    self._validate_identity(event, display=True)
                    raise T1SyncError(f"T1 player stopped before expected display index {index}")
                if event.get("type") == "display_submitted" and event.get("index") == index:
                    self._validate_identity(event, display=True)
                    expected_phase = "black" if index == self.color_count else "color"
                    if event.get("phase") != expected_phase:
                        raise T1SyncError("T1 display phase differs from its sequence index")
                    shown = _positive(event.get("wallTimeSec"), "display timestamp")
                    if shown > self.wall() + .1 or self.wall() >= shown + self.timeout:
                        raise T1SyncError("T1 display event is stale or in the future")
                    return event
            if self.clock() >= deadline:
                raise T1SyncError(f"T1 timeout waiting for displayed index {index}")
            self.sleep(.02)

    def prepare(self, reader, mode, metadata, client, instruction, *, measured_joints=False):
        """Consume every displayed color; retain only the final chunk for execution.

        Earlier complete chunks are observation-only, with their raw actions
        archived. They are never published, never counted as execution steps,
        and never treated as persistent visual memory in a stateless policy.
        """
        from benchmarks.utils.client import build_payload
        from .image_history import augment_policy_payload

        reader.start_t1_capture(self)
        reader.read(mode)  # Prime actual camera decode and current state before lights.
        prime = reader.t1_capture.snapshot(timeout=reader.timeout, check=self.check, sleep=self.sleep)
        capability = temporal_capability(metadata, self.sequence_duration)
        self.write("client_ready.json", {
            "kind": "client_ready", "cameraFrames": {k: reader.t1_capture.provenance(v) for k, v in prime.items()},
            "temporalCapability": capability, "policyHandshakeComplete": True,
            "modelObservationSent": False, "commandPublished": False,
        })
        print("[client] T1 phase=observe executed_steps=0; 相机与策略已就绪，等待亮灯；"
              "观察阶段只记录推理，不执行动作，不占执行步数", flush=True)
        final_prediction = None
        summaries = []
        instruction_hash = hashlib.sha256(instruction.encode()).hexdigest()
        inference_path = self.directory.parent / "t1_observation_inferences.jsonl"
        print(f"[client] T1 观察阶段完整推理记录：{inference_path}", flush=True)
        with inference_path.open("a", encoding="utf-8", buffering=1) as journal:
            for index in range(self.color_count):
                event = self.wait_display(index)
                color = event.get("color", "unknown")
                # The player holds this color until our acknowledgement, with
                # colorDurationSec as its minimum duration, not a blind timer.
                after = event["wallTimeSec"] + .15
                before = event["wallTimeSec"] + self.timeout
                (images, state), provenance = reader.capture_first_t1_observation(mode, after, before, self)
                joints = reader.read_joint_state() if measured_joints else None
                feedback_evidence = getattr(reader, 'feedback_evidence', lambda: None)()
                observed_at = self.wall()
                payload = build_payload(head=images["head"], left_wrist=images["left_wrist"],
                                        right_wrist=images["right_wrist"], prompt=instruction, state=state)
                payload = augment_policy_payload(reader, payload)
                self.check()
                started = self.clock()
                print(f"[client] T1 phase=observe color={index+1}/{self.color_count} "
                      f"value={color}; 已采集本色图像，等待模型推理；未执行动作", flush=True)
                response = client.predict_chunk(payload)
                duration = self.clock() - started
                self.check()
                retained = index == self.color_count - 1
                frame_inputs = {camera: {**provenance[camera],
                    "modelImageEncodingSha256": hashlib.sha256(images[camera].encode()).hexdigest()}
                    for camera in CAMERAS}
                summary = {"index": index, "observationCapturedAt": observed_at,
                           "requestDurationSec": duration, "modelConsumed": True,
                           "inferenceIndex": response.get("inferenceIndex"),
                           "cameraFrames": frame_inputs, "lastChunkRetained": retained}
                record = {**summary, **self.identity, "event": "color_observation_inferred",
                          "wallTimeSec": self.wall(), "displayEvent": event,
                          "instructionSha256": instruction_hash, "state": state,
                          "measuredJoints": joints, "response": response,
                          "observationFeedback": feedback_evidence,
                          "observationOnly": not retained, "commandPublished": False,
                          "temporalCapability": capability,
                          "modelConsumedMeaning": "native inference completed for these images; cross-color memory not implied"}
                journal.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                journal.flush()
                if index == 0:
                    self.write("first_frame_ready.json", {
                        "kind": "first_frame_ready", "firstDisplayEvent": event,
                        "firstFrameSourceStamps": {k: v["sourceStampSec"] for k, v in provenance.items()},
                        "cameraFrames": frame_inputs, "temporalCapability": capability,
                        "modelObservationSent": True, "nativeInferenceCompleted": True,
                        "commandPublished": False,
                    })
                self.write(f"color_{index:04d}_ack.json", {
                    "index": index, "status": "ok", "nativeInferenceCompleted": True,
                    "observationCapturedAt": observed_at, "requestDurationSec": duration,
                    "inferenceIndex": response.get("inferenceIndex"), "commandPublished": False,
                })
                summaries.append(summary)
                if retained:
                    final_prediction = {"images": images, "state": state,
                                        "measuredJoints": joints, "response": copy.deepcopy(response),
                                        "observationFeedback": feedback_evidence,
                                        "observedAt": observed_at, "requestDurationSec": duration,
                                        "t1ObservationColorIndex": index}
                disposition = "末色 chunk 已保留，等待黑屏和执行许可" if retained else "本色 chunk 仅留档，不执行"
                print(f"[client] T1 phase=observe color={index+1}/{self.color_count} "
                      f"value={color} predicted_steps={len(response['actions'])} "
                      f"executed_steps=0 inference_sec={duration:.3f}; "
                      f"推理结果已记录，未执行动作；{disposition}", flush=True)
        black = self.wait_display(self.color_count)
        self.write("observation_complete.json", {
            "kind": "observation_complete", "completedColorCount": self.color_count,
            "observationOnlyChunks": self.color_count - 1, "lastChunkRetained": True,
            "finalBlackConfirmed": True, "lastDisplayEvent": black,
            "temporalCapability": capability, "colorInferences": summaries,
            "commandPublished": False,
            "blackConfirmationMeaning": "UI black update submitted; not a measured physical display flip",
        })
        permit = self.wait_record("execute.json")
        if permit.get("kind") != "execute_permit":
            raise T1SyncError("T1 invalid execute permit kind")
        self.check()
        print("[client] T1 观察结束，末黑已提交，执行许可已收到；"
              "观察阶段执行步数为 0，即将从末色保留 chunk 开始执行", flush=True)
        return final_prediction

    def close(self):
        self.closed = True
