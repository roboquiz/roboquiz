#!/usr/bin/env python3
"""ROS 2 camera health and owned rosbag recording adapters for Tianyi."""

from __future__ import annotations

import copy
import os
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from tools.songling_eval_orchestrator.core import EvalError, RosBridge


class TianyiRosBridge:
    """Read-only ROS 2 camera bridge; it never starts or stops robot services."""

    def __init__(self, config: Dict[str, Any]):
        self.config = copy.deepcopy(config)
        self.condition = threading.Condition()
        self.frames: Dict[str, Dict[str, Any]] = {
            name: {"data": None, "sequence": 0, "received": 0.0, "stamp": None}
            for name in ("front", "left", "right", "reset")
        }
        self.started = False
        self._preview_lock = threading.Lock()
        self._preview_cache: Dict[str, Dict[str, Any]] = {}
        self.error: Optional[str] = None
        self.node = None
        self.executor = None
        self.thread: Optional[threading.Thread] = None
        self.subscriptions: List[Any] = []

    def start(self) -> None:
        if self.started:
            return
        try:
            import rclpy
            from rclpy.executors import SingleThreadedExecutor
            from rclpy.node import Node
            from rclpy.qos import qos_profile_sensor_data
            from sensor_msgs.msg import CompressedImage

            if not rclpy.ok():
                rclpy.init(args=None)
            self.node = Node("tianyi_eval_orchestrator")
            topics_seen = set()
            for topic in (
                self.config["cameras"][name]
                for name in ("front", "left", "right", "reset")
            ):
                if topic in topics_seen:
                    continue
                topics_seen.add(topic)

                def callback(message, topic_name=topic):
                    stamp = None
                    try:
                        stamp = {
                            "secs": int(message.header.stamp.sec),
                            "nsecs": int(message.header.stamp.nanosec),
                        }
                    except Exception:
                        pass
                    with self.condition:
                        for camera_name in ("front", "left", "right", "reset"):
                            if self.config["cameras"][camera_name] == topic_name:
                                state = self.frames[camera_name]
                                state["data"] = bytes(message.data)
                                state["sequence"] += 1
                                state["received"] = time.monotonic()
                                state["stamp"] = stamp
                        self.condition.notify_all()

                self.subscriptions.append(
                    self.node.create_subscription(
                        CompressedImage,
                        topic,
                        callback,
                        qos_profile_sensor_data,
                    )
                )
            self.executor = SingleThreadedExecutor()
            self.executor.add_node(self.node)
            self.thread = threading.Thread(
                target=self.executor.spin,
                daemon=True,
                name="tianyi-ros2-spin",
            )
            self.thread.start()
            self.started = True
        except Exception as exc:
            self.error = str(exc)

    def topic_published(self, topic: str) -> bool:
        if self.node is None:
            return False
        try:
            return any(name == topic for name, _types in self.node.get_topic_names_and_types())
        except Exception:
            return False

    def status(self) -> Dict[str, Any]:
        now = time.monotonic()
        with self.condition:
            cameras = {
                name: {
                    "active": bool(state["received"] and now - state["received"] < 2.5),
                    "ageSec": round(now - state["received"], 3)
                    if state["received"]
                    else None,
                    "sequence": state["sequence"],
                    "stamp": state["stamp"],
                    "topic": self.config["cameras"][name],
                }
                for name, state in self.frames.items()
            }
        joints = {}
        for side in ("left", "right"):
            topic = self.config["robotTopics"][f"{side}Joint"]
            joints[side] = {
                "active": bool(topic and self.topic_published(topic)),
                "ageSec": None,
                "topic": topic,
            }
        return {
            "started": self.started,
            "error": self.error,
            "cameras": cameras,
            "joints": joints,
            "resetCameraIndependent": bool(
                self.config["cameras"].get("resetCameraIndependent", False)
            ),
        }

    def now_stamp(self) -> Optional[Dict[str, int]]:
        if self.node is None:
            return None
        try:
            nanoseconds = int(self.node.get_clock().now().nanoseconds)
            return {
                "secs": nanoseconds // 1_000_000_000,
                "nsecs": nanoseconds % 1_000_000_000,
            }
        except Exception:
            return None

    def snapshot(self, name: str) -> bytes:
        return RosBridge.snapshot(self, name)

    def stream(self, name: str):
        if name not in self.frames:
            raise KeyError(name)
        last_sequence = -1
        while True:
            with self.condition:
                state = self.frames[name]
                self.condition.wait_for(
                    lambda: state["sequence"] != last_sequence,
                    timeout=2.0,
                )
                if state["data"] is None or state["sequence"] == last_sequence:
                    continue
                data = state["data"]
                last_sequence = state["sequence"]
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Cache-Control: no-store\r\n\r\n"
                + data
                + b"\r\n"
            )


class Ros2BagCollectionServer:
    """DCS-compatible adapter that owns exactly one local `ros2 bag record` process."""

    def __init__(
        self,
        _config: Dict[str, Any],
        *,
        ros2_executable: str = "ros2",
        stop_timeout_sec: float = 30.0,
    ):
        self.ros2_executable = ros2_executable
        self.stop_timeout_sec = stop_timeout_sec
        self.lock = threading.RLock()
        self.process: Optional[subprocess.Popen] = None
        self.package_dir: Optional[Path] = None
        self.raw_dir: Optional[Path] = None
        self.output_dir: Optional[Path] = None
        self.marker: Optional[Path] = None
        self.log_path: Optional[Path] = None
        self.log_handle = None
        self.completed_count = 0
        self.record_all_topics = False
        self.required_topics: List[str] = []
        self.action_topics: List[str] = []
        self.action_contract_verified = False

    def set_url(self, _url: str) -> None:
        return None

    @staticmethod
    def _profile(profile_path: Path) -> Dict[str, Any]:
        profile = yaml.safe_load(profile_path.read_text(encoding="utf-8"))
        groups = profile.get("topics") if isinstance(profile, dict) else None
        if not isinstance(groups, dict):
            raise ValueError("recording profile must contain a topics mapping")
        topics: List[str] = []
        for values in groups.values():
            if not isinstance(values, list):
                raise ValueError("each recording topic group must be a list")
            for topic in values:
                topic_text = str(topic).strip()
                if topic_text and topic_text not in topics:
                    topics.append(topic_text)
        if not topics:
            raise ValueError("recording profile contains no topics")
        required_topics = profile.get("required_topics", [])
        if not isinstance(required_topics, list) or not all(
            isinstance(topic, str) and topic.startswith("/")
            for topic in required_topics
        ):
            raise ValueError("required_topics must be an array of absolute ROS2 topics")
        return {
            "recordAllTopics": bool(profile.get("record_all_topics", False)),
            "topics": topics,
            "requiredTopics": list(dict.fromkeys(required_topics)),
        }

    @staticmethod
    def _metadata_topics(metadata_path: Path) -> List[str]:
        try:
            metadata = yaml.safe_load(metadata_path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            return []
        if not isinstance(metadata, dict):
            return []
        information = metadata.get("rosbag2_bagfile_information", metadata)
        if not isinstance(information, dict):
            return []
        entries = information.get("topics_with_message_count", [])
        if not isinstance(entries, list):
            return []
        topics = []
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            topic_metadata = entry.get("topic_metadata", entry)
            if not isinstance(topic_metadata, dict):
                continue
            name = str(topic_metadata.get("name", "")).strip()
            if name and name not in topics:
                topics.append(name)
        return topics

    @staticmethod
    def _evidence_status(
        recorded_topics: List[str],
        required_topics: List[str],
        action_topics: List[str],
        action_contract_verified: bool,
    ) -> Dict[str, Any]:
        missing_required_topics = [
            topic for topic in required_topics if topic not in recorded_topics
        ]
        missing_action_topics = [
            topic for topic in action_topics if topic not in recorded_topics
        ]
        camera_evidence_validated = not [
            topic
            for topic in required_topics
            if topic not in action_topics and topic not in recorded_topics
        ]
        action_evidence_verified = bool(
            action_contract_verified
            and action_topics
            and not missing_action_topics
        )
        return {
            "missing_required_topics": missing_required_topics,
            "missing_action_topics": missing_action_topics,
            "camera_evidence_validated": camera_evidence_validated,
            "action_evidence_verified": action_evidence_verified,
        }

    def status(self) -> Dict[str, Any]:
        with self.lock:
            owned = self.process is not None
            running = owned and self.process.poll() is None
            return {
                "is_collecting": owned,
                "process_alive": running,
                "current_task": (
                    {
                        "full_path": str(self.raw_dir),
                        "task_name": self.package_dir.name if self.package_dir else None,
                    }
                    if owned and self.raw_dir
                    else None
                ),
                "is_converting": False,
                "mcap_queue": {
                    "queue_size": 0,
                    "current_task": None,
                    "completed_count": self.completed_count,
                    "failed_count": 0,
                },
            }

    def prerequisites(self) -> Dict[str, Any]:
        return {
            "success": True,
            "managed": False,
            "message": "Tianyi ROS 2 services are externally managed",
            "status": {},
        }

    def start_prerequisite(self, _service: str) -> Dict[str, Any]:
        raise EvalError(
            "Tianyi ROS 2 基础服务由机器人系统管理，本工具拒绝重复启动",
            409,
            "external_ros2_services",
        )

    def prerequisite_logs(self, _service: Optional[str] = None) -> Dict[str, Any]:
        text = ""
        if self.log_path and self.log_path.is_file():
            text = self.log_path.read_text(encoding="utf-8", errors="replace")[-20000:]
        return {"managed": False, "rosbagLog": text}

    def start_recording(
        self,
        output_path: Path,
        runtime_config: Dict[str, Any],
    ) -> Dict[str, Any]:
        with self.lock:
            if self.process is not None:
                raise RuntimeError("an owned ros2 bag session has not been stopped")
            package_dir = Path(output_path).expanduser().resolve()
            raw_dir = package_dir / "raw"
            output_dir = raw_dir / "ros2_bag"
            if output_dir.exists():
                raise RuntimeError(f"ros2 bag output already exists: {output_dir}")
            raw_dir.mkdir(parents=True, exist_ok=True)
            profile_path = Path(
                runtime_config["collectionServer"]["recordingConfig"]
            ).expanduser()
            profile = self._profile(profile_path)
            tianyi_recording = runtime_config.get("tianyiRecording", {})
            record_all_topics = bool(
                profile["recordAllTopics"]
                and tianyi_recording.get("recordAllTopics", True)
            )
            action_topics = list(
                dict.fromkeys(tianyi_recording.get("actionTopics", []))
            )
            action_contract_verified = bool(
                tianyi_recording.get("actionContractVerified", False)
            )
            required_topics = list(profile["requiredTopics"])
            if action_contract_verified:
                required_topics.extend(
                    topic for topic in action_topics if topic not in required_topics
                )
            marker = raw_dir / "tianyi_ros2_bag.active"
            log_path = package_dir / "ros2_bag.log"
            log_handle = log_path.open("ab", buffering=0)
            command = [
                self.ros2_executable,
                "bag",
                "record",
                "--storage",
                "mcap",
                "--output",
                str(output_dir),
            ]
            if record_all_topics:
                command.append("--all")
            else:
                command.extend(
                    [
                        *profile["topics"],
                        *(
                            topic
                            for topic in action_topics
                            if topic not in profile["topics"]
                        ),
                    ]
                )
            try:
                process = subprocess.Popen(
                    command,
                    cwd=str(package_dir),
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                deadline = time.monotonic() + 1.5
                while time.monotonic() < deadline:
                    returncode = process.poll()
                    if returncode is not None:
                        raise RuntimeError(
                            f"ros2 bag record exited during startup with code {returncode}"
                        )
                    if time.monotonic() + 0.1 >= deadline:
                        break
                    time.sleep(0.1)
                marker.write_text(
                    f"pid={process.pid}\noutput={output_dir}\n",
                    encoding="utf-8",
                )
            except Exception:
                log_handle.close()
                marker.unlink(missing_ok=True)
                raise
            self.process = process
            self.package_dir = package_dir
            self.raw_dir = raw_dir
            self.output_dir = output_dir
            self.marker = marker
            self.log_path = log_path
            self.log_handle = log_handle
            self.record_all_topics = record_all_topics
            self.required_topics = required_topics
            self.action_topics = action_topics
            self.action_contract_verified = action_contract_verified
            return {
                "success": True,
                "provider": "local_ros2_bag_all_topics",
                "bag_path": str(marker),
                "output_path": str(output_dir),
                "pid": process.pid,
                "recordAllTopics": record_all_topics,
                "configuredTopics": profile["topics"],
                "requiredTopics": required_topics,
                "actionContractVerified": action_contract_verified,
            }

    def stop_recording(self) -> Dict[str, Any]:
        with self.lock:
            process = self.process
            if process is None:
                raise RuntimeError("no owned ros2 bag recording is active")
            already_exited = process.poll() is not None
            if not already_exited:
                try:
                    os.killpg(process.pid, signal.SIGINT)
                except ProcessLookupError:
                    process.poll()
                    already_exited = True
        if already_exited:
            returncode = int(process.returncode)
        else:
            try:
                returncode = process.wait(timeout=self.stop_timeout_sec)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    returncode = process.wait(timeout=5.0)
                except subprocess.TimeoutExpired as exc:
                    raise RuntimeError("owned ros2 bag process did not stop") from exc

        with self.lock:
            marker = self.marker
            output_dir = self.output_dir
            if marker:
                marker.unlink(missing_ok=True)
            if self.log_handle:
                self.log_handle.close()
            mcap_files = (
                [path for path in output_dir.rglob("*.mcap") if path.stat().st_size > 0]
                if output_dir and output_dir.is_dir()
                else []
            )
            metadata = output_dir / "metadata.yaml" if output_dir else None
            recorded_topics = (
                self._metadata_topics(metadata)
                if metadata and metadata.is_file()
                else []
            )
            evidence = self._evidence_status(
                recorded_topics,
                self.required_topics,
                self.action_topics,
                self.action_contract_verified,
            )
            camera_evidence_validated = bool(
                metadata
                and metadata.is_file()
                and evidence["camera_evidence_validated"]
            )
            action_evidence_verified = evidence["action_evidence_verified"]
            validation_passed = bool(
                returncode == 0
                and metadata
                and metadata.is_file()
                and mcap_files
                and not evidence["missing_required_topics"]
                and action_evidence_verified
            )
            response = {
                "success": True,
                "provider": "local_ros2_bag_all_topics",
                "returncode": returncode,
                "already_exited": already_exited,
                "validation_passed": validation_passed,
                "camera_evidence_validated": camera_evidence_validated,
                "action_evidence_verified": action_evidence_verified,
                "action_contract_verified": self.action_contract_verified,
                "mcap_queued": False,
                "output_path": str(output_dir) if output_dir else None,
                "metadata_present": bool(metadata and metadata.is_file()),
                "mcap_files": [str(path) for path in mcap_files],
                "recorded_topics": recorded_topics,
                "missing_required_topics": evidence["missing_required_topics"],
                "missing_action_topics": evidence["missing_action_topics"],
            }
            self.completed_count += 1
            self.process = None
            self.package_dir = None
            self.raw_dir = None
            self.output_dir = None
            self.marker = None
            self.log_handle = None
            self.record_all_topics = False
            self.required_topics = []
            self.action_topics = []
            self.action_contract_verified = False
            return response
