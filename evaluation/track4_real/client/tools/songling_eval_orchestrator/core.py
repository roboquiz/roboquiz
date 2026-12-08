#!/usr/bin/env python3
"""Core services for the Songling real-robot evaluation orchestrator."""

from __future__ import annotations

import base64
import copy
import hashlib
import io
import json
import os
import re
import secrets
import shlex
import shutil
import signal
import socket
import stat
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import yaml

try:
    from .real_metrics import compute_real_metrics
    from .task_home import resolve_home_settings
except ImportError:  # direct test/import path
    from real_metrics import compute_real_metrics
    from task_home import resolve_home_settings


TOOL_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOL_DIR.parents[1]
TASKS_PATH = TOOL_DIR / "tasks.json"
EVAL_ROSBAG_CONFIG = TOOL_DIR / "rosbag_eval.yaml"
DEFAULT_CONFIG_PATH = Path.home() / ".config" / "songling_eval_orchestrator" / "config.json"
DEFAULT_RECORDINGS_DIR = REPO_ROOT / "recordings"
DEFAULT_LAYOUTS_DIR = Path.home() / "songling_eval_layouts"
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "songling_eval_orchestrator"
RGB_PLAYER_SCRIPT = REPO_ROOT / "tools" / "color_player" / "start.sh"

SAFE_ID = re.compile(r"^[0-9A-Za-z_.-]+$")
SAFE_ENV_KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
SAFE_SSH_TARGET = re.compile(r"^[A-Za-z0-9_.-]+@[A-Za-z0-9_.:\[\]-]+$")
DEFAULT_EPISODE_HORIZON = 1500
MAX_EPISODE_HORIZON = 1500
SCORABLE_STATES = {"stopped", "client_failed", "setup_failed", "scored"}

class EvalError(RuntimeError):
    """Expected operator-facing error."""

    def __init__(self, message: str, status: int = 400, code: str = "invalid_request"):
        super().__init__(message)
        self.status = status
        self.code = code


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def json_document_bytes(data: Any) -> bytes:
    return (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def atomic_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp")
    temp.write_bytes(json_document_bytes(data))
    os.replace(str(temp), str(path))


def append_jsonl(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def slug(value: str, fallback: str = "unknown") -> str:
    result = re.sub(r"[^0-9A-Za-z_-]+", "-", value.strip()).strip("-_")
    return (result or fallback)[:64]


def parse_t1_rgb_sequence(
    rollout: Dict[str, Any], requested_sequence: Optional[str] = None
) -> Optional[str]:
    """Validate the operator-entered RGB sequence for a T1 rollout.

    The sequence is deliberately supplied by the webpage for every T1 run.
    Rollout IDs and catalog settings are descriptive metadata only; they are
    never used to infer a stimulus.  Any positive-length sequence made from
    ``R/G/B/Y`` is accepted, with optional spaces, arrows or commas between
    symbols.  Non-T1 tasks return ``None`` and never launch the player.
    """
    if str(rollout.get("taskId", "")).strip().upper() != "T1":
        return None
    raw = str(requested_sequence or "").strip().upper()
    if not raw:
        raise EvalError(
            "T1 按钮任务必须在网页填写 RGB 播放顺序，例如 RBGR；不会根据 rollout ID 自动映射",
            409,
            "rgb_sequence_required",
        )
    if not re.fullmatch(r"[RGBY\s→>、,/_-]+", raw):
        raise EvalError(
            "RGB 播放顺序只能包含 R/G/B/Y 及空格、箭头或逗号",
            409,
            "rgb_sequence_invalid",
        )
    sequence = "".join(re.findall(r"[RGBY]", raw))
    if not sequence:
        raise EvalError("RGB 播放顺序不能为空", 409, "rgb_sequence_invalid")
    return sequence


def is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (OSError, ValueError):
        return False


def deep_merge(base: Dict[str, Any], update: Dict[str, Any]) -> Dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def default_config() -> Dict[str, Any]:
    return {
        "version": 1,
        "paths": {
            "recordings": str(DEFAULT_RECORDINGS_DIR),
            "layouts": str(DEFAULT_LAYOUTS_DIR),
        },
        "collectionServer": {
            "url": "http://127.0.0.1:5000",
            "provider": "data_collection_server",
            "platform": "agilex",
            "recordingConfig": str(EVAL_ROSBAG_CONFIG),
        },
        "a800": {
            "sshTarget": "",
            "identityFile": "",
            "sshPort": 22,
            "remoteRepo": "",
            "checkpoint": "",
            "device": "cuda:0",
            "remotePort": 8848,
            "localPort": 18848,
            "readyTimeoutSec": 600,
            "allowExternalServer": False,
        },
        "client": {
            "python": sys.executable,
            "script": "",
            "workdir": "",
            "arguments": [
                "--uri",
                "{server_url}",
                "--instruction",
                "{instruction}",
                "--execution-horizon",
                "{episode_horizon}",
            ],
            "environment": {},
            "taskProfiles": {},
            "profile": {
                "observationModality": "front + left wrist + right wrist RGB, proprioception",
                "cameraHistory": "single current frame per view (checkpoint multiview contract)",
                "controlFrequencyHz": "10",
                "actionChunkRule": "execute the full 32-action server chunk, then replan",
                "episodeHorizon": str(DEFAULT_EPISODE_HORIZON),
                "maxEpisodeSteps": str(DEFAULT_EPISODE_HORIZON),
                "safetyThreshold": "profile-v1: finite EEF20 only; dry-run until physical bridge limits are verified",
                "actionInterface": "auto",
            },
        },
        "cameras": {
            "front": "/camera_f/color/image_raw/compressed",
            "left": "/camera_l/color/image_raw/compressed",
            "right": "/camera_r/color/image_raw/compressed",
            "reset": "/camera_f/color/image_raw/compressed",
            "resetCameraIndependent": False,
        },
        "robotTopics": {
            "leftJoint": "/puppet/joint_left",
            "rightJoint": "/puppet/joint_right",
        },
        "safety": {
            "requireThreeCameras": True,
            "requireJointTopics": True,
            "requirePolicyReset": True,
        },
        "rgbController": {
            "enabled": True,
            "script": str(RGB_PLAYER_SCRIPT),
            "blackLeadSec": 3.0,
            "postBlackSec": 3.0,
            "durationSec": 2.0,
            # The sequence is launched only after the black lead and is
            # intentionally shown immediately; an extra startup delay would
            # expose the desktop between the two fullscreen windows.
            "startupDelaySec": 0.0,
            "monitor": 1,
            # A missing desktop should be visible in the package warning but
            # must not prevent a robot rollout; the player is an auxiliary
            # visual stimulus and can be enabled/required explicitly onsite.
            "required": False,
        },
        "armMotion": {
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
        },
    }


class ConfigStore:
    def __init__(
        self,
        path: Path = DEFAULT_CONFIG_PATH,
        defaults: Optional[Dict[str, Any]] = None,
    ):
        self.path = Path(path).expanduser()
        self.lock = threading.RLock()
        self.defaults = copy.deepcopy(defaults or default_config())
        self._config = copy.deepcopy(self.defaults)
        self.load()

    def load(self) -> Dict[str, Any]:
        with self.lock:
            if self.path.is_file():
                try:
                    raw = json.loads(self.path.read_text(encoding="utf-8"))
                    self._config = self.validate(deep_merge(self.defaults, raw))
                except (OSError, ValueError, TypeError) as exc:
                    raise EvalError(f"配置文件无法读取：{exc}", 500, "config_invalid")
            return copy.deepcopy(self._config)

    def get(self) -> Dict[str, Any]:
        with self.lock:
            return copy.deepcopy(self._config)

    def save(self, update: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(update, dict):
            raise EvalError("配置必须是 JSON 对象")
        with self.lock:
            merged = deep_merge(self._config, update)
            validated = self.validate(merged)
            atomic_json(self.path, validated)
            os.chmod(str(self.path), 0o600)
            self._config = validated
            return copy.deepcopy(validated)

    def replace(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """Restore a complete validated snapshot without retaining new keys."""
        with self.lock:
            validated = self.validate(deep_merge(self.defaults, copy.deepcopy(config)))
            atomic_json(self.path, validated)
            os.chmod(str(self.path), 0o600)
            self._config = validated
            return copy.deepcopy(validated)

    @staticmethod
    def validate(config: Dict[str, Any]) -> Dict[str, Any]:
        required_sections = (
            "paths",
            "collectionServer",
            "a800",
            "client",
            "cameras",
            "robotTopics",
            "safety",
        )
        for section in required_sections:
            if not isinstance(config.get(section), dict):
                raise EvalError(f"配置项 {section} 必须是对象")

        rgb = config.get("rgbController", {})
        if not isinstance(rgb, dict):
            raise EvalError("配置项 rgbController 必须是对象")
        script = str(rgb.get("script", "")).strip()
        if "\n" in script or "\r" in script:
            raise EvalError("rgbController.script 不能包含换行")
        rgb["script"] = script
        field_defaults = {"durationSec": 2.0, "startupDelaySec": 0.0, "postBlackSec": 3.0}
        for field in ("durationSec", "startupDelaySec", "postBlackSec"):
            try:
                value = float(rgb.get(field, field_defaults[field]))
            except (TypeError, ValueError):
                raise EvalError(f"rgbController.{field} 必须是数字")
            if field == "durationSec" and value <= 0:
                raise EvalError("rgbController.durationSec 必须大于 0")
            if field in {"startupDelaySec", "postBlackSec"} and value < 0:
                raise EvalError(f"rgbController.{field} 不能小于 0")
            rgb[field] = value
        try:
            monitor = int(rgb.get("monitor", 1))
        except (TypeError, ValueError):
            raise EvalError("rgbController.monitor 必须是整数")
        if monitor < 0:
            raise EvalError("rgbController.monitor 不能小于 0")
        rgb["monitor"] = monitor
        for field in ("enabled", "required"):
            if not isinstance(rgb.get(field, True), bool):
                raise EvalError(f"rgbController.{field} 必须是布尔值")
        try:
            black_lead = float(rgb.get("blackLeadSec", 3.0))
        except (TypeError, ValueError):
            raise EvalError("rgbController.blackLeadSec 必须是数字")
        if black_lead < 0:
            raise EvalError("rgbController.blackLeadSec 不能小于 0")
        rgb["blackLeadSec"] = black_lead

        for section, keys in {
            "paths": ("recordings", "layouts"),
            "collectionServer": ("url", "platform", "recordingConfig"),
            "a800": ("sshTarget", "identityFile", "remoteRepo", "checkpoint", "device"),
            "client": ("python", "script", "workdir"),
            "cameras": ("front", "left", "right", "reset"),
            "robotTopics": ("leftJoint", "rightJoint"),
        }.items():
            for key in keys:
                value = config[section].get(key, "")
                if not isinstance(value, str) or "\n" in value or "\r" in value:
                    raise EvalError(f"配置项 {section}.{key} 必须是不含换行的字符串")

        parsed = urllib.parse.urlparse(config["collectionServer"]["url"])
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise EvalError("collectionServer.url 必须是 http(s) URL")

        target = config["a800"]["sshTarget"].strip()
        if target and not SAFE_SSH_TARGET.fullmatch(target):
            raise EvalError("A800 SSH 地址格式应为 user@host")
        device_by_model = config["a800"].get("deviceByModel", {})
        if not isinstance(device_by_model, dict):
            raise EvalError("a800.deviceByModel 必须是模型到 cuda:N 的对象")
        if device_by_model:
            try:
                from .model_catalog import _SPECS
            except ImportError:
                from model_catalog import _SPECS
            for model_id, device in device_by_model.items():
                if model_id not in _SPECS:
                    raise EvalError(f"a800.deviceByModel 含未知模型：{model_id}")
                if not isinstance(device, str) or not re.fullmatch(r"cuda:\d+", device):
                    raise EvalError(f"a800.deviceByModel.{model_id} 必须为 cuda:N")
        for name in ("sshPort", "remotePort", "localPort"):
            try:
                port = int(config["a800"][name])
            except (TypeError, ValueError):
                raise EvalError(f"a800.{name} 必须是端口号")
            if not 1 <= port <= 65535:
                raise EvalError(f"a800.{name} 必须在 1–65535")
            config["a800"][name] = port
        try:
            timeout = int(config["a800"].get("readyTimeoutSec", 600))
        except (TypeError, ValueError):
            raise EvalError("a800.readyTimeoutSec 必须是整数")
        config["a800"]["readyTimeoutSec"] = min(max(timeout, 10), 3600)

        arguments = config["client"].get("arguments", [])
        if isinstance(arguments, str):
            try:
                arguments = shlex.split(arguments)
            except ValueError as exc:
                raise EvalError(f"client.arguments 无法解析：{exc}")
        if not isinstance(arguments, list) or not all(
            isinstance(item, str) and "\x00" not in item for item in arguments
        ):
            raise EvalError("client.arguments 必须是字符串数组")
        config["client"]["arguments"] = arguments
        try:
            try:
                from .arm_control import validate_settings
            except ImportError:
                from arm_control import validate_settings
            config["armMotion"] = validate_settings(config.get("armMotion"))
        except ValueError as exc:
            raise EvalError(f"机械臂归位配置无效：{exc}")

        environment = config["client"].get("environment", {})
        if not isinstance(environment, dict):
            raise EvalError("client.environment 必须是对象")
        for key, value in environment.items():
            if not SAFE_ENV_KEY.fullmatch(str(key)) or not isinstance(value, str):
                raise EvalError(f"无效的 client.environment 配置：{key}")

        profile = config["client"].get("profile", {})
        if not isinstance(profile, dict):
            raise EvalError("client.profile 必须是对象")
        for field in ("episodeHorizon", "maxEpisodeSteps"):
            value = profile.get(field)
            if value is not None and str(value).strip() != "":
                try:
                    integer = int(str(value).strip())
                except (TypeError, ValueError):
                    raise EvalError(f"client.profile.{field} 必须是正整数")
                if integer <= 0 or integer > MAX_EPISODE_HORIZON:
                    raise EvalError(
                        f"client.profile.{field} 必须在 1–{MAX_EPISODE_HORIZON} 之间"
                    )
                profile[field] = str(integer)
        task_profiles = config["client"].get("taskProfiles", {})
        if not isinstance(task_profiles, dict):
            raise EvalError("client.taskProfiles 必须是对象")
        allowed_task_fields = {"episodeHorizon", "maxEpisodeSteps"}
        for task_id, override in task_profiles.items():
            label = f"client.taskProfiles.{task_id}"
            if not isinstance(task_id, str) or not SAFE_ID.fullmatch(task_id):
                raise EvalError("client.taskProfiles 的任务 ID 无效")
            if not isinstance(override, dict):
                raise EvalError(f"{label} 必须是对象")
            unsupported = set(override) - allowed_task_fields
            if unsupported:
                raise EvalError(f"{label} 仅允许 episodeHorizon/maxEpisodeSteps")
            for field, value in override.items():
                try:
                    integer = int(str(value).strip())
                except (TypeError, ValueError):
                    raise EvalError(f"{label}.{field} 必须是正整数")
                if integer <= 0 or integer > MAX_EPISODE_HORIZON:
                    raise EvalError(f"{label}.{field} 必须在 1–{MAX_EPISODE_HORIZON} 之间")
                override[field] = str(integer)
            effective = {**profile, **override}
            try:
                horizon = int(str(effective.get("episodeHorizon", "")).strip())
                maximum = int(str(effective.get("maxEpisodeSteps", "")).strip())
            except (TypeError, ValueError):
                raise EvalError(f"{label} 合并全局配置后必须有有效步数")
            if not 1 <= horizon <= maximum <= MAX_EPISODE_HORIZON:
                raise EvalError(f"{label} 合并后必须满足 1 ≤ episodeHorizon ≤ maxEpisodeSteps ≤ {MAX_EPISODE_HORIZON}")
        config["client"]["taskProfiles"] = task_profiles
        tianyi_recording = config.get("tianyiRecording")
        if tianyi_recording is not None:
            if not isinstance(tianyi_recording, dict):
                raise EvalError("配置项 tianyiRecording 必须是对象")
            contract_verified = tianyi_recording.get("actionContractVerified", False)
            if not isinstance(contract_verified, bool):
                raise EvalError(
                    "tianyiRecording.actionContractVerified 必须是布尔值"
                )
            action_topics = tianyi_recording.get("actionTopics", [])
            if not isinstance(action_topics, list) or not all(
                isinstance(topic, str)
                and topic.startswith("/")
                and not any(character.isspace() for character in topic)
                and "," not in topic
                for topic in action_topics
            ):
                raise EvalError(
                    "tianyiRecording.actionTopics 必须是以 / 开头的 Topic 数组"
                )
            action_topics = list(dict.fromkeys(topic.strip() for topic in action_topics))
            if contract_verified and not action_topics:
                raise EvalError(
                    "确认 Tianyi action 契约前必须填写至少一个真实 action Topic"
                )
            tianyi_recording["actionTopics"] = action_topics
        return config


class TaskCatalog:
    def __init__(self, path: Path = TASKS_PATH):
        self.path = Path(path)
        self.data: Dict[str, Any] = {}
        self.taxonomy: List[Dict[str, Any]] = []
        self.tasks: Dict[str, Dict[str, Any]] = {}
        self._rollouts: Dict[Tuple[str, int], Dict[str, Any]] = {}
        self.load()

    def load(self) -> None:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise EvalError(f"任务规范无法读取：{exc}", 500, "task_spec_invalid")
        taxonomy = data.get("taxonomy")
        tasks = data.get("tasks")
        if not isinstance(taxonomy, list) or not isinstance(tasks, list):
            raise EvalError("任务规范缺少 taxonomy/tasks", 500, "task_spec_invalid")
        expected_total = sum(int(item["count"]) for item in taxonomy)
        if expected_total != 23:
            raise EvalError("任务规范必须定义 23 个 rollout", 500, "task_spec_invalid")

        task_map: Dict[str, Dict[str, Any]] = {}
        rollout_map: Dict[Tuple[str, int], Dict[str, Any]] = {}
        for task in tasks:
            task_id = str(task.get("id", ""))
            if not SAFE_ID.fullmatch(task_id) or task_id in task_map:
                raise EvalError(f"无效或重复的 task id：{task_id}", 500, "task_spec_invalid")
            global_index = 0
            public_rollouts = []
            for category in taxonomy:
                key = category["key"]
                entries = task.get("categories", {}).get(key)
                if not isinstance(entries, list) or len(entries) != int(category["count"]):
                    raise EvalError(
                        f"{task_id}.{key} 数量应为 {category['count']}",
                        500,
                        "task_spec_invalid",
                    )
                for category_index, source in enumerate(entries, 1):
                    global_index += 1
                    entry = copy.deepcopy(source)
                    entry.update(
                        {
                            "taskId": task_id,
                            "rollout": global_index,
                            "category": key,
                            "categoryLabel": category["label"],
                            "categoryShort": category["short"],
                            "categoryIndex": category_index,
                        }
                    )
                    if not entry.get("prompt") or not entry.get("setting"):
                        raise EvalError(
                            f"{task_id} rollout {global_index} 缺少 prompt/setting",
                            500,
                            "task_spec_invalid",
                        )
                    rollout_map[(task_id, global_index)] = entry
                    public_rollouts.append(entry)
            if global_index != expected_total:
                raise EvalError(f"{task_id} 必须有 23 个 rollout", 500, "task_spec_invalid")
            public_task = copy.deepcopy(task)
            public_task.pop("categories", None)
            public_task["rollouts"] = public_rollouts
            task_map[task_id] = public_task
        self.data = data
        self.taxonomy = copy.deepcopy(taxonomy)
        self.tasks = task_map
        self._rollouts = rollout_map

    def public(self) -> Dict[str, Any]:
        return {
            "version": self.data.get("version", 1),
            "taxonomy": copy.deepcopy(self.taxonomy),
            "commonResetChecklist": copy.deepcopy(self.data["commonResetChecklist"]),
            "executionProtocol": copy.deepcopy(self.data["executionProtocol"]),
            "tasks": [copy.deepcopy(task) for task in self.tasks.values()],
            "totalRolloutsPerTask": 23,
        }

    def task(self, task_id: str) -> Dict[str, Any]:
        try:
            return copy.deepcopy(self.tasks[task_id])
        except KeyError:
            raise EvalError(f"未知任务：{task_id}", 404, "task_not_found")

    def rollout(self, task_id: str, rollout: int) -> Dict[str, Any]:
        try:
            return copy.deepcopy(self._rollouts[(task_id, int(rollout))])
        except (KeyError, TypeError, ValueError):
            raise EvalError(
                f"未知 rollout：{task_id}/{rollout}", 404, "rollout_not_found"
            )


class LayoutCatalog:
    def __init__(self, root: Path):
        self.root = Path(root).expanduser()

    def set_root(self, root: Path) -> None:
        self.root = Path(root).expanduser()

    def records(self) -> List[Dict[str, Any]]:
        result = []
        if not self.root.is_dir():
            return result
        for metadata_path in self.root.glob("*/layout.json"):
            try:
                folder = metadata_path.parent
                layout_id = folder.name
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                rollout = int(metadata.get("rollout", 0))
                if (
                    not SAFE_ID.fullmatch(layout_id)
                    or not 1 <= rollout <= 23
                    or not (folder / "live.png").is_file()
                ):
                    continue
                record = copy.deepcopy(metadata)
                record["id"] = layout_id
                record["rollout"] = rollout
                record["liveUrl"] = f"/api/layouts/{layout_id}/live.png"
                record["referenceUrl"] = f"/api/layouts/{layout_id}/reference.png"
                record["overlayUrl"] = f"/api/layouts/{layout_id}/overlay.png"
                result.append(record)
            except (OSError, TypeError, ValueError):
                continue
        result.sort(key=lambda item: item.get("createdAt", ""), reverse=True)
        return result

    def evaluation_sets(self) -> List[Dict[str, Any]]:
        groups: Dict[str, Dict[str, Any]] = {}
        for record in self.records():
            set_name = str(record.get("evaluationSet", "")).strip()
            if not set_name:
                continue
            task_id = str(record.get("taskId", "")).strip()
            group = groups.setdefault(
                (task_id, set_name.casefold()),
                {
                    "name": set_name,
                    "taskId": task_id,
                    "updatedAt": record.get("createdAt", ""),
                    "latest": {},
                    "versions": {},
                },
            )
            rollout = record["rollout"]
            group["versions"][rollout] = group["versions"].get(rollout, 0) + 1
            group["latest"].setdefault(rollout, record)
        response = []
        for group in groups.values():
            layouts = []
            for rollout, record in sorted(group["latest"].items()):
                item = copy.deepcopy(record)
                item["revisions"] = group["versions"][rollout]
                layouts.append(item)
            response.append(
                {
                    "name": group["name"],
                    "taskId": group["taskId"],
                    "updatedAt": group["updatedAt"],
                    "completed": len(layouts),
                    "total": 23,
                    "layouts": layouts,
                }
            )
        response.sort(key=lambda item: item["updatedAt"], reverse=True)
        return response

    def get(self, layout_id: str) -> Tuple[Dict[str, Any], Path]:
        if not SAFE_ID.fullmatch(str(layout_id)):
            raise EvalError("无效 layout id", 404, "layout_not_found")
        folder = (self.root / layout_id).resolve()
        if not is_within(folder, self.root):
            raise EvalError("无效 layout 路径", 404, "layout_not_found")
        metadata_path = folder / "layout.json"
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise EvalError(f"Layout 不存在或已损坏：{layout_id}", 404, "layout_not_found")
        if not (folder / "live.png").is_file():
            raise EvalError(f"Layout 缺少 live.png：{layout_id}", 409, "layout_incomplete")
        return metadata, folder

    def image_path(self, layout_id: str, filename: str) -> Path:
        if filename not in {"live.png", "reference.png", "overlay.png"}:
            raise EvalError("未知 layout 图像", 404, "layout_image_not_found")
        _, folder = self.get(layout_id)
        path = folder / filename
        if not path.is_file():
            raise EvalError("Layout 图像不存在", 404, "layout_image_not_found")
        return path


class ManagedProcess:
    """Owns one process group and never signals processes it did not launch."""

    def __init__(self, name: str):
        self.name = name
        self.lock = threading.RLock()
        self.process: Optional[subprocess.Popen] = None
        self.command: List[str] = []
        self.log_path: Optional[Path] = None
        self.started_at: Optional[str] = None
        self.stopped_at: Optional[str] = None
        self.pgid: Optional[int] = None
        self.external_pid: Optional[int] = None
        self._log_handle = None

    def start(
        self,
        command: List[str],
        log_path: Path,
        cwd: Optional[Path] = None,
        env: Optional[Dict[str, str]] = None,
        on_started: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        with self.lock:
            if ((self.process and self.process.poll() is None)
                    or (self.external_pid is not None and self._group_alive())):
                raise EvalError(f"{self.name} 已在运行", 409, "process_running")
            log_path = Path(log_path)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            self._close_log()
            self._log_handle = log_path.open("a", encoding="utf-8", buffering=1)
            self._log_handle.write(f"\n[{now_iso()}] START {shlex.join(command)}\n")
            try:
                process = subprocess.Popen(
                    command,
                    cwd=str(cwd) if cwd else None,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=self._log_handle,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    text=True,
                )
            except Exception:
                self._close_log()
                raise
            self.process = process
            self.external_pid = None
            self.pgid = process.pid
            self.command = list(command)
            self.log_path = log_path
            self.started_at = now_iso()
            self.stopped_at = None
            status = self.status()
            if on_started is not None:
                try:
                    on_started(copy.deepcopy(status))
                except Exception:
                    self.stop()
                    raise
            return status

    def attach(self, pid: int, pgid: int, command: List[str], log_path: Optional[Path] = None,
               started_at: Optional[str] = None) -> bool:
        """Reattach to a process group previously launched by this tool.

        The manifest stores the launch PID/PGID, so a web-process restart can
        continue monitoring and stopping its own still-running Client without
        treating it as an unrelated external process.
        """
        try:
            pid, pgid = int(pid), int(pgid)
        except (TypeError, ValueError):
            return False
        with self.lock:
            if self.process and self.process.poll() is None:
                return False
            if not self._group_alive(pgid):
                return False
            self.process = None
            self.external_pid = pid
            self.pgid = pgid
            self.command = list(command or [])
            self._close_log()
            self.log_path = Path(log_path) if log_path else None
            self.started_at = started_at or self.started_at
            self.stopped_at = None
            return True

    def wait(self, child_grace_sec: float = 2.0) -> Optional[int]:
        with self.lock:
            process = self.process
            external_pid = self.external_pid
            pgid = self.pgid
        if process is None and external_pid is None:
            return None
        returncode = process.wait() if process is not None else None
        deadline = time.monotonic() + child_grace_sec
        while self._group_alive(pgid) and time.monotonic() < deadline:
            time.sleep(0.2)
        if self._group_alive(pgid):
            with self.lock:
                if self._log_handle is not None:
                    self._log_handle.write(
                        f"[{now_iso()}] main process exited; stopping remaining owned process group\n"
                    )
            self.stop(interrupt_timeout=3.0, term_timeout=2.0)
        with self.lock:
            self.stopped_at = self.stopped_at or now_iso()
            self.external_pid = None
            self._close_log()
        return returncode

    def stop(self, interrupt_timeout: float = 8.0, term_timeout: float = 5.0) -> Dict[str, Any]:
        with self.lock:
            process = self.process
            external_pid = self.external_pid
            pgid = self.pgid
            if (process is None and external_pid is None) or pgid is None or not self._group_alive(pgid):
                self.stopped_at = self.stopped_at or now_iso()
                self._close_log()
                return self.status()

        for sig, timeout in (
            (signal.SIGINT, interrupt_timeout),
            (signal.SIGTERM, term_timeout),
            (signal.SIGKILL, 2.0),
        ):
            if not self._group_alive(pgid):
                break
            try:
                os.killpg(pgid, sig)
            except ProcessLookupError:
                break
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline and self._group_alive(pgid):
                time.sleep(0.1)
        if process is not None:
            try:
                process.wait(timeout=0.1)
            except subprocess.TimeoutExpired:
                pass
        with self.lock:
            self.stopped_at = now_iso()
            self.external_pid = None
            self._close_log()
            return self.status()

    def halt_now(self) -> Dict[str, Any]:
        """Freeze then kill only this owned publisher group, without a grace wait."""
        with self.lock:
            process, pgid = self.process, self.pgid
            external_pid = self.external_pid
            if (process is None and external_pid is None) or pgid is None:
                return self.status()
            for sig in (signal.SIGSTOP, signal.SIGKILL):
                try:
                    os.killpg(pgid, sig)
                except ProcessLookupError:
                    break
            if process is not None:
                try:
                    process.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    pass
            self.stopped_at = now_iso()
            self.external_pid = None
            self._close_log()
            return self.status()

    def status(self) -> Dict[str, Any]:
        with self.lock:
            returncode = self.process.poll() if self.process else None
            owned = self.process is not None or self.external_pid is not None
            running = bool(owned and self._group_alive(self.pgid))
            return {
                "name": self.name,
                "owned": owned,
                "running": running,
                "pid": self.process.pid if self.process else self.external_pid,
                "pgid": self.pgid,
                "returncode": returncode,
                "startedAt": self.started_at,
                "stoppedAt": self.stopped_at,
                "command": list(self.command),
                "logPath": str(self.log_path) if self.log_path else None,
            }

    def tail(self, max_bytes: int = 24000) -> str:
        with self.lock:
            path = self.log_path
        if not path or not path.is_file():
            return ""
        try:
            with path.open("rb") as handle:
                handle.seek(0, os.SEEK_END)
                size = handle.tell()
                handle.seek(max(size - max_bytes, 0))
                return handle.read().decode("utf-8", errors="replace")
        except OSError:
            return ""

    def _group_alive(self, pgid: Optional[int] = None) -> bool:
        target = self.pgid if pgid is None else pgid
        if target is None:
            return False
        try:
            os.killpg(target, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    def _close_log(self) -> None:
        if self._log_handle is not None:
            try:
                self._log_handle.flush()
                self._log_handle.close()
            except OSError:
                pass
            self._log_handle = None


class CollectionServerClient:
    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")

    def set_url(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")

    def request(
        self,
        method: str,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
        timeout: float = 8.0,
    ) -> Dict[str, Any]:
        body = None
        headers = {"Accept": "application/json"}
        if payload is not None:
            body = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(
            self.base_url + path,
            data=body,
            headers=headers,
            method=method,
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read()
                return json.loads(raw.decode("utf-8")) if raw else {}
        except urllib.error.HTTPError as exc:
            try:
                detail = json.loads(exc.read().decode("utf-8"))
                message = detail.get("error") or detail.get("message") or str(detail)
            except Exception:
                message = str(exc)
            raise EvalError(
                f"采集服务请求失败：{message}",
                409 if exc.code == 400 else 502,
                "collection_server_error",
            )
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            raise EvalError(
                f"无法连接采集服务 {self.base_url}：{exc}",
                503,
                "collection_server_unavailable",
            )

    def status(self) -> Dict[str, Any]:
        return self.request("GET", "/api/status")

    def prerequisites(self) -> Dict[str, Any]:
        return self.request("GET", "/api/prerequisites/status")

    def start_prerequisite(self, service: Optional[str]) -> Dict[str, Any]:
        payload = {"service": service} if service else {}
        return self.request("POST", "/api/prerequisites/start", payload, timeout=180.0)

    def prerequisite_logs(self, service: Optional[str] = None) -> Dict[str, Any]:
        suffix = f"?service={urllib.parse.quote(service)}&limit=120" if service else "?limit=120"
        return self.request("GET", "/api/prerequisites/logs" + suffix)

    def start_recording(self, output_path: Path, config: Dict[str, Any]) -> Dict[str, Any]:
        payload = {
            "output_path": str(output_path),
            "task_name": "raw",
            "platform": config["collectionServer"]["platform"],
            "config_path": config["collectionServer"]["recordingConfig"],
        }
        return self.request("POST", "/api/start", payload, timeout=30.0)

    def stop_recording(self) -> Dict[str, Any]:
        return self.request("POST", "/api/stop", {}, timeout=180.0)


class RosBridge:
    """Read-only ROS camera and joint heartbeat bridge."""

    def __init__(self, config: Dict[str, Any]):
        self.condition = threading.Condition()
        self.frames: Dict[str, Dict[str, Any]] = {
            name: {"data": None, "sequence": 0, "received": 0.0, "stamp": None}
            for name in ("front", "left", "right", "reset")
        }
        self.joints: Dict[str, float] = {"left": 0.0, "right": 0.0}
        self.config = copy.deepcopy(config)
        self.subscribers = []
        self.error: Optional[str] = None
        self.started = False
        self._preview_lock = threading.Lock()
        self._preview_cache: Dict[str, Dict[str, Any]] = {}

    def start(self) -> None:
        if self.started:
            return
        try:
            import rospy
            from sensor_msgs.msg import CompressedImage, JointState

            if not rospy.core.is_initialized():
                rospy.init_node(
                    "songling_eval_orchestrator",
                    anonymous=True,
                    disable_signals=True,
                )
            topics_seen = {}
            for name in ("front", "left", "right", "reset"):
                topic = self.config["cameras"][name]
                if topic in topics_seen:
                    continue
                topics_seen[topic] = name

                def callback(message, topic_name=topic):
                    stamp = None
                    try:
                        stamp = {
                            "secs": int(message.header.stamp.secs),
                            "nsecs": int(message.header.stamp.nsecs),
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

                self.subscribers.append(
                    rospy.Subscriber(topic, CompressedImage, callback, queue_size=1)
                )

            for side, key in (("left", "leftJoint"), ("right", "rightJoint")):
                topic = self.config["robotTopics"][key]

                def joint_callback(_message, joint_side=side):
                    self.joints[joint_side] = time.monotonic()

                self.subscribers.append(
                    rospy.Subscriber(topic, JointState, joint_callback, queue_size=1)
                )
            self.started = True
        except Exception as exc:
            self.error = str(exc)

    def status(self) -> Dict[str, Any]:
        now = time.monotonic()
        with self.condition:
            cameras = {
                name: {
                    "active": bool(state["received"] and now - state["received"] < 2.5),
                    "ageSec": round(now - state["received"], 3) if state["received"] else None,
                    "sequence": state["sequence"],
                    "stamp": state["stamp"],
                    "topic": self.config["cameras"][name],
                }
                for name, state in self.frames.items()
            }
        return {
            "started": self.started,
            "error": self.error,
            "cameras": cameras,
            "joints": {
                side: {
                    "active": bool(received and now - received < 2.5),
                    "ageSec": round(now - received, 3) if received else None,
                    "topic": self.config["robotTopics"][f"{side}Joint"],
                }
                for side, received in self.joints.items()
            },
            "resetCameraIndependent": bool(
                self.config["cameras"].get("resetCameraIndependent", False)
            ),
        }

    @staticmethod
    def topic_published(topic: str) -> bool:
        try:
            import rospy

            return any(name == topic for name, _type in rospy.get_published_topics())
        except Exception:
            return False

    @staticmethod
    def now_stamp() -> Optional[Dict[str, int]]:
        try:
            import rospy

            stamp = rospy.Time.now()
            return {"secs": int(stamp.secs), "nsecs": int(stamp.nsecs)}
        except Exception:
            return None

    def snapshot(self, name: str) -> bytes:
        """Bounded web preview only; ROS observations/recordings stay untouched."""
        if name not in self.frames:
            raise EvalError("未知相机", 404, "camera_not_found")
        with self.condition:
            state = self.frames[name]
            if not state["data"] or time.monotonic() - state["received"] > 2.5:
                raise EvalError("相机尚无新鲜画面", 503, "camera_frame_unavailable")
            raw, sequence = state["data"], state["sequence"]
            topic = self.config["cameras"][name]
        # Share the front/reset encoding when both refer to the same topic.
        with self._preview_lock:
            cached = self._preview_cache.get(topic)
            if cached and (cached["sequence"] == sequence or time.monotonic() - cached["created"] < 0.25):
                return cached["data"]
            from PIL import Image
            try:
                with Image.open(io.BytesIO(raw)) as original:
                    preview = original.convert("RGB")
                    preview.thumbnail((640, 480))
                    output = io.BytesIO()
                    preview.save(output, format="JPEG", quality=65)
                    data = output.getvalue()
            except Exception as exc:
                raise EvalError("相机预览解码失败", 503, "camera_preview_invalid") from exc
            self._preview_cache[topic] = {"data": data, "sequence": sequence, "created": time.monotonic()}
            return data

    def stream(self, name: str):
        if name not in self.frames:
            raise EvalError("未知相机", 404, "camera_not_found")
        last_sequence = -1
        while True:
            with self.condition:
                state = self.frames[name]
                self.condition.wait_for(
                    lambda: state["sequence"] != last_sequence, timeout=2.0
                )
                if state["data"] is None or state["sequence"] == last_sequence:
                    continue
                last_sequence = state["sequence"]
            data = self.snapshot(name)
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Cache-Control: no-store\r\n\r\n"
                + data
                + b"\r\n"
            )
            time.sleep(1.0 / 3.0)


def websocket_json_request(url: str, message: Dict[str, Any], timeout: float = 8.0) -> Dict[str, Any]:
    """Minimal RFC 6455 text request for OpenWAM ping/reset; no third-party dependency."""

    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "ws" or not parsed.hostname:
        raise EvalError("Policy server URL 必须是 ws:// URL", 500, "server_url_invalid")
    port = parsed.port or 80
    path = parsed.path or "/"
    if parsed.query:
        path += "?" + parsed.query
    key = base64.b64encode(secrets.token_bytes(16)).decode("ascii")
    expected_accept = base64.b64encode(
        hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
    ).decode("ascii")
    sock = socket.create_connection((parsed.hostname, port), timeout=timeout)
    sock.settimeout(timeout)
    try:
        host = parsed.hostname if port == 80 else f"{parsed.hostname}:{port}"
        request = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n"
        ).encode("ascii")
        sock.sendall(request)
        response = b""
        while b"\r\n\r\n" not in response:
            chunk = sock.recv(4096)
            if not chunk:
                raise EvalError("Policy server 在 WebSocket 握手时断开")
            response += chunk
            if len(response) > 65536:
                raise EvalError("Policy server WebSocket 握手响应过大")
        header, buffered = response.split(b"\r\n\r\n", 1)
        lines = header.decode("latin1").split("\r\n")
        if " 101 " not in lines[0]:
            raise EvalError(f"Policy server WebSocket 握手失败：{lines[0]}")
        headers = {}
        for line in lines[1:]:
            if ":" in line:
                name, value = line.split(":", 1)
                headers[name.strip().lower()] = value.strip()
        if headers.get("sec-websocket-accept") != expected_accept:
            raise EvalError("Policy server WebSocket 握手校验失败")

        payload = json.dumps(message, separators=(",", ":")).encode("utf-8")
        mask = secrets.token_bytes(4)
        first = bytes([0x81])
        size = len(payload)
        if size < 126:
            prefix = first + bytes([0x80 | size])
        elif size <= 65535:
            prefix = first + bytes([0x80 | 126]) + struct.pack("!H", size)
        else:
            prefix = first + bytes([0x80 | 127]) + struct.pack("!Q", size)
        masked = bytes(byte ^ mask[index % 4] for index, byte in enumerate(payload))
        sock.sendall(prefix + mask + masked)

        def receive_exact(count: int) -> bytes:
            output = bytearray()
            nonlocal buffered
            if buffered:
                take = min(count, len(buffered))
                output.extend(buffered[:take])
                buffered = buffered[take:]
            while len(output) < count:
                chunk = sock.recv(count - len(output))
                if not chunk:
                    raise EvalError("Policy server 在响应前断开")
                output.extend(chunk)
            return bytes(output)

        while True:
            head = receive_exact(2)
            opcode = head[0] & 0x0F
            length = head[1] & 0x7F
            masked_server = bool(head[1] & 0x80)
            if length == 126:
                length = struct.unpack("!H", receive_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", receive_exact(8))[0]
            server_mask = receive_exact(4) if masked_server else None
            body = receive_exact(length)
            if server_mask:
                body = bytes(
                    byte ^ server_mask[index % 4] for index, byte in enumerate(body)
                )
            if opcode == 0x8:
                raise EvalError("Policy server 返回 WebSocket close")
            if opcode == 0x9:
                pong_mask = secrets.token_bytes(4)
                pong = bytes(
                    byte ^ pong_mask[index % 4] for index, byte in enumerate(body)
                )
                sock.sendall(bytes([0x8A, 0x80 | len(body)]) + pong_mask + pong)
                continue
            if opcode != 0x1:
                continue
            try:
                return json.loads(body.decode("utf-8"))
            except (UnicodeDecodeError, ValueError) as exc:
                raise EvalError(f"Policy server 返回无效 JSON：{exc}")
    finally:
        try:
            sock.close()
        except OSError:
            pass


class EvalOrchestrator:
    def __init__(
        self,
        config_store: ConfigStore,
        tasks: TaskCatalog,
        layouts: LayoutCatalog,
        ros: RosBridge,
        robot_code: str = "songling",
        robot_display: str = "Songling",
        arm_controller: Any = None,
    ):
        self.config_store = config_store
        self.tasks = tasks
        self.layouts = layouts
        self.ros = ros
        self.robot_code = robot_code.strip().casefold()
        self.robot_display = robot_display.strip() or robot_code
        config = config_store.get()
        self.dcs = CollectionServerClient(config["collectionServer"]["url"])
        self.a800 = ManagedProcess("A800 policy server")
        self.client = ManagedProcess(f"{self.robot_display} policy client")
        self.rgb_player = ManagedProcess("T1 RGB stimulus player")
        self.rgb_idle_player = ManagedProcess("T1 RGB idle black screen")
        self.lock = threading.RLock()
        self.start_lock = threading.Lock()
        self.session_operation_lock = threading.Lock()
        self.motion_lock = threading.Lock()
        self.software_stop_lock = threading.Lock()
        self._recording_stop_jobs: Dict[str, Dict[str, Any]] = {}
        self._emergency_cleanup_running = False
        self.recording_stop_lock = threading.Lock()
        self.motion_cancel = threading.Event()
        self.arm_controller = arm_controller
        self.motion_latch_path = config_store.path.with_name(config_store.path.stem + ".motion-latch.json")
        self.motion_inhibit_path = config_store.path.with_name(config_store.path.stem + ".motion-inhibit.json")
        self.motion = {"state": "idle", "emergencyStopLatched": False, "error": None, "lastHomeResult": None}
        if self.motion_latch_path.is_file():
            try:
                latch = json.loads(self.motion_latch_path.read_text(encoding="utf-8"))
                self.motion["emergencyStopLatched"] = latch.get("latched") is True
                if isinstance(latch.get("lastHomeResult"), dict):
                    self.motion["lastHomeResult"] = latch["lastHomeResult"]
                if self.motion["emergencyStopLatched"]:
                    reason = latch.get("reason") or latch.get("error")
                    if isinstance(reason, str) and reason.strip():
                        self.motion["error"] = reason
            except (OSError, ValueError):
                self.motion["emergencyStopLatched"] = True
                self.motion["error"] = "停止锁存文件无法读取；需要人工归位确认"
            if self.motion["emergencyStopLatched"]:
                self.motion["state"] = "emergency_stopped"
                self.motion_cancel.set()
        self.current: Optional[Dict[str, Any]] = None
        self.external_server = False
        self.a800_launch_settings: Optional[Dict[str, Any]] = None
        # True only for a reconnectable local SSH forward attached to an
        # already-running remote policy server.  A deploy SSH session is kept
        # separate so health polling never interrupts a model that is still
        # loading.
        self._a800_tunnel_only = False
        # Model selection holds this across stop/config/connect/rollback and
        # calls recovery in the same thread. Health polling must not recreate
        # the previous forward in the middle of that transaction.
        self._a800_reconnect_lock = threading.RLock()
        self._a800_log_view: Optional[Dict[str, Any]] = None
        # A web-process restart must not make an SSH tunnel launched by this
        # tool look like an unrelated external server.  Reattach only when the
        # complete launch identity (target, local/remote ports, repo and
        # checkpoint) is present in the live ssh command line.
        self._reattach_a800_tunnel(config)
        try:
            from .baseline_management import BaselineManager
        except ImportError:
            from baseline_management import BaselineManager
        self.baselines = BaselineManager(self, EvalError)
        self._last_policy_health = None
        self._last_policy_health_at = 0.0
        self._recover_latest_session(config)

    @staticmethod
    def _a800_tunnel_matches(command: List[str], settings: Dict[str, Any]) -> bool:
        """Return whether *command* is this tool's configured A800 SSH tunnel.

        Matching the full immutable launch identity prevents attaching to an
        arbitrary ssh session merely because it forwards the same port.
        """
        if not command:
            return False
        try:
            executable = Path(str(command[0])).name
            local_port = int(settings.get("localPort"))
            remote_port = int(settings.get("remotePort"))
        except (TypeError, ValueError):
            return False
        if executable != "ssh":
            return False
        target = str(settings.get("sshTarget", "")).strip()
        remote_repo = str(settings.get("remoteRepo", "")).strip()
        checkpoint = str(settings.get("checkpoint", "")).strip()
        if not target or not remote_repo or not checkpoint:
            return False
        command_text = "\0".join(str(item) for item in command)
        tunnel = f"{local_port}:127.0.0.1:{remote_port}"
        required = (target, remote_repo, checkpoint, tunnel)
        return all(value in command_text for value in required)

    def _reattach_a800_tunnel(self, config: Dict[str, Any]) -> bool:
        """Reattach a still-running tunnel created by this tool.

        Only the local SSH process is reattached; the remote policy process is
        not probed, stopped, or restarted here.  If no exact match exists, the
        server remains external and the existing fail-closed behavior applies.
        """
        settings = (config or {}).get("a800", {})
        if not isinstance(settings, dict) or not settings.get("modelId"):
            return False
        if self.a800.status().get("running"):
            return True
        proc_root = Path("/proc")
        try:
            entries = list(proc_root.iterdir())
        except OSError:
            return False
        for entry in entries:
            if not entry.name.isdigit():
                continue
            try:
                pid = int(entry.name)
                raw = (entry / "cmdline").read_bytes()
                command = [part.decode("utf-8", errors="replace")
                           for part in raw.split(b"\0") if part]
            except (OSError, ValueError):
                continue
            if not self._a800_tunnel_matches(command, settings):
                continue
            try:
                pgid = os.getpgid(pid)
            except (OSError, ProcessLookupError):
                continue
            if self.a800.attach(
                pid,
                pgid,
                command,
                self._process_log_path(pid),
            ):
                self.a800_launch_settings = self._a800_identity(settings)
                self.external_server = False
                command_text = "\0".join(command)
                self._a800_tunnel_only = "2147483647" in command_text and "sleep" in command_text
                self._prepare_a800_log_view(settings, command, self.a800.log_path)
                return True
        return False

    @staticmethod
    def _process_log_path(pid: int, proc_root: Path = Path("/proc")) -> Optional[Path]:
        """Find the actual regular file used by an SSH process, never a pipe/device."""
        for descriptor in (2, 1):
            link = proc_root / str(pid) / "fd" / str(descriptor)
            try:
                path = Path(os.readlink(link))
                if not path.is_absolute():
                    continue
                metadata = path.stat()
                opened = link.stat()
                if (stat.S_ISREG(metadata.st_mode)
                        and (metadata.st_dev, metadata.st_ino) == (opened.st_dev, opened.st_ino)):
                    return path
            except (OSError, ValueError):
                continue
        return None

    def _a800_log_directory(self, settings: Dict[str, Any]) -> Path:
        identity = json.dumps(self._a800_identity(settings), sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(identity.encode()).hexdigest()[:16]
        return DEFAULT_CACHE_DIR / "policy_logs" / f"{slug(str(settings.get('modelId') or 'custom'))}-{digest}"

    def _new_a800_log_path(self, settings: Dict[str, Any], kind: str) -> Path:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        return self._a800_log_directory(settings) / f"{stamp}_{uuid.uuid4().hex[:8]}_{kind}.log"

    @staticmethod
    def _a800_start_command(line: bytes) -> Optional[List[str]]:
        match = re.match(rb"^\[[^\r\n]+\] START ([^\r\n]+)\r?\n?$", line)
        if not match:
            return None
        try:
            return shlex.split(match.group(1).decode("utf-8"))
        except (ValueError, UnicodeError):
            return []

    def _prepare_a800_log_view(self, settings: Dict[str, Any], command: List[str],
                               path: Optional[Path]) -> None:
        """Attribute an old shared log once, then follow only new owned output.

        Legacy history is bounded to 1 MiB. If its latest START belongs to a
        different launch (or is absent), start at EOF instead of guessing that
        old errors belong to the newly attached model. Later stderr is retained.
        """
        self._a800_log_view = None
        if path is None:
            return
        path = Path(path)
        view = {"path": str(path), "command": list(command), "buffer": b"", "pending": b"",
                "cursor": 0, "accept": True, "legacy": True, "historyMatched": False}
        try:
            view["legacy"] = path.resolve().parent != self._a800_log_directory(settings).resolve()
            with path.open("rb") as handle:
                metadata = os.fstat(handle.fileno())
                if not stat.S_ISREG(metadata.st_mode):
                    return
                view["inode"] = (metadata.st_dev, metadata.st_ino)
                if view["legacy"]:
                    handle.seek(max(0, metadata.st_size - 1024 * 1024))
                    data = handle.read(1024 * 1024)
                    headers = list(re.finditer(rb"(?m)^\[[^\r\n]+\] START [^\r\n]+", data))
                    if headers and self._a800_start_command(headers[-1].group()) == command:
                        view["buffer"] = data[headers[-1].start():][-24000:]
                        view["historyMatched"] = True
                    view["cursor"] = metadata.st_size
        except OSError:
            return
        self._a800_log_view = view

    def a800_log(self, max_bytes: int = 24000) -> str:
        """Current launch logs only; policy identity/health is checked separately."""
        max_bytes = max(1, min(int(max_bytes), 24000))
        settings = self.config_store.get()["a800"]
        with self.a800.lock:
            command, path = list(self.a800.command), self.a800.log_path
            if not command or not self._a800_tunnel_matches(command, settings):
                return "当前连接无专属启动日志；历史模型日志保留在原文件中。"
            tunnel_only = "2147483647" in "\0".join(command) and "sleep" in "\0".join(command)
            label = "仅 SSH 隧道日志，不含远端模型加载日志" if tunnel_only else "本次策略服务启动日志"
            heading = (f"{settings.get('modelId') or 'Policy'} · "
                       f"{settings.get('localPort')} → {settings.get('remotePort')} · {label}\n"
                       f"Checkpoint: {settings.get('checkpoint')}\n")
            if path is None:
                return heading + "当前进程没有可读取的独立日志文件。"
            view = self._a800_log_view
            if not view or view["path"] != str(path) or view["command"] != command:
                self._prepare_a800_log_view(settings, command, path)
                view = self._a800_log_view
            if not view:
                return heading + "当前日志文件不可读取。"
            if not view["legacy"]:
                return heading + self.a800.tail(max_bytes=max_bytes)
            try:
                with Path(path).open("rb") as handle:
                    metadata = os.fstat(handle.fileno())
                    if not stat.S_ISREG(metadata.st_mode):
                        return heading + "当前日志文件不是常规文件。"
                    if ((metadata.st_dev, metadata.st_ino) != view["inode"]
                            or metadata.st_size < view["cursor"]):
                        view.update(cursor=0, buffer=b"", pending=b"", accept=False,
                                    inode=(metadata.st_dev, metadata.st_ino), historyMatched=False)
                    handle.seek(view["cursor"])
                    data = handle.read(1024 * 1024)
                    view["cursor"] = handle.tell()
                lines = (view["pending"] + data).splitlines(keepends=True)
                view["pending"] = b""
                if lines and not lines[-1].endswith((b"\n", b"\r")):
                    view["pending"] = lines.pop()[-24000:]
                for line in lines:
                    launch_command = self._a800_start_command(line)
                    if launch_command is not None:
                        view["accept"] = launch_command == command
                        if view["accept"]:
                            view["buffer"] = b""
                            view["historyMatched"] = True
                    if view["accept"]:
                        view["buffer"] = (view["buffer"] + line)[-max_bytes:]
                text = view["buffer"]
                if view["accept"] and not view["pending"].startswith(b"["):
                    text = (text + view["pending"])[-max_bytes:]
                note = ("旧共享日志：仅显示匹配当前启动命令的段落。\n" if view["historyMatched"]
                        else "旧共享日志的历史无法归属当前连接；仅显示本次重附着后新增输出。\n")
                if view["cursor"] < metadata.st_size:
                    note += "日志新增较多，后续刷新将继续读取。\n"
                return heading + note + (text.decode("utf-8", errors="replace") or "当前连接暂无新增日志。")
            except OSError:
                return heading + "当前日志文件不可读取。"

    def _start_a800_tunnel_only(self, settings: Dict[str, Any]) -> Dict[str, Any]:
        """Attach a local forward to a remote server without launching it.

        The remote policy process intentionally survives a broken SSH forward.
        Reconnecting the forward must therefore not run deploy.sh again: that
        would race the existing process for the same remote port.
        """
        command = self._ssh_prefix(settings)
        command.extend([
            "-o", "ExitOnForwardFailure=yes",
            "-L", f"{settings['localPort']}:127.0.0.1:{settings['remotePort']}",
            settings["sshTarget"],
            (
                f"cd {shlex.quote(settings['remoteRepo'])} && "
                f"export SONGling_CHECKPOINT={shlex.quote(settings['checkpoint'])} && "
                "exec sleep 2147483647"
            ),
        ])
        DEFAULT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        status = self.a800.start(command, self._new_a800_log_path(settings, "tunnel"))
        self._a800_log_view = None
        self.a800_launch_settings = self._a800_identity(settings)
        self.external_server = False
        self._a800_tunnel_only = True
        return status

    def _recover_a800_tunnel(self, settings: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Reconnect a dead local forward to the exact configured server.

        Identity is checked by the normal policy ping after the forward is
        established.  If the remote port is empty or serves another model,
        the temporary forward is closed and the caller may perform a normal
        deploy.  No unknown remote process is stopped here.
        """
        if not settings.get("modelId") or self.a800.status().get("running"):
            return None
        if not self._a800_reconnect_lock.acquire(blocking=False):
            return None
        try:
            # A health request may have captured settings before a concurrent
            # model switch completed. Never reconnect that obsolete target.
            if self._a800_identity(settings) != self._a800_identity(self.config_store.get()["a800"]):
                return None
            if self.a800.status().get("running"):
                return None
            try:
                self._start_a800_tunnel_only(settings)
            except Exception:
                self._a800_tunnel_only = False
                return None
            deadline = time.monotonic() + 8.0
            target_url = f"ws://127.0.0.1:{settings['localPort']}"
            while time.monotonic() < deadline:
                result = self._policy_health_raw(url=target_url)
                if result.get("active"):
                    try:
                        self.baselines.validate_health(settings, result)
                    except Exception:
                        self.a800.stop()
                        self.a800_launch_settings = None
                        self._a800_tunnel_only = False
                        return None
                    return {**result, "reconnected": True}
                time.sleep(0.25)
            self.a800.stop()
            self.a800_launch_settings = None
            self._a800_tunnel_only = False
            return None
        finally:
            self._a800_reconnect_lock.release()

    def _recover_latest_session(self, config: Dict[str, Any]) -> None:
        root = Path(config["paths"]["recordings"]).expanduser()
        if not root.is_dir():
            return
        candidates = sorted(
            root.glob("*/manifest.json"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        for path in candidates:
            try:
                manifest = json.loads(path.read_text(encoding="utf-8"))
                status = str(manifest.get("status", ""))
                if status in {"finalized", "awaiting_review"}:
                    continue
                session = self._session_from_manifest(path.parent, manifest)
                process_info = (manifest.get("client", {}).get("process", {}) or {})
                if status == "running":
                    command = manifest.get("client", {}).get("command") or process_info.get("command") or []
                    attached = self.client.attach(
                        process_info.get("pid"),
                        process_info.get("pgid") or process_info.get("pid"),
                        command,
                        process_info.get("logPath"),
                        process_info.get("startedAt"),
                    )
                    if attached:
                        session["status"] = "running"
                        session["clientReattached"] = True
                        self.current = session
                        threading.Thread(
                            target=self._monitor_client,
                            args=(session["id"],),
                            daemon=True,
                            name=f"monitor-recovered-{session['id'][:8]}",
                        ).start()
                        return
                self.current = session
                return
            except (OSError, ValueError, KeyError, TypeError):
                continue

    def _session_from_manifest(self, package_dir: Path, manifest: Dict[str, Any]) -> Dict[str, Any]:
        """Restore package identity from its snapshot, never the loaded model."""
        status = manifest["status"]
        runtime_status = ("recovery_required"
                          if status in {"preparing", "running", "stopping", "stop_failed"} else status)
        task, rollout, model = manifest["task"], manifest["rollout"], manifest["model"]
        return {
            "id": manifest["sessionId"], "status": runtime_status,
            "package": package_dir.name, "packagePath": str(package_dir),
            "taskId": task["id"], "rollout": int(rollout["rollout"]),
            "rolloutCode": rollout["code"], "category": rollout["category"],
            "layoutId": manifest.get("layout", {}).get("id"),
            "evaluationSet": manifest.get("layout", {}).get("evaluationSet"),
            "modelId": model["id"], "modelCheckpoint": model.get("checkpoint"),
            "instruction": task.get("instruction", rollout.get("prompt", "")),
            "instructionPreset": task.get("instructionPreset", rollout.get("promptPreset", "")),
            "instructionSource": task.get("instructionSource", rollout.get("promptSource", "task_catalog.rollout.prompt")),
            "attempt": model.get("attempt", 1), "operator": manifest.get("operator", ""),
            "startedAt": manifest.get("createdAt"),
            "stoppedAt": manifest.get("stop", {}).get("stoppedAt") or manifest.get("updatedAt"),
            "recordingStarted": bool(runtime_status == "recovery_required"
                                     and manifest.get("recording", {}).get("started")),
            "recordingCaptured": bool(manifest.get("recording", {}).get("started")),
            "recordingSaved": bool(manifest.get("recording", {}).get("started")
                                   and self._recording_stop_saved(
                                       manifest.get("recording", {}).get("stopResponse", {}))),
            "manifest": manifest, "recoveredFromStatus": status,
        }

    def refresh_config(self) -> Dict[str, Any]:
        config = self.config_store.get()
        self.layouts.set_root(Path(config["paths"]["layouts"]))
        self.dcs.set_url(config["collectionServer"]["url"])
        return config

    def _rgb_settings(self, config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        source = config if config is not None else self.config_store.get()
        settings = source.get("rgbController", {})
        return settings if isinstance(settings, dict) else {}

    def start_idle_rgb_screen(self) -> Dict[str, Any]:
        """Start the black pre-stimulus window used by a T1 rollout."""
        settings = self._rgb_settings(self.refresh_config())
        if self.robot_code != "songling" or not settings.get("enabled", True):
            return self.rgb_idle_player.status()
        if self.rgb_idle_player.status().get("running"):
            return self.rgb_idle_player.status()
        if self.rgb_player.status().get("running"):
            return self.rgb_idle_player.status()
        script = Path(str(settings.get("script", RGB_PLAYER_SCRIPT))).expanduser()
        if not script.is_file() or not os.access(str(script), os.X_OK):
            return {**self.rgb_idle_player.status(), "error": f"RGB 黑屏播放器不可执行：{script}"}
        command = [
            str(script), "--black",
            "--monitor", str(int(settings.get("monitor", 1))),
        ]
        log_path = self.config_store.path.with_name("rgb_idle_screen.log")
        status = self.rgb_idle_player.start(command, log_path, cwd=script.parent, env=os.environ.copy())
        time.sleep(0.1)
        result = self.rgb_idle_player.status()
        if result.get("returncode") is not None and not result.get("running"):
            return {**result, "error": "RGB 黑屏播放器启动失败，请检查 rgb_idle_screen.log"}
        return status

    def stop_idle_rgb_screen(self) -> Dict[str, Any]:
        if not self.rgb_idle_player.status().get("owned"):
            return self.rgb_idle_player.status()
        return self.rgb_idle_player.stop(interrupt_timeout=2.0, term_timeout=1.0)

    def _start_t1_rgb_player(
        self,
        rollout: Dict[str, Any],
        package_dir: Path,
        config: Dict[str, Any],
        manifest: Dict[str, Any],
        requested_sequence: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Start the existing fullscreen color player for T1 only.

        The process is owned by the orchestrator and is recorded in the
        package manifest.  It is intentionally started after rosbag readiness
        and stopped with the client so the stimulus window is part of the
        same rollout lifecycle.
        """
        sequence = parse_t1_rgb_sequence(rollout, requested_sequence)
        if sequence is None:
            return None
        settings = self._rgb_settings(config)
        details: Dict[str, Any] = {
            "enabled": bool(settings.get("enabled", True)),
            "required": bool(settings.get("required", False)),
            "sequence": sequence,
            "initialColor": "#000000",
            "preSequenceState": "black",
            "blackLeadSec": float(settings.get("blackLeadSec", 3.0)),
            "postBlackSec": float(settings.get("postBlackSec", 3.0)),
            "durationSec": float(settings.get("durationSec", 2.0)),
            # The sequence command is intentionally started with delay 0 after
            # the black lead so the black window remains behind it.
            "startupDelaySec": 0.0,
            "monitor": int(settings.get("monitor", 1)),
            "script": str(settings.get("script", RGB_PLAYER_SCRIPT)),
        }
        manifest["rgbStimulus"] = details
        if not details["enabled"]:
            details.update({"status": "disabled", "started": False})
            return details
        script = Path(details["script"]).expanduser()
        if not script.is_file() or not os.access(str(script), os.X_OK):
            error = f"RGB 播放器不可执行：{script}"
            details.update({"status": "failed", "started": False, "error": error})
            if details["required"]:
                raise EvalError(error, 409, "rgb_player_not_found")
            manifest.setdefault("warnings", []).append(error)
            return details
        black_status = self.start_idle_rgb_screen()
        if black_status.get("error"):
            details.update({"status": "failed", "started": False, "blackProcess": black_status,
                            "error": black_status["error"]})
            if details["required"]:
                raise EvalError(details["error"], 409, "rgb_black_screen_failed")
            manifest.setdefault("warnings", []).append(details["error"])
            return details
        details.update({"status": "black_waiting", "started": True, "blackStartedAt": now_iso(),
                        "blackProcess": black_status})
        self._event(package_dir, "rgb_black_screen_started", details)
        return details

    def _prepare_t1_start_sync(self, session: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Give this Client and display player a fresh, session-bound gate.

        The sequence itself remains evaluator metadata. The Client receives
        only timing/count information, never color names in its instruction.
        """
        manifest = session["manifest"]
        stimulus = manifest.get("rgbStimulus") or {}
        if (self.robot_code != "songling" or session.get("taskId") != "T1"
                or not stimulus.get("enabled") or stimulus.get("status") != "black_waiting"):
            return None
        package_dir = Path(session["packagePath"])
        sync_dir = package_dir / "t1_sync"
        sync_dir.mkdir(exist_ok=False)
        duration = float(stimulus["durationSec"])
        count = len(stimulus["sequence"])
        descriptor = {
            "protocol": "t1_start_sync_v1", "sessionId": session["id"],
            "nonce": secrets.token_hex(24), "parentPid": os.getpid(),
            "timeoutSec": 120.0, "colorCount": count,
            "colorDurationSec": duration, "sequenceDurationSec": count * duration,
            "observationTimeoutSec": count * (120.0 + duration) + 30.0,
            "policyMode": "per_color_inference_gated",
            "colorDurationIsMinimum": True,
            "displayEventsPath": str((package_dir / "rgb_display_events.jsonl").resolve()),
        }
        atomic_json(sync_dir / "session.json", descriptor)
        sync = {
            **descriptor, "directory": str(sync_dir.resolve()),
            "phase": "waiting_client_ready", "createdAt": now_iso(),
            "observationOnlyChunks": count - 1,
            "lastChunkExecutionAfterBlackRequired": True,
            "lastChunkExecutedAfterBlack": None,
            "captureDoesNotEstablishModelMemory": True,
        }
        stimulus["startSync"] = sync
        session["t1Phase"] = sync["phase"]
        atomic_json(package_dir / "manifest.json", manifest)
        return sync

    @staticmethod
    def _t1_sync_identity(sync: Dict[str, Any]) -> Dict[str, Any]:
        return {key: sync[key] for key in ("protocol", "sessionId", "nonce")}

    def _cancel_t1_start_sync(self, session: Optional[Dict[str, Any]], reason: str) -> None:
        if not session:
            return
        sync = (session.get("manifest", {}).get("rgbStimulus") or {}).get("startSync")
        if not sync:
            return
        try:
            atomic_json(Path(sync["directory"]) / "cancel.json", {
                **self._t1_sync_identity(sync), "reason": str(reason),
                "wallTimeSec": time.time(), "monotonicTimeSec": time.monotonic(),
            })
        except OSError as exc:
            # Disk failure must never prevent halt/hold and recorder cleanup.
            session["manifest"].setdefault("warnings", []).append(
                f"T1 cancellation marker could not be written: {exc}")

    def _assert_t1_start_active(self, session: Dict[str, Any], *, require_player: bool = False) -> None:
        self._motion_gate()
        with self.lock:
            if (not self.current or self.current.get("id") != session["id"]
                    or self.current.get("status") != "running"):
                raise EvalError("T1 启动等待已取消；不会放行动作", 409, "t1_sync_cancelled")
            if not self.client.status().get("running"):
                raise EvalError("T1 Client 在同步完成前已退出", 409, "t1_client_exited")
        if require_player and not self.rgb_player.status().get("running"):
            raise EvalError("T1 灯序列播放器在观察完成前已退出", 409, "t1_player_exited")

    def _wait_t1_sync_file(self, session: Dict[str, Any], filename: str,
                           timeout: float, *, require_player: bool = False) -> Dict[str, Any]:
        sync = session["manifest"]["rgbStimulus"]["startSync"]
        sync_dir = Path(sync["directory"])
        deadline = time.monotonic() + timeout
        while True:
            self._assert_t1_start_active(session, require_player=require_player)
            if (sync_dir / "cancel.json").exists():
                raise EvalError("T1 同步已取消；不会放行动作", 409, "t1_sync_cancelled")
            source = sync_dir / filename
            if source.exists():
                try:
                    max_bytes = 65536 + (int(sync["colorCount"]) * 32768
                                         if filename == "observation_complete.json" else 0)
                    if source.stat().st_size > max_bytes:
                        raise ValueError("同步记录过大")
                    record = json.loads(source.read_text(encoding="utf-8"))
                    if not isinstance(record, dict) or any(
                        record.get(key) != value for key, value in self._t1_sync_identity(sync).items()
                    ):
                        raise ValueError("会话身份不匹配")
                except (OSError, ValueError) as exc:
                    raise EvalError(f"T1 {filename} 无效：{exc}", 409, "t1_sync_invalid")
                return record
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise EvalError(f"等待 T1 {filename} 超时；不会放行动作", 409, "t1_sync_timeout")
            self.motion_cancel.wait(min(0.05, remaining))

    def _synchronize_t1_start(self, session: Dict[str, Any], config: Dict[str, Any]) -> None:
        """Keep the home hold until all color inferences finish and black is confirmed."""
        manifest = session["manifest"]
        sync = manifest["rgbStimulus"]["startSync"]
        package_dir = Path(session["packagePath"])
        try:
            ready = self._wait_t1_sync_file(session, "client_ready.json", sync["timeoutSec"])
            sync["clientReadyAt"] = now_iso()
            # These are provenance summaries, not images or claims of memory.
            sync["clientReady"] = ready
            sync["nativeTemporalCapability"] = copy.deepcopy(ready.get("temporalCapability"))
            sync["phase"] = session["t1Phase"] = "observing_colors"
            atomic_json(package_dir / "manifest.json", manifest)
            self._event(package_dir, "t1_client_ready", ready)
            with self.lock:
                self._assert_t1_start_active(session)
            self._start_t1_sequence_player(package_dir, config, manifest)
            complete = self._wait_t1_sync_file(
                session, "observation_complete.json", sync["observationTimeoutSec"], require_player=True)
            if (type(complete.get("completedColorCount")) is not int
                    or complete.get("completedColorCount") != sync["colorCount"]
                    or complete.get("observationOnlyChunks") != sync["colorCount"] - 1
                    or complete.get("finalBlackConfirmed") is not True
                    or complete.get("lastChunkRetained") is not True):
                raise EvalError("T1 逐色推理或最终黑屏确认不完整；不会放行动作", 409, "t1_observation_incomplete")
            if (Path(sync["directory"]) / "first_frame_ready.json").is_file():
                sync["firstFrameReady"] = self._wait_t1_sync_file(
                    session, "first_frame_ready.json", 0, require_player=True)
            sync["observationCompleteAt"] = now_iso()
            sync["observationComplete"] = complete
            sync["phase"] = session["t1Phase"] = "waiting_execute"
            atomic_json(package_dir / "manifest.json", manifest)
            self._event(package_dir, "t1_observation_complete", complete)
            permit = {**self._t1_sync_identity(sync), "kind": "execute_permit",
                      "wallTimeSec": time.time(), "monotonicTimeSec": time.monotonic()}
            permit_path = Path(sync["directory"]) / "execute.json"
            pending_path = Path(sync["directory"]) / "execute.pending.json"
            # Complete all file creation before surrendering the existing
            # holder. Only a same-directory rename remains at the handoff.
            atomic_json(pending_path, permit)
            # A normal stop changes the session status without necessarily
            # setting motion_cancel. Serialize its status change against the
            # short hold handoff and permit write, never against the waits.
            with self.lock:
                self._assert_t1_start_active(session, require_player=True)
                if (Path(sync["directory"]) / "cancel.json").exists():
                    raise EvalError("T1 同步已取消；不会放行动作", 409, "t1_sync_cancelled")
                arms, held_target = None, None
                if self._executes_actions(config):
                    arms = self._arms()
                    old_hold = arms.status()
                    if old_hold.get("holding"):
                        held_target = copy.deepcopy(old_hold.get("holdingTarget"))
                        if not isinstance(held_target, dict):
                            raise EvalError("T1 无法确认当前持位目标；不会交接动作", 409, "t1_hold_target_missing")
                try:
                    if arms is not None and hasattr(arms, "release_hold"):
                        arms.release_hold()
                    self._motion_gate()
                    os.replace(str(pending_path), str(permit_path))
                except Exception:
                    # No permit exists, so this Client could not have moved.
                    # Restore exactly the surrendered target, only while this
                    # session still owns startup. A stop owns its own holder.
                    if (held_target is not None and not permit_path.exists()
                            and self.current and self.current.get("id") == session["id"]
                            and self.current.get("status") == "running"
                            and not self.motion_cancel.is_set()):
                        try:
                            self._motion_gate()
                            restored = arms.hold(target=held_target)
                        except Exception as restore_error:
                            restored = {"success": False, "error": str(restore_error)}
                        sync["failedPermitHoldRestore"] = restored
                        if restored.get("success") is not True:
                            self.motion.update({"emergencyStopLatched": True, "state": "emergency_stopped",
                                                "error": restored.get("error", "T1 持位恢复失败")})
                            self.motion_cancel.set()
                            try:
                                self._persist_motion_latch()
                            except OSError as latch_error:
                                manifest.setdefault("warnings", []).append(f"T1 hold failure latch write failed: {latch_error}")
                    raise
                sync["phase"] = session["t1Phase"] = "executing"
                sync["executePermittedAt"] = now_iso()
                sync["executePermittedAfterBlack"] = True
            # Once granted, the Client may already be moving. A late journal
            # failure must not restore the previous home target or cancel a
            # successful handoff. The durable execute.json is the evidence.
            try:
                atomic_json(package_dir / "manifest.json", manifest)
                self._event(package_dir, "t1_execute_permitted", permit)
            except Exception as journal_error:
                manifest.setdefault("warnings", []).append(
                    f"T1 execute permit published; subsequent journal write failed: {journal_error}")
        except Exception as exc:
            self._cancel_t1_start_sync(session, str(exc))
            sync["phase"] = session["t1Phase"] = "cancelled"
            sync["error"] = str(exc)
            atomic_json(package_dir / "manifest.json", manifest)
            raise

    def _start_t1_sequence_player(self, package_dir: Path, config: Dict[str, Any], manifest: Dict[str, Any]) -> Dict[str, Any]:
        """Start the color sequence above the already-open black window."""
        details = manifest.get("rgbStimulus") or {}
        if not details.get("enabled") or not details.get("sequence"):
            return self.rgb_player.status()
        script = Path(str(details.get("script", RGB_PLAYER_SCRIPT))).expanduser()
        command = [
            str(script), str(details["sequence"]),
            "--duration", str(details.get("durationSec", 2.0)),
            "--startup-delay", "0",
            "--monitor", str(details.get("monitor", 1)),
        ]
        sync = details.get("startSync")
        if sync:
            command.extend([
                "--events-file", sync["displayEventsPath"],
                "--session-id", sync["sessionId"], "--sync-nonce", sync["nonce"],
                "--advance-dir", sync["directory"],
            ])
        with self.lock:
            if sync:
                # A stop between ready and this process spawn must win.
                if not self.current or self.current.get("id") != sync["sessionId"]:
                    raise EvalError("T1 session 已改变", 409, "t1_sync_cancelled")
                self._assert_t1_start_active(self.current)
            status = self.rgb_player.start(
                command,
                package_dir / "rgb_player.log",
                cwd=script.parent,
                env=os.environ.copy(),
            )
        time.sleep(0.1)
        status = self.rgb_player.status()
        if status.get("returncode") is not None and not status.get("running"):
            error = "RGB 序列播放器启动失败，请检查 rgb_player.log"
            details.update({"status": "failed", "sequenceStarted": False, "sequenceProcess": status, "error": error})
            if details.get("required", False):
                raise EvalError(error, 409, "rgb_player_start_failed")
            manifest.setdefault("warnings", []).append(error)
            return status
        details.update({"status": "running", "sequenceStarted": True, "sequenceStartedAt": now_iso(),
                        "sequenceCommand": command, "sequenceProcess": status})
        self._event(package_dir, "rgb_stimulus_started", details)
        return status

    def _wait_t1_black_lead(self, session_id: str, package_dir: Path, manifest: Dict[str, Any]) -> None:
        """Hold the T1 black screen before recording or policy observations.

        The black lead is deliberately outside the recording and Client
        lifecycle. Use the cancellation event instead of a single sleep so
        an operator stop during this preparation phase cannot fall through to
        starting the recorder or Client after the stop request.
        """
        stimulus = manifest.get("rgbStimulus") or {}
        if stimulus.get("status") != "black_waiting":
            return
        lead_sec = max(0.0, float(stimulus.get("blackLeadSec", 3.0)))
        deadline = time.monotonic() + lead_sec
        while True:
            remaining = deadline - time.monotonic()
            with self.lock:
                active = bool(self.current and self.current.get("id") == session_id
                              and self.current.get("status") == "preparing")
            if self.motion_cancel.is_set() or not active:
                raise EvalError(
                    "T1 黑屏前导期间收到停止请求，未启动录制或 Client",
                    409,
                    "rollout_cancelled",
                )
            if remaining <= 0:
                break
            self.motion_cancel.wait(timeout=min(remaining, 0.1))
        stimulus["blackLeadCompletedAt"] = now_iso()
        stimulus["preSequenceState"] = "black_complete"
        manifest["updatedAt"] = now_iso()
        atomic_json(package_dir / "manifest.json", manifest)
        self._event(package_dir, "rgb_black_lead_completed", stimulus)

    def _stop_t1_rgb_player(self, package_dir: Optional[Path] = None) -> Dict[str, Any]:
        status = self.rgb_player.status()
        if not status.get("owned"):
            return status
        result = self.rgb_player.stop(interrupt_timeout=2.0, term_timeout=1.0)
        if package_dir is not None:
            try:
                self._event(package_dir, "rgb_stimulus_stopped", {"process": result})
            except Exception:
                pass
        return result

    def _hold_t1_post_black(self, session: Dict[str, Any], reason: str) -> None:
        """Keep the T1 display black before closing a naturally-ended recording.

        The sequence player turns black after its final color, but a client can
        finish at the same moment as that transition.  Stop the sequence,
        expose the already-running black window, and hold it while the recorder
        is still active.  Manual/direct stops intentionally skip this tail so
        their recording boundary remains the operator stop request.
        """
        if reason not in {"client_completed", "client_failed"}:
            return
        manifest = session.get("manifest") or {}
        stimulus = manifest.get("rgbStimulus") or {}
        if (
            self.robot_code != "songling"
            or not stimulus.get("enabled")
            or not stimulus.get("started")
        ):
            return
        package_dir = Path(session["packagePath"])
        try:
            sequence_stop = self._stop_t1_rgb_player(package_dir)
        except Exception as exc:
            sequence_stop = {"owned": False, "error": str(exc)}
        try:
            black_status = self.start_idle_rgb_screen()
        except Exception as exc:
            black_status = {"owned": False, "error": str(exc)}
        try:
            hold_sec = max(0.0, float(stimulus.get("postBlackSec", 3.0)))
        except (TypeError, ValueError):
            hold_sec = 3.0
        started_at = now_iso()
        stimulus["postSequenceBlack"] = {
            "startedAt": started_at,
            "requestedSec": hold_sec,
            "sequenceStop": sequence_stop,
            "blackProcess": black_status,
            "ready": not bool(black_status.get("error")),
        }
        if black_status.get("error"):
            manifest.setdefault("warnings", []).append(
                f"T1 结束黑屏启动失败：{black_status['error']}"
            )
        manifest["updatedAt"] = started_at
        atomic_json(package_dir / "manifest.json", manifest)
        self._event(package_dir, "rgb_post_black_started", stimulus["postSequenceBlack"])
        if hold_sec > 0:
            time.sleep(hold_sec)
        completed_at = now_iso()
        stimulus["postSequenceBlack"].update({"completedAt": completed_at})
        manifest["updatedAt"] = completed_at
        atomic_json(package_dir / "manifest.json", manifest)
        self._event(package_dir, "rgb_post_black_completed", stimulus["postSequenceBlack"])

    def _arms(self):
        if self.robot_code != "songling":
            raise EvalError("当前机器人没有配置软件停止/归位适配器", 409, "arm_control_unavailable")
        with self.lock:
            if self.arm_controller is None:
                try:
                    from .arm_control import PiperArmController
                except ImportError:
                    from arm_control import PiperArmController
                self.arm_controller = PiperArmController(self.config_store.get())
            if hasattr(self.arm_controller, "config"):
                self.arm_controller.config = self.config_store.get()
            # The controller rechecks this immediately before each publication,
            # including when an incident marker appears during an active home.
            self.arm_controller.motion_inhibit_check = self._assert_motion_not_inhibited
            return self.arm_controller

    def _motion_inhibition(self) -> Dict[str, Any]:
        path = self.motion_inhibit_path
        default_reason = "事故保护已禁止机械臂动作；网页不能解除，请保留现场并完成独立检查"
        try:
            path.lstat()
        except FileNotFoundError:
            return {"inhibited": False, "inhibitReason": None, "inhibitPath": str(path)}
        except OSError as exc:
            return {"inhibited": True, "inhibitReason": f"无法核对事故保护标记，已禁止动作：{exc}", "inhibitPath": str(path)}
        reason = default_reason
        try:
            if not path.is_file():
                return {"inhibited": True, "inhibitReason": default_reason + "（保护标记不是普通文件）", "inhibitPath": str(path)}
            marker = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(marker, dict) and isinstance(marker.get("reason"), str) and marker["reason"].strip():
                reason = marker["reason"].strip()
        except (OSError, ValueError):
            reason = default_reason + "（保护标记无法读取）"
        # Existence is the lock. No JSON boolean or normal reset request can
        # disable it, and this application never removes or rewrites the file.
        return {"inhibited": True, "inhibitReason": reason, "inhibitPath": str(path)}

    def _assert_motion_not_inhibited(self) -> None:
        inhibition = self._motion_inhibition()
        if inhibition["inhibited"]:
            self.motion_cancel.set()
            raise EvalError(inhibition["inhibitReason"], 423, "motion_inhibited")

    def _motion_gate(self) -> None:
        self._assert_motion_not_inhibited()
        with self.lock:
            if self.motion["emergencyStopLatched"] or self.motion_cancel.is_set():
                raise EvalError("软件停止已锁存；请先确认现场并执行独立归位", 409, "software_stop_latched")

    def _persist_motion_latch(self) -> None:
        atomic_json(self.motion_latch_path, {
            "latched": self.motion["emergencyStopLatched"], "updatedAt": now_iso(),
            "reason": self.motion.get("error"), "error": self.motion.get("error"),
            "lastHomeResult": self.motion.get("lastHomeResult"),
            "lastHoldResult": self.motion.get("lastHoldResult"),
            "kind": "software_stop", "physicalEmergencyStop": False,
        })

    def _motion_status(self) -> Dict[str, Any]:
        settings = self.config_store.get().get("armMotion", {})
        with self.lock:
            result = copy.deepcopy(self.motion)
            rollout_stopping = bool(self.current and self.current.get("status") == "stopping")
        result.update({
            "available": self.robot_code == "songling",
            "configured": bool(settings.get("homePoseByTask") or settings.get("homePose")),
            "enabled": settings.get("enabled") is True,
            "softwareOnly": True,
            "beforeRollout": settings.get("beforeRollout") is True,
            "afterRollout": settings.get("afterRollout") is True,
            "stopInProgress": self.software_stop_lock.locked() or rollout_stopping,
            "stopModes": ["direct", "return_home"],
        })
        result.update(self._motion_inhibition())
        if result["inhibited"]:
            result["available"] = False
            result["controller"] = {"available": False, "message": result["inhibitReason"]}
        elif self.robot_code == "songling":
            try:
                controller = self._arms()
                result["controller"] = controller.status() if hasattr(controller, "status") else {}
            except Exception as exc:
                result["controller"] = {"available": False, "error": str(exc)}
        return result

    @staticmethod
    def _executes_actions(config: Dict[str, Any]) -> bool:
        arguments = config["client"].get("arguments", [])
        return "--execute-actions" in arguments and "--dry-run" not in arguments

    def _session_executes_actions(self, session: Dict[str, Any]) -> bool:
        command = session.get("manifest", {}).get("client", {}).get("command")
        if command:
            return self._client_dry_run(command) is False
        return session.get("manifest", {}).get("armMotion", {}).get("executeActions") is True

    @staticmethod
    def _task_home_settings(settings: Dict[str, Any], task_id: Optional[str]) -> Dict[str, Any]:
        try:
            return resolve_home_settings(settings, task_id)
        except ValueError as exc:
            raise EvalError(str(exc), 409, "home_pose_required") from exc

    def _run_home(self, settings: Dict[str, Any], phase: str, session: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self._assert_motion_not_inhibited()
        if not settings.get("homePose"):
            raise EvalError("尚未配置训练首帧均值初始位", 409, "home_pose_required")
        if not self.motion_lock.acquire(blocking=False):
            raise EvalError("归位操作正在进行", 409, "arm_motion_busy")
        result = None
        try:
            self._motion_gate()
            with self.lock:
                self.motion.update({"state": phase, "error": None})
            result = self._arms().home(settings, self.motion_cancel)
            with self.lock:
                self.motion["lastHomeResult"] = copy.deepcopy(result)
            if not isinstance(result, dict) or result.get("success") is not True:
                failure = result if isinstance(result, dict) else {}
                raise EvalError(failure.get("error", "归位未成功"), 409, failure.get("code", "home_failed"))
            self._motion_gate()
            with self.lock:
                self.motion["lastHomeResult"] = result
                self.motion["state"] = "idle"
            return result
        except Exception as exc:
            # A failed home must not turn suspect feedback into another target.
            # Reuse only a command this particular home actually published, and
            # serialize fallback against the user's newer software stop. A stop
            # arriving during this fixed-target hold coalesces with it.
            stop_leader = self.software_stop_lock.acquire(blocking=False)
            try:
                with self.lock:
                    should_hold = stop_leader and not (
                        self.motion["emergencyStopLatched"] or self.motion_cancel.is_set()
                    )
                if should_hold:
                    target = result.get("lastCommand") if isinstance(result, dict) else None
                    hold_result = {"success": False, "skipped": True,
                                   "stoppedConfirmed": False, "code": "home_published_no_command",
                                   "error": "归位未发布目标，未自动发送保持指令"}
                    if isinstance(result, dict) and result.get("partialCommand"):
                        hold_result.update(code="home_partial_publication",
                                           error="归位仅部分机械臂发布成功；未猜测另一侧保持目标")
                    if target is not None:
                        try:
                            self._assert_motion_not_inhibited()
                            hold_result = self._arms().hold(target=target)
                        except Exception as hold_exc:
                            hold_result = {"success": False, "error": str(hold_exc),
                                           "stoppedConfirmed": False}
                    with self.lock:
                        self.motion["lastHoldResult"] = hold_result
            finally:
                if stop_leader:
                    self.software_stop_lock.release()
            with self.lock:
                if not isinstance(result, dict):
                    self.motion["lastHomeResult"] = {"success": False, "error": str(exc)}
                self.motion["emergencyStopLatched"] = True
                self.motion_cancel.set()
                self.motion["state"] = "emergency_stopped"
                self.motion["error"] = str(exc)
            self._persist_motion_latch()
            raise
        finally:
            self.motion_lock.release()

    def capture_home(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        self._assert_motion_not_inhibited()
        if payload.get("confirm") is not True:
            raise EvalError("保存初始位需要明确确认", 409, "confirmation_required")
        if not self.start_lock.acquire(blocking=False):
            raise EvalError("评测或归位操作正在进行", 409, "arm_motion_busy")
        try:
            self._require_idle_arms()
            result = self._arms().capture_home()
            if result.get("success") is not True:
                raise EvalError(result.get("error", "读取初始位失败"), 409, result.get("code", "home_capture_failed"))
            if self.software_stop_lock.locked():
                raise EvalError("软件停止尚未完成，未保存初始位", 409, "software_stop_in_progress")
            self._assert_motion_not_inhibited()
            self.config_store.save({"armMotion": {"enabled": True, "beforeRollout": True, "afterRollout": True, "homePose": result["homePose"]}})
            return {"success": True, "homePose": result["homePose"], **self.current_status()}
        finally:
            self.start_lock.release()

    def _require_idle_arms(self) -> None:
        if self.software_stop_lock.locked():
            raise EvalError("软件停止尚未完成，请等待保持结果", 409, "software_stop_in_progress")
        with self.lock:
            if self.current and self.current.get("status") in {"preparing", "running", "stopping", "stop_failed", "recovery_required", "finalizing"}:
                raise EvalError("评测或录制尚未停止，不能归位或保存初始位", 409, "rollout_running")
        if self.client.status()["running"] or self.motion_lock.locked():
            raise EvalError("Client 或归位仍在运行", 409, "arm_motion_busy")
        dcs = self.dcs.status()
        if dcs.get("is_collecting"):
            raise EvalError("录制仍在进行，不能归位", 409, "collection_active")
        if self.current and any(Path(self.current["packagePath"]).rglob("*.active")):
            raise EvalError("录制文件尚未关闭，不能归位", 409, "recording_not_closed")

    def home_robot(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        self._assert_motion_not_inhibited()
        if payload.get("confirm") is not True:
            raise EvalError("归位会移动机械臂，需要明确确认", 409, "confirmation_required")
        if not self.start_lock.acquire(blocking=False):
            raise EvalError("评测或归位操作正在进行", 409, "arm_motion_busy")
        try:
            self._require_idle_arms()
            with self.lock:
                session = self.current
                frozen = (session.get("manifest", {}).get("armMotion", {}).get("settings")
                          if session and session.get("status") != "finalized" else None)
            # A stopped/recovered attempt returns to the exact pose selected
            # when it started, even if the UI or task registry has changed.
            settings = (copy.deepcopy(frozen) if frozen is not None else
                        self._task_home_settings(self.config_store.get().get("armMotion", {}),
                                                 payload.get("taskId")))
            if not settings.get("homePose"):
                raise EvalError("尚未配置训练首帧均值初始位", 409, "home_pose_required")
            with self.lock:
                self._assert_motion_not_inhibited()
                if self.software_stop_lock.locked():
                    raise EvalError("软件停止尚未完成，请等待保持结果", 409, "software_stop_in_progress")
                if self.motion["emergencyStopLatched"] and payload.get("resetEmergency") is not True:
                    raise EvalError("需明确确认解除软件停止并归位", 409, "software_stop_latched")
                self.motion["emergencyStopLatched"] = False
                self.motion_cancel.clear()
            try:
                result = self._run_home(settings, "returning_home")
                self._persist_motion_latch()
            except Exception:
                with self.lock:
                    self.motion["emergencyStopLatched"] = True
                    self.motion_cancel.set()
                self._persist_motion_latch()
                raise
            return {"success": True, "home": result, **self.current_status()}
        finally:
            self.start_lock.release()

    def emergency_stop(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Software stop only: halt owned client, hold arms, clean recording asynchronously."""
        leader = self.software_stop_lock.acquire(blocking=False)
        with self.lock:
            requested = payload.get("sessionId")
            session = self.current if self.current and self.current.get("status") in {
                "preparing", "running", "stopping", "stop_failed", "recovery_required"
            } else None
            must_hold = self.motion_lock.locked() or bool(session and self._session_executes_actions(session)) or (
                self.robot_code == "songling" and self._executes_actions(self.config_store.get())
            )
            self.motion_cancel.set()
            self.motion.update({"emergencyStopLatched": True, "state": "emergency_stopped"})
            if leader:
                self.motion["error"] = None
                if session:
                    session["status"] = "stopping"
                    session["manifest"]["softwareStop"] = {
                        "requestedAt": now_iso(), "physicalEmergencyStop": False,
                        "requestedSessionId": requested,
                        "staleSessionRequest": requested is not None and requested != session["id"],
                    }
        # Every request immediately suppresses owned publishers. Repeated clicks
        # share the existing hold/cleanup instead of spawning competing workers.
        process = self.client.halt_now()
        self._cancel_t1_start_sync(session, "software_stop")
        if not leader:
            return {"success": True, "softwareOnly": True, "alreadyStopping": True, **self.current_status()}
        try:
            if session and not session["manifest"].get("recording", {}).get("closedConfirmedAt"):
                self._begin_recording_stop(session)
            hold_result = {"success": True, "skipped": True}
            inhibition = self._motion_inhibition()
            if inhibition["inhibited"]:
                hold_result = {"success": False, "skipped": True, "code": "motion_inhibited",
                               "error": inhibition["inhibitReason"], "stoppedConfirmed": False}
            elif must_hold:
                try:
                    self._assert_motion_not_inhibited()
                    hold_result = self._arms().hold()
                except Exception as exc:
                    hold_result = {"success": False, "error": str(exc)}
            with self.lock:
                self.motion["lastHoldResult"] = hold_result
                if hold_result.get("success") is not True:
                    self.motion["error"] = hold_result.get("error", "软件保持未确认，请使用实体急停")
                if session:
                    session["manifest"]["softwareStop"].update({"hold": hold_result, "client": process})
                    try:
                        atomic_json(Path(session["packagePath"]) / "manifest.json", session["manifest"])
                    except OSError as exc:
                        self.motion["error"] = f"停止已执行，记录写入失败：{exc}"
            try:
                self._persist_motion_latch()
            except OSError as exc:
                with self.lock:
                    self.motion["error"] = f"停止已执行，锁存持久化失败：{exc}"
            with self.lock:
                launch_cleanup = session is not None and not self._emergency_cleanup_running
                if launch_cleanup:
                    self._emergency_cleanup_running = True
            if launch_cleanup:
                def cleanup():
                    try:
                        # A preparation request may still be unwinding a
                        # cancelled home or recorder start. Stop never waits.
                        with self.start_lock:
                            self._finish_rollout(session["id"], "software_stop", process.get("returncode"))
                    except Exception as exc:
                        with self.lock:
                            self.motion["error"] = str(exc)
                    finally:
                        with self.lock:
                            self._emergency_cleanup_running = False
                threading.Thread(target=cleanup, daemon=True, name="software-stop-cleanup").start()
            return {"success": True, "softwareOnly": True, "hold": hold_result, **self.current_status()}
        finally:
            self.software_stop_lock.release()

    def policy_url(self) -> str:
        config = self.config_store.get()
        return f"ws://127.0.0.1:{config['a800']['localPort']}"

    def policy_health(self, reset: bool = False) -> Dict[str, Any]:
        result = self._policy_health_raw(reset)
        # A dropped SSH forward can leave the remote model healthy while the
        # local mapped port returns ECONNREFUSED. Reattach only to the
        # configured model identity; never redeploy on this path.
        if not reset and not result.get("active"):
            settings = self.config_store.get().get("a800", {})
            recovered = self._recover_a800_tunnel(settings)
            if recovered is not None:
                result = recovered
        # reset_ack intentionally carries only episodeId; identity comes from ping.
        if result.get("active") and not reset:
            try:
                self.baselines.validate_health(self.config_store.get()["a800"], result)
            except EvalError as exc:
                result = {**result, "active": False, "error": str(exc),
                          "code": exc.code, "identityMismatch": True}
        if not reset:
            self._last_policy_health = copy.deepcopy(result)
            self._last_policy_health_at = time.monotonic()
        return result

    def _policy_health_raw(self, reset: bool = False, url: Optional[str] = None) -> Dict[str, Any]:
        url = url or self.policy_url()
        operation = "reset" if reset else "ping"
        request_type = "reset" if reset else "ping"
        try:
            response = websocket_json_request(
                url,
                {"type": request_type},
                timeout=10.0 if reset else 3.0,
            )
        except Exception as exc:
            return {
                "active": False,
                "operation": operation,
                "url": url,
                "error": str(exc),
            }
        expected = "reset_ack" if reset else "pong"
        actual = response.get("type") if isinstance(response, dict) else None
        if actual != expected:
            return {
                "active": False,
                "operation": operation,
                "url": url,
                "error": f"期望 {expected}，实际 {actual or response}",
                "response": response,
            }
        return {
            "active": True,
            "operation": operation,
            "url": url,
            "response": response,
        }

    @staticmethod
    def _profile_action_interface(profile: Dict[str, Any]) -> Optional[str]:
        """Resolve the declared client action interface to ``joint``/``eef``.

        Older config files used descriptive values such as ``14-D joint`` and
        ``OpenWAM EEF20 ...``.  Keep those readable values valid while making
        the mode check machine-verifiable whenever the server advertises its
        representation in the ping response.
        """
        value = str(profile.get("actionInterface", "")).strip().lower()
        if value in {"auto", "joint", "eef"}:
            return None if value == "auto" else value
        if "eef" in value or "20-d" in value or "20d" in value:
            return "eef"
        if "joint" in value or "14-d" in value or "14d" in value:
            return "joint"
        return None

    def _validate_policy_action_contract(
        self, profile: Dict[str, Any], health: Dict[str, Any]
    ) -> None:
        """Fail closed when the configured client mode disagrees with OpenWAM."""
        response = health.get("response") if isinstance(health, dict) else None
        if not isinstance(response, dict):
            return
        advertised = str(response.get("representation", "")).strip().lower()
        expected = self._profile_action_interface(profile)
        if expected and advertised and advertised not in {expected, "unknown"}:
            raise EvalError(
                f"client profile 声明 {expected}，但 policy server 广播 {advertised}；"
                "拒绝启动以避免把 EEF20 当作 joint14 执行",
                409,
                "action_interface_mismatch",
            )
        dim = response.get("action_dim", response.get("actionDim"))
        if expected and dim is not None:
            try:
                expected_dim = 20 if expected == "eef" else 14
                if int(dim) != expected_dim:
                    raise EvalError(
                        f"policy server 广播 {dim}-D，但 {expected} client 需要 {expected_dim}-D",
                        409,
                        "action_dimension_mismatch",
                    )
            except (TypeError, ValueError):
                raise EvalError(
                    f"policy server action_dim 无效：{dim!r}",
                    409,
                    "action_dimension_invalid",
                )

    def test_a800(self) -> Dict[str, Any]:
        config = self.refresh_config()
        settings = config["a800"]
        if settings.get("modelId"):
            selection = self.baselines.resolve(settings.get("modelId"), settings.get("checkpointId"))
            result = self.baselines.preflight(settings, selection)
            return {**result, "message": "SSH 与所选模型的权重、配置和运行环境路径检查通过"}
        self._validate_a800_settings(settings)
        command = self._ssh_prefix(settings)
        remote = (
            f"test -d {shlex.quote(settings['remoteRepo'])} && "
            f"test -f {shlex.quote(settings['remoteRepo'] + '/scripts/deploy.sh')} && "
            f"test -d {shlex.quote(settings['checkpoint'])} && "
            "printf SONGling_A800_OK"
        )
        command.extend([settings["sshTarget"], remote])
        try:
            result = subprocess.run(
                command,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
        except subprocess.TimeoutExpired:
            raise EvalError("A800 SSH 测试超时", 504, "ssh_timeout")
        if result.returncode != 0 or "SONGling_A800_OK" not in result.stdout:
            detail = (result.stderr or result.stdout or "unknown error").strip()
            raise EvalError(f"A800 SSH 测试失败：{detail}", 502, "ssh_failed")
        return {
            "success": True,
            "message": "SSH、远端仓库、scripts/deploy.sh 与 checkpoint 目录均可用",
        }

    def start_a800(self) -> Dict[str, Any]:
        config = self.refresh_config()
        self.baselines.validate_configuration(config)
        settings = config["a800"]
        self._validate_a800_settings(settings)
        owned_status = self.a800.status()
        if owned_status["running"]:
            self._assert_a800_launch_settings(settings)
        existing_health = self.policy_health()
        # policy_health may have reattached a dead local forward. Refresh the
        # ownership state after that recovery instead of using the stale
        # snapshot taken before the health check.
        owned_status = self.a800.status()
        if existing_health["active"]:
            if not owned_status["running"]:
                # A matching tunnel may have been started outside this web
                # process but still belongs to this exact configured launch.
                # Reattach it before applying the external-server guard.
                self._reattach_a800_tunnel(config)
                owned_status = self.a800.status()
            self.external_server = not owned_status["running"]
            if self.external_server and not settings.get("allowExternalServer", False):
                raise EvalError(
                    "本地映射端口已有可用 policy server，但它不是本工具启动的。"
                    "如确认该 server 独占且 checkpoint 正确，请显式启用“允许连接外部 server”。",
                    409,
                    "external_policy_server_requires_confirmation",
                )
            return {
                "attached": self.external_server,
                "message": "本地转发端口已有可用 policy server，已连接，不重复启动",
                "health": existing_health,
                "process": self.a800.status(),
            }
        if owned_status["running"]:
            return {"process": self.a800.status(), "health": existing_health}

        command = self._ssh_prefix(settings)
        command.extend(
            [
                "-o",
                "ExitOnForwardFailure=yes",
                "-L",
                f"{settings['localPort']}:127.0.0.1:{settings['remotePort']}",
                settings["sshTarget"],
            ]
        )
        deploy_command = [
            "bash",
            "scripts/deploy.sh",
            "--ckpt-dir",
            settings["checkpoint"],
            "--device",
            settings["device"],
            "--port",
            str(settings["remotePort"]),
        ]
        remote = (
            f"cd {shlex.quote(settings['remoteRepo'])} && "
            f"exec {shlex.join(deploy_command)}"
        )
        command.append(remote)
        DEFAULT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self.external_server = False
        self._a800_tunnel_only = False
        status = self.a800.start(command, self._new_a800_log_path(settings, "deploy"))
        self._a800_log_view = None
        self.a800_launch_settings = self._a800_identity(settings)
        return {
            "process": status,
            "health": self.policy_health(),
            "message": "A800 启动命令已发出；模型加载期间请观察日志和健康状态",
        }

    def stop_a800(self) -> Dict[str, Any]:
        if not self.start_lock.acquire(blocking=False):
            raise EvalError(
                "Rollout 启动请求正在处理中，不能停止 policy server",
                409,
                "rollout_start_in_progress",
            )
        try:
            with self.lock:
                if self.current and self.current.get("status") != "finalized":
                    raise EvalError(
                        "Rollout 运行中，不能停止 policy server",
                        409,
                        "rollout_running",
                    )
            if self.external_server and not self.a800.status()["owned"]:
                raise EvalError(
                    "当前 policy server 不是本工具启动的，拒绝停止",
                    409,
                    "external_process",
                )
            self.external_server = False
            result = self.a800.stop()
            self.a800_launch_settings = None
            self._a800_tunnel_only = False
            return result
        finally:
            self.start_lock.release()

    def switch_a800(self, checkpoint: str, confirm: bool = False) -> Dict[str, Any]:
        """Stop the owned policy server and relaunch it from a new checkpoint.

        Model weights are deliberately not hot-reloaded.  The operation is only
        allowed while no rollout/recording is active and only for a server
        launched by this orchestrator; an externally managed server is never
        stopped or reconfigured by this endpoint.
        """
        if self.config_store.get()["a800"].get("modelId"):
            raise EvalError("请通过模型与 Checkpoint 选择器切换模型。", 409, "model_selection_required")
        if confirm is not True:
            raise EvalError(
                "切换 A800 模型需要明确确认",
                409,
                "confirmation_required",
            )
        if not self.start_lock.acquire(blocking=False):
            raise EvalError(
                "当前已有 rollout 或 server 操作正在处理中",
                409,
                "server_operation_in_progress",
            )
        try:
            config = self.refresh_config()
            new_checkpoint = str(checkpoint or "").strip()
            if not new_checkpoint:
                raise EvalError("新的 checkpoint 目录不能为空", 409, "checkpoint_required")
            current = self.current_status().get("current")
            if current and current.get("status") != "finalized":
                raise EvalError(
                    "rollout 尚未完成评分与归档，不能切换 policy server",
                    409,
                    "rollout_running",
                )
            try:
                dcs_status = self.dcs.status()
            except EvalError as exc:
                raise EvalError(
                    f"无法确认采集服务状态：{exc}",
                    503,
                    "collection_server_unavailable",
                )
            mcap_queue = dcs_status.get("mcap_queue") or {}
            if dcs_status.get("is_collecting"):
                raise EvalError(
                    "采集服务仍在录制，不能切换 policy server",
                    409,
                    "collection_active",
                )
            if dcs_status.get("is_converting") or mcap_queue.get("current_task") or int(
                mcap_queue.get("queue_size", 0) or 0
            ):
                raise EvalError(
                    "MCAP 转换仍在进行，不能切换 policy server",
                    409,
                    "mcap_conversion_active",
                )

            owned_status = self.a800.status()
            existing_health = self.policy_health()
            if (self.external_server or existing_health.get("active")) and not owned_status[
                "running"
            ]:
                raise EvalError(
                    "当前 policy server 由外部进程管理，拒绝替换其模型",
                    409,
                    "external_process",
                )
            previous_checkpoint = str(config["a800"].get("checkpoint", ""))
            saved = self.config_store.save(
                {"a800": {"checkpoint": new_checkpoint}}
            )
            self.refresh_config()

            stopped = None
            if owned_status["running"]:
                stopped = self.a800.stop()
                self.external_server = False
                self.a800_launch_settings = None
                self._a800_tunnel_only = False

            try:
                started = self.start_a800()
            except Exception:
                # Keep the new checkpoint in config so the operator can inspect
                # and correct it; the old server has already been stopped.
                raise
            started.update(
                {
                    "previousCheckpoint": previous_checkpoint,
                    "checkpoint": saved["a800"]["checkpoint"],
                    "stopped": stopped,
                    "hotReload": False,
                }
            )
            return started
        finally:
            self.start_lock.release()

    @staticmethod
    def _a800_identity(settings: Dict[str, Any]) -> Dict[str, Any]:
        return {
            key: copy.deepcopy(settings.get(key))
            for key in (
                "sshTarget",
                "identityFile",
                "sshPort",
                "remoteRepo",
                "checkpoint",
                "device",
                "remotePort",
                "localPort",
                "modelId",
                "checkpointId",
            )
        }

    def _assert_a800_launch_settings(self, settings: Dict[str, Any]) -> None:
        requested = self._a800_identity(settings)
        if self.a800_launch_settings != requested:
            raise EvalError(
                "当前由本工具启动的 policy server 与页面中的 A800 配置不一致；"
                "请先停止 server，再按新 checkpoint/仓库/端口重新启动",
                409,
                "owned_policy_server_config_mismatch",
            )

    def loaded_model(self, config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Expose server checkpoint identity without accepting browser labels.

        An owned process uses its launch snapshot even if the configuration has
        since changed. External servers retain the existing explicit identity
        confirmation requirement; their checkpoint cannot be verified by ping.
        """
        config = config if config is not None else self.config_store.get()
        owned = bool(self.a800.status()["running"] and self.a800_launch_settings)
        settings = self.a800_launch_settings if owned else config["a800"]
        checkpoint = self._canonical_checkpoint(settings.get("checkpoint"))
        result = {
            "id": checkpoint,
            "checkpoint": checkpoint,
            "checkpointIdentityVerified": owned,
        }
        if settings.get("modelId"):
            result.update(modelId=settings["modelId"], checkpointId=settings.get("checkpointId"),
                          checkpointIdentityVerified=False, running=owned, source="configured")
            try:
                selected = self.baselines.resolve(settings["modelId"], settings.get("checkpointId"),
                                                  require_available=False)
                result.update(name=selected["model"]["name"],
                              actionInterface=selected["model"]["actionInterface"],
                              checkpointLabel=selected["checkpoint"]["label"])
                health = self._last_policy_health
                if not health or time.monotonic() - self._last_policy_health_at > 5 or health.get("url") != self.policy_url():
                    health = self.policy_health()
                self.baselines.validate_health(settings, health)
                if health.get("active") and (owned or self.external_server):
                    result.update(checkpointIdentityVerified=True, source="server", running=True)
            except EvalError as exc:
                result["identityError"] = str(exc)
        return result

    @staticmethod
    def _canonical_checkpoint(value: Any) -> str:
        value = str(value or "").strip()
        # This path belongs to the remote server, so never resolve it locally.
        return str(PurePosixPath(value)) if value else ""

    @classmethod
    def _record_checkpoint(cls, record: Dict[str, Any]) -> str:
        checkpoint = (record.get("model") or {}).get("checkpoint")
        if not checkpoint:
            # Historical Model A/B/C packages recorded the real checkpoint only
            # in server_config.json. Read it without rewriting their manifests.
            try:
                snapshot = json.loads(
                    (Path(record["path"]) / "server_config.json").read_text(encoding="utf-8")
                )
                checkpoint = snapshot.get("checkpoint")
            except (OSError, ValueError, KeyError, TypeError):
                return ""
        return cls._canonical_checkpoint(checkpoint)

    def _validate_a800_settings(self, settings: Dict[str, Any]) -> None:
        missing = [
            key
            for key in ("sshTarget", "remoteRepo", "checkpoint", "device")
            if not str(settings.get(key, "")).strip()
        ]
        if missing:
            raise EvalError(f"A800 配置缺少：{', '.join(missing)}")
        self._validate_a800_connection(settings)

    def _validate_a800_connection(self, settings: Dict[str, Any]) -> None:
        if not SAFE_SSH_TARGET.fullmatch(str(settings.get("sshTarget", ""))):
            raise EvalError("请配置有效的 SSH 地址 user@host")
        if not str(settings.get("device", "")).strip():
            raise EvalError("请配置 A800 GPU")
        identity = str(settings.get("identityFile", "")).strip()
        if identity and not Path(identity).expanduser().is_file():
            raise EvalError(f"SSH 密钥不存在：{identity}")

    @staticmethod
    def _ssh_prefix(settings: Dict[str, Any]) -> List[str]:
        command = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=3",
            "-o",
            "StrictHostKeyChecking=accept-new",
        ]
        identity = str(settings.get("identityFile", "")).strip()
        if identity:
            command.extend(["-i", str(Path(identity).expanduser())])
        ssh_port = int(settings.get("sshPort", 22) or 22)
        if ssh_port != 22:
            command.extend(["-p", str(ssh_port)])
        return command

    def infrastructure_status(self) -> Dict[str, Any]:
        config = self.refresh_config()
        try:
            dcs_status = self.dcs.status()
            dcs_error = None
        except EvalError as exc:
            dcs_status = None
            dcs_error = str(exc)
        try:
            prerequisites = self.dcs.prerequisites() if dcs_status is not None else None
        except EvalError as exc:
            prerequisites = None
            dcs_error = f"{dcs_error or ''} {exc}".strip()
        return {
            "collectionServer": {
                "url": config["collectionServer"]["url"],
                "active": dcs_status is not None,
                "status": dcs_status,
                "prerequisites": prerequisites,
                "error": dcs_error,
            },
            "ros": self.ros.status(),
            "policyServer": {
                "health": self.policy_health(),
                "process": self.a800.status(),
                "external": self.external_server,
                "log": self.a800_log(),
            },
            "client": {
                "process": self.client.status(),
                "log": self.client.tail(),
            },
        }

    def start_prerequisite(self, service: Optional[str]) -> Dict[str, Any]:
        if service in {None, "all", "robot_arm", "odom"}:
            self._assert_motion_not_inhibited()
        allowed = {None, "roscore", "robot_arm", "camera", "odom", "realtime_projection"}
        if service not in allowed:
            raise EvalError(f"不允许启动未知服务：{service}")
        status = self.dcs.status()
        if status.get("is_collecting"):
            raise EvalError("采集正在进行，拒绝改变基础服务", 409, "collection_active")
        prerequisite_status = self.dcs.prerequisites().get("status", {})
        if service is None:
            results = {}
            for name in (
                "roscore",
                "robot_arm",
                "camera",
                "odom",
                "realtime_projection",
            ):
                results[name] = self.start_prerequisite(name)
            return {"success": True, "result": results}
        managed = prerequisite_status.get(service) or {}
        if managed.get("running") and managed.get("process_alive"):
            return {
                "success": True,
                "alreadyRunning": True,
                "service": service,
                "status": managed,
            }
        ros_status = self.ros.status()
        externally_active = {
            "roscore": self.ros.started,
            "robot_arm": any(
                ros_status["joints"][side]["active"] for side in ("left", "right")
            ),
            "camera": any(
                ros_status["cameras"][name]["active"]
                for name in ("front", "left", "right")
            ),
            "odom": self.ros.topic_published("/odom"),
            "realtime_projection": self.ros.topic_published(
                "/projection/image_raw/compressed"
            ),
        }[service]
        if externally_active:
            raise EvalError(
                f"检测到 {service} 的 ROS topic 已在线，但 DCS 不拥有其进程；拒绝重复启动",
                409,
                "external_ros_service_detected",
            )
        return self.dcs.start_prerequisite(service)

    @staticmethod
    def _recording_owned_by_package(
        dcs_status: Dict[str, Any], package_dir: Path
    ) -> bool:
        current_task = dcs_status.get("current_task") or {}
        full_path = str(current_task.get("full_path", "")).strip()
        if not dcs_status.get("is_collecting") or not full_path:
            return False
        try:
            return Path(full_path).expanduser().resolve() == (package_dir / "raw").resolve()
        except OSError:
            return False

    def _verify_recording_ready(
        self, package_dir: Path, response: Dict[str, Any]
    ) -> Dict[str, Any]:
        if response.get("success") is False:
            raise EvalError(
                f"采集服务未启动录制：{response.get('error') or response}",
                502,
                "recording_start_failed",
            )
        bag_text = str(response.get("bag_path", "")).strip()
        if not bag_text or bag_text.lower() == "none":
            raise EvalError(
                "采集服务没有返回有效 bag 路径",
                502,
                "recording_not_ready",
            )
        bag_path = Path(bag_text).expanduser()
        deadline = time.monotonic() + 4.0
        latest_status: Dict[str, Any] = {}
        while time.monotonic() < deadline:
            latest_status = self.dcs.status()
            if not self._recording_owned_by_package(latest_status, package_dir):
                raise EvalError(
                    "采集服务当前任务与本评测 package 不一致",
                    409,
                    "recording_owner_mismatch",
                )
            if bag_path.is_file() or Path(str(bag_path) + ".active").is_file():
                return latest_status
            time.sleep(0.1)
        raise EvalError(
            f"Rosbag 进程未在 4 秒内创建录制文件：{bag_path}",
            502,
            "recording_not_ready",
        )

    def _stop_owned_recording(self, package_dir: Path) -> Dict[str, Any]:
        with self.recording_stop_lock:
            return self._stop_owned_recording_unlocked(package_dir)

    def _stop_owned_recording_unlocked(self, package_dir: Path) -> Dict[str, Any]:
        try:
            status = self.dcs.status()
        except Exception as exc:
            return {
                "success": False,
                "retryable": True,
                "error": f"无法核对采集所有权：{exc}",
            }
        if not status.get("is_collecting"):
            return {
                "success": True,
                "alreadyStopped": True,
                "message": "采集服务已不在录制",
            }
        if not self._recording_owned_by_package(status, package_dir):
            return {
                "success": False,
                "retryable": True,
                "skipped": True,
                "ownerMismatch": True,
                "message": "当前 DCS 正在记录其他任务，拒绝调用全局 stop",
                "currentTask": status.get("current_task"),
            }
        try:
            response = self.dcs.stop_recording()
            if response.get("success") is False:
                return {
                    "success": False,
                    "owned": True,
                    "retryable": True,
                    "error": response.get("error") or str(response),
                    "response": response,
                }
            return {**response, "owned": True}
        except Exception as exc:
            return {
                "success": False,
                "owned": True,
                "retryable": True,
                "error": str(exc),
            }

    @staticmethod
    def _recording_stop_saved(response: Dict[str, Any]) -> bool:
        return bool(
            response.get("success") is True
            and response.get("validation_passed") is True
            and not response.get("ownerMismatch")
        )

    def start_rollout(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        self._motion_gate()
        if not self.start_lock.acquire(blocking=False):
            raise EvalError(
                "另一个 rollout 启动请求正在处理中",
                409,
                "rollout_start_in_progress",
            )
        try:
            return self._start_rollout(payload)
        finally:
            self.start_lock.release()

    def _start_rollout(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        config = self.refresh_config()
        self._motion_gate()
        task_id = str(payload.get("taskId", ""))
        pyrua_condition = str(payload.get("pyruaCondition", "")).strip().upper()
        pyrua_mode = pyrua_condition in {"B", "C"}
        pyrua_planner = str(payload.get("pyruaPlanner") or os.environ.get("PYRUA_PLANNER", "deepseek")).strip().lower()
        if pyrua_mode and pyrua_planner not in {"deepseek", "codex"}:
            raise EvalError("PyRUA planner 必须是 deepseek 或 codex", 400, "pyrua_planner_invalid")
        pyrua_smoke = pyrua_mode and payload.get("pyruaSmoke") is True
        motion_settings = self._task_home_settings(config.get("armMotion", {}), task_id)
        # A PyRUA web smoke uses the same package/recording lifecycle but must
        # not home or publish the robot.  Real PyRUA execution can still use
        # the normal arm-motion settings by omitting pyruaSmoke.
        motion_enabled = (not pyrua_smoke and self._executes_actions(config)
                          and motion_settings.get("enabled") is True)
        if motion_enabled and not motion_settings.get("homePose"):
            raise EvalError("尚未配置训练首帧均值初始位，不能开始正式评测", 409, "home_pose_required")
        if (
            config["cameras"] != self.ros.config.get("cameras")
            or config["robotTopics"] != self.ros.config.get("robotTopics")
        ):
            raise EvalError(
                "相机或关节 topic 配置已修改；请重启本工具后再开始 rollout",
                409,
                "ros_config_restart_required",
            )
        with self.lock:
            if self.current and self.current.get("status") != "finalized":
                raise EvalError(
                    "上一条 rollout 尚未完成评分与归档；请生成完整性清单后再开始下一条",
                    409,
                    "previous_rollout_not_finalized",
                )

        try:
            rollout_number = int(payload.get("rollout"))
        except (TypeError, ValueError):
            raise EvalError("rollout 必须是 1–23")
        rollout = self.tasks.rollout(task_id, rollout_number)
        task = self.tasks.task(task_id)
        preset_instruction = str(rollout.get("prompt", "")).strip()
        requested_instruction = payload.get("instruction")
        if requested_instruction is None:
            effective_instruction = preset_instruction
            instruction_source = "task_catalog.rollout.prompt"
        else:
            effective_instruction = str(requested_instruction).strip()
            if not effective_instruction:
                raise EvalError(
                    "发送给模型的 instruction 不能为空",
                    400,
                    "instruction_invalid",
                )
            if len(effective_instruction) > 2000:
                raise EvalError(
                    "发送给模型的 instruction 不能超过 2000 个字符",
                    400,
                    "instruction_too_long",
                )
            instruction_source = (
                "task_catalog.rollout.prompt"
                if effective_instruction == preset_instruction
                else "operator_override"
            )
        if not effective_instruction:
            raise EvalError("当前 rollout 没有可用的 instruction", 409, "instruction_invalid")
        # TaskCatalog.rollout() returns a copy. Keep the selected preset for
        # auditability while using the operator's final text for this run.
        rollout["promptPreset"] = preset_instruction
        rollout["promptSource"] = instruction_source
        rollout["prompt"] = effective_instruction
        # Freeze the selected task's effective execution settings for this run.
        # The stored global profile and other tasks' profiles remain unchanged.
        task_profile_override = copy.deepcopy(config["client"].get("taskProfiles", {}).get(task_id, {}))
        config = copy.deepcopy(config)
        config["client"]["profile"].update(task_profile_override)
        layout_id = str(payload.get("layoutId", ""))
        layout, layout_folder = self.layouts.get(layout_id)
        missing_layout_files = [
            name
            for name in ("live.png", "reference.png", "overlay.png")
            if not (layout_folder / name).is_file()
        ]
        if missing_layout_files:
            raise EvalError(
                "所选 Layout 缺少快照文件：" + ", ".join(missing_layout_files),
                409,
                "layout_snapshot_incomplete",
            )
        layout_task = str(layout.get("taskId", "")).strip()
        if layout_task and layout_task != task_id:
            raise EvalError(
                f"所选 layout 属于 {layout_task}，不能用于 {task_id}",
                409,
                "layout_task_mismatch",
            )
        if not layout_task and payload.get("legacyLayoutTaskConfirmed") is not True:
            raise EvalError(
                "该旧版 layout 没有 taskId；请人工确认其任务归属后再使用",
                409,
                "legacy_layout_task_confirmation_required",
            )
        layout_robot = str(layout.get("robot", "")).strip().casefold()
        if layout_robot and layout_robot != self.robot_code:
            raise EvalError(
                f"所选 layout 属于机器人 {layout_robot}",
                409,
                "layout_robot_mismatch",
            )
        if int(layout.get("rollout", 0)) != rollout_number:
            raise EvalError(
                f"所选 layout 属于 rollout {layout.get('rollout')}，与当前 {rollout_number} 不一致",
                409,
                "layout_rollout_mismatch",
            )
        requested_set = str(payload.get("evaluationSet", "")).strip()
        layout_set = str(layout.get("evaluationSet", "")).strip()
        if requested_set and requested_set.casefold() != layout_set.casefold():
            raise EvalError("所选 layout 不属于当前评测方案", 409, "layout_set_mismatch")
        layout_category = str(layout.get("category", "")).strip()
        if layout_category and layout_category != rollout["category"]:
            raise EvalError(
                f"Layout 类别 {layout_category} 与当前 {rollout['category']} 不一致",
                409,
                "layout_category_mismatch",
            )

        # The web form intentionally has no personal operator field. Keep a
        # stable provenance label in manifests while accepting legacy clients
        # that still send an explicit operator name.
        evaluator = str(payload.get("operator") or "现场评测").strip() or "现场评测"
        # The running server determines identity. Legacy browser model labels and
        # attempt counters must not relabel a checkpoint or reuse old evidence.
        model = self.loaded_model(config)
        if pyrua_mode:
            model = {
                "id": f"pyrua_{pyrua_condition.lower()}",
                "modelId": f"pyrua_{pyrua_condition.lower()}",
                "name": f"PyRUA-Lean {pyrua_condition}" + (" v7" if pyrua_condition == "C" else ""),
                "checkpoint": ("deepseek-flash" if pyrua_condition == "B"
                               else "lingbot-va-real2938-step50000-nativefps"),
                "checkpointId": "deepseek-flash" if pyrua_condition == "B" else "lingbot-va-50000",
                "actionInterface": "pyrua",
                "checkpointIdentityVerified": True,
                "source": "pyrua_agilex_bridge",
                "running": True,
            }
        model_id = model["id"]
        if not model_id:
            raise EvalError("请配置当前 policy server 的 checkpoint", 409, "checkpoint_required")
        same_model_history = [
            record
            for record in self.recordings(limit=None)
            if (record.get("task") or {}).get("id") == task_id
            and (record.get("layout") or {}).get("id") == layout_id
            and int((record.get("rollout") or {}).get("rollout", 0)) == rollout_number
            and self._record_checkpoint(record) == model["checkpoint"]
        ]
        attempt = 1 + max(
            (int((record.get("model") or {}).get("attempt", 0)) for record in same_model_history),
            default=0,
        )
        retry = attempt > 1

        self._validate_checklist(task, payload.get("checklist"))
        if not pyrua_mode:
            self._validate_client_config(config)
        profile = config["client"]["profile"]
        missing_profile = [
            key
            for key in (
                "cameraHistory",
                "controlFrequencyHz",
                "actionChunkRule",
                "episodeHorizon",
                "maxEpisodeSteps",
                "safetyThreshold",
                "actionInterface",
            )
            if str(profile.get(key, "")).strip() == ""
        ]
        if missing_profile:
            raise EvalError(
                f"启动前请固定 client profile：{', '.join(missing_profile)}",
                409,
                "client_profile_incomplete",
            )
        try:
            episode_horizon = int(str(profile["episodeHorizon"]).strip())
            configured_max = int(str(profile.get("maxEpisodeSteps", MAX_EPISODE_HORIZON)).strip())
        except (TypeError, ValueError):
            raise EvalError("episodeHorizon/maxEpisodeSteps 必须是正整数", 409, "episode_horizon_invalid")
        if episode_horizon <= 0 or configured_max <= 0 or episode_horizon > configured_max:
            raise EvalError(
                f"episodeHorizon 必须在 1–{configured_max} 之间，当前为 {episode_horizon}",
                409,
                "episode_horizon_exceeded",
            )
        if configured_max > MAX_EPISODE_HORIZON:
            raise EvalError(
                f"maxEpisodeSteps 不能超过 {MAX_EPISODE_HORIZON}",
                409,
                "episode_horizon_invalid",
            )

        dcs_status = self.dcs.status()
        if dcs_status.get("is_collecting"):
            current_task = dcs_status.get("current_task") or {}
            raise EvalError(
                f"采集服务正在记录 {current_task.get('full_path') or current_task.get('task_name') or '其他任务'}，拒绝抢占",
                409,
                "collection_active",
            )
        mcap_queue = dcs_status.get("mcap_queue") or {}
        if dcs_status.get("is_converting") or mcap_queue.get("current_task") or int(
            mcap_queue.get("queue_size", 0) or 0
        ):
            raise EvalError(
                "采集服务仍在转换上一条 MCAP；请等待转换完成后再开始新的 rollout",
                409,
                "mcap_conversion_active",
            )
        ros_status = self.ros.status()
        self._validate_ros_health(config, ros_status)
        if pyrua_mode:
            bridge_url = os.environ.get("PYRUA_BRIDGE_URL", "http://127.0.0.1:5056")
            try:
                with urllib.request.urlopen(f"{bridge_url}/health", timeout=3) as response:
                    bridge_health = json.loads(response.read().decode("utf-8"))
            except Exception as exc:
                bridge_health = {"success": False, "error": str(exc)}
            if not bridge_health.get("success"):
                raise EvalError(f"PyRUA Agilex bridge 不可用：{bridge_health.get('error', 'unknown')}",
                                 409, "pyrua_bridge_unavailable")
            server_health = {"active": True, "operation": "bridge", "url": bridge_url,
                             "response": {"type": "pyrua_bridge", "condition": pyrua_condition,
                                           "bridge": bridge_health}}
            reset_health = {"active": True, "skipped": True, "reason": "PyRUA uses bridge state"}
        else:
            server_health = self.policy_health()
            if not server_health["active"]:
                raise EvalError(
                    f"Policy server 不可用：{server_health.get('error', 'unknown')}",
                    409,
                    "policy_server_unavailable",
                )
            self._validate_policy_action_contract(profile, server_health)
            if config["a800"].get("modelId"):
                # policy_health already verified the catalog identity and wire contract.
                model["checkpointIdentityVerified"] = True
            if self.a800.status()["running"]:
                self._assert_a800_launch_settings(config["a800"])
            else:
                self.external_server = True
                if not config["a800"].get("allowExternalServer", False):
                    raise EvalError(
                        "检测到非本工具启动的 policy server；未确认 checkpoint 身份与独占使用，拒绝 reset",
                        409,
                        "external_policy_server_requires_confirmation",
                    )
            if config["safety"].get("requirePolicyReset", True):
                reset_health = self.policy_health(reset=True)
                if not reset_health["active"]:
                    raise EvalError(
                        f"Policy episode reset 失败：{reset_health.get('error', 'unknown')}",
                        409,
                        "policy_reset_failed",
                    )
            else:
                reset_health = {"active": False, "skipped": True}

        package_dir = self._create_package_dir(
            config, task_id, rollout["code"], model_id, attempt
        )
        snapshot_dir = package_dir / "layout"
        try:
            recording_config_path = self._write_recording_config(package_dir, config)
            shutil.copytree(layout_folder, snapshot_dir)
        except Exception as exc:
            shutil.rmtree(package_dir, ignore_errors=True)
            if isinstance(exc, EvalError):
                raise
            raise EvalError(f"复制 layout 快照失败：{exc}", 500, "layout_copy_failed")

        session_id = uuid.uuid4().hex
        started = now_iso()
        reset_record = {
            "schemaVersion": 1,
            "recordedAt": started,
            "operator": evaluator,
            "taskId": task_id,
            "rollout": rollout_number,
            "rolloutCode": rollout["code"],
            "category": rollout["category"],
            "setting": rollout["setting"],
            "instruction": effective_instruction,
            "instructionPreset": preset_instruction,
            "instructionSource": instruction_source,
            "layoutId": layout_id,
            "layoutEvaluationSet": layout_set,
            "layoutSnapshot": "layout",
            "checklist": payload.get("checklist") or {},
            "settingNotes": str(payload.get("settingNotes", "")).strip(),
            "resetCamera": {
                "topic": config["cameras"]["reset"],
                "independent": bool(config["cameras"]["resetCameraIndependent"]),
                "warning": (
                    None
                    if config["cameras"]["resetCameraIndependent"]
                    else "当前 reset 画面复用 front camera，不是独立 fixed reset camera"
                ),
            },
            "rosHealth": ros_status,
        }
        server_snapshot = {
            "recordedAt": started,
            "sshTarget": config["a800"]["sshTarget"],
            "identityFile": config["a800"]["identityFile"],
            "sshPort": config["a800"].get("sshPort", 22),
            "remoteRepo": config["a800"]["remoteRepo"],
            "checkpoint": config["a800"]["checkpoint"],
            "modelId": config["a800"].get("modelId"),
            "checkpointId": config["a800"].get("checkpointId"),
            "device": config["a800"]["device"],
            "remotePort": config["a800"]["remotePort"],
            "localPort": config["a800"]["localPort"],
            "policyUrl": (os.environ.get("PYRUA_BRIDGE_URL", "http://127.0.0.1:5056")
                          if pyrua_mode else self.policy_url()),
            "policyHealth": server_health,
            "policyReset": reset_health,
            "externalServer": self.external_server,
            "checkpointIdentityVerified": model.get("checkpointIdentityVerified", False),
            "clientProfile": copy.deepcopy(profile),
            "taskProfileOverride": copy.deepcopy(task_profile_override),
        }
        manifest = {
            "schemaVersion": 1,
            "robot": {
                "code": self.robot_code,
                "displayName": self.robot_display,
            },
            "sessionId": session_id,
            "status": "preparing",
            "createdAt": started,
            "updatedAt": started,
            "packageDirectory": str(package_dir),
            "task": {
                "id": task_id,
                "name": task["name"],
                "instruction": effective_instruction,
                "instructionPreset": preset_instruction,
                "instructionSource": instruction_source,
                "instructionSha256": hashlib.sha256(
                    effective_instruction.encode("utf-8")
                ).hexdigest(),
                "requiredMaterials": task.get("requiredMaterials", []),
                "protocol": task["protocol"],
                "subgoals": task["subgoals"],
            },
            "rollout": rollout,
            "model": {
                **model,
                "attempt": attempt,
                "retry": {
                    "isRetry": retry,
                    "previousAttempt": attempt - 1 if retry else None,
                    "semantics": "operator-started independent attempt; prior evidence retained",
                },
            },
            "operator": evaluator,
            "layout": {
                "id": layout_id,
                "evaluationSet": layout_set,
                "sourceDirectory": str(layout_folder),
                "snapshotDirectory": "layout",
            },
            "protocolSnapshot": {
                "common": self.tasks.data["executionProtocol"],
                "clientProfile": copy.deepcopy(profile),
                "taskProfileOverride": copy.deepcopy(task_profile_override),
            },
            "recording": {
                "provider": config["collectionServer"].get(
                    "provider", "data_collection_server"
                ),
                "server": config["collectionServer"]["url"],
                "sourceProfile": config["collectionServer"]["recordingConfig"],
                "profile": "recording_config.yaml",
                "path": "raw",
                "started": False,
            },
            "client": {
                "configuredScript": config["client"]["script"],
                "started": False,
                "launchAttemptCount": 0,
                "startedCount": 0,
                "invocationCount": 0,
                "instructionSource": instruction_source,
                "instructionSha256": hashlib.sha256(
                    effective_instruction.encode("utf-8")
                ).hexdigest(),
            },
            "armMotion": {
                "settings": motion_settings,
                "executeActions": self._executes_actions(config) and not pyrua_smoke,
                "recordingPolicy": "start_after_pre_home_stop_before_return_home",
            },
            "warnings": (
                []
                if config["cameras"]["resetCameraIndependent"]
                else ["reset camera currently reuses the front camera"]
            ),
        }
        if pyrua_mode:
            manifest["pyrua"] = {
                "condition": pyrua_condition,
                "forecastVariant": "v7" if pyrua_condition == "C" else "v0",
                "bridgeUrl": os.environ.get("PYRUA_BRIDGE_URL", "http://127.0.0.1:5056"),
                "smoke": pyrua_smoke,
                "policyInferenceUsed": False if pyrua_smoke else None,
                "benchmarkEligible": False if pyrua_smoke else None,
                "planner": pyrua_planner,
            }
        if self.external_server:
            manifest["warnings"].append(
                "external policy server identity is operator-confirmed, not protocol-verified"
            )
        if (
            self.robot_code == "tianyi"
            and not config.get("tianyiRecording", {}).get(
                "actionContractVerified", False
            )
        ):
            manifest["warnings"].append(
                "Tianyi records all published ROS2 topics, but action/state semantics "
                "are not verified; package completeness will remain false"
            )
        atomic_json(package_dir / "reset.json", reset_record)
        atomic_json(package_dir / "server_config.json", server_snapshot)
        atomic_json(package_dir / "manifest.json", manifest)
        self._event(
            package_dir,
            "rollout_prepared",
            {
                "taskId": task_id,
                "rollout": rollout_number,
                "layoutId": layout_id,
                "operator": evaluator,
            },
        )

        session = {
            "id": session_id,
            "status": "preparing",
            "package": package_dir.name,
            "packagePath": str(package_dir),
            "taskId": task_id,
            "rollout": rollout_number,
            "rolloutCode": rollout["code"],
            "category": rollout["category"],
            "layoutId": layout_id,
            "evaluationSet": layout_set,
            "modelId": model_id,
            "modelCheckpoint": model["checkpoint"],
            "pyruaCondition": pyrua_condition if pyrua_mode else None,
            "pyruaPlanner": pyrua_planner if pyrua_mode else None,
            "pyruaSmoke": pyrua_smoke,
            "instruction": effective_instruction,
            "instructionPreset": preset_instruction,
            "instructionSource": instruction_source,
            "attempt": attempt,
            "operator": evaluator,
            "startedAt": started,
            "stoppedAt": None,
            "recordingStarted": False,
            "recordingCaptured": False,
            "recordingSaved": False,
            "manifest": manifest,
        }
        with self.lock:
            self.current = session

        try:
            self._motion_gate()
            if motion_enabled and motion_settings.get("beforeRollout", True):
                manifest["armMotion"]["preHomeStartedAt"] = now_iso()
                pre_home = self._run_home(motion_settings, "preparing_home", session)
                manifest["armMotion"].update({"preHome": pre_home, "preHomeCompletedAt": now_iso()})
                self._event(package_dir, "pre_home_completed", pre_home)
                atomic_json(package_dir / "manifest.json", manifest)
            self._motion_gate()

            # T1's black lead is a visual preparation interval only. Start
            # the black window after homing, then wait before opening the
            # recorder or Client so no black-lead frames enter the package or
            # the policy server history.
            self._start_t1_rgb_player(
                rollout,
                package_dir,
                config,
                manifest,
                requested_sequence=str(payload.get("rgbSequence", "")),
            )
            self._wait_t1_black_lead(session_id, package_dir, manifest)
            self._motion_gate()
            recording_runtime_config = copy.deepcopy(config)
            recording_runtime_config["collectionServer"]["recordingConfig"] = str(
                recording_config_path
            )
            recording = self.dcs.start_recording(
                package_dir, recording_runtime_config
            )
            recording_status = self._verify_recording_ready(package_dir, recording)
            session["recordingStarted"] = True
            session["recordingCaptured"] = True
            manifest["recording"].update(
                {
                    "started": True,
                    "startedAt": now_iso(),
                    "response": recording,
                    "readyStatus": recording_status,
                }
            )
            self._event(package_dir, "recording_started", {"response": recording})
            self._motion_gate()

            t1_sync = self._prepare_t1_start_sync(session)
            command, cwd, environment = self._build_client_command(
                config, rollout, package_dir, session
            )

            def persist_client_identity(process_status: Dict[str, Any]) -> None:
                started_count = int(manifest["client"].get("startedCount", 0) or 0) + 1
                manifest["client"].update(
                    {
                        "started": True,
                        "startedCount": started_count,
                        "invocationCount": started_count,
                        "startedAt": now_iso(),
                        "command": command,
                        "cwd": str(cwd),
                        "process": process_status,
                    }
                )
                manifest["updatedAt"] = now_iso()
                atomic_json(package_dir / "manifest.json", manifest)

            manifest["client"]["launchAttemptCount"] = (
                int(manifest["client"].get("launchAttemptCount", 0) or 0) + 1
            )
            manifest["updatedAt"] = now_iso()
            atomic_json(package_dir / "manifest.json", manifest)
            # Serialize only the short process spawn against software stop.
            # Holding this lock through inference or homing would delay stop.
            with self.lock:
                self._motion_gate()
                if self.robot_code == "songling" and self._executes_actions(config) and not t1_sync:
                    arms = self._arms()
                    if hasattr(arms, "release_hold"):
                        arms.release_hold()
                    self._motion_gate()
                client_status = self.client.start(
                    command,
                    package_dir / "client.log",
                    cwd=cwd,
                    env=environment,
                    on_started=persist_client_identity,
                )
                session["status"] = "running"
                manifest["status"] = "running"
            manifest["updatedAt"] = now_iso()
            atomic_json(package_dir / "manifest.json", manifest)
            self._event(
                package_dir,
                "client_started",
                {"pid": client_status["pid"], "command": command},
            )
            rgb_stimulus = manifest.get("rgbStimulus") or {}
            if t1_sync:
                self._synchronize_t1_start(session, config)
            elif rgb_stimulus.get("status") == "black_waiting":
                with self.lock:
                    client_still_running = self.client.status().get("running") and self.current and self.current.get("status") == "running"
                if client_still_running:
                    self._start_t1_sequence_player(package_dir, config, manifest)
                    manifest["updatedAt"] = now_iso()
                    atomic_json(package_dir / "manifest.json", manifest)
            thread = threading.Thread(
                target=self._monitor_client,
                args=(session_id,),
                daemon=True,
                name=f"monitor-{session_id[:8]}",
            )
            thread.start()
            return self.current_status()
        except Exception as exc:
            if self.client.status()["running"]:
                self.client.halt_now()
            self._cancel_t1_start_sync(session, str(exc))
            if ((manifest.get("rgbStimulus") or {}).get("startSync")
                    and manifest.get("stopRequest")):
                # A normal stop during the T1 wait already owns recorder,
                # player and hold cleanup. Do not overwrite its stopped/scored
                # state with setup_failed when this start request unwinds.
                if isinstance(exc, EvalError):
                    raise
                raise EvalError(f"T1 启动等待已停止：{exc}", 409, "t1_sync_cancelled")
            self._stop_t1_rgb_player(package_dir)
            self.stop_idle_rgb_screen()
            stop_result = self._stop_owned_recording(package_dir)
            recording_captured = bool(manifest["recording"].get("started"))
            session["recordingStarted"] = bool(
                not stop_result.get("success", False)
                and (recording_captured or stop_result.get("owned", False))
            )
            session["recordingCaptured"] = recording_captured
            session["recordingSaved"] = bool(
                recording_captured and self._recording_stop_saved(stop_result)
            )
            setup_state = (
                "setup_failed"
                if stop_result.get("success", False)
                else "stop_failed"
            )
            if manifest.get("softwareStop") and stop_result.get("success", False):
                # The emergency cleanup worker owns the final stopped state;
                # keep scoring disabled while preparation is unwinding.
                setup_state = "stopping"
            session["status"] = setup_state
            session["stoppedAt"] = now_iso()
            manifest["status"] = setup_state
            manifest["updatedAt"] = now_iso()
            manifest["setupError"] = str(exc)
            manifest["recording"]["stopResponse"] = stop_result
            atomic_json(package_dir / "manifest.json", manifest)
            self._event(
                package_dir,
                "setup_failed",
                {"error": str(exc), "recordingStop": stop_result},
            )
            if isinstance(exc, EvalError):
                raise
            raise EvalError(f"Rollout 启动失败：{exc}", 500, "rollout_start_failed")

    def _validate_checklist(
        self, task: Dict[str, Any], checklist: Optional[Dict[str, Any]]
    ) -> None:
        # The web flow no longer gates startup on a checklist. Keep this
        # compatibility hook so legacy API payloads remain accepted and the
        # reset/task metadata can still be recorded when supplied.
        return

    def _validate_client_config(self, config: Dict[str, Any]) -> None:
        self.baselines.validate_configuration(config)
        client = config["client"]
        script_value = str(client.get("script", "")).strip()
        if not script_value:
            raise EvalError(
                f"尚未配置 {self.robot_display} policy client。当前仓库没有可安全推断的真机 action bridge，拒绝用占位客户端驱动机器人。",
                409,
                "client_not_configured",
            )
        script, workdir = EvalOrchestrator._resolve_client_paths(client)
        if not script.is_file():
            raise EvalError(f"Client 文件不存在：{script}", 409, "client_not_found")
        if not workdir.is_dir():
            raise EvalError(f"Client 工作目录不存在：{workdir}", 409, "client_workdir_not_found")

    @staticmethod
    def _resolve_client_paths(client: Dict[str, Any]) -> Tuple[Path, Path]:
        script = Path(str(client.get("script", "")).strip()).expanduser()
        workdir_value = str(client.get("workdir", "")).strip()
        if script.is_absolute():
            workdir = (
                Path(workdir_value).expanduser()
                if workdir_value
                else script.parent
            )
        else:
            if not workdir_value:
                raise EvalError("Client 使用相对路径时必须填写绝对工作目录")
            workdir = Path(workdir_value).expanduser()
            if not workdir.is_absolute():
                raise EvalError("Client 工作目录必须是绝对路径")
            script = workdir / script
        return script.resolve(), workdir.resolve()

    @staticmethod
    def _validate_ros_health(config: Dict[str, Any], status: Dict[str, Any]) -> None:
        if config["safety"].get("requireThreeCameras", True):
            missing = [
                name
                for name in ("front", "left", "right")
                if not status["cameras"][name]["active"]
            ]
            if missing:
                raise EvalError(
                    f"三视角相机未全部在线：{', '.join(missing)}",
                    409,
                    "camera_health_failed",
                )
        if config["safety"].get("requireJointTopics", True):
            missing = [
                side for side in ("left", "right") if not status["joints"][side]["active"]
            ]
            if missing:
                raise EvalError(
                    f"机器人关节 topic 无心跳：{', '.join(missing)}",
                    409,
                    "joint_health_failed",
                )

    @staticmethod
    def _create_package_dir(
        config: Dict[str, Any],
        task_id: str,
        rollout_code: str,
        model_id: str,
        attempt: int,
    ) -> Path:
        root = Path(config["paths"]["recordings"]).expanduser()
        root.mkdir(parents=True, exist_ok=True)
        prefix = datetime.now().strftime("%Y%m%d_%H%M%S")
        name = (
            f"{prefix}_{slug(task_id)}_{slug(rollout_code)}_"
            f"{slug(model_id, 'model')}_a{attempt}"
        )
        package = root / name
        if package.exists():
            package = root / f"{name}_{uuid.uuid4().hex[:6]}"
        package.mkdir()
        return package

    def _write_recording_config(
        self, package_dir: Path, config: Dict[str, Any]
    ) -> Path:
        source = Path(config["collectionServer"]["recordingConfig"]).expanduser()
        try:
            profile = yaml.safe_load(source.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            raise EvalError(
                f"评测录制配置无法读取：{exc}",
                500,
                "recording_config_invalid",
            )
        if not isinstance(profile, dict) or not isinstance(profile.get("topics"), dict):
            raise EvalError("评测录制配置缺少 topics", 500, "recording_config_invalid")
        images = profile["topics"].setdefault("image", [])
        if not isinstance(images, list):
            raise EvalError(
                "评测录制配置 topics.image 必须是数组",
                500,
                "recording_config_invalid",
            )
        defaults = self.config_store.defaults
        required_topics = profile.get("required_topics")
        if required_topics is not None and not isinstance(required_topics, list):
            raise EvalError(
                "评测录制配置 required_topics 必须是数组",
                500,
                "recording_config_invalid",
            )
        for name in ("front", "left", "right"):
            default_topic = defaults["cameras"][name]
            configured_topic = config["cameras"][name]
            images[:] = [
                configured_topic if topic == default_topic else topic
                for topic in images
            ]
            if configured_topic not in images:
                images.append(configured_topic)
            if required_topics is not None:
                required_topics[:] = [
                    configured_topic if topic == default_topic else topic
                    for topic in required_topics
                ]
        joints = profile["topics"].setdefault("joint", [])
        if not isinstance(joints, list):
            raise EvalError(
                "评测录制配置 topics.joint 必须是数组",
                500,
                "recording_config_invalid",
            )
        for name in ("leftJoint", "rightJoint"):
            default_topic = defaults["robotTopics"][name]
            configured_topic = config["robotTopics"][name]
            if not configured_topic:
                if default_topic:
                    joints[:] = [topic for topic in joints if topic != default_topic]
                continue
            joints[:] = [
                configured_topic if topic == default_topic else topic
                for topic in joints
            ]
            if configured_topic not in joints:
                joints.append(configured_topic)
        reset_topic = config["cameras"]["reset"]
        if config["cameras"].get("resetCameraIndependent") and reset_topic not in images:
            images.append(reset_topic)
            if required_topics is not None and reset_topic not in required_topics:
                required_topics.append(reset_topic)
        profile["topics"]["image"] = list(dict.fromkeys(images))
        profile["topics"]["joint"] = list(dict.fromkeys(joints))
        if required_topics is not None:
            profile["required_topics"] = list(dict.fromkeys(required_topics))
        profile.setdefault("validation_failure", {})["action"] = "keep"
        destination = package_dir / "recording_config.yaml"
        destination.write_text(
            yaml.safe_dump(profile, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        return destination

    def _build_client_command(
        self,
        config: Dict[str, Any],
        rollout: Dict[str, Any],
        package_dir: Path,
        session: Dict[str, Any],
    ) -> Tuple[List[str], Path, Dict[str, str]]:
        model_id = str(session.get("modelId", ""))
        if model_id in {"pyrua_b", "pyrua_c"}:
            condition = "C" if model_id == "pyrua_c" else "B"
            task_id = str(session.get("taskId") or rollout.get("taskId") or "")
            runner = TOOL_DIR / "pyrua_runner.py"
            token_file = Path.home() / ".config" / "songling_eval_orchestrator" / "pyrua-bridge.token"
            command = [
                sys.executable, str(runner), "--condition", condition,
                "--task-id", task_id,
                "--instruction", rollout["prompt"],
                "--execution-horizon", str(config["client"]["profile"]["episodeHorizon"]),
                "--bridge-url", os.environ.get("PYRUA_BRIDGE_URL", "http://127.0.0.1:5056"),
                "--token-file", str(token_file), "--package", str(package_dir),
            ]
            planner = str(session.get("pyruaPlanner") or os.environ.get("PYRUA_PLANNER", "deepseek")).strip().lower()
            if planner in {"deepseek", "codex"}:
                command.extend(["--planner", planner])
                if planner == "deepseek":
                    command.extend([
                        "--reasoning-effort", "high",
                        "--max-tokens", "32768",
                        "--context-message-window", "12",
                    ])
                if planner == "codex":
                    command.extend(["--model", "gpt-6.2-sol"])
            if condition == "C":
                command.extend([
                    "--acwm-url", os.environ.get("PYRUA_ACWM_URL", "http://127.0.0.1:19391"),
                    "--acwm-token-file", str(Path.home() / ".config" / "songling_eval_orchestrator" / "lingbot_acwm.token"),
                ])
            command.extend([
                "--calibration-bundle", os.environ.get(
                    "PYRUA_CALIBRATION_BUNDLE",
                    str(Path.home() / "Documents/camera_calibration/calibration_bundle_optimized.json"),
                ),
                "--training-prior-path", os.environ.get(
                    "PYRUA_T2_TRAINING_PRIOR",
                    str(TOOL_DIR.parent / "agilex_eval_client" / "tests" / "fixtures" / "t2_id1_episode0_full.json"),
                ),
            ])
            if self._executes_actions(config) and not session.get("pyruaSmoke"):
                command.append("--execute-actions")
            if session.get("pyruaSmoke") or os.environ.get("PYRUA_WEB_SMOKE") == "1":
                command.append("--smoke")
            environment = os.environ.copy()
            environment.update(config["client"].get("environment", {}))
            environment["ROBOT_EVAL_SESSION_ID"] = session["id"]
            environment["ROBOT_EVAL_PACKAGE"] = str(package_dir)
            environment["ROBOT_EVAL_INSTRUCTION"] = rollout["prompt"]
            environment["PYRUA_CONDITION"] = condition
            environment["PYRUA_BRIDGE_URL"] = os.environ.get("PYRUA_BRIDGE_URL", "http://127.0.0.1:5056")
            return command, REPO_ROOT, environment
        client = config["client"]
        script, workdir = self._resolve_client_paths(client)
        values = {
            "server_url": self.policy_url(),
            "prompt": rollout["prompt"],
            "instruction": rollout["prompt"],
            "episode_horizon": str(client["profile"]["episodeHorizon"]),
            "recording_dir": str(package_dir),
            "task_id": session["taskId"],
            "rollout": str(session["rollout"]),
            "rollout_code": session["rolloutCode"],
            "model_id": session["modelId"],
            "layout_id": session["manifest"]["layout"]["id"],
        }
        arguments = []
        try:
            for argument in client["arguments"]:
                arguments.append(argument.format_map(values))
        except KeyError as exc:
            raise EvalError(f"Client 参数使用了未知占位符：{exc}")
        if script.suffix == ".py":
            python = str(client.get("python", "")).strip() or sys.executable
            executable = shutil.which(python) if not Path(python).is_absolute() else python
            if not executable or not Path(executable).is_file():
                raise EvalError(f"Client Python 不存在：{python}")
            command = [str(executable), str(script), *arguments]
        else:
            if not os.access(str(script), os.X_OK):
                raise EvalError(f"Client 不可执行：{script}")
            command = [str(script), *arguments]
        environment = os.environ.copy()
        environment.update(client.get("environment", {}))
        environment["ROBOT_EVAL_SESSION_ID"] = session["id"]
        environment["ROBOT_EVAL_PACKAGE"] = str(package_dir)
        environment["ROBOT_EVAL_INSTRUCTION"] = rollout["prompt"]
        environment["ROBOT_EVAL_INSTRUCTION_SHA256"] = hashlib.sha256(
            rollout["prompt"].encode("utf-8")
        ).hexdigest()
        t1_sync = (session.get("manifest", {}).get("rgbStimulus") or {}).get("startSync")
        if t1_sync:
            environment["ROBOT_EVAL_T1_SYNC_DIR"] = t1_sync["directory"]
        else:
            # A stale service environment must not enroll another task in T1.
            environment.pop("ROBOT_EVAL_T1_SYNC_DIR", None)
        if self.robot_code == "songling":
            environment["SONGLING_EVAL_SESSION_ID"] = session["id"]
            environment["SONGLING_EVAL_PACKAGE"] = str(package_dir)
        return command, workdir, environment

    def _monitor_client(self, session_id: str) -> None:
        monitor_error = None
        try:
            returncode = self.client.wait()
        except Exception as exc:
            monitor_error = str(exc)
            process_status = (
                self.client.stop()
                if self.client.status()["running"]
                else self.client.status()
            )
            returncode = process_status.get("returncode")
        with self.lock:
            if (
                not self.current
                or self.current["id"] != session_id
                or self.current["status"] != "running"
            ):
                return
            self.current["status"] = "stopping"
            if monitor_error:
                self.current["manifest"].setdefault("warnings", []).append(
                    f"client monitor failed: {monitor_error}"
                )
        reason = (
            "client_completed"
            if (returncode == 0 or (returncode is None and monitor_error is None))
            else "client_failed"
        )
        self._finish_rollout(session_id, reason, returncode)

    def stop_rollout(self, reason: str = "operator_stop", session_id: Optional[str] = None,
                     mode: str = "direct", background: bool = False,
                     task_id: Optional[str] = None) -> Dict[str, Any]:
        if mode not in {"direct", "return_home"}:
            raise EvalError("停止方式必须为 direct 或 return_home", 400, "stop_mode_invalid")
        with self.lock:
            # Direct stop is global: a stale browser must still be able to stop
            # the body. Return-home targets a particular session when supplied.
            if mode == "return_home" and session_id is not None and (not self.current or session_id != self.current["id"]):
                raise EvalError("Rollout session 已改变", 409, "session_changed")
            session = self.current
            phase = session.get("status") if session else None
            cancel_motion = self.motion_lock.locked() or phase in {"preparing", "stopping", "recovery_required"}
            active = bool(session and phase in {"running", "stop_failed"})
            if active:
                session_id = session["id"]
                retrying_stop = phase == "stop_failed"
                requested_at = now_iso()
                previous_request = session["manifest"].get("stopRequest", {})
                session["manifest"]["stopRequest"] = {
                    "mode": mode, "requestedAt": requested_at,
                    "firstRequestedAt": previous_request.get("firstRequestedAt", requested_at),
                }
                session["status"] = "stopping"
                session["stopPhase"] = "closing_recording"
                if retrying_stop:
                    session["_finishStarted"] = False
        if not active:
            if mode == "return_home" and phase == "stopping":
                return {"success": True, "accepted": True, "alreadyStopping": True, **self.current_status()}
            if mode == "direct":
                if cancel_motion or self.client.status()["running"] or self.motion["emergencyStopLatched"]:
                    # Cancelling an in-flight home remains a latched software
                    # stop. The return-home button can explicitly recover it.
                    return self.emergency_stop({"sessionId": session_id})
                return {"success": True, "alreadyStopped": True, **self.current_status()}
            # The same return-home button also recovers after a direct stop;
            # its explicit mode authorizes motion and clearing a previous latch.
            return self.home_robot({"confirm": True, "resetEmergency": True, "taskId": task_id})
        process = self.client.halt_now()
        self._cancel_t1_start_sync(session, reason)
        with self.lock:
            session["manifest"]["stopRequest"]["clientHaltedAt"] = now_iso()
        self._begin_recording_stop(session)
        finish_reason = "recording_stop_retry" if retrying_stop else reason
        if background:
            def finish_stop():
                try:
                    self._finish_rollout(session_id, finish_reason, process.get("returncode"))
                except Exception as exc:
                    # Keep failed cleanup retryable and block another rollout;
                    # accepting an HTTP request never means recording is closed.
                    with self.lock:
                        if self.current is session:
                            session.update(status="stop_failed", stopPhase=None, _finishStarted=False)
                            session["manifest"].update(status="stop_failed", updatedAt=now_iso())
                            session["manifest"].setdefault("warnings", []).append(f"stop cleanup failed: {exc}")
                            self.motion["error"] = str(exc)
                            atomic_json(Path(session["packagePath"]) / "manifest.json", session["manifest"])
            threading.Thread(target=finish_stop, daemon=True,
                             name=f"rollout-stop-{session_id[:8]}").start()
            return {"success": True, "accepted": True, **self.current_status()}
        return self._finish_rollout(
            session_id,
            finish_reason,
            process.get("returncode"),
        )

    def _begin_recording_stop(self, session: Dict[str, Any]) -> Dict[str, Any]:
        """Request recorder shutdown without waiting for arm hold/validation.

        The requested evaluation boundary and confirmed recorder closure are
        separate timestamps. ROS/HTTP shutdown can include a short raw tail;
        never claim the API response timestamp is the exact last camera frame.
        """
        with self.lock:
            job = self._recording_stop_jobs.get(session["id"])
            if job is not None:
                return job
            manifest = session["manifest"]
            request = manifest.get("stopRequest") or manifest.get("softwareStop") or {}
            requested_at = request.get("requestedAt") or now_iso()
            recording = manifest.setdefault("recording", {})
            recording.setdefault("stopRequestedAt", requested_at)
            recording.setdefault("evaluationEndAt", requested_at)
            recording["lastStopAttemptAt"] = now_iso()
            recording["rawTailMayExtendPastRequestedStop"] = True
            job = {"done": threading.Event(), "response": None, "closedConfirmedAt": None}
            self._recording_stop_jobs[session["id"]] = job

        def stop_recorder():
            try:
                package_dir = Path(session["packagePath"])
                job["response"] = self._stop_owned_recording(package_dir)
                if job["response"].get("success") and (
                    self.dcs.status().get("is_collecting") or any(package_dir.rglob("*.active"))
                ):
                    job["response"] = {**job["response"], "success": False, "owned": True, "retryable": True,
                                       "error": "录制文件关闭尚未确认", "response": job["response"]}
            except Exception as exc:
                job["response"] = {"success": False, "error": str(exc)}
            finally:
                if (job["response"] or {}).get("success"):
                    job["closedConfirmedAt"] = now_iso()
                job["done"].set()

        threading.Thread(target=stop_recorder, daemon=True,
                         name=f"record-stop-{session['id'][:8]}").start()
        return job

    def reconcile_recovered_rollout(self) -> Dict[str, Any]:
        with self.lock:
            if not self.current or self.current["status"] != "recovery_required":
                raise EvalError(
                    "没有需要恢复的 rollout",
                    409,
                    "recovery_not_required",
                )
            session = self.current
            package_dir = Path(session["packagePath"])
            process_info = (
                session["manifest"].get("client", {}).get("process", {}) or {}
            )
            pgid = process_info.get("pgid") or process_info.get("pid")
            recovered_from = session.get("recoveredFromStatus")
        if recovered_from in {"preparing", "running", "stopping", "stop_failed"} and not isinstance(
            pgid, int
        ):
            raise EvalError(
                "遗留 session 缺少 client PGID，无法证明 client 已停止；拒绝自动停止录制",
                409,
                "recovered_client_identity_missing",
            )
        if isinstance(pgid, int):
            try:
                os.killpg(pgid, 0)
            except ProcessLookupError:
                pass
            except PermissionError:
                raise EvalError(
                    f"无法确认遗留 client 进程组 {pgid} 已停止",
                    409,
                    "recovered_client_still_active",
                )
            else:
                raise EvalError(
                    f"遗留 client 进程组 {pgid} 仍在运行；请先实体急停并人工终止该进程组",
                    409,
                    "recovered_client_still_active",
                )
        stop_response = self._stop_owned_recording(package_dir)
        if not stop_response.get("success", False):
            raise EvalError(
                f"遗留录制停止失败：{stop_response.get('error', stop_response)}",
                409,
                "recovered_recording_stop_failed",
            )
        self._write_real_metrics(package_dir, session["manifest"])
        stopped = now_iso()
        with self.lock:
            manifest = session["manifest"]
            session["status"] = "stopped"
            session["stoppedAt"] = stopped
            session["recordingStarted"] = False
            session["recordingCaptured"] = bool(
                manifest.get("recording", {}).get("started")
            )
            session["recordingSaved"] = bool(
                session["recordingCaptured"]
                and self._recording_stop_saved(stop_response)
            )
            manifest["status"] = "stopped"
            manifest["updatedAt"] = stopped
            manifest["recovery"] = {
                "reconciledAt": stopped,
                "originalStatus": session.get("recoveredFromStatus"),
                "recordingStopResponse": stop_response,
            }
            manifest.setdefault("recording", {})["stopResponse"] = stop_response
            atomic_json(package_dir / "manifest.json", manifest)
        self._event(
            package_dir,
            "orchestrator_recovered",
            {"recordingStopResponse": stop_response},
        )
        return self.current_status()

    def _finish_rollout(
        self, session_id: str, reason: str, returncode: Optional[int]
    ) -> Dict[str, Any]:
        with self.lock:
            if not self.current or self.current["id"] != session_id:
                raise EvalError("Rollout session 已改变", 409, "session_changed")
            session = self.current
            if session.get("_finishStarted"):
                return self.current_status()
            session["_finishStarted"] = True
            session["status"] = "stopping"
            session["stopPhase"] = "closing_recording"
            package_dir = Path(session["packagePath"])
            manifest = session["manifest"]
        # For a natural T1 completion, keep the stimulus display black while
        # the recorder is still open so the captured tail cannot end on a lamp
        # color. Direct/manual stops keep their requested cutoff semantics.
        self._hold_t1_post_black(session, reason)
        recording_job = self._begin_recording_stop(session)
        event_type = "recording_stop_retry" if reason == "recording_stop_retry" else "client_stopped"
        try:
            self._event(package_dir, event_type, {"reason": reason, "returncode": returncode})
        except Exception as exc:
            manifest.setdefault("warnings", []).append(f"failed to write {event_type}: {exc}")

        arm_record = manifest.setdefault("armMotion", {})
        hold = arm_record.get("stopHold")
        # No publishing from dry-run, setup failures, or a second stop attempt.
        # Software stop has already issued hold before this background cleanup.
        if self.robot_code == "songling" and self._session_executes_actions(session) and manifest.get("client", {}).get("started") and hold is None:
            if manifest.get("softwareStop"):
                hold = manifest["softwareStop"].get("hold", {"success": False, "error": "software hold pending"})
            else:
                try:
                    self._assert_motion_not_inhibited()
                    hold = self._arms().hold()
                except Exception as exc:
                    hold = {"success": False, "error": str(exc)}
            arm_record["stopHold"] = hold
            if hold.get("success") is not True:
                with self.lock:
                    self.motion.update({"emergencyStopLatched": True, "state": "home_failed", "error": hold.get("error", "软件保持失败")})
                    self.motion_cancel.set()
                self._persist_motion_latch()

        recording_job["done"].wait()
        recording_stop = recording_job["response"]
        rgb_stop = self._stop_t1_rgb_player(package_dir)
        black_stop = self.stop_idle_rgb_screen()
        with self.lock:
            self._recording_stop_jobs.pop(session_id, None)
        previous_stop = manifest.get("recording", {}).get("stopResponse") or {}
        if recording_stop.get("alreadyStopped") and previous_stop:
            recording_stop = {**previous_stop, **recording_stop, "retryObservation": recording_stop}
            # Preparation may have finished an in-flight recorder start after
            # emergency shutdown first observed it idle. Its exception cleanup
            # runs before this finish, so never reuse that early close timestamp.
            if recording_stop.get("success"):
                recording_job["closedConfirmedAt"] = now_iso()
        stopped = now_iso()
        original_reason = manifest.get("stop", {}).get("firstReason") or manifest.get("stop", {}).get("reason")
        final_state = "stop_failed" if not recording_stop.get("success", False) else (
            "client_failed" if reason == "client_failed" or original_reason == "client_failed" else "stopped"
        )
        with self.lock:
            session["stoppedAt"] = stopped
            session["recordingStarted"] = bool(final_state == "stop_failed" and recording_stop.get("owned"))
            session["recordingCaptured"] = bool(manifest.get("recording", {}).get("started"))
            session["recordingSaved"] = bool(session["recordingCaptured"] and self._recording_stop_saved(recording_stop))
            session["recordingCutoffAt"] = recording_job["closedConfirmedAt"]
            manifest["recording"].update({"stoppedAt": stopped, "stopResponse": recording_stop,
                                         "cutoffAt": session["recordingCutoffAt"],
                                         "closedConfirmedAt": recording_job["closedConfirmedAt"]})
            if manifest.get("rgbStimulus"):
                manifest["rgbStimulus"].update({
                    "stoppedAt": stopped,
                    "stopProcess": rgb_stop,
                    "blackScreenStop": black_stop,
                    "status": "stopped" if rgb_stop.get("owned") else manifest["rgbStimulus"].get("status", "disabled"),
                })
            manifest["client"].update({"stoppedAt": stopped, "returncode": returncode})
            manifest["updatedAt"] = stopped
            atomic_json(package_dir / "manifest.json", manifest)
        try:
            self._event(package_dir, "recording_stopped", {"response": recording_stop, "cutoffAt": session["recordingCutoffAt"]})
        except Exception:
            pass

        settings = arm_record.get("settings", {})
        normal_reason = original_reason if reason == "recording_stop_retry" else reason
        requested_mode = (manifest.get("stopRequest") or {}).get("mode")
        should_return = requested_mode == "return_home" if requested_mode is not None else settings.get("afterRollout", True)
        auto_home = (self._session_executes_actions(session)
                     and settings.get("enabled") is True and should_return
                     and normal_reason in {"client_completed", "operator_stop"}
                     and final_state == "stopped" and bool(hold and hold.get("success"))
                     and not self.motion["emergencyStopLatched"])
        if auto_home:
            try:
                self._motion_gate()
                # Recorder shutdown and closed bag files are prerequisites to
                # return motion. No destructive trimming of original evidence.
                if self.dcs.status().get("is_collecting") or any(package_dir.rglob("*.active")):
                    raise EvalError("录制关闭尚未确认，已跳过结束归位", 409, "recording_not_closed")
                arm_record["postHomeStartedAt"] = now_iso()
                with self.lock:
                    session["stopPhase"] = "returning_home"
                result = self._run_home(settings, "returning_home", session)
                arm_record.update({"postHome": result, "postHomeCompletedAt": now_iso()})
                self._event(package_dir, "post_home_completed", {**result, "outsideRollout": True})
            except Exception as exc:
                arm_record["postHome"] = {"success": False, "error": str(exc)}
                manifest.setdefault("warnings", []).append(f"post-rollout home failed/skipped: {exc}")
        # Metrics use the closed recording only. Compute them after the return
        # motion so decoding recorded poses cannot delay the requested reset.
        with self.lock:
            session["stopPhase"] = "computing_metrics"
        self._write_real_metrics(package_dir, manifest)
        with self.lock:
            if manifest.get("softwareStop"):
                reason = "software_stop"
            session["status"] = final_state
            session["stopPhase"] = None
            session["_finishStarted"] = final_state != "stop_failed"
            manifest["status"] = final_state
            manifest["updatedAt"] = now_iso()
            manifest["stop"] = {
                "reason": reason, "firstReason": original_reason or reason,
                "mode": requested_mode,
                "requestedAt": (manifest.get("stopRequest") or {}).get("requestedAt"),
                "clientReturncode": returncode if returncode is not None else manifest.get("stop", {}).get("clientReturncode"),
                "recordingResponse": recording_stop, "stoppedAt": stopped,
            }
            atomic_json(package_dir / "manifest.json", manifest)
        return self.current_status()

    def add_event(self, event_type: str, details: Dict[str, Any]) -> Dict[str, Any]:
        if not self.session_operation_lock.acquire(blocking=False):
            raise EvalError(
                "当前 package 正在执行评分、事件写入或归档操作",
                409,
                "session_operation_in_progress",
            )
        try:
            return self._add_event(event_type, details)
        finally:
            self.session_operation_lock.release()

    def _add_event(self, event_type: str, details: Dict[str, Any]) -> Dict[str, Any]:
        allowed = {
            "subgoal",
            "intervention",
            "safety_event",
            "collision",
            "emergency_stop",
            "device_state",
            "note",
        }
        if event_type not in allowed:
            raise EvalError(f"不支持的事件类型：{event_type}")
        with self.lock:
            if not self.current:
                raise EvalError("没有当前 rollout", 409, "no_rollout")
            if self.current["status"] in {"finalizing", "finalized"}:
                raise EvalError(
                    "Package 已归档，不能再追加事件",
                    409,
                    "package_immutable",
                )
            package_dir = Path(self.current["packagePath"])
            session_id = self.current["id"]
        event = self._event(package_dir, event_type, details)
        event["sessionId"] = session_id
        return event

    def _event(
        self, package_dir: Path, event_type: str, details: Dict[str, Any]
    ) -> Dict[str, Any]:
        event = {
            "timestamp": now_iso(),
            "monotonicNs": time.monotonic_ns(),
            "rosStamp": self.ros.now_stamp(),
            "type": event_type,
            "details": details,
        }
        append_jsonl(package_dir / "events.jsonl", event)
        return event

    @staticmethod
    def _write_real_metrics(package_dir: Path, manifest: Dict[str, Any]) -> Dict[str, Any]:
        """Write the evidence-backed metrics file and return its manifest summary."""
        try:
            metrics_data = compute_real_metrics(package_dir)
        except Exception as exc:  # optional decoder failures must not lose a package
            metrics_data = {
                "schema_version": 1,
                "rule_revision": "real_robot_v1",
                "time_source": "ros_publish_time_ns",
                "source_files": [],
                "episodes": [],
                "aggregate": {},
                "metrics": {},
                "evidence": {
                    "mcap_count": 0,
                    "pose_topics": {},
                    "model_actions_are_not_measured_ee": True,
                    "errors": [str(exc)],
                },
            }
        atomic_json(package_dir / "metrics.json", metrics_data)
        summary = {
            "path": "metrics.json",
            "ruleRevision": metrics_data.get("rule_revision"),
            "timeSource": metrics_data.get("time_source"),
            "aggregate": metrics_data.get("aggregate", {}),
            "metrics": metrics_data.get("metrics", {}),
            "evidence": metrics_data.get("evidence", {}),
        }
        manifest["metrics"] = summary
        manifest["updatedAt"] = now_iso()
        atomic_json(package_dir / "manifest.json", manifest)
        return summary

    def save_score(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if not self.session_operation_lock.acquire(blocking=False):
            raise EvalError(
                "当前 package 正在执行评分、事件写入或归档操作",
                409,
                "session_operation_in_progress",
            )
        try:
            return self._save_score(payload)
        finally:
            self.session_operation_lock.release()

    def _save_score(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        with self.lock:
            if not self.current or self.current["status"] not in SCORABLE_STATES:
                raise EvalError("Rollout 停止后才能评分", 409, "rollout_not_finished")
            session = self.current
            if (
                payload.get("sessionId") != session["id"]
                or payload.get("taskId") != session["taskId"]
                or payload.get("rollout") != session["rollout"]
            ):
                raise EvalError(
                    "评分表与当前 session 不一致，请刷新页面",
                    409,
                    "score_session_mismatch",
                )
            package_dir = Path(session["packagePath"])
            task = session["manifest"]["task"]
            rollout = session["manifest"]["rollout"]
        objective = payload.get("objective")
        evaluators = payload.get("evaluators")
        if not isinstance(objective, dict):
            raise EvalError("缺少客观评分")
        # Apply the current scoring exclusions to older task snapshots too.
        # Preserve the task recorded at collection time for provenance.
        scoring_labels = [
            label for label in task["subgoals"]
            if not (task["id"] == "T2" and label == "重新观察并调整柔性状态")
            and not (task["id"] == "T1" and label == "完成观察阶段且未提前按键")
        ]
        subgoals = objective.get("subgoals")
        if not isinstance(subgoals, list) or len(subgoals) != len(scoring_labels):
            raise EvalError(f"必须对 {len(scoring_labels)} 个 subgoal 逐项评分，请刷新评分表")
        normalized_subgoals = []
        for index, (label, completed) in enumerate(zip(scoring_labels, subgoals), 1):
            if isinstance(completed, dict):
                value = completed.get("completed")
            else:
                value = completed
            if not isinstance(value, bool):
                raise EvalError(f"Subgoal {index} 必须为完成/未完成")
            normalized_subgoals.append(
                {"index": index, "label": label, "completed": value}
            )
        task_success = objective.get("taskSuccess")
        if not (
            isinstance(task_success, bool)
            or (type(task_success) is int and task_success in (0, 1))
        ):
            raise EvalError("Task Success 必须是 0 或 1")
        recovery_success = objective.get("recoverySuccess")
        recovery_is_binary = isinstance(recovery_success, bool) or (
            type(recovery_success) is int and recovery_success in (0, 1)
        )
        if rollout["category"] == "failure_recover" and not recovery_is_binary:
            raise EvalError("Failure Recover rollout 必须填写 Recovery Success")
        for field in ("interventionCount", "retryCount"):
            value = objective.get(field, 0)
            if isinstance(value, bool) or not isinstance(value, int):
                raise EvalError(f"{field} 必须是非负整数")
            if value < 0:
                raise EvalError(f"{field} 必须是非负整数")
            objective[field] = value
        for field in ("collisionEvent", "safetyEvent"):
            if not isinstance(objective.get(field), bool):
                raise EvalError(f"{field} 必须是布尔值")

        dimensions = ("executionQuality", "efficiency", "safety", "recoveryRobustness")
        if not isinstance(evaluators, list) or len(evaluators) != 1:
            raise EvalError("必须由 1 名 evaluator 评分")
        normalized_evaluators = []
        for index, evaluator in enumerate(evaluators, 1):
            if not isinstance(evaluator, dict):
                raise EvalError(f"Evaluator {index} 格式无效")
            # Evaluator identity is intentionally omitted from the web form;
            # preserve the old JSON shape with a fixed label while accepting
            # historical/API callers that provide a name.
            name = str(evaluator.get("name") or "现场评测").strip() or "现场评测"
            scores = evaluator.get("scores", {})
            normalized_scores = {}
            for dimension in dimensions:
                value = scores.get(dimension)
                if isinstance(value, bool) or not isinstance(value, int):
                    raise EvalError(f"{name} 的 {dimension} 必须为 1–3")
                if value not in (1, 2, 3):
                    raise EvalError(f"{name} 的 {dimension} 必须为 1–3")
                normalized_scores[dimension] = value
            normalized_evaluators.append(
                {
                    "name": name,
                    "scores": normalized_scores,
                    "average": round(
                        sum(normalized_scores.values()) / len(dimensions), 3
                    ),
                    "notes": str(evaluator.get("notes", "")).strip(),
                }
            )
        completed = sum(item["completed"] for item in normalized_subgoals)
        dimension_averages = {
            dimension: round(
                sum(item["scores"][dimension] for item in normalized_evaluators) / len(normalized_evaluators),
                3,
            )
            for dimension in dimensions
        }
        metrics_summary = self._write_real_metrics(package_dir, session["manifest"])
        score = {
            "schemaVersion": 1,
            "recordedAt": now_iso(),
            "sessionId": session["id"],
            "taskId": session["taskId"],
            "rollout": session["rollout"],
            "objective": {
                "taskSuccess": int(bool(task_success)),
                "subgoals": normalized_subgoals,
                "completedSubgoals": completed,
                "totalSubgoals": len(normalized_subgoals),
                "subgoalProgress": round(completed / len(normalized_subgoals), 6),
                "recoverySuccess": (
                    int(bool(recovery_success))
                    if recovery_is_binary
                    else None
                ),
                "collisionEvent": bool(objective.get("collisionEvent", False)),
                "safetyEvent": bool(objective.get("safetyEvent", False)),
                "interventionCount": objective["interventionCount"],
                "retryCount": objective["retryCount"],
                "notes": str(objective.get("notes", "")).strip(),
            },
            "humanEvaluation": {
                "scale": {"min": 1, "max": 3},
                "dimensions": list(dimensions),
                "evaluators": normalized_evaluators,
                "dimensionAverages": dimension_averages,
                "overallAverage": round(
                    sum(item["average"] for item in normalized_evaluators) / len(normalized_evaluators), 3
                ),
            },
            "automaticMetrics": metrics_summary,
        }
        if task["id"] == "T2":
            score["objective"]["subgoalRuleRevision"] = "t2_three_subgoals_20261115"
            score["objective"]["excludedSubgoals"] = ["重新观察并调整柔性状态"]
        if task["id"] == "T1":
            score["objective"]["subgoalRuleRevision"] = "t1_button_subgoals_20261116"
            score["objective"]["excludedSubgoals"] = ["完成观察阶段且未提前按键"]
        atomic_json(package_dir / "score.json", score)
        with self.lock:
            session["status"] = "scored"
            session["manifest"]["status"] = "scored"
            session["manifest"]["scoreStatus"] = "scored"
            session["manifest"]["updatedAt"] = now_iso()
            session["manifest"]["score"] = {
                "path": "score.json",
                "taskSuccess": score["objective"]["taskSuccess"],
                "subgoalProgress": score["objective"]["subgoalProgress"],
                "humanAverage": score["humanEvaluation"]["overallAverage"],
            }
            atomic_json(package_dir / "manifest.json", session["manifest"])
        self._event(package_dir, "score_saved", session["manifest"]["score"])
        return score

    def finalize(self) -> Dict[str, Any]:
        if not self.session_operation_lock.acquire(blocking=False):
            raise EvalError(
                "当前 package 正在执行评分、事件写入或归档操作",
                409,
                "session_operation_in_progress",
            )
        try:
            return self._finalize()
        finally:
            self.session_operation_lock.release()

    def _require_review_idle(self, package_dir: Path, session: Optional[Dict[str, Any]] = None) -> None:
        """Review transitions never stop processes, cancel holds, or touch hardware."""
        if (self.client.status()["running"] or self.motion_lock.locked()
                or self.software_stop_lock.locked() or self.recording_stop_lock.locked()
                or self._emergency_cleanup_running or self._recording_stop_jobs
                or (session and session.get("recordingStarted"))):
            raise EvalError("Client、归位或停止收尾仍在进行，不能切换评分会话", 409, "rollout_running")
        if self.arm_controller is not None:
            try:
                arm_status = self.arm_controller.status()
            except Exception as exc:
                raise EvalError(f"无法确认机械臂保持状态：{exc}", 409, "arm_motion_state_unknown")
            stationary_hold = (arm_status.get("holding") is True
                               and arm_status.get("available") is True
                               and arm_status.get("holdingAtTarget") is True
                               and "holdingError" in arm_status
                               and arm_status["holdingError"] is None)
            if (arm_status.get("homing") is not False
                    or not (arm_status.get("holding") is False or stationary_hold)):
                raise EvalError("机械臂仍在归位，或保持未到位/反馈不健康；不能切换评分会话", 409, "arm_motion_busy")
        if any(package_dir.rglob("*.active")):
            raise EvalError("录制文件尚未关闭，不能切换评分会话", 409, "collection_active")
        status = self.dcs.status()
        if status.get("is_collecting") is not False:
            raise EvalError("未确认采集服务已停止录制", 409,
                            "collection_active" if status.get("is_collecting") else "collection_state_unknown")
        queue = status.get("mcap_queue") or {}
        if status.get("is_converting") is not False:
            raise EvalError("转换仍在进行或其状态未知", 409, "mcap_conversion_active")
        if queue.get("current_task") or int(queue.get("queue_size", 0) or 0):
            raise EvalError("MCAP 转换队列尚未清空", 409, "mcap_conversion_active")

    def defer_review(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Retain a stopped, unscored attempt without excluding it from evaluation."""
        if payload.get("confirm") is not True:
            raise EvalError("暂存待评分需要明确确认", 409, "confirmation_required")
        reason = payload.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise EvalError("请填写真实的暂存原因", 400, "review_reason_required")
        if not self.start_lock.acquire(blocking=False):
            raise EvalError("已有 rollout 或 server 操作正在处理中", 409, "server_operation_in_progress")
        try:
            if not self.session_operation_lock.acquire(blocking=False):
                raise EvalError("当前 package 操作正在处理中", 409, "session_operation_in_progress")
            try:
                with self.lock:
                    session = self.current
                    if not session or payload.get("sessionId") != session["id"]:
                        raise EvalError("Rollout session 已改变，请刷新页面", 409, "session_changed")
                    if session["status"] not in ("stopped", "client_failed"):
                        raise EvalError("仅已停止的未评分评测可暂存", 409, "review_requires_stopped")
                    package_dir = Path(session["packagePath"])
                    if (session["manifest"].get("score") or (package_dir / "score.json").exists()
                            or session["manifest"].get("disposition", {}).get("excludedFromEvaluation")):
                        raise EvalError("已有评分或排除结论，不能暂存为未评分", 409, "review_not_unscored")
                self._require_review_idle(package_dir, session)
                try:
                    originals = {name: (package_dir / name).read_bytes()
                                 for name in ("manifest.json", "events.jsonl", "server_config.json")}
                    manifest = json.loads(originals["manifest.json"])
                except (OSError, ValueError) as exc:
                    raise EvalError(f"原始评测证据无法读取：{exc}", 409, "review_evidence_missing")
                if manifest != session["manifest"]:
                    raise EvalError("评测记录已改变，请刷新后重试", 409, "session_changed")
                review = {
                    "reason": reason.strip(), "deferredAt": now_iso(),
                    "originalTerminalStatus": session["status"],
                    "originalManifest": "manifest.before_review_deferral.json",
                    "originalEvents": "events.before_review_deferral.jsonl",
                    "serverConfigSha256": hashlib.sha256(originals["server_config.json"]).hexdigest(),
                }
                for source, target in (("manifest.json", review["originalManifest"]),
                                       ("events.jsonl", review["originalEvents"])):
                    backup = package_dir / target
                    if not backup.exists():
                        with backup.open("xb") as handle:
                            handle.write(originals[source])
                manifest.update(status="awaiting_review", scoreStatus="unscored", review=review,
                                updatedAt=review["deferredAt"])
                self._event(package_dir, "review_deferred", {"sessionId": session["id"], **review})
                atomic_json(package_dir / "manifest.json", manifest)
                with self.lock:
                    self.current = None
                return {"success": True, "package": package_dir.name, **self.current_status()}
            finally:
                self.session_operation_lock.release()
        finally:
            self.start_lock.release()

    def resume_review(self, package_name: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Resume scoring from a saved package, independent of the deployed model."""
        if payload.get("confirm") is not True:
            raise EvalError("恢复评分需要明确确认", 409, "confirmation_required")
        if not self.start_lock.acquire(blocking=False):
            raise EvalError("已有 rollout 或 server 操作正在处理中", 409, "server_operation_in_progress")
        try:
            if not self.session_operation_lock.acquire(blocking=False):
                raise EvalError("当前 package 操作正在处理中", 409, "session_operation_in_progress")
            try:
                with self.lock:
                    if self.current and self.current["status"] != "finalized":
                        raise EvalError("请先完成或暂存当前评测，不能覆盖评分会话", 409, "rollout_running")
                package_dir = self._recording_package_dir(package_name)
                self._require_review_idle(package_dir)
                try:
                    manifest = json.loads((package_dir / "manifest.json").read_text(encoding="utf-8"))
                except (OSError, ValueError) as exc:
                    raise EvalError(f"无法读取评测记录：{exc}", 409, "review_evidence_missing")
                if payload.get("sessionId") != manifest.get("sessionId"):
                    raise EvalError("Rollout session 已改变，请刷新页面", 409, "session_changed")
                if manifest.get("status") != "awaiting_review" or manifest.get("scoreStatus") != "unscored":
                    raise EvalError("只能恢复暂存待评分的评测", 409, "review_not_deferred")
                if manifest.get("score") or (package_dir / "score.json").exists():
                    raise EvalError("评测包已有评分，不能作为未评分恢复", 409, "review_not_unscored")
                try:
                    original = json.loads((package_dir / "manifest.before_review_deferral.json").read_text())
                    server_hash = hashlib.sha256((package_dir / "server_config.json").read_bytes()).hexdigest()
                    review = manifest["review"]
                    if (review["originalTerminalStatus"] not in ("stopped", "client_failed")
                            or review["originalTerminalStatus"] != original.get("status")
                            or server_hash != review["serverConfigSha256"]
                            or any(manifest.get(key) != original.get(key)
                                   for key in ("sessionId", "model", "task", "rollout", "protocolSnapshot"))):
                        raise ValueError("原始模型、任务或server快照已改变")
                    manifest["status"] = review["originalTerminalStatus"]
                    manifest["updatedAt"] = now_iso()
                    review["resumedAt"] = manifest["updatedAt"]
                    session = self._session_from_manifest(package_dir, manifest)
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    raise EvalError(f"暂存证据核验失败：{exc}", 409, "review_snapshot_changed")
                self._event(package_dir, "review_resumed", {"sessionId": session["id"], "resumedAt": review["resumedAt"]})
                atomic_json(package_dir / "manifest.json", manifest)
                with self.lock:
                    self.current = session
                return {"success": True, "package": package_dir.name, **self.current_status()}
            finally:
                self.session_operation_lock.release()
        finally:
            self.start_lock.release()

    def close_dry_run(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Archive a stopped diagnostic run without inventing evaluation scores."""
        if not self.start_lock.acquire(blocking=False):
            raise EvalError("已有 rollout 或 server 操作正在处理中", 409, "server_operation_in_progress")
        try:
            if not self.session_operation_lock.acquire(blocking=False):
                raise EvalError("当前 package 操作正在处理中", 409, "session_operation_in_progress")
            try:
                with self.lock:
                    if not self.current or payload.get("sessionId") != self.current.get("id"):
                        raise EvalError("Dry-run session 已改变，请刷新页面", 409, "session_changed")
                    session = self.current
                    if session.get("status") not in {"stopped", "client_failed"}:
                        raise EvalError("只能关闭已停止的 Dry-run", 409, "dry_run_not_stopped")
                    if self._client_dry_run(session["manifest"].get("client", {}).get("command")) is not True:
                        raise EvalError("仅 Dry-run 可不评分归档", 409, "not_dry_run")
                    if session.get("recordingStarted") or self.client.status()["running"]:
                        raise EvalError("Client 或录制仍在运行", 409, "rollout_running")
                    if payload.get("reason") != "switch_to_real_execution":
                        raise EvalError("关闭原因必须为 switch_to_real_execution", 400, "dry_run_close_reason_required")
                    package_dir = Path(session["packagePath"])
                    if any(package_dir.rglob("*.active")):
                        raise EvalError("仍有活动录制文件，不能归档", 409, "collection_active")
                return self._finalize(exclusion_disposition={
                    "kind": "dry_run",
                    "excludedFromEvaluation": True,
                    "reason": "switch_to_real_execution",
                    "closedAt": now_iso(),
                    "originalManifest": "manifest.before_dry_run_close.json",
                })
            finally:
                self.session_operation_lock.release()
        finally:
            self.start_lock.release()

    def close_unstarted(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Exclude a setup failure only when no evaluation execution occurred."""
        if not self.start_lock.acquire(blocking=False):
            raise EvalError("已有 rollout 或归位操作正在处理中", 409, "server_operation_in_progress")
        try:
            if not self.session_operation_lock.acquire(blocking=False):
                raise EvalError("当前 package 操作正在处理中", 409, "session_operation_in_progress")
            try:
                with self.lock:
                    if not self.current or payload.get("sessionId") != self.current.get("id"):
                        raise EvalError("Rollout session 已改变，请刷新页面", 409, "session_changed")
                    session = self.current
                    if session.get("status") != "setup_failed":
                        raise EvalError("仅启动前失败的评测可通过此操作排除", 409, "not_unstarted_setup_failure")
                    if payload.get("reason") != "setup_failed_before_execution":
                        raise EvalError("排除原因必须为 setup_failed_before_execution", 400, "unstarted_close_reason_required")
                    manifest = session["manifest"]
                    client = manifest.get("client", {})
                    recording = manifest.get("recording", {})
                    if (client.get("started") is not False
                            or any(client.get(key, 0) != 0 for key in ("launchAttemptCount", "startedCount", "invocationCount"))
                            or any(client.get(key) for key in ("startedAt", "process", "command"))
                            or session.get("clientStarted")
                            or recording.get("started") is not False
                            or recording.get("startedAt")
                            or recording.get("response")
                            or any(session.get(key) for key in (
                                "recordingStarted", "recordingCaptured", "recordingSaved",
                            ))):
                        raise EvalError("Client 或录制已有执行记录，不能作为未开始评测排除", 409, "evaluation_already_started")
                    if (self.client.status()["running"] or self.motion_lock.locked()
                            or self.software_stop_lock.locked() or self._emergency_cleanup_running):
                        raise EvalError("Client、归位或停止收尾仍在进行", 409, "rollout_running")
                    package_dir = Path(session["packagePath"])
                    if any(package_dir.rglob("*.active")):
                        raise EvalError("仍有活动录制文件，不能归档", 409, "collection_active")
                    invalid_setup_recording = recording.get("stopResponse", {}).get("validation_passed") is False
                    if ((any(path.is_file() for path in (package_dir / "raw").rglob("*"))
                         and not invalid_setup_recording)
                            or (package_dir / "client.log").exists()
                            or (package_dir / "score.json").exists() or manifest.get("score")):
                        raise EvalError("已有录制或评分文件，不能作为未开始评测排除", 409, "evaluation_already_started")
                return self._finalize(exclusion_disposition={
                    "kind": "unstarted_setup_failure",
                    "excludedFromEvaluation": True,
                    "reason": "setup_failed_before_execution",
                    "closedAt": now_iso(),
                    "originalManifest": "manifest.before_unstarted_close.json",
                    "originalEvents": "events.before_unstarted_close.jsonl",
                })
            finally:
                self.session_operation_lock.release()
        finally:
            self.start_lock.release()

    def _finalize(self, *, exclusion_disposition: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        with self.lock:
            if not self.current:
                raise EvalError("请先完成评分", 409, "score_required")
            session = self.current
            package_dir = Path(session["packagePath"])
            if session["status"] == "finalized":
                try:
                    return json.loads(
                        (package_dir / "package_index.json").read_text(encoding="utf-8")
                    )
                except (OSError, ValueError):
                    raise EvalError(
                        "已归档 package 的完整性清单损坏",
                        500,
                        "package_index_invalid",
                    )
            if exclusion_disposition is None and session["status"] not in {"scored", "finalizing"}:
                raise EvalError("请先完成评分", 409, "score_required")
        dcs_status = self.dcs.status()
        mcap_queue = dcs_status.get("mcap_queue") or {}
        if dcs_status.get("is_collecting"):
            raise EvalError(
                "采集服务当前仍在录制，不能安全冻结评测包",
                409,
                "collection_active",
            )
        if (exclusion_disposition is not None
                and exclusion_disposition.get("kind") == "unstarted_setup_failure"
                and dcs_status.get("is_collecting") is not False):
            raise EvalError("未确认采集服务处于空闲状态，不能排除评测", 409, "collection_state_unknown")
        if dcs_status.get("is_converting") or mcap_queue.get("current_task") or int(
            mcap_queue.get("queue_size", 0) or 0
        ):
            raise EvalError(
                "MCAP 转换或上传仍在进行，请等待采集服务队列清空后再归档",
                409,
                "mcap_conversion_active",
            )

        with self.lock:
            if exclusion_disposition is not None:
                for key, filename in (("originalManifest", "manifest.json"), ("originalEvents", "events.jsonl")):
                    if key not in exclusion_disposition:
                        continue
                    original = package_dir / exclusion_disposition[key]
                    if not original.exists():
                        # Preserve exact bytes, including the original failure.
                        with original.open("xb") as handle:
                            handle.write((package_dir / filename).read_bytes())
                session["manifest"]["disposition"] = exclusion_disposition
                session["manifest"]["scoreStatus"] = "not_applicable"
            session["status"] = "finalizing"
            session["manifest"]["status"] = "finalizing"
            session["manifest"]["updatedAt"] = now_iso()
            atomic_json(package_dir / "manifest.json", session["manifest"])
        self._event(
            package_dir,
            "package_finalizing",
            {"message": "evidence files are frozen while hashes are generated"},
        )

        with self.lock:
            self._write_real_metrics(package_dir, session["manifest"])

        source_paths = [
            path
            for path in sorted(package_dir.rglob("*"))
            if path.is_file() and path.name != "package_index.json"
        ]
        recording_paths = [
            path
            for path in source_paths
            if str(path.relative_to(package_dir)).startswith("raw/")
            and path.stat().st_size > 0
        ]
        active_recordings = [
            path for path in recording_paths if path.name.endswith(".active")
        ]
        mcap_paths = [path for path in recording_paths if path.suffix == ".mcap"]
        stop_response = (
            session["manifest"].get("recording", {}).get("stopResponse") or {}
        )
        recording_validated = stop_response.get("validation_passed") is True
        bag_name = Path(
            str(
                session["manifest"]
                .get("recording", {})
                .get("response", {})
                .get("bag_path", "")
            )
        ).name
        conversion_failed = any(
            item.get("bag_path") == bag_name
            for item in mcap_queue.get("failed_tasks", [])
        )
        has_recording = bool(recording_paths)
        required_paths = {
            "manifestPresent": package_dir / "manifest.json",
            "resetPresent": package_dir / "reset.json",
            "eventsPresent": package_dir / "events.jsonl",
            "scorePresent": package_dir / "score.json",
            "recordingConfigPresent": package_dir / "recording_config.yaml",
            "serverConfigPresent": package_dir / "server_config.json",
            "clientLogPresent": package_dir / "client.log",
            "metricsPresent": package_dir / "metrics.json",
            "layoutMetadataPresent": package_dir / "layout" / "layout.json",
            "layoutLiveImagePresent": package_dir / "layout" / "live.png",
            "layoutReferenceImagePresent": package_dir / "layout" / "reference.png",
            "layoutOverlayImagePresent": package_dir / "layout" / "overlay.png",
        }
        presence_checks = {
            key: path.is_file() and path.stat().st_size > 0
            for key, path in required_paths.items()
        }
        client_started = session["manifest"].get("client", {}).get("started") is True
        client_invocation_count = int(
            session["manifest"].get("client", {}).get("invocationCount", 0) or 0
        )
        client_launch_attempt_count = int(
            session["manifest"].get("client", {}).get("launchAttemptCount", 0) or 0
        )
        client_started_count = int(
            session["manifest"].get("client", {}).get("startedCount", 0) or 0
        )
        single_client_invocation = bool(
            client_launch_attempt_count == 1
            and client_started_count == 1
            and client_invocation_count == 1
        )
        complete = bool(
            has_recording
            and not session["manifest"].get("disposition", {}).get("excludedFromEvaluation", False)
            and recording_validated
            and bool(mcap_paths)
            and not active_recordings
            and not conversion_failed
            and client_started
            and single_client_invocation
            and all(presence_checks.values())
        )

        finalized_at = now_iso()
        final_manifest = copy.deepcopy(session["manifest"])
        final_manifest["status"] = "finalized"
        final_manifest["updatedAt"] = finalized_at
        final_manifest["finalizedAt"] = finalized_at
        final_manifest["packageIndex"] = {
                "path": "package_index.json",
                "complete": complete,
                "fileCount": len(source_paths),
        }
        final_manifest_bytes = json_document_bytes(final_manifest)

        files = []
        for path in source_paths:
            relative = str(path.relative_to(package_dir))
            if relative == "manifest.json":
                entry = {
                    "path": relative,
                    "sizeBytes": len(final_manifest_bytes),
                    "modifiedAt": finalized_at,
                    "sha256": hashlib.sha256(final_manifest_bytes).hexdigest(),
                }
            else:
                stat = path.stat()
                digest = hashlib.sha256()
                with path.open("rb") as handle:
                    for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
                        digest.update(chunk)
                entry = {
                    "path": relative,
                    "sizeBytes": stat.st_size,
                    "modifiedAt": datetime.fromtimestamp(stat.st_mtime)
                    .astimezone()
                    .isoformat(timespec="milliseconds"),
                    "sha256": digest.hexdigest(),
                }
            files.append(entry)
        index = {
            "schemaVersion": 1,
            "generatedAt": finalized_at,
            "sessionId": session["id"],
            "package": package_dir.name,
            "complete": complete,
            "checks": {
                "recordingPresent": has_recording,
                "recordingValidated": recording_validated,
                "mcapPresent": bool(mcap_paths),
                "noActiveRecordingFiles": not active_recordings,
                "mcapConversionFailed": conversion_failed,
                "clientStarted": client_started,
                "singleClientInvocation": single_client_invocation,
                **presence_checks,
            },
            "mcapQueueSnapshot": mcap_queue,
            "files": files,
        }
        atomic_json(package_dir / "package_index.json", index)
        atomic_json(package_dir / "manifest.json", final_manifest)
        with self.lock:
            session["manifest"] = final_manifest
            session["status"] = "finalized"
        return index

    def _recording_package_dir(self, package_name: str) -> Path:
        """Resolve a local recording package without allowing path traversal."""
        name = str(package_name or "").strip()
        if not SAFE_ID.fullmatch(name):
            raise EvalError("无效 recording package 名称", 400, "recording_not_found")
        root = Path(self.refresh_config()["paths"]["recordings"]).expanduser().resolve()
        package = (root / name).resolve()
        if not is_within(package, root) or not package.is_dir():
            raise EvalError(f"Recording package 不存在：{name}", 404, "recording_not_found")
        return package

    def upload_recordings(
        self,
        package_names: Any,
        remote_dir: str,
        confirm: bool = False,
    ) -> Dict[str, Any]:
        """Upload selected finalized packages to an explicit remote directory.

        Upload is intentionally separate from checkpoint deployment.  The
        remote path must be absolute and is created with SSH before rsync.
        This method never changes or deletes a local package.
        """
        if confirm is not True:
            raise EvalError("上传 recording 需要明确确认", 409, "confirmation_required")
        if not isinstance(package_names, list) or not package_names:
            raise EvalError("请至少选择一个 recording package", 400, "recordings_required")
        if len(package_names) > 100:
            raise EvalError("一次最多上传 100 个 recording package", 400, "too_many_recordings")
        remote_dir = str(remote_dir or "").strip()
        if (
            not remote_dir
            or not remote_dir.startswith("/")
            or "\n" in remote_dir
            or "\r" in remote_dir
            or any(part == ".." for part in PurePosixPath(remote_dir).parts)
        ):
            raise EvalError(
                "remoteDir 必须是无换行、无 .. 的绝对路径",
                400,
                "remote_dir_invalid",
            )
        if not self.start_lock.acquire(blocking=False):
            raise EvalError("当前已有 rollout 或 server 操作正在处理中", 409, "server_operation_in_progress")
        try:
            with self.lock:
                if self.current and self.current.get("status") != "finalized":
                    raise EvalError("rollout 尚未完成，不能上传", 409, "rollout_running")
            config = self.refresh_config()
            settings = config["a800"]
            # Recording archival only needs the SSH transport fields. Do not
            # require an active Policy Server checkpoint or repository here.
            # Uploading finalized evidence must remain available while the
            # A800 model selection is intentionally empty or offline.
            if not str(settings.get("sshTarget", "")).strip():
                raise EvalError("A800 配置缺少：sshTarget", 400, "a800_ssh_target_missing")
            if not str(settings.get("identityFile", "")).strip():
                raise EvalError("A800 配置缺少：identityFile", 400, "a800_identity_missing")
            packages: List[Path] = []
            for raw_name in package_names:
                package = self._recording_package_dir(str(raw_name))
                try:
                    manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
                except (OSError, ValueError) as exc:
                    raise EvalError(f"无法读取 package manifest：{package.name}: {exc}", 409, "recording_invalid")
                if manifest.get("status") != "finalized":
                    raise EvalError(f"只能上传 finalized package：{package.name}", 409, "recording_not_finalized")
                packages.append(package)

            # Create the destination without invoking a shell locally.
            mkdir_command = self._ssh_prefix(settings)
            mkdir_command.extend(
                [settings["sshTarget"], f"mkdir -p -- {shlex.quote(remote_dir)}"]
            )
            try:
                mkdir_result = subprocess.run(
                    mkdir_command,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )
            except FileNotFoundError as exc:
                raise EvalError(f"SSH 不可用：{exc}", 502, "upload_ssh_unavailable")
            if mkdir_result.returncode != 0:
                detail = (mkdir_result.stderr or mkdir_result.stdout or "unknown error").strip()
                raise EvalError(f"远端目录创建失败：{detail}", 502, "upload_remote_mkdir_failed")

            ssh_transport = shlex.join(self._ssh_prefix(settings))
            uploaded = []
            for package in packages:
                command = [
                    "rsync",
                    "-a",
                    "--partial",
                    "--protect-args",
                    "-e",
                    ssh_transport,
                    str(package),
                    f"{settings['sshTarget']}:{remote_dir.rstrip('/')}/",
                ]
                try:
                    result = subprocess.run(
                        command,
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        text=True,
                        timeout=1800,
                        check=False,
                    )
                except FileNotFoundError as exc:
                    raise EvalError(f"rsync 不可用：{exc}", 502, "upload_rsync_unavailable")
                if result.returncode != 0:
                    detail = (result.stderr or result.stdout or "unknown error").strip()
                    raise EvalError(
                        f"上传 {package.name} 失败：{detail}",
                        502,
                        "recording_upload_failed",
                    )
                uploaded.append(
                    {
                        "package": package.name,
                        "remotePath": f"{remote_dir.rstrip('/')}/{package.name}",
                    }
                )
            return {
                "success": True,
                "remoteDir": remote_dir,
                "uploaded": uploaded,
                "transport": "rsync-over-ssh",
            }
        except subprocess.TimeoutExpired:
            raise EvalError("上传 recording 超时", 504, "recording_upload_timeout")
        finally:
            self.start_lock.release()

    def delete_recording(self, package_name: str, confirm: bool = False) -> Dict[str, Any]:
        """Delete one finalized local package after an explicit confirmation."""
        if confirm is not True:
            raise EvalError("删除 recording 需要明确确认", 409, "confirmation_required")
        if not self.start_lock.acquire(blocking=False):
            raise EvalError("当前已有 rollout 或 server 操作正在处理中", 409, "server_operation_in_progress")
        try:
            with self.lock:
                if self.current and self.current.get("status") != "finalized":
                    raise EvalError("rollout 尚未完成，不能删除 recording", 409, "rollout_running")
            package = self._recording_package_dir(package_name)
            try:
                manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise EvalError(f"无法读取 package manifest：{exc}", 409, "recording_invalid")
            if manifest.get("status") != "finalized":
                raise EvalError("只能删除 finalized package", 409, "recording_not_finalized")
            shutil.rmtree(package)
            return {"success": True, "package": package.name, "deleted": str(package)}
        finally:
            self.start_lock.release()

    def replay_recording(self, package_name: str, limit: int = 20000) -> Dict[str, Any]:
        """Return a read-only trace timeline; never publishes robot actions."""
        package = self._recording_package_dir(package_name)
        try:
            manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise EvalError(f"无法读取 package manifest：{exc}", 409, "recording_invalid")
        if manifest.get("status") != "finalized":
            raise EvalError("只能查看 finalized package", 409, "recording_not_finalized")
        try:
            limit = max(1, min(int(limit), 100000))
        except (TypeError, ValueError):
            raise EvalError("limit 必须是正整数", 400, "invalid_limit")
        trace_path = package / "client_trace.jsonl"
        trace: List[Dict[str, Any]] = []
        truncated = False
        if trace_path.is_file():
            try:
                with trace_path.open("r", encoding="utf-8") as handle:
                    for line_number, line in enumerate(handle):
                        if line_number >= limit:
                            truncated = True
                            break
                        if not line.strip():
                            continue
                        try:
                            item = json.loads(line)
                        except ValueError as exc:
                            raise EvalError(
                                f"client_trace.jsonl 第 {line_number + 1} 行无效：{exc}",
                                409,
                                "trace_invalid",
                            )
                        if isinstance(item, dict):
                            trace.append(item)
            except OSError as exc:
                raise EvalError(f"无法读取 client trace：{exc}", 409, "trace_unavailable")
        raw_files = [
            str(path.relative_to(package))
            for path in sorted((package / "raw").glob("**/*"))
            if path.is_file()
        ] if (package / "raw").is_dir() else []
        return {
            "success": True,
            "package": package.name,
            "readOnly": True,
            "actionReplay": False,
            "message": "仅返回 trace 时间线，不会向机器人发布动作",
            "trace": trace,
            "truncated": truncated,
            "rawFiles": raw_files,
        }

    @staticmethod
    def _client_dry_run(command: Any) -> Optional[bool]:
        if not isinstance(command, list) or not command:
            return None
        if "--dry-run" in command:
            return True
        if "--execute-actions" in command:
            return False
        # The Agilex client deliberately defaults to no robot commands. A
        # custom script without either flag has no known execution contract.
        if any(
            isinstance(argument, str)
            and PurePosixPath(argument).parts[-2:] == ("agilex_eval_client", "run.py")
            for argument in command
        ):
            return True
        return None

    def current_status(self) -> Dict[str, Any]:
        with self.lock:
            current = copy.deepcopy(self.current)
        if current:
            manifest = current.pop("manifest", {})
            command = (manifest.get("client") or {}).get("command")
            current["clientStarted"] = (manifest.get("client") or {}).get("started")
            current["setupError"] = manifest.get("setupError")
            current["clientDryRun"] = self._client_dry_run(command)
            stop = manifest.get("stop") or {}
            current["stopReason"] = stop.get("reason")
            current["clientReturncode"] = stop.get("clientReturncode")
            recording_stop = (manifest.get("recording") or {}).get("stopResponse") or {}
            current["recordingValidationErrors"] = (recording_stop.get("validation_result") or {}).get("errors", [])
            current["recordingCutoffAt"] = manifest.get("recording", {}).get("cutoffAt") or manifest.get("recording", {}).get("stoppedAt")
            current["recordingStopRequestedAt"] = manifest.get("recording", {}).get("stopRequestedAt")
            current["recordingClosedConfirmedAt"] = manifest.get("recording", {}).get("closedConfirmedAt")
            current["stopMode"] = (manifest.get("stopRequest") or {}).get("mode")
            current["metrics"] = manifest.get("metrics")
            current["homePose"] = copy.deepcopy((manifest.get("armMotion") or {}).get("settings", {}).get("homePose"))
            t1_sync = (manifest.get("rgbStimulus") or {}).get("startSync") or {}
            if t1_sync:
                current["t1Phase"] = t1_sync.get("phase")
                current["t1ObservationCapability"] = copy.deepcopy(t1_sync.get("nativeTemporalCapability"))
                current["t1ObservationOnlyChunks"] = t1_sync.get("observationOnlyChunks")
                current["t1SyncError"] = t1_sync.get("error")
            current.pop("_finishStarted", None)
        return {
            "reviewDeferralSupported": True,
            "current": current,
            "motion": self._motion_status(),
            "loadedModel": self.loaded_model(),
            "client": self.client.status(),
            "clientLog": self.client.tail(),
            "rgbPlayer": self.rgb_player.status(),
            "rgbPlayerLog": self.rgb_player.tail(),
            "rgbIdlePlayer": self.rgb_idle_player.status(),
            "rgbIdlePlayerLog": self.rgb_idle_player.tail(),
        }

    def recordings(self, limit: Optional[int] = 100) -> List[Dict[str, Any]]:
        config = self.refresh_config()
        root = Path(config["paths"]["recordings"]).expanduser()
        records = []
        if not root.is_dir():
            return records
        manifests = sorted(
            root.glob("*/manifest.json"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        selected = manifests if limit is None else manifests[:limit]
        for path in selected:
            try:
                manifest = json.loads(path.read_text(encoding="utf-8"))
                records.append(
                    {
                        "package": path.parent.name,
                        "sessionId": manifest.get("sessionId"),
                        "path": str(path.parent),
                        "status": manifest.get("status"),
                        "createdAt": manifest.get("createdAt"),
                        "updatedAt": manifest.get("updatedAt"),
                        "task": manifest.get("task"),
                        "rollout": manifest.get("rollout"),
                        "model": manifest.get("model"),
                        "layout": manifest.get("layout"),
                        "client": manifest.get("client"),
                        "score": manifest.get("score"),
                        "metrics": manifest.get("metrics"),
                        "scoreStatus": manifest.get("scoreStatus"),
                        "review": manifest.get("review"),
                        "packageIndex": manifest.get("packageIndex"),
                    }
                )
            except (OSError, ValueError):
                continue
        return records
