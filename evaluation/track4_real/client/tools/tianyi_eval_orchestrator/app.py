#!/usr/bin/env python3
"""Tianyi layout-linked real-robot evaluation web application."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

TOOL_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOL_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.songling_eval_orchestrator.app import create_app as create_shared_app
from tools.songling_eval_orchestrator.core import (
    TASKS_PATH,
    EvalOrchestrator,
    deep_merge,
    default_config as songling_default_config,
)
from tools.tianyi_eval_orchestrator.runtime import (
    Ros2BagCollectionServer,
    TianyiRosBridge,
)


DEFAULT_CONFIG_PATH = (
    Path.home() / ".config" / "tianyi_eval_orchestrator" / "config.json"
)
DEFAULT_ROSBAG_PROFILE = TOOL_DIR / "rosbag_eval.yaml"


def default_config():
    return deep_merge(
        songling_default_config(),
        {
            "paths": {
                "recordings": str(Path.home() / "bmk_infra" / "recordings_tianyi"),
                "layouts": str(Path.home() / "tianyi_eval_layouts"),
            },
            "collectionServer": {
                "url": "http://127.0.0.1:5055/owned-ros2-bag",
                "provider": "local_ros2_bag_all_topics",
                "platform": "tianyi",
                "recordingConfig": str(DEFAULT_ROSBAG_PROFILE),
            },
            "client": {
                "profile": {
                    "observationModality": (
                        "head + left hand + right hand RGB, Tianyi proprioception"
                    ),
                },
            },
            "cameras": {
                "front": "/ob_camera_head/color/image_raw/compressed",
                "left": "/ob_camera_left_hand/color/image_raw/compressed",
                "right": "/ob_camera_right_hand/color/image_raw/compressed",
                "reset": "/ob_camera_head/color/image_raw/compressed",
                "resetCameraIndependent": False,
            },
            "robotTopics": {
                "leftJoint": "",
                "rightJoint": "",
            },
            "tianyiRecording": {
                "recordAllTopics": True,
                "actionContractVerified": False,
                "actionTopics": [],
            },
            "safety": {
                "requireThreeCameras": True,
                "requireJointTopics": False,
                "requirePolicyReset": True,
            },
        },
    )


def create_app(
    config_path: Path = DEFAULT_CONFIG_PATH,
    *,
    tasks_path: Path = TASKS_PATH,
    start_ros: bool = False,
):
    return create_shared_app(
        config_path,
        start_ros=start_ros,
        config_defaults=default_config(),
        tasks_path=tasks_path,
        ros_factory=TianyiRosBridge,
        recorder_factory=Ros2BagCollectionServer,
        robot_code="tianyi",
        robot_display="Tianyi 2.5",
        tool_name="tianyi_eval_orchestrator",
        ros_generation=2,
        layout_port=5053,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5055)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--tasks", type=Path, default=TASKS_PATH)
    parser.add_argument(
        "--no-ros",
        action="store_true",
        help="Do not subscribe to ROS 2 (development/testing only)",
    )
    args = parser.parse_args()
    app = create_app(
        args.config,
        tasks_path=args.tasks,
        start_ros=not args.no_ros,
    )
    orchestrator: EvalOrchestrator = app.extensions["eval_orchestrator"]
    print("=" * 72)
    print("Tianyi Evaluation Orchestrator")
    print(f"Web: http://{args.host}:{args.port}")
    print(f"Config: {args.config}")
    print("ROS 2 base services are externally managed; this tool owns only its rosbag process.")
    print("=" * 72)
    try:
        app.run(
            host=args.host,
            port=args.port,
            threaded=True,
            debug=False,
            use_reloader=False,
        )
    finally:
        current = orchestrator.current_status().get("current")
        if current and current.get("status") in {"running", "stop_failed"}:
            try:
                orchestrator.stop_rollout("orchestrator_shutdown")
            except Exception as exc:
                print(f"Warning: failed to stop active rollout cleanly: {exc}")


if __name__ == "__main__":
    main()
