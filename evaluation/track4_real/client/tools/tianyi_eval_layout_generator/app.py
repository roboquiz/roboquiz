#!/usr/bin/env python3
"""Tianyi 2.5 ROS2 adapter for the categorized 23-rollout layout generator."""

import argparse
import importlib.util
import threading
from pathlib import Path


DEFAULT_TOPIC = "/ob_camera_head/color/image_raw/compressed"
DEFAULT_LAYOUT_DIR = Path.home() / "tianyi_eval_layouts"
DEFAULT_REFERENCE_DIR = Path.home() / "tianyi_eval_reference_frames"


def load_core():
    try:
        import layout_core

        return layout_core
    except ModuleNotFoundError as exc:
        if exc.name != "layout_core":
            raise
        core_path = (
            Path(__file__).resolve().parents[1]
            / "songling_eval_layout_generator"
            / "app.py"
        )
        if not core_path.is_file():
            raise RuntimeError(
                "缺少 layout_core.py；请使用 start.sh 部署，"
                "或确保 songling_eval_layout_generator/app.py 存在"
            )
        spec = importlib.util.spec_from_file_location("layout_core", core_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5053)
    parser.add_argument("--topic", default=DEFAULT_TOPIC)
    parser.add_argument("--layout-dir", default=str(DEFAULT_LAYOUT_DIR))
    parser.add_argument("--reference-dir", default=str(DEFAULT_REFERENCE_DIR))
    args = parser.parse_args()

    import rclpy
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import CompressedImage

    core = load_core()
    core.robot_code = "tianyi"
    core.robot_display = "Tianyi 2.5"
    core.camera_topic = args.topic
    core.layout_root = Path(args.layout_dir).expanduser().resolve()
    core.reference_root = Path(args.reference_dir).expanduser().resolve()
    core.layout_root.mkdir(parents=True, exist_ok=True)
    core.reference_root.mkdir(parents=True, exist_ok=True)

    qos = QoSProfile(
        depth=1,
        reliability=ReliabilityPolicy.BEST_EFFORT,
        durability=DurabilityPolicy.VOLATILE,
    )

    class CameraNode(Node):
        def __init__(self):
            super().__init__("tianyi_eval_layout_generator")
            self.camera_subscription = self.create_subscription(
                CompressedImage,
                args.topic,
                self.on_frame,
                qos,
            )

        @staticmethod
        def on_frame(message):
            core.update_frame(
                message.data,
                {
                    "secs": int(message.header.stamp.sec),
                    "nsecs": int(message.header.stamp.nanosec),
                },
            )

    rclpy.init()
    node = CameraNode()
    ros_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    ros_thread.start()
    print(f"Tianyi Evaluation Layout Generator：http://127.0.0.1:{args.port}/", flush=True)
    print(f"只读订阅：{args.topic}", flush=True)
    print(f"保存目录：{core.layout_root}", flush=True)
    print(f"参考图库：{core.reference_root}", flush=True)
    try:
        core.app.run(
            host=args.host,
            port=args.port,
            threaded=True,
            debug=False,
            use_reloader=False,
        )
    finally:
        node.destroy_node()
        rclpy.shutdown()
        ros_thread.join(timeout=2)


if __name__ == "__main__":
    main()
