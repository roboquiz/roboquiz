#!/usr/bin/env python3
"""Generate browser videos and ROS-topic-style gripper projections from one MCAP."""

from __future__ import annotations

import argparse
import bisect
import json
import shutil
import subprocess
import sys
import warnings
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import cv2
import numpy as np
from mcap.reader import make_reader
from mcap_ros1.decoder import DecoderFactory
from scipy.spatial.transform import Rotation


DEFAULT_DATASET = Path(
    "/home/agilex/CollectionData/20261010/"
    "agilex_cobotmagic2_dualArm-gripper-3cameras_35_T2_ID2/1010_112645"
)
CAMERA_TOPICS = {
    "front": "/camera_f/color/image_raw/compressed",
    "left": "/camera_l/color/image_raw/compressed",
    "right": "/camera_r/color/image_raw/compressed",
}
POSE_TOPICS = {"left": "/puppet/end_pose_left", "right": "/puppet/end_pose_right"}
JOINT_TOPICS = {"left": "/puppet/joint_left", "right": "/puppet/joint_right"}

# Exact OpenCV BGR colors and geometry from realtime_projection_node.py.
GRIPPER_COLORS = {"left": (0, 255, 0), "right": (255, 0, 0)}
CORNER_LABELS = {"left": ("LL", "LR"), "right": ("RL", "RR")}
GRIPPER_Z = {"left": 0.14, "right": 0.135}
AXIS_COLORS = ((0, 0, 255), (0, 255, 0), (255, 0, 0))


@dataclass(frozen=True)
class ImageSample:
    timestamp_ns: int
    data: bytes


@dataclass(frozen=True)
class PoseSample:
    timestamp_ns: int
    position: np.ndarray
    quaternion: np.ndarray


@dataclass(frozen=True)
class JointSample:
    timestamp_ns: int
    positions: tuple[float, ...]


def timestamp_ns(decoded: Any, fallback: int) -> int:
    stamp = getattr(getattr(decoded, "header", None), "stamp", None)
    return int(stamp.to_nsec()) if stamp is not None and not stamp.is_zero() else fallback


def nearest_index(times: Sequence[int], target: int) -> int:
    index = bisect.bisect_left(times, target)
    if index <= 0:
        return 0
    if index >= len(times):
        return len(times) - 1
    return index if times[index] - target < target - times[index - 1] else index - 1


def estimate_fps(samples: Sequence[ImageSample]) -> float:
    deltas = np.diff(np.asarray([sample.timestamp_ns for sample in samples], dtype=np.int64))
    deltas = deltas[deltas > 0]
    raw = 1e9 / float(np.median(deltas)) if len(deltas) else 30.0
    for standard in (15.0, 24.0, 25.0, 29.97, 30.0, 50.0, 59.94, 60.0):
        if abs(raw - standard) < 0.35:
            return standard
    return round(raw, 3)


def decode_jpeg(data: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("无法解码 MCAP JPEG")
    return image


def load_recording(bag: Path):
    images = {name: [] for name in CAMERA_TOPICS}
    poses = {side: [] for side in POSE_TOPICS}
    joints = {side: [] for side in JOINT_TOPICS}
    camera_by_topic = {topic: name for name, topic in CAMERA_TOPICS.items()}
    pose_by_topic = {topic: side for side, topic in POSE_TOPICS.items()}
    joint_by_topic = {topic: side for side, topic in JOINT_TOPICS.items()}
    wanted = list(camera_by_topic) + list(pose_by_topic) + list(joint_by_topic)

    print(f"[1/6] 解码 MCAP: {bag}")
    with bag.open("rb") as stream:
        reader = make_reader(stream, decoder_factories=[DecoderFactory()])
        for _, channel, record, decoded in reader.iter_decoded_messages(topics=wanted):
            stamp = timestamp_ns(decoded, record.log_time)
            if channel.topic in camera_by_topic:
                images[camera_by_topic[channel.topic]].append(ImageSample(stamp, bytes(decoded.data)))
            elif channel.topic in pose_by_topic:
                side = pose_by_topic[channel.topic]
                p, q = decoded.pose.position, decoded.pose.orientation
                poses[side].append(
                    PoseSample(
                        stamp,
                        np.asarray([p.x, p.y, p.z], dtype=np.float64),
                        np.asarray([q.x, q.y, q.z, q.w], dtype=np.float64),
                    )
                )
            elif channel.topic in joint_by_topic:
                side = joint_by_topic[channel.topic]
                joints[side].append(
                    JointSample(stamp, tuple(float(value) for value in decoded.position))
                )

    missing = [name for name, values in images.items() if not values]
    missing += [f"{side} EE" for side, values in poses.items() if not values]
    missing += [f"{side} joint" for side, values in joints.items() if not values]
    if missing:
        raise RuntimeError("缺少通道: " + ", ".join(missing))

    with bag.open("rb") as stream:
        summary = make_reader(stream).get_summary()
    if summary is None or summary.statistics is None:
        raise RuntimeError("MCAP 没有 Summary")
    topics = []
    for channel_id, channel in sorted(summary.channels.items(), key=lambda item: item[1].topic):
        schema = summary.schemas.get(channel.schema_id)
        topics.append(
            {
                "topic": channel.topic,
                "count": int(summary.statistics.channel_message_counts.get(channel_id, 0)),
                "schema": schema.name if schema else "",
                "encoding": channel.message_encoding,
            }
        )
    metadata = {
        "messageCount": int(summary.statistics.message_count),
        "topicCount": int(summary.statistics.channel_count),
        "startNs": int(summary.statistics.message_start_time),
        "endNs": int(summary.statistics.message_end_time),
        "topics": topics,
    }
    print(
        "      "
        + ", ".join(f"{name}={len(values)}" for name, values in images.items())
        + f"; EE left={len(poses['left'])}, right={len(poses['right'])}"
    )
    return images, poses, joints, metadata


def pose_matrix(sample: PoseSample) -> np.ndarray:
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = Rotation.from_quat(sample.quaternion).as_matrix()
    transform[:3, 3] = sample.position
    return transform


def project_base_points(
    points_base: np.ndarray,
    camera_to_arm: np.ndarray,
    intrinsic: np.ndarray,
    distortion: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    homogeneous = np.column_stack([points_base, np.ones(len(points_base))])
    camera_points = (np.linalg.inv(camera_to_arm) @ homogeneous.T).T[:, :3]
    pixels, _ = cv2.projectPoints(
        camera_points,
        np.zeros(3),
        np.zeros(3),
        intrinsic,
        distortion,
    )
    return pixels.reshape(-1, 2), camera_points[:, 2]


def axes_in_base(transform: np.ndarray, length: float) -> np.ndarray:
    origin = transform[:3, 3]
    return np.asarray(
        [
            origin,
            origin + transform[:3, 0] * length,
            origin + transform[:3, 1] * length,
            origin + transform[:3, 2] * length,
        ]
    )


def corners_in_base(transform: np.ndarray, width: float, side: str) -> np.ndarray:
    half = abs(width) / 2.0
    local = np.asarray(
        [
            [0.001, half + 0.001, GRIPPER_Z[side], 1.0],
            [0.001, -half - 0.001, GRIPPER_Z[side], 1.0],
        ]
    )
    return (transform @ local.T).T[:, :3]


def compute_telemetry(front_frames, poses, joints, calibration, axis_length):
    pose_times = {side: [value.timestamp_ns for value in values] for side, values in poses.items()}
    joint_times = {
        side: [value.timestamp_ns for value in values] for side, values in joints.items()
    }
    intrinsic = np.asarray(calibration["intrinsics"]["camera_front"]["matrix"], np.float64)
    distortion = np.asarray(
        calibration["intrinsics"]["camera_front"]["dist_coeffs"], np.float64
    )
    extrinsics = {
        side: np.asarray(
            calibration["extrinsics"][f"camera_front_to_arm_{side}"]["matrix"], np.float64
        )
        for side in ("left", "right")
    }
    start = front_frames[0].timestamp_ns
    rows = []
    for frame in front_frames:
        row = {"t": round((frame.timestamp_ns - start) / 1e9, 6)}
        for side in ("left", "right"):
            pose = poses[side][nearest_index(pose_times[side], frame.timestamp_ns)]
            joint = joints[side][nearest_index(joint_times[side], frame.timestamp_ns)]
            width = abs(joint.positions[-1]) if joint.positions else 0.08
            transform = pose_matrix(pose)
            axes, axis_depths = project_base_points(
                axes_in_base(transform, axis_length),
                extrinsics[side],
                intrinsic,
                distortion,
            )
            corners, corner_depths = project_base_points(
                corners_in_base(transform, width, side),
                extrinsics[side],
                intrinsic,
                distortion,
            )
            row[side] = {
                "p": [round(float(value), 6) for value in pose.position],
                "q": [round(float(value), 7) for value in pose.quaternion],
                "uv": [round(float(value), 2) for value in axes[0]],
                "cornersUv": [
                    [round(float(value), 2) for value in corner] for corner in corners
                ],
                "z": round(float(axis_depths[0]), 5),
                "gripper": round(float(width), 6),
                "poseSyncMs": round(abs(pose.timestamp_ns - frame.timestamp_ns) / 1e6, 3),
                "jointSyncMs": round(abs(joint.timestamp_ns - frame.timestamp_ns) / 1e6, 3),
                "_axes": axes,
                "_axisDepths": axis_depths,
                "_corners": corners,
                "_cornerDepths": corner_depths,
            }
        rows.append(row)
    return rows


def finite(point: np.ndarray) -> bool:
    return bool(np.all(np.isfinite(point)) and np.max(np.abs(point)) < 100_000)


def draw_projection(image: np.ndarray, row: dict[str, Any]) -> np.ndarray:
    output = image.copy()
    for side in ("left", "right"):
        values = row[side]
        corners, depths = values["_corners"], values["_cornerDepths"]
        if all(depths[index] > 0 and finite(corners[index]) for index in range(2)):
            points = [tuple(map(int, corner)) for corner in corners]
            color = GRIPPER_COLORS[side]
            for point, label in zip(points, CORNER_LABELS[side]):
                cv2.circle(output, point, 8, color, -1)
                cv2.putText(
                    output,
                    label,
                    (point[0] + 10, point[1]),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                )
            cv2.line(output, points[0], points[1], color, 2)

    for side in ("left", "right"):
        axes, depths = row[side]["_axes"], row[side]["_axisDepths"]
        if depths[0] <= 0 or not finite(axes[0]):
            continue
        origin = tuple(map(int, axes[0]))
        for index, (color, label) in enumerate(zip(AXIS_COLORS, ("X", "Y", "Z")), 1):
            if depths[index] > 0 and finite(axes[index]):
                endpoint = tuple(map(int, axes[index]))
                cv2.arrowedLine(output, origin, endpoint, color, 2, tipLength=0.3)
                cv2.putText(
                    output, label, endpoint, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2
                )

    cv2.putText(
        output,
        "Recomputed Gripper Projection",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        output,
        "Green: Left Arm, Blue: Right Arm",
        (10, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
    )
    for side, y in (("left", 90), ("right", 110)):
        corners, labels = row[side]["_corners"], CORNER_LABELS[side]
        text = (
            f"{side.title()}: {labels[0]}[{corners[0][0]:.1f}, {corners[0][1]:.1f}] "
            f"{labels[1]}[{corners[1][0]:.1f}, {corners[1][1]:.1f}]"
        )
        cv2.putText(
            output,
            text,
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            GRIPPER_COLORS[side],
            1,
        )
    overlay_x, overlay_y = max(10, output.shape[1] - 460), 25
    for side, prefix in (("left", "L"), ("right", "R")):
        position = row[side]["p"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            euler = Rotation.from_quat(row[side]["q"]).as_euler("xyz")
        color = GRIPPER_COLORS[side]
        for text in (
            f"{prefix} xyz: [{position[0]:.3f},{position[1]:.3f},{position[2]:.3f}]",
            f"{prefix} rpy: [{euler[0]:.3f},{euler[1]:.3f},{euler[2]:.3f}]",
        ):
            cv2.putText(
                output,
                text,
                (overlay_x, overlay_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
            )
            overlay_y += 22
    return output


def ffmpeg_output(path: Path, crf: int, preset: str) -> list[str]:
    return [
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        preset,
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]


def pipe_ffmpeg(command: list[str], chunks: Iterable[bytes], label: str) -> None:
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    assert process.stdin is not None
    try:
        for chunk in chunks:
            process.stdin.write(chunk)
    except BrokenPipeError as error:
        raise RuntimeError(f"ffmpeg 生成 {label} 时提前退出") from error
    finally:
        process.stdin.close()
    if process.wait():
        raise RuntimeError(f"ffmpeg 生成 {label} 失败")


def encode_original(samples, fps, output, crf, preset):
    command = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-r",
        f"{fps:.6f}",
        "-f",
        "image2pipe",
        "-vcodec",
        "mjpeg",
        "-i",
        "pipe:0",
    ] + ffmpeg_output(output, crf, preset)
    pipe_ffmpeg(command, (sample.data for sample in samples), output.name)


def encode_projection(samples, rows, fps, output, crf, preset):
    first = decode_jpeg(samples[0].data)
    height, width = first.shape[:2]
    command = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-r",
        f"{fps:.6f}",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-i",
        "pipe:0",
    ] + ffmpeg_output(output, crf, preset)
    poster = None

    def frames():
        nonlocal poster
        for index, sample in enumerate(samples):
            image = draw_projection(decode_jpeg(sample.data), rows[index])
            if poster is None:
                poster = image.copy()
            if index and index % 200 == 0:
                print(f"      投影视频 {index}/{len(samples)} 帧")
            yield image.tobytes()

    pipe_ffmpeg(command, frames(), output.name)
    return poster


def clean_rows(rows):
    return [
        {
            "t": row["t"],
            **{
                side: {key: value for key, value in row[side].items() if not key.startswith("_")}
                for side in ("left", "right")
            },
        }
        for row in rows
    ]


def save_json(path: Path, value: Any):
    path.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")), "utf-8")


def camera_manifest(name, samples, front_start, size):
    fps = estimate_fps(samples)
    times = np.asarray([sample.timestamp_ns for sample in samples], dtype=np.int64)
    gaps = np.diff(times) / 1e6
    return {
        "name": name,
        "topic": CAMERA_TOPICS[name],
        "frames": len(samples),
        "fps": fps,
        "durationSeconds": round(len(samples) / fps, 6),
        "startOffsetSeconds": round((samples[0].timestamp_ns - front_start) / 1e9, 6),
        "width": size[0],
        "height": size[1],
        "medianFrameGapMs": round(float(np.median(gaps)), 3),
        "maxFrameGapMs": round(float(np.max(gaps)), 3),
        "video": f"data/{name}_raw.mp4",
        "poster": f"data/{name}_poster.jpg",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--bag", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "cache/manual")
    parser.add_argument("--axis-length", type=float, default=0.04)
    parser.add_argument("--crf", type=int, default=20)
    parser.add_argument("--preset", default="fast")
    args = parser.parse_args()

    dataset = args.dataset.resolve()
    if args.bag:
        bag = args.bag.resolve()
    else:
        bags = sorted(dataset.glob("*.mcap"))
        if len(bags) != 1:
            raise SystemExit(f"数据目录需有一个 MCAP，实际 {len(bags)} 个")
        bag = bags[0]
    calibration_path = (
        args.calibration.resolve()
        if args.calibration
        else dataset / "calibration_bundle_optimized.json"
    )
    if not calibration_path.is_file():
        fallback = dataset / "calibration_bundle.json"
        calibration_path = fallback if fallback.is_file() else calibration_path
    if not bag.is_file() or not calibration_path.is_file():
        raise SystemExit("MCAP 或标定文件不存在")
    if shutil.which("ffmpeg") is None:
        raise SystemExit("未安装 ffmpeg")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    calibration = json.loads(calibration_path.read_text("utf-8"))
    images, poses, joints, summary = load_recording(bag)
    print("[2/6] 计算法兰轴和四个夹爪端点")
    rows = compute_telemetry(images["front"], poses, joints, calibration, args.axis_length)
    fps = {name: estimate_fps(values) for name, values in images.items()}
    sizes = {}
    for name, values in images.items():
        first = decode_jpeg(values[0].data)
        sizes[name] = (first.shape[1], first.shape[0])
        cv2.imwrite(str(output / f"{name}_poster.jpg"), first)

    print("[3/6] 转码三路原始实时画面")
    for name in ("front", "left", "right"):
        print(f"      {name}: {len(images[name])} 帧 @ {fps[name]:.3f} FPS")
        encode_original(images[name], fps[name], output / f"{name}_raw.mp4", args.crf, args.preset)

    print("[4/6] 生成 ROS Topic 同款四端点投影视频")
    poster = encode_projection(
        images["front"],
        rows,
        fps["front"],
        output / "front_projection.mp4",
        args.crf,
        args.preset,
    )
    cv2.imwrite(str(output / "projection_poster.jpg"), poster)

    print("[5/6] 写入清单与遥测")
    cleaned = clean_rows(rows)
    save_json(output / "telemetry.json", {"frames": cleaned})
    front_start = images["front"][0].timestamp_ns
    cameras = {
        name: camera_manifest(name, values, front_start, sizes[name])
        for name, values in images.items()
    }
    cameras["projection"] = {
        "video": "data/front_projection.mp4",
        "poster": "data/projection_poster.jpg",
        "sourceCamera": "front",
        "axisLengthMeters": args.axis_length,
        "styleSource": "/projection/image_raw/compressed",
        "gripperCorners": {
            "left": {"labels": ["LL", "LR"], "colorBgr": [0, 255, 0], "zOffsetMeters": 0.14},
            "right": {"labels": ["RL", "RR"], "colorBgr": [255, 0, 0], "zOffsetMeters": 0.135},
        },
    }
    sync_values = [row[side]["poseSyncMs"] for row in cleaned for side in ("left", "right")]
    recorded = datetime.fromtimestamp(
        summary["startNs"] / 1e9, tz=timezone(timedelta(hours=8), name="Asia/Shanghai")
    )
    manifest = {
        "generatorVersion": 2,
        "title": "CobotMagic EE 投影校验台",
        "dataset": {
            "directory": str(dataset),
            "bag": bag.name,
            "bagBytes": bag.stat().st_size,
            "calibration": calibration_path.name,
            "recordedAt": recorded.isoformat(),
            "durationSeconds": round((summary["endNs"] - summary["startNs"]) / 1e9, 6),
            "messageCount": summary["messageCount"],
            "topicCount": summary["topicCount"],
        },
        "finding": {
            "savedProjectionVideo": False,
            "canRecompute": True,
            "summary": "包内没有已渲染投影；现由三路原始图像、双臂位姿、夹爪关节和标定离线重算。",
            "handCameraNote": "左右手眼相机与各自末端刚性连接；动态法兰与四端点投影显示在固定前视相机上。",
        },
        "method": {
            "formula": "T_camera_point = inverse(T_arm_camera) × T_arm_ee × p_ee",
            "poseAssociation": "按图像 Header 时间戳匹配最近的 PoseStamped/JointState",
            "meanPoseSyncMs": round(float(np.mean(sync_values)), 3),
            "maxPoseSyncMs": round(float(np.max(sync_values)), 3),
            "distortion": calibration["intrinsics"]["camera_front"]["dist_coeffs"],
        },
        "cameras": cameras,
        "topics": summary["topics"],
    }
    save_json(output / "manifest.json", manifest)
    print("[6/6] 完成")
    total = sum(path.stat().st_size for path in output.iterdir() if path.is_file())
    print(f"      输出: {output}")
    print(f"      资源大小: {total / 1024 / 1024:.1f} MiB")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n已取消", file=sys.stderr)
        raise SystemExit(130)
