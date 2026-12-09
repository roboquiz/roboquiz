#!/usr/bin/env python3
"""将实时 ROS 相机画面与 MCAP 可选参考帧叠加显示，并投影夹爪标记点。"""

import argparse
import base64
import binascii
import json
import os
import socket
import threading
import time
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import rosbag
import rospy
from flask import Flask, Response, abort, jsonify, render_template_string, request
from geometry_msgs.msg import PoseStamped
from mcap_ros1.reader import read_ros1_messages
from sensor_msgs.msg import CompressedImage, JointState

DEFAULT_MCAP_DIR = Path(os.environ.get("ROBOQUIZ_LAYOUT_DIR") or os.environ.get("ROBOEXAM_LAYOUT_DIR") or (Path.home() / "roboquiz-layouts")).expanduser()
DEFAULT_SAVE_DIR = DEFAULT_MCAP_DIR / "marked_images"
DEFAULT_BUNDLE = Path.home() / "Documents/camera_calibration/calibration_bundle_optimized.json"
CAMERAS = {
    "camera_f": "/camera_f/color/image_raw/compressed",
    "camera_l": "/camera_l/color/image_raw/compressed",
    "camera_r": "/camera_r/color/image_raw/compressed",
}
POSE_TOPICS = {
    "left": "/puppet/end_pose_left",
    "right": "/puppet/end_pose_right",
}
JOINT_TOPICS = {
    "left": "/puppet/joint_left",
    "right": "/puppet/joint_right",
}

app = Flask(__name__)
frames = {name: None for name in CAMERAS}
frame_times = {name: 0.0 for name in CAMERAS}
frame_seq = {name: 0 for name in CAMERAS}
frame_ready = threading.Condition()
live_state = {
    "left_pose": None,
    "right_pose": None,
    "left_joints": None,
    "right_joints": None,
}
live_lock = threading.Lock()
projector = None

PAGE = r"""
<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>布局对齐工具</title>
  <style>
    * { box-sizing: border-box; }
    body { margin: 0; background: #111; color: #eee; font: 15px system-ui,sans-serif; }
    main { width: min(1400px,96vw); margin: 20px auto; }
    header { display: flex; align-items: end; gap: 18px; flex-wrap: wrap; margin-bottom: 14px; }
    h1 { margin: 0 auto 0 0; font-size: 22px; }
    label { display: grid; gap: 5px; color: #aaa; }
    select,input { accent-color: #57a6ff; }
    select,input[type=text],button { min-width: 190px; padding: 7px; background: #222; color: #eee; border: 1px solid #444; border-radius: 6px; }
    button { min-width: auto; cursor: pointer; }
    .directory { display: flex; gap: 6px; }
    .directory input { width: 360px; }
    .check { display: flex; align-items: center; gap: 8px; min-height: 34px; }
    .tools { display: flex; align-items: end; gap: 14px; flex-wrap: wrap; margin-bottom: 14px; }
    .tools label { display: flex; align-items: center; gap: 7px; }
    .tools input[type=color] { width: 42px; height: 34px; padding: 2px; border: 1px solid #444; background: #222; }
    .tools input[type=text] { width: 430px; }
    #viewer { position: relative; width: 100%; aspect-ratio: 16/9; overflow: hidden; background: #000; border: 1px solid #333; border-radius: 8px; }
    #viewer img { position: absolute; width: 100%; height: 100%; object-fit: contain; }
    #reference { opacity: .40; }
    #drawing { position: absolute; width: 100%; height: 100%; cursor: crosshair; touch-action: none; }
    #empty { position: absolute; inset: 0; display: grid; place-items: center; color: #777; }
    footer { display: flex; justify-content: space-between; margin-top: 9px; color: #999; }
    .ok { color: #69d28f; } .bad { color: #ff8a8a; }
  </style>
</head>
<body>
<main>
  <header>
    <h1>布局对齐工具</h1>
    <label>MCAP 所在目录
      <span class="directory">
        <input id="directory" type="text" value="{{ root }}">
        <button id="scan" type="button">扫描</button>
      </span>
    </label>
    <label>参考 MCAP
      <select id="mcap">
        {% for item in files %}<option value="{{ item.path }}">{{ item.label }}</option>{% endfor %}
      </select>
    </label>
    <label>相机视角
      <select id="camera">
        <option value="camera_f">Side / Front（camera_f）</option>
        <option value="camera_l">Left wrist（camera_l）</option>
        <option value="camera_r">Right wrist（camera_r）</option>
      </select>
    </label>
    <label>参考帧透明度：<span id="alphaText">40%</span>
      <input id="alpha" type="range" min="0" max="100" value="40">
    </label>
    <label>参考帧：<span id="frameText">0 / 0</span>
      <input id="frame" type="range" min="0" max="0" value="0">
    </label>
    <label class="check"><input id="showMarks" type="checkbox" checked> 显示夹爪标记点</label>
  </header>
  <div class="tools">
    <label>画笔颜色 <input id="brushColor" type="color" value="#ff3030"></label>
    <label>粗细 <input id="brushSize" type="range" min="1" max="30" value="6"><span id="brushSizeText">6</span></label>
    <button id="clear" type="button">清空标记</button>
    <label>保存路径 <input id="savePath" type="text" value="{{ save_path }}"></label>
    <button id="save" type="button">保存图像</button>
  </div>
  <div id="viewer">
    <div id="empty">正在等待实时相机画面…</div>
    <img id="live" alt="实时相机">
    <img id="reference" alt="MCAP 参考帧">
    <canvas id="drawing" width="1280" height="720"></canvas>
  </div>
  <footer>
    <span>底图：实时画面　叠加：MCAP 可选帧　标记：夹爪角点</span>
    <span id="status">加载中…</span>
  </footer>
</main>
<script>
const directory=document.querySelector("#directory"), scan=document.querySelector("#scan");
const mcap=document.querySelector("#mcap"), camera=document.querySelector("#camera");
const live=document.querySelector("#live"), reference=document.querySelector("#reference");
const alpha=document.querySelector("#alpha"), alphaText=document.querySelector("#alphaText");
const frame=document.querySelector("#frame"), frameText=document.querySelector("#frameText");
const status=document.querySelector("#status"), empty=document.querySelector("#empty");
const drawing=document.querySelector("#drawing"), ctx=drawing.getContext("2d");
const brushColor=document.querySelector("#brushColor"), brushSize=document.querySelector("#brushSize");
const brushSizeText=document.querySelector("#brushSizeText"), clear=document.querySelector("#clear");
const savePath=document.querySelector("#savePath"), save=document.querySelector("#save");
const showMarks=document.querySelector("#showMarks");
let isDrawing=false;
function marksQuery(){return showMarks.checked?"1":"0";}
function setStatus(text,ok=true){status.textContent=text;status.className=ok?"ok":"bad";}
function loadReference(){
  if(!mcap.value)return setStatus("没有找到 MCAP",false);
  setStatus(`正在读取第 ${frame.value} 帧…`);
  reference.onload=()=>setStatus("参考帧已加载");
  reference.onerror=()=>setStatus("参考帧读取失败",false);
  reference.src=`/reference?file=${encodeURIComponent(mcap.value)}&camera=${camera.value}&frame=${frame.value}&marks=${marksQuery()}&t=${Date.now()}`;
}
async function loadFrameInfo(){
  if(!mcap.value){frame.max=0;frame.value=0;frameText.textContent="0 / 0";return;}
  try{
    const query=new URLSearchParams({file:mcap.value,camera:camera.value});
    const response=await fetch(`/api/frame-info?${query}`);
    const result=await response.json();
    if(!response.ok)throw new Error(result.error||"无法读取帧数");
    frame.max=Math.max(0,result.count-1);frame.value=0;
    frameText.textContent=`0 / ${frame.max}`;loadReference();
  }catch(error){setStatus(error.message,false);}
}
function loadLive(){
  empty.style.display="grid";
  live.onload=()=>empty.style.display="none";
  live.src=`/live/${camera.value}?marks=${marksQuery()}&t=${Date.now()}`;
}
async function scanDirectory(){
  setStatus("正在扫描目录…");
  try{
    const response=await fetch(`/api/mcaps?directory=${encodeURIComponent(directory.value)}`);
    const result=await response.json();
    if(!response.ok)throw new Error(result.error||"扫描失败");
    mcap.replaceChildren(...result.files.map(item=>{
      const option=document.createElement("option");
      option.value=item.path;option.textContent=item.label;return option;
    }));
    if(!result.files.length)return setStatus("该目录中没有 MCAP",false);
    setStatus(`找到 ${result.files.length} 个 MCAP`);loadFrameInfo();
  }catch(error){setStatus(error.message,false);}
}
function point(event){
  const rect=drawing.getBoundingClientRect();
  return [(event.clientX-rect.left)*drawing.width/rect.width,
          (event.clientY-rect.top)*drawing.height/rect.height];
}
drawing.onpointerdown=event=>{
  isDrawing=true;drawing.setPointerCapture(event.pointerId);
  const [x,y]=point(event);
  ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(x+.01,y+.01);
  ctx.strokeStyle=brushColor.value;ctx.lineWidth=Number(brushSize.value);
  ctx.lineCap="round";ctx.lineJoin="round";ctx.stroke();
};
drawing.onpointermove=event=>{
  if(!isDrawing)return;
  const [x,y]=point(event);ctx.lineTo(x,y);ctx.stroke();
};
drawing.onpointerup=drawing.onpointercancel=()=>{isDrawing=false;ctx.closePath();};
brushSize.oninput=()=>brushSizeText.textContent=brushSize.value;
clear.onclick=()=>ctx.clearRect(0,0,drawing.width,drawing.height);
save.onclick=async()=>{
  if(!live.naturalWidth)return setStatus("实时画面尚未就绪",false);
  try{
    const output=document.createElement("canvas");
    output.width=live.naturalWidth;output.height=live.naturalHeight;
    const outputCtx=output.getContext("2d");
    outputCtx.drawImage(live,0,0,output.width,output.height);
    if(reference.complete&&reference.naturalWidth){
      outputCtx.globalAlpha=Number(alpha.value)/100;
      outputCtx.drawImage(reference,0,0,output.width,output.height);
      outputCtx.globalAlpha=1;
    }
    outputCtx.drawImage(drawing,0,0,output.width,output.height);
    setStatus("正在保存…");
    const response=await fetch("/api/save",{
      method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({path:savePath.value,image:output.toDataURL("image/png")})
    });
    const result=await response.json();
    if(!response.ok)throw new Error(result.error||"保存失败");
    setStatus(`已保存：${result.path}`);
  }catch(error){setStatus(error.message,false);}
};
alpha.oninput=()=>{reference.style.opacity=alpha.value/100;alphaText.textContent=`${alpha.value}%`;};
frame.oninput=()=>{
  frameText.textContent=`${frame.value} / ${frame.max}`;
};
frame.onchange=loadReference;
scan.onclick=scanDirectory;
directory.onkeydown=event=>{if(event.key==="Enter")scanDirectory();};
mcap.onchange=loadFrameInfo;
camera.onchange=()=>{loadLive();loadFrameInfo();};
showMarks.onchange=()=>{loadLive();loadReference();};
loadLive();loadFrameInfo();
</script>
</body>
</html>
"""


def stamp_to_sec(stamp):
    return float(stamp.secs) + float(stamp.nsecs) * 1e-9


def quat_to_matrix(x, y, z, w):
    n = x * x + y * y + z * z + w * w
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    s = 2.0 / n
    xx, yy, zz = x * x * s, y * y * s, z * z * s
    xy, xz, yz = x * y * s, x * z * s, y * z * s
    wx, wy, wz = w * x * s, w * y * s, w * z * s
    return np.array(
        [
            [1.0 - (yy + zz), xy - wz, xz + wy],
            [xy + wz, 1.0 - (xx + zz), yz - wx],
            [xz - wy, yz + wx, 1.0 - (xx + yy)],
        ],
        dtype=np.float64,
    )


def pose_to_matrix(position, orientation):
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = quat_to_matrix(
        orientation.x, orientation.y, orientation.z, orientation.w
    )
    matrix[:3, 3] = [position.x, position.y, position.z]
    return matrix


def gripper_corners(T_base_to_end, gripper_width, arm_side):
    z_offset = 0.14 if arm_side == "left" else 0.135
    half = abs(gripper_width) / 2.0 + 0.001
    offsets = {
        "left_corner": np.array([0.001, half, z_offset, 1.0]),
        "right_corner": np.array([0.001, -half, z_offset, 1.0]),
    }
    return {name: (T_base_to_end @ point)[:3] for name, point in offsets.items()}


def nearest_index(times, target):
    if not times:
        return None
    array = np.asarray(times, dtype=np.float64)
    index = int(np.searchsorted(array, target))
    if index <= 0:
        return 0
    if index >= len(array):
        return len(array) - 1
    return index if abs(array[index] - target) < abs(array[index - 1] - target) else index - 1


class GripperProjector:
    def __init__(self, bundle_path):
        bundle = json.loads(Path(bundle_path).read_text(encoding="utf-8"))
        intrinsics = bundle.get("intrinsics") or {}
        extrinsics = bundle.get("extrinsics") or {}

        def camera_intr(name):
            for key, value in intrinsics.items():
                if name in key.lower():
                    return np.array(value["matrix"], dtype=np.float64), np.array(
                        value["dist_coeffs"], dtype=np.float64
                    )
            raise KeyError(f"bundle 中没有 {name} 内参")

        def camera_extr(tokens):
            for key, value in extrinsics.items():
                lower = key.lower()
                if all(token in lower for token in tokens):
                    matrix = value["matrix"] if isinstance(value, dict) else value
                    return np.array(matrix, dtype=np.float64)
            raise KeyError(f"bundle 中没有 {'/'.join(tokens)} 外参")

        self.intr = {
            "camera_f": camera_intr("front"),
            "camera_l": camera_intr("left"),
            "camera_r": camera_intr("right"),
        }
        self.T_front_left = camera_extr(["front", "left"])
        self.T_front_right = camera_extr(["front", "right"])
        self.T_hand_left = camera_extr(["hand", "left"])
        self.T_hand_right = camera_extr(["hand", "right"])

    def project_points(self, points_3d, T_camera_to_arm, camera):
        if points_3d.size == 0:
            return np.empty((0, 2), dtype=np.float64)
        T_arm_to_camera = np.linalg.inv(T_camera_to_arm)
        ones = np.ones((len(points_3d), 1), dtype=np.float64)
        camera_points = (T_arm_to_camera @ np.hstack([points_3d, ones]).T).T[:, :3]
        k, dist = self.intr[camera]
        projected, _ = cv2.projectPoints(
            camera_points.astype(np.float32),
            np.zeros(3, dtype=np.float32),
            np.zeros(3, dtype=np.float32),
            k.astype(np.float32),
            dist.astype(np.float32),
        )
        return projected.reshape(-1, 2)

    def draw(self, jpeg_bytes, camera, left_pose, right_pose, left_joints, right_joints):
        image = cv2.imdecode(np.frombuffer(jpeg_bytes, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            return jpeg_bytes
        left_width = abs(left_joints[-1]) if left_joints else 0.08
        right_width = abs(right_joints[-1]) if right_joints else 0.08
        if camera == "camera_f":
            items = []
            if left_pose is not None:
                items.append(("left", left_pose, left_width, self.T_front_left, (0, 255, 0), "L"))
            if right_pose is not None:
                items.append(("right", right_pose, right_width, self.T_front_right, (255, 0, 0), "R"))
        elif camera == "camera_l" and left_pose is not None:
            items = [("left", left_pose, left_width, self.T_hand_left, (0, 255, 0), "L")]
        elif camera == "camera_r" and right_pose is not None:
            items = [("right", right_pose, right_width, self.T_hand_right, (255, 0, 0), "R")]
        else:
            items = []
        for side, pose, width, extr, color, prefix in items:
            corners = gripper_corners(pose, width, side)
            points = np.array([corners["left_corner"], corners["right_corner"]], dtype=np.float64)
            pixels = self.project_points(points, extr, camera)
            if len(pixels) != 2:
                continue
            left_px = tuple(int(v) for v in pixels[0])
            right_px = tuple(int(v) for v in pixels[1])
            cv2.circle(image, left_px, 8, color, -1)
            cv2.circle(image, right_px, 8, color, -1)
            cv2.line(image, left_px, right_px, color, 2)
            cv2.putText(image, prefix + "L", (left_px[0] + 10, left_px[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.putText(image, prefix + "R", (right_px[0] + 10, right_px[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        ok, encoded = cv2.imencode(".jpg", image)
        return encoded.tobytes() if ok else jpeg_bytes


def decode_user_path(path_string):
    text = str(path_string or "")
    try:
        fixed = text.encode("latin-1").decode("utf-8")
        if Path(fixed).exists() and not Path(text).exists():
            return fixed
    except (UnicodeError, UnicodeDecodeError):
        pass
    return text


def discover_mcaps(directory=DEFAULT_MCAP_DIR):
    directory = Path(decode_user_path(directory)).expanduser().resolve()
    if not directory.is_dir():
        if directory == DEFAULT_MCAP_DIR.resolve():
            return []
        raise FileNotFoundError(f"目录不存在：{directory}")
    chosen = {}
    for path in sorted(directory.rglob("*")):
        if path.suffix.lower() not in {".mcap", ".bag"} or not path.is_file():
            continue
        key = str(path.with_suffix(""))
        existing = chosen.get(key)
        if existing is None or path.suffix.lower() == ".bag":
            chosen[key] = path
    return [
        {"path": str(path), "label": str(path.relative_to(directory))}
        for path in chosen.values()
    ]


def safe_recording(path_string):
    path = Path(decode_user_path(path_string)).expanduser()
    if path.suffix.lower() == ".mcap":
        bag = path.with_suffix(".bag")
        if bag.is_file():
            path = bag
    path = path.resolve()
    if path.suffix.lower() not in {".mcap", ".bag"} or not path.is_file():
        abort(404, "参考数据不存在")
    return path


def is_bag(path_string):
    return Path(path_string).suffix.lower() == ".bag"


@lru_cache(maxsize=64)
def recording_frame_count(path_string, topic):
    if is_bag(path_string):
        bag = rosbag.Bag(path_string, "r")
        try:
            info = bag.get_type_and_topic_info().topics.get(topic)
            return int(info.message_count) if info else 0
        finally:
            bag.close()
    try:
        return sum(1 for _message in read_ros1_messages(path_string, topics=[topic]))
    except Exception as exc:
        raise ValueError(f"MCAP 无法读取（{exc}），请使用同目录 .bag") from exc


@lru_cache(maxsize=128)
def recording_frame(path_string, topic, index):
    if index < 0:
        raise IndexError("帧编号不能小于 0")
    if is_bag(path_string):
        bag = rosbag.Bag(path_string, "r")
        try:
            for topic_name, message, _stamp in bag.read_messages(topics=[topic]):
                if index == 0:
                    data = bytes(message.data)
                    if not data:
                        raise ValueError(f"{topic} 的图像帧为空")
                    return data, stamp_to_sec(message.header.stamp)
                index -= 1
        finally:
            bag.close()
        raise IndexError(f"帧编号超出 {topic} 的范围")
    try:
        for message in read_ros1_messages(path_string, topics=[topic]):
            if index == 0:
                data = bytes(message.ros_msg.data)
                if not data:
                    raise ValueError(f"{topic} 的图像帧为空")
                return data, stamp_to_sec(message.ros_msg.header.stamp)
            index -= 1
    except Exception as exc:
        raise ValueError(f"MCAP 无法读取（{exc}），请使用同目录 .bag") from exc
    raise IndexError(f"帧编号超出 {topic} 的范围")


@lru_cache(maxsize=8)
def recording_puppet_bundle(path_string):
    topics = {
        POSE_TOPICS["left"]: "pose",
        POSE_TOPICS["right"]: "pose",
        JOINT_TOPICS["left"]: "joint",
        JOINT_TOPICS["right"]: "joint",
    }
    bundle = {topic: {"times": [], "values": []} for topic in topics}

    def add(topic, ros_msg):
        bundle[topic]["times"].append(stamp_to_sec(ros_msg.header.stamp))
        if topics[topic] == "pose":
            bundle[topic]["values"].append(
                pose_to_matrix(ros_msg.pose.position, ros_msg.pose.orientation)
            )
        else:
            bundle[topic]["values"].append(list(ros_msg.position))

    if is_bag(path_string):
        bag = rosbag.Bag(path_string, "r")
        try:
            for topic, ros_msg, _stamp in bag.read_messages(topics=list(topics)):
                add(topic, ros_msg)
        finally:
            bag.close()
        return bundle
    try:
        for message in read_ros1_messages(path_string, topics=list(topics)):
            add(message.channel.topic, message.ros_msg)
    except Exception as exc:
        raise ValueError(f"MCAP 无法读取（{exc}），请使用同目录 .bag") from exc
    return bundle


def lookup_series(path_string, topic, kind, stamp):
    series = recording_puppet_bundle(path_string)[topic]
    index = nearest_index(series["times"], stamp)
    if index is None:
        return None
    return series["values"][index]


def apply_marks(jpeg_bytes, camera, left_pose, right_pose, left_joints, right_joints):
    if projector is None:
        return jpeg_bytes
    return projector.draw(jpeg_bytes, camera, left_pose, right_pose, left_joints, right_joints)


def marks_enabled():
    return request.args.get("marks", "1") != "0"


def on_frame(camera, message):
    with frame_ready:
        frames[camera] = bytes(message.data)
        frame_times[camera] = time.monotonic()
        frame_seq[camera] += 1
        frame_ready.notify_all()


def on_pose(side, message):
    with live_lock:
        live_state[f"{side}_pose"] = pose_to_matrix(message.pose.position, message.pose.orientation)


def on_joint(side, message):
    with live_lock:
        live_state[f"{side}_joints"] = list(message.position)


def mjpeg(camera, with_marks):
    last_seq = -1
    while not rospy.is_shutdown():
        with frame_ready:
            frame_ready.wait_for(lambda: frame_seq[camera] != last_seq, timeout=1.0)
            if frame_seq[camera] == last_seq or frames[camera] is None:
                continue
            data, last_seq = frames[camera], frame_seq[camera]
        if with_marks:
            with live_lock:
                left_pose = live_state["left_pose"]
                right_pose = live_state["right_pose"]
                left_joints = live_state["left_joints"]
                right_joints = live_state["right_joints"]
            data = apply_marks(data, camera, left_pose, right_pose, left_joints, right_joints)
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + data + b"\r\n"


@app.get("/")
def index():
    save_path = DEFAULT_SAVE_DIR / f"alignment_{datetime.now():%Y%m%d_%H%M%S}.png"
    return render_template_string(
        PAGE,
        files=discover_mcaps(DEFAULT_MCAP_DIR),
        root=str(DEFAULT_MCAP_DIR),
        save_path=save_path,
    )


@app.get("/api/mcaps")
def list_mcaps():
    try:
        return jsonify({"files": discover_mcaps(request.args.get("directory", ""))})
    except (FileNotFoundError, OSError) as exc:
        return jsonify({"error": str(exc)}), 400


@app.get("/api/frame-info")
def frame_info():
    camera = request.args.get("camera", "camera_f")
    if camera not in CAMERAS:
        return jsonify({"error": "未知相机"}), 400
    try:
        path = safe_recording(request.args.get("file", ""))
        return jsonify({"count": recording_frame_count(str(path), CAMERAS[camera])})
    except (OSError, ValueError, LookupError) as exc:
        return jsonify({"error": str(exc)}), 422


@app.post("/api/save")
def save_image():
    payload = request.get_json(silent=True) or {}
    path = Path(str(payload.get("path", ""))).expanduser().resolve()
    image = str(payload.get("image", ""))
    if path.suffix.lower() != ".png":
        return jsonify({"error": "保存路径必须以 .png 结尾"}), 400
    if not image.startswith("data:image/png;base64,"):
        return jsonify({"error": "无效的 PNG 图像数据"}), 400
    try:
        data = base64.b64decode(image.split(",", 1)[1], validate=True)
        if not data or len(data) > 30 * 1024 * 1024:
            raise ValueError("图像为空或超过 30 MB")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    except (binascii.Error, OSError, ValueError) as exc:
        return jsonify({"error": f"保存失败：{exc}"}), 400
    return jsonify({"path": str(path)})


@app.get("/reference")
def reference_frame():
    camera = request.args.get("camera", "camera_f")
    if camera not in CAMERAS:
        abort(400, "未知相机")
    try:
        index = int(request.args.get("frame", "0"))
        path = str(safe_recording(request.args.get("file", "")))
        data, stamp = recording_frame(path, CAMERAS[camera], index)
        if marks_enabled():
            data = apply_marks(
                data,
                camera,
                lookup_series(path, POSE_TOPICS["left"], "pose", stamp),
                lookup_series(path, POSE_TOPICS["right"], "pose", stamp),
                lookup_series(path, JOINT_TOPICS["left"], "joint", stamp),
                lookup_series(path, JOINT_TOPICS["right"], "joint", stamp),
            )
    except (IndexError, LookupError, OSError, ValueError) as exc:
        abort(422, str(exc))
    return Response(data, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/live/<camera>")
def live_stream(camera):
    if camera not in CAMERAS:
        abort(404)
    return Response(
        mjpeg(camera, marks_enabled()),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/health")
def health():
    now = time.monotonic()
    with live_lock:
        poses_ready = live_state["left_pose"] is not None and live_state["right_pose"] is not None
    return jsonify(
        {
            "mcaps": len(discover_mcaps()),
            "marks": projector is not None,
            "poses_ready": poses_ready,
            "cameras": {
                name: {"active": bool(frame_times[name] and now - frame_times[name] < 2)}
                for name in CAMERAS
            },
        }
    )


def main():
    global projector
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5050)
    parser.add_argument("--bundle", default=str(DEFAULT_BUNDLE))
    args = parser.parse_args()
    DEFAULT_MCAP_DIR.mkdir(parents=True, exist_ok=True)
    bundle = Path(args.bundle).expanduser()
    if bundle.is_file():
        projector = GripperProjector(bundle)
        print(f"已加载夹爪标定：{bundle}", flush=True)
    else:
        print(f"未找到标定文件，标记点关闭：{bundle}", flush=True)
    rospy.init_node("mcap_layout_overlay", anonymous=True, disable_signals=True)
    for name, topic in CAMERAS.items():
        rospy.Subscriber(
            topic,
            CompressedImage,
            lambda message, camera=name: on_frame(camera, message),
            queue_size=1,
            buff_size=2**24,
        )
    rospy.Subscriber(POSE_TOPICS["left"], PoseStamped, lambda msg: on_pose("left", msg), queue_size=1)
    rospy.Subscriber(POSE_TOPICS["right"], PoseStamped, lambda msg: on_pose("right", msg), queue_size=1)
    rospy.Subscriber(JOINT_TOPICS["left"], JointState, lambda msg: on_joint("left", msg), queue_size=1)
    rospy.Subscriber(JOINT_TOPICS["right"], JointState, lambda msg: on_joint("right", msg), queue_size=1)
    print(f"布局对齐工具已启动：http://127.0.0.1:{args.port}/", flush=True)
    try:
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        probe.connect(("10.255.255.255", 1))
        lan_ip = probe.getsockname()[0]
        probe.close()
        if lan_ip and not lan_ip.startswith("127."):
            print(f"局域网访问：http://{lan_ip}:{args.port}/", flush=True)
    except OSError:
        pass
    app.run(host=args.host, port=args.port, threaded=True, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
