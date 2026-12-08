#!/usr/bin/env python3
"""叠加天轶 2.5 ROS2 实时画面、HDF5 参考帧和动态夹爪投影。"""

import argparse
import base64
import binascii
import json
import struct
import threading
import time
import xml.etree.ElementTree as ET
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np
import rclpy
from flask import Flask, Response, abort, jsonify, render_template_string, request
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, CompressedImage

def _toml_value(text, key, default=None):
    for line in text.splitlines():
        stripped = line.split("#", 1)[0].strip()
        if "=" not in stripped:
            continue
        name, value = stripped.split("=", 1)
        if name.strip() == key:
            return value.strip().strip("\"'")
    return default


def collect_hdf5_dir():
    config = Path.home() / "Documents" / "configuration.toml"
    save = None
    task = "test01"
    if config.is_file():
        text = config.read_text(encoding="utf-8")
        save = _toml_value(text, "save_path")
        task = _toml_value(text, "task_name", task) or task
    candidates = []
    if save:
        candidates.append(Path(save).expanduser() / task)
    candidates.extend(
        [
            Path.home() / "mnt" / "data" / task,
            Path.home() / "Data" / "sim_data" / task,
        ]
    )
    for path in candidates:
        if path.is_dir():
            return path
    return candidates[0]


DEFAULT_HDF5_DIR = collect_hdf5_dir()
DEFAULT_SAVE_DIR = DEFAULT_HDF5_DIR / "marked_images"
DEFAULT_CALIBRATION_DIR = Path.home() / "Documents/camera_calibration"
DEFAULT_GRIPPER_URDF = Path(__file__).with_name("gripper.urdf")
DEFAULT_GRIPPER_MESH_DIR = Path(__file__).with_name("meshes")
CAMERAS = {
    "camera_head": {
        "label": "Head（camera_head）",
        "topic": "/ob_camera_head/color/image_raw/compressed",
    },
    "camera_left": {
        "label": "Left wrist（camera_left）",
        "topic": "/ob_camera_left_hand/color/image_raw/compressed",
    },
    "camera_right": {
        "label": "Right wrist（camera_right）",
        "topic": "/ob_camera_right_hand/color/image_raw/compressed",
    },
}

app = Flask(__name__)
frames = {name: None for name in CAMERAS}
frame_times = {name: 0.0 for name in CAMERAS}
frame_seq = {name: 0 for name in CAMERAS}
frame_ready = threading.Condition()
camera_infos = {}

PAGE = r"""
<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>天轶 HDF5 布局对齐工具</title>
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
    .tools { display: flex; align-items: end; gap: 14px; flex-wrap: wrap; margin-bottom: 14px; }
    .tools label { display: flex; align-items: center; gap: 7px; }
    .tools input[type=color] { width: 42px; height: 34px; padding: 2px; border: 1px solid #444; background: #222; }
    .tools input[type=text] { width: 430px; }
    #viewer { position: relative; width: 100%; aspect-ratio: 16/9; overflow: hidden; background: #000; border: 1px solid #333; border-radius: 8px; }
    #viewer img { position: absolute; width: 100%; height: 100%; object-fit: contain; }
    #reference { opacity: .25; }
    #projection { position: absolute; width: 100%; height: 100%; pointer-events: none; }
    #drawing { position: absolute; width: 100%; height: 100%; cursor: crosshair; touch-action: none; }
    #empty { position: absolute; inset: 0; display: grid; place-items: center; color: #777; }
    footer { display: flex; justify-content: space-between; margin-top: 9px; color: #999; }
    .ok { color: #69d28f; } .bad { color: #ff8a8a; }
  </style>
</head>
<body>
<main>
  <header>
    <h1>天轶 HDF5 布局对齐工具</h1>
    <label>HDF5 根目录
      <span class="directory">
        <input id="directory" type="text" value="{{ root }}">
        <button id="scan" type="button">扫描</button>
      </span>
    </label>
    <label>参考轨迹
      <select id="hdf5">
        {% for item in files %}<option value="{{ item.path }}">{{ item.label }}</option>{% endfor %}
      </select>
    </label>
    <label>相机视角
      <select id="camera">
        {% for name, camera in cameras.items() %}
        <option value="{{ name }}">{{ camera.label }}</option>
        {% endfor %}
      </select>
    </label>
    <label>参考帧透明度：<span id="alphaText">25%</span>
      <input id="alpha" type="range" min="0" max="100" value="25">
    </label>
    <label>参考帧：<span id="frameText">0 / 0</span>
      <input id="frame" type="range" min="0" max="0" value="0">
    </label>
  </header>
  <div class="tools">
    <label><input id="showProjection" type="checkbox" checked>显示左右夹爪投影</label>
    <label>画笔颜色 <input id="brushColor" type="color" value="#ff3030"></label>
    <label>粗细 <input id="brushSize" type="range" min="1" max="30" value="6"><span id="brushSizeText">6</span></label>
    <button id="clear" type="button">清空标记</button>
    <label>保存路径 <input id="savePath" type="text" value="{{ save_path }}"></label>
    <button id="save" type="button">保存图像</button>
  </div>
  <div id="viewer">
    <div id="empty">正在等待 ROS2 实时相机画面…</div>
    <img id="live" alt="实时相机">
    <img id="reference" alt="HDF5 参考帧">
    <canvas id="projection" width="1280" height="720"></canvas>
    <canvas id="drawing" width="1280" height="720"></canvas>
  </div>
  <footer>
    <span>底图：ROS2 实时画面　叠加：HDF5 可选帧、EE/TCP 和动态夹爪投影</span>
    <span id="status">加载中…</span>
  </footer>
</main>
<script>
const directory=document.querySelector("#directory"), scan=document.querySelector("#scan");
const hdf5=document.querySelector("#hdf5"), camera=document.querySelector("#camera");
const live=document.querySelector("#live"), reference=document.querySelector("#reference");
const alpha=document.querySelector("#alpha"), alphaText=document.querySelector("#alphaText");
const frame=document.querySelector("#frame"), frameText=document.querySelector("#frameText");
const status=document.querySelector("#status"), empty=document.querySelector("#empty");
const drawing=document.querySelector("#drawing"), ctx=drawing.getContext("2d");
const projection=document.querySelector("#projection"), projectionCtx=projection.getContext("2d");
const showProjection=document.querySelector("#showProjection");
const brushColor=document.querySelector("#brushColor"), brushSize=document.querySelector("#brushSize");
const brushSizeText=document.querySelector("#brushSizeText"), clear=document.querySelector("#clear");
const savePath=document.querySelector("#savePath"), save=document.querySelector("#save");
let isDrawing=false,frameTimer=null;
function setStatus(text,ok=true){status.textContent=text;status.className=ok?"ok":"bad";}
function loadReference(){
  if(!hdf5.value)return setStatus("没有找到 trajectory.hdf5",false);
  setStatus(`正在读取 HDF5 第 ${frame.value} 帧…`);
  reference.onload=()=>setStatus("参考帧已加载");
  reference.onerror=()=>setStatus("参考帧读取失败",false);
  reference.src=`/reference?file=${encodeURIComponent(hdf5.value)}&camera=${camera.value}&frame=${frame.value}&t=${Date.now()}`;
  loadProjection();
}
async function loadFrameInfo(){
  projectionCtx.clearRect(0,0,projection.width,projection.height);
  if(!hdf5.value){frame.max=0;frame.value=0;frameText.textContent="0 / 0";return;}
  try{
    const query=new URLSearchParams({file:hdf5.value,camera:camera.value});
    const response=await fetch(`/api/frame-info?${query}`);
    const result=await response.json();
    if(!response.ok)throw new Error(result.error||"无法读取帧数");
    frame.max=Math.max(0,result.count-1);frame.value=0;
    frameText.textContent=`0 / ${frame.max}`;
    loadReference();
  }catch(error){setStatus(error.message,false);}
}
async function loadProjection(){
  projectionCtx.clearRect(0,0,projection.width,projection.height);
  if(!showProjection.checked||camera.value!=="camera_head"||!hdf5.value)return;
  try{
    const query=new URLSearchParams({file:hdf5.value,frame:frame.value});
    const response=await fetch(`/api/ee-projection?${query}`);
    const result=await response.json();
    if(!response.ok)throw new Error(result.error||"夹爪投影失败");
    projection.width=result.width;projection.height=result.height;
    const colors={left:"#00ff66",right:"#ff3b30"};
    for(const [side,gripper] of Object.entries(result.grippers)){
      const fingers=gripper.fingers.filter(p=>p.depth>0);
      if(fingers.length===2){
        projectionCtx.beginPath();projectionCtx.moveTo(fingers[0].x,fingers[0].y);
        projectionCtx.lineTo(fingers[1].x,fingers[1].y);
        projectionCtx.lineWidth=5;projectionCtx.strokeStyle=colors[side];projectionCtx.stroke();
      }
      for(const p of fingers){
        projectionCtx.beginPath();projectionCtx.arc(p.x,p.y,7,0,Math.PI*2);
        projectionCtx.fillStyle=colors[side];projectionCtx.fill();
        projectionCtx.lineWidth=2;projectionCtx.strokeStyle="#fff";projectionCtx.stroke();
      }
      const p=gripper.center;
      if(p.depth>0){
        projectionCtx.beginPath();projectionCtx.arc(p.x,p.y,10,0,Math.PI*2);
        projectionCtx.fillStyle=colors[side];projectionCtx.fill();
        projectionCtx.lineWidth=3;projectionCtx.strokeStyle="#fff";projectionCtx.stroke();
        projectionCtx.font="bold 18px system-ui";projectionCtx.fillStyle=colors[side];
        const name=side==="left"?"L":"R", closed=Math.round(gripper.closed*100);
        projectionCtx.fillText(`${name}-Grip ${closed}%`,p.x+13,p.y-13);
      }
      const tcp=gripper.tcp;
      if(tcp.depth>0){
        projectionCtx.beginPath();
        projectionCtx.moveTo(tcp.x-6,tcp.y-6);projectionCtx.lineTo(tcp.x+6,tcp.y+6);
        projectionCtx.moveTo(tcp.x+6,tcp.y-6);projectionCtx.lineTo(tcp.x-6,tcp.y+6);
        projectionCtx.lineWidth=3;projectionCtx.strokeStyle=colors[side];projectionCtx.stroke();
      }
    }
  }catch(error){setStatus(error.message,false);}
}
function loadLive(){
  empty.style.display="grid";
  live.onload=()=>empty.style.display="none";
  live.src=`/live/${camera.value}?t=${Date.now()}`;
}
async function scanDirectory(){
  setStatus("正在扫描目录…");
  try{
    const response=await fetch(`/api/hdf5?directory=${encodeURIComponent(directory.value)}`);
    const result=await response.json();
    if(!response.ok)throw new Error(result.error||"扫描失败");
    hdf5.replaceChildren(...result.files.map(item=>{
      const option=document.createElement("option");
      option.value=item.path;option.textContent=item.label;return option;
    }));
    if(!result.files.length)return setStatus("该目录中没有 trajectory.hdf5",false);
    setStatus(`找到 ${result.files.length} 条轨迹`);loadFrameInfo();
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
    outputCtx.drawImage(projection,0,0,output.width,output.height);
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
  clearTimeout(frameTimer);frameTimer=setTimeout(loadReference,80);
};
showProjection.onchange=loadProjection;
scan.onclick=scanDirectory;
directory.onkeydown=event=>{if(event.key==="Enter")scanDirectory();};
hdf5.onchange=loadFrameInfo;
camera.onchange=()=>{loadLive();loadFrameInfo();};
loadLive();loadFrameInfo();
</script>
</body>
</html>
"""


def discover_hdf5(directory=DEFAULT_HDF5_DIR):
    directory = Path(directory).expanduser().resolve()
    if not directory.is_dir():
        raise FileNotFoundError(f"目录不存在：{directory}")
    return [
        {"path": str(path), "label": str(path.parent.relative_to(directory))}
        for path in sorted(directory.rglob("trajectory.hdf5"), reverse=True)
    ]


def safe_hdf5(path_string):
    path = Path(path_string).expanduser().resolve()
    if path.suffix.lower() not in {".h5", ".hdf5"} or not path.is_file():
        abort(404, "HDF5 不存在")
    return path


def hdf5_frame_count(path_string, camera):
    dataset_path = f"camera_observations/color_images/{camera}"
    with h5py.File(path_string, "r") as handle:
        if dataset_path not in handle:
            raise LookupError(f"HDF5 中没有 {dataset_path}")
        return len(handle[dataset_path])


@lru_cache(maxsize=128)
def hdf5_frame(path_string, camera, index):
    dataset_path = f"camera_observations/color_images/{camera}"
    with h5py.File(path_string, "r") as handle:
        if dataset_path not in handle:
            raise LookupError(f"HDF5 中没有 {dataset_path}")
        dataset = handle[dataset_path]
        if index < 0 or index >= len(dataset):
            raise IndexError(f"帧编号 {index} 超出范围 0–{len(dataset) - 1}")
        value = dataset[index]
        data = value.tobytes() if hasattr(value, "tobytes") else bytes(value)
    if not data.startswith(b"\xff\xd8"):
        raise ValueError(f"{dataset_path} 第 {index} 帧不是 JPEG")
    return data


@lru_cache(maxsize=1)
def head_camera_extrinsics(calibration_directory):
    directory = Path(calibration_directory).expanduser().resolve()
    for path in sorted(directory.rglob("extrinsics.json"), reverse=True):
        try:
            runs = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for timestamp in sorted(runs, reverse=True):
            run = runs[timestamp]
            if (
                run.get("calibration_type") != "head_camera"
                or run.get("camera_name") != "ob_camera_head"
            ):
                continue
            groups = list(run.get("groups", {}).values())
            groups.sort(key=lambda group: any(abs(v) > 1e-9 for v in group.get("head_cmd", [])))
            for group in groups:
                key = next(
                    (
                        name
                        for name in group
                        if name.startswith("extrinsics_cam_to_") and name.endswith("_matrix")
                    ),
                    None,
                )
                if key:
                    return np.asarray(group[key], dtype=float), str(path), timestamp
    raise LookupError(f"{directory} 中没有 ob_camera_head 外参")


@lru_cache(maxsize=8)
def head_camera_intrinsics(extrinsics_path):
    path = Path(extrinsics_path).with_name("camera_intrinsics.json")
    if not path.is_file():
        raise FileNotFoundError(f"头部相机标定内参不存在：{path}")
    try:
        root = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"无法读取头部相机标定内参：{path}") from exc
    candidates = [
        root.get("ob_camera_head"),
        root.get("camera_head"),
        root.get("camera"),
        root if "matrix" in root else None,
    ]
    calibration = next((item for item in candidates if isinstance(item, dict)), None)
    if calibration is None or "matrix" not in calibration:
        raise LookupError(f"{path} 中没有头部相机内参")
    matrix = np.asarray(calibration["matrix"], dtype=float)
    distortion = calibration.get(
        "dist_coeffs", calibration.get("distortion_coefficients", [])
    )
    if matrix.shape != (3, 3):
        raise ValueError(f"{path} 中的相机内参矩阵不是 3×3")
    return {
        "matrix": matrix,
        "distortion": list(distortion),
        "width": int(calibration.get("width", 1280)),
        "height": int(calibration.get("height", 720)),
        "source": str(path),
    }


def quaternion_matrix(quaternion):
    x, y, z, w = np.asarray(quaternion, dtype=float)
    norm = np.linalg.norm([x, y, z, w])
    if norm == 0:
        raise ValueError("四元数长度为 0")
    x, y, z, w = np.asarray([x, y, z, w]) / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def pose_matrix(pose):
    transform = np.eye(4)
    transform[:3, :3] = quaternion_matrix(pose[3:7])
    transform[:3, 3] = pose[:3]
    return transform


def rpy_matrix(rpy):
    roll, pitch, yaw = np.asarray(rpy, dtype=float)
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def axis_angle_matrix(axis, angle):
    axis = np.asarray(axis, dtype=float)
    norm = np.linalg.norm(axis)
    if norm == 0:
        raise ValueError("旋转关节轴长度为 0")
    x, y, z = axis / norm
    cosine, sine = np.cos(angle), np.sin(angle)
    remainder = 1 - cosine
    return np.array(
        [
            [
                cosine + x * x * remainder,
                x * y * remainder - z * sine,
                x * z * remainder + y * sine,
            ],
            [
                y * x * remainder + z * sine,
                cosine + y * y * remainder,
                y * z * remainder - x * sine,
            ],
            [
                z * x * remainder - y * sine,
                z * y * remainder + x * sine,
                cosine + z * z * remainder,
            ],
        ]
    )


def vector_attribute(element, name):
    return np.fromstring(
        element.get(name, "0 0 0") if element is not None else "0 0 0",
        sep=" ",
        dtype=float,
    )


@lru_cache(maxsize=8)
def stl_terminal_point(mesh_path):
    path = Path(mesh_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"夹爪 mesh 不存在：{path}")
    data = path.read_bytes()
    vertices = []
    if len(data) >= 84:
        triangle_count = struct.unpack_from("<I", data, 80)[0]
        if len(data) == 84 + triangle_count * 50:
            for index in range(triangle_count):
                triangle = struct.unpack_from("<12fH", data, 84 + index * 50)
                vertices.extend(
                    (triangle[3:6], triangle[6:9], triangle[9:12])
                )
    if not vertices:
        try:
            for line in data.decode("ascii").splitlines():
                fields = line.strip().split()
                if len(fields) == 4 and fields[0].lower() == "vertex":
                    vertices.append(tuple(float(value) for value in fields[1:]))
        except (UnicodeDecodeError, ValueError) as exc:
            raise ValueError(f"无法解析 STL：{path}") from exc
    if not vertices:
        raise ValueError(f"STL 中没有顶点：{path}")
    points = np.asarray(vertices, dtype=float)
    minimum, maximum = points.min(axis=0), points.max(axis=0)
    extent = maximum - minimum
    axis = int(np.argmax(extent))
    use_maximum = abs(maximum[axis]) >= abs(minimum[axis])
    terminal = maximum[axis] if use_maximum else minimum[axis]
    tolerance = max(0.0001, extent[axis] * 0.01)
    terminal_vertices = points[
        points[:, axis] >= terminal - tolerance
        if use_maximum
        else points[:, axis] <= terminal + tolerance
    ]
    tip = (terminal_vertices.min(axis=0) + terminal_vertices.max(axis=0)) / 2
    tip[axis] = terminal
    return tip


@lru_cache(maxsize=1)
def gripper_urdf_model(urdf_path, mesh_directory):
    path = Path(urdf_path).expanduser().resolve()
    mesh_directory = Path(mesh_directory).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"夹爪 URDF 不存在：{path}")
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as exc:
        raise ValueError(f"夹爪 URDF 格式错误：{exc}") from exc
    links_by_name = {
        element.get("name"): element for element in root.findall("link")
    }
    joints_by_child = {}
    joints_by_name = {}
    for element in root.findall("joint"):
        origin = element.find("origin")
        transform = np.eye(4)
        transform[:3, :3] = rpy_matrix(vector_attribute(origin, "rpy"))
        transform[:3, 3] = vector_attribute(origin, "xyz")
        axis = vector_attribute(element.find("axis"), "xyz")
        mimic = element.find("mimic")
        limit = element.find("limit")
        joint = {
            "name": element.get("name"),
            "type": element.get("type"),
            "parent": element.find("parent").get("link"),
            "child": element.find("child").get("link"),
            "origin": transform,
            "axis": axis,
            "upper": float(limit.get("upper")) if limit is not None else None,
            "mimic": (
                {
                    "joint": mimic.get("joint"),
                    "multiplier": float(mimic.get("multiplier", "1")),
                    "offset": float(mimic.get("offset", "0")),
                }
                if mimic is not None
                else None
            ),
        }
        joints_by_child[joint["child"]] = joint
        joints_by_name[joint["name"]] = joint
    configurations = {
        "left": {
            "tcp": "left_tcp_link",
            "main_joint": "finger_joint_l",
            "fingers": ("left_inner_finger", "right_inner_finger"),
        },
        "right": {
            "tcp": "right_tcp_link",
            "main_joint": "finger_mirror_joint",
            "fingers": (
                "left_inner_finger_mirror",
                "right_inner_finger_mirror",
            ),
        },
    }
    for side, configuration in configurations.items():
        main_joint = joints_by_name.get(configuration["main_joint"])
        if main_joint is None or main_joint["upper"] is None:
            raise LookupError(f"URDF 缺少 {side} 夹爪主关节或其上限")
        configuration["upper"] = main_joint["upper"]
        configuration["tip_offsets"] = {}
        for link in configuration["fingers"]:
            link_element = links_by_name.get(link)
            mesh_element = (
                link_element.find("./visual/geometry/mesh")
                if link_element is not None
                else None
            )
            if mesh_element is None or not mesh_element.get("filename"):
                raise LookupError(f"URDF 中 {link} 没有 visual mesh")
            mesh_path = mesh_directory / Path(mesh_element.get("filename")).name
            configuration["tip_offsets"][link] = stl_terminal_point(
                str(mesh_path)
            )
            current = link
            while current != configuration["tcp"]:
                if current not in joints_by_child:
                    raise LookupError(
                        f"URDF 中 {configuration['tcp']} 到 {link} 的运动链不完整"
                    )
                current = joints_by_child[current]["parent"]
    return joints_by_child, configurations, str(path)


def gripper_link_transform(model, side, target_link, closed):
    joints_by_child, configurations, _ = model
    configuration = configurations[side]
    joint_angle = float(np.clip(closed, 0.0, 1.0)) * configuration["upper"]
    chain = []
    current = target_link
    while current != configuration["tcp"]:
        joint = joints_by_child[current]
        chain.append(joint)
        current = joint["parent"]
    transform = np.eye(4)
    for joint in reversed(chain):
        transform = transform @ joint["origin"]
        angle = 0.0
        if joint["name"] == configuration["main_joint"]:
            angle = joint_angle
        elif (
            joint["mimic"] is not None
            and joint["mimic"]["joint"] == configuration["main_joint"]
        ):
            angle = (
                joint["mimic"]["multiplier"] * joint_angle
                + joint["mimic"]["offset"]
            )
        if joint["type"] == "revolute":
            rotation = np.eye(4)
            rotation[:3, :3] = axis_angle_matrix(joint["axis"], angle)
            transform = transform @ rotation
    return transform, joint_angle


def project_base_point(point, base_to_camera, info):
    camera_point = (base_to_camera @ np.r_[point, 1.0])[:3]
    projected = project_point(camera_point, info["matrix"], info["distortion"])
    projected["visible"] = bool(
        camera_point[2] > 0
        and 0 <= projected["x"] < info["width"]
        and 0 <= projected["y"] < info["height"]
    )
    return projected


def project_point(point, camera_matrix, distortion):
    x, y, z = point
    if z <= 0:
        return {"x": None, "y": None, "depth": float(z), "visible": False}
    xn, yn = x / z, y / z
    coefficients = list(distortion) + [0.0] * (5 - len(distortion))
    k1, k2, p1, p2, k3 = coefficients[:5]
    radius2 = xn * xn + yn * yn
    radial = 1 + k1 * radius2 + k2 * radius2**2 + k3 * radius2**3
    xd = xn * radial + 2 * p1 * xn * yn + p2 * (radius2 + 2 * xn * xn)
    yd = yn * radial + p1 * (radius2 + 2 * yn * yn) + 2 * p2 * xn * yn
    pixel = camera_matrix @ np.array([xd, yd, 1.0])
    return {"x": float(pixel[0]), "y": float(pixel[1]), "depth": float(z)}


def on_frame(camera, message):
    with frame_ready:
        frames[camera] = bytes(message.data)
        frame_times[camera] = time.monotonic()
        frame_seq[camera] += 1
        frame_ready.notify_all()


def on_camera_info(camera, message):
    camera_infos[camera] = {
        "matrix": np.asarray(message.k, dtype=float).reshape(3, 3),
        "distortion": list(message.d),
        "width": int(message.width),
        "height": int(message.height),
    }


def mjpeg(camera):
    last_seq = -1
    while rclpy.ok():
        with frame_ready:
            frame_ready.wait_for(lambda: frame_seq[camera] != last_seq, timeout=1.0)
            if frame_seq[camera] == last_seq or frames[camera] is None:
                continue
            data, last_seq = frames[camera], frame_seq[camera]
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + data + b"\r\n"


class CameraNode(Node):
    def __init__(self):
        super().__init__("tianyi_hdf5_layout_alignment")
        qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        self.camera_subscriptions = [
            self.create_subscription(
                CompressedImage,
                camera["topic"],
                lambda message, name=name: on_frame(name, message),
                qos,
            )
            for name, camera in CAMERAS.items()
        ]
        self.info_subscriptions = [
            self.create_subscription(
                CameraInfo,
                camera["topic"].replace("image_raw/compressed", "camera_info"),
                lambda message, name=name: on_camera_info(name, message),
                qos,
            )
            for name, camera in CAMERAS.items()
        ]


@app.get("/")
def index():
    root = Path(app.config["HDF5_DIR"]).expanduser().resolve()
    try:
        files = discover_hdf5(root)
    except (FileNotFoundError, OSError):
        files = []
    save_path = (
        Path(app.config["SAVE_DIR"]).expanduser().resolve()
        / f"alignment_{datetime.now():%Y%m%d_%H%M%S}.png"
    )
    return render_template_string(
        PAGE, files=files, root=root, save_path=save_path, cameras=CAMERAS
    )


@app.get("/api/hdf5")
def list_hdf5():
    try:
        return jsonify({"files": discover_hdf5(request.args.get("directory", ""))})
    except (FileNotFoundError, OSError) as exc:
        return jsonify({"error": str(exc)}), 400


@app.get("/api/frame-info")
def frame_info():
    camera = request.args.get("camera", "camera_head")
    if camera not in CAMERAS:
        return jsonify({"error": "未知相机"}), 400
    try:
        path = safe_hdf5(request.args.get("file", ""))
        return jsonify({"count": hdf5_frame_count(str(path), camera)})
    except (LookupError, OSError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 422


@app.get("/api/ee-projection")
def ee_projection():
    try:
        path = safe_hdf5(request.args.get("file", ""))
        index = int(request.args.get("frame", "0"))
        extrinsics, source, timestamp = head_camera_extrinsics(
            app.config["CALIBRATION_DIR"]
        )
        info = head_camera_intrinsics(source)
        gripper_model = gripper_urdf_model(
            app.config["GRIPPER_URDF"], app.config["GRIPPER_MESH_DIR"]
        )
        with h5py.File(path, "r") as handle:
            head_pose = np.asarray(handle["puppet/head_pose_align/data"][index])
            ee_poses = {
                side: np.asarray(
                    handle[f"puppet/end_effector_{side}_pose_align/data"][index]
                )
                for side in ("left", "right")
            }
            gripper_positions = {
                side: float(
                    handle[f"puppet/end_effector_{side}_position_align/data"][
                        index
                    ][0]
                )
                for side in ("left", "right")
            }
        base_to_head = pose_matrix(head_pose)
        camera_to_base = base_to_head @ extrinsics
        base_to_camera = np.linalg.inv(camera_to_base)
        grippers = {}
        for side, pose in ee_poses.items():
            base_to_tcp = pose_matrix(pose)
            closed = float(np.clip(gripper_positions[side], 0.0, 1.0))
            configuration = gripper_model[1][side]
            finger_points = []
            joint_angle = 0.0
            for link in configuration["fingers"]:
                tcp_to_finger, joint_angle = gripper_link_transform(
                    gripper_model, side, link, closed
                )
                tip_in_finger = np.r_[configuration["tip_offsets"][link], 1.0]
                finger_points.append(
                    (base_to_tcp @ tcp_to_finger @ tip_in_finger)[:3]
                )
            center = np.mean(finger_points, axis=0)
            grippers[side] = {
                "tcp": project_base_point(
                    base_to_tcp[:3, 3], base_to_camera, info
                ),
                "fingers": [
                    project_base_point(point, base_to_camera, info)
                    for point in finger_points
                ],
                "center": project_base_point(center, base_to_camera, info),
                "closed": closed,
                "joint_angle": joint_angle,
                "finger_separation": float(
                    np.linalg.norm(finger_points[0] - finger_points[1])
                ),
                "tip_offsets": {
                    link: configuration["tip_offsets"][link].tolist()
                    for link in configuration["fingers"]
                },
            }
        return jsonify(
            {
                "grippers": grippers,
                "width": info["width"],
                "height": info["height"],
                "extrinsics": {"source": source, "timestamp": timestamp},
                "intrinsics": {"source": info["source"]},
                "gripper_urdf": gripper_model[2],
            }
        )
    except (IndexError, KeyError, LookupError, OSError, ValueError) as exc:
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
    camera = request.args.get("camera", "camera_head")
    if camera not in CAMERAS:
        abort(400, "未知相机")
    try:
        index = int(request.args.get("frame", "0"))
        data = hdf5_frame(
            str(safe_hdf5(request.args.get("file", ""))), camera, index
        )
    except (IndexError, LookupError, OSError, ValueError) as exc:
        abort(422, str(exc))
    return Response(data, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/live/<camera>")
def live_stream(camera):
    if camera not in CAMERAS:
        abort(404)
    return Response(mjpeg(camera), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.get("/health")
def health():
    now = time.monotonic()
    try:
        hdf5_count = len(discover_hdf5(app.config["HDF5_DIR"]))
    except (FileNotFoundError, OSError):
        hdf5_count = 0
    return jsonify(
        {
            "hdf5": hdf5_count,
            "cameras": {
                name: {"active": bool(frame_times[name] and now - frame_times[name] < 2)}
                for name in CAMERAS
            },
        }
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5051)
    parser.add_argument("--data-dir", default=str(DEFAULT_HDF5_DIR))
    parser.add_argument("--save-dir", default=str(DEFAULT_SAVE_DIR))
    parser.add_argument("--calibration-dir", default=str(DEFAULT_CALIBRATION_DIR))
    parser.add_argument("--gripper-urdf", default=str(DEFAULT_GRIPPER_URDF))
    parser.add_argument(
        "--gripper-mesh-dir", default=str(DEFAULT_GRIPPER_MESH_DIR)
    )
    args = parser.parse_args()
    app.config.update(
        HDF5_DIR=args.data_dir,
        SAVE_DIR=args.save_dir,
        CALIBRATION_DIR=args.calibration_dir,
        GRIPPER_URDF=args.gripper_urdf,
        GRIPPER_MESH_DIR=args.gripper_mesh_dir,
    )

    rclpy.init()
    node = CameraNode()
    ros_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    ros_thread.start()
    try:
        app.run(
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
