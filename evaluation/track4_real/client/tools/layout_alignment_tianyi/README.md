# 天轶 2.5 HDF5 布局对齐工具

在 NVIDIA 服务器上读取天轶 2.5 的 HDF5 可选参考帧和 ROS2 实时相机画面，
通过 SSH 隧道在采集机浏览器中完成透明叠加、标记和截图保存。

现有 `tools/layout_alignment` ROS1/MCAP 工具保持不变。

## 启动

在采集机执行：

```bash
cd ~/roboquiz/evaluation/track4_real/client/tools/layout_alignment_tianyi
./start.sh
```

然后打开 <http://localhost:5051>。保持启动脚本所在终端开启；按 `Ctrl+C`
会同时关闭 SSH 隧道和 NVIDIA 上的 Web 服务。

也可以直接在 NVIDIA 本机执行同一脚本，此时不走 SSH 隧道，服务监听
`0.0.0.0:5051`，页面里可改 HDF5 根目录。

默认设置：

- NVIDIA：`nvidia@tianyi.example.org`
- HDF5 根目录：优先读 NVIDIA 上 `~/Documents/configuration.toml` 的
  `save_path` + `task_name`（这台机当前是 `~/mnt/data/test01`），
  否则回退 `~/Data/sim_data/test01`；也可设 `TIANYI_DATA_DIR`
- 参考图：通过滑动条选择所选 `trajectory.hdf5` 的任意彩色帧
- 实时图：三路 Orbbec ROS2 压缩图像话题
- Head 视角：显示与参考帧同步的左右 EE/TCP（叉号）、动态双指（连线）
  和抓取中心（圆点）
- 投影内参：固定使用与所选 `extrinsics.json` 同目录的
  `camera_intrinsics.json`，不再使用实时 CameraInfo，避免混用不同版本
- 夹爪状态：读取 Puppet 的
  `end_effector_{left,right}_position_align/data`；`0` 为全开、`1` 为全闭，
  映射到装配 URDF 的主关节 `0–0.725 rad`
- 夹爪模型：启动时自动上传
  `third_party/tianyi2.5_robotiq_URDF/.../TY25-00-URDF_20260604.urdf`
  和左右 `inner_finger` STL
- 标定目录：`~/Documents/camera_calibration`
- 标记图保存目录：所选 HDF5 根目录下的 `marked_images`

投影使用 HDF5 中的 `end_effector_*_pose_align` 作为 URDF 的
`left_tcp_link/right_tcp_link` 位姿，再沿 URDF 的固定安装偏移和 mimic
关节计算两个 `inner_finger` 位姿。由于 URDF 没有单独的 finger-tip
link，程序会读取对应 STL，沿模型最长轴自动查找距离连杆原点最远的末端
表面中心，并将两个投影点和抓取中心移动到物理指尖。

## 覆盖默认设置

通过环境变量修改连接、端口或目录：

```bash
TIANYI_TARGET=nvidia@tianyi.example.org \
TIANYI_LOCAL_PORT=5052 \
TIANYI_DATA_DIR=~/Data/sim_data/other_task \
TIANYI_GRIPPER_URDF=/path/to/updated_robot.urdf \
TIANYI_GRIPPER_MESH_DIR=/path/to/meshes \
./start.sh
```

本地端口被占用时可只修改 `TIANYI_LOCAL_PORT`，然后访问对应端口。

## 故障排查

- 网页打不开：确认启动脚本仍在运行，且输出中没有 SSH 或端口占用错误。
- 实时画面一直等待：在 NVIDIA 上确认 Orbbec 相机节点和压缩图像话题正在发布。
- 找不到参考轨迹：确认根目录下存在 `<采集时间>/trajectory.hdf5`。
- HDF5 正在写入时读取失败：结束本条并等待落盘完成，然后重新扫描。
