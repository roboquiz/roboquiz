# Tianyi 2.5 Evaluation Layout Generator

在天轶 NVIDIA 上订阅 ROS2 头部相机，预先固定一个任务的 23 次 rollout 物体摆放位置；正式评测时按 rollout 加载目标图并人工复现。

网页按实际评测 ID（5）、Visual OOD（5）、Semantic OOD（5）、
Behavior OOD（5）和 Failure Recover（3）分组。

网页功能和 Songling 版本一致，但运行环境、相机 Topic、保存目录和端口完全独立。

## 连接方式

网络链路固定为：

```bash
当前开发机 -> operator@jump.example.org -> nvidia@tianyi.example.org
```

只有中转笔记本 `operator@jump.example.org` 能访问 Tianyi，因此代码需要同时
同步到：

- 笔记本：`~/roboquiz/evaluation/track4_real/client/tools/`
- Tianyi：`~/roboquiz/evaluation/track4_real/client/tools/`
- Tianyi 运行目录：
   `~/.local/share/roboquiz/tianyi_eval_layout_generator`；

同步后，在中转笔记本执行：

```bash
ssh operator@jump.example.org
cd ~/roboquiz/evaluation/track4_real/client/tools/tianyi_eval_layout_generator
./start.sh
```

该脚本会上传 Tianyi ROS2 适配器和共享网页核心、加载 ROS2 Jazzy、
启动远端 5053 服务，并建立：

```text
笔记本 localhost:5053 -> Tianyi localhost:5053
```

如果需要从当前开发机访问，再开启外层隧道：

```bash
ssh -N -L 5053:127.0.0.1:5053 operator@jump.example.org
```

然后打开 <http://localhost:5053>。两层 SSH 终端都需要保持运行。

如果直接在 NVIDIA 本机运行同一个脚本，服务监听 `0.0.0.0:5053`。

## 默认配置

- 中转笔记本：`operator@jump.example.org`
- NVIDIA：`nvidia@tianyi.example.org`
- ROS：ROS2 Jazzy
- 实时图：
  `/ob_camera_head/color/image_raw/compressed`
- 远端 Layout：`~/tianyi_eval_layouts`
- 独立 Reference：`~/tianyi_eval_reference_frames`
- Songling Generator：5052
- Tianyi HDF5 Layout Alignment：5051
- Tianyi Evaluation Layout Generator：5053

可覆盖配置：

```bash
TIANYI_EVAL_TARGET=nvidia@tianyi.example.org \
TIANYI_EVAL_LOCAL_PORT=5053 \
TIANYI_EVAL_REMOTE_PORT=5053 \
TIANYI_EVAL_LAYOUT_DIR=~/tianyi_eval_layouts \
TIANYI_EVAL_REFERENCE_DIR=~/tianyi_eval_reference_frames \
TIANYI_EVAL_TOPIC=/ob_camera_head/color/image_raw/compressed \
./start.sh
```

Tianyi 不再读取 `~/songling_eval_reference_frames`。如果 Reference 目录尚未
准备 `layout_plan.json` 和参考图，网页仍可手工上传参考图，但不会把
Songling 的参考材料误显示为 Tianyi 数据。

## 连接与相机测试

先确认当前机器能访问中转笔记本：

```bash
ssh operator@jump.example.org 'hostname'
```

再从笔记本确认 NVIDIA 和 ROS2 相机 Topic：

```bash
ssh operator@jump.example.org \
  "ssh nvidia@tianyi.example.org \
   'source /opt/ros/jazzy/setup.bash &&
    ros2 topic info /ob_camera_head/color/image_raw/compressed'"
```

再确认 Topic 持续有帧：

```bash
ssh operator@jump.example.org \
  "ssh nvidia@tianyi.example.org \
   'source /opt/ros/jazzy/setup.bash &&
    timeout 8 ros2 topic hz --window 10 /ob_camera_head/color/image_raw/compressed'"
```

启动两层隧道后，在当前机器确认服务和画面：

```bash
curl -s http://127.0.0.1:5053/health
curl -s http://127.0.0.1:5053/api/evaluation-sets
```

`health` 中应满足：

- `tool` 为 `tianyi_eval_layout_generator`
- `camera.active` 为 `true`
- `topic` 为头部压缩图像 Topic

最后在网页使用正式方案完成一次“保存 → 切换评测复现 → 加载目标图”测试。
