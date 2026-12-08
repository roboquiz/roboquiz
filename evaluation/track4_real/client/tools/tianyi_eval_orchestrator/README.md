# Tianyi Evaluation Orchestrator

Tianyi 的 Layout→复位→单次 Client→自动录制→评分→归档网页，默认端口
`5055`。它复用 Songling 的 3×23 rollout 任务协议和网页，但使用独立的
ROS2 相机、录制进程、配置、Layout 与 recordings 目录。

## 一次 rollout 的边界

点击“调用一次 Client 并自动录制”后，后端严格按以下顺序执行：

1. 校验 task、rollout、Tianyi layout、模型交错顺序及 reset checklist；
2. reset policy episode；
3. 启动本工具独占的 `ros2 bag record --storage mcap`；
4. 只启动一次配置的 Tianyi policy client；
5. 等待 client 自然退出，随后自动向该 rosbag 进程组发送 `SIGINT`；
6. 核对 `metadata.yaml` 和非空 MCAP，写入 manifest/events；
7. 等评测员填写客观指标和 3 人主观评分后 finalize。

工具只会停止自己启动的 rosbag/client 进程，不会停止外部 ROS2、相机或
运控进程。

## 默认目录与 Topic

- Layout：`~/tianyi_eval_layouts`
- 录制包：`~/roboquiz/evaluation/track4_real/client/recordings_tianyi`
- 配置：`~/.config/tianyi_eval_orchestrator/config.json`
- Layout Generator：`5053`
- Evaluation Orchestrator：`5055`
- 三路相机：
  - `/ob_camera_head/color/image_raw/compressed`
  - `/ob_camera_left_hand/color/image_raw/compressed`
  - `/ob_camera_right_hand/color/image_raw/compressed`

默认使用 `ros2 bag record --all` 保存当时所有已发布 ROS2 Topic，并强制
检查三路图像与三路 CameraInfo 是否实际写入 MCAP。

`trajectory.hdf5` 中的 `puppet/.../data`、`master/.../data` 是 dataset 路径，
仓库没有证据证明它们也是 ROS2 Topic，因此本工具不会再把这些名字硬编码成
录制 Topic。网页必须另外填写真机上通过 `ros2 topic list/info` 核对过的
Action / State Topic，并确认消息类型、维度、单位和控制语义；在此之前 MCAP
仍会保留，但 package 完整性会明确为 `false`。

## 部署与访问

网络链路：

```text
当前开发机 -> operator@jump.example.org -> nvidia@tianyi.example.org
```

先把仓库代码同步到中转笔记本的 `~/roboquiz/evaluation/track4_real/client`，然后在笔记本运行：

```bash
cd ~/roboquiz/evaluation/track4_real/client/tools/tianyi_eval_orchestrator
./start.sh
```

脚本会把 Tianyi 适配器及共享网页核心同步到 NVIDIA 的
`~/roboquiz/evaluation/track4_real/client/tools/`，加载 ROS2 Jazzy，启动远端 `5055` 并建立
笔记本到 NVIDIA 的隧道。

从当前开发机再建立外层隧道：

```bash
ssh -N -L 5055:127.0.0.1:5055 operator@jump.example.org
```

打开 <http://127.0.0.1:5055>。

## 启动前必须填写

仓库中仍没有可确认安全的 Tianyi 真机 action client。网页会拒绝用占位脚本
驱动机器人。需要填写真实 client 的绝对路径、工作目录、参数模板，并固定：

- observation / camera history；
- control frequency；
- action chunk rule；
- episode horizon；
- safety threshold；
- action interface。

此外必须填写并确认“Action / State ROS2 Topics”。如果 Tianyi 的真实采集器
只输出 `trajectory.hdf5`、控制命令不经过 ROS2，则需要另行实现 HDF5 recorder
provider；当前 ROS2 recorder 不能假装已经保存了这些 action。

## 无动作测试

```bash
python3 -m unittest discover -s tools/tianyi_eval_orchestrator/tests -v
```

测试使用假的 ros2 可执行文件，只验证单次启动、进程所有权、自动停止和 MCAP
证据校验，不会连接或驱动真机。
