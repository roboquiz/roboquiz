# 四、原始数据（Raw data）数据规格规范

## 4.1 通用要求

- 每条数据必须使用同一时钟记录时间戳。
- RGB、Joint、EE、夹爪状态和 Action 必须能够按时间对齐。
- 保留设备原始频率数据，同时提供与 RGB 帧对齐的数据。
- 本文的 Joint Action 和 EE Action 指由 Puppet 实际执行轨迹构造的训练
  Action；当前时刻作为 State，后续时刻作为 Action。Master 数据单独作为
  遥操作指令/参考量保存。
- EE Pose 统一为 `[x, y, z, qx, qy, qz, qw]`，并明确参考坐标系。
- 两种机器的原始夹爪方向相反。训练数据统一转换为
  `gripper_closedness`：`0` 表示完全张开，`1` 表示完全闭合，同时保留
  原始值和原始方向定义。
- 每条数据必须保存本次采集实际使用的相机内外参快照、标定版本和文件哈希，
  不能只保存一个可能变化的外部路径。

## 4.2 Songling

以下是训练原始采集规格。网页真机评测使用独立的
`tools/songling_eval_orchestrator/rosbag_eval.yaml`：在现场锁定底盘时，
`songling_fixed_base_v1` 不要求或录制 `/odom`、`/tracer_status`，仍检查三路 RGB、双臂关节及实测 EE 位姿。

### 必须记录的 ROS1 Topic

| 数据 | Topic / 要求 | 频率或格式 | 当前状态 |
|---|---|---|---|
| 前视 RGB | `/camera_f/color/image_raw/compressed` | `1280×720` JPEG | 5 条 MCAP 均已记录 |
| 左腕 RGB | `/camera_l/color/image_raw/compressed` | `1280×720` JPEG | 5 条 MCAP 均已记录 |
| 右腕 RGB | `/camera_r/color/image_raw/compressed` | `1280×720` JPEG | 5 条 MCAP 均已记录 |
| 三路对齐深度 | `/camera_{f,l,r}/aligned_depth_to_color/image_raw` | `1280×720`，`16UC1` | 5 条 MCAP 均已记录 |
| 三路相机内参 | `/camera_{f,l,r}/color/camera_info` | `K`、`D`、宽、高、畸变模型 | MCAP 中缺失 |
| Master Joint/夹爪指令 | `/master/joint_left`、`/master/joint_right` | `sensor_msgs/JointState`；`position[0:6]` 为机械臂，`position[6]` 为夹爪 | 已记录 |
| Joint/夹爪 Action 源 | `/puppet/joint_left`、`/puppet/joint_right` | `sensor_msgs/JointState`；`position[0:6]` 为机械臂，`position[6]` 为夹爪 | 已记录 |
| EE Action 源 | `/puppet/end_pose_left`、`/puppet/end_pose_right` | `geometry_msgs/PoseStamped`，每侧 7 维 | 已记录，但 `frame_id` 为空 |
| 底盘里程计 | `/odom` | `nav_msgs/Odometry` | 已记录 |
| 底盘状态 | `/tracer_status` | `tracer_msgs/TracerStatus` | 已记录 |

已检查 `/home/agilex/2026.9.10/shucai` 下全部 5 条 MCAP，Topic 结构一致。
`/puppet/end_pose_*` 必须补充坐标系定义；当前消息的 `header.frame_id` 为空，
仅有数值无法判断它相对哪个 arm base。松灵夹爪不是独立 Topic，而是左右
`JointState.position[6]`。

松灵原始夹爪值方向与天轶相反：数值增大表示张开。转换到统一字段时使用：

```text
gripper_closedness =
(raw_max - raw_value) / (raw_max - raw_min)
```

`raw_min/raw_max` 必须随设备标定记录。

当前 5 条 MCAP 的 `position[6]` 观测范围：

| 数据 | 左夹爪 | 右夹爪 |
|---|---:|---:|
| Master | `-0.0010–0.0558` | `-0.0006–0.0438` |
| Puppet | `-0.0001–0.0554` | `0.0008–0.0433` |

### 分辨率

- 三路 RGB 的实际 JPEG 均已解码确认是 `1280×720`。
- 三路对齐深度均为 `1280×720`、`16UC1`，与 RGB 分辨率一致。
- 消息数量比例约为 RGB 30 Hz、机器人状态 200 Hz。

### 标定参数

- 每条数据目录都保存了标定侧文件：

  ```text
  /home/agilex/2026.9.10/shucai/<episode>/calibration_bundle_optimized.json
  ```

- 当前集中维护的标定文件位于：

  ```text
  /home/agilex/Documents/camera_calibration/camera_intrinsics.json
  /home/agilex/Documents/camera_calibration/calibration_bundle_optimized.json
  /home/agilex/Documents/camera_calibration/optimized_extrinsics/
  ```

- 标定 bundle 包含 `camera_front`、`camera_left`、`camera_right` 的内参，以及
  前视相机到左右臂、左右腕部相机到对应机械臂的外参。
- 标定参数没有写入 MCAP Topic 或 attachment，但已作为 JSON 复制到每条
  episode 目录，数据交付时必须同时携带。
- 5 条 episode 中的三路内参完全一致，并且与
  `/home/agilex/Documents/camera_calibration/camera_intrinsics.json`
  逐项一致。
- 内参 JSON 没有显式记录 `width/height`。根据主点位置判断与
  `1280×720` 匹配，且实际三路图像均为 `1280×720`；后续仍应补写明确的
  标定分辨率，避免仅靠矩阵数值推断。
- 当前实时 `/camera_{f,l,r}/color/camera_info` 的分辨率同样是
  `1280×720`，但三路 `K` 均与上述标定 JSON 不一致，左右腕相机的畸变
  参数也不一致。由于 9 月 10 日的 MCAP 没有记录 CameraInfo，无法回溯
  当时驱动实际发布的内参；处理历史数据时应使用随 episode 保存的标定
  bundle。

## 4.3 Tianyi 2.5

### 必须记录的 ROS2 数据及 HDF5 映射

| 数据 | ROS2 Topic / HDF5 路径 | 频率或格式 | 当前状态 |
|---|---|---|---|
| 头部 RGB | `/ob_camera_head/color/image_raw/compressed` → `camera_observations/color_images/camera_head` | `1280×720` JPEG，目标 30 Hz | 已记录 |
| 左腕 RGB | `/ob_camera_left_hand/color/image_raw/compressed` → `camera_observations/color_images/camera_left` | `1280×720` JPEG，目标 30 Hz | 已记录 |
| 右腕 RGB | `/ob_camera_right_hand/color/image_raw/compressed` → `camera_observations/color_images/camera_right` | `1280×720` JPEG，目标 30 Hz | 已记录 |
| 三路相机内参 | `/ob_camera_*/color/camera_info` | `K`、`D`、宽、高、畸变模型 | HDF5 中未保存 |
| 左右 Joint Action 源 | `puppet/arm_{left,right}_position_raw/data`；对齐版本为 `*_align/data` | 每侧 7 维；raw 约 60 Hz，align 30 Hz | 已记录 |
| 左右 EE Action 源 | `puppet/end_effector_{left,right}_pose_raw/data`；对齐版本为 `*_align/data` | 每侧 7 维，当前按 base frame 使用 | 已记录 |
| 左右夹爪 Action | `master/end_effector_{left,right}_position_{raw,align}/data` | 每侧 1 维；`0` 张开、`1` 闭合 | 已记录 |
| Master Joint 指令/参考 | `master/arm_{left,right}_position_{raw,align}/data` | 每侧 7 维 | 已记录 |
| 左右夹爪 State | `puppet/end_effector_{left,right}_position_{raw,align}/data` | 每侧 1 维 | 已记录 |
| 头部位姿 | `puppet/head_pose_{raw,align}/data` | 7 维 | 已记录 |
| 时间戳 | 各数据组的 `timestamp` | 秒；align 与 RGB 帧对齐 | 已记录 |

> 天轶的 Joint Action 与 EE Action 都已具备原始来源。训练时使用
> `puppet/*_align/data[t]` 作为当前 State，并按任务定义使用后续时刻
> `puppet/*_align/data[t+k]` 构造 Action。若要的是控制器直接下发的笛卡尔
> EE 命令，则当前没有 `master/end_effector_*_pose`，这是另一种 Action 定义。

当前原始数据保存在 NVIDIA：

```text
/home/nvidia/Data/sim_data/<task_name>/<episode_timestamp>/trajectory.hdf5
```

当前任务默认路径为：

```text
/home/nvidia/Data/sim_data/test01/<episode_timestamp>/trajectory.hdf5
```

### 分辨率

- 三路 HDF5 RGB 的实际 JPEG 均已验证为 `1280×720`。
- 配置采集频率为 30 Hz；历史数据相邻帧中位频率约 `29.6–29.9 Hz`。
- HDF5 已保存 `camera_color_resolution/* = [1280, 720]`。

### 标定参数

当前外部标定目录：

```text
/home/nvidia/Documents/camera_calibration/<YYYY-MM-DD>/
├── camera_intrinsics.json
└── extrinsics.json
```

已确认使用过的路径：

```text
/home/nvidia/Documents/camera_calibration/2026-09-11/camera_intrinsics.json
/home/nvidia/Documents/camera_calibration/2026-09-11/extrinsics.json
/home/nvidia/Documents/camera_calibration/2026-09-13/extrinsics.json
```

- `2026-09-11/extrinsics.json` 包含头部相机到 `head_roll_link` 的外参。
- `2026-09-13/extrinsics.json` 包含左右腕部相机到左右 `tcp_link` 的手眼外参。
- 当前 HDF5 虽然创建了 `camera_intrinsics/`、`camera_extrinsics/` 和
  `base_to_robot_transformation/`，但这些 group 为空，即标定参数没有随
  HDF5 保存。
- 当前内参矩阵的主点约为图像中心，数值与 `1280×720` 相符；但
  `camera_intrinsics.json` 没有显式保存 `width/height`，规范上仍不完整。
- 已保存的头部相机标定内参与此前从 NVIDIA 实时
  `/ob_camera_head/color/camera_info` 读取的内参不一致：

  | 来源 | fx | fy | cx | cy |
  |---|---:|---:|---:|---:|
  | `2026-09-11/camera_intrinsics.json` | 689.0540 | 688.9747 | 641.6677 | 364.5647 |
  | 实时 `CameraInfo` | 691.0223 | 691.3356 | 643.3297 | 357.9667 |

  两者最大内参矩阵差约 `6.60 px`，畸变参数也不一致；分辨率均为
  `1280×720`。当前 HDF5 没有保存采集时的 CameraInfo，因此无法从单条数据
  判断当时实际使用哪一组内参。
- 网页投影此前使用实时 CameraInfo 的 `K/D`，同时加载外部
  `extrinsics.json`，存在版本混用风险；现已改为固定加载与
  `extrinsics.json` 同目录的 `camera_intrinsics.json`。投影内外参必须
  来自同一标定目录，并通过标定版本或哈希绑定。
- 后续写入 HDF5 时必须保存每路相机的 `K`、`D`、`width=1280`、
  `height=720`、畸变模型、外参矩阵、变换方向、标定时间和文件哈希。

## 4.4 最低验收项

- 任意一条数据可以同时读取三路 RGB、Joint Action、EE Action、夹爪 Action
  及对应机器人实际状态。
- Action 和 State 均有独立命名、时间戳、单位和坐标系。
- 图像实际分辨率与保存的 CameraInfo、内参分辨率一致。
- 数据文件自身包含完整标定快照，脱离采集机器后仍能完成 EE 到图像的投影。
- 松灵 MCAP 和天轶 HDF5 使用同一套逻辑字段定义，允许存储格式不同。
