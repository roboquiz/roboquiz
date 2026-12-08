# CobotMagic EE 投影校验台

网站扫描 `/home/agilex/CollectionData` 下的全部 MCAP 记录，可选择任意一条并查看：

- 三路包内原始相机记录；
- 前视原图与离线重算投影的同步对比；
- 双臂 EE 状态、夹爪开度和轨迹；
- MCAP Topic 清单。

首次打开某条记录时，后台生成 H.264 视频并缓存到 `cache/<dataset-id>/`；再次选择可直接播放。这样无需预先为 160 条记录生成约几十 GB 的视频。

## 投影与在线 ROS 一致

实现依据当前运行中的 `/projection/image_raw/compressed` 发布节点：

- 左臂夹爪端点 `LL/LR`：纯绿色；
- 右臂夹爪端点 `RL/RR`：纯蓝色；
- 两端点之间连线；
- 法兰坐标轴：X 红、Y 绿、Z 蓝，长度 0.04 m；
- 左臂端点 Z 偏移 0.14 m，右臂 0.135 m；
- 夹爪宽度来自对应 `JointState.position[-1]`。

## 启动

```bash
cd /home/agilex/bmk_infra/tools/ee_projection_viewer
python3 app.py --host 0.0.0.0 --port 8080
```

打开 <http://127.0.0.1:8080>。

单独预生成某条记录：

```bash
python3 generate_assets.py \
  --dataset /home/agilex/CollectionData/20261010/数据组/记录目录 \
  --output cache/自定义目录
```

生成器只读取 MCAP 和标定 JSON，不修改采集数据。
