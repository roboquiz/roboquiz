# Songling Evaluation Layout Generator

用于在正式评测前固定一个任务的 23 次 rollout 物体摆放位置，并在评测时逐条加载目标布局、人工复现。

固定划分：

- 实际评测 ID：5 次（Rollout 01–05）
- Visual OOD：5 次（Rollout 06–10）
- Semantic OOD：5 次（Rollout 11–15）
- Behavior OOD：5 次（Rollout 16–20）
- Failure Recover：3 次（Rollout 21–23）

## 工作流程

### 1. 生成布局

1. 先选择 T1 / T2 / T3，再输入或选择“评测方案”；
2. 从五个评测类别中选择一个 Rollout 01–23 槽位；
3. 网页自动加载该槽位建议单帧；也可上传图片或选择全部训练 Episode 的分布叠图；
4. 人工摆放物体；
5. 保存当前实时画面，作为该 rollout 的标准目标位置；
6. 重复完成全部 23 个槽位。

重复保存同一槽位会生成新版本，旧版本仍保留在磁盘中，网页默认加载最新版本。

T1 / T2 / T3 均从 `~/songling_eval_reference_frames/*/layout_plan.json`
读取 23 个 rollout 的 setting、prompt、必要材料、复位项和建议参考图。切换任务
或 rollout 后会自动加载对应参考，因此人工摆放完成后可以直接保存当前槽位。
Visual、Semantic 和 Behavior 条件按计划复用基础位置，避免把位置变化混入
待测因素；多个模型必须复用完全相同的 23 个最终目标图。

所有任务的 Visual OOD 条件统一为：V1 将灯光调到 5 档，V2 调到 1 档，V3 将桌面相对基准下降 5 cm，
V4 将桌面相对基准上升 5 cm。V3/V4 保持相机与底盘基准位置，并在 setting 中记录实测桌高；
其他 rollout 恢复基准桌高。亮度和桌高变化都是现场物理条件，发给模型的任务指令保持不变。
此前按旧条件保存的 V1–V4 图像只保留作历史参考；应用新条件后，应在 5052 重新保存对应槽位的新版本，
再用新版本进行评测复现。工具只显示条件，不会自动调节灯光、升降桌面或移动相机。

主页面的“摆放参考图与实时叠加”区域同时提供全部 Episode 分布参考：

- T1：5 个训练 ID，共 637 个初始头部帧；
- T2：2 个训练 ID，共 532 个初始头部帧；
- T3：5 个训练 ID，共 590 个初始头部帧；
- 每个 ID 提供物体显影和轮廓并集，T2 另提供毛巾覆盖热图；
- 选择后直接以当前透明度叠加在实时相机流上。

这些叠图只用于制作 Layout 时判断训练摆放范围。最终保存的标准目标位置仍是
人工摆放完成后的真实相机画面。叠图功能复用同一个 5052 工具，不启动额外服务
或端口。

全量帧和来源 manifest 保存在
`~/songling_eval_reference_frames/songling_t{1,2,3}_all_episode_initials/`，网页
只允许访问该固定参考目录，不提供任意服务器文件读取。

如需根据重新抽取的 T1/T3 帧重建代表图与 23-rollout 计划：

```bash
python3 build_reference_plans.py --tasks T1 T3 --force
```

### 2. 评测复现

1. 打开评测方案；
2. 切换到“评测复现”；
3. 选择对应 rollout；
4. 网页自动将该 rollout 的标准画面叠加到实时相机；
5. 人工调整物体，直到目标图与实时画面重合。

## 启动

本工具独立使用 **5052** 端口，不影响 5050 的 `layout_alignment`：

```bash
cd evaluation/track4_real/client/tools/songling_eval_layout_generator
./start.sh
```

访问：

- 真机本地：<http://127.0.0.1:5052>
- 局域网：`http://<真机IP>:5052`
- SSH 映射：

```bash
ssh -L 5052:127.0.0.1:5052 agilex@<真机IP>
```

工具只读订阅：

```text
/camera_f/color/image_raw/compressed
```

不会发布 ROS Topic，也不会修改或重启相机节点。

## 数据目录

默认保存到：

```text
~/songling_eval_layouts/<版本ID>/
├── live.png       # 该 rollout 最终确认的真实摆放画面
├── reference.png  # 生成时使用的参考图
├── overlay.png    # 保存时的叠加效果
└── layout.json    # taskId、评测方案、rollout 编号、版本及时间戳
```

可覆盖参数：

```bash
./start.sh \
  --layout-dir /path/to/songling_eval_layouts \
  --reference-dir /path/to/songling_eval_reference_frames \
  --topic /other/compressed/topic
```
