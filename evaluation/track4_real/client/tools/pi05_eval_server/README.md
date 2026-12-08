# π0.5 松灵评测服务

为 `pi05_robomind_real3_full` 的真机 checkpoint 提供当前 evaluator 使用的 JSON WebSocket 协议。此服务只推理，不连接 ROS/CAN。

2026-11-15 当前网页默认权重为 Songling3 step 2000，使用 registry 启动器自动选择训练资产 ID：

```bash
cd /mnt/world_foundational_model/weixiaobao_file/bmk/baseline_eval_runtime/pi05
bash scripts/deploy.sh \
  --ckpt-dir /mnt/world_foundational/datasets/UniEmbodied-Bench/training/pi05_songling3_20261115/checkpoints/2000 \
  --device cuda:0 --port 8849
```

该入口传入 `--asset-id robomind_songling3`；直接调用本模块 CLI 时也需要显式指定。
当前服务以独立后台进程运行，日志位于该 runtime 的 `logs/server_songling3_step2000_20261115.log`。

2026-11-12 已验证的 A800 入口：`root@10.40.0.235:4070`，GPU 0。

```bash
cd /mnt/world_foundational_model/weixiaobao_file/bmk/pi05_eval_runtime_20261112
bash scripts/deploy.sh \
  --ckpt-dir /mnt/world_foundational/datasets/UniEmbodied-Bench/real/ckp/pi05_real_20261029/best_checkpoint/4000 \
  --device cuda:0 --port 8849
```

远端 `scripts/deploy.sh` 链接到本模块的 `deploy.sh`。运行环境和 OpenPI 源码路径见该文件，可通过 `PI05_PYTHON` / `PI05_OPENPI_ROOT` 显式指定。

本机 SSH 转发为 `ws://127.0.0.1:18849`；评测网页仍用 5054。服务运行在远端 tmux `pi05-eval`，日志为 runtime 下的 `logs/server.log`。

## 从 RoboExam 源码启动

在 `evaluation/track4_real/client` 下运行。将 Python、OpenPI 源码和 checkpoint
指向本次部署的独立环境。Songling3 checkpoint 需要显式指定归一化资产 ID。

```bash
PI05_PYTHON=/path/to/pi05-env/bin/python \
PI05_OPENPI_ROOT=/path/to/openpi \
bash tools/pi05_eval_server/deploy.sh \
  --ckpt-dir /path/to/songling3/15000 \
  --asset-id robomind_songling3 --device cuda:0 --port 18449
```

服务绑定 A800 的 loopback。Agilex 可通过 SSH 本地转发访问。从 Agilex 运行 client 时，使用 `--dry-run`，省略 `--execute-actions`。
在运行前确认三路相机及左右两侧关节反馈均有发布者。

## 模型与动作契约

Songling-only 继续训练仍使用 `pi05_robomind_real3_full` 模型配置名，但归一化资产 ID 为
`robomind_songling3`。加载这类 checkpoint 必须显式传 `--asset-id robomind_songling3`；
网页 registry 会按已审核训练目录自动选择。验证和官方策略加载器都读取本 checkpoint 的
`assets/robomind_songling3/norm_stats.json`，并在 metadata 中记录 `normalization_asset_id`。
旧 real3 checkpoint 保持 `robomind_real3_train1500`，不会自动回退到另一份统计。

- 输入：当前三路 RGB 图片、双臂 joint14 状态、网页任务 instruction。
- 模型 prompt：训练时的 `Agilex dual-arm robot. ` 前缀 + 原 instruction；两者均写入推理元数据。
- 训练 canonical16：`[left6, 0, left_gripper, right6, 0, right_gripper]`，模型内部补到 32 维，动作块长度 50。
- 关节增量以生成该块时的同一观测状态还原一次；夹爪为绝对米值。运行时检查官方输出变换，避免重复还原增量。
- 输出：14 维绝对关节弧度 / 夹爪米；按 Piper SDK 物理关节范围与夹爪 `[0, 0.08]` 裁剪，保留每个被裁剪元素的原值与结果。
- `ping` 包含 checkpoint/config/normalization SHA256 和 `representation=joint`；`reset` 清空动作块；每次 `obs` 返回该块的下一步。动作块属于一个全局评测会话，供一个 client 使用。
- 每条响应保留 episode/inference/chunk 标识和生成该块时的推理元数据。该服务不确认机械臂是否执行；执行反馈由 client/driver 检查。

2026-11-12 的真实相机/状态只读预热成功：首次约 28.41 秒，预热后约 0.216 秒。未向机器人发送这些预测动作。证据：`/home/agilex/.cache/songling_eval_orchestrator/pi05_readonly_warmup_20261112.json`。

旧 `run_pi05_domino_server.sh` 的配置、提示词和动作布局不适用于此 real3 checkpoint；本服务使用经过核对的真实训练契约。

## 整块传输与本机插值

服务现在通过 `ping` 广播 `action_chunk_protocol=joint14_chunk_v1`、`action_dt=0.1`。
`obs` 增加 `return_action_chunk:true` 时，返回 `type=action_chunk` 与完整 `actions[T,14]`；每次请求只推理一组，服务不留下待取动作。
同一 episode 不能混用单步和整块模式，切换必须先 `reset`；client 核对 episode 和推理序号，整块请求不自动重试。

评测 client 当前使用 `--chunk-playback interpolate --chunk-interp-factor 5 --chunk-blend-steps 20`。
这对应 LAW_real 的客户端 `interp` 路径：每块只读取/上传一次三路图像，在本机用50Hz插值目标执行10Hz原始模型目标；跨块以20个子步衔接前一条成功发布目标和新块首目标。
首块也使用本次观测的关节位置作为过渡起点，并按服务公布的同一物理限位处理小幅传感器偏差。
夹爪保持模型原始开合时间，不额外平滑；没有叠加参考实现另一套 SpeedAdapter/TemporalSmoother。

50个原始动作对应265个子目标、计划5.3秒；当前1500步上限仍指模型动作，不含插值子目标。
使用 monotonic 时钟，延迟时顺延，禁止追赶补发；每次子目标与左右臂发布前仍检查健康。
图像/网络线程不发布动作；故障后迟到响应不会重新启动动作。

`client_trace.jsonl` 保留每个原始模型步、块开始时的观测和当前驱动反馈；`client_command_trace.jsonl` 记录每个插值目标及实际发布情况。
2026-11-12 已完成实际 aloha Python、当前相机和真实模型的51步只推理验证：285个模拟子目标、两次推理、零ROS动作发布；块内调度间隔中位20.07ms。
这不是实机平滑效果的验证。原500步执行中左J5曾有约21°跟踪误差，仍需现场区分跟踪或接触问题。

## 离线验证

```bash
python3 -m unittest tools.pi05_eval_server.adapter_test tools.pi05_eval_server.test_server
```

测试使用假模型验证协议和转换，不导入模型权重或操作硬件。CLI 正常启动必须加载真实 checkpoint，不支持 mock 降级。
