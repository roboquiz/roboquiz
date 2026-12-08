# OpenWAM Mix24 双节点分阶段诊断

## PyAV 回调死锁修复验证

2026-11-08 的 `job-ntha2s6xe0ne` 已通过双节点 IB/GDR 和 2 GiB all-reduce，但在纯数据阶段约第 117 个等量 update 卡住。rank 4 / worker 1 的两次 native 抓栈一致：主线程在 `avcodec_free_context` 等待解码线程，解码线程在 PyAV 的 `logging_log_callback` 等待 GIL。样本 index=761590、episode=1907、`clear_keyboard_then_close_laptop`、起始帧 452、cam_high/file-633.mp4。没有发生 cgroup OOM；后续其他 rank 卡在 `data.sync` 是连锁等待。

修复在 `pyav_runtime.py`，由 **OpenWAM 的实际 Mix24 adapter** 安装到共享 reader 在当前进程中的解码入口，正式训练同样生效，不修改磁盘上的 Cosmos reader 或官方源码。在每次相机 decode 前调用 `av.logging.set_level(None)`，不用仅调高日志级别来替代；这保证 worker 内的 lazy import 重新启用回调后仍能恢复。默认 `OPENWAM_PYAV_LOGGING=disabled`；对照使用 `original`。视频线程数仍为 2，batch、采样、数值处理均不变。

申请 **2 节点 × 8 A800**，推荐每个节点执行相同的修复验证命令：

```bash
bash ./upstream_sources
```

默认执行环境/原生抓栈预检 → IB/GDR 和大消息通信 → 修复后的 **500 updates 等量真实数据读取** → 从原 Foundation 启动 **250 optimizer updates 真实训练**。仍为 micro=4、accum=6、GB=384、workers/GPU=2、fork、timeout=180s、W&B offline。不是通过增大超时、减少 GPU 或跳过样本绕开问题。两节点还会检查 guard 代码 hash 和 logging policy 一致。

本次 **不跑 fixed 对照、不保存 checkpoint**，不会写出百 GB 的权重/优化器状态；也不是可续训的正式实验。建议时间配额 3 小时，实际时间取决于节点吞吐。读取和训练日志均有进度、elapsed 和 ETA；保留原有独立 native 观察器和限定范围的子进程清理。

若要在**同一双节点任务**中先重跑原始 callback 对照，再验证修复：

```bash
bash ./upstream_sources --with-control
```

这个模式先跑原配置的 250 updates 等量数据读取。control 在数据阶段失败时会保存证据、等待两个节点清理完成，再启动 guarded 阶段；若 control 在环境或通信阶段失败则直接停止。**control 日志出现 code=1 不代表整个 A/B 任务已经结束**；看后续 `[PYAV PHASE] phase=guarded` 和最终 `[PYAV CAMPAIGN DONE]`。guarded 任一节点失败则整项任务非零退出，不会显示修复通过。建议额外预留约 30–40 分钟。

产物：

```text
${OUTPUT_DIR:-./outputs}
  campaign_summary.json                 # 两节点、两组的退出码与 report 路径
  _coord/                              # 两节点阶段结束的 barrier 状态
  control/<MASTER_ADDR>_<MASTER_PORT>/   # 只有 --with-control 才有
  guarded/<MASTER_ADDR>_<MASTER_PORT>/
    report.json
    _failures/
    artifacts/_launch/node*/run.*/train.log
    artifacts/_launch/node*/run.*/evidence/
```

计数可用 `OW_PYAV_DATA_STEPS`（默认 500）、`OW_PYAV_TRAIN_STEPS`（250）、`OW_PYAV_CONTROL_STEPS`（250）覆盖，范围 1..1000。输出根目录可用 `OW_PYAV_OUTPUT_ROOT` 覆盖。只做数据复测可直接使用原 launcher 并设 `OW_DEBUG_PLAN=data OPENWAM_PYAV_LOGGING=disabled`。

本地验证：原始/关闭回调的 3 个真实窗口（含 episode 1907）在视频、动作、状态和 mask 上逐位一致；2 worker 的 fork 与 spawn 各读取 12 个真实样本，测试在每个样本前主动重启 FATAL 回调，解码入口均成功重新关闭。7 项新回归含模拟两个节点在 control 失败后继续 guarded 的协调测试；另有 5 项原生采集/清理和 6 项环境/IPC 回归通过。真实双节点 500-step + 模型验证需由本次云端任务完成，不能用本地短测宣称整个长训已恢复。

## 完整分阶段诊断

提交平台申请 **2 节点 × 8 A800**，每个节点执行同一条命令：

```bash
bash ./upstream_sources
```

该完整模式不恢复或覆盖旧实验。数据、Foundation 初始化、归一化、batch=4×6×16=384、ZeRO-2 和原训练的 40k 学习率计划保持一致；W&B offline。当前也默认启用 PyAV callback 修复。原训练在 180 多个 optimizer step 后出现 rank 8 DataLoader 超时，故两个模型对照默认均跑 **250 个 optimizer updates**，不是只测 10 步。预计需要一小时以上，具体取决于云端吞吐和 checkpoint I/O；建议任务时间配额至少 2–3 小时。

## 自动执行的阶段

| 阶段 | 内容 | 能定位/排除的范围 |
|---|---|---|
| native preflight | 已安装 py-spy 对本任务的 GIL 阻塞子进程抓原生栈 | 先验证 ptrace、工具和原生符号能力；失败即停 |
| preflight | 原有真实环境、tokenizer、模型头、8 卡 CUDA/cuDNN、真实 batch 检查，加 worker 观测 | 缺库、资产、系统库、首批数据、IPC |
| RDMA + communication | 原有 16-rank IB/GDR 证据；1/64/256 MiB 输入的三类 collective，以及接近失败时梯度桶大小的 2 GiB all-reduce 压力测试 | 通信配置及大消息路径；不代表永不发生网络故障 |
| data | 同一 OpenWAM DataLoader、collate、Accelerate sharding、seed，读取 250 updates 等量数据 | 无大模型上下文下的数据读取/IPC 对照；不等于训练时内存/节奏 |
| fixed | 实际模型训练 250 updates，每 rank 重复第一批数据的独立深拷贝，关闭该 loader 后续的后台预取 | 排查持续换视频与模型计算/优化器路径的区别；仍使用真实梯度累积 |
| checkpoint | fixed 末尾保存一份真实权重和全训练状态，并重新加载；扰动一个 trainable 值后检查恢复 | 保存、优化器全状态加载、元数据及一个模型值的恢复，不是全量文件校验 |
| real | 从同一 Foundation 重开独立实验，真实数据训练 250 updates | 保留正常计算和 DataLoader 共存时的现场 |

默认 checkpoint 对照会产生一份约百 GB 级别的权重/优化器状态，**请至少预留 150 GB 可用配额**。它只写入新的 debug 目录，保留供审查，不自动清理。`OW_DEBUG_CHECKPOINT=0` 可跳过，但此时没有排查保存/恢复链路。

## 观测方式与产物

每个 rank 的主进程和每个 DataLoader worker 将最新阶段、样本 index、原始 flat index、episode、scene、起始帧、视频路径及最近 collate 样本写入无锁共享内存。独立观察进程读取这些状态，**不依赖训练进程/worker 的 GIL，也不限制只记录最初 256 个样本**。PyAV 的 open、seek、decode-next、RGB 转换、close，Parquet、resize、collate、模型 prepare-inputs/forward/backward、优化器、metrics 和 checkpoint 均有阶段记录。观测会增加开销，不能用于公平速度比较。

默认阶段 30 秒没有变化时，保存 Python+native 栈、`/proc` 内核等待位置、线程、FD 数量等证据；同一停滞阶段可再抓一次。DataLoader 正在等数据时，也抓取看似空闲的 worker，以检查队列/资源共享问题。180 秒不变判失败；初始化和 checkpoint 使用更长的 900 秒阈值。不要将一条启动 soft-stall 警告等同于根因。

节点 supervisor 同步本地证据、保存 GPU/cgroup OOM/内存、`/dev/shm` 指标。首个失败会通知另一个节点，留约 30 秒采集现场，然后**只终止本脚本创建的进程组及其可核验的子进程**，避免再等 10 分钟 NCCL 连锁超时。Torch elastic 的 rank 会创建独立 session，因此额外按父子关系和进程 birth ID 跟踪清理，避免遗漏孤儿 worker；不会 kill 其他训练、burn 或评估进程。

共享结果：

```text
${OUTPUT_DIR:-./outputs}
  report.json                         # 故障记录和 native 文件索引
  _failures/*.json                     # 各 rank/节点的首发异常或超时
  artifacts/_launch/node*/run.*/
    train.log                         # 连续阶段进度和原始异常
    environment.json                  # 白名单环境/系统资源信息，不导出所有环境变量
    native_capture_preflight.txt
    rdma/*.log                        # 实际 IB/GDR 证据
    evidence/<stage>/
      telemetry.jsonl
      stage_result.json
      rank*/rank*_latest.json
      rank*/*.state.json
      rank*/*.native.txt
      rank*/*.proc.json
  artifacts/fixed/<timestamp>/         # fixed 控制及 checkpoint
  artifacts/real/<timestamp>/          # real 控制及 loss 日志
```

高频观测先保存在节点短路径 `/tmp/ow.*/<stage>`，每约 10 秒同步共享目录；共享文件系统本身卡住时，同步可能失败，此时日志会显示本地路径。若节点被平台强制回收且共享存储不可写，无法保证保留最后的本地证据。若内核禁止 ptrace、GPU 驱动/机器直接崩溃或故障不可复现，也不能仅凭一次脚本就保证最终根因。该脚本的目的，是避免只收集二次 NCCL 超时，并给出可区分层次的现场。

## 可选对照与本地验证

默认保留 fork；`OW_DEBUG_MP_CONTEXT=spawn` 可在一次新的任务中做单变量对照，但改变启动方式本身会改变故障条件。`OW_DEBUG_DATA_PACE_SECONDS` 可限制数据对照每个 optimizer-equivalent update 的最短时间，默认 0（尽快读数据，不模拟 GPU 计算的时间节奏）。各阶段步数可分别用 `OW_DEBUG_DATA_STEPS`、`OW_DEBUG_FIXED_STEPS`、`OW_DEBUG_STEPS` 改动；缩短到 10 步不能排除 180 步以后的问题。

已提供 `test_debug16.py` 的 GIL 阻塞原生采集、限定范围 supervisor 超时、状态检查和 `--data` 逐位数据对照。`debug_local_smoke.sh data|fixed` 用本地双卡、小 batch、不保存 checkpoint 验证基本链路，不能替代真实双节点运行，也不验证完整模型 checkpoint roundtrip。

本地已通过：5 项 CPU 故障/清理回归、`--data` 的视频/动作逐位对照、`--fixed-loader` 的缓存独立性及停止预取检查；真实双卡 data 对照及 fixed 模型训练各完成 2 updates。模型对照结果在 `./upstream_sources`。随后云端已验证两节点 RDMA/communication，通过后在 data 阶段抓到上述死锁；真实 8 卡/node 模型容量和完整 checkpoint roundtrip 仍未由该 debug 任务验证。

## 读结果时怎样区分问题层次

先看 `report.json` 中的各阶段退出码、`first_failure_by_reported_time`，再按该 rank 的 `.state.json` 找到 `.native.txt`；机器时钟未同步时不能只按跨节点时间排序。

- preflight 未通过：处理具体库、资产、CUDA 或 IPC 检查错误，不进入训练。
- RDMA/communication 未通过：结合 IB/GDR 证据和 collective 原始异常排查通信、设备或节点；不是 DataLoader 导致的梯度等待。
- data 未通过：看 worker 停在 open/seek/decode/close/Parquet/队列中的哪一步。native 栈在 FFmpeg 锁等待与 `/proc` 的磁盘等待是不同证据，不能只凭 `video.decode_next` 认定视频损坏。
- fixed 未通过：若首批读取已经完成，后续不再持续换数据；重点看模型、优化器、collective、内存和 checkpoint 的首发阶段。
- 只有 real 未通过：检查模型与 worker 共存时的资源/线程/IPC 现场；保留精确 episode、起始帧及视频路径，随后针对该窗口复现，而不是再只测一个随机视频。
- 全部通过：说明本次 250 updates 未复现，不能得出之前故障不存在。可增大 `OW_DEBUG_STEPS`，每阶段上限 1000；仍保留全程 worker 观测。
