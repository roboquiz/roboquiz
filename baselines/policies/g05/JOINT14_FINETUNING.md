# G05 absolute joint14 fine-tuning (2026-10-26)

本分支后续 G05 微调采用 **absolute joint14**。此次只修改代码、配置并完成 CPU 检查；
没有重新启动训练、GPU qualification 或 rollout。已运行 EE20 job 使用独立 frozen
source，本次不修改其源码快照、数据、配置或运行状态。

## 数据与动作合同

数据保持用户已指定的 mix24：
`${ROBOQUIZ_TRAIN_DATA_ROOT:-./data/clean2400}`。
目录名带 EE20，但该数据同时保存独立的 `observation.joint` 和 `action.joint`；
数据来源合同明确后者是 independent actually applied Joint14 targets。

- 2400 episodes、24 scenes、1,437,987 frames、25Hz；全部用于训练。
- 物理顺序：左臂 6 joint（弧度）、左 gripper01、右臂 6 joint、右 gripper01。
- 直接读取记录的绝对目标；不读取主 EE20 action、不截前14维、不做 IK/FK 重标、
  不再 +1 shift，也不减去 observation joint。
- 有效监督为 `action_valid & action.joint_valid & ~source.terminal_padding`；
  若数据具有 `action.joint_is_pad` 列，还要求该列为 false。越过 exclusive episode
  边界的 chunk padding 也全部失效。本次有效 action 行数 **1,436,655**。
- 无效 action 在 normalization / FM noise / x_t / loss 前被清零并屏蔽。
- 全部指定训练数据统一计算 absolute joint q01/q99 affine，state 使用全部有限观测，
  action 仅使用上述有效行；无 clipping、不复用 EE20 或 joint-delta statistics。
- 三路视频沿用 native LeRobot MP4 RGB reader，不改变图像颜色约定。

## 预训练与内部维度

保持此前选定、经过 robotics pretraining 的原始 G05 training base：
`./runs`。
SHA256: `5e1aea1092c3689d2eccfaadf3d3ed74ba18bb9d4ed0a2016f4400b46ac9dff2`。

物理 joint14 并不要求重新初始化预训练 projection。保留原 head/action/state **27D**，
沿用官方 GroupedPaddingMerger；有效槽位为
`[0,1,2,3,4,5,9,10,11,12,13,14,15,19]`，其余 **13 维不进入监督**。
输出经 native merger inverse 回到 physical joint14，不能直接取 internal tensor 前14维。
joint14 执行是直接关节绝对目标，不经过 EE rot6D/四元数转换；旧 EE20 bridge 继续供旧模型使用。
此次没有声称完成新 joint14 模型的真实 GPU 推理或 simulator 部署验收。

## 方案与训练入口

新 profile：`G05/configs/task/benchmark2027_joint14_mix24_fm_only_100k_single8.yaml`。
继承已确认的 G05 原生科学配置，只替换动作/状态读取、processor、统计量、维度 mask
和 action-contract sidecar。没有更换 trainer、预训练权重或学习目标。

- native `G05/scripts/finetune.py`，FM-only，CE=0、FM=1，全量 fine-tuning；
- 8 GPU × 每卡 batch8 × gradient accumulation2 = global128（最近确认的单节点方案）；
- 100k optimizer updates、seed7、AdamW LR1e-4、beta=(0.9,0.95)、eps1e-8、
  weight decay1e-10、gradient clip1；warmup5000，constant_end_ratio0.95、lr_min_ratio0.9；
- BF16 autocast、FP32 parameters、vision/action-expert activation checkpointing，EMA disabled；
- horizon32，obs1，num_flow_samples8；不套用 Pi05 的超参数或 joint delta transform；
- 每10步日志，每500步 native offline training-population diagnostic，保留 RNG/mode，
  同时屏蔽时间和维度；不是 held-out validation，不报告 simulator success rate；
- 按后续已确认的恢复需求，每5k保存 native model/optimizer/scheduler + rank runtime
  及 processor/tokenizer/stats/provenance，只有一份模型副本，不写 DCP。
  本次没有改回更早的 model-only 方案；exact distributed resume 仍需新合同下实测。
- 主 checkpoint 为预注册 final100k；不用后续独立测试集训练、算统计或选择 checkpoint。

环境复用 `./runs`，未安装/升级共享依赖。
CPU 测试显式 `CUDA_VISIBLE_DEVICES=""`，不能算新的 GPU qualification。

默认仅审查，不启动训练：

```bash
cd ./baselines/policies/policy/G05
bash train.sh RoboDojo review arx_x5 joint 7 0,1,2,3,4,5,6,7
```

新 joint profile 的 `formal_training_authorized=false`，防止本次“先修改”请求触发训练。
后续启动前须独立完成 joint14 GPU forward、真实权重 strict load、保存回载及固定输入
推理验收；旧 EE20 gate 不能复用（action representation 和 normalization SHA 都须匹配）。
resume 也必须携带 joint14 sidecar，不接受旧 EE20 checkpoint。
若明确复现原始 upstream joint recipe，使用 `G05_TRAIN_PIPELINE=upstream`；旧 EE20
profile 可显式选用，不会被重写成 joint14。

## 证据与可复现检查

审计目录：
`./runs`。
统计量：`joint14_absolute_norm_stats.v1.json`，SHA256
`aa826fdcc2f68e55f55bef370abbb4889e8975f8f344c098d8ed5db4b5cfbb79`。
`numeric_inventory.json` 保留全部2400个数值文件的 SHA，`numeric_result.json` 保留计数。
没有改写 source dataset，也未全量解码视频。

CPU 回归命令（pytest 插件自动发现因共享环境中无关 platformdirs 插件坏入口而关闭；
原始失败保存在 `cpu_tests_attempt1.log`，没有为此修改共享环境）：

```bash
CUDA_VISIBLE_DEVICES="" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
PYTHONPATH="$PWD:$PWD/G05/src:$PWD/G05:$PWD/G05/scripts" \
./runs -m pytest \
 tests/test_joint14_contract.py tests/test_ee20_contract.py -q
```

涵盖 joint 列选择、无额外 shift、terminal/invalid/padding、非连续14→27槽位、native
merger inverse、真实数据窗口、少量实际三路 MP4 帧、processor 回转和27D FM mask；
并保留旧 EE20 rotation / mask / tied-weight serialization 回归。
