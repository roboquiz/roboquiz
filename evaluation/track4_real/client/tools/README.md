# 真机辅助工具

## 布局对齐

```bash
cd evaluation/track4_real/client/tools/layout_alignment
./start.sh
```

## 天轶 2.5 HDF5 布局对齐

```bash
cd evaluation/track4_real/client/tools/layout_alignment_tianyi
./start.sh
```

服务在 NVIDIA 上运行，并通过 SSH 映射到
<http://localhost:5051>。详细说明见
[`layout_alignment_tianyi/README.md`](layout_alignment_tianyi/README.md)。

## Songling Evaluation Layout Generator

```bash
cd evaluation/track4_real/client/tools/songling_eval_layout_generator
./start.sh
```

用于按实际评测 ID、三类 OOD 和 Failure Recover，预先固定一个任务的
23 次 rollout 物体布局，并在评测时加载目标图人工复现。
独立使用 5052 端口，只读订阅前视相机，不影响当前 5050 的布局对齐服务。
打开 <http://localhost:5052>。详细说明见
[`songling_eval_layout_generator/README.md`](songling_eval_layout_generator/README.md)。

## Tianyi Evaluation Layout Generator

```bash
cd evaluation/track4_real/client/tools/tianyi_eval_layout_generator
./start.sh
```

通过 SSH 将服务运行在 Tianyi NVIDIA，使用独立的 5053 端口和 ROS2 头部相机。
打开 <http://localhost:5053>。详细说明见
[`tianyi_eval_layout_generator/README.md`](tianyi_eval_layout_generator/README.md)。

## Songling Evaluation Orchestrator

```bash
cd evaluation/track4_real/client/tools/songling_eval_orchestrator
./start.sh
```

将运控/相机状态、GPU server policy server、23-rollout layout 复现、逐次 client
执行、三视角与 action/state 录制、事件标注、三人评分和评测包归档集成在
同一网页。独立使用 5054 端口，复用但不会抢占当前 5000 采集服务。
打开 <http://localhost:5054>。详细说明见
[`songling_eval_orchestrator/README.md`](songling_eval_orchestrator/README.md)。

## Tianyi Evaluation Orchestrator

```bash
cd evaluation/track4_real/client/tools/tianyi_eval_orchestrator
./start.sh
```

在 Tianyi NVIDIA 上联动 5053 保存的 Layout，每次只调用一次 client，并在
client 退出后自动停止和校验本工具独占的全 Topic ROS2 MCAP 录制。真实
Action / State Topic 契约未确认前不会把包标记为完整。网页使用 5055；
详细说明见
[`tianyi_eval_orchestrator/README.md`](tianyi_eval_orchestrator/README.md)。

## XVLA 真机 EE 推理服务

[`xvla_eval_server/README.md`](xvla_eval_server/README.md) 提供 XVLA real3 权重的
EEF20 协议适配，包括训练域、旋转排列、夹爪和三路图像转换。与5054评测网页共用
现有 Agilex Client；当前 GPU server 监听8850，本机映射18850。

## 全屏颜色序列

```bash
cd evaluation/track4_real/client/tools/color_player
./start.sh RBGR
```

颜色播放器支持任意长度序列，每个颜色显示 2 秒；K 开始或重播，Esc 退出。
