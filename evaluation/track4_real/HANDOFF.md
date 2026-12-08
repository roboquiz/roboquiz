# RoboExam Track 4 Agilex 真机评测交接

Agilex 的真机评测源码已迁入 A800 上的 RoboExam Track 4。代码位于仓库内的 `evaluation/track4_real/client/`。该目录是运行这些工具时的工作目录，保留了 `tools.*` 与 `benchmarks.utils` 的原有导入路径。真机控制与采集在 Agilex 上运行，policy 和 ACWM 推理环境在 A800 上单独配置。

## 版本和范围

- Agilex 源码位于 `/home/agilex/bmk_infra`，基准提交为 `be904bd`。导入快照包含该工作区当时已修改及未跟踪、且未被 Git 忽略的 `tools/` 文件，以及共享传输模块 `benchmarks/utils/` 和源码许可证。Agilex 原工作区的未提交修改仍保留。
- A800 是 `root@10.40.0.235:4070`，目标为 `/mnt/gyc/benchmark2027/RoboExam`，原 `main` 为 `0e66422`。用 `git log -1 --oneline` 核对目标版本。交接来源会话为 `01a1bede-71bc-72f0-abe6-a3f5a39b2fb3`。
- 快照范围为 Track 4 所需的客户端和适配源码。录制、诊断产物、检查点、第三方运行环境、标定和凭据由部署环境提供。Tianyi 布局工具可用 `TIANYI_GRIPPER_URDF` 指向外部 URDF。可选的 Piper URDF 由 `PYRUA_PIPER_URDF` 指定，源工作区所用上游版本为 `agilexrobotics/agx_arm_urdf@680fa92`。

## 代码入口

| 用途 | 相对于 client 的入口 |
| --- | --- |
| Agilex rollout、状态采集、joint14 / EEF20 | `tools/agilex_eval_client/run.py` |
| 网页、任务、录制与归档 | `tools/songling_eval_orchestrator/app.py` |
| PyRUA B/C 调度与真机适配 | `tools/songling_eval_orchestrator/pyrua_runner.py`、`pyrua_agilex_bridge.py` |
| Policy server 适配器 | `tools/{openwam,pi05,fastwam,hyvla,xvla,lingbot}_eval_server/` |
| 真机指标 | `tools/songling_eval_orchestrator/real_metrics.py` |

RoboExam 已有 `baselines/policies/common/XPolicyLab.py`、`hybrid_agent/pyrua_lean/integrations/xpolicylab/` 和 Track 4 结果汇总入口。现有 XPolicyLab 接入保留。连接新的真机调用方前，核对 websocket 握手、动作表示、单位和相机约定，再对照已有适配层做小范围对接。OpenWAM / Scale2Act server 还需要可导入的上游 OpenWAM 运行时和对应配置，参见仓库原有 baseline 说明。

## 部署核对

1. 在真机端准备 ROS Noetic、Piper 消息包和相机环境。需要自定义工作区时设置 `PIPER_ROS_WORKSPACE`。通过 `PYRUA_CALIBRATION_BUNDLE` 指定现场核验过的标定文件。真机端使用独立的本地配置和凭据。
2. 在 A800 确认本次评测的策略、checkpoint 和独立的推理环境，再设置 orchestrator 的 A800 SSH、远端工作目录及模型端口。先验证模型标识、协议、动作维数与图像预处理。PyRUA B 使用 VLM 和 bridge，C v7 还需要可用的 LingBot-VA forecast。会话中记录的端口是网页 `5054`、bridge `5056`、A800 forecast `19391`，实际部署以进程监听和配置为准。
3. 从 client 目录执行下列无动作检查。服务器的模型和 ROS 依赖按各入口 README 安装，A800 上本次验证使用独立虚拟环境。

```bash
cd /mnt/gyc/benchmark2027/RoboExam/evaluation/track4_real/client
python3 -m compileall -q tools benchmarks
python3 tools/agilex_eval_client/run.py --help
python3 tools/songling_eval_orchestrator/pyrua_runner.py --help
python3 -m pytest -q --import-mode=importlib tools
node --test tools/songling_eval_orchestrator/tests/test_frontend_*.js
```

## 验证与待验收

- A800 上通过 Python 编译、Shell 和主要前端脚本的语法检查。Agilex client、网页、PyRUA runner、OpenWAM 和 Pi0.5 的 CLI 帮助入口验证通过。
- 同一 A800 测试环境下，原始快照与迁移版本的失败列表一致。Python 为 612 通过、23 失败、3 跳过，失败涉及 Piper 私有驱动或 SDK 文件、IK 严格残差、模型目录及录制生命周期。前端为 23 通过、36 失败，含 DOM mock 与当前界面实现不匹配。保留这些结果作为迁移基线。
- 会话中记录左臂 motor 5 存在温度与驱动错误。正式运行前需在现场重新核验反馈、故障、归位和急停。先做使用测试数据的协议检查，再做真机 dry-run，由现场人员完成动作验收。
## A800 和 Agilex 验收记录

- 用合并后 `23b28ed` 的 Track 4 Pi0.5 server 在 A800 GPU 0 加载 Songling3 step `15000` 和 `robomind_songling3` 归一化资产。实际恢复约 6.2 GiB 参数，服务监听 A800 的 `127.0.0.1:18449`。使用的是本机已有的 OpenPI/XPolicyLab 运行环境。
- Agilex 以 `127.0.0.1:28449` 通过 SSH 访问此服务。使用同一提交导出的客户端，显式指定 `--dry-run`、一个模型步和 joint14。握手与 reset 正常。`/puppet/joint_left` 没有 ROS 发布者，读取左右臂实时状态时超时，未进入真实观测推理。
- 从 Agilex 用三路合成 RGB、合成 joint14 经过同一隧道请求真实模型，返回有限的 `50 × 14` 动作块。另在 A800 用仓库的 XPolicyLab 原生 WebSocket 客户端及服务，通过仅用于验收的临时适配器连接同一模型，完成 hello、reset、update_obs、get_action，结果同为 `50 × 14`。两项测试都没有 ROS 动作发布。临时适配器仅验证协议拼接，正式的 XPolicyLab 真机集成仍需验收。
- Pi0.5 启动脚本增加了 `--asset-id`，可以直接选择当前 checkpoint 的归一化资产。脚本语法、最终模型参数传递和 36 项 Pi0.5 测试通过。

## 开源发版前

- 先恢复左臂的只读 ROS 状态发布，现场确认驱动反馈和故障状态，再重复实机 dry-run。需要兼容 XPolicyLab 的真机调用方时，应使用明确的协议适配并补端到端验收。
- Track 4 的原始测试失败仍需分类处理，包括私有驱动路径、IK 严格测试、生命周期断言以及前端 mock。全量测试通过后再作为发版门槛。
- 公开源代码包需要复核内部主机、绝对挂载路径、真机轨迹 fixture 和第三方资产的公开许可。运行凭据、私有驱动与 checkpoint 由使用者另行配置。当前验收针对 A800 的内部源码版本。
