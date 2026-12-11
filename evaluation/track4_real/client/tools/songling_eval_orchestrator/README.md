# Songling Evaluation Orchestrator

Songling 真机评测的一站式网页，独立使用 **5054** 端口：

松灵网页首次打开默认选择 **T1 · 电子指示灯—按钮面板**；已有活动或恢复中的评测则显示该次评测的任务。

布局采集继续由独立的 **5052 Layout Generator** 负责，评测页“布局复位”区域提供“打开布局调整工具”和“刷新 Layout”入口。布局工具保存新版本后，5054 会在页面回到前台或空闲轮询时自动检测并选择当前 rollout 的最新 Revision，也可以手动点击“刷新 Layout”；布局保存不会自动启动或修改 Client。

## Site data

The source archive keeps the measured trajectories, site presets and demonstration
records separate. Point `PYRUA_T2_TRAINING_PRIOR` at a locally reviewed prior
if using the T2 prior tools. Use `PYRUA_T2_DEMONSTRATION_SKILL` and
`PYRUA_T3_DEMONSTRATION_SKILL` for your reviewed demonstration metadata.
Configure home poses through the site's orchestrator settings. In the ROS recorder
configuration, point `mcap_tool_path` at the installed MCAP executable and set
`trash_dir` to the operator's retention directory.

The reviewed model catalog reads `~/.config/roboquiz/site-paths.json` on both
the orchestrator and model host. `ROBOQUIZ_SITE_PATHS` selects a different file
for that process. Configure the same absolute model-host paths on both hosts.
An empty file is invalid. Omitting a key selects its deployment default.

| JSON key | Location under `/opt/roboquiz` by default |
| --- | --- |
| `root` | Base for the default paths below |
| `runtimeRoot` | `runtime` |
| `dataRoot` | `data` |
| `environmentRoot` | `envs` |
| `baselineAssets` | `assets` |
| `checkpointRoot` | `checkpoints` |
| `policyRoot` | `XPolicyLab/policy` |
| `legacyTrainingRoot` | `legacy-training` |
| `songlingTrainingRoot` | `training` |
| `continuedTrainingRoot` | `experiments` |
| `scale2ActRoot` | `scale2act` |
| `pi05Python` | `envs/pi05/bin/python` |
| `openwamPython` | `envs/openwam/bin/python` |
| `lingbotPython` | `envs/lingbot/bin/python` |
| `lingbotCudnnLibrary` | `envs/lingbot/lib/cudnn` |
| `lingbotOverlay` | `runtime/lingbot-overlay` |

## 模型与 Checkpoint 选择

Songling 网页默认显示 PyRUA-Lean B/C。部署时设置 `ROBOQUIZ_PYRUA_ONLY=0`
并重新启动网页服务，可进入下述独立 policy 和 checkpoint 选择视图。

5054 网页的“系统准备 → 模型与 Checkpoint”当前支持11个独立模型身份。
2026-11-17 的当前评测组为 **Pi0.5 + 四个 Scale2Act 新变体**；原七个baseline条目与历史分组仍保留可选，目录中的条目不表示服务当前驻留。

| 模型 | Policy 输出 | Client 发布 |
| --- | --- | --- |
| HyVLA | EEF20，相对 UMI 位姿经适配器还原 | Piper IK → joint 插值 |
| Pi0.5 | joint14，训练关节增量还原为绝对目标 | joint 插值 |
| FastWAM | joint14，绝对关节目标 | joint 插值 |
| OpenWAM | EEF20，绝对末端目标 | Piper IK → joint 插值 |
| Scale2Act | 复用 OpenWAM EEF20，绝对末端目标 | Piper IK → joint 插值 |
| Scale2Act V2 AbsT · 三任务 · 10轮 | OpenWAM EEF20，完整32步chunk | Piper IK → joint 插值 |
| Scale2Act No-pretrain Wan2.2 · 三任务 · 10轮 | OpenWAM EEF20，完整32步chunk | Piper IK → joint 插值 |
| Scale2Act V2 AbsT · T2毛巾 · 20轮 | OpenWAM EEF20，完整32步chunk | Piper IK → joint 插值 |
| Scale2Act V2 AbsT · T3拼图 · 20轮 | OpenWAM EEF20，完整32步chunk | Piper IK → joint 插值 |
| XVLA | EEF20，绝对末端目标 | Piper IK → joint 插值 |
| LingBot-VLA | joint14，训练关节增量还原为绝对目标 | joint 插值 |

先选 Baseline，再选 Checkpoint，点击 **“加载 / 切换并连接”**。
无需输入权重路径或手动修改 Action interface。仅改变下拉选项不会切换服务；
按钮一次应用模型启动方式、权重、端口、Client 的 joint/eef、图像预处理与插值配置。
夹爪保持原有不插值规则；所有任务统一为 1500 个模型步上限，归位姿态及底盘设置不变。
模型切换不启动机器人 rollout；仍需在“执行与记录”点击启动 Client。

历史 Scale2Act 条目 `scale2act` 的推荐权重为
`/opt/roboquiz/scale2act/real_abst12892_robomind_sft_8g_20261115/ACWM_S2A_AbsT12892_RoboMIND_SFT7ep_8G_20261115/2026-11-15_18-15-31/checkpoint_step_5000.safetensors`。
它使用独立模型 ID `scale2act`、远端端口8855和本地映射18855，复用
`tools.openwam_eval_server.server`，读取该权重目录自己的config、normalization和tokenizer。
网页与评测包标识保持Scale2Act；服务握手仍为OpenWAM实现，但必须核验Scale2Act的精确权重路径和EEF20协议。
Client使用OpenWAM图像预处理与末端IK，默认位置残差上限1cm，夹爪不插值。
加入菜单不自动加载模型，也不自动占用额外GPU显存。

历史 OpenWAM 条目的播放倍率为 `--playback-time-scale 2`，插值倍数为 10：
chunk 内原始模型目标按 5 Hz 播放，插值后的关节指令按 50 Hz 发布。
首次过渡保持 400 个子步（8 秒），跨 chunk 过渡保持 100 个子步（2 秒）；
完整执行 action chunk，夹爪不插值。新参数从下一次启动 Client 生效，历史评测保留原配置。

历史 Scale2Act step5000 条目保留 `--chunk-playback interpolate --playback-time-scale 1`：
factor=5，chunk内部原始模型目标仍按0.1秒间隔（10Hz）执行，插值关节指令按50Hz发布。
首次400子步（8秒）、跨chunk100子步（2秒）过渡恢复，用于与此前无插值模式对照。
EE→joint IK、完整chunk、1500步上限及实际反馈/故障检查保持原配置。

截至2026-11-17 13:23:17最终核验，远程 GPU 服务器当前只部署以下五个服务。
实例重启后旧服务已不存在，本轮启动四个新变体及保留同一step15000权重的Pi0.5；
旧OpenWAM、Scale2Act5000、FastWAM、XVLA、HyVLA、LingBot-VLA没有随本轮启动。

| 模型 ID | 权重说明 / step | 物理GPU | 远端PID | 远端→本机端口 |
| --- | --- | --- | --- | --- |
| `scale2act_v2_all` | V2 AbsT 三任务10轮 / 8330 | 0 | 679 | 8856→18856 |
| `scale2act_nopretrain_all` | No-pretrain Wan2.2 三任务10轮 / 4170 | 0 | 680 | 8857→18857 |
| `scale2act_v2_towel` | V2 AbsT T2毛巾20轮 / 2760 | 1 | 681 | 8858→18858 |
| `scale2act_v2_puzzle` | V2 AbsT T3拼图20轮 / 3060 | 2 | 682 | 8859→18859 |
| `pi05` | Pi0.5 Songling3 / 15000 | 3 | 683 | 8849→18849 |

四个新变体各自读取训练run的config、normalization和tokenizer，模型目录只允许各自指定的精确checkpoint文件。
服务实现均为OpenWAM，但网页、Client profile及评测包分别保留四个独立身份；
握手严格核对完整checkpoint、EEF20、`eef20_chunk_v1`与`action_dt=0.1`，不能因同属OpenWAM而互相替代。
四者均完整执行32步chunk，10Hz模型目标、scale1/factor5得到50Hz关节指令，
首次400子步、跨chunk100子步、1500模型步上限、1cm/3度IK残差及夹爪不插值。
Pi0.5保持joint14、完整50步chunk及原有控制配置。

网页5054本轮重载为PID1736795，部署时初选`scale2act_v2_all` step8330；
用户随后切换至`scale2act_v2_towel` step2760并自行启动评测。
本轮部署核验仅执行ping，五个服务的精确权重与family身份检查通过；
部署操作未主动发起额外推理或硬件rollout，任务效果仍待评测。
部署、资源与握手证据见
`<cache_dir>/four_scale2act_variants_20261117_131015/`
中的`plan.json`、`deployment.json`、`asset_audit.json`、`readiness.json`及`selection_applied.json`；
`selection_applied.json`记录部署初选，不能覆盖用户后续网页选择。
最终核验见`summary.json`、`connections.final.json`及`remote.final.json`。

远程 GPU 服务器的数据盘路径为 `/path/to/benchmark-data/`；
不要在该实例根盘创建同名 `/path/to/public-datasets` 目录代替数据盘。

`a800.deviceByModel` 记录当前五服务的物理GPU分配，见上表；旧模型映射保留用于历史条目。
模型选择会同时应用其 GPU；修改当前模型的 GPU 字段也会同步该模型的映射，
不会自动迁移已经驻留的进程。远端 launcher 通过 `CUDA_VISIBLE_DEVICES` 限定物理卡，
进程内显示 `cuda:0` 属于正常映射。无模型映射的旧配置继续沿用 `a800.device`。
远端模型以独立进程驻留，各自使用固定端口；本机 SSH 隧道只负责连接，
五个服务器可以同时在线，机器人 Client 每次只选择其中一个运行。

“刷新 Checkpoint”通过 SSH 扫描固定训练目录，列出已完整保存的权重、训练步数及中间权重标记。
网页不接受任意路径作为模型选择。远端不可达时显示缓存选项并注明未重新核验；
加载前必须再次验证远端权重、统计文件、模型源码及 Python 环境路径。
目录存在不表示每个 checkpoint 都经过推理或实机评测；推荐权重的已有验证情况单独显示。

后台在停止旧服务前完成 SSH/资产预检和本工具运行代码同步，预检失败保留原服务及配置。
有评测、Client、归位、录制或转换时拒绝切换；只停止本工具启动的进程。
“连接设置与路径”中可修改 SSH、密钥及 GPU；开启连接已有外部服务后，
也必须核对其实际 model_name、checkpoint、动作维度、动作块协议及时间间隔完全匹配，且不会停止外部服务。
该连接设置在重选模型和切换 Checkpoint 时保留；未授权时仍拒绝接管外部服务。
已允许连接外部服务时，本地映射缺失会先通过 SSH 核验远端驻留模型的完整身份；
匹配后只重建隧道，不重复加载权重。驻留服务核验不等同于确认磁盘权重仍可重启。
下拉选择尚未加载时不能启动 rollout，避免误用上一个模型。
“当前模型连接日志”按模型、Checkpoint 和每次启动隔离；重附着读取实际 SSH 输出文件，
旧混合日志不再冒充当前服务错误。纯隧道连接会明确标注不包含远端模型加载日志。
历史 π0.5 step2000 的备份路径为
`/path/to/benchmark-data/training/pi05_songling3_20261115/backup_checkpoints/step_002000`，
使用其本地 `assets/robomind_songling3/norm_stats.json`。
历史 FastWAM step2000 使用同一 bounded resume 训练目录的 `checkpoints/weights/step_002000.pt`。
这两项是历史选择记录；当前Pi0.5服务使用`pi05_songling3_20261115/checkpoints/15000`，FastWAM本轮没有驻留服务。

页面分别显示所选模型和实际服务。进程启动后仍需加载权重；收到匹配的握手前不会标为已核验。
推理服务加载成功、控制链路可用和完成叠毛巾任务是不同的验证阶段。
各模型接口的来源和已有结果见各 `tools/*_eval_server/README.md` 与
`evaluation/track4_real/DEPLOYMENT.md`。

HyVLA 通过握手要求客户端采集每相机6张真实历史图像，间隔20/30物理秒；
仅 episode 开始前的历史允许复制首帧。服务支持连续 action chunk，输出中去除当前帧槽0。
历史时间戳和采样误差写入 trace；放慢动作播放不会伪造或加速相机历史。
其他模型继续只读取当前三视角图像。

部署代码固定写入 GPU server 的
`/opt/roboquiz/runtime/baseline_eval_runtime`，不改 checkpoint 或训练源码。
接口为 `GET /api/models`、`POST /api/models/refresh` 和
`POST /api/models/select {modelId, checkpointId, start:true}`；写请求沿用网页 action token。
每条录制保存实际 checkpoint 和完整 Client 配置，后续切换不会改写历史记录。

网页仅预览主视角，保留布局叠加，最高 2 fps、最大 640×480、JPEG quality 65。
预览使用 `/live/front.jpg` 短请求，同一页面仅一个请求在途；画面不可见或标签页后台时暂停，
避免多路永久 MJPEG 在 VSCode/SSH 转发中积压。此限制仅用于网页显示，模型和录制仍使用原始三路相机。

松灵采用固定底盘评测协议 `songling_fixed_base_v1`：底盘由现场锁定，
`rosbag_eval.yaml` 不录制或要求 `/odom`、`/tracer_status`。三路 RGB、左右关节和实测 EE
位姿仍为必需数据，频率及数据有效性检查保留。每次启动会读取该配置并保存到评测包，
无需重启网页或底盘；这项录制配置不会发送底盘控制或使能命令。

若开始前归位失败且 client/录制从未启动，可用“排除未开始的评测”保留故障证据并归档，
无需编造评分；后端拒绝将有实际执行或录制数据的评测作为未开始记录排除。停止锁存仍需明确归位恢复。

- 检查并启动运控、相机等现有 ROS prerequisites；
- 通过 SSH 在 GPU server 启动所选 baseline 的 policy server，并建立本地端口映射；
- 按 T1/T2/T3 各自固定的 23 个 rollout 选择 layout 并完成复位；网页不再要求逐项填写 checklist，硬件、控制器和录制状态仍由后端校验；
- 每次先启动三视角/action/proprioception 录制，只调用一次 Songling client；
- T1 按钮任务选择 rollout 后自动填入播放顺序，无需人工填写；V1–V5 统一使用 `RGBR`，其余使用当前 rollout 的预设 sequence。
  录制与 Client 真实相机/策略握手就绪后才亮第一色。每色等待该色的原生推理回复，前面的 chunk 仅记录，最后切回黑屏后执行末色返回的完整 chunk。
  播放器由评测进程托管，client/录制结束或停止时自动关闭，命令和状态写入
  package manifest 与 `rgb_player.log`。
- client 自然退出后自动停止录制并保留证据，随后进入人工评分；
- 记录 subgoal、人工介入、碰撞、安全事件和急停事件时间戳；
- 点击“保存评分并归档”保存客观结果与 1 名 evaluator 的四项 1–3 分评分，随后自动生成本机完整性清单；
- 在 `~/roboquiz_recordings/` 形成可追溯的评测包。

归档成功后可手动启动下一轮，不自动执行机器人。若录制转换尚未完成等原因导致归档失败，
评分仍保留，页面明确提示重试“生成完整性清单”。尚未评分时可用“暂存待评分”保留记录并继续。

叠毛巾 T2 的子任务评分为 3 项：识别初始/恢复状态、第一折、第二折。
不计“重新观察并调整柔性状态”，Subgoal Progress 按完成项数除以 3 计算。
当前待评分记录和后续新评测均使用此口径，评分记录标注 `t2_three_subgoals_20261115`；
已归档评分和原始任务快照保留。

## 安全边界

1. 网页加载本身只做 ROS 只读订阅和状态查询，不会启动/停止机器人。
2. 复用当前 `127.0.0.1:5000` Data Collection Server；检测到已有采集时拒绝抢占。
3. 不提供“停止全部 ROS”按钮，也不会在退出时清理外部启动的 ROS/DCS 进程。
4. GPU server 和 client 仅停止本工具自己创建的进程组。
5. 不会自动重试 rollout；失败也保留录制并要求评分。每次使用当前部署的
   checkpoint，同一任务/布局/checkpoint 再次运行时自动增加 `attempt`。
6. “直接停止”立即终止本工具的 client，同时发起录制停止并尝试保持当前双臂/夹爪姿态，
   不执行自动复位。“复位后停止”先完成同样的停止与录制关闭，再回到训练均值初始位。
   两个按钮均立即提交请求，不弹出二次确认。
7. 直接停止若打断正在进行的复位，或保持动作失败，会锁存停止状态；“复位后停止”也可在
   已停止状态下明确恢复并归位。重启不自行清除锁存。这些是软件控制，**不能代替实体急停**。

仓库提供 `tools/agilex_eval_client/run.py`，支持 joint14 与 EEF20 的协议及
Piper 命令转换。CLI 默认 dry-run；当前网页配置已按用户要求改为
`--execute-actions --control-frequency 10`，由操作员点击启动正式评测。
π0.5 joint14 预设的模型动作间隔为 0.1 秒，关节块内 5 倍插值、
块间 20 个子步过渡，本机以最高 50 Hz 发送子目标；夹爪不插值，保持到原始模型动作点再更新。
2026-11-14 按操作员最新要求，T1/T2/T3 和所有 baseline 统一使用 1500 个模型步上限。
插值子目标不计入该上限；网页配置与服务端校验均限制为 1–1500。
所有 baseline 的网页预设都执行 server 返回的完整 action chunk；不会再自动加入
`--chunk-execution-steps`，因此不会丢弃 chunk 后缀。命令行仍可显式传入该参数进行单独的
receding-horizon 实验，但不属于网页正式评测协议。
执行面板显示所选任务的有效步数，全局配置表单不被任务覆盖值改写。
Piper 物理关节/夹爪边界、使能及故障检查仍生效。
归位起点使用现有 Piper 关节范围内的目标；实测零位略超界时，只允许在既有跟踪误差容差内
投影到边界，超出容差则在发布任何指令前拒绝。归位结果分别记录 `startFeedback`、
`startCommand` 和 `startCommandCorrections`，不修改实测反馈或训练初始位。

T1 RGB 播放器配置在 `~/.config/songling_eval_orchestrator/config.json` 的
`rgbController` 中：`enabled`、`blackLeadSec`、`postBlackSec`、`script`、`durationSec`、`startupDelaySec`、`monitor` 和
`required`。当前播放屏幕配置为 monitor `0`；仅 T1 开始时先显示纯黑，
T1 先显示 `blackLeadSec`（当前 1 秒）纯黑画面；这段前导不启动录制、不启动 Client。前导结束后启动录制和 Client；三相机新鲜帧、解码、状态读取与策略握手均通过 ready 屏障后才亮灯。
自然结束或 Client 失败时，序列结束后先保持 `postBlackSec`（当前 1 秒）纯黑，再关闭录制和黑屏窗口，确保录制尾部是黑屏；手动直接停止保持原停止边界。T2/T3 和网页空闲时不占用第二屏。
每色至少 2 秒，且等待当前颜色推理成功后才切下一色；这是 `per_color_inference_gated` 协议，实际亮灯时长会受推理耗时影响，与旧固定时长协议需区分汇总。观察期间保持机械臂初始位；前 N−1 个 chunk 原样留档但不执行，末色返回的 chunk 只在末黑和执行许可之后播放。正式动作阶段仍使用完整 chunk 和 1500 步上限。
Client 实时日志逐色显示图像采集、推理完成、记录步数及“未执行动作”；观察阶段执行计数保持 0。收到执行许可后显示 `phase=execute step=0/1500`，执行步数和执行耗时从此阶段开始，观察推理不扣减 1500 步额度；插值指令条数不等于模型步数。
独立相机订阅记录 `t1_observation_frames.jsonl`；逐色实际模型输入来源与完整回复记录到 `t1_observation_inferences.jsonl`；显示提交时间在 `rgb_display_events.jsonl`，同步身份与许可在 `t1_sync/`。显示事件表示 Tk 绘制提交，不代表测量到物理屏幕翻转。图像采集、模型消费与跨色记忆分别标记：单帧模型逐色推理不自动获得记忆，HyVLA 仍使用原生 6 帧、20/30 秒间隔的约 3.33 秒历史窗口。instruction 不包含灯序列答案。
Client/播放器退出、超时、取消或会话身份错误都不能放行动作。`required=true` 时播放器无法打开会阻断该 T1 rollout。
T2/T3 不启动 RGB 播放器。

T1 子任务评分仅保留四个按钮结果，不再计“完成观察阶段且未提前按键”。旧 task 快照仍可追溯；已评分记录通过 `revise_t1_scores.py` 备份原评分和完整性清单，按 `t1_button_subgoals_20261116` 重算子任务分子/分母，Task Success、人工评分和实测轨迹指标不变。

使用模型目录时，动作接口由 Baseline 自动配置，相关高级字段只读。
旧版未使用模型目录的配置可在“系统准备 → Client 与固定评测协议配置 → 动作接口 / Action interface”选择，
也可点击执行模式旁的“修改动作接口”直接定位。本仓库的 Agilex Client 选择 `joint/eef/auto`
时会同步实际 `--action-interface` 参数；仅写入 profile 的旧行为已修复。保存不会自动切换服务器
或启动机器人。EE 的本机插值要求服务支持 `eef20_chunk_v1`，位置线性、姿态 SLERP、夹爪不插值。
自定义 Client 的参数不会被该控件自动重写。
网页明确显示执行模式，client 日志显示步数进度。

## 启动

```bash
cd evaluation/track4_real/client/tools/songling_eval_orchestrator
./start.sh
```

访问：

- 本机：<http://127.0.0.1:5054>
- SSH 映射：`ssh -L 5054:127.0.0.1:5054 agilex@<songling-ip>`

默认只监听 loopback，避免局域网内其他主机访问运控按钮。确有隔离网络和额外
访问控制时才使用 `--host 0.0.0.0`。页面不会影响当前 5050、5052、5053
或 5000 服务。开发时可禁用 ROS：

```bash
./start.sh --no-ros
```

## 首次固定配置（旧版手动部署入口）

松灵推荐使用上方模型选择器；下面保留旧版部署及自定义 Client 的配置说明。

在“系统准备 → Client 与固定评测协议配置”填写：

### GPU server

- SSH：`user@host`
- SSH port：按 server 实际入口填写，例如 `<ssh_port>`
- 本机私钥路径
- GPU 服务器上的 `roboquiz` / `XPolicyLab` 运行目录
- checkpoint 目录
- GPU、远端端口和本地映射端口

后端实际执行等价于：

```bash
ssh -i <key> -L <local>:127.0.0.1:<remote> user@host \
  'cd <repo> && exec bash scripts/deploy.sh --ckpt-dir <checkpoint> --device <gpu> --port <remote>'
```

参数由 argv 和 shell quoting 构造，不接受网页输入任意 shell 命令。

### Songling client

填写真实 client 的 Python/可执行文件、工作目录和参数模板。仓库内的
Agilex 双模式适配器位于 `tools/agilex_eval_client/run.py`，默认 dry-run；
只有完成 Piper 控制节点、坐标系、限位和单步检查后才加入
`--execute-actions`。参数模板支持：

```text
{server_url} {instruction} {prompt} {episode_horizon} {recording_dir}
{task_id} {rollout} {rollout_code} {model_id} {layout_id}
```

同时固定并填写 camera history、control frequency、action chunk rule、
episode horizon、safety threshold 和 action interface。缺一项时不允许开始。
每个 episode 开始前，后端会对 policy server 执行 WebSocket `ping` 和
`reset`。当前 Agilex 默认固定为：

- `episodeHorizon=500`、`maxEpisodeSteps=500`：参考 RoboDojo `fold_clothes` 的 `step_lim=500`；
- `controlFrequencyHz=10`：来自 GPU server 端 `configs/robots/piper_client.yaml`；
- `num_frames=33`，因此每个 server action chunk 为 32 步；`inference_horizon=null` 表示消费完整 chunk；
- checkpoint 没有物理碰撞/关节限位阈值，`safetyThreshold` 只记录 fail-closed profile；真实执行仍需经过 Piper 限位和单步验证。

## 归档、上传和模型切换

EE joint-IK 的位置近似容差默认 5 mm，旋转容差 3°。临时按模型调整位置容差时，
在本机配置中设置 `client.eefIkPositionToleranceMByModel`。当前按用户要求统一网页全部 EE 模型：
`{"hyvla": 0.01, "openwam": 0.01, "xvla": 0.01}`，
然后重新应用该模型选择。网页生成 `--eef-ik-max-position-error-m 0.01`，
Client 日志、profile 和 IK trace 记录实际容差；其余模型继续用各自默认值。
把该值恢复为 `0.005` 并重新应用即可撤销。该设置不修改关节范围、归位姿态、
模型原始输出、3° 旋转容差或整块执行规则。

评分归档后，RECORDINGS 面板支持勾选 finalized package，上传到显式填写的 GPU server
远端 `eval_recordings/` 目录，或删除本机 package。上传使用 rsync over SSH，
不会写入 checkpoint。每条 package 的“查看 trace”只读取 `client_trace.jsonl`
和 raw 文件清单，不会向机器人发布动作。

评测录制配置设为 `mcap.upload_after_convert: false`，转换成功后只保存本机文件，
不会触发采集服务原有的生产平台上传；上传到 GPU server 仍由网页勾选 package 后执行。

GPU server 面板的“切换模型并重启”会在无 rollout、无录制和无 MCAP 转换时停止当前由本工具
启动的 server，更新 checkpoint 后重新部署；它不是热加载，也不会停止外部管理的 server。

## 评测流程

1. **系统准备**：确认 DCS、双臂、三路相机和 GPU server policy 全部在线。
   初始位使用本任务训练数据首帧均值，不需要手动保存机器人姿态。
2. **布局复位**：选择 T1/T2/T3、评测方案和 rollout；加载 5052 工具保存的
   layout；核对网页显示的 Prompt、必要材料和 setting；以 50% 透明度叠加
   reset camera；网页不再显示逐项 reset checklist，但后端仍校验必要的硬件、控制器和录制状态。
3. **执行与记录**：点击开始后检查并 reset policy → 到达训练均值初始位 → rosbag start →
   单次 client start。到位过程在录制之外。“直接停止”只结束 client 与录制；
   “复位后停止”在确认录制关闭后才复位。自然完成仍按配置在停录后自动归位。
   前后复位均不包含在正式录制中，不对原始证据作破坏性裁剪。
4. **评分归档**：填写 Task Success、逐项 Subgoal、Recovery Success、
   collision/safety/intervention/retry，以及 1 名 evaluator 的四项 1–3 分；
   最后生成完整性清单。

`armMotion` 保存初始位、前后自动归位开关与归位参数。归位先确认反馈连续稳定，再以 20 Hz
按 Piper LAW_real 的固定起点 smoothstep 轨迹推进，并对相邻命令再限速；
轨迹时长补偿 smoothstep 的 1.5 倍峰值导数，夹爪与关节分别计算。反馈不能重新设定轨迹起点。最大关节目标推进速度
0.15 rad/s、夹爪 0.01 m/s，并检查反馈新鲜度、超时和稳定到位。
相对上一条命令的跟踪偏差默认上限为 0.05 rad / 0.005 m，超限中止归位。
夹爪命令仍严格要求 [0, 0.08] m。实测闭合附近的固定 `[-0.001, 0)` m
反馈容差仅把控制使用值置为0；原始CAN/ROS读数仍保留，健康信息分别报告
`metres`、`controlMetres`、`zeroCorrectionMetres`，不改写录制的原始测量。
这属于有界的软件反馈处理，不是硬件零点标定，也不改变模型目标范围。
例如负0.3mm可按闭合反馈处理，负7.2mm仍拒绝；NaN、超出80mm、反馈过期、
失能或电机故障仍会拦截。错误信息区分反馈过期与具体夹爪范围异常。
异常结果保存原始反馈、最后实际命令和命令计数。失败后只重复本次最后发出的目标，
不以异常后的姿态重设保持位置；本次未发布命令时不自动补发 hold。
归位/保持之后，后台持续 20 Hz 重发固定目标，启动 policy client 前先撤销该发布者，
避免两套控制同时发令。关闭浏览器不影响后台保持；评测服务退出会结束后台发布。
该流程不发送电机使能/失能，不等于硬件抱闸；`stoppedConfirmedAt` 是一次反馈确认时间，
`holdingAtTarget` 仅表示当前反馈是否在目标容差内。
policy client 停止后重新取保持位置时，还会检查最近反馈历史和新到帧，拒绝突然归零等跳变。
部分机械臂发布成功而另一侧失败会记入 `partialCommand`，不伪称完全没有发送。
本机生产配置启用 `requireDriverHealth=true`：驱动通过 `/can_left/health_status` 和
`/can_right/health_status` 每秒10次报告原始CAN逐电机使能、故障和时间戳。
每次发令都要求真实使能、完整新鲜反馈和driver许可；失能、过期或断联会中止输出。
后台保持在驱动断联后永久取消该次目标，不因重连自动恢复。
驱动 `/can_left|right/enable_verified` 仅确认已经使能的电机并更新软件许可，
返回 `commandsSent=false`；它不负责对失能机械臂发送使能/归零/标定指令。
完整初始化必须先确认控制模式前提，再有真实使能确认，最后取稳定起点、归位、开始录制和client。
`auto_enable=false` 可以在机械臂已经使能时恢复ROS连接，避免重复使能引起夹爪目标变化。
它不提供避障规划。初始位、前后归位结果和录制关闭时间记录在 manifest/events；
自动归位不自动勾选模型 subgoal，也不计为模型完成任务。

本机两臂固件实测为 `S-V1.8-2`。官方已说明旧固件不能直接从 MIT/示教切回位置速度模式；
`EnableArm` 只恢复电机使能，不清除这个内部模式状态。主臂联动曾发送 MIT `0xAD` 时，
即使随后拔线、状态码正常，也不能立即发送普通 joint 或 EEF 位置指令。
依据：[官方兼容性说明](https://github.com/agilexrobotics/pyAgxArm/issues/17)、
[官方恢复示例](https://github.com/agilexrobotics/piper_sdk/blob/master/piper_sdk/demo/V2/piper_ctrl_reset.py)。
两个官方 issue 对 1.8-5 的修复边界表述不同；1.8-2 明确受影响，不根据边界猜测升级版本。

`prepare_piper_position_mode.py` 是独立的显式恢复工具，默认只读；它不由网页归位自动调用。
执行硬件恢复前必须确认双臂均已稳妥承托、失力不会坠落或碰撞，主臂联动线断开，
并停止 client/home/hold。恢复会发送硬件 reset，**会短暂失去电机力矩**，不等于任务归位。
工具恢复后还需验证新反馈、真实使能及 driver 许可；恢复成功也不代表归位或模型评测已经通过。
驱动在模式状态未知、重新观察到 MIT、主控故障或反馈不完整时拒绝 joint 和 EEF 命令；
不会通过自动 reset、清零或重新使能来掩盖故障。

按任务的训练均值通过 `armMotion.homePoseByTask` 配置：

- `T1`：`presets/songling_t1_training_initial_mean_20261117.json` 的 `homePose`，500条。
- `T2`：保留原已验证 `presets/songling_t2_training_initial_mean.json` 的 `homePose`，500条；
  不以新统计报告覆盖原现场目标。
- `T3`：`presets/songling_t3_training_initial_mean_20261117.json` 的 `homePose`，500条。

非空映射必须有本次任务且 `homePose.taskId` 一致，缺失时拒绝启动或归位，
不会回退到全局T2姿态。开始时冻结所选home到本次manifest；自然结束、停止后再次归位
都使用该快照，后续修改配置或网页任务不会改变未归档评测的返回目标。
闲置或当前记录已finalized时，网页标签及独立归位使用网页所选任务；
独立归位API须提交 `taskId`。映射为空的旧配置继续兼容单一 `homePose`。

各报告由 `build_training_home.py` 从训练manifest限定的Agilex本任务episode中，
逐条读取 `frame_index=0, timestamp=0` 的原始puppet关节/夹爪观测并等权平均。
关节为弧度、夹爪为米，不平均EEF旋转，也不使用动作或全轨迹归一化统计；
报告记录数据来源、episode IDs、哈希和统计。上述代码及preset说明不表示已重载运行服务。

停止请求发出时间与录制关闭确认时间分别记录为 `evaluationEndAt` / `stopRequestedAt`
和 `closedConfirmedAt`。ROS/HTTP 停止存在延迟，原 bag 可能有少量停止后的尾帧；
系统不会把“接口返回时刻”伪称为精确到帧的点击截止时刻。复位一定发生在录制关闭之后。

运行中的手动“复位后停止”使用后台收尾：先终止 Client 并请求停止录制，HTTP 返回已受理，
网页继续显示关闭录制、归位、整理指标三个阶段；返回已受理不表示归位已经完成。
离线指标在归位后计算，避免解码录制数据拖延复位。正在停止的 session 继续阻止新评测和模型切换。
归位速度由 `armMotion.publishHz`、`maxJointSpeedRadSec`、`maxGripperSpeedMsec` 控制；
当前本机配置为 50 Hz、0.25 rad/s、0.01 m/s，保留 smoothstep、到位确认与持续保持。

每个任务固定：

- 实际评测 ID：5
- Visual / Object OOD：5
- Semantic OOD：5
- Behavioral OOD：5
- Failure Recover：3

不要求 Model A/B/C 交替运行，也不需要手填模型标签。网页显示当前 server
checkpoint，新评测按启动 server 时记录的 checkpoint 标识保存。历史包保留原始
模型标签及 server 配置快照；同一模型可再次评测同一布局，attempt 自动递增。

## 录制内容

`rosbag_eval.yaml` 记录当前评测实际使用的观察数据，包含：

- front / left wrist / right wrist RGB；
- `/puppet/joint_left`、`/puppet/joint_right`（proprioception）；
- 双臂实测末端 pose。固定底盘不录制 odom 和 tracer status，也不因缺少它们判定录制失败。

模型输出 action、输入 state、instruction、执行标志和每步时间写入
`client_trace.jsonl`。遥操作 master 话题与模型不用的深度流不作为评测录制要求，
避免 dry-run / EEF 模式因没有主臂命令，或深度流低于 RGB 帧率而无法转换。

每个 package 中的录制配置会把三路相机和双臂 proprioception topic 替换为
网页当前保存的配置，避免网页健康检查与实际录制使用不同 topic。

与日常配置不同，评测配置使用 `validation_failure.action: keep`，验证失败时
也保留证据；成功转换 MCAP 后同样保留原始 bag。

评测使用 `validation.zero_joint_check_scope: entire_episode`：允许开始处于零位，
每路关节话题整段至少要有一个有限非零样本；全程零值、缺消息、空位置和非有限数仍失败。
bag 与 MCAP 使用相同检查。训练采集 profile 默认仍是原先的前 10 条严格检查。

## 评测包

```text
~/roboquiz_recordings/<timestamp>_<task>_<rollout>_<model>_a<attempt>/
├── manifest.json
├── reset.json
├── events.jsonl
├── score.json
├── metrics.json
├── server_config.json
├── recording_config.yaml
├── client.log
├── package_index.json
├── layout/
└── raw/
    └── <episode files and MCAP>
```

`package_index.json` 会校验 client 确实启动、server 配置快照、client 日志、
三张 layout 快照、录制验证结果及 MCAP 转换结果，并以流式读取方式为包括大体积 MCAP
在内的每个证据文件计算 SHA-256。归档期间状态为 `finalizing`；只有完整性
清单和最终 manifest 都原子写入后才会变为 `finalized`。

`metrics.json` 只计算真机证据支持的指标：从录制的
`/puppet/end_pose_left/right` 实测 EE 位姿计算双臂路径长度、末端位移、SPARC、
采样时长和时间间隔质量。时间源标为 ROS publish/header time；模型 action 和
插值 command 不会被当作实测 EE 位姿。真机目前没有仿真的目标选择、抓取/掉落、
子任务事件或真机 reference trajectory 的指标不纳入当前 `real_robot_v1` 自动输出；
后续只有在补齐对应证据后才会单独启用。

真机结果不把任务成功、Subgoal Progress、人工评分和运动学指标未经定义地相加为
单一总分；它们分别保存在 `score.json` 与 `metrics.json`，网页评分区同时显示。

配置保存在：

```text
~/.config/songling_eval_orchestrator/config.json
```

默认 reset 画面暂时复用 front camera，网页会持续显示警告。接入独立 fixed
reset camera 后，在配置中改 `cameras.reset` 并将
`cameras.resetCameraIndependent` 设为 `true`，然后重启本工具。每个
rollout 生成的 `recording_config.yaml` 会自动把该独立 reset topic 加入
录制。
