# IRASim 三视角训练与推理交接包

本包于 2026-11-13 在原服务器删除后重建。可用于继续开发和重新训练，**不包含已删除的微调权重、训练数据、训练归一化数值或历史训练状态**，不能直接复现原 30 万步权重。

## 当前实现

同一套 IRASim Frame-Ada 权重在三种相机视频上混合训练，各相机的视频窗口分别作为训练样本：

| 输出名 | LeRobot 视频字段 |
|---|---|
| head | observation.images.cam_high |
| left_wrist | observation.images.cam_left_wrist |
| right_wrist | observation.images.cam_right_wrist |

推理读取每个相机的真实首帧，使用相同的 EE20 动作序列，分别连续预测完整 episode。每条相机流维护独立 latent 状态，窗口之间只传递生成的末帧，不重新注入真实图像。最终输出三个 MP4，每个 320×256、25 FPS。

这是**共享权重的三路预测**，没有跨视角 attention、几何约束或联合去噪。三个画面不保证严格空间一致。文字指令保留在元数据里，IRASim 不消费文字。此包尚未完成真实数据、GPU 多卡训练及三视角生成质量验收；CPU 检查结果见 VALIDATION.json。

## 文件与来源

- `recovered/`：从本地会话记录提取的原 head 数据准备、数据集、推理代码及编码片段。保留历史绝对路径，仅供核对，不作为运行入口。原 `train_unibench.py` 未找到完整源文件。
- `vendor/IRASim/`：官方源码，commit 记录在 PROVENANCE.json。ZIP 仅收录本包使用的模型、diffusion、采样 pipeline、scheduler、官方 README 和许可证；不收录无关示例。仅对 models/__init__.py 的可选 baseline import 做延迟加载，差异见 vendor_patch.diff。
- `common.py`：20D 动作模型适配、归一化、视频 PTS 读取。
- `prepare.py`：准备三视角 manifest 和动作数组；训练/验证 split 必须按物理 episode 隔离。
- `encode.py`：按 episode、camera 分目录缓存 SDXL VAE latent。
- `data.py`：三视角窗口采样，动作对齐与历史 head 代码一致。
- `train.py`：新补写的 FP32、DDP、梯度累积、EMA、逐视角验证和 checkpoint 恢复。
- `export.py`：去掉优化器/RNG，导出可用 weights_only=True 读取的推理权重。
- `infer.py`：三视角独立连续预测，支持 torchrun 分配 episode。
- `configs/threeview.yaml`：从历史配置重建的默认训练参数。
- `tests/`：合成数据与模型接口测试。
- `requirements.txt`：重新选定的兼容版本，不是已删除服务器的环境锁文件。

## 原 head 训练信息

历史记录：IRASim-XL/2、Frame-Ada、EE20、16 帧、256×320、FP32；AdamW，LR 1e-4、weight decay 0、clip 0.1、梯度累积 2、EMA 0.9999，训练至 300000 步。曾导出 240000/300000 步权重，evaluation24 的 600 条 head episode 推理曾完成。这些模型及输出文件无法由聊天记录恢复。

动作合同：规范导出已修正 RGB latency，`action[t]` 对应 `RGB[t+1]`。16 帧窗口从帧 s 开始，读取原动作行 s..s+14（代码的 aligned 动作行 s+1..s+15）。xyz/gripper 维度 `[0,1,2,9,10,11,12,19]` 使用训练集 q01/q99 做不裁剪的仿射归一化，其余 rotation6D 不变。禁止用评估集重新拟合归一化。

三视角会使视频帧量和样本数约变为三倍。同样的 30 万 optimizer step 不代表每个视角获得原 head 的训练量；应根据每个相机的验证损失和视频质量调整预算。

## 准备环境

建议 Python 3.11、NVIDIA A800 80GB 或相近显存。按机器驱动选择 PyTorch CUDA wheel；下面是 CUDA 12.1 示例：

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

须另外准备：

1. 原 clean2400 LeRobot v3 数据，包含三个视频字段。
2. 原 `policy_acwm_mix24_clean2400_group90_10_instruction_20261029_v1` 中的 `train_members.jsonl`、`val_members.jsonl`、`normalization_stats.json`。前两者应包含 episode_index、physical_group、frames、task；历史成员还包含 parquet_sha256。
3. SDXL VAE，目录形式为 `SDXL/vae/config.json` 和 VAE 权重。
4. 官方 Bridge Frame-Ada 预训练 checkpoint，或另行保存的 20D IRASim checkpoint。官方数据及权重获取入口：https://github.com/bytedance/IRASim 。本包不自动下载大型模型或数据。

若 split 和归一化文件也已丢失，需要依据可靠物理 episode 身份重建分组 split，并只用训练组重新计算统计；这将构成新的实验，不能宣称沿用了历史 split 或统计。本包不会推测这些缺失数值。

## 运行训练

从本包根目录执行，替换以下路径：

```bash
DATA=/path/to/policy_mix24_clean2400_sdk_ee20_25hz_instruction_20261029_v2
SPLIT=/path/to/policy_acwm_mix24_clean2400_group90_10_instruction_20261029_v1
VAE=/path/to/SDXL

python prepare.py --data "$DATA" --split "$SPLIT" \
  --stats "$SPLIT/normalization_stats.json" --output work/prepared_train

torchrun --standalone --nproc_per_node=4 encode.py \
  --prepared work/prepared_train --cache work/latents_train --vae "$VAE"

# 先做两步 GPU smoke。正式训练使用不同输出目录。
torchrun --standalone --nproc_per_node=4 train.py \
  --config configs/threeview.yaml --prepared work/prepared_train --cache work/latents_train \
  --init /path/to/bridge_frame_ada.pt --output work/smoke --steps 2

torchrun --standalone --nproc_per_node=4 train.py \
  --config configs/threeview.yaml --prepared work/prepared_train --cache work/latents_train \
  --init /path/to/bridge_frame_ada.pt --output work/training
```

从官方 7D checkpoint 初始化时，仅允许 `embed_state.fc1.weight` 的 7→20 输入形状不匹配，该矩阵重新初始化，其余参数必须匹配；加载报告记录到 initialization.json。若明确要从零训练，用 `--from-scratch` 替代 `--init`。

继续训练：

```bash
torchrun --standalone --nproc_per_node=4 train.py \
  --config configs/threeview.yaml --prepared work/prepared_train --cache work/latents_train \
  --resume work/training/0100000.pt --output work/training
```

训练 checkpoint 保存 model、ema、AdamW、step、epoch、下一个 batch 位置和各 rank 的 RNG。恢复要求相同数据/cache、配置、GPU 数、batch size 和累积步数；max_train_steps 可以增加。checkpoint 每 10000 步保存，默认保留最近两份，末步也保存。训练 checkpoint 含 Python/NumPy RNG，只加载可信来源。

latent 缓存与 manifest/VAE 指纹绑定；切换相机、数据或 VAE 必须另建缓存，不能使用原 head 缓存代替腕部 latent。对新机器重新准备 manifest 和编码最稳妥，manifest 里的数据路径是绝对路径。

## 三视角推理

```bash
python export.py --checkpoint work/training/0300000.pt --output work/inference_0300000.pt

EVAL=/path/to/evaluation24_sdk_ee20_25hz_episode_mp4_instruction_20261029_v3
python prepare.py --evaluation --data "$EVAL" \
  --stats "$SPLIT/normalization_stats.json" --output work/prepared_eval

# 首先预测一个 episode 的 16 帧，验证三路输出。
python infer.py --prepared work/prepared_eval --checkpoint work/inference_0300000.pt \
  --vae "$VAE" --output work/infer_smoke \
  --episode build_tower/id/episode_000000 --frames 16

# 完整 600 episodes × 3 cameras = 1800 MP4。
torchrun --standalone --nproc_per_node=4 infer.py \
  --prepared work/prepared_eval --checkpoint work/inference_0300000.pt \
  --vae "$VAE" --output work/evaluation_threeview
```

推理默认 PNDM 50 步、guidance 1，最终不足 15 个动作的窗口重复最后有效动作，输出裁剪为原 episode 长度。任何内部无效动作都会被拒绝，不静默跨越。输出是 `任务/子集/episode_xxxxxx/{head,left_wrist,right_wrist}.mp4` 和对应 JSON；JSON 在视频完整解码检查后写入。重新执行会跳过同一配置下已完成视频，未完成的相机流从头重跑。`.partial.mp4` 表示尚未完成。

原 REC qualification、diagnostic 标签和物理 replay 限制仍适用。生成视频不能直接计为仿真器任务成功，三个视角也不增加独立物理 episode 数。

## 验证与打包

```bash
python -m unittest discover -s tests -v
python package.py
```

package.py 生成相邻的 ZIP 和 SHA256 清单，不包含 `.git`、缓存、训练产物或虚拟环境。移交前应在目标 GPU 上完成两步训练、保存恢复、三路 16 帧推理及真实数据目视检查。
