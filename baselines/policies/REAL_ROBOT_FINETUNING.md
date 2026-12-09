# Track 4 Real-Robot Fine-Tuning & Server Contract Guide

This document covers end-to-end real-robot fine-tuning on the public **RoboQuiz** `data/real_train` dataset (`68.74 GB` across 3 embodiment directories and 22 tasks on [Hugging Face](https://huggingface.co/datasets/roboquiz/roboquiz) and [ModelScope](https://modelscope.cn/datasets/roboquiz/roboquiz)) and local WebSocket contract verification before submitting to [Track 4 Hosted Evaluation](../../evaluation/track4_real/README.md).

---

## 1. Download `data/real_train`

```bash
# Full real-robot training release (22 task datasets across Agilex & Tianyi):
python3 scripts/download_data.py --source auto --components real_train

# Minimal subset for fast iteration or smoke testing (example: button task T1_ID1):
python3 scripts/download_data.py --source modelscope --components real_train --tasks T1_ID1
```

Export the printed root path (default `./data/real_train`):

```bash
export ROBOQUIZ_REAL_TRAIN_DATA_ROOT="$PWD/data/real_train"
```

---

## 2. Provision Upstream Source & Real-Robot Patches

All 6 real-robot policy stacks use `baselines/setup_baseline.sh` (pinned upstream commits + additive `real_upstream.patch`, keeping Track 3 simulation patches intact):

```bash
for b in pi05 fastwam hyvla xvla openwam lingbot_vla; do
  bash baselines/setup_baseline.sh "$b"
done
```

---

## 3. Materialize Resolved Manifests & Bundled Statistics

Run `prepare_real_train.py` to resolve the bundled sanitized splits (`songling3` 1500 train / 194 val across 12 Agilex tasks; `button_only` 500 train / 79 val; `all22` 2500 train / 373 val across all 22 Agilex + Tianyi datasets), generate `xvla_meta/{train,validation}.json`, and copy precomputed training normalization stats:

```bash
python3 baselines/policies/common/prepare_real_train.py \
  --data-root "$ROBOQUIZ_REAL_TRAIN_DATA_ROOT" \
  --split songling3 \
  --output-dir ./data/real_train_prepared

# Subset example when only T1_ID1 was downloaded:
python3 baselines/policies/common/prepare_real_train.py \
  --data-root "$ROBOQUIZ_REAL_TRAIN_DATA_ROOT" \
  --split button_only \
  --tasks T1_ID1 \
  --allow-partial \
  --output-dir ./data/real_train_prepared
```

---

## 4. Supported Policy Recipes (`train_real.sh`)

Every policy exposes a portable launcher under `baselines/policies/<policy>/train_real.sh` with `--dry-run` support:

| Policy | Launcher | Base Pretrained Asset Env Var | Action Interface | Evaluation Server Adapter |
| --- | --- | --- | --- | --- |
| **Pi0.5** | `baselines/policies/pi05/train_real.sh` | `OPENPI_BASE_PARAMS_PATH` | `joint14` (`joint14_chunk_v1`) | [`pi05_eval_server`](../../evaluation/track4_real/client/tools/pi05_eval_server/README.md) |
| **FastWAM** | `baselines/policies/fastwam/train_real.sh` | `DIFFSYNTH_MODEL_BASE_PATH` | `joint14` | [`fastwam_eval_server`](../../evaluation/track4_real/client/tools/fastwam_eval_server/README.md) |
| **LingBot-VLA** | `baselines/policies/lingbot_vla/train_real.sh` | `LINGBOT_VLA_MODEL_PATH`, `LINGBOT_VLA_TOKENIZER_PATH` | `joint14` | [`lingbot_eval_server`](../../evaluation/track4_real/client/tools/lingbot_eval_server/README.md) |
| **Hy-VLA (0.5B)** | `baselines/policies/hyvla/train_real.sh` | `HYVLA_PRETRAIN_PATH` | `eef20` (`rgb_time_history_v1` 6-frame) | [`hyvla_eval_server`](../../evaluation/track4_real/client/tools/hyvla_eval_server/README.md) |
| **OpenWAM** | `baselines/policies/openwam/train_real.sh` | `OPENWAM_FINETUNE_CKPT_PATH` | `eef20` (`eef20_chunk_v1`) | [`openwam_eval_server`](../../evaluation/track4_real/client/tools/openwam_eval_server/README.md) |
| **X-VLA** | `baselines/policies/xvla/train_real.sh` | `XVLA_MODEL_PATH` | `eef20` (`eef20_chunk_v1`) | [`xvla_eval_server`](../../evaluation/track4_real/client/tools/xvla_eval_server/adapter.py) |

Example (`X-VLA`):

```bash
export ROBOQUIZ_PREPARED_DIR="$PWD/data/real_train_prepared"
export XVLA_MODEL_PATH="$PWD/ckpt/X-VLA-Pt"
bash baselines/policies/xvla/train_real.sh --dry-run
bash baselines/policies/xvla/train_real.sh
```

---

## 5. Verify WebSocket Server Contract Locally

After training completes, launch your chosen `evaluation/track4_real/client/tools/*_eval_server/server.py` and run `verify_server_contract.py` to confirm `ping` -> `reset` -> `obs` chunk compatibility before submitting:

```bash
# Built-in offline mock check (no GPU or server process needed):
python3 evaluation/track4_real/verify_server_contract.py --offline

# Against a live server (use --interface joint14 for pi05/fastwam/lingbot_vla, eef20 for xvla/openwam/hyvla):
python3 evaluation/track4_real/verify_server_contract.py \
  --ws-url ws://127.0.0.1:8850 \
  --interface eef20
```

Expected marker on success: `TRACK4_SERVER_CONTRACT_PASS`.
