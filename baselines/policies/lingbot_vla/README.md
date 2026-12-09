# LingBot-VLA Real-Robot Baseline

Provisions the pinned `LingBot_VLA` source tree via `baselines/setup_baseline.sh lingbot_vla` and applies `real_upstream.patch` for RoboMIND v3 real-robot LeRobot data loading.

## Setup & Training

```bash
bash baselines/setup_baseline.sh lingbot_vla
python3 baselines/policies/common/prepare_real_train.py \
  --data-root ./data/real_train \
  --output-dir ./data/real_train_prepared

export LINGBOT_VLA_MODEL_PATH=./ckpt/lingbot_vla
export LINGBOT_VLA_TOKENIZER_PATH=./ckpt/qwen25_vl_3b
bash baselines/policies/lingbot_vla/train_real.sh --dry-run
bash baselines/policies/lingbot_vla/train_real.sh
```

See [REAL_ROBOT_FINETUNING.md](../REAL_ROBOT_FINETUNING.md) for the full Track 4 training and WebSocket evaluation workflow.
