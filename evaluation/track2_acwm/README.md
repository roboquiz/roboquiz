# T2 · Physical Foresight

Offline evaluation suite for RoboQuiz Track 2 (600 shared simulation cases aligned on a 0.16 s grid):
- **Video Quality** (`acwm_phys.py`, `openloop_ab.py`, `perceptual.py`): PSNR, SSIM, Motion-weighted MSE (M-MSE), Motion Smoothness.
- **Feature Consistency** (`jedi.py`, `perceptual.py`): V-JEPA polynomial-kernel MMD similarity and DINO+RAFT motion-gated Subject Consistency.
- **Action Following** (`action_following_v2.py`, `anypos_v2/`, `anypos_frozen_loader_v1.py`): Dual-arm 3D position (mm) and 6D rotation (deg) errors via the frozen AnyPos visual pose reader.

## Setup Frozen Reader & AnyPos Code

Download the frozen AnyPos checkpoint (`ckpt/track2_acwm/anypos_clean2400_v5/final.pt`, SHA-256 `1632a7bc566ffedc1c8c5615aa51c814c2a89d8933068bcb8daa5cb7dd5af9f9`) and provision the pinned AnyPos reader:

```bash
python3 scripts/download_data.py --source auto --components ckpt_track2
bash baselines/setup_baseline.sh anypos_reader
export ROBOQUIZ_EVAL_DATA_ROOT="$(pwd)/data/roboquiz/data/eval"
export ROBOQUIZ_ANYPOS_CKPT="$(pwd)/data/roboquiz/ckpt/track2_acwm/anypos_clean2400_v5/final.pt"
```

## Train and evaluate from the repository root

The [unified launcher](../../README.md#t2--physical-foresight) uses the [IRASim recipe](../../baselines/acwm/irasim/README.md) for training and forecasting. Use `t2 run` for the full pipeline, `t2 train` to export weights, or `t2 eval --pred-dir ...` to score predictions from another model. To try IRASim on a subset, download `eval` with `--tasks build_tower` and pass `--task build_tower` to `t2 eval --checkpoint ... --vae ...`. Reports show case and camera coverage; pass `--require-full` to enforce the 600-case, three-view protocol.

## Run Unified Offline Evaluation CLI

Evaluate world-model prediction MP4s (`<pred_dir>/<task>/<family>/episode_XXXXXX/{head,left_wrist,right_wrist}.mp4`) on the standardized 0.16 s (`stride=4` at 25 Hz) grid:

```bash
PYTHONPATH=evaluation/track2_acwm/src python3 -m acwm_eval.evaluate_cli \
  --pred-dir work/evaluation_threeview \
  --eval-data-root "$ROBOQUIZ_EVAL_DATA_ROOT" \
  --anypos-ckpt "$ROBOQUIZ_ANYPOS_CKPT" \
  --output work/track2_metrics/metrics_summary.json
```

Pass `--skip-anypos` to compute pixel metrics (PSNR / SSIM / M-MSE / temporal delta) only without loading PyTorch/AnyPos.

## CPU Contract Tests

```bash
PYTHONPATH=evaluation/track2_acwm/src pytest evaluation/track2_acwm/tests -q
```
