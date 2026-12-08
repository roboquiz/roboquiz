# Track 2: Action-Conditioned World Model (ACWM) Evaluation

Offline evaluation suite for RoboQuiz Track 2 (600 shared simulation cases aligned on a 0.16 s grid):
- **Video Quality** (`acwm_phys.py`, `perceptual.py`): PSNR, SSIM, Motion-weighted MSE (M-MSE), Motion Smoothness.
- **Feature Consistency** (`jedi.py`, `perceptual.py`): V-JEPA polynomial-kernel MMD similarity and DINO+RAFT motion-gated Subject Consistency.
- **Action Following** (`action_following_v2.py`, `anypos_v2/`): Dual-arm 3D position (mm) and 6D rotation (deg) errors via the frozen AnyPos visual pose reader.

Set `ROBOQUIZ_EVAL_DATA_ROOT` (`ROBOEXAM_EVAL_DATA_ROOT` alias supported), `ROBOQUIZ_ANYPOS_CKPT`, `ROBOQUIZ_ANYPOS_REPO`, and `ROBOQUIZ_DINOV2_DIR` as needed before running evaluation. Run CPU contract tests with:

```bash
PYTHONPATH=evaluation/track2_acwm/src pytest evaluation/track2_acwm/tests -q
```
