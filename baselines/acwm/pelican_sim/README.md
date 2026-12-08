# Pelican-Sim 1.0 ACWM Adaptation

- **Upstream**: `https://github.com/ZouShilong1024/Pelican-Sim1.0`
- **RoboExam Paper Settings**:
  - Track 2 offline evaluation: 78,000-step EMA checkpoint (`12.5 Hz` scoring videos, subsampled to the common 0.16 s grid).
  - Decision Replay (Supp. Sec. E.2): 228,000-step EMA checkpoint.
- Included files are the RoboDojo inference/fine-tuning wrapper scripts (`finetune.sh`, `infer_robodojo_mv.sh`, `run_infer_robodojo_mv.sh`, `setup_env.sh`).
