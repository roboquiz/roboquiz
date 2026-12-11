# T3 · Simulation Deployment

Closed-loop simulation metrics for RoboQuiz Track 3 (also imported by `simulator/` as `Metrics`):
- **Task Outcomes & Subtask Progress**: `compute_metrics.py`, `goal_metrics.py`, `goal_sets.py`, `native_goals.py`, `task_contracts.py`, `six_task_*.py`.
- **Target Selection, Grasp/Drop & Stage Progression**: `observer.py`, `prompt_progress.py`, `equation_logic.py`.
- **Kinematics & Reference Efficiency**: `efficiency.py` (path length, EE displacement, SPARC, RMS Jerk, SET, path/time efficiency against `ROBOQUIZ_EVAL_DATA_ROOT`).

Run these commands from the repository root with [Isaac Sim and the evaluation assets](../../simulator/README.md) set up. To evaluate an existing WebSocket server:

```bash
python3 scripts/roboquiz.py t3 eval --policy pi05 --ws-url ws://127.0.0.1:9999 \
  --sim-python /path/to/isaac-env/bin/python --task build_tower --split id
```

Omit `--task` and `--split` for the full 600-case suite, or repeat `--task` to select several tasks. The `eval` dataset component is needed for reference-based motion efficiency. The launcher writes per-task reports, traces, and resume records under `--work-dir/evaluation` and prints the run ID. Direct simulator invocations use `simulator/eval_result/` by default.

For the bundled [OpenWAM recipe](../../baselines/policies/openwam/BENCHMARK2027_FINETUNING.md), provision the pinned source (`bash baselines/setup_baseline.sh openwam`), its dedicated GPU environment, the validated SDK EE20 training data, and the OpenWAM Foundation checkpoint directory. This recipe uses eight GPUs and 60,000 optimizer steps. It can compute normalization statistics from the training export or accept an existing matching `--stats` file.

```bash
python3 scripts/roboquiz.py t3 run --work-dir outputs/openwam-mix24 \
  --train-data /path/to/ee20-training-export --init /path/to/initial-weights \
  --policy-python /path/to/policy-env/bin/python \
  --sim-python /path/to/isaac-env/bin/python --policy-gpu 1 --sim-gpu 0
```

`t3 train` runs just the fine-tuning stages. To start a server from a completed run, use `t3 eval --checkpoint outputs/openwam-mix24/checkpoints/training/native` with the same Python environment options. The launcher stops its local OpenWAM server when evaluation ends and keeps its log under `--work-dir`.

Run unit tests with:

```bash
pytest evaluation/track3_policy -q
```
