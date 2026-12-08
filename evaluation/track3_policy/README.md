# Track 3: Robot Policy Deployment & Process Evaluation

Closed-loop simulation metrics for RoboQuiz Track 3 (also imported by `simulator/` as `Metrics`):
- **Task Outcomes & Subtask Progress**: `compute_metrics.py`, `goal_metrics.py`, `goal_sets.py`, `native_goals.py`, `task_contracts.py`, `six_task_*.py`.
- **Target Selection, Grasp/Drop & Stage Progression**: `observer.py`, `prompt_progress.py`, `equation_logic.py`.
- **Kinematics & Reference Efficiency**: `efficiency.py` (path length, EE displacement, SPARC, RMS Jerk, SET, path/time efficiency against `ROBOQUIZ_EVAL_DATA_ROOT` / `ROBOEXAM_EVAL_DATA_ROOT`).

Run unit tests with:

```bash
pytest evaluation/track3_policy -q
```
