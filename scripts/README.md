# RoboQuiz evaluation entry points

Use `python scripts/roboquiz.py <track> <command> --help` from the repository root. The launcher resolves input paths, validates required files, and sends each stage to its own runtime. `--dry-run` prints the commands without running models or creating output files.

| Track | Public commands | Runtime and artifacts |
| --- | --- | --- |
| [T1 · Embodied Agency](../evaluation/track1_vlm/README.md) | `t1 eval` | Builds manifests, runs the VLM and simulator, then scores probes and execution. Episodes and the leaderboard go to the machine config's results directory or `--work-dir`. |
| [T2 · Physical Foresight](../evaluation/track2_acwm/README.md) | `t2 train`, `t2 eval`, `t2 run` | Scores prediction files from any model. The bundled training recipe can also generate forecasts. The default output is `outputs/t2`, with `metrics_summary.json` from scoring. |
| [T3 · Simulation Deployment](../evaluation/track3_policy/README.md) | `t3 train`, `t3 eval`, `t3 run` | Evaluates a served policy through a simulator adapter. Training checkpoints, server logs, and `evaluation/` traces are grouped under `--work-dir` (default `outputs/t3`). |
| [T4 · Real-World Deployment](../evaluation/track4_real/README.md) | `t4 train`, `t4 verify` | Prepares data, then calls the selected policy trainer. `verify` checks the policy server with synthetic inputs and supports `--output` for JSON. Official physical scores come from hosted evaluation. |

`roboquiz.py` is the public launcher. Under `roboquiz_cli/`, each `track*.py` defines that track's arguments, input checks, and stage order. `common.py` holds shared path resolution and subprocess handling. Scoring stays in `evaluation/`, model recipes stay in `baselines/`, and robot runtimes stay in `simulator/` and the Track 4 client. Task IDs come from the shared [task registry](../configs/tasks/tasks_24.json).

The [Harbor bundle](../sandbox/harbor/README.md) lets you run the synthetic policy contract task without the full checkout.
