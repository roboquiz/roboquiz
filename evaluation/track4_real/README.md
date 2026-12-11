# T4 · Real-World Deployment

Hosted physical-cell evaluation protocol, hardware client runtime, and offline trajectory/outcome aggregation tools for **RoboQuiz Track 4**.

Because physical button panels, deformable fabrics, puzzle tolerances, hand-eye calibration, and dual-arm dynamics cannot be replicated identically across independent labs, **official Track 4 scores are evaluated through a hosted submission workflow on our standardized physical cells** while keeping all client code, task protocols, and metric computation completely open-source.

![RoboQuiz Track 4 Real-Robot Tasks Overview](assets/track4_tasks_overview.jpg)

---

## Task Matrix & Protocol (3 Tasks x 23 Rollouts = 69 Cases)

Each benchmark task is evaluated across **23 standardized physical rollouts** (see exact prompts, reset rules, and subgoals in [`client/tools/songling_eval_orchestrator/tasks.json`](client/tools/songling_eval_orchestrator/tasks.json)):

| Split | Count / Task | Description |
| --- | --- | --- |
| **ID** (In-Distribution) | 5 | Standard tabletop layouts matching training conditions |
| **Visual OOD** | 5 | Lighting changes, +/-5 cm table height offsets, distractor clutter / cloth overlays |
| **Semantic OOD** | 5 | Synonym aliases and rephrased language instructions |
| **Behavioral OOD** | 5 | Novel color/object sequences not seen in demonstrations |
| **Failure Recovery** | 3 | Pre-staged mid-task or partially erroneous states requiring recovery |

Tasks and supported dual-arm embodiments (`Agilex Cobot Magic 2 / Piper` under ROS1; `Tianyi Prod 2.5` under ROS2):
1. **T1 · Indicator-Light Button Sequence**: Per-color inference-gated observation on a dedicated indicator display (`color_player`) followed by sequential memory-based button pressing (ignoring shown colors absent from the table).
2. **T2 · Deformable Towel Folding**: Multi-stage bimanual cloth flattening and two-fold manipulation.
3. **T3 · Sequential Vegetable Puzzle Insertion**: Order-constrained bimanual pick-and-place into matching puzzle slots.

Before each rollout, operators align objects to the fixed rollout reference frame via 50% ghost-camera overlay (`5052` / `5053` layout generators), home the arms to the task training-mean initial pose (`client/tools/songling_eval_orchestrator/presets/`), record all three camera streams plus joint/EE states in MCAP, and aggregate metrics with `real_result_metrics.py` and `prepare_real_results.py`.

---

## Public Real-Robot Training Dataset (`data/real_train`)

Cleaned LeRobot v3.0 training demonstrations (raw rosbags, depth streams, and internal audit logs removed) are hosted on Hugging Face and ModelScope under `roboquiz/roboquiz` (`646` files, `68.74 GB` across 3 embodiment directories and 22 task datasets):

```bash
python3 scripts/download_data.py --source auto --components real_train
# Download a single task subset if needed:
python3 scripts/download_data.py --source modelscope --components real_train --tasks T1_ID1
```

After download, export the dataset root printed by the downloader:

```bash
export ROBOQUIZ_REAL_TRAIN_DATA_ROOT="$PWD/data/roboquiz/data/real_train"
```

---

## Train and verify from the repository root

Use `python3 scripts/roboquiz.py t4 train --policy xvla --gpus 0,1,2,3` after installing the chosen policy and provisioning its pretrained weights according to the [fine-tuning guide](../../baselines/policies/REAL_ROBOT_FINETUNING.md). The launcher prepares the training manifests and starts the trainer. Use `python3 scripts/roboquiz.py t4 verify --offline` to check both interfaces against mock servers, or pass `--ws-url` and `--interface` to test a deployed policy server before submitting it for physical evaluation. Pass `--output outputs/t4/contract.json` to save the verification report.

## Hosted Real-Robot Evaluation Submission Guide

Once you have fine-tuned a policy or ACWM on `data/real_train`, submit an evaluation request using the [Track 4 Real-Robot Evaluation Request template](../../.github/ISSUE_TEMPLATE/track4_real_eval.md).

### Step 1: Align with the Client-Server WebSocket Contract

Policies run decoupled from the robot workstation over WebSocket (usually forwarded over SSH). Your inference server receives observations and outputs an action chunk matching one of two standard interfaces:
- **Inputs**: `head`, `left_wrist`, and `right_wrist` RGB images + robot proprioception + task `instruction`/`prompt` (models requiring multi-frame history, such as HyVLA, specify history count/interval in handshake).
- **Outputs**:
  - `joint14`: dual-arm target joint positions + gripper aperture.
  - `EEF20` (`eef20_chunk_v1`): dual-arm 3D pose + rotation6d + gripper targets (converted on-robot via Piper IK + SLERP interpolation).

For end-to-end real-robot fine-tuning instructions (`prepare_real_train.py` and `train_real.sh` for all 6 baselines), see [`baselines/policies/REAL_ROBOT_FINETUNING.md`](../../baselines/policies/REAL_ROBOT_FINETUNING.md).

Reference adapters live under [`client/tools/`](client/tools/):
`openwam_eval_server`, `pi05_eval_server`, `xvla_eval_server`, `hyvla_eval_server`, `fastwam_eval_server`, and `lingbot_eval_server`.

### Step 2: Run Local Offline Contract Verification

No physical robot or GPU cluster is needed to verify protocol compatibility:

```bash
cd evaluation/track4_real/client
python3 -m compileall -q tools benchmarks
python3 tools/agilex_eval_client/run.py --help
python3 tools/songling_eval_orchestrator/pyrua_runner.py --help
python3 -m pytest -q --import-mode=importlib tools/agilex_eval_client/tests tools/songling_eval_orchestrator/tests
python3 ../verify_server_contract.py --offline
```

Also run the contract test inside your chosen server adapter (for example `python3 -m unittest tools.xvla_eval_server.test_contract -v`), and verify handshake `ping`, `reset`, and one inference step against `tools/agilex_eval_client/run.py` (which defaults to safe `--dry-run`).

### Step 3: Choose a Submission Mode & Open an Evaluation Issue

1. **Mode A — Checkpoint + Reproducible Server Package** *(recommended)*:
   Provide a download link + SHA-256 to your fine-tuned checkpoint and a reproducible launch command (or container) using one of the `tools/*_eval_server/` adapters. Our evaluation team deploys and runs the 69 standardized rollouts on our workstation.
2. **Mode B — Remote Endpoint via SSH Tunnel** *(for private/unreleased weights)*:
   Host your WebSocket policy server on your own GPU machine and coordinate a scheduled evaluation slot; during evaluation, our workstation forwards localhost ports over an SSH tunnel directly into your running server.

---

## Repository Contents

- `real_result_metrics.py`: Trajectory path length, displacement, and SPARC computation.
- `prepare_real_results.py`: Episode-level verification and summary table generation from recorded `manifest.json`, `score.json`, and `metrics.json` artifacts.
- [`DEPLOYMENT.md`](DEPLOYMENT.md): Hardware workstation setup, orchestrator endpoints, and dry-run/live safety checklist.
- [`client/`](client/): Agilex/Piper and Tianyi rollout clients, layout overlay tools (`5052`/`5053`), web orchestrator (`5054`), and policy server adapters.
