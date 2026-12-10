<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/roboquiz-logo-dark.png">
    <img src="assets/roboquiz-logo.png" alt="RoboQuiz 1.0" width="340">
  </picture>
</p>

<p align="center"><strong>Towards Unified Physical AI</strong></p>

<p align="center">
  <a href="https://roboquiz.github.io/">Project Page</a> ·
  <a href="https://roboquiz.github.io/track-1">Leaderboards</a> ·
  <a href="https://huggingface.co/datasets/roboquiz/roboquiz">Hugging Face</a> ·
  <a href="https://modelscope.cn/datasets/roboquiz/roboquiz">ModelScope</a> ·
  <a href="#community">WeChat</a>
</p>

## Overview

**When does understanding a task or predicting an action's outcome help a robot complete it?** RoboQuiz 1.0 connects agent judgments, world-model forecasts, and policy execution through shared task goals and case identities in simulation. A fourth track evaluates policies on independently constructed physical cases.

<p align="center">
  <img src="assets/roboquiz-overview.webp" alt="RoboQuiz benchmark map. Embodied Agency, Physical Foresight, and Simulation Deployment share 600 simulation cases; Real-World Deployment uses 69 independent cases per policy. Diagnose, Replay, and Refine connect scores to action." width="100%">
  <br>
  <em>Shared cases connect the three simulation tracks; a separate physical panel tests real robot deployment.</em>
</p>

### What RoboQuiz Measures

- **Paired diagnosis.** Compare an agent's answers about a scene and task with its own execution outcome on the same case.
- **Forecast replay.** Restore a recorded decision state and vary the future shown to the controller to test whether it can use that information to repair its action.
- **Interface refinement.** Hold the underlying models fixed, revise their tools, feedback, and memory, and test the revised interface on held-out tasks.

## Documentation

| Guide | What it covers |
| --- | --- |
| [T1 · Embodied Agency](evaluation/track1_vlm/README.md) | VLM task probes, robot control decisions, and paired execution outcomes |
| [T2 · Physical Foresight](evaluation/track2_acwm/README.md) | Action-conditioned video forecasts, consistency, and end-effector motion tracking |
| [T3 · Simulation Deployment](evaluation/track3_policy/README.md) | Closed-loop success, task progress, and motion efficiency |
| [T4 · Real-World Deployment](evaluation/track4_real/README.md) | Physical evaluation, the hardware client, and hosted submission instructions |
| [Simulator](simulator/README.md) · [Baselines](baselines/README.md) | Isaac Sim setup, policy servers, and world model adapters |
| [Hybrid agent](hybrid_agent/README.md) · [Aggregation](evaluation/aggregate/README.md) | PyRUA-Lean, forecast replay, capability profiles, and cross-track statistics |

Tracks 1–3 use a common suite of 600 cases: 24 tabletop tasks with five cases each for in-distribution, visual OOD, semantic OOD, behavioral OOD, and recovery. The [task registry](configs/tasks/tasks_24.json) maps each task to overlapping capability tags. Track 4 evaluates each policy on 69 physical cases across three tasks.

## Datasets and assets

The simulator and evaluators live in this repository. Download the data and assets you need from [Hugging Face](https://huggingface.co/datasets/roboquiz/roboquiz) or [ModelScope](https://modelscope.cn/datasets/roboquiz/roboquiz).

| Directory | Downloader component | Contents | Size |
| --- | --- | --- | ---: |
| `Assets/` | `assets` | USD scenes, ARX X5 robot models, objects, materials, and demo trajectories | ~39 GB |
| `eval_scenes/` | `eval_scenes` | Scene layouts, manifests, and initial states for 600 simulation cases | <0.5 GB |
| `track1/` | `track1` | Agent evaluation contracts, frame slices, recovery inputs, and the 480-case VQA bank | ~0.6 GB |
| `data/eval/` | `eval` | 600 LeRobot v3.0 evaluation episodes and `EVALUATION_INDEX.json` | ~278 GB |
| `data/train/` | `train` | 2,400 LeRobot v3.0 simulation demonstrations with three camera views at 25 Hz | ~393 GB |
| `data/real_train/` | `real_train` | LeRobot v3.0 demonstrations for 22 task datasets across three physical setups | ~68.7 GB |
| `ckpt/track2_acwm/` | `ckpt_track2` | Frozen AnyPos end-effector pose reader and SHA-256 manifest | ~2.1 GB |

## Quick Start

### 1. Clone & Install Core Python Tooling

```bash
git clone https://github.com/roboquiz/roboquiz.git
cd roboquiz
pip install -e ".[test]"
```

For GPU simulation (`simulator/`), install Isaac Sim 5.1, IsaacLab, and cuRobo into a Python 3.11 environment (or build the Docker image in [`simulator/Dockerfile`](simulator/Dockerfile)):

```bash
conda create -n roboquiz python=3.11 -y && conda activate roboquiz
bash simulator/scripts/install.sh --all
```

### 2. Download Assets & Datasets (Hugging Face / ModelScope)

Use the unified downloader [`scripts/download_data.py`](scripts/download_data.py) to fetch only the components you need into `./data/roboquiz`:

```bash
# Download simulator USD Assets (39 GB) + all 600 closed-loop scene configs (<0.5 GB)
python3 scripts/download_data.py --source auto --components assets eval_scenes

# Or download from ModelScope directly (recommended in mainland China)
python3 scripts/download_data.py --source modelscope --components assets eval_scenes

# Optional: fetch only 1 task for a fast smoke test
python3 scripts/download_data.py --source modelscope --components eval_scenes --tasks build_tower

# Track 1 (VLM): add the track1/ package (~0.6 GB; with the 600-scene index, no videos or raw HDF5)
python3 scripts/download_data.py --source modelscope --components assets eval_scenes track1

# Download LeRobot v3.0 evaluation (278 GB) and/or training (393 GB) datasets
python3 scripts/download_data.py --source modelscope --components eval train

# Download Track 2 frozen AnyPos reader weights (~2.1 GB) and real-robot LeRobot v3.0 training data (~69 GB)
python3 scripts/download_data.py --source modelscope --components ckpt_track2 real_train
```

Export the runtime environment variables:

```bash
export ROBOQUIZ_DATA_ROOT="$(pwd)/data/roboquiz"
export ROBOQUIZ_ASSETS_DIR="$ROBOQUIZ_DATA_ROOT/Assets"
export ROBOQUIZ_EVAL_SCENES_DIR="$ROBOQUIZ_DATA_ROOT/eval_scenes"
export ROBOQUIZ_EVAL_DATA_ROOT="$ROBOQUIZ_DATA_ROOT/data/eval"
export ROBOQUIZ_TRAIN_DATA_ROOT="$ROBOQUIZ_DATA_ROOT/data/train"
```

### 3. Run Simulation Deployment (T3)

Start your WebSocket policy server on port `9999` (see [`baselines/README.md`](baselines/README.md)), then launch closed-loop simulation:

```bash
# Evaluate all 25 standardized scenarios for a task (or set ROBOQUIZ_EVAL_SPLIT=id|ood/visual|ood/semantic|ood/behavior|failure)
ROBOQUIZ_EVAL_SPLIT=all bash simulator/scripts/eval_policy.sh build_tower arx_x5 0 pi05 9999
```

CPU metrics and unit tests (no GPU required):

```bash
pytest evaluation/track3_policy -q
```

### 4. Run the other tracks

- **Track 1:** Download `--components assets eval_scenes track1`, then build the scene manifests with [`build_roboquiz600.py`](evaluation/track1_vlm/scripts/build_roboquiz600.py). Run `scripts/run_track1.sh MODEL GPUS` from the Track 1 directory. See the [data guide](evaluation/track1_vlm/docs/DATA.md) for inputs and replay setup.
- **Track 2:** Run `python3 -m acwm_eval.evaluate_cli` against `$ROBOQUIZ_EVAL_DATA_ROOT` to score forecast quality, consistency, and AnyPos end-effector following. See the [IRASim recipe](baselines/acwm/irasim/README.md) for an example.
- **Track 4:** Use the [real robot fine-tuning recipes](baselines/policies/REAL_ROBOT_FINETUNING.md) and the [WebSocket contract verifier](evaluation/track4_real/verify_server_contract.py) to prepare a policy. Follow the [hosted evaluation guide](evaluation/track4_real/README.md#hosted-real-robot-evaluation-submission-guide) to submit it or the [hardware handoff](evaluation/track4_real/HANDOFF.md) to run the client locally.

## Repository Layout

```text
roboquiz/
├── assets/         # Figures, wordmark, and community QR code
├── configs/        # Task capability mappings and composite score anchors
├── scripts/        # Dataset downloader and repository hygiene check
├── simulator/      # Isaac Sim environment and installation scripts
├── baselines/      # Policy, world model, and AnyPos adapters
├── hybrid_agent/   # PyRUA-Lean, forecasting tool, and decision replay
└── evaluation/     # Track 1–4 evaluators and cross-track aggregation
```

## Repository Hygiene Check

Before publishing changes, check for private paths, credentials, and broken documentation links:

```bash
python3 scripts/check_repo_hygiene.py
```

## Community

Join the **RoboQuiz WeChat Group** for benchmark discussions, Q&A, and Track 4 hosted real-robot evaluation coordination:

<p align="center">
  <img src="assets/wechat_qr.jpg" alt="RoboQuiz WeChat Group QR Code" width="220">
</p>

## License & Third-Party Notices

See [`LICENSE`](LICENSE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for license terms of bundled components and pinned upstream dependencies.

## Citation

If you use RoboQuiz in your research, cite the technical report and the relevant companion papers: [e²RUA](https://arxiv.org/abs/2612.10501) for the agent evaluation and [RoboExam](https://arxiv.org/abs/2612.15228) for the shared-task benchmark. [Download BibTeX](CITATION.bib).

```bibtex
@techreport{wei2026roboquiz,
  title       = {{RoboQuiz 1.0}: Towards Unified Physical {AI}},
  author      = {Xiaobao Wei and Weimin Ouyang and Bohua Zhang and Hao Jiang and
                 Jixian Wu and Ziyi Wang and Zhimo Song and Yang Ding and
                 Yichen Guo and Zitong Bai and Jiajun Cao and Jiapeng Chen and
                 Sixiang Chen and Yilong Chen and Yinda Chen and Zhisheng Chen and
                 Meihao Fan and Daiwei Hong and Haoran Li and Ying Li and
                 Xiaoyu Liu and Yuechen Luo and Rui Qian and Siyuan Qian and
                 Zezhong Qian and Tongxian Qin and Zeyi Sun and Kai Tang and
                 Dongli Wu and Qingpo Wuwu and Pengyu Yan and Hao Yuan and
                 Shanghang Zhang},
  institution = {RoboQuiz Team},
  year        = {2026},
  url         = {https://roboquiz.github.io/}
}

@misc{zhang2026e2rua,
  title         = {{e2RUA}: Evaluating and Evolving Vision-Language Robot-Use Agents},
  author        = {Bohua Zhang and Weimin Ouyang and Yi Zhang and Xiaobao Wei and
                   Jiajun Cao and Kai Tang and Jixian Wu and Jing Xie and
                   Ziyi Wang and Zhimo Song and Tinghao Wang and Zhiyuan Qin and
                   Yong Dai and Jingming Zhang and Shiji Zhou and Fangyuan Zhao and
                   Xiaozhu Ju and Jian Tang and Shanghang Zhang},
  year          = {2026},
  eprint        = {2612.10501},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.10501}
}

@misc{ouyang2026roboexam,
  title         = {{RoboExam}: A Shared-Task Benchmark for Robotic Components and Systems},
  author        = {Weimin Ouyang and Jixian Wu and Ziyi Wang and Yi Zhang and Xiaobao Wei and
                   Hao Jiang and Bohua Zhang and Yichen Guo and Sixiang Chen and
                   Zhimo Song and Shilong Zou and Haoran Li and Yang Ding and Meihao Fan and
                   Tinghao Wang and Zhiyuan Qin and Xiaozhu Ju and Jian Tang and Shanghang Zhang},
  year          = {2026},
  eprint        = {2612.15228},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.15228}
}
```
