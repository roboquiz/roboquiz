<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/roboquiz-logo-dark.png">
    <img src="assets/roboquiz-logo.png" alt="RoboQuiz 1.0" width="340">
  </picture>
</p>

<p align="center"><strong>Towards General Physical Agents</strong></p>

<p align="center">
  <a href="https://roboquiz.github.io/" title="Project Page"><img src="assets/links/project.svg" width="28" height="28" alt="Project Page"></a>&nbsp;&nbsp;
  <a href="https://roboquiz.github.io/track-1" title="Leaderboards"><img src="assets/links/leaderboards.svg" width="28" height="28" alt="Leaderboards"></a>&nbsp;&nbsp;
  <a href="https://huggingface.co/datasets/roboquiz/roboquiz" title="Hugging Face"><img src="assets/links/huggingface.svg" width="28" height="28" alt="Hugging Face"></a>&nbsp;&nbsp;
  <a href="https://modelscope.cn/datasets/roboquiz/roboquiz" title="ModelScope"><img src="assets/links/modelscope.svg" width="28" height="28" alt="ModelScope"></a>&nbsp;&nbsp;
  <a href="https://discord.gg/yb9FccNgWV" title="Discord"><img src="assets/links/discord.svg" width="28" height="28" alt="Discord"></a>&nbsp;&nbsp;
  <a href="#community" title="WeChat"><img src="assets/links/wechat.svg" width="28" height="28" alt="WeChat"></a>
</p>

## Overview

A general physical agent must turn an instruction into a change in the world. It has to recognize what matters, anticipate what an action will do, and adapt when the world responds differently than expected. **RoboQuiz 1.0** asks how we can measure those abilities together and use the evidence to build better agents.

<p align="center">
  <picture>
    <source media="(max-width: 700px)" srcset="assets/roboquiz-overview-mobile.webp">
    <img src="assets/roboquiz-overview.webp" alt="Four variations of hanging mugs illustrate visual, semantic, behavioral, and recovery tests. Embodied Agency, Physical Foresight, and Simulation Deployment share 600 cases across 24 tasks. Real-World Deployment uses separate physical trials." width="100%">
  </picture>
</p>

**A comprehensive benchmark for embodied capabilities.** RoboQuiz brings vision-language agents, action-conditioned world models, robot policies, and systems that combine them into one evaluation framework. Its four tracks span perception and object grounding, task understanding and planning, state tracking and physical foresight, and closed-loop execution and recovery in simulation and on real robots. Tasks draw on [RoboExam](https://arxiv.org/abs/2612.15228)'s six overlapping requirements: grounding objects, reasoning about spatial goals, using objects by function, aligning poses, following ordered stages, and coordinating multiple objects. Shared simulation tasks let us compare where models excel and how they respond to the same changes. We examine which capability scores track actual progress, which control metrics are associated with success, and where those signals disagree. A separate physical track tests deployment on hardware.

**Beyond passive evaluation.** A failed episode should inform the next version of the agent. In **Track 1 · Embodied Agency**, we build on [e²RUA](https://arxiv.org/abs/2612.10501) and use **agentic evaluation** to turn observations, decisions, and outcomes into changes that can be tested through execution. An evaluator inspects failures, revises the prompts, tools, feedback, and memory around fixed executor models, and checks whether the revised system improves on tasks held out from refinement. This provides a testbed for research on **recursive self-improvement (RSI)**. The demonstrated loop improves the agent's execution interface through an external evaluator.

## Documentation

| Guide | What it covers |
| :---: | --- |
| <a href="evaluation/track1_vlm/README.md" title="T1 · Embodied Agency"><img src="assets/tracks/t1.webp" width="48" height="48" alt="T1 · Embodied Agency"></a> | VLM task probes, robot control decisions, and paired execution outcomes |
| <a href="evaluation/track2_acwm/README.md" title="T2 · Physical Foresight"><img src="assets/tracks/t2.webp" width="48" height="48" alt="T2 · Physical Foresight"></a> | Action-conditioned video forecasts, consistency, and end-effector motion tracking |
| <a href="evaluation/track3_policy/README.md" title="T3 · Simulation Deployment"><img src="assets/tracks/t3.webp" width="48" height="48" alt="T3 · Simulation Deployment"></a> | Closed-loop success, task progress, and motion efficiency |
| <a href="evaluation/track4_real/README.md" title="T4 · Real-World Deployment"><img src="assets/tracks/t4.webp" width="48" height="48" alt="T4 · Real-World Deployment"></a> | Physical evaluation, the hardware client, and hosted submission instructions |

The [task registry](configs/tasks/tasks_24.json) defines the shared simulation tasks and their capability tags. See each track guide for its evaluation protocol.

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

Clone the repository and run the unified launcher from its root. The launcher uses Python 3.10+ and delegates to each track's own environment. Add `--dry-run` to any command below to preview the steps without starting them. Each track guide lists its dependencies and model assets.

```bash
git clone https://github.com/roboquiz/roboquiz.git
cd roboquiz
python3 scripts/roboquiz.py --help
```

Use [`scripts/download_data.py`](scripts/download_data.py) to fetch only the components you need. The launcher uses `data/roboquiz` by default; use `--data-root` or `ROBOQUIZ_DATA_ROOT` for a different location. For T1 or T3, install [Isaac Sim and the simulator dependencies](simulator/README.md) first.

### T1 · Embodied Agency

Configure the simulator interpreter and your VLM endpoint as described in the [T1 guide](evaluation/track1_vlm/README.md). The entry point builds the case manifests, runs the pretrained VLM, scores its rollouts and probes, and rebuilds the leaderboard.

```bash
python3 scripts/download_data.py --components assets eval_scenes track1
python3 scripts/roboquiz.py t1 eval --model my-vlm --gpus 0,1,2,3
```

### T2 · Physical Foresight

Set up the [world model training environment](baselines/acwm/irasim/README.md) and the [pose reader](evaluation/track2_acwm/README.md). `run` trains the bundled baseline, exports its weights, forecasts video, and writes `outputs/t2/metrics_summary.json`.

```bash
python3 scripts/download_data.py --components train eval ckpt_track2
python3 scripts/roboquiz.py t2 run --gpus 0,1,2,3 \
  --vae /path/to/SDXL --init /path/to/bridge_frame_ada.pt --require-full
```

Use `t2 train` to stop after weight export. Use `t2 eval --pred-dir /path/to/predictions` to score existing forecasts from any model, or `t2 eval --checkpoint /path/to/weights.pt --vae /path/to/SDXL` to generate and score forecasts with the bundled baseline. Add `--skip-anypos` for a pixel-only diagnostic.

### T3 · Simulation Deployment

Use a policy server that implements RoboQuiz's WebSocket protocol and set `POLICY_ADAPTER` to its simulator adapter name. For a check on one task and condition:

```bash
python3 scripts/download_data.py --components assets eval_scenes --tasks build_tower
python3 scripts/roboquiz.py t3 eval --policy "$POLICY_ADAPTER" --ws-url ws://127.0.0.1:9999 \
  --sim-python /path/to/isaac-env/bin/python --task build_tower --split id
```

The [T3 guide](evaluation/track3_policy/README.md) also shows `t3 run`, which fine-tunes OpenWAM on eight GPUs, starts its server and evaluates the final checkpoint in simulation. Download `eval` for reference-based motion efficiency metrics.

### T4 · Real-World Deployment

Set up a policy and its pretrained weights using the [real-robot fine-tuning guide](baselines/policies/REAL_ROBOT_FINETUNING.md). Select a supported `POLICY_ADAPTER` with `t4 train --help`:

```bash
python3 scripts/download_data.py --components real_train
python3 scripts/roboquiz.py t4 train --policy "$POLICY_ADAPTER" --gpus 0,1,2,3
python3 scripts/roboquiz.py t4 verify --offline
```

The offline check uses mock servers. After serving your checkpoint, use `t4 verify --ws-url ws://127.0.0.1:8850 --interface eef20` to check your policy's server with synthetic inputs. Submit the verified policy through the [hosted workflow](evaluation/track4_real/README.md#hosted-real-robot-evaluation-submission-guide) for official physical scores.

## Supporting tools

The [workflow map](scripts/README.md) shows which evaluator each command calls and where outputs go. The [policy adapter sandbox](sandbox/harbor/README.md) packages synthetic protocol checks for isolated runs.

[Simulator](simulator/README.md) and [baselines](baselines/README.md) cover the shared runtime and model adapters. [Hybrid agent](hybrid_agent/README.md) documents PyRUA-Lean and forecast replay. [Aggregation](evaluation/aggregate/README.md) covers capability profiles and cross-track analysis.

## Repository Layout

```text
roboquiz/
├── assets/         # Figures, wordmark, and community QR code
├── configs/        # Task capability mappings and composite score anchors
├── scripts/        # Unified launcher and data downloader
├── sandbox/        # Standalone policy contract task
├── simulator/      # Isaac Sim environment and installation scripts
├── baselines/      # Policy, world model, and AnyPos adapters
├── hybrid_agent/   # PyRUA-Lean, forecasting tool, and decision replay
└── evaluation/     # Track 1–4 evaluators and cross-track aggregation
```

## Community

Scan a QR code to join the RoboQuiz community for benchmark discussions, Q&A, and evaluation support.

| Discord | WeChat |
| :---: | :---: |
| <a href="https://discord.gg/yb9FccNgWV"><img src="assets/community/discord-qr.png" alt="RoboQuiz Discord invite QR code" width="208" height="208"></a> | <img src="assets/community/wechat-qr.png" alt="RoboQuiz WeChat group QR code" width="208" height="208"> |

## License & Third-Party Notices

See [`LICENSE`](LICENSE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for license terms of bundled components and pinned upstream dependencies.

## Citation

If you use RoboQuiz in your research, cite the technical report and the relevant companion papers: [e²RUA](https://arxiv.org/abs/2612.10501) for the agent evaluation and [RoboExam](https://arxiv.org/abs/2612.15228) for the shared-task benchmark. [Download BibTeX](CITATION.bib).

```bibtex
@techreport{wei2026roboquiz,
  title       = {{RoboQuiz 1.0}: Towards General Physical Agents},
  author      = {Xiaobao Wei and Weimin Ouyang and Bohua Zhang and Hao Jiang and
                 Jixian Wu and Ziyi Wang and Zhimo Song and Yang Ding and
                 Yichen Guo and Zitong Bai and Jiajun Cao and Jiapeng Chen and
                 Sixiang Chen and Yilong Chen and Yinda Chen and Zhisheng Chen and
                 Xilin Dai and Meihao Fan and Daiwei Hong and Haoran Li and
                 Ying Li and Xiaoyu Liu and Yuechen Luo and Rui Qian and
                 Siyuan Qian and Zezhong Qian and Tongxian Qin and Zeyi Sun and
                 Kai Tang and Dongli Wu and Qingpo Wuwu and Pengyu Yan and
                 Hao Yuan and Shanghang Zhang},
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
