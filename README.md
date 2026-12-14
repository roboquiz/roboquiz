<p align="center">
  <picture>
    <source media="(max-width: 600px)" srcset="assets/roboquiz-header-mobile.webp">
    <img src="assets/roboquiz-header.webp" width="100%" alt="RoboQuiz 1.0 — Towards General Physical Agents">
  </picture>
</p>

<p align="center">
  <a href="https://roboquiz.github.io/"><img src="assets/links/project.badge.svg" height="32" alt="Project page"></a>
  <a href="https://roboquiz.github.io/track-1"><img src="assets/links/leaderboards.badge.svg" height="32" alt="Leaderboard"></a>
  <a href="https://huggingface.co/datasets/roboquiz/roboquiz"><img src="assets/links/huggingface.badge.svg" height="32" alt="Hugging Face"></a>
  <a href="https://modelscope.cn/datasets/roboquiz/roboquiz"><img src="assets/links/modelscope.badge.svg" height="32" alt="ModelScope"></a>
</p>

<a name="overview"></a><a name="-overview"></a>

**RoboQuiz 1.0** is a benchmark for studying how task understanding and action prediction translate into robot performance. Three tracks evaluate vision-language agents, action-conditioned world models, and robot policies on **600 shared simulation cases across 24 tasks**. A fourth track tests policies in independent trials on real robots.

<p align="center">
  <a href="#-quick-start">Quick&nbsp;start</a> ·
  <a href="#-datasets-and-assets">Data</a> ·
  <a href="#-community">Community</a> ·
  <a href="#citation">Cite</a>
</p>

<a name="documentation"></a><a name="-evaluation-tracks"></a>

## Evaluation tracks

| Track | Evaluation protocol |
| :---: | :--- |
| **T1** | **Embodied Agency**<br>Compare task understanding with control decisions and execution outcomes.<br>[Guide](evaluation/track1_vlm/README.md) · [Run a VLM](#t1--embodied-agency) |
| **T2** | **Physical Foresight**<br>Assess whether video forecasts remain consistent over time and follow the commanded end-effector motion.<br>[Guide](evaluation/track2_acwm/README.md) · [Forecast video](#t2--physical-foresight) |
| **T3** | **Simulation Deployment**<br>Measure task success, progress, and motion efficiency in closed-loop simulation.<br>[Guide](evaluation/track3_policy/README.md) · [Test a policy](#t3--simulation-deployment) |
| **T4** | **Real-World Deployment**<br>Verify the policy interface locally, then submit the policy for trials on real robots.<br>[Guide](evaluation/track4_real/README.md) · [Verify a policy](#t4--real-world-deployment) |

## Benchmark design

<p align="center">
  <picture>
    <source media="(max-width: 700px)" srcset="assets/roboquiz-overview-mobile.webp">
    <img src="assets/roboquiz-overview.webp" alt="Four variations of hanging mugs illustrate visual, semantic, behavioral, and recovery tests. Embodied Agency, Physical Foresight, and Simulation Deployment share 600 cases across 24 tasks. Real-World Deployment uses separate physical trials." width="100%">
  </picture>
</p>

*One task, four variations.* For “Hang all the mugs on the mug rack,” the benchmark changes the tabletop, rephrases the instruction, adds a fourth mug, or asks the agent to resume after a failed attempt. Each task has five cases per condition, including the original setting, for a total of 25 cases.

### From capability to execution

A model can identify the correct mug and still fail to place it on the rack. Matching cases across T1–T3 lets researchers compare task understanding, predicted motion, and execution on the same scene.

The [task registry](configs/tasks/tasks_24.json) labels each task with one or more requirements from [RoboExam](https://arxiv.org/abs/2612.15228). These include object grounding, spatial goals, functional interaction, pose alignment, ordered stages, and coordination across objects.

### Learning from failures

The official T1 leaderboard uses a fixed agent interface. In a separate **agentic evaluation** study based on [e²RUA](https://arxiv.org/abs/2612.10501), an external evaluator reviews failed episodes and revises prompts, tools, feedback, or memory. To study recursive self-improvement (RSI), researchers test the revised interface on held-out tasks while keeping the executor model fixed.

<a name="quick-start"></a>

## 🚀 Quick start

The launcher requires **Python 3.10+**. Each track has its own environment and model dependencies.

```bash
git clone https://github.com/roboquiz/roboquiz.git
cd roboquiz
python3 scripts/roboquiz.py --help
```

- **Environment.** Follow the [guide for your track](#evaluation-tracks). T1 and T3 also require [Isaac Sim and the simulator dependencies](simulator/README.md).
- **Data.** Each example downloads the required [components](#-datasets-and-assets) with [`scripts/download_data.py`](scripts/download_data.py). The default directory is `data/roboquiz`. Override it with `--data-root` or `ROBOQUIZ_DATA_ROOT`.

> [!TIP]
> Add `--dry-run` to a `scripts/roboquiz.py` command to preview the steps before launching a run.

### T1 · Embodied Agency

Configure the simulator interpreter and VLM endpoint using the [T1 guide](evaluation/track1_vlm/README.md). The launcher builds case manifests, runs the model, scores rollouts and task probes, and rebuilds the leaderboard.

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

<details>
<summary>Train only, score existing forecasts, or run a pixel-only diagnostic</summary>

- Stop after weight export with `t2 train`.
- Score forecasts from any model with `t2 eval --pred-dir /path/to/predictions`.
- Generate and score forecasts from the bundled baseline with `t2 eval --checkpoint /path/to/weights.pt --vae /path/to/SDXL`.
- Add `--skip-anypos` for a pixel-only diagnostic.

</details>

### T3 · Simulation Deployment

Use a policy server that implements RoboQuiz's WebSocket protocol and set `POLICY_ADAPTER` to its simulator adapter name. This example tests a single task under the in-distribution condition.

```bash
python3 scripts/download_data.py --components assets eval_scenes --tasks build_tower
python3 scripts/roboquiz.py t3 eval --policy "$POLICY_ADAPTER" --ws-url ws://127.0.0.1:9999 \
  --sim-python /path/to/isaac-env/bin/python --task build_tower --split id
```

The [T3 guide](evaluation/track3_policy/README.md) also shows `t3 run`, which fine-tunes OpenWAM on eight GPUs, starts its server and evaluates the final checkpoint in simulation. Download `eval` for reference-based motion efficiency metrics.

### T4 · Real-World Deployment

Set up a policy and its pretrained weights using the [real-robot fine-tuning guide](baselines/policies/REAL_ROBOT_FINETUNING.md). Select a supported `POLICY_ADAPTER` with `t4 train --help`.

```bash
python3 scripts/download_data.py --components real_train
python3 scripts/roboquiz.py t4 train --policy "$POLICY_ADAPTER" --gpus 0,1,2,3
python3 scripts/roboquiz.py t4 verify --offline
```

**Local verification.** The offline check uses mock servers. Once your policy is running, test it with synthetic inputs using `t4 verify --ws-url ws://127.0.0.1:8850 --interface eef20`.

**Official evaluation.** Submit the verified policy through the [hosted evaluation workflow](evaluation/track4_real/README.md#hosted-real-robot-evaluation-submission-guide) for scoring on physical robots.

<a name="datasets-and-assets"></a>

## 📦 Datasets and assets

The simulator and evaluators ship with this repository. [Hugging Face](https://huggingface.co/datasets/roboquiz/roboquiz) and [ModelScope](https://modelscope.cn/datasets/roboquiz/roboquiz) host identical data components. Paths below are relative to the data root.

| Component | Contents and destination |
| --- | --- |
| `assets`<br>~39&nbsp;GB | USD scenes, ARX X5 robot models, objects, materials, and demo trajectories<br>`Assets/` |
| `eval_scenes`<br>&lt;0.5&nbsp;GB | Scene layouts, manifests, and initial states for 600 simulation cases<br>`eval_scenes/` |
| `track1`<br>~0.6&nbsp;GB | Agent evaluation contracts, frame slices, recovery inputs, and the 480-case VQA bank<br>`track1/` |
| `eval`<br>~278&nbsp;GB | 600 LeRobot v3.0 evaluation episodes and `EVALUATION_INDEX.json`<br>`data/eval/` |
| `train`<br>~393&nbsp;GB | 2,400 LeRobot v3.0 simulation demonstrations with three camera views at 25 Hz<br>`data/train/` |
| `real_train`<br>~68.7&nbsp;GB | LeRobot v3.0 demonstrations for 22 task datasets across three physical setups<br>`data/real_train/` |
| `ckpt_track2`<br>~2.1&nbsp;GB | Frozen AnyPos end-effector pose reader and SHA-256 manifest<br>`ckpt/track2_acwm/` |

<a name="-supporting-tools"></a>

## Supporting tools

| Resource | Purpose |
| --- | --- |
| [Workflow map](scripts/README.md) | Find the evaluator and output location for each launcher command. |
| [Simulator](simulator/README.md) | Install Isaac Sim and set up the shared simulation environment. |
| [Baselines](baselines/README.md) | Configure model adapters and training recipes. |
| [Policy adapter sandbox](sandbox/harbor/README.md) | Check the policy protocol with synthetic inputs in isolation. |
| [Hybrid agent](hybrid_agent/README.md) | Explore PyRUA-Lean, action forecasting, and decision replay. |
| [Aggregation](evaluation/aggregate/README.md) | Build capability profiles and compare results across tracks. |

<a name="repository-layout"></a>

<details>
<summary><strong>Repository layout</strong></summary>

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

</details>

<a name="community"></a>

## 💬 Community

[Join the Discord server](https://discord.gg/yb9FccNgWV) or scan a code below for benchmark discussions, Q&A, and evaluation support.

| Discord | WeChat |
| :---: | :---: |
| <a href="https://discord.gg/yb9FccNgWV"><img src="assets/community/discord-qr.png" alt="RoboQuiz Discord invite QR code" width="160"></a> | <img src="assets/community/wechat-qr.png" alt="RoboQuiz WeChat group QR code" width="160"> |

<a name="-citation"></a>

## Citation

Please cite the RoboQuiz technical report and any companion papers relevant to your work. [Download BibTeX](CITATION.bib)

- **RoboQuiz 1.0** · [Towards General Physical Agents](https://roboquiz.github.io/)
- **e²RUA** · [Evaluating and Evolving Vision-Language Robot-Use Agents](https://arxiv.org/abs/2612.10501)
- **RoboExam** · [A Shared-Task Benchmark for Robotic Components and Systems](https://arxiv.org/abs/2612.15228)

<details>
<summary><strong>Show BibTeX entries</strong></summary>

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

</details>

<a name="-license--third-party-notices"></a>

## License & third-party notices

See [`LICENSE`](LICENSE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for license terms of bundled components and pinned upstream dependencies.
