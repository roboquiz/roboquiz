<p align="center">
  <picture>
    <source media="(max-width: 600px)" srcset="assets/roboquiz-header-mobile.webp">
    <img src="assets/roboquiz-header.webp" width="100%" alt="RoboQuiz 1.0 — Towards General Physical Agents">
  </picture>
</p>

<p align="center">
  <a href="https://roboquiz.github.io/"><img src="assets/links/project.badge.svg" height="32" alt="Project"></a>
  <a href="https://roboquiz.github.io/track-1"><img src="assets/links/leaderboards.badge.svg" height="32" alt="Leaderboards"></a>
  <a href="https://huggingface.co/datasets/roboquiz/roboquiz"><img src="assets/links/huggingface.badge.svg" height="32" alt="Hugging Face"></a>
  <a href="https://modelscope.cn/datasets/roboquiz/roboquiz"><img src="assets/links/modelscope.badge.svg" height="32" alt="ModelScope"></a>
  <a href="https://discord.gg/yb9FccNgWV"><img src="assets/links/discord.badge.svg" height="32" alt="Discord"></a>
  <a href="#-community"><img src="assets/links/wechat.badge.svg" height="32" alt="WeChat"></a>
</p>

**RoboQuiz asks what it takes to act intelligently in the physical world: to understand, anticipate, act, and adapt.** The benchmark evaluates reasoning, prediction, and control on shared simulation tasks, alongside a separate track for real-robot deployment.

<p align="center">
  <a href="https://roboquiz.github.io/RoboQuiz-1.0.pdf">Technical report (PDF)</a> ·
  <a href="#-quick-start">Quick&nbsp;start</a> ·
  <a href="#-evaluation-tracks">Tracks</a> ·
  <a href="#-datasets-and-assets">Data</a> ·
  <a href="#-supporting-tools">Tools</a> ·
  <a href="#-citation">Cite</a>
</p>

<a name="overview"></a>

## 🧭 Overview

**“Hang all the mugs on the mug rack.”** Can a robot still complete the task when the tabletop looks different, the instruction is rephrased, or a fourth mug appears? Can it recover after a mistake?

<p align="center">
  <picture>
    <source media="(max-width: 700px)" srcset="assets/roboquiz-overview-mobile.webp">
    <img src="assets/roboquiz-overview.webp" alt="A mug-hanging task illustrates visual changes, rephrased goals, changes to what the robot must do, and recovery from a failed state. The three simulation tracks share tasks and conditions; the real-world track uses separate physical trials." width="100%">
  </picture>
</p>

<a name="documentation"></a><a name="evaluation-tracks"></a>

## 🎯 Evaluation tracks

The three simulation tracks evaluate vision-language agents, action-conditioned world models, and robot policies under matched conditions. The evaluation includes an in-distribution reference, three types of shift (visual, semantic, and behavioral), and a separate recovery condition. The shared setup shows how changes in appearance, instructions, and task requirements affect reasoning, prediction, and control. The fourth track evaluates deployment on real robots.

| Track | Guide and example |
| :---: | :--- |
| <a href="evaluation/track1_vlm/README.md"><img src="assets/tracks/t1.webp" width="44" height="44" alt="T1"></a><br>**T1** | [**Embodied Agency**](evaluation/track1_vlm/README.md) · [Example](#t1--embodied-agency)<br>VLM task probes, robot control decisions, and paired execution outcomes |
| <a href="evaluation/track2_acwm/README.md"><img src="assets/tracks/t2.webp" width="44" height="44" alt="T2"></a><br>**T2** | [**Physical Foresight**](evaluation/track2_acwm/README.md) · [Example](#t2--physical-foresight)<br>Action-conditioned video forecasts, temporal consistency, and end-effector motion |
| <a href="evaluation/track3_policy/README.md"><img src="assets/tracks/t3.webp" width="44" height="44" alt="T3"></a><br>**T3** | [**Simulation Deployment**](evaluation/track3_policy/README.md) · [Example](#t3--simulation-deployment)<br>Closed-loop task success, progress, and motion efficiency |
| <a href="evaluation/track4_real/README.md"><img src="assets/tracks/t4.webp" width="44" height="44" alt="T4"></a><br>**T4** | [**Real-World Deployment**](evaluation/track4_real/README.md) · [Example](#t4--real-world-deployment)<br>Physical trials, hardware client checks, and hosted evaluation submissions |

### From capability to execution

The [task registry](configs/tasks/tasks_24.json) describes each task using six overlapping requirements from [RoboExam](https://arxiv.org/abs/2612.15228). These cover object grounding, spatial goals, functional interaction, pose alignment, ordered stages, and coordination across objects. Shared cases let us compare capability scores with task progress and see where control metrics and actual success disagree.

### RUA harness

Track 1 builds on [e²RUA](https://arxiv.org/abs/2612.10501) to study **agentic evaluation**. An external evaluator inspects a failed episode, revises the agent’s prompts, tools, feedback, or memory, then tests the changes on held-out tasks. The executor model stays fixed. This lets researchers study how changes to the interface affect execution and explore recursive self-improvement (RSI).

<a name="quick-start"></a>

## 🚀 Quick start

Use **Python 3.10+** for the launcher. Each track runs in its own environment. Follow the [track guides](#-evaluation-tracks) for dependencies and model weights.

```bash
git clone https://github.com/roboquiz/roboquiz.git
cd roboquiz
python3 scripts/roboquiz.py --help
```

> [!TIP]
> Add `--dry-run` to a `scripts/roboquiz.py` command to preview the steps before launching a run.

Download only the [data components](#-datasets-and-assets) you need with [`scripts/download_data.py`](scripts/download_data.py). The launcher looks in `data/roboquiz` by default. Set `--data-root` or `ROBOQUIZ_DATA_ROOT` to change it. For T1 and T3, install [Isaac Sim and the simulator dependencies](simulator/README.md) first.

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

The offline check uses mock servers. After serving your checkpoint, use `t4 verify --ws-url ws://127.0.0.1:8850 --interface eef20` to check your policy's server with synthetic inputs. Submit the verified policy through the [hosted workflow](evaluation/track4_real/README.md#hosted-real-robot-evaluation-submission-guide) for official physical scores.

<a name="datasets-and-assets"></a>

## 📦 Datasets and assets

The shared simulation evaluation set contains 600 cases: 24 tasks, five conditions per task, and five cases per task and condition.

The simulator and evaluators are included in this repository. The same data components are available from [Hugging Face](https://huggingface.co/datasets/roboquiz/roboquiz) and [ModelScope](https://modelscope.cn/datasets/roboquiz/roboquiz).

| Component | Contents and download directory |
| --- | --- |
| `assets`<br>~39&nbsp;GB | USD scenes, ARX X5 robot models, objects, materials, and demo trajectories<br>`Assets/` |
| `eval_scenes`<br><0.5&nbsp;GB | Scene layouts, manifests, and initial states for 600 simulation cases<br>`eval_scenes/` |
| `track1`<br>~0.6&nbsp;GB | Agent evaluation contracts, frame slices, recovery inputs, and the 480-case VQA bank<br>`track1/` |
| `eval`<br>~278&nbsp;GB | 600 LeRobot v3.0 evaluation episodes and `EVALUATION_INDEX.json`<br>`data/eval/` |
| `train`<br>~393&nbsp;GB | 2,400 LeRobot v3.0 simulation demonstrations with three camera views at 25 Hz<br>`data/train/` |
| `real_train`<br>~68.7&nbsp;GB | LeRobot v3.0 demonstrations for 22 task datasets across three physical setups<br>`data/real_train/` |
| `ckpt_track2`<br>~2.1&nbsp;GB | Frozen AnyPos end-effector pose reader and SHA-256 manifest<br>`ckpt/track2_acwm/` |

For video-to-OpenUSD asset reconstruction, API-guided scene refinement, and model rollouts on Newton Harbor tasks, see [Real2Sim-Anything](https://github.com/ucwxb/Real2Sim-Anything).

<a name="supporting-tools"></a>

## 🔧 Supporting tools

| Resource | What you can do |
| --- | --- |
| [Workflow map](scripts/README.md) | Find the evaluator and output location for each launcher command. |
| [Simulator](simulator/README.md) | Install Isaac Sim and set up the shared simulation environment. |
| [Baselines](baselines/README.md) | Configure model adapters and training recipes. |
| [Aggregation](evaluation/aggregate/README.md) | Build capability profiles and compare results across tracks. |

<a name="repository-layout"></a>

<details>
<summary><strong>Repository layout</strong></summary>

```text
roboquiz/
├── assets/         # Figures, wordmark, and community QR code
├── configs/        # Task capability mappings and composite score anchors
├── scripts/        # Unified launcher and data downloader
├── simulator/      # Isaac Sim environment and installation scripts
├── baselines/      # Policy, world model, and AnyPos adapters
└── evaluation/     # Track 1–4 evaluators and cross-track aggregation
```

</details>

<a name="community"></a>

## 💬 Community

[Join the Discord server](https://discord.gg/yb9FccNgWV) or scan a code below for benchmark discussions, Q&A, and evaluation support.

| Discord | WeChat |
| :---: | :---: |
| <a href="https://discord.gg/yb9FccNgWV"><img src="assets/community/discord-qr.png" alt="RoboQuiz Discord invite QR code" width="160"></a> | <img src="assets/community/wechat-qr.png" alt="RoboQuiz WeChat group QR code" width="160"> |

<a name="citation"></a>

## 📚 Citation

If you use RoboQuiz, cite the technical report and the companion papers relevant to your work.

- **RoboQuiz 1.0** · [Towards General Physical Agents (PDF)](https://roboquiz.github.io/RoboQuiz-1.0.pdf)
- **e²RUA** · [Evaluating and Evolving Vision-Language Robot-Use Agents](https://arxiv.org/abs/2612.10501)
- **RoboExam** · [A Shared-Task Benchmark for Robotic Components and Systems](https://arxiv.org/abs/2612.15228)

[Download BibTeX](CITATION.bib)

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

<a name="license--third-party-notices"></a>

## 📄 License & third-party notices

See [`LICENSE`](LICENSE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for license terms of bundled components and pinned upstream dependencies.
