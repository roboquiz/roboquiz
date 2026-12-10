# RoboQuiz: A Shared-Task Benchmark for Robotic Components and Systems

<p align="center">
  <a href="https://github.com/roboquiz/roboquiz">GitHub Code</a> •
  <a href="https://huggingface.co/datasets/roboquiz/roboquiz">Hugging Face Dataset</a> •
  <a href="https://modelscope.cn/datasets/roboquiz/roboquiz">ModelScope Dataset</a> •
  <a href="#community">WeChat Community</a>
</p>

Official open-source release of **RoboQuiz** — a shared-task benchmark evaluating **VLM High-Level Agents (Track 1)**, **Action-Conditioned World Models (Track 2)**, **Closed-Loop Robot Policies (Track 3)**, and **Real-Robot Deployment (Track 4)** on the exact same 24 dual-arm manipulation tasks and 600 standardized evaluation scenarios.

---

## Code vs. Data & Assets Split

Code and evaluation harnesses live on GitHub, while large simulation assets, Track 1 evaluation inputs, and LeRobot v3.0 datasets live on Hugging Face & ModelScope:

| Hub Component (`roboquiz/roboquiz`) | Contents & Format | Size | Used For |
| --- | --- | --- | --- |
| [`Assets/`](https://modelscope.cn/datasets/roboquiz/roboquiz) | USD scenes, ARX X5 robot models, 154+ rigid/articulated/deformable/clutter objects, materials, demo trajectories (`Traj/`) | ~39 GB | Isaac Sim closed-loop simulation (`simulator/`) |
| [`eval_scenes/`](https://modelscope.cn/datasets/roboquiz/roboquiz) | 600 lightweight episode configs (`layout.json`, `scene_manifest.json`, `task_initial_state.json`, OOD & B-OOD `trusted.pkl`, conveyor overrides) | <0.5 GB | Running all 600 standardized sim cases (ID, V-OOD, S-OOD, B-OOD, REC) |
| [`data/eval/`](https://modelscope.cn/datasets/roboquiz/roboquiz) | 600 evaluation episodes in **LeRobot v3.0** (`24 tasks × 5 splits × 5 episodes`, `1,800` MP4s, `codebase_version: v3.0`, 25 Hz) + `EVALUATION_INDEX.json` | ~278 GB | Track 2 ACWM offline eval, Track 3 PE/TE efficiency reference, Track 1 VQA/scene freeze |
| [`track1/`](https://modelscope.cn/datasets/roboquiz/roboquiz) | Track 1 (e²RUA) inputs: task/OOD-condition contracts, the 9 OOD condition files not in `Assets/`, frame-0 and REC pre-takeover slices of the recordings, compact source mappings, REC adoption, VQA bank (480 cases) | ~0.6 GB | Track 1 scene manifests, REC takeover replay, initial VQA |
| [`data/train/`](https://modelscope.cn/datasets/roboquiz/roboquiz) | 2,400 curated training trajectories (`24 tasks × 100 episodes`) in **LeRobot v3.0** (`EE20` + `Joint14` + `relative EE20`, 25 Hz, 3 cameras) | ~393 GB | Policy fine-tuning (`baselines/policies/`) & ACWM/AnyPos training (`baselines/acwm/`) |
| [`data/real_train/`](https://modelscope.cn/datasets/roboquiz/roboquiz) | 22 real-robot task datasets across 3 dual-arm embodiment setups in **LeRobot v3.0** (`646` files, depth/rosbag excluded) | ~68.7 GB | Track 4 real-robot policy fine-tuning ([`REAL_ROBOT_FINETUNING.md`](baselines/policies/REAL_ROBOT_FINETUNING.md)) |
| [`ckpt/track2_acwm/`](https://modelscope.cn/datasets/roboquiz/roboquiz) | Frozen AnyPos DINOv2+18D EE pose reader checkpoint + SHA-256 manifest | ~2.1 GB | Track 2 ACWM action-following evaluation (`ROBOQUIZ_ANYPOS_CKPT`) |

---

## Repository Layout

```text
roboquiz/
├── assets/                   # Project figures and community QR code
├── configs/                  # 24-task capability mappings and fixed composite score anchors
├── scripts/                  # Hub data downloader (download_data.py) and open-source hygiene gate
├── simulator/                # Unified 24-task ARX X5 Isaac Sim environment + install/Docker scripts
├── baselines/                # Pinned upstream baseline adapters & patches (Policies, ACWMs, AnyPos)
│   ├── policies/             # G0.5, HyVLA, X-VLA, pi0.5, OpenDM, OpenWAM, Fast-WAM, LingBot-VLA
│   └── acwm/                 # Motus, Ctrl-World, LingBot-VA, IRASim, Pelican-Sim, AnyPos reader
├── hybrid_agent/             # PyRUA-Lean + optional ACWM forecasting tool + Decision Replay toolkit
└── evaluation/               # Track 1–4 evaluators and paper-level statistical aggregation
    ├── track1_vlm/           # Track 1 VLM robot-use agents (e²RUA benchmark)
    ├── track2_acwm/          # Track 2 video quality, V-JEPA / subject consistency, AnyPos EE following
    ├── track3_policy/        # Track 3 closed-loop outcomes, subtask milestones, SPARC/jerk, PE/TE
    ├── track4_real/          # Track 4 real-robot scoring, motion diagnostics & hardware client
    └── aggregate/            # Capability profiles, composite scores, cross-track & bootstrap analyses
```

---

## Tasks, Capabilities & Splits

- **24 Tabletop Manipulation Tasks** on dual-arm ARX X5 in Isaac Sim (17 inherited from RoboDojo + 7 newly designed: `find_category_outlier`, `set_button_colors`, `place_between_references`, `mirror_pair_layout`, `clear_keyboard_then_close_laptop`, `hold_water_mug`, `hold_button_until_cue`).
- **6 Overlapping Capability Tags** ([`configs/tasks/tasks_24.json`](configs/tasks/tasks_24.json)): Object grounding (`G`), Spatial goals (`R`), Functional interaction (`F`), Pose alignment (`P`), Order & stages (`S`), and Multiple objects (`M`).
- **5 Shared Evaluation Conditions (600 cases total)**: In-Distribution (`ID`), Visual OOD (`V-OOD`), Semantic OOD (`S-OOD`), Behavioral OOD (`B-OOD`), and Failure Recovery (`REC`).

---

## Quick Start

### 1. Clone & Install Core Python Tooling

```bash
git clone https://github.com/roboquiz/roboquiz.git
cd roboquiz
pip install -e ".[test]"
```

For GPU simulation (`simulator/`), install Isaac Sim 5.1, IsaacLab, and cuRobo into a Python 3.11 environment (or build the Docker image in [`simulator/Dockerfile`](simulator/Dockerfile)):

```bash
conda create -n RoboDojo python=3.11 -y && conda activate RoboDojo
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

### 3. Run Simulator & Policy Evaluation (Track 3)

Start your WebSocket policy server on port `9999` (see [`baselines/README.md`](baselines/README.md)), then launch closed-loop simulation:

```bash
# Evaluate all 25 standardized scenarios for a task (or set ROBOQUIZ_EVAL_SPLIT=id|ood/visual|ood/semantic|ood/behavior|failure)
ROBOQUIZ_EVAL_SPLIT=all bash simulator/scripts/eval_policy.sh build_tower arx_x5 0 pi05 9999
```

CPU metrics and unit tests (no GPU required):

```bash
pytest evaluation/track3_policy -q
```

### 4. Run Track 1 (VLM), Track 2 (ACWM), & Track 4 (Real-Robot)

- **Track 1 (VLM Robot-Use Agents)**: [`evaluation/track1_vlm/README.md`](evaluation/track1_vlm/README.md) — download `--components assets eval_scenes track1` (no raw HDF5 needed), build the 600 scene manifests with `evaluation/track1_vlm/scripts/build_roboquiz600.py`, then run `scripts/run_track1.sh MODEL GPUS` from the Track 1 directory (see `evaluation/track1_vlm/docs/DATA.md`).
- **Track 2 (World Model Evaluation)**: [`evaluation/track2_acwm/README.md`](evaluation/track2_acwm/README.md) — evaluate PSNR, SSIM, M-MSE, V-JEPA, Subject Consistency, and AnyPos EE following via `python3 -m acwm_eval.evaluate_cli` against `$ROBOQUIZ_EVAL_DATA_ROOT` (`baselines/acwm/irasim/` provides an end-to-end world model recipe).
- **Track 4 (Real-Robot Deployment)**: [`evaluation/track4_real/README.md`](evaluation/track4_real/README.md), [`evaluation/track4_real/HANDOFF.md`](evaluation/track4_real/HANDOFF.md), [`baselines/policies/REAL_ROBOT_FINETUNING.md`](baselines/policies/REAL_ROBOT_FINETUNING.md) & `evaluation/track4_real/verify_server_contract.py` — real-robot policy fine-tuning recipes, Piper/Tianyi deployment client, WS contract verifier, and trajectory metrics.
- **Baselines & Hybrid Agent**: [`baselines/README.md`](baselines/README.md) & [`hybrid_agent/README.md`](hybrid_agent/README.md).
- **Cross-Track Aggregation**: [`evaluation/aggregate/README.md`](evaluation/aggregate/README.md).

---

## Repository Hygiene Check

Before pushing changes, verify zero site-private paths, IPs, tokens, or broken documentation links:

```bash
python3 scripts/check_repo_hygiene.py
```

## Community

Join the **RoboQuiz WeChat Group** for benchmark discussions, Q&A, and Track 4 hosted real-robot evaluation coordination:

<p align="center">
  <img src="assets/wechat_qr.jpg" alt="RoboQuiz WeChat Group QR Code" width="260" />
</p>

## License & Third-Party Notices

See [`LICENSE`](LICENSE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for license terms of bundled components and pinned upstream dependencies.
