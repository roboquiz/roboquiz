---
name: Track 4 Real-Robot Evaluation Request
about: Submit a policy or ACWM model for standardized hosted real-robot evaluation on Track 4
title: "[Track 4 Eval Request] <ModelName> (<Team/Org>)"
labels: ["track4-evaluation"]
---

## 1. Model & Team Information

- **Model / Baseline Name**:
- **Team / Affiliation**:
- **Contact Email / Handle**:
- **Training Data Used**: (e.g., `roboquiz/roboquiz` `data/real_train` subset / extra data)

## 2. Target Embodiment & Action Interface

- **Embodiment**: `Agilex Cobot Magic 2 (Piper dual-arm, ROS1)` / `Tianyi Prod 2.5 (ROS2)` / `Both`
- **Action Interface**: `joint14` (absolute joint + gripper) / `EEF20` (`eef20_chunk_v1` relative/absolute dual-arm EE + gripper)
- **Control Frequency & Chunking**: (e.g., 10 Hz / 30 Hz, full chunk / steps)
- **Observation Requirements**: (standard 3-view `head + left_wrist + right_wrist` RGB + proprioception; specify if multi-frame history is required, e.g. HyVLA 6-frame history)

## 3. Submission Mode (choose one)

- **Mode A — Checkpoint + Reproducible Server Package**
  - Checkpoint URL (Hugging Face / ModelScope / archive + SHA-256):
  - Container image or setup script + launch command aligned with `evaluation/track4_real/client/tools/*_eval_server/`:
- **Mode B — Remote WebSocket Inference Endpoint (SSH Tunnel)**
  - Preferred evaluation window (timezone & dates):
  - WebSocket adapter used (e.g., `openwam_eval_server`, `pi05_eval_server`, `xvla_eval_server`, `hyvla_eval_server`, `fastwam_eval_server`, `lingbot_eval_server`, or custom server implementing `reset` + step inference):
  - SSH tunnel public key / endpoint coordination notes (do NOT post private keys or credentials publicly):

## 4. Pre-Submission Offline Verification Checklist

Please confirm you ran these checks locally before submitting:

- [ ] Fine-tuning workflow aligned with [`baselines/policies/REAL_ROBOT_FINETUNING.md`](../../baselines/policies/REAL_ROBOT_FINETUNING.md)
- [ ] `python3 -m compileall -q tools benchmarks` passed under `evaluation/track4_real/client/`
- [ ] `python3 evaluation/track4_real/verify_server_contract.py --ws-url <your_ws_url> --interface <joint14|eef20>` (or `--offline`) printed `TRACK4_SERVER_CONTRACT_PASS`
- [ ] Offline server contract tests passed for your target `tools/*_eval_server/` adapter (3-view RGB + proprioception -> `joint14` or `EEF20` chunk)
- [ ] Handshake `ping` + `reset` + single-step inference verified locally with `tools/agilex_eval_client/run.py` (default `--dry-run`) or server unit tests
