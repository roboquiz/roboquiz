# RoboExam: A Shared-Task Benchmark for Robotic Components and Systems

Official open-source release of **RoboExam** — covering the unified 24-task dual-arm manipulation simulation environment, baseline fine-tuning & inference recipes (Policies & ACWMs), the PyRUA-Lean + optional ACWM Hybrid Agent & Decision Replay toolkit, and the Track 1–4 evaluation & aggregation pipelines.

> **Note for macOS / case-insensitive filesystems**: If you are checking out alongside an older lowercase `roboexam` directory, clone into a separate parent directory so `RoboExam` does not collide with `roboexam`.

## Repository Layout

```text
RoboExam/
├── configs/                  # 24-task capability mappings and fixed composite score anchors
├── simulator/                # Unified 24-task RoboDojo / Isaac Sim environment (eval-only, no data generation)
├── baselines/                # Option-C baseline fine-tuning & inference adapters + pinned upstream patches
│   ├── policies/             # T3/T4 robot policies: G0.5, HyVLA, X-VLA, pi0.5, OpenDM, OpenWAM, Fast-WAM
│   └── acwm/                 # T2 world models + AnyPos: Motus, Ctrl-World, LingBot-VA, IRASim, Pelican-Sim
├── hybrid_agent/             # PyRUA-Lean v15 + optional ACWM forecasting tool + Decision Replay toolkit
└── evaluation/               # Track 1–4 evaluators and paper-level statistical aggregation
    ├── track1_vlm/           # T1 VLM robot-use agents (e²RUA benchmark): harness H0, probes, scorer, leaderboard
    ├── track2_acwm/          # T2 video quality, V-JEPA / subject consistency, and AnyPos EE following
    ├── track3_policy/        # T3 task outcomes, target selection, grasp/drop, stage, SPARC/jerk, PE/TE
    ├── track4_real/          # T4 real-robot scoring, motion diagnostics & hardware client
    └── aggregate/            # Capability profiles, composite scores, cross-track & bootstrap analyses
```

## Tracks & Tasks

- **24 Tabletop Manipulation Tasks** on dual-arm ARX X5 in Isaac Sim (17 inherited from RoboDojo + 7 newly designed: `find_category_outlier`, `set_button_colors`, `place_between_references`, `mirror_pair_layout`, `clear_keyboard_then_close_laptop`, `hold_water_mug`, `hold_button_until_cue`).
- **6 Overlapping Capability Tags**: Object grounding (`G`), Spatial goals (`R`), Functional interaction (`F`), Pose alignment (`P`), Order & stages (`S`), and Multiple objects (`M`).
- **5 Shared Evaluation Conditions (600 simulation cases)**: In-Distribution (`ID`), Visual OOD (`V-OOD`), Semantic OOD (`S-OOD`), Behavioral OOD (`B-OOD`), and Failure Recovery (`REC`).

## Quick Links
- Simulation setup: [`simulator/README.md`](simulator/README.md)
- Baseline setup & fine-tuning: [`baselines/README.md`](baselines/README.md)
- Hybrid Agent & Decision Replay: [`hybrid_agent/README.md`](hybrid_agent/README.md)
- Track 1–4 Evaluation: [`evaluation/track1_vlm/README.md`](evaluation/track1_vlm/README.md), [`evaluation/track2_acwm/README.md`](evaluation/track2_acwm/README.md), [`evaluation/track3_policy/README.md`](evaluation/track3_policy/README.md), [`evaluation/track4_real/README.md`](evaluation/track4_real/README.md), [`evaluation/aggregate/README.md`](evaluation/aggregate/README.md)
