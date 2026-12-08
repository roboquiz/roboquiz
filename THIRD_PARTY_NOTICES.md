# Third-Party Notices

RoboExam builds on and integrates adapters/evaluation protocols for multiple open-source robotics projects. Upstream codebases are not redistributed directly unless explicitly noted; instead, `baselines/UPSTREAM_MANIFEST.json` pins each upstream repository and commit hash.

## Core Simulation & Agent Dependencies
- **RoboDojo**: https://github.com/RoboDojo-Benchmark/RoboDojo (MIT License)
- **IsaacLab**: https://github.com/ucwxb/IsaacLab (pinned commit `afca7b09d60d8beb9c1cb28b43066499940b969b`)
- **cuRobo**: https://github.com/ucwxb/curobo (pinned commit `d17b54ce32cba095c0b000c4c58777075d11de0e`)
- **XPolicyLab**: https://github.com/ucwxb/XPolicyLab (base commit `34d6135d609d46a10ccb81da24d5ddad0b4c1f7a`)
- **PyRUA-Lean**: https://github.com/embodied-foundation/PyRUA-Lean (pinned commit `20dbb21`)

## Baseline Models & Evaluators
See `baselines/UPSTREAM_MANIFEST.json` for the exact upstream repositories, commits, and license notes for all Track 2 ACWMs (Motus, Ctrl-World, LingBot-VA, IRASim, Pelican-Sim, AnyPos) and Track 3/4 Policies (G0.5, HyVLA, X-VLA, pi0.5, OpenDM, OpenWAM, Fast-WAM).
