# Third-Party Notices

RoboExam builds on and integrates adapters/evaluation protocols for multiple open-source robotics projects. Upstream codebases are not redistributed directly unless explicitly noted; instead, `baselines/UPSTREAM_MANIFEST.json` pins each upstream repository and commit hash.

## Core Simulation & Agent Dependencies
- **RoboDojo**: https://github.com/RoboDojo-Benchmark/RoboDojo (MIT License)
- **IsaacLab**: https://github.com/ucwxb/IsaacLab (pinned commit `afca7b09d60d8beb9c1cb28b43066499940b969b`)
- **cuRobo**: https://github.com/ucwxb/curobo (pinned commit `d17b54ce32cba095c0b000c4c58777075d11de0e`)
- **XPolicyLab**: https://github.com/ucwxb/XPolicyLab (base commit `34d6135d609d46a10ccb81da24d5ddad0b4c1f7a`)
- **PyRUA-Lean**: Bundled under [`hybrid_agent/pyrua_lean/`](hybrid_agent/pyrua_lean/) (Apache-2.0 License)

## Baseline Models & Evaluators
See `baselines/UPSTREAM_MANIFEST.json` for the exact upstream repositories, commits, and license notes for all Track 2 ACWMs (Motus, Ctrl-World, LingBot-VA, IRASim, Pelican-Sim, AnyPos) and Track 3/4 Policies (G0.5, HyVLA, X-VLA, pi0.5, OpenDM, OpenWAM, Fast-WAM).

## License files retained in this source tree

- Track 1 includes the MIT-licensed GPT-as-Policy source and its third-party dependency notices in `evaluation/track1_vlm/vendor/gpt_as_policy`.
- The Track 4 client carries its Apache-2.0 license in `evaluation/track4_real/client/LICENSE`.
- PyRUA-Lean carries its Apache-2.0 license and upstream notices in `hybrid_agent/pyrua_lean`.

The [pinned XPolicyLab tree](https://github.com/ucwxb/XPolicyLab/tree/bb9a0b5f5136a74503b679af830bfd0a3a837d5c) carries Apache-2.0 terms for OpenDM, OpenWAM, OpenPI, and X-VLA, MIT terms for FastWAM, and a G0.5 notice specifying a non-commercial community license and limited patent license. Review the applicable baseline terms before distributing the related patches or artifacts.

The published [Pelican-Sim1.0 source](https://github.com/Open-X-Humanoid/Pelican-Sim1.0/tree/d842715dc8bc463111b25d0e5e47a88c7e7af794) carries Apache-2.0 terms. Checkpoint and dataset terms follow their respective releases. The AnyPos Reader in this repository targets a historical source revision. The original reader checkout at that revision includes the MPL-2.0 license. Access to an authorized mirror or checkout is required when the origin is unavailable. The currently public AnyPos repository does not contain the pinned revision.

The pinned [Motus license](https://raw.githubusercontent.com/thu-ml/Motus/88f6fe30c62af033874b0a2e48ad1cbdaf12cfdf/LICENSE), [LingBot-VA license](https://raw.githubusercontent.com/robbyant/lingbot-va/7c6ffa9bfc4b83582cafc860fab4c82cc7deeeeb/LICENSE.txt), and [IRASim license](https://raw.githubusercontent.com/bytedance/IRASim/c72b6dade6fcd65971e0aa8ab49ea39b15108c90/LICENSE) specify Apache-2.0. The pinned [Ctrl-World license](https://raw.githubusercontent.com/Robert-gyj/Ctrl-World/99fb20683fd79dfa6d0c6feb9d49c6c55eecd50d/LICENSE.txt) specifies MIT.
