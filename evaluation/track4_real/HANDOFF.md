# Track 4 Hardware Client Setup & Verification Guide

The dual-arm real-robot evaluation client lives under [`evaluation/track4_real/client/`](client/), preserving `tools.*` and `benchmarks.utils` import paths so robot-side collection runs cleanly alongside remote GPU policy and ACWM inference servers.

## Architecture & Entrypoints

| Purpose | Entrypoint (relative to `evaluation/track4_real/client/`) |
| --- | --- |
| Agilex / Piper rollout client (`joint14` / `EE20`) | `tools/agilex_eval_client/run.py` |
| Web evaluation orchestrator, task progression & MCAP archiving | `tools/songling_eval_orchestrator/app.py` |
| PyRUA-Lean real-robot bridge & forecast dispatch | `tools/songling_eval_orchestrator/pyrua_runner.py`, `pyrua_agilex_bridge.py` |
| Policy server adapters | `tools/{openwam,pi05,fastwam,hyvla,xvla,lingbot}_eval_server/` |
| Real-robot trajectory metrics | `tools/songling_eval_orchestrator/real_metrics.py` |

Optional robot URDF paths can be supplied via `PYRUA_PIPER_URDF` and `TIANYI_GRIPPER_URDF` when using custom arm or gripper meshes.

## Deployment Checklist

1. **Robot workstation**: Configure ROS (Noetic for Piper / Jazzy for Tianyi), camera drivers, and `PIPER_ROS_WORKSPACE` (if using a custom catkin workspace). Set `PYRUA_CALIBRATION_BUNDLE` to your verified hand-eye and intrinsics calibration file.
2. **GPU inference server**: Configure the policy / ACWM environment according to [`baselines/README.md`](../../baselines/README.md), verify action dimensions and normalization statistics, and expose the server port (either directly or over an SSH tunnel configured in the orchestrator web UI).
3. **Offline smoke & unit verification** (no hardware or GPU required):

```bash
cd evaluation/track4_real/client
python3 -m compileall -q tools benchmarks
python3 tools/agilex_eval_client/run.py --help
python3 tools/songling_eval_orchestrator/pyrua_runner.py --help
python3 -m pytest -q --import-mode=importlib tools/agilex_eval_client/tests tools/songling_eval_orchestrator/tests
```

Before running live hardware trials, always run a dry-run check (`--dry-run`) to confirm ROS state topics, gripper limits, homing pose, and E-stop responsiveness on the physical cell.
