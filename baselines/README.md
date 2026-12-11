# RoboQuiz Baselines (`baselines/`)

This directory contains optional recipes for reproducing baseline results. The [evaluation launcher](../scripts/README.md) also accepts predictions or a compatible policy server from your own model. Upstream implementations are installed separately at pinned revisions.

## Setup an Upstream Baseline

```bash
bash baselines/setup_baseline.sh <baseline_name>
```

See [`UPSTREAM_MANIFEST.json`](UPSTREAM_MANIFEST.json) for all supported names, pinned commits, and licenses. Set `ROBOQUIZ_TRAIN_DATA_ROOT` (after running `python3 scripts/download_data.py --components train`) to train against the 2,400-episode LeRobot v3.0 dataset (`data/train/`).

## Policies (`baselines/policies/`)

- `g05`, `hyvla`, `xvla`, `pi05`, `opendm`, `openwam`, `fastwam`, `lingbot_vla`, and `common/` (shared policy server, data utilities, and real-robot training scripts).
- For Track 4 real-robot fine-tuning across `pi05`, `fastwam`, `hyvla`, `xvla`, `openwam`, and `lingbot_vla`, see [`policies/REAL_ROBOT_FINETUNING.md`](policies/REAL_ROBOT_FINETUNING.md).

## Action-Conditioned World Models & Reader (`baselines/acwm/`)

- `motus`, `ctrl_world`, `lingbot_va`, `irasim`, `pelican_sim`, and `anypos_reader` (the DINOv2+18D EE reader used in Track 2).

## Standalone XPolicyLab Setup Notes

When running policy servers from a standalone upstream `XPolicyLab` clone:
1. Overlay `baselines/policies/<policy>/` onto `XPolicyLab/policy/<PolicyName>/` (and `baselines/policies/common/client_server/` onto `XPolicyLab/client_server/` if needed).
2. Symlink `<repo>/simulator/env_cfg` to `<XPolicyLab_parent>/env_cfg` so `utils/process_data.py` can resolve `env_cfg/robot/_robot_info.json`.
3. Ensure `msgpack-numpy` and `pydantic` are installed in the policy server Python environment.
