# RoboExam Baselines (`baselines/`)

Following Option C (pinned upstream + first-party RoboExam adapters/patches), this directory stores all fine-tuning recipes, data adapters, configs, inference wrappers, and minimal upstream patches without redistributing large third-party repositories.

## Setup an Upstream Baseline
```bash
bash baselines/setup_baseline.sh <baseline_name>
```
See [`UPSTREAM_MANIFEST.json`](UPSTREAM_MANIFEST.json) for all supported names, pinned commits, and licenses.
Use `ROBOEXAM_UPSTREAM_REPO` to fetch the same pinned commit from an alternate
Git checkout or mirror. Existing local copies of the commit can be used offline.

## Policies (`baselines/policies/`)
- `g05`, `hyvla`, `xvla`, `pi05`, `opendm`, `openwam`, `fastwam`, and `common/` (shared XPolicyLab server & Mix24 WAM training utilities).

## Action-Conditioned World Models & Reader (`baselines/acwm/`)
- `motus`, `ctrl_world`, `lingbot_va`, `irasim`, `pelican_sim`, and `anypos_reader` (the frozen DINOv2+18D EE reader used in Track 2).

## Standalone XPolicyLab Setup Notes
When running policy servers from a standalone upstream `XPolicyLab` clone (with `baselines/setup_baseline.sh` or manual clone):
1. Overlay `baselines/policies/<policy>/` onto `XPolicyLab/policy/<PolicyName>/` (and `baselines/policies/common/client_server/` onto `XPolicyLab/client_server/` if needed).
2. Symlink `<RoboExam>/simulator/env_cfg` to `<XPolicyLab_parent>/env_cfg` so `utils/process_data.py` can resolve `env_cfg/robot/_robot_info.json`.
3. Ensure `msgpack-numpy` and `pydantic` are installed in the policy server Python environment.
