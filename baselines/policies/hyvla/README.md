# Hy_Embodied_05_VLA

**Contributor:** RoboDojo Team | **Paper:** Hy-Embodied-0.5-VLA technical report | **arXiv:** TBD | **Original code:** https://github.com/Tencent-Hunyuan/Hy-Embodied-0.5-VLA

`Hy_Embodied_05_VLA` adapts the Tencent Hunyuan Hy-Embodied-0.5-VLA policy to XPolicyLab/RoboDojo. Integration scripts live at this directory level; the Hy-Embodied source tree is expected at `Hy-Embodied-0.5-VLA/` (set up by `install.sh`, override with `HY_VLA_ROOT`). The default and tested `action_type` for this adapter is `ee`.

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

For the next Benchmark2027 EE20 contract, source `train_config.ee20_relative_pending.sh` first and
use `./runs` from the qualification report.
`bash install.sh` then validates this existing environment without modifying
shared consumers. The following legacy upstream-only recipe uses a different
project-local environment and is not the Benchmark2027 EE20 environment.

```bash
cd XPolicyLab/policy/Hy_Embodied_05_VLA
bash install.sh
source Hy-Embodied-0.5-VLA/.venv/bin/activate
```

The policy-environment argument of the eval scripts is not a conda env: pass `uv` (which reads `deploy.yml` `policy_uv_env_path`) or an explicit Hy-Embodied project path.

## Data Processing

`process_data.sh` only computes the normalization statistics (`norm_stats.pkl`) that the policy server consumes at eval time. Hy-VLA does not use a bespoke XPolicyLab HDF5-to-LeRobot converter; use the upstream Hy-Embodied data pipeline for full data collection/conversion.

```bash
cd XPolicyLab/policy/Hy_Embodied_05_VLA
bash process_data.sh <manifest_csv> <hdf5_dir> <output_pkl> [downsample_rate] [chunk_size]

# Example: compute norm stats for a prepared RoboDojo HDF5 manifest (defaults: downsample_rate 3, chunk_size 20)
bash process_data.sh data/manifest.csv data/hdf5 Hy-VLA-RoboDojo-v3/hyvla_dojo_ckpt_v3/norm_stats.pkl 3 20
```

Relative `output_pkl` paths are resolved by the upstream script after it enters `HY_VLA_ROOT`; pass the resulting path through `deploy.yml` (`norm_path`) or `HY_VLA_NORM_PATH`.

## Training

`train.sh` does not follow the standard XPolicyLab six-argument shape: it forwards all arguments directly to the upstream `scripts/train_robodojo_umi.sh` entrypoint inside the Hy-Embodied source tree, and the run is tuned via upstream environment overrides (`EXP_ID`, `EXP_ROOT`, `PRETRAIN`, `HDF5_DIR`, `NORM_PATH`, `NUM_MACHINES`, `NPROC_PER_NODE`, `CHIEF_IP`, `INDEX`, ...).

```bash
cd XPolicyLab/policy/Hy_Embodied_05_VLA

# Single-node example
CHIEF_IP=127.0.0.1 INDEX=0 NUM_MACHINES=1 NPROC_PER_NODE=8 \
HDF5_DIR=/path/to/robodojo/hdf5 EXP_ROOT=/path/to/experiments \
bash train.sh
```

There is no `checkpoints/<bench_name>-<ckpt_name>-<env_cfg_type>-<action_type>-<seed>/` convention here: point the checkpoint path expected by `deploy.yml` (`ckpt_path`) at the trained run for evaluation. Relative `hy_root` and `ckpt_path` values are resolved against this policy directory and `hy_root`, respectively.

## Evaluation

```bash
cd XPolicyLab/policy/Hy_Embodied_05_VLA
bash eval.sh <bench_name> <task_name> <ckpt_name> <env_cfg_type> <action_type> <seed> \
  <policy_gpu_id> <env_gpu_id> <policy_uv_env> <eval_env_conda_env>

# Example: evaluate the default Hy-VLA checkpoint on stack_bowls
bash eval.sh RoboDojo stack_bowls hyvla_dojo_ckpt_v3 arx_x5 ee 0 0 0 uv <eval_env_conda_env>
```

`EVAL_ENV_TYPE=debug` runs the offline wiring check (no simulator); leave it unset or set `EVAL_ENV_TYPE=sim` for RoboDojo simulation. For split-machine deployment via `setup_eval_policy_server.sh` / `setup_eval_env_client.sh`, follow the [Deployment Flow](../../README.md#-deployment-flow).

`ckpt_name` resolution checks an explicit path, `checkpoints/`, and `Hy-VLA-RoboDojo-v3/` before falling back to `deploy.yml` `ckpt_path`.

## Configuration

Policy-specific `deploy.yml` keys worth checking before evaluation:

| Key | Notes |
|---|---|
| `hy_root` | Hy-Embodied source tree. Relative paths resolve against this policy directory; `$HY_VLA_ROOT` is used when this key is empty. |
| `ckpt_path` | Default checkpoint directory. Relative paths resolve against `hy_root`. |
| `norm_path` | Optional normalization stats path. Relative paths resolve against `hy_root`; empty uses `$HY_VLA_NORM_PATH`, then `<ckpt_path>/norm_stats.pkl`. |

Additional keys consumed by the adapter: `with_absolute`, `blend_mode`, `exc_action_size`, `exc_action_interval`, `history_cadence`, `img_history_size`, `img_history_interval`, `policy_uv_env_path`.

Policy-specific environment variables: `HY_VLA_ROOT` (Hy-Embodied source tree override), `HY_VLA_NORM_PATH` (norm-stats override when `deploy.yml` `norm_path` is empty), `HY_VLA_CKPT_PATH` (optional checkpoint override).

## Benchmark2027 prepared EE20 fine-tuning

See [BENCHMARK2027_FINETUNING.md](BENCHMARK2027_FINETUNING.md) for the native
Hy-VLA UMI initialization, prepared LeRobot v3 curated25-v4/official26 profiles,
versioned rot6D representations, masks, immutable normalization, dedicated external
uv environment, qualification status and every5000-update model-only export.
The historical curated25-v4/official26 profiles retain absolute columns and opt
out of relative/UMI transforms for old-checkpoint compatibility. The next profile
is `relative_pending`: native columns → complete rotation → UMI → relative to
current observed EE → first-two-rows rot6D. Serving applies its exact inverse
and returns native RoboDojo wxyz poses. Gripper values stay normalized01.

```bash
# Bind the replacement dataset, source-frame contract and frozen TRAIN-only
# mean/std statistics first; see BENCHMARK2027_FINETUNING.md. No old-data fallback.
source train_config.ee20_relative_pending.sh
bash train.sh --output ./checkpoints/training --dry-run
```

Use `HYVLA_DEPLOY_CONFIG=$PWD/deploy.ee20_relative.yml` for new relative checkpoints;
bind `observation_ee_reference_frame` to the checkpoint's calibrated link/tool
reference. `deploy.ee20.yml` remains for historical absolute checkpoints.
The EE20 serving caller must provide the past executed normalized gripper command
and the documented history cadence. No formal training or rollout is started by
this adaptation. CPU contract checks alone do not qualify the real GPU policy.

Training-pool diagnostics follow the native5000-update/at-most100-batch schedule.
They reuse the training loader under eval/no_grad and are explicitly logged as
held_out=false. No extra validation episodes are reserved; the final200K
checkpoint remains primary. Details and evidence are in BENCHMARK2027_FINETUNING.md.


## Authorized mix24 full-pool run (2026-10-26)

The user selected `policy_mix24_clean2400_sdk_ee20_25hz_20261025_v1`:24 scenes,2400 episodes,1,437,987 frames. Use `train_config.ee20_mix24.sh` and the versioned `train_contract.ee20_mix24_20261026.json`. The new explicit camera mapping is cam_high→top_head; wrist mappings remain unchanged. Supervision combines action_valid, source.terminal_padding, loader action_is_pad and per-channel action.mask. The original next40ms SDK labels are consumed without another target/RGB shift; the auxiliary world-relative action.ee_relative is not used. Geometry derives the existing wrist-relative row6D/UMI view from primary absolute EE20.

All2400 episodes remain training members, held_out=false. Frozen valid-cell mean/std is fitted after geometry over every numeric training window, without decoding videos; batch-merged Welford moments are checked against128 actual windows through the existing scalar fitter. It changes computation efficiency only, with no population/normalization formula change. Raw next-state pose equality was checked across all valid in-episode neighbors (maximum absolute error0). Export whole-video SHA credentials are reused with current size/stat checks; numerical and metadata SHA are freshly computed.

Native optimizer/trainer,16x8/GA1/global128,200K/warmup1K,6-frame MEM/20-step spacing,H25,model-only every5K and training-pool eval-mode every5K/max100 batches are unchanged. Final200K is primary. Data CPU acceptance, real-base strict forward/backward,16-rank IB and model-only reload remain separate launch gates. No qualification result is inferred from file existence or CPU tests. Runtime launch evidence is stored in `./runs`; the live run is `./checkpoints/training`. No rollout is authorized in this run.


### Input completeness correction before allocation

The full mix24 instruction pool contains231 distinct prompts;6 exceed the native64-token budget, with maximum111 including the native assistant suffix. The queued attempt was stopped before any GPU allocation/training, retaining its spec/logs. This profile explicitly uses tokenizer_max_length128 in BOTH the native trainer and single-GPU qualification; saved model config retains128. Other profiles keep the native default. The tokenizer algorithm, tensors, dataset membership, optimizer schedule, batch, action contract and loss are unchanged. CPU checks exercise actual native prepare_language and the original tokenizer on all instructions. Original failure is retained as native_tokenizer_preflight.json in the launch audit.

Active run after the input-completeness correction: ./checkpoints/training The v1 queued attempt was retired before GPU allocation; its metadata and evidence remain immutable.


### EE20 full-state checkpoints (next runs, 2026-10-28)

The EE20 launcher now defaults to `HYVLA_CHECKPOINT_MODE=full`. Use the isolated
`./runs` environment. It reuses the
verified GPU packages read-only and adds pinned `torchdata==0.11.0`; the existing
GPU environment and current running job are unchanged. The reviewed next-run
contract is `train_contract.ee20_mix24_fullstate_20261028.json`.

Every 5000 completed optimizer updates, **all ranks** save native Accelerate /
DeepSpeed model, FP32 master weights, AdamW moments, scheduler, optional scaler,
and uniquely named rank-local RNG (including imgaug global and per-augmenter generators) and
StatefulDataLoader/worker/prefetch states.
The same folder retains the standalone `pretrained_model/`, processor/tokenizer,
normalization statistics, config, source/provenance and SHA256 manifest. A full
checkpoint is atomically published only after every rank finishes and the files
are inventoried and hashed. Failed `.partial` directories remain failure evidence
and are rejected by the restore entry. No automatic checkpoint deletion is added.

```bash
# Same frozen bindings, science and resources as the reviewed EE20 run.
# Fresh training still initializes strictly from the original robotics UMI base.
HYVLA_EE20=1 HYVLA_CHECKPOINT_MODE=full bash train.sh --output ./checkpoints/training
# A new, nonexisting output directory; continue the completed update counter.
HYVLA_EE20=1 HYVLA_CHECKPOINT_MODE=full bash train.sh --output ./checkpoints/training --resume /ABSOLUTE/FULL_CHECKPOINT
```

Resume refuses model-only/incomplete/corrupt checkpoints and changes in source,
data/normalization, software, world size, batch/GA or loader worker topology.
The native non-EE20 training path is unchanged. `HYVLA_CHECKPOINT_MODE=model-only`
remains available explicitly for historical inference-only runs and never claims
optimizer resume support. Old model-only checkpoints cannot gain lost moments or
RNG retroactively. GPU exact-continuation qualification is recorded separately
from CPU tests; full-state training must pass it before a future formal launch.
