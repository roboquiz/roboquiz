# OpenDM

**Contributor:** XPolicyLab Team | **Paper:** DM0.5 technical report | **arXiv:** TBD | **Original code:** [Dexmal OpenDM](https://gitlab.dexmal.com/robotics/opendm)

The legacy evaluation adapter runs `mm-robodojo` with the XPolicyLab WebSocket policy server. The legacy checkpoint supports RoboDojo simulation only: Dual ARX5 (`arx_x5`), joint control, and absolute actions. The pinned upstream OpenDM source is vendored under `opendm/`; see [`baselines/UPSTREAM_MANIFEST.json`](../../UPSTREAM_MANIFEST.json).

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

The default environment uses Python 3.10, PyTorch 2.11.0, torchvision 0.26.0, and CUDA 12.8 wheels:

```bash
cd XPolicyLab/policy/OpenDM
bash install.sh
conda activate opendm
```

PyTorch SDPA is used by default, so `flash-attn` is not required. Set `OPENDM_INSTALL_FLASH_ATTN=1` before running `install.sh` only if you explicitly switch the vision attention implementation.

## Data Processing

The benchmark2027 EE20 profile consumes the already prepared LeRobot v3 curated25_v4 export. Its `cam_head` key and validity/source/time columns deliberately extend the stock converter schema. `process_data.sh` validates that export without shifting targets or recomputing statistics; see [the fine-tuning contract](BENCHMARK2027_FINETUNING.md#frozen-data-and-initialization).

Legacy `mm-robodojo` evaluation still consumes observations online and needs no conversion.

## Training

EE20 fine-tuning now uses the vendored official OpenDM model and `DMTrainer`, with baseline-local data/mask/normalization and checkpoint persistence. The retained DM05 recipe, initialization SHA, dedicated uv environments, CPU audit and bounded GPU checks are specified in [BENCHMARK2027_FINETUNING.md](BENCHMARK2027_FINETUNING.md).

Metadata-only inspection (does not start training):

```bash
OPENDM_PYTHON=./runs \
  bash train.sh RoboDojo REVIEW_ONLY arx_x5 ee 0 0
```

Use `OPENDM_INSTALL_PROFILE=benchmark2027` with `install.sh` to verify the dedicated uv environment; creation is explicit through `OPENDM_ENV_ACTION=create` and refuses an existing environment. The legacy conda installer remains available for the joint/MEM evaluation checkpoint.

## Model Assets

| Item | Value |
| --- | --- |
| Model name | `mm-robodojo` |
| Version | `v1` |
| Repository | [TalentBoy/mm-robodojo](https://huggingface.co/TalentBoy/mm-robodojo) |

Download `v1` from Hugging Face into the local checkpoint directory:

```bash
huggingface-cli download TalentBoy/mm-robodojo \
  --revision v1 \
  --local-dir ./checkpoints/mm-robodojo
```

The adapter expects the complete Hugging Face-style directory at:

```text
policy/OpenDM/checkpoints/mm-robodojo/
```

It must include model/config, processor/tokenizer files, and the matching `norm_stats.json`. The adapter also accepts a checkpoint directory as `ckpt_name` or through `MODEL_PATH`.

Model contract:

| Item | Value |
| --- | --- |
| Benchmark | RoboDojo simulation |
| Robot | Dual ARX5 (`arx_x5`) |
| Cameras | head, left wrist, right wrist RGB |
| State/action | 14-D: left arm 6, left gripper 1, right arm 6, right gripper 1 |
| Action semantics | absolute joint position |

The vendored OpenDM code remains under Apache-2.0. The `mm-robodojo` weights are distributed under the repository's MM-RoboDojo Community License, together with the upstream DM05/Gemma terms identified in its `NOTICE` and `THIRD_PARTY_NOTICES.md` files.

## Evaluation

Run one RoboDojo simulator task from this policy directory:

```bash
EVAL_ENV_TYPE=sim bash eval.sh \
  RoboDojo <task_name> mm-robodojo \
  arx_x5 joint 0 <policy_gpu_id> <env_gpu_id> opendm <robodojo_env>
```

For example, using policy GPU 0 and simulator GPU 1:

```bash
EVAL_ENV_TYPE=sim bash eval.sh \
  RoboDojo stack_bowls mm-robodojo \
  arx_x5 joint 0 0 1 opendm RoboDojo
```

The policy server can also be started independently with `setup_eval_policy_server.sh`; use the standard split-machine workflow linked above.

Each OpenDM policy-server instance currently supports one active RoboDojo
evaluation client. Although observation and history state is keyed by
`(evaluation_id, env_idx)`, RoboDojo environment reset still invokes a
server-wide policy reset. Do not share one policy-server instance between
concurrent evaluation clients; start a separate instance for each evaluator.

## Configuration

The runtime settings required by `v1` are fixed in [deploy.yml](deploy.yml) and should not be changed. `MODEL_PATH` and `NORM_STATS_PATH` may be used to select local model assets.

## Limitations

- Simulation only; real-robot deployment and safety controls are out of scope.
- The legacy checkpoint supports `arx_x5`/`joint`; the benchmark2027 model-only profile supports `arx_x5`/`ee` (EE20 converted to wxyz before execution). Pass an explicit checkpoint step directory; no mutable latest-checkpoint lookup is used for EE20.
- Batch API calls are processed serially by the model adapter.
- One active evaluation client is supported per policy-server instance; concurrent evaluators require separate server instances.
- The checkpoint checksum, GPU-memory requirement, and benchmark score are pending.
- Request logging, cloud deployment, and distributed evaluation are intentionally outside the public policy adapter.

## EE20 model-only deployment

`setup_eval_policy_server.sh` accepts the dedicated uv path as argument8. `action_type=ee` selects `deploy_ee20.yml`, disables history and loads the saved processor/statistics. State grippers must already be past-command normalized01. Output rot6D is orthogonalized with Gram-Schmidt and converted to wxyz quaternion action dictionaries by the shared robot-dimension helpers. No simulator rollout was authorized for this adaptation.

## Joint14 absolute fine-tuning profile (2026-10-26)

The prepared LeRobot v3 mix24 export also contains independent physical
`observation.joint`/`action.joint` fields and `action.joint_valid`. The joint
labels come from official recorded action targets or self-recorded applied
controls. Select these fields directly; never truncate EE20, run IK, copy the
current state into targets, or apply another temporal shift.

`profiles/benchmark2027_mix24_joint14_v1.sh` explicitly selects
`DM05_ACTION_REPRESENTATION=joint14_abs`. Physical actions are left6+gripper,
right6+gripper, in radians/normalized01. The same pretrained 32D action expert is
loaded strictly, with18 padded dimensions excluded from noise/x_t/loss.
The mask combines joint_valid, terminal padding, exclusive episode bounds, and
optional Joint14 dimension masks; the EE20 action.mask is never sliced into it.
Normalization uses the selected population's observation.joint/action.joint
q01/q99 via native OpenDM arithmetic (epsilon1e-6), with clipping disabled as in
the approved training contract. No rot6D identity override applies to joints.

This is a dataset-key view over the immutable prepared export, not a data rewrite.
It reuses the same LeRobot v3 episode/task/video indexing and standard RGB MP4
reader; XPolicyLab's legacy encoded HDF5 image buffers do not enter this path.
No video re-encoding or second RGB offset is introduced.

Safe inspection (no model initialization or training):

```bash
source profiles/benchmark2027_mix24_joint14_v1.sh
CUDA_VISIBLE_DEVICES='' "$OPENDM_PYTHON" benchmark2027_train.py
bash train.sh RoboDojo joint14_inspect arx_x5 joint 0 ''
```

CPU acceptance, with an owned output outside Git:

```bash
source profiles/benchmark2027_mix24_joint14_v1.sh
DM05_AUDIT_DIR=./checkpoints/training \
  bash process_data.sh
```

The explicit profile defaults to1x8 GPUs, microbatch8, accumulation2, global128;
60k/fullFT/seed0/AdamW/peakLR2.5e-5/warmup1000/decayend30000/floor2.5e-6,
BF16 compute/FP32 master/nativeFP32MSE, GC, MEM/RTC/EMAoff remain unchanged.
The ordinary trainer is still native OpenDM DMTrainer. The profile defaults to
inspect; qualification and formal entry require their existing explicit modes,
fresh output, and allocated GPU resources.

The historical model-only profile saves every5k and carries joint14_contract.json,
processor/tokenizer, normalization_stats.json, source/config/provenance and
SHA manifest. EE20 checkpoints are rejected by Joint14 reload. CPU tests cover
the persistence path with tiny tensors; full native weights/GPU forward and
save/reload require separate Joint14 GPU qualification before formal use.

The Joint14 profile also exports OPENDM_DEPLOY_CONFIG pointing to its
new deployment file. For a future Joint14 model-only deployment, use deploy_joint14.yml with
action_type=joint and action_representation=joint14_abs, and point model_path
at the exported checkpoint. This selects the no-MEM Joint14 adapter. The
original official14D/MEM adapter remains the default for its own checkpoints.
Joint14 outputs go through shared pack/unpack helpers directly, without
rot6D/Gram-Schmidt/quaternion conversion. Do not enable MEM for a no-MEM
checkpoint. Evaluation scopes are kept separate in the adapter observation cache.

This adaptation does not stop/reconfigure existing EE20 jobs and does not
reinterpret or resume their checkpoints as Joint14. Start any future Joint14
run from the same qualified robotic base under a new identity.


### Resumable checkpoints (2026-10-28)

New training launches default to DM05_CHECKPOINT_MODE=full_state. Every5k checkpoint
keeps the inference export plus native optimizer, scheduler, all-rank RNG, TrainerState
and data-continuation metadata. Exact resume requires matching data/code/dependencies
and topology/batch; use DM05_RESUME_FROM_CHECKPOINT and a fresh DM05_OUTPUT.
The existing model-only running job is unchanged and cannot acquire missing historical
optimizer state. See the resumable persistence section of BENCHMARK2027_FINETUNING.md
and the bounded benchmark2027_resume_proof.py qualification.
