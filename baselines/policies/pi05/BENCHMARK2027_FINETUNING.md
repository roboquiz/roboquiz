# Benchmark2027 Pi05 EE20 fine-tuning

## Boundary and status

This adapter lives directly on branch `benchmark2027/policy-finetuning` in
RoboDojo/XPolicyLab. It uses XPolicyLab's vendored **OpenPI JAX/Flax trainer** at
`openpi/scripts/train.py`. LeRobot is the native dataset reader; it is not the
training backend. The previous external LeRobot worktree is reference only.
The legacy joint-action profiles and their launcher remain available unchanged
when the EE20 opt-in is absent.

Code/CPU contract checks do not qualify the real 3B policy or multi-node GPUs.
No formal training, AIHC submission, simulator rollout, GPU qualification,
dataset rewrite, or old-checkpoint deletion is part of this adaptation.

## Two prepared populations

| Profile | Existing canonical root suffix | Episodes | Frames | Held-out |
|---|---|---:|---:|---|
| `official26` | `pi05_ee20_official26_lerobot_v1` | 2600 | 1375816 | No |
| `curated25_v4` | `pi05_ee20_curated25_clean100_control25hz_gripper01_20261010_v4` | 2500 | 3035608 | No |

Both roots are below `${ROBOEXAM_DATA_ROOT:-./data}/dataset`.
They are already LeRobot v3 at 25Hz. Do not run the legacy HDF5 converter,
reindex them, relabel actions, or add another next-frame shift. All episodes
participate in training; these profiles have no held-out validation/test claim.
Only sampled start/end windows are decoded in bounded checks, not all videos.

The reader loads action and validity windows with identical 50-step timestamps.
Validity combines `supervision.ee_valid`, `source.action_valid`,
`source.action_mask`, inverted `source.terminal_padding` and inverted native
`action_is_pad`. Invalid payload and 12 padded coordinates are zero before
flow interpolation, target noise and loss. Loss is the global valid-cell mean,
including when the batch is sharded. Empty validity yields zero loss.

Normalization uses each population's stored `offset/scale` exactly:
`(value-offset)/scale` with epsilon zero. All rot6D coordinates retain
offset0/scale1. State is padded from20 to32 before discrete Pi05 tokenization.
Three camera streams remain RGB. No joint delta or per-arm base-frame transform
is introduced. Continuity is diagnostic only; the training log records normalized
predicted-x0/target adjacent RMS and valid fraction. Physical xyz/rotation/gripper
and chunk-boundary diagnostics are available in `ee20_continuity.py`.

## mix24 SDK EE20 profile

The additional mix24_sdk_v1 profile reads
${ROBOEXAM_TRAIN_DATA_ROOT:-./data/clean2400}
directly: 24 scenes, 2400 episodes and 1,437,987 frames at 25Hz. It uses the
recorded SDK next-boundary EE20 action. No conversion, joint FK, or second
temporal shift is applied. The head image is cam_high; the loss mask combines
action_valid, the per-coordinate action.mask, inverted
source.terminal_padding, and LeRobot's action_is_pad. The 12 internal
padding dimensions never enter flow noise or loss.

This population's affine parameters come from
meta/consumption_stats_ee20_affine.v1.json, not its stock
meta/stats.json. The task table has 231 language entries; the longest
native Pi05 prompt with a conservative 32-bin state is 250 tokens. This
profile alone uses max-token length 256 to preserve every instruction; 15
entries would exceed the older 200-token limit. All other science settings
remain those below. This profile requires its own real 8-GPU memory/backward
qualification before formal training.

## Initialization and recipe

Start from the original robotic-pretrained JAX Pi05 parameters:
`./data/public`. The strict checkpoint loader validates
parameter structure/shapes/dtypes and refuses missing non-LoRA weights.
The EE20 model keeps the original 32D action head: all parameters are trained,
including the pretrained action head. Actual loaded head samples are checked
against the initialized model before the first update and recorded in
`initialization_audit.json`. This code path is not a claim that a full3B
strict-load or inference qualification ran during CPU adaptation.

| Setting | Value |
|---|---|
| Global/effective batch | 256; no gradient accumulation |
| Optimizer updates | 60000 |
| Seed | 0 |
| AdamW | beta=(0.9,0.95), eps=1e-8, weight decay=1e-10 |
| LR | warmup1000, peak2.5e-5, decay end30000, final2.5e-6 |
| Gradient clip | 1.0 |
| Compute/parameters | Native BF16 compute; full-finetune parameter dtype follows native trainer |
| Action | physical20, internal32, chunk50, absolute column-major rot6D |
| FSDP | Native JAX mesh, fsdp_devices=8; one Python process/node, 8 GPUs/node |
| EMA / MEM / RTC | 0.99 / absent / absent |
| Image augmentation | native train-only head crop/resize/rotation and color jitter; wrist color jitter |
| Checkpoint | EMA parameter-only every5000 **completed optimizer updates**, retain all12 |

For16 GPUs, local batch128 per node and per-device batch16; for32 GPUs,
local batch64 and per-device batch8. The native loader uses disjoint seeded
process samplers and advances their epoch. This does not establish multi-host
RDMA/GPU performance. Reuse the approved image/RDMA job environment described in
`./runs`
when a future GPU job is authorized. This adaptation submits no job/template.

## Environments and invocation

CPU-only contract environment:
`./runs`, Python3.11, CPU JAX0.5.3,
Flax0.10.2, LeRobot0.4.4, Transformers4.53.2. It reuses read-only packages
(including Torch2.7.0) from `./workspace` via an isolated
read-only dependency overlay that excludes old JAX/PJRT plugins and editable OpenPI; target OpenPI source is always first on PYTHONPATH.
This is a bounded contract environment, not a clean GPU lock or GPU qualification.

Existing independent GPU uv environment:
`./runs`. The earlier qualification covered
EMA-disabled, augmentation-disabled forward/RDMA/persistence. It does not qualify
the memory/backward behavior of the updated EMA-enabled recipe.
Use the vendored `openpi/pyproject.toml` / lock as the GPU dependency reference;
do not use `./workspace` or silently run `uv sync` in the source tree.
For this JAX backend, qualify JAX CUDA devices/mesh/collectives and strict3B
load/forward/export/reload; an Accelerate/FSDP2 check belongs to the other
LeRobot backend. Accelerate1.10.1 is installed here because the LeRobot0.4.4
reader imports it, not as a replacement trainer.

```bash
# Read-only inspection; emits identities and plans, creates no run.
source train_config.ee20_official26.sh  # or train_config.ee20_curated25_v4.sh
OPENPI_UV_ENV=./runs \
JAX_PLATFORMS=cpu OPENPI_DRY_RUN=1 \
bash train.sh sim REVIEW_RUN arx_x5 ee 0 0,1,2,3,4,5,6,7
```

Formal invocation uses the same six arguments only after separate GPU qualification
and authorization. Set `NNODES`, `NODE_RANK` and
`JAX_COORDINATOR_ADDRESS` (or `MASTER_ADDR/MASTER_PORT`) once/node;
do not use torchrun's one-process/GPU wrapper. Commit reviewed source first.
The launcher rejects stale external source roots, old environments, overwrite,
optimizer resume, incorrect batch and save frequency. Source/config/data
identities and a small source archive are recorded outside Git.

## Model-only export and deployment

Output:
`./checkpoints/training`.

Temporary **parameter-only** Orbax shards go under:
`./runs`.
Only the EMA parameter subtree enters Orbax when EMA is enabled, matching native
checkpoint parameter selection; disabled-EMA compatibility exports raw parameters.
An enabled EMA config with missing averages is rejected before writing. All ranks
participate in Orbax restore, then rank zero exports JAX-tagged
`model.safetensors`, verifies hashes, removes those temporary shards and
atomically promotes the final checkpoint. No optimizer/scheduler/RNG/train-state
or resumable DCP artifact is written to the experiment checkpoint.

Artifacts: weights, model/train/processor JSON, tokenizer, population affine
stats, source archive/provenance, and an SHA256 manifest. Native
`create_trained_policy` detects the JAX safetensors tag, validates weight and
companion hashes, loads checkpoint-local processor assets, and trims actions
to20 before exactly one inverse normalization. These are **native JAX artifacts**,
not Hugging Face/LeRobot `from_pretrained` weights. Model-only export cannot
provide exact optimizer resume. Budget approximately13.5GB/checkpoint,
200GB for all12 plus transient parameter shards. The previous no-update3B export
measured13.43GB; EMA selects one parameter set, without doubling saved weights.

Evaluation opt-in: `OPENPI_DEPLOY_CONFIG=.../deploy.ee20.yml` (or EE20 data
format env), with exact `checkpoint_num` and explicit checkpoint path;
no automatic latest/best fallback. Set `OPENPI_TRAIN_CONFIG_NAME` to the
matching population. Before RoboDojo execution:
rot6D → Gram-Schmidt → proper rotation matrix → wxyz quaternion;
gripper is clipped to[0,1], target link6, environment-local world axes.
Shared robot registry defines the dual-arm layout; pose packets have width16.
Decoded image arrays are never decoded or channel-swapped in the adapter.

## Evidence and remaining qualification

Evidence root:
`./runs`.
All initial dependency/collection failures and later fixes remain there.
See the final adaptation report for exact passing check counts and identities.

Still required before an expensive run: clean GPU uv lock, strict real3B
pretrained initialization and fixed-observation inference, full3B model-only
save/reload with measured disk usage, and real multi-host CUDA/RDMA
sampler/mesh/export/reload qualification. No task performance or bitwise
JAX-versus-PyTorch equivalence is claimed by CPU contracts.

## Authorized defaults alignment (2026-10-25)

Both EE20 populations now use EMA decay0.99 and native training image augmentation.
Native OpenPI initializes EMA from the strict-loaded pretrained parameters and
updates it once per optimizer update. Export selects EMA only, with
exported_parameter_set=ema and ema_decay=0.99 in the manifest/provenance.
Raw and averaged weights are not both written; optimizer resume remains unsupported.

Pi05 augmentation uses the native preprocess_observation path: train-only
95% crop/resize and +/-5-degree head-camera rotation, plus color jitter
brightness0.3/contrast0.4/saturation0.5. Wrists receive color jitter. State,
actions and masks are unchanged. Inference augmentation remains disabled.
Processor metadata records training/inference augmentation separately.

EMA adds a live parameter-average copy under native JAX sharding. New real3B
backward, EMA-state memory and multi-node save qualification are still required
before calling this updated recipe fully GPU-qualified. The older strict
cross-run BF16 reference mismatch remains recorded, without a changed tolerance.
This defaults update submits no AIHC job or formal training/rollout.
