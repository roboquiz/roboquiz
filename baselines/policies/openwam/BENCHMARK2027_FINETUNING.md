# Benchmark2027 OpenWAM fine-tuning on the XPolicyLab branch

## Ownership and source

- RoboDojo checkout: .
- XPolicyLab checkout: ./baselines/policies
- Imported 20261008 examples retain historical dates; they do not certify this branch.
- Formal jobs should run an immutable source snapshot with both repository commits recorded;
  this is an ordinary source directory, not an additional Git worktree.
- Both use branch `benchmark2027/policy-finetuning`. No new Git worktree is required.
- Model source: `policy/OpenWAM/OpenWAM/`; training remains the native OpenWAM
  `scripts/train.py` through its official `scripts/train.sh`.
- Ported adaptation: source commit `a2dbae78e6ef1b853a8e172cce4c60b3a1b6ba5b`,
  source base `48bd67b`; XPolicyLab base `bb9a0b5f5136a74503b679af830bfd0a3a837d5c`.
- Strict masks, continuity diagnostics, reader and model-only saving retain the previous
  implementation. The vendored upstream's newer batched generation is preserved.
- This checkout is explicitly used for development at the user's request.
  Historical working changes were saved in recoverable stashes and file archives before
  switching; the separate wm/third_party reference and old training worktree are unchanged.

## Prepared data contract

Both profiles read existing **LeRobot v3.0**, 25 Hz data. They do not regenerate data
or shift controls again. The extra source validity/timing columns and camera key
`observation.images.cam_head` are deliberate deviations from an unmodified official
converter export. The native HDF5 data mode remains available as `robodojo`.

| Profile | Dataset | Episodes | Frames |
| --- | --- | ---: | ---: |
| official26 | ${ROBOQUIZ_DATA_ROOT:-./data}/dataset | 2600 | 1375816 |
| curated25_v4 | ${ROBOQUIZ_DATA_ROOT:-./data}/dataset | 2500 | 3035608 |

All episodes in each profile are training data; these are not held-out cohorts or the
complete RoboDojo official mixture. Each profile names its own immutable normalization
stats. The reader verifies population/info provenance and rejects mismatched statistics.

- Physical actions/state: EE20 absolute column-major rot6D, gripper [0,1].
- Source env-relative/world-oriented values are mapped to each arm's robot-base frame.
- Normalize XYZ with the existing pooled min/max statistics; rot6D remains identity.
- Internal model width: 80, active EE20 slots 0:10 and 34:44.
- Invalid rows, terminal padding and inactive dimensions are excluded from noise, x_t,
  flow targets and loss.
- The unchanged XPolicyLab OpenWAM adapter maps observations through the same calibration
  and converts output rot6D to a rotation matrix and wxyz quaternion before RoboDojo.
- MP4 export video is read by the native LeRobot reader. No additional RGB/BGR swap or
  private HDF5 byte decoder is added.
- Continuity remains a diagnostic metric; there is no added continuity loss.

## Current 16-GPU recipe

Two nodes x eight A800, **122 CPU cores per node**. Batch 16 per rank, accumulation 1,
effective/global batch 256; 60000 optimizer updates; seed 0; AdamW LR 1e-4,
betas (0.9,0.95), weight decay 0.01, clip 1.0; cosine warmup 3000 updates,
minimum LR ratio 0.01; BF16; DeepSpeed ZeRO2; whole-layer gradient checkpointing;
train-only color augmentation enabled (brightness/contrast/saturation0.2, hue0).
Train the DiT/action/proprio modules and retain the
upstream's frozen UMT5/VAE partition. Color augmentation was explicitly updated
on2026-10-25; existing frozen jobs/evidence retain their earlier settings.

Save model-only at 5000,10000,...,60000. Keep 12; no optimizer/DCP/training-state
persistence. Each artifact is `checkpoint_step_N.safetensors` plus a hash manifest;
config.yaml, tokenizer and normalization_stats.npy are saved alongside it.
`optimizer_resume_supported=false`; exact optimizer resume is unsupported.
Output lives under ./checkpoints/training outside Git.

## Metadata-only dry-run

The CPU validation environment is ./runs
It reuses the existing CPU torch package read-only and adds isolated OpenWAM-specific
CPU dependencies. It is not a GPU training environment.

```bash
cd ./baselines/policies/policy/OpenWAM
source profiles/benchmark2027_official26.sh
# Or: source profiles/benchmark2027_curated25_v4.sh
export OPENWAM_PYTHON=./runs
export OPENWAM_OUTPUT_DIR=./checkpoints/training
export NNODES=2 NODE_RANK=0 MASTER_ADDR=127.0.0.1
OPENWAM_DRY_RUN=1 bash train.sh RoboDojo REVIEW_RUN arx_x5 ee 0 0,1,2,3,4,5,6,7
```

Dry-run composes the actual native Hydra config, verifies data/stats metadata,
source import and effective batch, and prints the exact command. It creates no
experiment output, GPU workers, training task or model. Overrides that re-enable full
training-state saving, change checkpoint frequency or mismatch global batch fail.

## Historical runtime blockers (2026-10-23)

The audit recorded missing Python package files in
./runs and a missing Foundation safetensors file
under ./runs
These were explicit blockers, rather than a GPU qualification PASS.
The original source, CPU results and failed readiness evidence are preserved:
 ./runs

The recovery and bounded forward/export qualification below supersede those
missing-asset/environment blockers. They do not establish backward, optimizer
memory, multi-node throughput or simulator/task success. Do not substitute a
fine-tuned checkpoint for the selected Foundation initialization. The
2026-10-29 resumable recipe below is a separate, explicitly requested change
to future checkpoint persistence.

## Published RoboDojo configuration and memory controls

Reference: OpenWAM/OpenWAM-Alpha-Sim-RoboDojo revision
2c1302294e3ba8319bbdb2c803b7a27de9292d03/config.yaml.
The released task config enables color jitter0.2/0.2/0.2/hue0, enables
mot_checkpoint_mixed_attn, disables use_gradient_checkpointing, and disables
initialize_model_on_cpu. The repository's general train.yaml instead defaults
use_gradient_checkpointing=true; it is a different configuration scope.

This branch keeps whole-layer recomputation and CPU initialization enabled.
The user asked to enable color jitter and explain the memory controls, without
requesting a change to these two controls. Whole-layer recomputation wraps one
pre-attention/mixed-attention/post-attention layer body; its inner attention-only
checkpoint is suppressed to avoid nested recomputation. This trades extra
backward compute for lower retained activation memory. It is unrelated to the
model-only disk checkpoint saved every5000 steps.

CPU initialization loads the model on host memory first; the real Accelerator/
DeepSpeed prepare path subsequently places trainable computation on GPUs.
It changes startup placement/peak memory, not an instruction to train on CPUs.
Optimizer offload and activation offload remain separate flags, both disabled.

The EE20 launcher verifies jitter coefficients and its presence in the native
train reader. Native VideoColorJitter uses one factor set across each clip,
and native evaluation/inference does not apply training jitter. No channel swap
or action/state/mask/statistics rewrite is added. No job is submitted by this
configuration update.


## Numerical parity coverage (2026-10-25)

The Pi05 cross-compilation numerical finding does not establish the same failure
in OpenWAM. Current OpenWAM code passes23 bounded CPU tests for native seed,
cache, batch-generation and model-only saving seams. Two independent CPU
processes give identical output through real ActionDiT/MoT with a deterministic
stub video backbone. This is not full Foundation GPU inference.

Historical real-weight checks repeated one denoiser forward/loss after strict
reload; they did not compare the full denoising action trajectory across fresh
processes. Before the recovery below, full GPU numerical parity was NOT_VERIFIED because
the specified Foundation weight and historical GPU package files were missing.
The original NOT_VERIFIED record is retained; current evidence is recorded below. Historical fine-tuned checkpoints still
exist; they are not silently substituted for the Foundation initialization.

Generation uses explicit per-request noise seeds and resets DiT velocity cache
per generation. The action facade itself retains an execution buffer: repeated
predict_action on the same observation may pop successive actions. A fixed-input
parity test must compare engine generation with fixed noise/seed/schedule and
controlled caches, or reset the executor first. Comparing buffer pops is not
a test of kernel determinism. CPU tests and setting a seed do not establish
strict CUDA/torch.compile determinism.

Evidence and the Pi05 numerical follow-up:
 ./runs
No OpenWAM GPU task, formal training or rollout was launched for this follow-up.

## Foundation recovery and full-sampler qualification (2026-10-25)

The original Foundation revision52df4e66c82c5c8b480adcc8d01f4db7415dfb56 was
recovered from ./data/public
All eight original files were verified against the prior copy manifest; no
replacement checkpoint or network download was needed. The 24,813,767,464-byte
weight SHA256 is180a02653118b0f96da28a9cae9ec7b4c1c1e6cd0e4608b56c7b4884f8001d3d.
The old copy receipt proves it existed previously; directory timestamps do not
identify a deletion command or actor.

The existing GPU uv prefix was repaired in place:
 ./runs
Actual Python3.13.12, torch2.7.1+cu128, runtime CUDA12.8, coherent cuDNN9.7.1,
Accelerate1.15.0 and DeepSpeed0.18.9. The prefix's missing CUDA toolkit was
restored as cuda-12.8 with NVCC12.8.61 from a fully verified existing toolkit.
No OpenPI virtual environment was modified. The final uv pip check passes.
Broken old metadata/toolkit control directories are retained with reversible
evidence names, and all original failures/install logs remain outside Git.

Source564a0c1f84a443e9602ccd151a435ff1218535bb includes qualification launch
hardening and the native Wan asset-export repair. The launcher freezes source
including XPolicyLab shared helpers, sets the actual uv interpreter/PYTHONPATH,
pins all eight cuDNN libraries and CUDA_HOME, and preflights real GPU
Accelerate.get_state_dict before allocating the full model. Temporary/build,
Triton and extension caches use shared runtime/caches paths, not /tmp.
The fixed native asset hook respects existing Foundation component/tokenizer
specs, supports Foundation tokenizer/google and legacy google layouts, and
rejects a missing declared tokenizer. The qualification preflights local assets
before expensive loading/saving. Seven CPU regression controls pass.

The native model-only serializer passed in attempt3 (source0c118094), producing
weights bitwise identical to Foundation with zero optimizer updates. Reload then
exposed missing tokenizer assets. The incomplete export/failure are preserved.
Attempt4 reuses that immutable weight payload by hardlink, repairs companion
assets using the native hook, preserves the original native-save receipt and
new source snapshot, and clears external model resource paths. It does not
pretend that a new weight save or optimizer update occurred.

Complete qualification artifact (24,849,587,235 bytes,11 files):
 ./checkpoints/training
It contains weights, local tokenizer, config, normalization statistics, source
snapshot and provenance. No optimizer/training-state/RNG/DCP payload exists;
optimizer_resume_supported=false.

Job qualification-run succeeded on A800 node127.0.0.1. Two independent fresh
processes strict-reloaded all2,089 tensors and ran the full10-step joint
video/action denoising sampler twice. Repeat and cross-process action maximum
absolute differences are0; actual native sampling-noise bytes match. Processor
RGB pixels/state/prompt, tokenizer IDs and normalization stats reload exactly.
The native EE20-to-wxyz-quaternion bridge preflight passes.
Settings: batch1, seed42,33 raw frames/32 actions,9 video frames,384x320,
compile/DiT velocity cache/video decoding off. These are correctness checks
matching the current adapter, not rollout or speed-benchmark results.

Specs, identities, source snapshots, manifests, original failures and report:
 ./runs
No formal training or rollout was started. Formal16-GPU training scientific
configuration, full-finetuning partition, augmentation and5k saving cadence are
unchanged. Backward/optimizer memory, multi-node RDMA, other shapes/seeds,
torch.compile and simulation/task success remain outside this qualification.


## Qualification test artifacts retired (2026-10-26)

At the user's explicit request, the attempt3/model_only and attempt4/model_only
directories from launch_recovery_20261025_v1 were deleted after qualification.
They contained two hardlinks to the same zero-update test weight payload.
The original Foundation model and openwam_ee20_gpu environment remain intact.
All qualification logs/results/manifests are retained; the14 auxiliary asset files
are archived separately so the artifact can be rebuilt from the retained base.
The historical qualification PASS remains valid, but the test checkpoint paths
above are now retired and must not be treated as available deployment assets.

Deletion receipt and current status:
 ./runs
 ./checkpoints/training

## Selected SDK mix24, single-node eight-GPU run (2026-10-26)

The additional \`benchmark2027_mix24_sdk_single8.sh\` profile reads
\`${ROBOQUIZ_TRAIN_DATA_ROOT:-./data/clean2400}`:
24 selected scenes, 2,400 training episodes, 1,437,987 frames, 1,436,655 valid
SDK next-boundary action labels. It is a training-only population; there is no
held-out validation/test claim. The label at observation t already refers to the
next 40 ms target. The new reader uses its \`action_valid\`, \`action.mask\`, and
terminal-padding fields, the \`cam_high\` / two wrist cameras, and each video
episode's explicit \`from_timestamp\`. Packed MP4s contain unselected frames, so
cumulative selected-episode lengths can point at incorrect RGB frames.

The stats builder \`build_benchmark2027_sdk_stats.py\` fits action and state
min/max separately on this population after the arm-base frame transform;
action stats exclude all invalid rows. rot6D stays identity, gripper remains
0–1 in source and is normalized by the training transform. The chosen stats
artifact and its source hashes belong to the new run preparation directory.
Dataset files are not modified.

The single-node config requests eight A800 with effective batch 256, initially
microbatch 32 and accumulation 1. If first-step OOM occurs, retry at 16×2,
8×4, 4×8, 2×16, then 1×32, each with a new attempt path and preserved logs.
\`training.step_unit=optimizer\` keeps 60,000 optimizer updates and checkpoint
names 5000, 10000, ..., 60000 when accumulation changes. Existing profiles keep
their original micro-step behavior.

## Resumable single-node recipe (2026-10-29)

The user chose to let the running 2026-10-27 8-GPU mix24 job finish at 60k.
Its frozen source and model-only checkpoints are unchanged and cannot recover
optimizer state retrospectively. The next run may select
`profiles/benchmark2027_mix24_sdk_single8_resumable.sh` and
`OpenWAM/configs/benchmark2027_openwam_ee20_sdk_single8_resumable.yaml`.
This profile uses the same 8 A800, batch16/rank, accumulation1, effective batch128,
60k optimizer updates, seed0, data, model, loss and 5k save interval as the
running job.

At each scheduled save the native trainer writes both
`checkpoint_step_N.safetensors` (deployment weights) and
`accel_state_step_N/` (Accelerate/DeepSpeed model, optimizer, scheduler and
process RNG state). The completion marker is
`accel_state_step_N/trainer_state.json`. The latest 12 state directories are
retained, including after a normal 60k finish. Full-state artifacts can consume
tens to hundreds of GB each; the next run must budget for all 12 before launch.
The weight-only manifest remains about the safetensors file alone and is not a
full-state receipt.

For an interrupted run, point `OPENWAM_RESUME_CKPT_PATH` and
`OPENWAM_OUTPUT_DIR` at the same existing native run directory, unset
`OPENWAM_FINETUNE_CKPT_PATH`, and retain the same dataset, statistics,
batch/topology, source snapshot and 60k schedule. The launcher rejects a
missing completion marker or a different output directory. Never warm-start
from a model-only checkpoint and call it exact resume.

Four DataLoader workers can produce different camera/color augmentation after
`skip_first_batches` even when batch indices agree. The resumable profile
therefore enables per-(seed, epoch, sample index) reader randomness. CPU
regression checks show that the first batch after a mid-epoch skip has the same
sample values as uninterrupted loading. The metadata-only launch dry-run passed
with effective batch128 and full-state persistence enabled. The requested
8-GPU save/reload job was canceled before scheduling at the user's direction;
full-model/DeepSpeed exact-resume parity has not been measured. Do not label
this configuration GPU-qualified until a checkpoint is actually written and
reloaded in a future run.
