# Benchmark2027 DM0.5 adaptation

## Ownership and official implementation

Work in `.` and its `XPolicyLab`
checkout on `benchmark2027/policy-finetuning`; no extra Git worktree.
The baseline is `policy/OpenDM`, not `Dexbotic_DM0` or the Pi05 trainer.
Upstream source: Dexmal OpenDM commit `5186ad7738d3cd0161ad35f98e84621a93844355`.
The model remains `DM05ForConditionalGeneration`; optimization uses the official
`opendm.trainer.trainer.DMTrainer` and Hugging Face `Trainer.train()`.
Baseline-local subclasses supply the existing data contract, scheduler, and model-only I/O.
No custom optimization loop or Pi05/OpenPI trainer is introduced.

The original 14D joint/MEM evaluation adapter remains available. `action_type=ee`
selects the EE20 model-only contract and `deploy_ee20.yml`. One evaluator per policy
server remains the supported boundary. No simulator rollout is part of qualification.

## Frozen data and initialization

Set `DM05_DATASET_ROOT` to the curated EE20 dataset. The default is
`${ROBOQUIZ_DATA_ROOT:-./data}/pi05_ee20_curated25_clean100_control25hz_gripper01_20261010_v4`.
It is LeRobot v3: 25 scenes x 100 clean-success episodes, 3,035,608 frames, 25Hz,
7,500 MP4 videos. All 2,500 episodes are training data; this is not a held-out set.
The prepared export deliberately adds validity/source/time columns and uses
`observation.images.cam_head` alongside the two wrist cameras. These extend the
stock converter schema; `process_data.sh` audits the prepared data without
re-conversion, a second target shift, or recomputing normalization.

- Actions are already the recorded future40ms control targets transformed by FK.
  The current action row is used; no next-observation substitution.
- Source EE poses remain in their existing coordinate frame. No new robot-base
  calibration or joint delta transform is introduced.
- State grippers are normalized01 past commands, not measured openings.
- Authoritative validity matches the previous DM05 configuration:
  `supervision.ee_valid AND NOT source.terminal_padding`, further intersected with
  the exclusive episode boundary and the active 20 dimensions.
  The original-recorder `source.native_action_valid` and `source.action_mask`
  remain traceability fields, not replacements for recovered EE supervision.
- Exactly 2,921,897 rows have valid target supervision. Invalid/terminal/padding
  values are sanitized before noise, x_t, flow target and loss. MSE subtraction and
squaring stay FP32, as in native CUDA-autocast F.mse_loss. All-invalid rows
  contribute finite zero loss; the extra12 dimensions have zero loss gradient.
- One existing population normalization is used for both state and action:
  `meta/stats.json`, SHA256 `5b6b714d1dd32bbaa8ffd603a8ff46f304c662c0bacd0ca0b506cbd7d1527155`.
  XYZ/grippers use the prior affine q01/q99 scheme without clipping; rot6D stays identity.
- MP4 is decoded as standard RGB. Raw XPolicyLab HDF5 image buffers do not flow
  through this reader; any such future converter must use the shared RGB helpers.

Use `DM05_BASE` to locate the frozen base assets. The default is `./pretrained_models/dm05`.
The robotics-pretrained DM05 base bytes are unchanged:
SHA256 `8a5f81e751ecb52c018f634ffd3c6a61a420f70f1faa09eadecfb3bb5b1c8226`.
Native initialization removes the single LeRobot wrapper `model.` from weight
names, materializes only declared tied embedding aliases, and performs strict
key/shape/payload equality checks. No projection head or missing parameter is
randomly initialized. `mm-robodojo` is the legacy evaluation checkpoint, not this
new fine-tuning initialization.

## Preserved DM05 scientific recipe

| Setting | Confirmed DM05 profile | Official OpenDM default where different |
| --- | --- | --- |
| Updates / effective batch | 60,000 / 256 | default100,000 / configured by experiment |
| Parameters | full FT, embeddings trainable | embeddings frozen by default |
| Optimizer | AdamW, beta(0.9,0.95), eps1e-8, wd1e-10, clip1 | same optimizer constants |
| LR | peak2.5e-5, warmup1000, decay end30000, floor2.5e-6 | cosine_with_min_lr over configured duration |
| Seed | 0 | trainer default42 |
| Precision | FP32 master parameters, BF16 compute, TF32 off | experiment configurable |
| Grad checkpointing | VLM and action expert on | on |
| Representation | physical20 EE absolute column-major rot6D; internal32 | base14, relative default |
| MEM / RTC / EMA | disabled | experiment-dependent |
| Continuity | physical target XYZ/gripper/rotation diagnostics, no extra loss | baseline extension |

This recipe is retained from the confirmed DM05 run, not copied from the Pi05
profile. The official model's attention and diffusion operators are retained.
The optional `force_fp32_action_path` remains off as in the prior DM05 run;
this adaptation does not silently change the agreed precision study.

The native distributed backend is FSDP1 HSDP, 8-way shards per node and2-way
replication, using OpenDM/HF/Accelerate. This replaces the previous LeRobot
FSDP2 plumbing while preserving the optimizer/objective/global batch.
Only the loss-bearing model root is FSDP-wrapped, matching the native trainer's
non-auto-wrapped structure. VLM prefix K/V tensors escape decoder layers through
cache mutation, and the suffix directly accesses action projection parameters;
individual decoder wrapping misses backward hooks. Native non-reentrant VLM/AE
activation checkpointing stays enabled. Microbatch4 x16 ranks x4 accumulation
preserves effective batch256 while leaving memory for root-only parameter gathers.
Torch2.7's HSDP initializer requires a non-None wrapping policy or explicit
process groups. The Accelerate plugin receives a policy that declines all child
wraps, enabling Torch's native node-local/inter-node group construction while
retaining exactly one wrapped root.
Actual group sizes, backward/update and collective export require GPU evidence.

The shared robot registry is still used to validate dual-X5 arms and grippers.
Its pack/unpack helpers use joint-width6 even in EE mode; like the Pi05/OpenWAM
adapters, the EE20 boundary directly reads/emits the standard pose dictionaries
with xyz+wxyz width7. The shared registry and helpers remain unchanged.

## Environment boundary

- CPU overlay: `./runs`; it reuses the verified
  `lerobot_ee20_cpu` dependencies read-only, with OpenDM dependencies isolated.
- GPU environment: `./runs`.
  The profile pins torch2.7.1+cu128/torchvision0.22.1 and the official OpenDM
  transformers5.3.0/accelerate1.14.0. The upstream recipe pins torch2.11; the
  selected2.7.1 CUDA12.8 build matches the prior DM05 dependency generation and
  must pass current-code GPU checks before being called qualified.
- No shared environment is upgraded. Missing/corrupt historical package payloads
  are recorded as failures, not reused as qualified assets.
- CPU or CUDA-build import checks do not establish GPU availability or RDMA.

Inspect without starting training:

```bash
cd ./baselines/policies/policy/OpenDM
OPENDM_PYTHON=./runs \
  bash train.sh RoboDojo REVIEW_ONLY arx_x5 ee 0 0
```

CPU data/processor/mask audit:

```bash
DM05_AUDIT_DIR=./runs \
  bash process_data.sh
```

## Checkpoint persistence (historical model-only profile)

Production checkpoints occur at 5000,10000,...,60000 under
`<experiment>/checkpoint-N/`. They contain a single `model.safetensors`, native
config, processor/tokenizer, `ee20_contract.json`, immutable normalization stats,
training recipe, source/config/provenance snapshots and SHA256 manifest.
No optimizer, scheduler/RNG, `training_state` or DCP shards are persisted.
Every rank joins collection before rank-zero serialization. Declared tied aliases
are checked for byte equality and re-shared before export, avoiding a redundant
embedding copy. Qualification's pre-save reference explicitly applies the native
LLM/vision/action runtime backend setter; the action constructor defaults to eager
even when the intended saved action backend is SDPA. A partial directory
is retained as failure evidence; a complete checkpoint is atomically promoted.

`model_only_inference_checkpoint=true`, `optimizer_resume_supported=false`.
Step60000 is the primary checkpoint; intermediate5k snapshots are diagnostic,
not selected using test results. Fresh runs refuse automatic resume. The old
native experiment's final `save_state()` and auto-resume behavior are bypassed,
while its actual trainer loop is retained.

Formal training requires explicit `DM05_RUN_MODE=formal`/`--formal`, 16 distributed
ranks, and a fresh experiment path. This task invokes neither.

## GPU qualification and recovery

The task authorizes one A800 and, if needed, two8-GPU nodes, at most2 optimizer
updates per GPU mode and a total GPU-qualification wall clock of2 hours.
The clock starts at first GPU submission; record both queue and execution times.
Single-card checks use actual base weights: strict load, true forward, invalid-NaN
invariance, model-only save, separate reload and fixed-observation/fixed-noise
inference equality. The multi-node check must prove actual NET/IB, all16 rank
identities, 8x2 HSDP grouping, true model update and collective model-only export.
One initial qualification update leaves one update for bounded recovery.

Preserve failed commands/logs/job identities. Diagnose, repair only the relevant
engineering boundary, re-run affected checks and continue within the remaining
wall-clock/update allowance. Do not choose another base or dataset, loosen masks,
re-enable optimizer saves, or start a formal run as a workaround.

Evidence and final statuses:
`./runs`.
Actual CPU/GPU results and remaining blockers must be read there; this document
does not turn an unexecuted GPU/debug/simulator check into PASS.


## Authorized mix24 training population (2026-10-26)
Source profiles/benchmark2027_mix24_v1.sh before inspection or launch.
The immutable policy_mix24_clean2400_sdk_ee20_25hz_20261025_v1 population
has 24 scenes,2400 episodes,1437987 frames and1436655 valid targets.
Use cam_high,left/right wrist; action_valid AND NOT terminal/boundary padding
AND action.mask, then pad12 internal dimensions with false.
Use meta/consumption_stats_ee20_affine.v1.json (SHA de359c963e7efc0773b6120bdff6c8173e0747a91eb9251f3732b58d87f626b4),
including explicit affine offsets/scales and identity rot6D, without clipping.
Current row already targets t+40ms: never shift again. State gripper is recorded
current gripper01. All2400 episodes train; no held-out or success claims.
The previous60k/256 batch/16GPU HSDP scientific recipe and5k model-only cadence
remain unchanged. No rollout is implied by training authorization.


## DataLoader runtime guard (2026-10-26)
Use a unique short node-local TMPDIR, e.g. mktemp -d /tmp/dm05.n0.XXXXXX. Long run paths overflow AF_UNIX tensor-IPC socket names. Before RDMA/training, exercise actual Listener and real 4-worker/prefetch2/persistent loader on the selected dataset. Bound production loader batch wait to180seconds; preserve tracebacks. Node wrapper watchdog bounds startup/no-step-progress waits and allows a separate longer model-export window. These are runtime safeguards; dataset/masks/sampler/global batch/science and5k model-only cadence are unchanged.


## User-authorized single-node8,global128 (2026-10-26)
Use profiles/benchmark2027_mix24_single8_b128.sh. Root-only FSDP1 FULL_SHARD8 replaces2x8 HSDP. Preferred per-GPU microbatch8,accumulation2 gives global128. On actual CUDA OOM only, bounded qualification may fall back to4x4,2x8,1x16; global128 stays fixed. All other science,base,mask,normalization,60k optimizer updates,LR/warmup schedule and5k model-only cadence remain unchanged. This halves formal sample presentations to7.68million relative to global256, without silently rescaling LR. Multi-GPU qualification also uses the formal4worker DataLoader. Single-node NCCL checks are not inter-node RDMA qualification.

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


## Resumable full-state persistence (2026-10-28)

The new default is DM05_CHECKPOINT_MODE=full_state. The historical model_only
mode is explicit compatibility only. The native OpenDM DMTrainer and HF Trainer
save/load the optimizer, scheduler, per-rank Python/NumPy/Torch CPU/CUDA RNG,
TrainerState/callback state and training arguments. BF16 has no active GradScaler;
native scaler persistence is retained when applicable. Data continuation uses
native deterministic epoch replay/batch skip (ignore_data_skip=false). The reader
and collator have no worker-local stochastic augmentation. Same data bytes,
metadata, topology, microbatch/accumulation, seed, scientific recipe and dependency
versions are required; resume validation checks these and all checkpoint hashes.

Every5000 updates a checkpoint is staged under checkpoint-N.partial, verified,
then atomically promoted to checkpoint-N. The inference model/processor/tokenizer,
Joint14 contract, normalization and provenance remain. Additional files include
pytorch_model_fsdp.bin, optimizer.bin (one rank0 full state, not eight replicas),
scheduler.pt, rng_state_0.pth through rng_state_7.pth, trainer_state.json,
training_args.bin, data_resume.json and resume_contract.json. Native FSDP needs
its own model payload in addition to the deployable model.safetensors export.
Budget about83GB decimal/checkpoint, about1TB for all12 milestones; verify actual
sizes during GPU qualification. No DCP shards or per-rank full optimizer copies.
Model-only checkpoints cannot reconstruct missing optimizer/RNG history.

Inspect or start through the existing train.sh using the explicit Joint14 profile:
DM05_RUN_MODE=formal DM05_CHECKPOINT_MODE=full_state, a fresh DM05_OUTPUT and
DM05_MICROBATCH=16 (8GPUs, global128, accum1). For exact continuation set
DM05_RESUME_FROM_CHECKPOINT=/absolute/completed/checkpoint-N and a fresh output;
max_steps=60000 remains the total target, not60000 additional updates. Do not
resume from a .partial or model-only artifact. Checkpoint cadence remains every5k.

CPU tests compare stochastic continuous versus resumed native Trainer state,
including parameters, optimizer, scheduler, losses and actual4-worker sample order.
benchmark2027_resume_proof.py provides a bounded real8GPU/real-base comparison
(continuous4 versus resume-step2-to4), including each rank's parameter, optimizer,
scheduler, RNG and actual model-input hashes. CPU success is not GPU qualification.

A live old model-only process has no hot-switch. Its frozen source and historical
manifests must not be rewritten. This code change does not restart or hot-patch
qualification-run. Applying full-state saving to that live run requires a separately
chosen restart boundary; loading its model-only weights would reset optimizer/RNG
and must never be called exact continuation.

The explicit next-run configuration is profiles/benchmark2027_mix24_joint14_resumable_mb16_v1.sh: same8GPUs, micro16, accumulation1, global128; default inspect mode. Source this profile before using train.sh. User confirmed on2026-10-29 that the current old model-only job continues; full-state mode applies only to the next run. Qualification artifacts are rejected as formal resume sources.
