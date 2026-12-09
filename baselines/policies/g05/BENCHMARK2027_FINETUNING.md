# G0.5 Benchmark2027 fine-tuning

## Current joint14 checkpoint/recovery contract (2026-10-28, revision12)

The active joint14 single-node run already saves **native full training state**,
not model-only artifacts. Every5000 completed optimizer updates it writes one
rank0 model/AdamW/scheduler payload plus all8 ranks' Python, NumPy, CPU/CUDA RNG,
epoch and consumed-microbatch cursors, and AMP scaler state when one exists.
BF16 has no GradScaler in this run. Checkpoints occur only at an accumulation
boundary after zero_grad, so no partial gradients need to be recovered.
Processor/tokenizer, frozen normalization, action contract and source/config
provenance remain in the same atomic bundle. No DCP or per-rank model duplicates.

Profile: `benchmark2027_joint14_mix24_fm_only_100k_single8`.
`checkpoint_format=native_training`, `optimizer_resume_supported=true`,
`model_only_inference_checkpoint=false`. Preserve8 ranks, batch8 per rank,
accumulation2/global128, seed7,100k total updates and every other scientific
setting. The original27D base head carries physical absolute joint14 controls.

Resume accepts `resume_ckpt=/absolute/path/to/native/checkpoints/060000`, its
`training_state/checkpoints/step_60000.pt`, or `training_state/last.pt`. It resolves
through that bundle's manifest, verifies the action/statistics/config sidecars,
and rejects a model-only, partial, truncated or foreign payload. It requires the
same model/data/seed/optimizer/schedule/batch/world-size recipe. Native restoration
reconstructs the epoch permutation and skips exactly the consumed per-rank
microbatches without reading discarded videos, restores Adam moments/scheduler,
and restores each rank's RNG **after iterator construction, before forward**.
Optimizer moment dtype/shape and all rank counters are checked before restoring;
silent optimizer reset is forbidden. The current worker-side image transforms
are deterministic ToTensor/Normalize, not random augmentations. Adding stochastic
worker transforms requires separate worker-state/replay qualification.

Use a new continuation run/output/source identity with the approved formal gates
and `benchmark2027_training_draft.formal_training_authorized=true`; retain the
original run, checkpoint and logs. `max_steps=100000` is the total target, not an
additional100k updates after resumption. Do not edit an active frozen source or
restart a healthy job merely to change documentation: its full-state writer is
already active. This revision fixes the previously incorrect sidecar lookup from
the nested native payload directory and adds strict recovery checks for future
continuations.

CPU recovery tests compare uninterrupted and checkpoint-restored stochastic
DDP training, next sample indices, losses, model tensors, Adam moments and
scheduler state. **CPU PASS does not qualify real3B/8-A800 numerical continuation**.
`exact_distributed_resume_qualified=false` remains honest until that independent
GPU comparison passes; having optimizer files alone is insufficient. Historical
EE20/model-only sections below describe earlier profiles, not this active run.

Development location: `.`, branch
`benchmark2027/policy-finetuning`, and its independently committed XPolicyLab
checkout. No extra worktree is created. All changes belong to `policy/G05`.
The native G05 implementation is the vendored `G05/src/g05`; the trainer is
`G05/scripts/finetune.py`, with its official Accelerate/DDP optimizer loop,
AdamW parameter grouping and scheduler. This is neither a Pi05 nor a LeRobot
trainer substitution. General requirements: see repository documentation in [baselines README](../../README.md).

## Single-node8 authorization (2026-10-26 revision7)

The user requested a single-node8 training attempt and to keep8 GPUs if it fits.
Use benchmark2027_ee20_mix24_fm_only_100k_single8:8 ranks x batch16 x accumulation2
keeps effective batch256. On measured OOM, use(8,4),(4,8),(2,16),(1,32).
The100k schedule,seed7,FM-only/full fine-tuning,strict original27D base,EE20 masks,
mix24 normalization and5k full-state checkpoints remain unchanged. No existing
formal checkpoint is resumed; prior runs have zero formal optimizer updates.
Single-node communication is qualified as8-rank NCCL/DDP; inter-node RDMA is not
applicable and must not be reported PASS. The preflight now executes the actual
accumulation/no_sync boundary, not just a single microbatch. Save/reload and
fixed-input cold inference gates still precede fresh-base formal training.

## Authorized mix24 run (2026-10-26 revision 6)

User assigned policy_mix24_clean2400_sdk_ee20_25hz_20261025_v1:24 scenes,
2400 episodes,1437987 frames at25Hz. All assigned episodes train; offline
periodic diagnostics reuse this population and are not held out.
Profile:benchmark2027_ee20_mix24_fm_only_100k. Preserve the100k/FM-only/global256
contract below. Physical action20/internal27, no head crop. Source action_valid
AND NOT terminal padding AND exclusive chunk boundary defines temporal loss;
7 inactive dimensions are excluded before FM noise/x_t/loss. Alias source
cam_high to native cam_head only; no RGB or numerical time shift.
The immutable selected-only affine profile is meta/consumption_stats_ee20_affine.v1.json,
SHA256 de359c963e7efc0773b6120bdff6c8173e0747a91eb9251f3732b58d87f626b4.
CPU and real16-rank GPU gates must pass before the authorized formal trainer;
configuration authorization is not evidence of actual optimizer updates.
Source snapshots are frozen outside the shared checkout, never a new worktree.
Save a single native complete checkpoint every5000 updates, with optimizer,
scheduler and runtime state plus processor/tokenizer/stats/provenance. No DCP.
Prior curated25 qualification and pending-data drafts remain historical.

## Training-population diagnostics (2026-10-25 revision 5)

This opt-in EE20 profile explicitly uses logger.type=none and local JSONL.
The stock logger initializer calls .lower() on its type; Python null was not a
working disabled logger. Accelerator receives log_with=None for this local mode.
Training diagnostics run independently of online tracking; tracker_type=none no
longer suppresses the EE20 periodic evaluator. Other joint-policy paths keep their
existing behavior.

Every10 completed optimizer updates, globally reduce native training scalars and
write metrics/train_metrics.jsonl on rank0. FM loss retains native last-microbatch
semantics (not an invented full-accumulation/window mean). Log LR, gradient norm,
native monitor fields when available, step/epoch and UTC time. Nonfinite values
are recorded as null with their original nan/inf spelling in nonfinite_metrics.

Every500 completed updates, each rank takes the next batch from its separate,
seeded-shuffled DataLoader over the same training population (seed7). batch_size_val=16
means up to256 observations at16 ranks. Shuffling prevents task-sorted data from restricting diagnostics to the leading scenes.\nThese are rotating batches, not a fixed
observation/noise control panel and not necessarily the just-optimized batch.
Use the original G05 teacher-forward FM loss and native10-step FM inference to
predict32-step action chunks. No optimizer step or simulator runs in this phase.
The model is put in eval mode and restored afterward; Python/NumPy/Torch/current
CUDA RNG is preserved, so diagnostics do not change subsequent training noise.

EE20 action metrics intersect action_dim_is_pad with authoritative action_is_pad.
Invalid/terminal frames and7 inactive lower-body dimensions do not contribute.
Canonical part order is left EE pose9, left gripper1, right EE pose9, right gripper1,
lower body7; the merger's alternative raw-layout keys are not used as slices.
Normalized/denormalized FM L1 and normalized coordinate agreement at1/256 are
reported, plus per-part L1. DDP action-error aggregation is weighted by valid-cell
counts. Coordinate agreement is **not task success**;9D EE-pose L1 mixes XYZ and
rot6D components and must not be labelled metres or angular error. No separate
SO(3) geodesic/continuity metric or new continuity loss is introduced here.

The original snapshot routine attempts observation/action visualizations and
prediction/target arrays. Real-image snapshot creation and real3B GPU diagnostic
execution remain unqualified pending the new dataset. Numeric metrics use the
train_diagnostic prefix; AR/CoT unavailable placeholders are omitted for FM-only.
These diagnostics do not estimate held-out generalization or choose checkpoints.
The main checkpoint remains the predeclared final step100000.

## Current training contract (2026-10-25 revision 4)

The user confirmed5000 warmup optimizer updates and use of **all episodes in the
assigned training dataset**. The forthcoming separate test dataset is not a
validation/training population and must not enter normalization fitting or
checkpoint selection. Dataset root, statistics path and statistics hash remain
unassigned pending the user's new path. The old curated population is not reused.

The task explicitly sets warmup_steps=5000 and warmup_ratio=null. The original
trainer prioritizes a non-null ratio; the previous inherited0.05 ratio already
meant5000 steps for100k updates despite the250-step field. Reports describing
250 as the effective warmup were incorrect. The explicit count now gives one
authoritative setting and matches the user-approved5% of100k.

Set val_set_proportion=0 and validation_holdout_enabled=false. Existing source
split labels are provenance, not held-out membership for this all-training run.
Any periodic eval metrics (currently every500 updates) are training-population
diagnostics; they must not be described as held-out validation or test results.
Default main checkpoint is the predeclared final step100000; intermediate5k
checkpoints remain available for recovery and diagnosis, without test-based choice.

FM-only/full fine-tuning, EE20 physical actions, the strict27D pretrained head,
16 GPUs/global256, initial batch16/accum1 with the declared OOM fallback, seed7,
AdamW peak1e-4, constant phase through95000 and terminal9e-5, BF16 autocast/FP32
parameter storage, EMA off, and5k native training-state persistence stay unchanged.
The data-reader's legacy population/statistics constraints still require a new
dataset-specific audit and binding. This revision only checks configuration and
native scheduler behavior on CPU; no formal training, rollout or GPU job starts.

## Checkpoint persistence established in revision 3



The user has superseded the model-only requirement: keep native training state
at every completed optimizer update5000,10000,...,100000. FM-only, EE20 physical
actions,27D strict base, global256,16 ranks x batch16 x accumulation1,100k updates,
and the unassigned dataset remain unchanged. No formal training or rollout is
authorized or started by this revision.

The new task selects checkpoint_format=native_training. The official G05
save_training_checkpoint writes one full model/AdamW/scheduler payload in each
atomic EE20 bundle. Model weights are stored **once**, in
training_state/checkpoints/step_<step>.pt; a redundant model.safetensors is not
written. Only rank0 writes this replicated DDP state. All ranks contribute RNG,
AMP-scaler state when applicable, optimizer-step/epoch and next data-batch cursor
before the existing trainer barrier. Config, HF/runtime tokenizer, processor,
ActionCodec, stats, source/provenance and hashes remain per-checkpoint sidecars.
No FSDP/DCP or one-full-optimizer-copy-per-GPU persistence is introduced.

Native .pt payloads can serve both strict inference loading and training-state
recovery. Resume validates optimizer parameter names/order/shapes/dtypes and
batch/world-size/dataset contracts; incompatible state raises rather than
silently resetting Adam moments. The legacy native repair helper compares every
tensor shape to a parameter, including Adam's scalar step; EE20 strict recovery
instead recognizes that scalar and preserves valid moments. RNG restoration is
deferred until after the resumed DataLoader iterator is built and before forward.

optimizer_resume_supported=true describes this implementation, while
exact_distributed_resume_qualified=false remains explicit. CPU synthetic
continuation is not a substitute for real G05 GPU/multi-rank resume qualification.
Dataset identity/statistics and worker/prefetch behavior must be audited with the
new population before a separately authorized formal run.

Budget roughly35GB per checkpoint /700GB for20, plus I/O staging and margin,
using FP32 parameters and Adam's two moments. This is an estimate; no new3B full
checkpoint is generated by the configuration/CPU tests. Actual size and
single-copy/rank0 behavior require the future GPU check. Historical model-only
qualification artifacts and their manifests remain unchanged and loadable.

The public RoboDojo task config defaults to g05-base and constructs a20D head.
Its native loader copies leading columns of action input/proprio projections
and leading rows of action output projections on27-to20 shape changes. This is
partial pretrained loading, not necessarily random head initialization. The
released100k bundle has no recorded initialization path, so its exact historical
base identity is not proven by this code path.

## Previous next-run contract (2026-10-25 revision 2; persistence superseded)

The user selected **FM-only**, global batch **256**, and **100,000 completed
optimizer updates**. The default review task is
benchmark2027_ee20_fm_only_100k_pending_data.
Data root, normalization stats and validation split are explicitly null,
pending a user-specified dataset and its audit. Null clears inherited values. **Curated25 is not the
next training population.** Old evidence does not qualify the new population,
FM-only objective or batch16. This revision launches no GPU job or training.

First candidate:16 GPUs x per-rank batch16 x accumulation1. After measured OOM,
use(batch8,accum2),(4,4),(2,8),(1,16), keeping global256. Bigger batches are not
presumed faster. Eight native flow samples expand the first action-expert flow
batch to128 per rank; real forward/backward/optimizer memory must be measured.

Keep the27D pretrained head: left EE pose9 +gripper1 +right EE pose9 +gripper1
+lower-body7. Physical actions stay20D; lower-body slots are inactive/masked.
RoboDojo's released task uses a20D internal head with14D physical joint actions.
There is no head cropping, random initialization or checkpoint substitution.

FM-only disables discrete actions in model and processor, sets CE weight0 and
FM weight1. **fm.joint_training=true** permits FM gradients through VLM KV;
false detaches those tensors. The flag does not enable AR loss.
This preserves native end-to-end fine-tuning.

Official source: RoboDojo-Benchmark/RoboDojo dataset repository, revision
269457a3b42d8d0ae69898a601f2c1487c2f826e,
ckpt/RoboDojo/G05/RoboDojo-sim-arx_x5-joint-0/.hydra/config.yaml.
Safe checkpoint metadata inspection records step100000, epoch13, scheduler
last_epoch100000. This does not prove its uninterrupted training history or
that100k was the intended/optimal total. Our100k budget is user-selected.

Save5000,10000,...,100000:20 model-only artifacts, no optimizer/scheduler/RNG/
training_state/DCP. These support independent inference, **not seamless training
resume**. Weight warm-start resets Adam moments and requires an explicit schedule/
counter policy. At observed11.65GB each, budget about233GB plus staging/logs.
optimizer_resume_supported=false; model_only_inference_checkpoint=true.

The new draft records checkpoint_action_expert=false. The obsolete
checkpoint_action_decoder key is false, reflecting actual behavior rather than
claiming expert checkpointing is enabled. New data, FM-only and batch qualifications
are required before a separately authorized formal run. This review-only draft
refuses formal launch even if its pending data paths are manually filled.

## Historical qualification profile and initialization

The following is the historical curated25 AR+FM qualification, not next-run defaults.
Explicit review uses G05_TASK_PROFILE=benchmark2027_ee20_curated25_v4 and
G05_TRAIN_MODE=ar_fm.



Use the official **training base assets**, not RoboDojo sim/real evaluation
checkpoints: [OpenGalaxea/g05-robodojo](https://huggingface.co/OpenGalaxea/g05-robodojo).
Pinned release revision `bb6cf7e45d0b2e8bd71c16c52961a93cc6125283`;
archive SHA256 `188fc8f092aa3ed2f67fcdb4a3e94ddbb44d4e0c41309e9f672a5a8594291218`.
Storage: `./runs`.
The publisher separately identifies G05-base as robotics pretrained, starting
from a Qwen3.5 VLM. The training archive passed full SHA256. Its base payload SHA256 is
`5e1aea1092c3689d2eccfaadf3d3ed74ba18bb9d4ed0a2016f4400b46ac9dff2`.
It stores tied input/output embeddings as equal independent tensors. This is not
a byte-identical file to the current public G05-base release; full cross-release
tensor parity is not claimed. Selection remains the publisher-provided training
base assets, with strict native loading required; no evaluation checkpoint is substituted.

The historical EE20 profile followed the native AR+FM template rather than the published RoboDojo FM-only recipe:

| Setting | G05 profile |
| --- | --- |
| Objective | native AR+FM; FM-only is an explicit optional mode |
| Parameters | native `vla-full-train` partition; upstream ActionCodec behavior retained |
| Native action/proprio width | **27**, preserving the universal pretrained head; physical20 plus7 inactive lower-body slots |
| Chunk / observation / frequency | 32 /1 /25Hz |
| Per-rank batch / accumulation | 2 /8; effective256 on16 ranks, topology remains an explicit future choice |
| AdamW | LR1e-4, beta(0.9,0.95), wd1e-10, native eps1e-8, clip1 |
| Schedule | warmup250, constant to95% of configured updates, cosine floor90% LR |
| Training duration | explicit `G05_MAX_STEPS`, multiple of5000; **not silently fixed to Pi05's60k** |
| Seed | native default7; launcher accepts an explicit seed |
| Compute | native BF16 autocast with original local FP32 protections |
| Flow samples | native8 per observation |
| Memory / EMA | official checkpoint flags retained; EMA off |
| Images | native256 RGB resize and normalization; no new channel swap/augmentation |
| Persistence | completed optimizer updates5000,10000,...; model-only; no exact optimizer resume |

This task adapts and qualifies code. It does not approve a new scientific
training duration, submit formal training, or run simulator rollouts.

## Data Processing

`process_data.sh` audits the **already prepared LeRobot v3** dataset:
`${ROBOQUIZ_DATA_ROOT:-./data}/dataset`.
25 scenes,2500 clean-success episodes,3,035,608 frames,7500 video files.
All episodes participate in training. The optional diagnostic eval reader uses
the same population and is **not held out**. No reconversion, reindexing,
next-frame shift, joint delta, new frame calibration, or video rewrite occurs.
Compared with the stock XPolicyLab converter, this prepared export adds source
and validity columns and uses `observation.images.cam_head`.

Actions are already control targets, EE20 absolute column-major rot6D.
Authoritative repaired validity is `supervision.ee_valid AND NOT
source.terminal_padding`, intersected with the exclusive episode boundary and
native dimension padding. Original recorder masks remain traceability fields;
they do not overwrite repaired EE supervision. Invalid/terminal values are
sanitized before normalization, native tokenization, FM noise/x_t/targets/loss.
Native GroupedPaddingMerger activates the left/right9D EE-pose slots plus1D
normalized grippers. The remaining7 lower-body slots are padded and masked. The
27D original pretrained action/proprio projections are retained without cropping.
The published RoboDojo task has a different20D internal projection; this strict-load
profile deliberately retains all pretrained dimensions and the full native
action-token vocabulary instead. Lower-body symbols stay registered to preserve
embedding identities, while absent parts are not supervised.

The official ActionCodec mixes time within its chunk. Without inventing a
frame-to-token mapping, any invalid frame masks that sample's whole AR target;
FM still supervises every valid frame. All-invalid samples return finite zero
loss; DDP AR and FM gradients use their global valid-token/cell denominator.

The immutable population stats are copied exactly:
`meta/stats.json`, SHA256
`5b6b714d1dd32bbaa8ffd603a8ff46f304c662c0bacd0ca0b506cbd7d1527155`.
XYZ/grippers use stored affine offset/scale; rot6D remains identity. No clipping
is introduced. State grippers are **past normalized commands**, not measured
openings. Native G05/LeRobot MP4 RGB decoding, image transforms, sample building,
model-side tokenization and inverse processor are retained. Raw XPolicyLab HDF5
bytes do not enter this prepared dataset; any future raw conversion must use the
shared decode_image_bit/encode_image_bit helpers.

## Environment and CPU checks

Dedicated environment: `./runs`, Python3.10.18.
It uses an isolated package overlay with the actually imported Torch2.7.1+cu128
and torchvision0.22.1+cu128 from the existing motus environment **read only**.
G05 dependencies are installed only in the new environment: Transformers4.57.1,
Accelerate1.8.1, datasets3.6.0, FLA/fla-core0.5.0 and Liger0.6.4. FLA0.3.2
failed the native chunk-kernel call signature and was replaced only in this
environment. FLA0.5.0 accepts the optional kernel hint but internally uses
64-token attention tiles; this does not change the32-step action horizon.
The actual GPU checks, not import success, qualify this dependency combination.
No shared environment
or old OpenPI environment is modified. Installed CUDA wheels alone are not GPU
qualification; CPU checks explicitly mask CUDA devices.

```bash
cd ./baselines/policies/policy/G05
G05_AUDIT_DIR=./runs \
  bash process_data.sh
# Metadata review only; no run directory, optimizer, GPU allocation or trainer loop:
bash train.sh RoboDojo REVIEW_ONLY arx_x5 ee 7 0
# Current FM-only100k review (data remains unassigned):
G05_TRAIN_MODE=fm_only bash train.sh RoboDojo REVIEW_ONLY arx_x5 ee 7 0
```

The default launcher only reviews. Formal training requires explicit
`G05_RUN_MODE=formal`, a separately approved duration and a fresh output path.
The native trainer repeats the persistence/contract guards. Neither is invoked
as formal training during qualification. GPU checks use `qualify_gpu.sh` and
`benchmark2027_qualify.py`; they perform strict base load, true native
forward/backward, model-only export/reload and fixed-input inference with
**zero optimizer updates**. At most2 A800 and4 GPU-hours are authorized for this
qualification. Native multi-node backend is DDP/NCCL, not FSDP2. RDMA PASS also
requires distinct node identities and actual NET/IB logs.

The zero-update persistence reference is a cold strict-base inference, compared
with an independent cold model-only reload (bitwise, atol=rtol=0). CPU and GPU
controls verify identical images/state/token prefixes and an eval/frozen
ActionCodec. An earlier train-first distributed context differed from fresh
inference by0.00962764 despite identical weight payloads. Subsequent same-process,
single-GPU and two-node warm-up controls were bitwise stable; that original
context-dependent difference is retained as an unresolved numerical limitation,
not a weight corruption claim or permission to loosen the equality assertion.

## Checkpoints and deployment

`<experiment>/checkpoints/005000`, `010000`, ... contain:
`model.safetensors`, native architecture/train/processor configuration,
actual HF tokenizer/processor, original ActionCodec assets, frozen normalization,
EE20 contract, source snapshot, provenance and SHA256 manifest.
The original HF tokenizer is preserved as the construction base; the expanded
runtime tokenizer is stored separately and its token identities must match the
reconstructed processor on reload, including the native action-token offset.
Serialization deduplicates only native declared parameter aliases and restores
them before strict reload. No optimizer/scheduler/RNG/training_state/DCP file is
written, including temporary files. A `.partial` checkpoint is retained on failure;
a complete artifact is promoted atomically after hash readback. Existing
identities are never overwritten. The native gradient-accumulation loop saves
only after a completed update, avoiding repeated saves at one5k step.
`model_only_inference_checkpoint=true`, `optimizer_resume_supported=false`.

Use `deploy.ee20.yml` and an **exact** model-only checkpoint directory through
the common checkpoint resolver. The original joint adapter remains available.
No latest/best/test-result checkpoint selection is added. Before execution:
rot6D -> Gram-Schmidt -> proper rotation matrix -> **wxyz quaternion**; clip only
deployment grippers to[0,1]. Robot dimensions come from the shared registry.
Decoded observation images are never decoded or channel-swapped in EE20 model.py.
The evaluator must supply `additional_info.past_gripper_command01=[left,right]`
in addition to source-frame wxyz EE poses. Missing commanded-gripper provenance
fails explicitly rather than substituting measured metres. Simulator execution
and closed-loop behavior are outside this task and remain unverified.

## Evidence

`./runs`.
Original dependency, processor-shape, pytest-plugin and download failures are
preserved along with their bounded fixes and subsequent checks. See the final
`ADAPTATION_REPORT.md` there for actual statuses, code/weight/environment/job
identities and remaining blockers; the commands or metadata above alone are not
claims of GPU/RDMA success.


2026-10-26 single-node resource revision: the user explicitly selected 8 A800 GPUs, per-GPU batch8 and gradient accumulation2 (global128). The100k update budget and all other scientific settings remain unchanged. The old global256 attempts and their OOM/cold-reload failures are retained under their own identities. This revision restores the upstream expandable-segment allocator option, logs allocator/memory stages, and controls construction/preprocessing/inference RNG plus input/noise fingerprints for independent cold-reload comparison. Three optimizer updates, including optimizer-state-resident forwards, precede fresh-base formal training. A failure does not authorize silently exceeding accumulation2.


2026-10-26 memory repair after the global128 formal run OOMed during update2: enable only the native action-expert activation checkpoint flag (vision remains enabled, VLM remains disabled). This recomputes activations and preserves FM-only/full-parameter gradients; initialization, data, losses, precision, optimizer and8x8x2/global128 stay unchanged. The GPU preflight now consumes native ResumableDistributedSampler/DataLoader batches and removes artificial per-micro CUDA barriers; token lengths and memory stages are recorded. Fixed-batch preflight PASS remains historical evidence, not a qualification of dynamic native training.


2026-10-26 deterministic reload repair: default bundle inference pins a legal native-pruned Triton configuration for each call, scoped and restored around inference; it does not modify the installed environment or the training/autotune path. Native torch GatedDeltaNet reference inference is a bounded fallback and is recorded as inference_backend in train_config. Cold checks require identical input/noise/buffer/kernel plans and bitwise-identical outputs, with zero tolerance. The passed native-sampler memory/strict/save qualification is explicitly reused when its training-path source hashes match; only the affected cold-inference checks are repeated.
