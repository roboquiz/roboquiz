# Pi05 mix24 Joint14 fine-tuning contract

## Decision and status

Pi05 follows the original RoboDojo/XPolicyLab joint-action boundary. The
previous EE20 auto-handoff was retired before training started; its evidence is
under
./runs
The running OpenWAM training was not changed.

The new data profile reads
${ROBOEXAM_TRAIN_DATA_ROOT:-./data/clean2400}
without rewriting it. It has 24 scenes, 2400 episodes, 1,437,987 frames at
25Hz, and no held-out validation/test claim.

## Physical and model action contract

- State: observation.joint, left six joints + gripper01 + right six joints +
  gripper01, 14 float32 values.
- External target: action.joint, the independent applied Joint14 target.
  Official episodes use their recorded joint action; self episodes use the
  applied control at the mapped target tick. No EE/FK pseudo-labels are used.
- Training representation: subtract the current observation joint from the
  six joint targets per arm; keep both gripper targets absolute01. This is the
  native LeRobotAlohaDataConfig DeltaActions convention. Before execution,
  inverse normalization and AbsoluteActions restore the 14D absolute joint
  packet. No rot6D or quaternion conversion occurs for this profile.
- Model head: original 32D Pi05 head with 14 physical coordinates and 18
  padded coordinates. Invalid/terminal targets and padded coordinates are
  removed before flow noise and loss. The action window is 50.
- Validity: action.joint_valid AND action_valid AND NOT
  source.terminal_padding AND NOT action.joint_is_pad.
- Images: cam_high, cam_left_wrist, cam_right_wrist, decoded RGB by the
  LeRobot PyAV reader. The task table supplies the natural-language prompt.

## Normalization

Numeric parquet columns were scanned without video decode. The 12 joint
deltas and two absolute gripper targets use valid-action mean/std; state uses
the selected population's observation.joint mean/std. Results and script:

./runs
./runs

The statistics cover 1,436,655 valid action rows out of 1,437,987 frames.
SHA256:
11757abb27e5daae51db105a766538b9df9ccfa538799e42dd7af3e490ff0e80.
Changing the dataset metadata invalidates these statistics.

## Training and checkpoint plan

XPolicyLab's native OpenPI/JAX trainer starts from
./data/public Full fine-tuning, effective batch256,
8 A800 GPUs on one node, 60,000 optimizer updates, seed0, peak LR2.5e-5,
warmup1000, decay end30000, final LR2.5e-6, AdamW beta=(0.9,0.95),
epsilon1e-8, weight decay1e-10, gradient clip1, BF16, image augmentation,
EMA0.99, FSDP devices8. The 231 task prompts require max-token length256;
a conservative state-token audit found 250 tokens maximum.

EMA parameter-only checkpoints are planned every5000 completed optimizer
updates, with no optimizer or RNG state and no exact optimizer resume.
Each checkpoint embeds its processor, tokenizer, joint normalization and
provenance. The model-only checkpoint must be loaded with the joint14 profile;
EE20 processor metadata is rejected.

CPU loader/processor, delta inverse, masking, model-only save/reload and
server dry-run are bounded engineering checks. Real 8-GPU backward/EMA memory,
throughput and formal training remain unverified while OpenWAM owns the GPUs.
Do not report these CPU checks as a GPU training qualification.


## 2026-10-27 loader throughput retry

The joint14 profile uses 16 CPU DataLoader workers per JAX process and 32-sample
loader chunks. Eight consecutive chunks are concatenated in sampler order before
forming the unchanged local/global optimizer batch of 256 on a single eight-GPU
node. Global epoch tails are dropped exactly as before. Worker count/chunk size
are runtime settings, not gradient accumulation. The launcher records both in
run_identity.json; OPENPI_LOADER_BATCH_SIZE can explicitly override the loader
chunk size and must divide the local optimizer batch.

Only the joint14 data profile enables read-only cached HF action-window column
projections. Query indices, terminal clipping, RGB decoder, tokenization, delta
transform, normalization and masks are unchanged. CPU contract checks compare
real native/cached samples and shuffled multi-epoch batch order. Target-node
throughput must be measured beyond prefetch depth before formal training.

Training metrics additionally report host time inside next(data_iter) and host
JAX dispatch time. Dispatch time is not synchronized GPU compute time; data wait
also includes parent-side batch preparation and transfer dispatch. These fields
are diagnostic only and do not add synchronization to the training step.

The retry retains full fine-tuning, joint14 delta12/absolute grippers, internal32,
60k updates, global256, seed0, AdamW/LR schedule, EMA0.99, image augmentation,
BF16 and model-only EMA export every5k. No optimizer resume is claimed.

## 2026-10-28 complete training checkpoint opt-in/default for new joint14 launches

The user has superseded the previous model-only restriction for joint14. New
joint14 launches default to `OPENPI_CHECKPOINT_MODE=full`. Every 5000 completed
updates now produces two artifacts: the existing EMA inference export in
`checkpoints/005000`, etc., and a native JAX resume package in
`resume_checkpoints/005000`, etc. The latter retains raw parameters, EMA,
AdamW moments/counters, schedule configuration, step, JAX training RNG,
Python/NumPy/Torch RNG and TorchData sampler/worker/dataset state. It is
committed atomically only after hashing all state files. Expected storage is
about 54 GB native state plus 13.5 GB inference per point, about 0.81 TB for
12 points; reserve 1.2 TB including temporary writes. No checkpoint is deleted.

Install `requirements-exact-resume.txt` with `uv pip install --no-deps --python
$OPENPI_UV_ENV/bin/python -r requirements-exact-resume.txt`. This adds only
TorchData 0.11.0, without changing the existing Torch/JAX/CUDA stack.

For a later restart, source the joint14 profile, set
`OPENPI_RESUME_CHECKPOINT=/absolute/old-run/resume_checkpoints/035000`, and
use the normal six-argument `train.sh` with a NEW run identity. No overwrite,
test-based selection, model-only optimizer reset fallback or base-weight
reinitialization is allowed in exact-resume mode. The new run continues from
the saved optimizer counter to the existing 60000-update target. A missing,
corrupted or incompatible state is an error. `OPENPI_RESUME=1` is intentionally
not accepted because it does not identify a complete state.

The initial implementation is scoped to the current one-JAX-process/eight-GPU
topology and identical dataset, workers, chunk size, seed, optimizer/schedule,
source commit, package versions and GPU type/count. CPU qualifications compare
sampler order, worker RNG (including an epoch boundary), full AdamW/EMA state,
and several resumed optimizer updates bit for bit. This does not assert bitwise
equivalence across different GPUs, XLA autotuning, drivers or library versions;
full-size GPU save/reload remains separately qualified when run.

Save occurs after a committed update and BEFORE fetching the successor batch.
Fetching first would make the loader one batch ahead and silently skip it after
reload. Training image augmentation/noise remains governed by the unchanged
JAX RNG folded with the restored optimizer step. Continuity remains diagnostic.

IMPORTANT: `job-gw5edw7r0hng`, launched on 2026-10-27 with commit
`27bcf434eb37502967dd871f15cda9beff2f8de5`, already imported its trainer and
exporter. Editing files on disk DOES NOT hot-switch that process. Its existing
model-only files cannot recover lost optimizer/RNG/loader state. The job is
kept running unless the user explicitly accepts an optimizer-reset restart;
this code/config change alone must never be reported as an active full-state
save or as a produced exact-resume artifact.


## Versioned normalization repair (2026-11-02)

`pi05_joint14_mix24_chunkquantile_v2` is a fresh-training profile, selected by
`train_config.joint14_mix24_chunkquantile_v2.sh`. It retains the v1 dataset,
joint14 action contract, 50-step horizon, 32D padding/tokenization order, mask,
model, optimizer, LR, batch, step budget and checkpoint persistence.
New native joint14 training launches default to this repaired profile. Source
the legacy v1 preset explicitly only when reproducing historical behavior.

Only normalization changes: action statistics cover every valid `A[t+h]-S[t]`
joint target in the actual 50-step chunks, with absolute grippers; state and
action use q01/q99 quantile normalization. The estimator is native OpenPI
RunningStats (5000 histogram bins), streaming all numeric parquet payloads.
Invalid/terminal/tail targets never contribute. State uses all actual rows;
q01/q99 intentionally leaves approximately 2% tail values outside [-1,1],
matching the native robust-range convention. No extra clipping is introduced.

Generate immutable statistics with
`openpi/scripts/compute_joint14_chunk_norm_stats.py --output <new-json-path>`.
The registered path and full coverage receipts are in `joint14_policy.CHUNK_STATS`.
The generator does not decode video or launch training. Training and inference
select the same versioned profile and checkpoint-contained normalization assets.

Historical v1 remains mean/std with its original statistics. Never switch an
existing v1 model to v2 processors or resume v1 optimization under v2: changing
the coordinates requires a fresh run from the original pi05_base checkpoint.
No new training or GPU qualification is implied by CPU processor tests.
