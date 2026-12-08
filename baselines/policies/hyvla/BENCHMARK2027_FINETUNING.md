# Benchmark2027 Hy-Embodied-0.5-VLA EE20 adaptation

This baseline is adapted inside the existing RoboDojo/XPolicyLab
`benchmark2027/policy-finetuning` checkout. There is no additional worktree.
`Hy-Embodied-0.5-VLA/UPSTREAM.json` pins the official source at
`af57e7507ec5964b52fdf6296741e553cbcd3288`. The source is a vendored snapshot,
not a new nested Git repository. The enclosing XPolicyLab Gitlink is recorded
with the parent RoboDojo commit in the qualification report.

## Initialization and scientific configuration

Use **Tencent-Hunyuan/Hy-Embodied-0.5-VLA-UMI**, the released robotics-pretrained
generalist VLA, including its pretrained action expert. Do not substitute the
RoboTwin task-tuned model, VLM-only initialization or random action heads.
The ModelScope weight SHA256 is
`bc1f3f0de1bd1ca5ce6830c5933fbb09c358d12ea71d212c8e7cb66f22c4b246`.
The local base is
`./runs`.
The full file manifest records companion hashes; repository metadata is not a
substitute for an actual full weight hash. Training uses strict native
`HyVLA.from_pretrained(..., strict=True, local_files_only=True)`.

The checked-in official RoboDojo launcher composes `hy_vla/config/base.yaml`
with `dataset/robodojo_hdf5.yaml`. The adapted draft retains these model/trainer
settings, rather than copying Pi05:

| Setting | Hy-VLA draft |
|---|---|
| Native trainer | `hy_vla/train.py`, Accelerate + DeepSpeed ZeRO2 |
| Effective batch | 128 =2 nodes ×8 ranks ×8 samples, accumulation1 |
| Updates / seed | 200000 /42, from the checked-in native base recipe |
| AdamW | LR5e-5, betas(0.9,0.95), eps1e-8, decay1e-10, clip1 |
| LR schedule | warmup1000, cosine decay duration150000, floor5e-6 |
| Trainable range | native full VLA trainable partition; vision and state projection enabled |
| Precision | native BF16 recipe; no new precision policy |
| Action horizon | 25 at25Hz, no additional stride |
| Memory | native compact memory encoder enabled,6 history frames at20-step intervals |
| Image preprocessing | native224 letterbox; native train-only brightness/color/noise/head-crop augmentations |
| EMA / continuity | no new EMA or continuity loss; valid fraction logged |
| Persistence | model-only every5000 **completed optimizer updates** |

The user-required representation changes the native relative/UMI dataset
boundary to absolute EE20. No UMI coordinate/gripper transform, relative action
conversion or extra next-state shift is applied. The unused expert text LM head is removed before strict loading, matching the
native trainer deletion and released checkpoint namespace; no action head is
removed or initialized randomly. Sequence length25 changes no
pretrained action-head tensor shape. All20 physical dimensions enter the
original32D head, with12 inactive coordinates masked before noise/interpolation
and loss. The original legacy relative/HDF5 path remains available without the
EE20 opt-in. The default200k draft is a native-code reference, not an authorization
to train or a claim that this is the published paper's final RoboDojo recipe.

## Prepared data and processor

Default: `train_config.ee20_curated25_v4.sh` reads
`${ROBOEXAM_DATA_ROOT:-./data}/dataset`:
2500 episodes,3035608 frames,25 scenarios. Optional reviewed profile
`train_config.ee20_official26.sh` reads `.../pi05_ee20_official26_lerobot_v1`:
2600 episodes,1375816 frames. Both are prepared LeRobot v3 datasets at25Hz,
consumed by the stock LeRobot reader. No conversion or dataset mutation occurs.
The source timing/validity columns and camera names are deliberate additions to
the stock converter schema. All episodes participate; neither is held-out.

Each population has its own frozen `meta/stats.json` SHA. The processor uses
stored `(value-offset)/scale`, without clipping. XYZ and gripper retain population
q01/q99 affine; rot6D remains offset0/scale1. Decoder outputs remain RGB.

The repaired EE target authority is `supervision.ee_valid`. Combine it with
inverted `source.terminal_padding`, native `action_is_pad` and inactive internal
dimensions. The recorder's original `source.action_mask` and native-action flags
remain traceability fields, not overrides of recovered EE validity. Invalid
payload is sanitized before normalization and before generating flow inputs;
invalid noise and x_t cells are zero. Loss is the distributed global valid-cell
mean, with a graph-connected zero when no cells are valid. Empty/unequal-rank masks
are tested. Unavailable image history is zero RGB and is never augmented, matching the
native RoboDojo loader; the current image stays valid. The reader does not
silently replace samples on errors.

## Environment and bounded checks

Dedicated uv environment:
`./runs`.
This path name alone is not GPU qualification. The report records actual Python,
Torch/CUDA, FlashAttention ABI, source packages and read-only dependency origins.
CUDA_HOME uses the read-only verified CUDA12.8.93 compiler at
`./workspace`, because the approved worker image lacks
`/usr/local/cuda/bin/nvcc`. No packages in that compiler environment are changed.
Shared source environments are not modified; consumers must be checked before
any future in-place dependency upgrade. A future production deployment should
freeze/copy the validated dependency closure before another consumer retires it.

```bash
cd ./baselines/policies/policy/Hy_Embodied_05_VLA
source train_config.ee20_curated25_v4.sh
CUDA_VISIBLE_DEVICES='' "$HYVLA_UV_ENV/bin/python" benchmark2027_qualify.py \
  --mode cpu --out ./runs
CUDA_VISIBLE_DEVICES='' bash train.sh --output \
  ./checkpoints/training --dry-run
```

GPU qualification is separately limited to2 nodes ×8 A800, with a bounded
90-minute wall-clock envelope. Three allocated attempts exposed startup and
serialization failures; one focused export repair/recheck is allowed within
the same original time/GPU envelope, without resetting its deadline.
It must record actual strict base load and action-head initialization, real
forward/backward, fixed observation/noise inference, model-only export/hash/strict
reload,16-rank NCCL sums and IB transport evidence, and a native trainer bounded two-update
smoke at the full per-rank batch8/global128. Tiny CPU models are not substitutes. Neither qualification updates nor
non-held-out diagnostics are a formal experiment or task success evaluation.
Preserve all original failures; re-run affected checks after repair. Never change
initialization bytes, action semantics or tolerance to make a check pass.

## Model-only artifacts and deployment

Future formal output:
`.../experiments/training/hyvla/<RUN>/checkpoints/{005000,...,200000}`.
Every artifact contains `pretrained_model/model.safetensors`, config, tokenizer
assets, `processor_config.json`, normalization stats, train config, provenance
with actual source snapshots, and a SHA256 manifest. No optimizer, scheduler/RNG
state, `training_state`, DCP or FSDP shards are written by the EE20 branch.
`optimizer_resume_supported=false`, `model_only_inference_checkpoint=true`.
Native model-only saving does not require intermediate DCP shards. ZeRO2 flat-buffer
parameter views are copied into independent CPU storages while preserving exact
tied aliases, then exported with native safetensors alias metadata. This fixes
the complete-storage requirement without copying the optimizer or mutating GPU weights. Estimate9–18GB
per artifact depending on the live parameter dtypes;40 saves require a reviewed
disk budget before any future formal launch. No checkpoint is selected using test
results; the last preregistered update is primary, intermediate saves diagnostic.

`deploy.ee20.yml` explicitly opts into the absolute path and requires a complete
checkpoint root. The adapter verifies the manifest and strict-reloads model plus
checkpoint-local processor/tokenizer/stats. It produces only20 physical dimensions,
inverse-normalizes once, then applies column-major rot6D → Gram-Schmidt → proper
rotation matrix → **wxyz** quaternion. Degenerate rotations fail explicitly.
No channel swap or image decoding occurs in the adapter. The shared robot
registry verifies the dual-arm layout; output pose packets are16D.

Curated-v4 serving requires `obs.past_gripper_command01` containing the last
actually executed normalized command, including initialization. It must not infer
this from the final unexecuted prediction or measured finger position. Current
EE20 history requires one observation per25Hz control step; a sparse replanning
caller needs a separately verified history-cadence bridge. These caller contracts
are explicit deployment prerequisites, not an assertion of simulator qualification.

Evidence:
`./runs`.
The final report distinguishes PASS, FAIL and NOT_VERIFIED. This adaptation does
not start formal training or simulator rollout.

The native trainer and model import isolate Triton caches by job/host/rank/PID
before importing DeepSpeed. A16-process regression reproduces the fixed
`.pickle.tmp` rename protocol without sharing a destination. This addresses the
ignored atexit cache-write race observed after successful GPU updates; the final
cache namespace patch does not change tensors, optimizer settings or saved weights.

## Next contract selected on2026-10-25 (replacement data pending)

`train_contract.relative_ee20.pending_data.json` records the user-selected
2nodes x8A800 xbatch8, GA1/global128,200000 optimizer updates and1000-update
warmup. The tested native150000-update cosine duration and5e-6 floor are
explicit; the paper's160000 pretraining decay is a documented distinction.
Keep every5000-update model-only persistence. No gradient-accumulation speed
jobs were submitted after the user selected16x8. The earlier OOM was8x16.

The next model view uses current-observation wrist-relative EE20 and first-two-
rows rot6D, with a native-to-UMI rigid-frame boundary for verified native inputs.
This is a DATA adapter change, not a new neural encoder or a transpose of its
weights. Existing source datasets and old checkpoint contracts stay unchanged.
The mean/std population must be recomputed from valid TRAINING cells
AFTER the final frame/relative/row6D transforms; it is not the old quantile affine
or a copied official pkl. The versioned data processor and checkpoint/deployment
bridge are now wired into `relative_pending`, described below. Replacement data,
its link/tool alignment, frozen population and actual GPU save/reload of that new
contract remain required. No formal
training or rollout is authorized or started by this draft.

## Relative row6D + UMI boundary implementation (2026-10-25)

`hy_vla/data/benchmark2027_relative.py` implements the new DATA view, with no
new learnable parameters and no pretrained weight transpose. The LeRobot reader
keeps the source untouched. Before normalization or flow interpolation:

1. Combine `supervision.ee_valid`, terminal and episode-padding flags. Invalid
   pose payloads are replaced before rotation decoding, so masked NaN/Inf never
   reaches geometry, noise, x_t or loss. Internal12 padding dimensions stay zero.
2. Recover complete rotation matrices from source first-two-columns rot6D by
   Gram-Schmidt. A reshape/transpose of six values is not used.
3. Convert native environment-local poses once: `p_U=W p`, `R_U=W R P`, using
   the pinned official rigid transforms. Gripper remains01, never90mm.
4. Relative target: `dp=R_U(obs)^T*(p_U(target)-p_U(obs))`,
   `dR=R_U(obs)^T*R_U(target)`. The anchor is the CURRENT observation in the same
   calibrated EE frame; the first future action is not forced to identity.
5. Encode `dR` as its first TWO ROWS. Normalize transformed absolute state20
   and relative action(H25,20) using frozen valid-TRAIN-cell mean/std, with
   std floors1e-4/state and1e-5/action. No runtime population fitting.

Serving reverses normalization, Gram-Schmidt decodes predicted ROWS, composes
with the current raw observation, and applies `p=W^T p_U`, `R=W^T R_U P^T`.
The existing native column-major → Gram-Schmidt → wxyz bridge then emits the
RoboDojo16D packets. The same frozen reference is used for the entire predicted
chunk before taking its execute_steps prefix. Processor-only reload is bitwise
checked on fixed synthetic inputs. This is a CPU adapter check, not real-model
GPU inference or simulator qualification.

`processor_type` and policy `ee20_relative_umi` are saved and checked together;
legacy absolute checkpoints retain their own processor. A relative checkpoint
bundles its source contract, population statistics and SHA256. Wrong source
frame/layout, mismatched EE references, re-applied UMI, gripper-mm settings,
wrong source/stat hashes or horizon mismatches fail explicitly.

Next dataset bindings (all mandatory; no fallback):

```bash
source train_config.ee20_relative_pending.sh
export HYVLA_DATASET_ROOT=/absolute/path/to/REPLACEMENT_DATASET
export HYVLA_EXPECTED_EPISODES=<audited_count>
export HYVLA_EXPECTED_FRAMES=<audited_count>
export HYVLA_SOURCE_CONTRACT=/absolute/path/to/ee20_source_contract.json
export HYVLA_SOURCE_CONTRACT_SHA256=<sha256>
export HYVLA_POLICY_STATS=/absolute/path/to/normalization_stats.json
export HYVLA_POLICY_STATS_SHA256=<sha256>
# Review only; this does not submit a GPU job:
bash train.sh --output ./checkpoints/training --dry-run
```

The source contract schema is `hyvla.native_ee20_source.v1`: required fields
`source_format=ee20_absolute_column_major_rot6d`,
`coordinate_frame=robodojo_environment_local`, `position_unit=m`,
`gripper_convention=normalized01`, `control_hz=25`, dataset root/info SHA256,
and matching nonempty `pose_reference.state` / `pose_reference.action`.
The raw four-episode audit supports the native axes, but does not certify every
future episode or resolve a different controller/tool link calibration.

`fit_relative_stats(samples, source_contract_path, output_path, horizon,
training_manifest_sha256=...)` is the offline population API. Supply the frozen training-pool
iterator of raw `(state20, targetH20, valid_maskH20)` windows. No additional
train/val/test split is introduced. It transforms first, accumulates per-horizon valid-cell sample mean/std
and counts, rejects insufficient cells, and refuses output overwrite. The next
dataset and full training-pool manifest have not been supplied, so no production statistics are fitted.

CPU suite: `tests/test_relative_ee20_contract.py` covers the official UMI oracle,
nontrivial rotations, batch/horizon round-trips, terminal/NaN masks, fitted
population counts, real dataset/serving call sites using explicit synthetic
fixtures, processor reload and tiny model-only persistence. The tiny policy and
fake tokenizer are test fixtures only. Real3B base strict load, forward/backward,
model-only reload/inference and RDMA must be requalified with the new dataset
under the original resource limit before any formal launch. The selected
16×batch8/GA1/global128,200K/warmup1K and5000-update save cadence are unchanged.

New evidence namespace:
`./runs`.

## Training-pool eval-mode diagnostic (2026-10-25, supersedes held-out proposal)

The user withdrew the extra train/val/test ratio and independent-validation plan.
Use ALL episodes in the user-specified frozen training pool; retain its membership,
identity and SHA manifest. An independent validation dataset is not a training
blocker. No episode subset is silently removed or assigned a new split.

Follow the checked native RoboDojo Hy-VLA schedule: every5000 completed optimizer
updates, at most100 batches/iterations of the SAME prepared training dataloader.
At16GPUs xbatch8/GA1, a full distributed iteration contains128 windows. There are
40 scheduled events through200K. This replaces the earlier20K/512-window plan.
Use model.eval() and no_grad, then restore the preceding model mode. Retain the
native forward + forward_evaluate computation, stochastic flow inputs, training
loader augmentation and the unchanged EE20 processor. This is not a simulator
rollout or a test-set evaluation, and no extra evaluation events are introduced.

The EE20 branch calls hy_vla/benchmark2027_evaluation.py. Flow loss and normalized
physical20 action L1 use the correct valid-cell denominator across both ranks and
batches. Invalid/terminal/episode padding and inactive12 dimensions contribute
neither numerators nor denominators. Per-chunk/per-dimension positions with no
valid cells are null, not fake zero; an entirely invalid diagnostic fails clearly.
Rotation/UMI/relative adapters and normalization are applied by the unchanged
training dataset processor, without a second transform during evaluation. The
record binds that processor's representation/source/stats/data-manifest identities.

Main rank appends train_pool_eval.jsonl to the run root, including
scope=training_pool_eval_mode_diagnostic, held_out=false, completed step, actual
batches/examples/valid cells, losses and elapsed_seconds (maximum across ranks,
including data fetch, GPU synchronization and reductions). Scalar logs use the
train_pool_eval/ prefix. These are training-pool diagnostics and do not measure
held-out generalization. Only separately authorized closed-loop simulator
assessment measures final task capability. Final200K remains the primary
checkpoint; no selection based on test outcomes.

Normalization fitting now accepts training_manifest_sha256 for the ENTIRE frozen
training pool. training_split_sha256 remains a legacy API/statistics-read alias
for that same identity; it does not require any holdout split. Conflicting aliases
fail. The statistics/geometry math and population weighting are unchanged.

The runtime configuration is5000/100, with guards against a different cadence or
more than100 batches. Replacement data and its real GPU qualification are still
pending. 29/29 CPU tests passed, including2-rank Gloo unequal masks and coordinated
bad-rank rejection. These are reported separately from real GPU qualification. No formal training or rollout is launched by this code update.

Evidence:
`./runs`.


## Authorized mix24 full-pool run (2026-10-26)

The user selected `policy_mix24_clean2400_sdk_ee20_25hz_20261025_v1`:24 scenes,2400 episodes,1,437,987 frames. Use `train_config.ee20_mix24.sh` and the versioned `train_contract.ee20_mix24_20261026.json`. The new explicit camera mapping is cam_high→top_head; wrist mappings remain unchanged. Supervision combines action_valid, source.terminal_padding, loader action_is_pad and per-channel action.mask. The original next40ms SDK labels are consumed without another target/RGB shift; the auxiliary world-relative action.ee_relative is not used. Geometry derives the existing wrist-relative row6D/UMI view from primary absolute EE20.

All2400 episodes remain training members, held_out=false. Frozen valid-cell mean/std is fitted after geometry over every numeric training window, without decoding videos; batch-merged Welford moments are checked against128 actual windows through the existing scalar fitter. It changes computation efficiency only, with no population/normalization formula change. Raw next-state pose equality was checked across all valid in-episode neighbors (maximum absolute error0). Export whole-video SHA credentials are reused with current size/stat checks; numerical and metadata SHA are freshly computed.

Native optimizer/trainer,16x8/GA1/global128,200K/warmup1K,6-frame MEM/20-step spacing,H25,model-only every5K and training-pool eval-mode every5K/max100 batches are unchanged. Final200K is primary. Data CPU acceptance, real-base strict forward/backward,16-rank IB and model-only reload remain separate launch gates. No qualification result is inferred from file existence or CPU tests. Runtime launch evidence is stored in `./runs`; the live run is `./checkpoints/training`. No rollout is authorized in this run.


### Input completeness correction before allocation

The full mix24 instruction pool contains231 distinct prompts;6 exceed the native64-token budget, with maximum111 including the native assistant suffix. The queued attempt was stopped before any GPU allocation/training, retaining its spec/logs. This profile explicitly uses tokenizer_max_length128 in BOTH the native trainer and single-GPU qualification; saved model config retains128. Other profiles keep the native default. The tokenizer algorithm, tensors, dataset membership, optimizer schedule, batch, action contract and loss are unchanged. CPU checks exercise actual native prepare_language and the original tokenizer on all instructions. Original failure is retained as native_tokenizer_preflight.json in the launch audit.

Active run after the input-completeness correction: ./checkpoints/training The v1 queued attempt was retired before GPU allocation; its metadata and evidence remain immutable.

## 2026-10-26: exact sparse MP4 input and single-node qualification

The mix24 pool, frozen manifest/statistics, relative EE20/row6D/UMI boundary,
H6/interval20, horizon25, resolution, augmentation, pretrained model, optimizer
and200K completed-update schedule stay fixed. HYVLA_VIDEO_DECODE_MODE=sparse_rgb
uses the stock LeRobot metadata/numerical loader with the same PyAV decode,
RGB conversion and float32 nearest-PTS rule, without RGB-converting every
unused frame. It never reads XPolicyLab HDF5 encoded image bits, swaps channels,
re-encodes a source MP4 or persists a full image cache. Stock remains the
default for historical profiles. Actual24-scene/54-window augmented outputs
were bitwise identical; six full-history samples improved1.75x on the control
CPU. This is not an end-to-end CUDA speed claim.

The native Hy-VLA entry still constructs policy/AdamW/scheduler/Accelerate and
ZeRO-2. Its EE20 loop counts completed optimizer updates for GA>1. A denominator
over all valid physical cells of all ranks and microbatches prevents biased
averaging of unequal microbatch masks. Accelerate/DeepSpeed loss scaling is
compensated; inactive12, invalid, terminal and episode padding remain excluded.
Accumulation continues across loader epochs. Every update asserts the actual
LR against1000 warmup/150000 cosine-duration update semantics.

The authorized single-node candidates are8GPU x batch16 x GA1, then batch8 x GA2,
then batch4 x GA4 only upon real CUDA OOM; each has effective batch128.
Set HYVLA_PER_DEVICE_BATCH, HYVLA_GRAD_ACCUMULATION,
HYVLA_LOADER_WORKERS=8, HYVLA_LOADER_PREFETCH=2, NNODES=1,
NPROC_PER_NODE=8. The wrapper's --performance-probe --qualification-updates=30
is bounded, saves no checkpoint and is never formal training. Regular
--qualification performs real updates plus model-only save and fixed-input
reload. Scientific200K training is separately gated on results.

If worthwhile, the new run initializes fresh from the pinned UMI robotics base;
the old5K checkpoint is retained as historical evidence and is not loaded.
No claim of optimizer/RNG resume is made. Save/eval remain every5000 completed
updates; primary checkpoint200000; train-pool eval has held_out=false and at
most100 real loader batches (actual example count depends on qualified
microbatch/topology). Final artifacts remain model-only with no optimizer,
training_state or DCP files.

Contract: train_contract.ee20_mix24_videoopt8_20261026.json.
Evidence: ./runs
