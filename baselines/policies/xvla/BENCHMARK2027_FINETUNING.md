# Benchmark2027 X-VLA prepared EE20 adaptation

This opt-in uses the vendored **official X-VLA** Florence-2 + SoftPromptedTransformer,
`xvla/train.py`, native AdamW parameter groups, Accelerate/DDP and native
`XVLA.save_pretrained` / `XVLA.from_pretrained`. It is not a Pi05 or LeRobot trainer.
The legacy HDF5 launcher and its action conventions remain available without the opt-in.
No formal training or rollout is authorized by this adaptation.

## Current draft update (2026-10-25)

The next dataset is **not selected**. The user retired curated25_v4 for future
training and will supply a new path. Neither curated25_v4 nor official26 is an
approved fallback. Their data readers and prior qualification evidence remain
historical references only; the prepared launcher and native prepared loader
refuse formal training with them. The native loader still permits explicitly
marked qualification runs, not new formal training. This revision starts none.

`profiles/benchmark2027_training_draft.json` records the current review contract:
16 GPUs x batch16/GPU x accumulation1 = global256. Only actual OOM permits the
32-GPU fallback, with batch8/GPU, retaining global256. The default deployment
shape in this draft is 2x8 GPUs, with 4x8 as OOM fallback. These resources describe
future training; they do not expand the previous two-single-GPU qualification
allowance or authorize any new job. Three views (head, left wrist, right wrist)
remain required. A supplied new dataset must pass its own timing, validity,
normalization and processor checks; the old population statistics cannot be reused
as if they describe the new population.

The user has specified **no train/validation/test split** for the next selected
training dataset: all supplied training episodes are training members. No separate
validation/test subset is carved out. Normalization uses valid samples from the
entire selected training population; no held-out validation/test claim is made.
This applies only to the user-selected training dataset and does not authorize
importing neighboring evaluation datasets. Fixed5k model-only saves and final100k
primary-checkpoint selection remain unchanged. The dataset path is still pending.

Warmup investigation: original X-VLA paper Appendix H specifies heads/prompts-only
training for1000 iterations, then1000 iterations of joint LR warmup. At original
upstream revision `6c4ecfb8be458ae7c0c96094e4b0add4174f4fe2`, both train.py and
peft_train.py gate LR warmup on use_cosine_decay (defaultFalse), and the README
finetuning command omits that flag despite passing warmup_steps2000. This is a
paper/default-command mismatch; author intent and the released RoboDojo run's
actual scheduler flags are unverified. The user approved treating the missing
warmup as an omission in our next pipeline. The prepared command now passes
`--use_lr_warmup --warmup_steps 1000`,
independently of cosine decay. Updates0..999 adapt prompts/heads with VLM/core LR0;
at step1000 joint LR starts at0, step1500 is half LR, step2000 reaches the configured
group LR and remains constant. The legacy cosine path and opt-out remain intact.
The user selected weight decay0.01 following the original X-VLA downstream
finetuning recipe. The prepared launch passes `--weight_decay 0.01` explicitly,
and the bounded qualification optimizer uses the same value. Other optimizer
hyperparameters and the native parameter grouping remain unchanged.
Only one independent seed0 run is planned; no formal run has started.

Released-checkpoint verification: HF dataset `RoboDojo-Benchmark/RoboDojo`, revision
`269457a3b42d8d0ae69898a601f2c1487c2f826e`, contains only config.json,
model.safetensors and state.json in each X-VLA seed0/1/2 ckpt-100000 directory.
The three configs are byte-identical (SHA256
`a68b4f33864d9531af6a632fde74db05ec0f0c682345e45087d34e1612ca7062`) and contain
no weight_decay or optimizer training configuration. state.json records only
global_step100000. The actual released-run weight decay is therefore NOT_VERIFIED;
the original paper's0.01 must not be reported as a confirmed RoboDojo run value.
The public RoboDojo trainer default is0; CLI overrides for those runs are unknown.

Column-major external rot6D remains the user contract. It is mathematically a
permutation of the upstream interleaved flattening, but a strictly loaded pretrained
action encoder/decoder is sensitive to coordinate meaning. The processor now maps
external [R00,R10,R20,R01,R11,R21] to native [R00,R01,R10,R11,R20,R21] on each arm,
after external normalization, for proprio, action targets and action masks. Native
noise/x_t are consequently expressed in model coordinates. Generated actions are
inverse-packed before external denormalization and quaternion conversion. Both
representations use the FIRST TWO COLUMNS, not two matrix rows. No source dataset,
normalization file or checkpoint tensor is rewritten. Rotation normalization stays
identity and xyz/gripper slots do not move. A version2 ee20_contract records both
layouts and the20-slot permutation; reload verifies that metadata. Old version1
checkpoints retain their original column-major model-coordinate interpretation.
The new CPU checks establish packing/mask/geometry and processor round trips;
previous GPU qualification remains historical and is not reclassified as evidence
for the pending dataset or new packing.

Sources: https://arxiv.org/html/2510.10274 (Appendix H);
https://github.com/2toinf/X-VLA/blob/6c4ecfb8be458ae7c0c96094e4b0add4174f4fe2/train.py;
https://github.com/2toinf/X-VLA/blob/6c4ecfb8be458ae7c0c96094e4b0add4174f4fe2/README.md.

## Initialization and recipe boundary

Robotics-pretrained Foundation: `2toINF/X-VLA-Pt`, revision
`c1c4a64a7e03ac5b95c468bf1578f3d03651b53b`.
Local root: `./runs`.
Weight SHA256: `433acffc992f457b1737d35ae20f81a895521f38eadaf03c736b6c0b0af1c93e`.
This is not a LIBERO/RoboTwin downstream checkpoint. The native 20D pretrained action
encoder/decoder are strictly loaded, not replaced. The native horizon remains30,
with domain_id0 matching the existing XPolicyLab adapter. No new prompt domain is invented.

The draft retains the existing XPolicyLab X-VLA launcher:100000 optimizer
updates, AdamW LR1e-4, VLM/soft-prompt coefficient0.1,
betas(0.9,0.95), weight decay0.01, eps1e-8, clip1, seed supplied by the launcher,
BF16 Accelerate training compute with FP32 parameters; deployment/fixed-input inference uses FP32. First1000 updates give zero LR to VLM
and transformer core; action heads/soft prompts train. Afterwards all groups use
the1000-step linear warmup followed by their constant configured LR. This is an LR
freeze, not requires_grad=False; Adam moments can accumulate during the LR0 stage.
The prepared command enables use_lr_warmup and keeps use_cosine_decay=False.
No EMA, MEM, continuity loss, FSDP conversion or Pi05 LR/batch/horizon is introduced.
Effective batch is now fixed256:16x16 (primary) or32x8 (OOM fallback), accumulation1.
The two-GPU task allowance is only qualification.

## Historical frozen datasets and normalization

Both are existing LeRobot v3,25Hz prepared exports, not converted or rewritten here:

| Profile | Dataset suffix under simulation/dataset | Episodes | Frames |
| --- | --- | ---: | ---: |
| curated25_v4 | pi05_ee20_curated25_clean100_control25hz_gripper01_20261010_v4 |2500|3035608|
| official26 | pi05_ee20_official26_lerobot_v1 |2600|1375816|

All episodes are training members; neither profile provides held-out validation/test.
There is currently no selected training population. Both profiles below are
historical qualification references, never selected automatically. Source data,
videos, timestamps, episode
boundaries and already-corrected control targets are read-only. No next-frame shift,
joint delta or robot-base frame remapping is added. Three images stay RGB.
MP4 decoding uses PyAV rgb24; XPolicyLab HDF5 image buffers do not enter this reader.
The legacy upstream FastAPI image decoder is not used by the XPolicyLab policy server.

External state/action width20: left xyz + first rotation column + second column +
gripper, then right. Model width remains20, with the rotation slots packed as above.
The frozen population stats supply the exact affine
(value-offset)/scale; no clipping; rotation offset0/scale1. Provenance pins both
stats files by SHA. Gripper state is past command normalized01.

Validity is the authoritative repaired `supervision.ee_valid`, inverted
`source.terminal_padding` and exclusive episode boundary, expanded to20 cells.
Historical recorder-native flags remain traceability data; they do not redefine
recovered EE supervision. Physical dimension20 equals model width20, so there are
no12D Pi05 padding slots. Invalid values are zero **before** diffusion noise, x_t,
preprocessing and loss; padding never becomes repeated supervised final actions.
Empty validity yields finite zero loss/gradient. Component valid counts reduce
across DDP ranks, retaining the native position500/rotation10/gripper1 weighting
and each arm's native mean, including unequal per-rank validity.

All20 input coordinates use the same population affine. Native EE6D preprocessing
zeros both gripper channels in action/proprio. Its gripper BCE separately receives
physical01 targets. Native inference applies sigmoid, so those generated gripper
coordinates already are physical01: inverse affine applies to xyz/rot while these
two coordinates are restored from sigmoid outputs. This avoids a double inverse
normalization and invalid BCE targets. Native resize224/bicubic -> color jitter
0.2/0.2/0.2/hue0 -> ImageNet normalization is used for training; no inference jitter.

## RoboDojo control consumption (source audit, no rollout)

Checked the existing checkout and official simulator revision
`f57e1633ffed59761bc8e568cfe7530c4b33381c`. `env_cfg/arx_x5.yml` sets collect_freq25;
`env_cfg/sim/sim_config.yml` sets dt0.004 and decimation1. ObsManager therefore
sets collect_interval=1/(0.004*25)=10. The X-VLA deploy loop consumes each returned
action sequentially via take_action/take_action_batch. EE mode calls IK on the
absolute pose, then process_control_info emits10 joint-space targets:8 interpolated
targets with alpha1/9..8/9, then2 exact target holds. Gripper joints are also
interpolated/clamped and have a further per-step limit in MetaControl. A target
therefore consumes40ms of simulation time; physics runs at250Hz. Inference and
rendering can make wall time longer. execute_steps10 implies400ms of simulated
control per query, not a40ms wall-clock inference guarantee. These facts were
checked with the actual pure interpolation method in a CPU harness, without Isaac.

The simulator supports both joint and EE actions. The public RoboDojo X-VLA route
uses RoboDojo_ee/EE6D; its metadata has no idx_for_delta, so future pose samples
remain absolute, not increments. The pose is in the environment-local world frame:
get_real_endpose subtracts env_origin translation, retaining world orientation.
That API's is_relative=True describes the reference frame, not delta actions.
The controller/planner owns world/base conversion and IK. The prepared contract
retains absolute xyz, column-major rot6D externally, gripper01 and wxyz execution.
The old handler's30Hz assumption and interpolated future-state targets are not
silently inherited by a corrected25Hz control-target dataset. A new dataset still
needs its actual command timing, frame, EE-link/TCP and source-index alignment audit.
Training-loader resampling and simulator250Hz interpolation are separate operations.

## Environment and CPU check

Dedicated uv environment: `./runs`.
It imports tested Torch2.7.1+cu128/Torchvision0.22.1+cu128 and healthy transitive
packages read-only from `dm05_xpolicylab_gpu`, with isolated Transformers4.51.3,
Hub0.34.4, Tokenizers0.21.4 and X-VLA dependencies. No shared environment is modified.
`benchmark2027_env.sh create` refuses existing environments; `check` is CPU-only.
A private uv cache with copy link mode avoids shared-cache lifetime races.
CPU success does not establish CUDA availability or multi-node qualification.
Do not use the old OpenPI .venv or a Transformers5 DM05 package as X-VLA runtime.

```bash
export PYTHONPATH=$PWD:$PWD/xvla
export PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=''
ENV=./runs
$ENV/bin/python -m pytest -q -p no:cacheprovider tests
$ENV/bin/python benchmark2027_cpu_check.py --out /CANONICAL_AUDIT/new_attempt
source profiles/benchmark2027_pending_dataset.sh
XVLA_DRY_RUN=1 bash train.sh RoboDojo REVIEW arx_x5 ee 0 0,1,2,3,4,5,6,7
```

The dry run prints a non-executable native command template and creates no training
run. Formal prepared launch remains blocked until the user supplies a new dataset,
its profile is registered and qualified, and formal training is authorized.
Changing XVLA_DRY_RUN or XVLA_FORMAL_TRAINING_AUTHORIZED cannot select an old profile.

## Persistence and deployment

Formal saves: every5000 **completed optimizer updates**, retain all, final100000
primary; no test-result selection. Output:
`./checkpoints/training`.
Each contains native safetensors/config, train_config, processor/tokenizer assets,
population normalization stats, EE20 contract, source snapshot, provenance and full
SHA256/size manifest. No optimizer/scheduler/RNG/training_state/DCP shards are written.
The native DDP export needs no temporary DCP. Other distributed backends are refused
until separately qualified. optimizer_resume_supported=false;
model_only_inference_checkpoint=true. Budget approximately3.52GB/checkpoint,
~71GB for20 checkpoints plus source/processor assets; reserve90GB before formal use.
Qualification ckpt-1 artifacts are explicitly marked qualification-only and are not
formal intermediate checkpoints or initializers for a formal run.

`XVLA_DEPLOY_CONFIG=$PWD/deploy.ee20.yml` selects the new adapter, with exact
checkpoint_path/model_path (or ckpt_name-as-path), environment arx_x5 and action ee.
No latest/best fallback or step-number scaling is used for prepared checkpoints.
The checkpoint-local processor/stats are required; no fallback to a base processor.
The server provides decoded HWC uint8 RGB. State wxyz -> rotation columns -> frozen
normalization. Output inverse normalization -> rot6D Gram-Schmidt -> proper rotation
matrix -> wxyz ->16D RoboDojo packet; degenerate/nonfinite rotations are rejected.
Shared robot dimension and checkpoint resolver helpers are used.
execute_steps defaults10 and cannot exceed the native30-step chunk.

## Qualification evidence

Audit root:
`./runs`.
CPU evidence records12 actual windows/36 referenced video frames across both populations,
not exhaustive video decoding. GPU receipt/result files separately establish real
Foundation strict load, forward/backward, fixed-input poison invariance, native
model-only save/reload and deterministic fixed-noise inference. Multi-node NCCL logs
must show actual NET/IB; requesting an HCA or obtaining a Socket collective is insufficient.
Use the approved ouyangrdma image and one GPU/node, at most two nodes. Bound each
job to30minutes, all repair attempts to one cumulative hour, at most3 attempts.
Retain original failures, re-run affected CPU/GPU checks after scoped repair, and
continue from the failed stage. Formal training and simulator rollout remain stopped.
Final status and remaining blockers are in ADAPTATION_REPORT.md at the audit root.

## Numerical and placement audit corrections

The first independent FP32 reload differed by at most1.1920929e-7 from the pre-save
reference under a bitwise assertion. Its raw failure is retained. Numerical consistency
uses the unchanged framework FP32 torch.testing.assert_close defaults(rtol1.3e-6,
atol1e-5), recording bitwise equality separately. CPU processor inputs/masks and the
pretrained action-head weights remain exact checks. No training objective, weights,
dataset, checkpoint selection or inference precision changes for this correction.

Two single-GPU AIHC replicas can share one physical host. Real multi-node evidence
therefore uses two singleton jobs with distinct requiredNodeAffinity, one GPU each,
and verifies scheduler node identities plus unique hardware DMI UUIDs and NET/IB.
Container hostnames alone are insufficient. All attempts share the two-GPU cap and
one cumulative hour of allocated wall time; released-GPU download time is excluded.

## User-authorized SDK mix24 training (2026-10-26)

The user selected `policy_mix24_clean2400_sdk_ee20_25hz_20261025_v1` (2400 episodes,
1437987 frames, 24 scenes, 231 natural-language task entries). All selected episodes train;
no offline validation/test split is introduced. Historical profiles remain blocked for new training.
Use its pinned `meta/consumption_stats_ee20_affine.v1.json`: selected-valid pooled affine
xyz/gripper mean/std, rot6D identity, no clipping. The prepared export's offsets/scales are
consumed exactly, rather than substituting the unmodified raw stats or another population.
The data boundary aliases `cam_high` to the head view and consumes `action_valid`,
`action.mask`, terminal padding and exclusive episode boundaries. No extra label/RGB shift
or temporal interpolation is applied. SDK floating-point gripper roundoff within 1e-6 of
[0,1] is snapped only at the processor boundary; larger violations fail.

Retain 16 GPUs x batch16 = global256, 100k completed updates, seed0, native AdamW
weight decay0.01, independent joint warmup, three views, and every5k model-only saves.
The full allocation first runs bounded single-GPU strict load/forward/mask-poison/save/reload
and a real batch16/rank forward/backward with actual cross-node NET/IB. Only then may
its immutable source snapshot pass the formal launch gate. Qualification updates do not
carry into formal training, which reloads the original robotics-pretrained foundation.
Formal checkpoint roots remain `experiments/training/xvla/xpolicylab/<run>/ckpt-<step>`.

Dataset qualification found native50-token truncation (maximum108 tokens across231 instructions). For this approved population only, persist128-token processor capacity and verify full prompts plus exact reload; legacy artifacts retain their50 default. No foundation parameters or architecture are changed.

Launcher repair2026-10-26: the dedicated environment imports Accelerate through a read-only dependency overlay, which does not create bin/accelerate. Invoke the native CLI as the dedicated Python -m accelerate.commands.launch, both in full-topology qualification and formal launch. No package/environment change or training-configuration change. Original job-tfvgz30nz2mh single-GPU strict load/forward/model-only reload passed; original failure/logs remain. Retry uses a fresh run identity and redoes the affected distributed qualification; unchanged model/processor evidence may be reused only with byte-level compatibility proof.

User-authorized2026-10-26 single-node8GPU option: preserve global256 via microbatch32/GA1, run5 real qualification updates to include persistent Adam state and steady-memory behavior, and reload the robotics-pretrained base before formal100k. Data,normalization,mask,action,LR,warmup,seed and every5k model-only persistence are unchanged.8GPU intranode collectives are checked; cross-node RDMA is not applicable. The unstarted16GPU request is stopped to avoid duplicate training. Micro16/GA2 remains a conditional engineering fallback requiring its own valid-count-normalized implementation/qualification if batch32OOM.

Inference-backend repair2026-10-26: native training's set_seed enables cuDNN benchmark.
A fresh process using benchmark=True first reproduces the live-model reference to8.94e-8;
using False first exactly reproduces the previous cold reload instead. The difference is
1.23e-5 with the same weight artifact. Preserve both original failures and paired controls.
Use explicit FP32/no-autocast, benchmark=False for the FIRST fixed-input inference convolution
in qualification and deployment, restoring all training flags on exit. Do not alter BF16
training, optimizer, masks or the existing torch.testing.assert_close criterion. Persist exact
fixed input arrays and actual backend flags, then independently verify them after export.
Source: https://docs.pytorch.org/docs/2.7/notes/randomness.html#cuda-convolution-benchmarking

## Full-state checkpoint policy for future X-VLA runs (2026-10-28)

The completed `xvla_mix24_sdk2400_full_100k_8gpu_global128_20261027_weixiaobao_retry2`
run remains model-only. It has no AdamW state or per-rank RNG snapshots, so its
checkpoints cannot provide exact optimizer continuation. This addendum changes
the source and launch template for **future runs**; it does not rewrite that run.

The prepared EE20 launch now passes `--checkpoint_mode full_state` and keeps
the 5,000-completed-update interval. Each new checkpoint atomically stages an
inference-compatible `save_pretrained` export, processor/tokenizer, frozen
normalization, provenance and source snapshot, plus Accelerate's model/AdamW
state and one RNG file per rank. `scheduler_state.json` records the completed
step and group LRs. `data_cursor.json` records epoch and within-epoch batch
offset. The map-style loader uses the same `DistributedSampler` permutation and
per-sample deterministic ColorJitter seed so prefetch cannot shift the resumed
sample or augmentation stream. The SHA256 manifest covers every saved file.
For full-state CUDA training the trainer requires deterministic PyTorch/cuDNN
algorithms and `CUBLAS_WORKSPACE_CONFIG=:4096:8`; the launcher sets the latter
before execution. The checkpoint records these settings and rejects a mismatch.

Use `--resume_from /absolute/path/ckpt-N` (or `XVLA_RESUME_FROM` in the launch
template) only with the same dataset, base, scientific settings, 8-GPU topology,
per-GPU batch, source fingerprints and a fully written full-state checkpoint.
The trainer rejects a model-only checkpoint, mismatched hashes, changed source,
changed hyperparameters or changed sampler cursor. The next update is `N+1`.
Changing world size or batch size during an exact resume is unsupported.

The approved run configuration remains mix24 SDK2400, X-VLA Foundation base,
8 GPUs × batch 16 × accumulation 1 = global 128, 100,000 updates, seed 0,
AdamW with weight decay 0.01, the previously approved freeze/warmup schedule,
three cameras and EE20 absolute column-major rot6D. The new persistence format
stores optimizer data and duplicates model weights inside `training_state`, so
disk consumption must be budgeted against actual qualification size before a
new formal run. `profiles/benchmark2027_full_state_resume_20261028.json` is
the reviewable configuration snapshot. No new formal training was started by
this policy change.

Qualification evidence is under
`./runs`.
Without deterministic CUDA settings, two restored next updates had identical
RNG and loss but differed in a small fraction of action-head values by at most
`9.313225746154785e-10`. With deterministic settings, two restored updates
were bitwise identical on the inspected 614,400 action-head values. An actual
8-GPU full-state save/reload still needs its own bounded qualification before
any future formal training.
