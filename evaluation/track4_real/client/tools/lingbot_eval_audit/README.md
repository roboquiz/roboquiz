# LingBot real checkpoint inference audit

These commands read one saved three-camera observation and write predictions.
They do not import ROS, run a policy server, or publish robot actions. Passing
inference does not validate a hardware rollout or task success.

## Selected weights

| Model | Fixed checkpoint | Training stage |
| --- | --- | --- |
| LingBot-VA | `lingbot_va_real_20261108_r2/checkpoints/checkpoint_step_13000` | Intermediate; intentionally stopped at step 13343 of 30000 |
| LingBot-VLA | `lingbot_vla_real_20261106_r1/checkpoints/global_step_54000/hf_ckpt` | Intermediate snapshot; training was still active at inventory time |

Both paths are under `/mnt/gyc_ckp/benchmark2027/experiments/training` on
`root@10.40.0.235:4070`. Full arguments, base assets, and saved training statistics
are pinned in `run_va.sh` and `run_vla.sh`; they do not follow a changing latest
checkpoint link.

## Run

Remote audit root:
`/mnt/world_foundational_model/weixiaobao_file/bmk/all_models_audit_20261114`.
The launchers there are under `ling_tools/tools/lingbot_eval_audit/`.

```bash
# CPU imports, saved statistics, RGB decoding, and training preprocessing.
bash run_va.sh
bash run_vla.sh --check-architecture

# Only run after reserving GPU0; run the two models sequentially.
bash run_va.sh --run-inference
bash run_vla.sh --run-inference
```

Default execution never loads checkpoint tensor data or allocates a GPU.
`--check-architecture` additionally constructs VLA parameters on meta and compares
all 1555 checkpoint tensor keys/shapes, without loading their data. Outputs use
`lingbot_va_result.json` / `lingbot_vla_result.json`; override `--output` to keep
readiness and inference artifacts separate. The launchers preserve the exact
captured instruction and RGB images in `observation.json`.

## Training contracts

**VA:** Native layout is 30 channels: unavailable EE channels 0–13, left seven
joints 14–20, right seven joints 21–27, then two grippers. Agilex has six arm
joints, so slots 20 and 27 are zero and masked. Training uses absolute master
joints and raw gripper positions; Agilex grippers are metres. The native mask
is retained and the exact saved quantile statistics are used.

The first native inference has shape `[30, 2, 12]`. Its first temporal frame is
explicitly pinned to normalized zeros by the source implementation. **Those
first 12 rows are conditioning data and must never be executed as predictions.**
The audit keeps all raw rows for review but exposes only the last 12 rows in
`wireFutureActions`. First inference conditions on current images; the supplied
joint state is not consumed until later native cache updates. Online cache and
history management have not been implemented by this audit.

The existing Piper jigsaw helper uses 14 channels and 2×16 actions; it is not
compatible with this native30/2×12 checkpoint.

Gripper-unit evidence: the generated dataset's
`scripts/prepare_native30.py:46–58` copies the source master/puppet gripper
columns directly into native slots 28/29, without scaling. Lines 210–222 compute
empirical quantiles across the valid pooled training rows; the range is not a
manual `0..1` opening-fraction convention. A direct parquet comparison of 1506
Agilex rows and 1023 Tianyi rows found exact equality for all four gripper
streams. For example, Agilex left master row 1072 is `0.0419000015` in both
source and native30, while Tianyi left master row 270 is `1.0` in both. Therefore
the pooled q99 of 1.0 does not authorize multiplying Agilex outputs by 0.08.
The detailed evidence is `lingbot_va_gripper_fixture.json` in the audit root.
Agilex outputs retain metre interpretation according to this training reader.
The different raw scales show a mixed-embodiment scaling/precision sensitivity;
they do not establish that every model's normalization is wrong or authorize
an automatic remapping of existing checkpoint outputs.

The VA audit's left gripper was `-0.0039062537 m`: training q01/q99 are 0/1,
and this is the inverse quantile value of normalized BF16 `-1.0078125`. Native
inference does not clamp normalized actions. The right minimum `-0.0001 m`
equals its training q01. These are output-command-range mismatches; by
themselves they do not establish a defective checkpoint.

**VLA:** State and actions are canonical16, with absent seventh Agilex joints
padded at indices 6 and 14. Training subtracts current puppet joints from master
joint targets but leaves grippers absolute. The audit applies the exact saved
16D quantile normalization, the native `prepare_images`, `prepare_state`, and
`prepare_language` functions, and the native `<bos>` + instruction + newline
language convention. Model padding is 75 channels, horizon 50. Predictions are
unnormalized first; current joints are then added to joint channels only; finally
the two padding joints are removed. No target clipping is performed.

The RobotWin deployment helper's fixed 14D truncation and RobotWin statistics
adapter must not be used for this real-data checkpoint.

## Runtime and strict loading

Audited interpreter: `/root/miniforge/bin/python`, torch 2.5.1+cu124,
transformers 4.51.3, diffusers 0.36.0, accelerate 1.6.0. The saved torch 2.9 VA
environment contains incomplete packages and is not used. Missing msgpack was
installed only in the audit's `ling_fix` overlay. VLA uses the source-documented
LeRobot commit `0cf864870cf29f4738d3ade893e6fd13fbd7cdb5`, installed only in
`ling_overlay`; existing training packages were not modified.

VA's frozen import expects public FSDP2 names. On torch 2.5, the audit aliases
the real `fully_shard` and `MixedPrecisionPolicy` from
`torch.distributed._composable.fsdp`; these are not stubs. It asserts distributed
is uninitialized, world size is one, and FSDP flags are disabled. The native
single-GPU code does not invoke sharding. The finetuned transformer loader checks
that diffusers reports no missing, unexpected, mismatched, or errored tensors.

VLA hardcodes FlashAttention2 in three constructors. The audit temporarily uses
eager attention during construction, restoring the constructor afterwards.
It retains the same checkpoint parameters, validates every shard-index entry,
rejects duplicates and shape mismatches, loads strictly, and rejects remaining
meta tensors. Runtime versions and attention selection are included in results.

The first VLA run exposed an existing eager-path `NameError: rotate_half` in
the vendored `qwenvl_in_vla.py`. The audit binds the actual upstream Transformers
Qwen2.5-VL rotary operation in this process. No model layer is skipped and no
training source is edited. `lingbot_vla_first_failure.log` preserves the initial
failure. An independent CPU comparison validated native rotary math against
complex multiplication (max error `1.19e-7`) and native vision eager attention
against segmented softmax attention (`5.96e-8`); changing one segment left the
other exactly unchanged.

The sliding-window warning checks a nonzero window field without checking the
enable flag. Both actual VLM and action-expert configs have
`use_sliding_window=false`, `sliding_window=32768`; `max_window_layers` are 70
and 21, respectively. Actual prepared shapes yield 192 image + 48 language
prefix tokens and 51 suffix tokens, at most 291 keys. The warning therefore
does not imply a sliding-window truncation difference in this audit. The
config/input-shape evidence is saved in `lingbot_vla_window_audit.json`.

## Validation and prediction diagnostics

```bash
python3 -m unittest tools.lingbot_eval_audit.test_adapter -v
```

All three local unit tests passed (3 passed, 0 failed). They cover padding/physical units, exclusion of VA's conditioning prefix,
and VLA inverse normalization followed by joint-only delta reconstruction. The
native training-reader mappings were also independently reviewed.

Recorded inference results: VA strictly loaded its 13000 export in 31.28 s and
inferred in 5.38 s; VLA strictly loaded all 1555 tensors from 54000 in 11.19 s
and inferred in 2.22 s. Both outputs were finite. Raw future joints stayed
inside the installed SDK ranges; VA had 16 and VLA 48 gripper values outside
`0..0.08 m`. Both audit processes exited and released their GPU allocations.

`diagnose_result.py` reads a result and reports joint and gripper violations
separately against the installed Piper SDK limits from
`tools/pi05_eval_server/adapter.py`. These are diagnostics only; raw predictions
remain unchanged. Inference JSON includes raw outputs, timings, normalization
hashes, strict-load checks, and peak GPU allocation. Local artifacts are retained
under `/home/agilex/.cache/songling_eval_orchestrator/all_models_audit_20261114`.
