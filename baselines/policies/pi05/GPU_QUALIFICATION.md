# Native Pi05 GPU qualification

This entry is for bounded qualification only. It never invokes native trainer.main,
init_train_state, train_step, optimizer creation/update or a simulator.

Environment: ./runs
It reuses the healthy CPU contract dependency layer read-only. The legacy
LeRobot GPU prefix was incomplete (including missing torch/_utils.py and
torchvision/version.py) and is not modified or treated as qualified.
CUDA12.8 vendor files are reused as immutable hardlinks; CUDA PJRT0.5.3 and
NVCC12.8 are installed in the new prefix. The healthy Torch2.7.0+cu126 package
is used for the CPU reader and CPU safetensors serialization. This is native
JAX CUDA qualification, not a Torch/FSDP2 qualification.

The entry pins CUDA12.8 library preloading and checks both the actual CUDA
runtime and JAX plugin runtime version (12080). Inspect environment evidence
before calling the environment qualified.

Stages:
1. A single allocated A800: strict original3B payload load, full parameter/head
   identity, real forward, invalid/empty-mask controls, fixed-observation
   inference, native parameter-only save, full parameter hash restore and native
   policy/processor/tokenizer reload/inference.
2. Two8-GPU nodes, CPU122/node, memory970GiB/node, HCA1/node using the approved
   ouyangrdma image: actual JAX16-GPU collective forced to NET/IB, native global256
   loader with disjoint samplers, native JAX FSDP group8 initialization, real3B
   forward, distributed parameter-only save/restore and repeated forward.
3. A fresh single-GPU process on an owned device reloads the distributed export
   and compares against the single-GPU fixed input/noise reference.

Registered scientific recipe is unchanged. Qualifications execute zero optimizer
updates. Checkpoints live only under the dedicated qualification experiment,
with optimizer_updates=0 and qualification_only metadata, not formal5k training
artifacts. Keep all source/manifest/spec/environment/log identities and original
failures. Code snapshots come from committed Git blobs and are outside Git.

Do not infer training throughput, backward/optimizer-memory feasibility or task
success from this forward/export qualification. No rollout or formal training
is authorized by this entry itself.

## Distributed export repair (2026-10-25)

The first two-node qualification passed real global-batch256 forward, then
exposed a collective-order error: rank zero invoked Orbax's NumPy restore alone,
while the other rank entered the export-status broadcast. Orbax restore itself
synchronizes all processes, so these collectives cannot be interleaved.

All ranks now restore the temporary parameter-only checkpoint before rank zero
writes the final safetensors artifact. Non-primary ranks discard their CPU copy.
The data, base parameters, action contract and optimizer update count are
unchanged. The failed attempt and its temporary parameter shards remain evidence;
the retry uses new source and output identities. GPU qualification performs no
optimizer update or rollout.

## Independent-process numerical audit

The repaired two-node export passed complete parameter hashes and same-mesh
forward parity. The standalone process still failed its comparison to the
earlier single-GPU run (maximum absolute action difference0.00502014), although
the model safetensors hashes match. That failed assertion is retained unchanged.

benchmark2027_compare_reload.py loads the old and new artifacts in one fresh
process, verifies all deployment payload hashes, and compares fixed-noise
inference and repeats with the original1e-5 tolerance. It records cross-run
differences separately without replacing the original failed reference.
This read-only audit neither updates weights nor runs simulation.

## Recipe update after the recorded GPU checks (2026-10-25)

The user enabled EMA0.99 and native training image augmentation for future runs.
The helper now creates an initialized EMA view at step0 when configured, equal
to loaded parameters with zero updates. That is not a real EMA update/backward
or memory qualification. Previous GPU results retain their old source/recipe.
Requalify affected EMA-state and augmented-training behavior before an expensive
run; do not overwrite earlier reference outputs or failure evidence.


## Numerical reproducibility follow-up (2026-10-25)

The historical cross-run golden-output FAIL is retained. It is not a checkpoint
payload discrepancy: fixed input/noise, processed inputs, all BF16 parameters
and pre-optimization HLO match. Independent default compilations choose
different Triton GEMM tilings/stages; the separately compiled image-prefix
diagnostic differs while language embeddings match. Default compiled outputs
are stable within a process but not across fresh compilations. A completed
default control differed from the old golden output by0.09832763671875; this
must not be dismissed as a proven harmless epsilon.

A separate runtime defect was found: the bootstrap could mix incomplete
cuDNN9.7.1 sublibraries with complete9.5.1 sublibraries and abort with
CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH (1002). For the bounded follow-up,
the launcher pins the entire existing cuDNN9.5.1 library set using both
LD_LIBRARY_PATH and explicit LD_PRELOAD before importing Torch/JAX. CUDA
runtime remains12.8. This is a per-launch correction, not a package installation
or a claim that every old bootstrap is repaired.

With the coherent library set, one saved XLA autotune record and two independent
fresh processes that require complete reuse produce identical action outputs
and identical prefix/KV arrays. Parsed backend configurations also match.
Disabling autotuning was checked separately with the coherent libraries;
the old golden artifact and its1e-5 tolerance were not replaced.

Durable evidence, exact bootstrap, frozen source, autotune record and report:
 ./runs

For future strict qualification, freeze input/noise, precision, batch/mesh shape,
source, GPU/runtime/library identity and autotune choices before making a
reference; verify reuse in a fresh process. Scope caches by those identities.
Do not reuse this batch1 inference cache as a full-training/multi-host cache or
silently change the training recipe. The preserved historical reference remains
FAIL under different compilation choices. The follow-up has no optimizer updates,
formal training or rollout, and does not qualify the new EMA/augmentation recipe's
3B backward or memory footprint.

Primary explanation: https://openxla.org/xla/determinism

## Hardened launch and qualification bootstrap (2026-10-25)

Source implementation: 6e32d931abb3f2957855660f40f1a8f334ed2ffc.
The train entry and both GPU qualification entries now share gpu_runtime.sh /
benchmark2027_runtime.py before Torch or JAX imports. The bootstrap requires the
complete coherent cuDNN9.5.1 library set and CUDA12.8 runtime. It rejects missing
libraries and conflicting XLA autotune flags, writes unique per-job/per-node
bootstrap/runtime evidence, and includes runtime/autotune provenance in future
model-only exports.

Strict numerical qualification uses capture then replay. Capture writes a frozen
numerical_profile.json and autotune.textproto. Replay requires the cache SHA,
GPU/runtime/library identity, source, all BF16 parameters, processed observation
and noise to match, and requires complete AOT autotune reuse. Never use the batch1
inference profile as a training or multi-host compilation cache.

Bounded A800 job qualification-run completed Succeeded: one capture and two fresh
processes all passed the full sampler, with repeat/cross-process maximum absolute
action difference0. This capture also matched the historical golden output0;
the original failed runs and thresholds are retained. This establishes the
hardened inference launch contract for the tested shape/GPU/runtime, without
qualifying backward, optimizer/EMA memory, throughput, or simulator behavior.

CPU regression checks:27 passed. Durable logs, specs, source snapshots and results:
 ./runs
Profile/output:
 ./checkpoints/training

No optimizer update, formal training or rollout was run.
