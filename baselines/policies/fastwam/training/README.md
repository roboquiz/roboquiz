# FastWAM → Mix24 EE20

## Repaired formal 16-GPU command

Allocate **2 nodes ×8 A800** per experiment; execute the same command on each node:

```bash
bash ./upstream_sources
```

This wrapper explicitly enables the decoder fix and full checkpointing, with
the existing 70k optimizer-step / GB384 recipe. Its new default output is
`${OUTPUT_DIR:-./outputs}`, separate
from the earlier failed job. `FASTWAM_OUTPUT` and `FASTWAM_RESUME_STATE` remain
available for an intentional alternate output or resume. No old data is deleted.

The actual FastWAM adapter now installs the same dependency-light PyAV guard
used by the successful OpenWAM two-node debug run. It calls
`av.logging.set_level(None)` immediately before each camera decode. Policy is
selected by `FASTWAM_PYAV_LOGGING` (disabled by default); `original` is only for
isolated controls. Merely setting FATAL is not equivalent. Per-camera guarding
also fixes a callback re-enabled by a lazy import inside a worker. Video threads,
frames, timestamps, EE20 normalization, and the training recipe are unchanged.
The guard hash and policy are compared across all 16 ranks during RDMA preflight.

Local verification: 3 real windows match bit-for-bit before/after the change;
two fork/spawn workers each consume 12 real examples while deliberately
re-enabling FATAL before every example. The actual Accelerate CLI also passes a
2-logical-node ×8 CPU-worker test without the DeepSpeed executable on PATH.
This verifies the repaired data and launch paths, not a physical 16-GPU long run.

Both models use shared preinstalled environments/assets, proxy variables,
IB/GDR checks, offline W&B and progress/ETA logging. Defaults remain micro=4,
accumulation=6, workers/GPU=2, LR peak=1e-4, warmup=2k, cosine to 1% at 40k,
held through 70k, with full checkpoint every 5k optimizer steps. Checkpoints
are not pruned; reserve TB-scale quota for a full retained run.

## Runtime and recipe

The 16-GPU launcher explicitly selects Accelerate's
`--deepspeed_multinode_launcher=standard` (torchrun). The scheduler already runs
one script per node, so this must not use the default pdsh/SSH path or rely on
the `deepspeed` executable being on the cloud node's PATH. `check_launcher.py`
checks the installed Accelerate's actual 2-node/8-worker command preparation
before data/model preflight, and the matching Python environment's `bin`
directory is prepended to PATH. Run `test_launcher.py -v` with the FastWAM Python
for branch regression tests; `test_launcher.py --integration` exercises the
real launch path with 2 logical nodes ×8 CPU workers on one host while removing
the DeepSpeed CLI from PATH. This does not validate real inter-node IB or GPU
training.

The entry uses the official FastWAM source at `${FASTWAM_SOURCE:-./baselines/third_party_clones/fastwam}` (initial audited revision `7faa71108368fbb3b6885649f112af607427a2d4`). It initializes the video branch from Wan2.2-TI2V-5B and the action backbone from the official interpolated ActionDiT. It does **not** initialize from the RoboTwin-policy checkpoint. A frozen UMT5 encoder is loaded online from local weights; this is not an Internet download.

The local adapter uses all 2400 Mix24 episodes, and the same `MixGroups` scene/instruction/episode/window mapping as the OpenWAM integration. The FastWAM trainer and OpenWAM trainer shuffle these keys independently, so their exact sample orders differ. A full example consists of the official RoboTwin-style 384×320 three-view mosaic, 9 frames spaced by 4 at 25 Hz, 32 EE20 actions and current EE20 state. Mix24 action and state q01/q99 affine normalization is saved to `mix24_effective_normalization.json`; it must be used for inference. There is no validation split; evaluation is disabled.

Default 2-node × 8-GPU recipe: micro=4, accumulation=6, GB=384, 70k optimizer updates; LR=1e-4, 2000-step warmup, cosine to 1% by 40k and held to 70k. This schedule is a local adaptation to match the OpenWAM Mix24 run, not the upstream FastWAM 70k cosine schedule. The upstream model and ZeRO-1 training implementation remain in use. AdamW uses PyTorch's fused CUDA path: the standard foreach path exhausted memory at the first optimizer step in the 2×A800 test. The mathematical optimizer and learning-rate parameters are unchanged, but numerical results need not be bit-identical. Full optimizer states and weights are saved every 5000 optimizer steps; verify cloud disk quota. Final and regular saves at the same step are deduplicated and existing step directories are never intentionally overwritten.

The launcher performs node-local import, offline tokenizer, actual dataset and GPU preflight, as well as 16-rank NCCL collective and IB transport checks. It uses an existing shared environment and read-only model assets, and disables runtime downloads. It writes job logs to `FASTWAM_OUTPUT/_launch`, progress and offline W&B to the run output, and worker traces to `_diagnostics`. The adapter reuses the Mix24 video reader, now with the per-decode Python-callback guard described above. A different data/runtime failure can still require separate diagnosis.

For a 10-step cloud diagnostic without checkpoints, use a distinct `FASTWAM_OUTPUT` and set `FASTWAM_NO_CHECKPOINTS=1 FASTWAM_STEPS=10`. All 16 GPUs are still used and the LR schedule remains the 70k recipe. The local 2-GPU smoke uses a smaller batch and is not a substitute for a 16-GPU multi-node test. `FASTWAM_RESUME_STATE` may explicitly identify a full `checkpoints/state/step_*` directory, but 16-GPU restoration has not yet been validated. Never point a resume at the 24-GPU OpenWAM or Cosmos checkpoints.
