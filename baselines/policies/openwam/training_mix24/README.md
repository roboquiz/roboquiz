# OpenWAM-α Foundation → Mix24

Formal repaired **2 nodes ×8 A800** command (same command on both nodes):

```bash
bash ./upstream_sources
```

This explicitly enables the PyAV fix and full checkpoint saves; it is not the
no-checkpoint debug campaign. It retains 70k optimizer updates, GB384 (4×6×16),
workers/GPU=2, the 2k-warmup / 40k-cosine-to-1%-then-hold schedule, offline W&B
and full checkpoint every 5k optimizer updates. New default output:
`${OUTPUT_DIR:-./outputs}`.
`OPENWAM_OUTPUT` and `OPENWAM_RESUME_DIR` still permit an intentional alternate
output or resume. Existing experiments are not overwritten or deleted.
The repaired cloud debug run completed 500 data-equivalent updates plus 250
real optimizer updates on all 16 ranks; it did not test checkpoint roundtrip.

The Mix24 adapter now disables the PyAV Python logging callback immediately
before **each camera decode**, in both normal training and debug workers. This
addresses the native teardown/GIL deadlock captured in `job-ntha2s6xe0ne`;
`FATAL` logging alone still installs the Python callback. No frame, action,
sampling, decoder-thread or model settings are changed. A later upstream import
can re-enable that callback, so a parent-process-only setting is insufficient.
`OPENWAM_PYAV_LOGGING=original` is for an isolated control, not normal training.
See [the dual-node fix-validation command](README_DEBUG16.md#pyav-回调死锁修复验证).

`train_16gpu_ib.sh` is the independent 2-node × 8-GPU variant: micro=4,
accumulation=6, global batch 384 and the same 40k-to-floor LR schedule. It
uses its own 16-rank RDMA probe and output directory. The 24-GPU 10-step smoke
does not validate a long 16-GPU run or cross-world-size checkpoint resume.

This is an integration of OpenWAM-Official/OpenWAM at commit
`090c4d41668fcb238d77d3d5a2da9183088b119c`. The initialization is the
official OpenWAM-Alpha-Pretrain-Foundation-Model, not the RoboDojo SFT model.
The foundation already contains large-scale robot/human pretraining, so a
comparison to Cosmos-Edge PT-init does not control for pretraining data.

The shared model, Python environment, data, normalization artifact, and RDMA
runtime paths are set at the top of `train_24gpu_ib.sh`. The model has been
downloaded ahead of time; the training job does not fetch network assets.
Each of 3 job nodes should execute the same script under the scheduler-provided
`MASTER_ADDR`, `MASTER_PORT`, and `NODE_RANK` (or node `RANK`). Logs and offline
W&B files go under `${OUTPUT_DIR:-./outputs}`.

The recipe uses all 2400 episodes, the Cosmos Mix24 scene/instruction/episode
sampling logic, 32 actions, 9 video frames over a 33-frame window, 24 ranks,
micro-batch 4 and gradient accumulation 4, giving global batch 384. The actual
sampler order/grouping is not identical to Cosmos. Image augmentation is off.
Raw SDK EE20 is min-max normalized, then scattered to alpha's 80D slots 0:10
and 34:44. The normalization artifact must also be used for inference.

The default schedule is AdamW at peak LR 1e-4, 2000 optimizer updates of
warmup, cosine decay to 1% at optimizer step 40000, and constant floor through
70000. This is a task-specific adaptation, not a claim of the official RoboDojo
finetune schedule. Upstream OpenWAM counts its `global_step` in **micro-batches**:
70k optimizer updates therefore means `max_steps=280000`, and an optimizer-step
checkpoint interval of 5000 is stored with a micro-step interval of 20000.

The launcher checks asset identity across all ranks and verifies actual IB
transport before training. It retains full optimizer states at every checkpoint
for continuation; plan disk capacity for at least 14 weight copies (about
347 GB in decimal units), plus all optimizer states and temporary files.
For the roughly 6.0B trainable parameters, FP32 Adam master weights and two
moment buffers alone are roughly 72 GB per full checkpoint before other state;
14 retained checkpoints can thus approach or exceed 1.3 TB in total. This is
an estimate, not a measured on-disk size.
The output subdirectory created by OpenWAM is timestamped. Check cloud storage
quota before submitting. To resume a compatible interrupted run, pass the
timestamped run directory as `OPENWAM_RESUME_DIR`; upstream selects its latest
complete accelerator state. Resume has not been exercised across machines.

Each node selects the shared, driver-free graphics runtime matching its own
Ubuntu 22.04 or 24.04 version, verifies its manifest and core library hashes,
and prepends it to `LD_LIBRARY_PATH`. Unsupported OS/architecture fails closed.
`OPENWAM_GRAPHICS_ROOT` may point to another **validated, OS-matching** bundle.
It disables user-site/PYTHONPATH/LD_PRELOAD contamination and places caches
under the run log directory without changing `HOME`. `TMPDIR` is instead a
unique short node-local `/tmp/ow.*` directory: multiprocessing's AF_UNIX socket
cannot fit under a long shared log path. Preflight checks an actual socket.
Preflight imports required libraries and the offline tokenizer, exercises each
visible CUDA GPU and reads a real batch with the configured worker count.
`DATA_TIMEOUT` defaults to 180 seconds for worker-based preflight and training;
stalled workers report to the node's `_diagnostics/.../workers` directory.
These checks do not replace a real 24-GPU cloud run or verify disk quota.

For a 10-optimizer-step cloud diagnostic without checkpoint saves, set
`OPENWAM_OPT_STEPS=10 OPENWAM_NO_CHECKPOINTS=1` and use a distinct
`OPENWAM_OUTPUT`. The full run and the diagnostic both execute the same RDMA
preflight and use the same effective batch and data reader. The diagnostic is
limited to at most 100 updates and cannot resume another run.
If the diagnostic runs out of GPU memory, the lower-memory override
`OPENWAM_MICRO=2 OPENWAM_ACCUM=8` preserves global batch 384. As another
memory/speed tradeoff, `OPENWAM_TEXT_OFFLOAD=true` uses the upstream frozen
T5 text-encoder offload with prompt caching.

The absolute physical coordinate-frame convention of this SDK dataset must
also be honored by inference; matching the tensor slot layout alone does not
prove compatibility with any particular robot deployment.
