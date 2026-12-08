# Mix24 24-GPU DataLoader deep diagnostic

Run `bash debug_24gpu_data_deep.sh` on each of the three 8-GPU nodes through the
same scheduler command. It does **not** load Cosmos weights, train a model,
write checkpoints or modify the dataset. It executes the real `MixDataset`,
`MixGroupedSampler`, original `decode_frames`, worker count, micro-batch,
accumulation and pin-memory settings. It adds tracing proxies around PyAV,
Parquet and resize calls; their bitwise outputs are tested locally, but the
instrumentation does add overhead. A small NCCL synchronization keeps all
24 ranks aligned and existing static IB and transport checks remain active.

Defaults: seed 42, 24 sampler ranks, 2 workers/rank, B=8, accumulation=2,
400 optimizer-step equivalents, 10.5 seconds minimum per step, warning at
30 seconds and DataLoader timeout 180 seconds. The pacing approximates the
failed run; it does not reproduce model computation, VRAM pressure, or the
full FSDP communication workload. A clean result is not proof that training
is fixed. Normal completion takes at least about 70 minutes plus startup.

`DEEP_START_STEP=282 DEEP_STEPS=5 DEEP_PERIOD_SECONDS=0` starts with formal
step 283, but starts fresh worker processes and caches, so it is only a quick
targeted replay. `DEEP_WORKERS=4` compares worker count; `DEEP_PIN_MEMORY=0`
compares pin-memory. Change only one setting per diagnostic comparison.

Outputs are under
`${OUTPUT_DIR:-./outputs}`.
Each node has `launcher.log`, NCCL files and `traces/rankNN/stalls.jsonl` on
a detected hang. Logs contain the rank's pending expected episode/sample and
current worker snapshots. The expected item and a worker's current item may
differ because DataLoader prefetches and returns samples in order. Each worker
also records its last 16 successfully collated sample indices; a matching index
means collate returned, not that the queue feeder or pin-memory transfer succeeded.
Each worker
holds only its latest state in shared memory; a parent watcher emits snapshots
after `DEEP_WARN`, and Python's `faulthandler` timer is armed for every sample.
Worker stack files are node-local under short `/tmp/cdp.*` paths and copied
into the shared snapshot when detected. Python stacks can identify a call
boundary but do not guarantee a native FFmpeg/kernel stack.

`[RDMA COLLECTIVE PASS]` confirms the initial NCCL collective; `[DATA BOOT]`
identifies rank, sampler position, worker count and log path; `[PROGRESS]`
shows rank-0 progress. `[DATA SNAPSHOT]` and `[WORKER STACK]` precede a timeout.
`[DATA DIAGNOSTIC PASS]` means this run finished; `[RDMA EVIDENCE]` verifies
transport after normal completion. On failure, retain the launch log, NCCL
logs and all rank snapshots; do not infer that a missing snapshot means no hang.
