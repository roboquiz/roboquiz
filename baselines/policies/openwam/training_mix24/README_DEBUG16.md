# Distributed training diagnostics

Run the diagnostics only after the training dataset, pretrained weights, and baseline environment are configured. The scripts are intended to diagnose the training runtime; their outputs are not benchmark results.

- `debug_pyav_16gpu_ib.sh` probes two-node communication, video decoding, and training with the guarded video reader. `--with-control` also runs the original reader for comparison.
- `debug_16gpu_ib.sh` separates communication, real data loading, fixed-batch training, and checkpoint save/restore. Run the same command on each node with the launcher-provided rank configuration.
- `debug_local_smoke.sh` runs a local check before reserving two nodes.

The diagnostics write per-stage reports and logs under the configured output directory. A full checkpoint test needs enough disk space for the model and optimizer state. The video-reader comparison can run without saving weights.
