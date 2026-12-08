# XVLA real3 EE comparison server

Loads `xvla_real3_20261102_retry1/ckpt-30000` with the original XVLA model
implementation. This service performs inference only and has no ROS or robot
publisher. The evaluator remains responsible for IK, action validation, recording,
stopping and homing.

The actual training metadata must declare Agilex domain 16, gripper open width
0.08 m and horizon 4 seconds. The 30 target poses sample the next four seconds
(rounded to source frames and capped near episode ends); advertised nominal
`action_dt` is 4/30 seconds. Positions are absolute per-arm-base metres.
Native rot6d is row-interleaved first-two columns; the wire protocol stores
contiguous columns. Native sigmoid gripper closed scores become `1 - score`
normalized openings. No position normalization, delta addition, or Cartesian
clipping is applied. All three cameras use the exact validation image transform:
PIL bicubic 224×224, ToTensor, ImageNet normalization. Set client
`--image-preprocess raw`, not `openwam-lshape`.

The source's generic XPolicyLab simulation adapter is deliberately not used: its
single-camera path, default domain 0 and quaternion conventions do not match this
real-data reader. Native `generate_actions` is used directly, including its
gripper sigmoid and denoising process. Seed 42 is set once per reset; successive
chunks advance the RNG.

Deployment layout: copy this package and `tools/openwam_eval_server` into an
isolated runtime, copy `deploy.sh` to runtime `scripts/deploy.sh`, and provision
runtime `.venv`. Existing shared environments and policy services are not changed.

```sh
bash scripts/deploy.sh --ckpt-dir /mnt/gyc_ckp/benchmark2027/experiments/training/xvla_real3_20261102_retry1/ckpt-30000 --device cuda:0 --port 8850
```

Protocol `eef20_chunk_v1` is shared with the existing client. Ping identifies
`model_name=xvla`, exact checkpoint and assets, config hash, training metadata hash,
camera/rotation/gripper conventions. Each chunk records its native output and
proprioception, original prompt, tensor shapes and elapsed inference time.

2026-11-13 hardware comparison: the evaluator on port5054 owns this service on
A800 `10.40.0.235:4070`, remote8850/local18850. XVLA completed separate 12-step
(860 command pairs) and 60-step (3100 pairs,74.1s) closed-loop diagnostics through
the existing bounded Piper IK→joint executor, with no driver faults and confirmed
post-recording joint homing. The 60-step run approached the towel; it does not
establish folding success or full1500-step reliability. An earlier fixed-image
prediction failed the unchanged5mm IK cap at6.03mm; that result is also retained.
Evidence: `/home/agilex/.cache/songling_eval_orchestrator/xvla_comparison_20261113`.
The webpage remains configured for XVLA with T2 horizon/max1500 and no active run.
