# FastWAM / AHA-WAM real3 audit

Both reviewed checkpoints loaded strictly and produced finite predictions from
the same saved real three-camera observation on 2026-11-14. No robot commands
were sent. This section records the original audit; the Songling step 1000
FastWAM checkpoint was subsequently registered in the evaluator webpage.

## Joint interpolation handshake (2026-11-15)

FastWAM metadata includes `clipLower`, `clipUpper`, and `clipSource`. The two
14-element bounds come from the same `LOWER` / `UPPER` constants used by
`convert_actions()`. The Client requires them to construct its measured joint
anchor before interpolating a chunk. Missing fields caused
`chunk interpolation requires explicit physical joint bounds`; the fix does
not change action clipping, model statistics, or robot control limits.

`test_contract.py` covers adapter metadata through the JSON server and Client
playback, including rejection when either bounds field is missing. The deployed
step 1000 server also passed a real-observation Client dry-run: two complete
32-action chunks, 64 model steps, and 430 interpolated samples, with no hardware
commands published. Evidence is in
`/home/agilex/.cache/songling_eval_orchestrator/fastwam_bounds_fix_20261115/`.

## Original checkpoint audit (2026-11-14)

| Model | Training status / step | Native output tested | First inference¹ | Out-of-range joint / gripper values | Maximum joint / gripper correction |
|---|---|---|---|---|---|
| FastWAM | converged / 36000 | 32 × joint14 | 2.64 s | 39 / 0 | 0.231886 rad / 0 m |
| AHA-WAM | stopped intermediate / 15000 | first 16 × joint14 | 7.09 s | 4 / 16 | 0.029581 rad / 0.015362 m |

¹ Includes exact-prompt T5 encoding on the first request. Weight loading took
116.79 s and 127.98 s respectively. These are single-observation diagnostics,
not closed-loop throughput or hardware success measurements. Both first raw
targets contain at least one value outside the installed Piper SDK ranges.
The largest first-target joint change from the captured state was 0.531062 rad
for FastWAM and 0.166345 rad for AHA-WAM.

The captured pose was not the saved mean of 500 training initial frames:
7 of 12 joints differed by more than the configured 0.02 rad home tolerance;
the largest difference was left joint 5, 0.239256 rad. Under the actual mixed
training state statistics, the largest absolute z-score was only 2.164
(right joint 5), and no state channel reached the training ±5 clipping limit.
Pose mismatch may influence predictions; one sample does not establish that a
checkpoint is broken or that mixed-embodiment normalization caused the errors.

The adapter reproduces the real3 reader: zero-padded canonical16 puppet state,
checkpoint z-score statistics, RGB uint8 torchvision antialiased three-view
mosaic (384 × 320), and the full training prefix plus exact current instruction.
T5 padding embeddings are zeroed and the attention mask is all true, as in
training. Native outputs are **absolute master joint/gripper targets**, not
deltas; slots 6 and 14 are discarded after inverse normalization.

Returned `actions` are clipped to shared Piper SDK joint limits and gripper
0–0.08 m. `prediction.rawCanonicalActions`, `rawJoint14Actions`, and
`clipping.entries` preserve all original values and corrections. The legacy
`clipping.maxAbsoluteChange` mixes radians and metres; use the separate
`maxJointCorrectionRad` / `maxGripperCorrectionM` in the audit summary instead.
Clipping does not verify reachability, collisions, tracking, or safe motion.

FastWAM's server advertises **0.1 s / 10 Hz playback waypoints**, while the
reviewed training action samples are **1/30 s / 30 Hz**. Thus waypoint playback
is slowed by 3× before inference gaps and any further client time scaling.
It is not native-rate playback. The wrapper reuses the existing serialized
joint14 JSON transport; it does not implement robot control or camera capture.

AHA support is **first-chunk audit only**: each prediction starts empty history,
performs native video prefill, then requests one 16-action chunk using the
current observation. It does not fabricate future observations for the other
48 actions. Its online history/chunk state machine is not integrated, and
`server.py` serves FastWAM only. Use only the reviewed source/config/checkpoint
combinations below; dimension checks alone do not validate another checkpoint.

## Reproduce on the A800

From Agilex, connect with `ssh -i /home/agilex/id_rsa -p 4070 root@10.40.0.235`.
The commands below are for that remote shell. Run one model at a time after
checking available GPU memory. They load weights but contain no robot IO.

```bash
fastwam_audit_root=/mnt/world_foundational_model/weixiaobao_file/bmk/all_models_audit_20261114
fastwam_source=/mnt/gyc/benchmark2027/roboexam/XPolicyLab/policy/FastWAM/FastWAM
fastwam_run=/mnt/world_foundational/datasets/UniEmbodied-Bench/real/ckp/fastwam_real_20261029
ahawam_source=/mnt/gyc/benchmark2027/roboexam/XPolicyLab/policy/AHA_WAM/AHAWAM
ahawam_run=/mnt/gyc_ckp/benchmark2027/experiments/training/ahawam_real3_20261102_retry1
fastwam_python="$fastwam_source/.venv/bin/python"
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export PYTHONPATH="$fastwam_audit_root/runtime/deps:$fastwam_audit_root/runtime"
fastwam_common=(
  --stats "$fastwam_run/dataset_stats.json"
  --pretrained-base /mnt/world_foundational/datasets/UniEmbodied-Bench/real/ckp/pretrained/fastwam
  --fastwam-assets "$fastwam_run/assets"
  --text-cache "$fastwam_run/text_embeds"
  --device cuda:0 --num-inference-steps 10
)

# FastWAM: single saved-observation inference, then exit.
"$fastwam_python" "$fastwam_audit_root/runtime/tools/fastwam_eval_server/audit.py" \
  --source "$fastwam_source" --config "$fastwam_run/config.yaml" \
  --checkpoint "$fastwam_run/checkpoints/weights/step_036000.pt" \
  "${fastwam_common[@]}" --observation "$fastwam_audit_root/observation.json" \
  --output "$fastwam_audit_root/fastwam_inference.rerun.json"

# AHA-WAM: native first chunk only, then exit.
"$fastwam_python" "$fastwam_audit_root/runtime/tools/fastwam_eval_server/audit.py" \
  --kind ahawam --source "$ahawam_source" --config "$ahawam_run/config.yaml" \
  --checkpoint "$ahawam_run/checkpoints/weights/step_015000.pt" \
  "${fastwam_common[@]}" --observation "$fastwam_audit_root/observation.json" \
  --output "$fastwam_audit_root/ahawam_inference.rerun.json"

# Optional FastWAM JSON service; this does not select it in the webpage.
"$fastwam_python" "$fastwam_audit_root/runtime/tools/fastwam_eval_server/server.py" \
  --source "$fastwam_source" --config "$fastwam_run/config.yaml" \
  --checkpoint "$fastwam_run/checkpoints/weights/step_036000.pt" \
  "${fastwam_common[@]}" --host 127.0.0.1 --port 8851
```

The interpreter uses PyTorch 2.7.1+cu128 / torchvision 0.22.1+cu128.
`websockets==15.0.1` is installed only in `runtime/deps`; the original training
environment is unchanged. `runtime/tools/pi05_eval_server/{adapter,server}.py`
is required by the shared conversion/transport imports. The absent training
mount `/mnt/public_ckp` is not used by these commands. All native trained
modules and the exported frozen VAE load with `strict=True`.

## CPU verification and evidence

After the variable definitions above, this check loads no model or CUDA context:

```bash
"$fastwam_python" "$fastwam_audit_root/runtime/tools/fastwam_eval_server/parity_test.py" \
  --source "$fastwam_source" --aha-source "$ahawam_source" \
  --stats "$fastwam_run/dataset_stats.json" \
  --observation "$fastwam_audit_root/observation.json" \
  --output "$fastwam_audit_root/fastwam_parity.recheck.json"
```

It calls the actual training reader with deterministic decoded frames from the
saved RGB images. Checks cover exact image/state/prompt/T5-mask parity, absolute
action reconstruction, AHA empty initial history, explicit raw negative-gripper
prediction accounting, and rejection of negative measured gripper positions.
This is a transformation test, not a test of training-video decoding.

Evidence is under `all_models_audit_20261114` on A800 and locally under
`/home/agilex/.cache/songling_eval_orchestrator/all_models_audit_20261114/`:
`fastwam_inference.json`, `ahawam_inference.json`, `fastwam_parity.json`,
`fastwam_aha_vae_parity.json`, `joint_inference_summary.json`, and
`joint_input_pose_diagnostics.json`. Raw inference artifacts are unchanged.
