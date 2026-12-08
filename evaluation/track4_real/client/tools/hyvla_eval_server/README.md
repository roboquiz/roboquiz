# HyVLA real-checkpoint service and inference audit

## Web evaluator online service

The `server.py` CLI serves repeated 24-future-target chunks, using actual camera
history sent by the Agilex client. It requires the same strict real checkpoint
load and UMI-relative pose reconstruction as the audit described below.

```bash
HY_ROOT=/mnt/gyc/benchmark2027/roboexam/XPolicyLab/policy/Hy_Embodied_05_VLA/Hy-Embodied-0.5-VLA
"$HY_ROOT/.venv/bin/python" -m tools.hyvla_eval_server.server \
  --hy-root "$HY_ROOT" \
  --checkpoint /mnt/world_foundational/datasets/UniEmbodied-Bench/real/ckp/hyvla_real_20261101_resume16000/checkpoints/best_059000/model \
  --host 127.0.0.1 --port 8853 --device cuda:0
```

The runtime root containing `tools` and the isolated `websockets==15.0.1`
dependency must be on `PYTHONPATH`, as in the catalog-generated launcher.

Handshake metadata includes `observation_history.protocol=rgb_time_history_v1`.
Only this opt-in metadata makes the local client subscribe continuously to the
three compressed cameras and retain a bounded real-frame history. For each
request it chooses six chronological frames at ages `[100,80,60,40,20,0]/30`
**physical seconds**; frames at or before the requested time are selected,
with a maximum sampling error of 0.2 s. Current camera frames must be fresh
within 0.5 s. Only requested times before the first captured episode frame may
repeat that first frame. Camera gaps cannot silently be filled with the current
image. The server rejects reordered, future, stale/reused, wrong-episode, or
mismatched current-image histories before inference.

ROS receive monotonic times, original ROS image stamps, chosen sample times,
and startup padding flags are retained in response `inferenceMetadata`, without
duplicating image base64 into JSON traces. Transport keeps original compressed
RGB; the server performs the exact native short-edge 224 bilinear resize and
native padded-square preprocessing. The current EEF state is the reference for
each independently decoded relative chunk. Slot0 is discarded; slots1–24 are
returned. Previously unused action suffixes never feed the next prediction.

History sampling follows actual physical time even when action playback is
deliberately slowed. It does not fabricate training-speed video or rescale
timestamps; this execution-rate difference remains a model-performance limit
to evaluate on hardware. The server still records negative gripper predictions
before the existing transport's explicit opening bounds. No pose thresholds,
joint bounds, robot mode gates, homing, or motor enable behavior are changed.

The client regression suite (152 tests, including four history-buffer tests)
and all nine HyVLA contract/diagnostic/online tests pass. The online tests cover
multiple chunks using new observations, reset, frame order and provenance, and
rejection of missing, future, and foreign-episode history. A CPU tensor-path test
also verifies six distinct chronological RGB images reach the native input and
the current EEF reference changes with each chunk. These do not establish
a completed physical rollout or towel-folding success.

Native online verification on 2026-11-14 used an isolated supplemental 4090
GPU7 at `10.40.1.116:5403` because the configured A800 SSH endpoint was
unreachable. The strict best-59000 load completed in 177.76 s. Two newly captured
ROS camera-history/EEF observations produced finite `24×20` chunks in 4.530 s
(warmup) and 1.584 s; reset followed by another fresh observation produced a
third chunk in 1.203 s. Episode/inference IDs were `(1,1)`, `(1,2)`, `(2,1)`.
First/reset observations contained five startup-padded frames per camera;
the second contained six distinct-time real frames with no padding. The actual
history transport measured about 2.325 MB for three cameras, below the 32 MB
message limit. Predicted gripper corrections remained explicitly recorded
(7, 5 and 8 values across these chunks).

The validation client created no actuator publisher and sent zero hardware
commands. Its private server PID3378464 and SSH tunnel were stopped; GPU7
returned to 7 MiB. The production A800 configuration was unchanged. Evidence:
`~/.cache/songling_eval_orchestrator/hyvla_online_live_result.json`,
`hyvla_online_server.log`, and `hyvla_online_history_check.json`.

## Saved-observation audit

`audit.py` evaluates one saved real observation using the complete real-data
checkpoint. It has no ROS imports, publisher, reset or robot execution path.
By default it exits after the audit. It does not implement full online history.

The audited checkpoint is
`/mnt/world_foundational/datasets/UniEmbodied-Bench/real/ckp/hyvla_real_20261101_resume16000/checkpoints/best_059000/model`.
Its `norm_stats.pkl` SHA256 is
`3ed07b40b15eb6106bc012c1a55fefdd32599320def41e373e2e0bdd6a2ff8e6`.
The native source and working Python environment are under
`/mnt/gyc/benchmark2027/roboexam/XPolicyLab/policy/Hy_Embodied_05_VLA/Hy-Embodied-0.5-VLA`.

The adapter follows that source's `hy_vla/data/robomind_real_dataset.py` and
`hy_vla/utils/transform_utils.py`, with these required contracts:

- Three RGB cameras; six history frames spaced by 20 source frames. A single
  saved observation only represents the episode-start boundary, at which the
  real reader repeats the current frame six times. Real online history is not
  invented. Validation images use PIL bilinear short-edge resize to 224, then
  the native model pads to 224 square and normalizes to `[-1,1]`.
- The 20-value state is the native aligned puppet EEF pose converted to UMI
  coordinates, with the first two rotation **rows**, normalized using the
  checkpoint's own state mean/std and padded to 32 values.
- Gripper values in this real checkpoint are physical **metres**. The client
  wire opening fraction is multiplied by `0.08` on input and divided by
  `0.08` on output. The RoboDojo generic wrapper's simulated gripper mapping
  must not be substituted.
- The model predicts 25 relative targets against the chunk's initial wrist
  transform (`inverse(T0) @ Ti`), with absolute gripper metres. They are not
  incremental deltas. UMI conversion is inverted after composing `T0 @ Trel`.
  Source frame 0 is the current pose, and the remaining 24 target frames are
  nominally spaced at 1/30 s for this Agilex dataset.
- Weight loading is strict. The native constructor enables its video encoder
  before loading weights. The unused expert text embedding and language head
  are removed exactly as in `scripts/train_real_converge.py`. Both saved VLM
  tied head/embedding tensors must be byte-identical before strict
  `torch.load_state_dict`; this avoids the native safetensors helper incorrectly
  treating a saved tied alias as unexpected. No module is created after loading.
- No pose or gripper output is clipped in the saved audit result. Conversion
  success alone does not establish safe robot execution or validate the
  historical-observation controller.

Example on A800 (after coordinating available GPU memory):

```bash
HY_ROOT=/mnt/gyc/benchmark2027/roboexam/XPolicyLab/policy/Hy_Embodied_05_VLA/Hy-Embodied-0.5-VLA
AUDIT_ROOT=/mnt/world_foundational_model/weixiaobao_file/bmk/all_models_audit_20261114
"$HY_ROOT/.venv/bin/python" "$AUDIT_ROOT/tools/hyvla_eval_server/audit.py" \
  --hy-root "$HY_ROOT" \
  --checkpoint /mnt/world_foundational/datasets/UniEmbodied-Bench/real/ckp/hyvla_real_20261101_resume16000/checkpoints/best_059000/model \
  --observation "$AUDIT_ROOT/observation.json" \
  --output "$AUDIT_ROOT/hyvla_result.json" --device cuda:0
```

Offline conversion regressions on Agilex:

```bash
/home/agilex/miniconda3/envs/aloha/bin/python3 -m unittest tools.hyvla_eval_server.test_contract -v
```

An optional `--serve-after --host 127.0.0.1 --port 8853` keeps the same loaded
model only after the audit succeeds. It uses the existing EEF JSON transport
for at most three future targets per reset, excludes the current source slot,
and rejects a second inference chunk. Its output is compatible with a separately
authorized three-step diagnostic client; it is not a 1500-step history controller.
The transport records normalized gripper clipping exactly like OpenWAM and does
not clip Cartesian targets. No hardware publishing happens in this service.

The A800 native HyVLA environment has no WebSocket dependency. Version 15.0.1
is installed separately under `$AUDIT_ROOT/hyvla_extra_deps`; use
`PYTHONPATH="$AUDIT_ROOT/hyvla_extra_deps:$AUDIT_ROOT"` when enabling the
optional diagnostic service. The shared native environment was not changed.

## Recorded audit on 2026-11-14

The best-59000 checkpoint passed strict loading of all 1,629 tensors and one
actual three-camera observation inference: output `[25,20]`, finite throughout,
170.46 s native CPU initialization/loading, 1.82 s inference, peak allocated GPU
memory 9.23 GB. The process exited afterwards; no robot command was sent.

The retained 24 future targets stay close to the observed starting pose:
maximum left translation/rotation change 1.059 mm / 0.174 degrees, right
1.489 mm / 0.303 degrees. This is a small startup prediction and does not
demonstrate towel-folding progress. Raw predicted gripper widths include
negative values down to -1.409 mm; outputs were preserved in the audit. The
optional three-target service records the existing transport's gripper clamp.

The tokenizer's native regex warning was checked using the exact instruction
and native `<｜hy_Assistant｜>` suffix: native and `fix_mistral_regex=True`
produced identical IDs, masks and token types at length 64. No tokenizer
semantics were changed. The captured observation's SHA256 is
`103c1ea8df7385a89d32e6a55175d29c12c56e4d72de157f65e6634321c4cdea`;
the remote `world_foundational_model` and `world_foundational` paths identify
the same physical file and match the local captured observation.

Artifacts are in
`/home/agilex/.cache/songling_eval_orchestrator/all_models_audit_20261114/`:
`hyvla_inference.json`, `hyvla_audit.log`, `hyvla_summary.json`, plus independent
geometry, strict-key, tied-weight, tokenizer and observation-provenance checks.
The audit's optional `--serve-after` entry remains limited to a first three-target
diagnostic chunk. The separate web service CLI above supports repeated chunks;
actual 1500-step hardware execution is not established by either entrypoint.
