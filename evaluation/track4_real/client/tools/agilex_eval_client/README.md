# Agilex OpenWAM client

`run.py` is the real-robot rollout entry point. It performs the OpenWAM
`ping` contract check before accepting an action, and supports both server
representations:

```bash
# dry-run (the default; no robot command is published)
python tools/agilex_eval_client/run.py \
  --uri ws://127.0.0.1:18848 \
  --instruction 'place the carrot in the bowl' \
  --execution-horizon 23 \
  --action-interface auto

# only after the mode, dimensions, frames and limits have been checked
python tools/agilex_eval_client/run.py ... --action-interface eef --execute-actions
```

`auto` uses the server's `pong.representation` (`eef` for the current
OpenWAM checkpoint). EEF20 is interpreted as two `[xyz, rot6d, gripper]`
blocks, converted to Piper `piper_msgs/PosCmd` on
`/puppet/pos_cmd_left/right`; joint14 is split into seven values per arm and
published to `/master/joint_left/right`. The trace is appended to
`$ROBOT_EVAL_PACKAGE/client_trace.jsonl` for every requested action.
Each new trace row includes the action, observed state, instruction, interface,
and whether it was published. Stdout reports the execution mode, first action,
progress every ten steps, and completion at the step limit; the evaluator page
shows this output in its client log.

The deployed evaluator uses `--execute-actions --control-frequency 10`.
`--control-frequency` caps the ROS action publish rate; slow inference can make
the actual rate lower. The CLI still defaults to dry-run when called without
`--execute-actions`.

## OpenWAM training-compatible camera preprocessing

For the audited real3 checkpoint, select
`--image-preprocess openwam-lshape`. The original training LeRobot reader
LANCZOS-resizes RGB head images to 320×256 and both wrists to 160×128 before
composing a 320×384 canvas. Sending native 1280×720 JPEGs directly to the
inference compositor previously used BILINEAR resizing instead.

This explicit mode pre-sizes each slot and sends lossless RGB PNGs; the
server then pastes same-size images without further resampling. An independent
comparison using the actual training and inference functions found exact
pixel equality for all three slots and the final canvas. On captured images,
total payload was 247,508 bytes before and 185,123 bytes after; preprocessing
took about 63 ms for three views including first-use PIL overhead.

The CLI default remains `raw`, preserving camera bytes for other policies.
Do not apply this checkpoint-specific layout implicitly to Pi0.5. ROS camera
streams, web preview and recorded camera resolution are unchanged. Image
parity fixes a real preprocessing difference but does not by itself establish
that all predicted poses can be executed. Evidence is in
`~/.cache/songling_eval_orchestrator/continuous_ik_20261113/contract_audit/`.

## Local joint and EE interpolation

Servers advertising `joint14_chunk_v1` or `eef20_chunk_v1` can transfer a
complete action chunk once per observation. Use:

```text
--action-interface eef --chunk-playback interpolate --chunk-interp-factor 5 --chunk-blend-steps 20
```

EE20 uses each arm's base frame: `[xyz metres, rot6d first two matrix columns,
normalized gripper]` twice. Positions interpolate linearly. Rotations are
orthonormalized and use shortest-path quaternion SLERP, rather than linear
Euler or rot6d interpolation. See the [SciPy SLERP definition](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.transform.Slerp.html).
Both grippers use zero-order hold and change only at original action
waypoints, including the end of a chunk-boundary bridge.

With 10 Hz model waypoints, factor 5 sends subtargets at up to 50 Hz and a
20-subtarget bridge lasts 0.4 s. OpenWAM's current 32-action chunk produces
175 subtargets over 3.5 s plus inference time; Pi0.5's 50-action chunk produces
265 over 5.3 s. Episode limits count original model actions, not subtargets.
Every chunk starts from the last successfully published pair, or the first
observation for the first chunk. Late scheduling extends time and never
causes catch-up bursts. Driver-health checks remain active before each arm
publication. A partial pair or any fault ends playback immediately.

`client_trace.jsonl` records model steps and unmodified server targets;
`client_command_trace.jsonl` records interpolated subtargets separately. EE
traces use `trajectory.mode=eef_slerp`; publication is not an arrival ACK.
The EE protocol requires absolute poses, explicit units and `per_arm_base`
on both the handshake and each response. Invalid rotations, non-finite
values, epoch/sequence changes and ambiguous retries cannot authorize actions.

The compatible OpenWAM wrapper is in `tools/openwam_eval_server/`. An older
OpenWAM service without this capability can still use `--chunk-playback step`;
explicit `interpolate` fails instead of silently skipping smoothing.
Interpolation does not validate IK, reachability or collision. The previous
OpenWAM target-limit fault is not considered fixed by adding interpolation.

## Optional Piper IK diagnostic path

`--eef-command-mode joint-ik` keeps the model input/output in EEF20, solves
the complete chunk with the Piper model and explicit SDK joint bounds, then
uses joint interpolation and `/master/joint_left/right`. The default remains
`native`. Short hardware diagnostics are recorded below; full task execution
remains unvalidated. For offline/live-observation diagnostics, use `--dry-run`.

Measured joint FK must agree with measured EEF within 3 mm / 1 degree on both
arms; the checked model uses SDK 0.6.1 geometry, `dh_is_offset=1` and 91 mm
tool length. Pose approximation defaults to 5 mm / 3 degrees. An explicit
`--eef-ik-max-position-error-m 0.008` uses an 8 mm position budget for this
Client process; omitting it retains 5 mm. The rotation cap stays 3 degrees.
The startup log, bridge provenance, and solver provenance record the actual
budget, while raw model targets and achieved residuals remain in the trace.
These are diagnostic correction budgets, not training thresholds. A whole
chunk is rejected before any publication if a target fails. No joint bounds,
model normalization, home pose or gripper semantics are changed. Joint
interpolation follows a different Cartesian path from direct EE SLERP.

`client_chunk_trace.jsonl` now saves the entire raw model response and measured
state **before** planning or publication. Successful IK plans additionally save
joint targets, achieved poses, residuals and projection flags. Endpoint and
command traces distinguish `policyInterface=eef` from `commandInterface=joint`.
The model's next observation always uses measured EEF, never the predicted FK.

The 2026-11-12 22:33 failure was reproduced offline: the initial pose was near
the J3 upper bound, and the first EE target's local exact solution exceeded it.
Bounded approximations still required large wrist changes. A subsequent real
model 32-step dry-run was rejected at waypoint index 7 (6.875 mm residual) and
published zero commands. Do not label this checkpoint as hardware-ready solely
because the IK code/tests pass or because a single target has a bounded solution.

Later hardware commissioning on the same date passed one and three model
waypoints using the bridge, with 400 and 440 paired joint publications and
successful automatic joint homing. The three-waypoint run used
`--playback-time-scale 4 --chunk-interp-factor 20 --chunk-blend-steps 400`:
model dt stays 0.1 s, playback dt is 0.4 s, command rate is 50 Hz and the first
bridge lasts 8 s. Time scaling only slows playback and is saved in each
trajectory record. This is the evaluator's current commissioning configuration;
T2's 1500-model-step budget has been restored. Long chunks and task completion
remain unvalidated. The original native-EEF path remains the standalone CLI
default, so select `joint-ik` explicitly for this corrective execution path.

## Replanning after short execution prefixes

`--chunk-execution-steps 3` selects only the first three original waypoints
from each predicted chunk, then reads fresh images, measured EEF and measured
joints before requesting a new prediction. Unused future waypoints are
discarded locally; the full received response still undergoes wire validation
and remains in `client_chunk_trace.jsonl`. Only the selected prefix must pass
the complete IK preflight before any of that prefix is published. The global
`--execution-horizon` continues to count executed original waypoints, so 1500
still means at most 1500 model steps, not 1500 chunks.

Use `--chunk-initial-blend-steps 400 --chunk-blend-steps 100` to keep an 8-second
first transition while subsequent transitions take 2 seconds with the
current factor20/time-scale4 commissioning settings. Both options are optional;
omitting them preserves full-chunk execution and the previous blend behavior.
Each trace records the selected/discarded counts, actual blend and global step
offset. Prefixes retain the same server episode and increment inference IDs;
do not reset the server between prefixes. This reduces open-loop prediction
length without weakening pose residual, joint bound or driver-fault checks.

As of 2026-11-13, least squares and its local SLSQP fallback both minimize
the same pose-and-joint objective:
`||position_error / .001||² + ||rotation_vector_error / .01||² + 10² ||q-seed||²`.
The former pose-only fallback could undo regularization and choose a large
wrist branch change. It has been removed. At weight 10, a joint displacement
norm of 0.1 rad costs as much as 1 mm position error or 0.01 rad rotation error.
This is a soft IK tradeoff, not a hardware speed limit or a continuity proof.

When the weighted fit misses a cap, SLSQP enforces both pose residuals while
retaining that objective. It uses only the preceding seed and weighted LS
solution, original joint bounds and slightly inset constraints. Every returned
candidate is independently checked against the original 5 mm / 3 degree caps.
The fallback has a shared 0.5-second budget and at most 100 iterations per
start. Results record the objective components, regularization, solver time,
method, start, iterations and timeout status. Pose cost remains active even
when the seed is already within the caps, avoiding a nearest-feasible deadzone.

This follows the local-search and displacement-cost approach described by
[MoveIt's pick_ik documentation](https://moveit.picknik.ai/main/doc/how_to_guides/pick_ik/pick_ik_tutorial.html).
The numeric weight is selected from this robot's recorded regressions; it is
not a vendor setting. The documented caps and independent FK checks remain
authoritative rather than an optimizer's success flag. Historical model
targets at approximately 9.9 mm / 15.5 mm residual still fail local acceptance;
this repair does not establish their global infeasibility or make the full
OpenWAM rollout valid.

Latest commissioning result (23:28): the 12-step request executed 6 model
steps / 580 paired samples and made 3 fresh predictions, then rejected the
next prefix's first target at 15.531 mm residual. A failed client retains a
software hold at the measured stop position; it does not automatically home.
Neither this test nor a full 1500-step evaluation passed. The web configuration
keeps the short-prefix mode and restores the 1500 total-step budget; physical
bounds, original normalization and the training-mean home remain unchanged.

## Collected-trajectory diagnostic replay

`replay.py` compares a collected trajectory's original joints, recorded EEF
through the current IK bridge, and FK-derived EEF through the same bridge.
It never calls a policy server. A trajectory JSON contains `rows` with
`frame`, `timeSec`, `joint14` (radians and gripper metres), and left/right
`PoseXyzXyzw` (metres and quaternion xyzw).

```bash
python tools/agilex_eval_client/replay.py \
  --trajectory-file /absolute/path/to/trajectory.json \
  --start-frame 0 --end-frame 20 --source recorded-eef \
  --time-scale 8 --control-frequency 50 --initial-transition-seconds 2 \
  --output-dir /absolute/path/to/diagnostic --dry-run
```

`--source` accepts `recorded-joint`, `recorded-eef`, or `fk-eef`. The frame
range is inclusive. Dry-run reads current ROS feedback and saves the complete
plan without constructing an action publisher. Execution requires
`--execute-actions`. Use the evaluator's managed client lifecycle for real
replay so its home-hold publisher is released before this publisher starts;
do not start a standalone execution alongside an active hold or policy client.

All selected targets are planned before publication. Source timestamps are
scaled, joints interpolate, and grippers change only at original endpoints.
Late publication extends playback without catch-up bursts. The tool does not
enable/reset motors or home; the evaluator owns pre-home, stop, recording,
and post-home. Existing physical bounds, driver checks and EEF pose caps remain.

`replay_plan.json` preserves the source file SHA-256, provenance, source rows,
IK diagnostics and full command plan. `client_trace.jsonl` and
`client_command_trace.jsonl` record endpoints and subcommands.
`replay_result.json` saves completion counts and measured endpoint errors
after a 0.5-second passive settle. Every artifact identifies
`policyInferenceUsed=false`; publication counts alone do not prove arrival or
task success. Keep these diagnostic packages separate from model task scores.

The audited T2_ID2 episode49 prefix 0–20 contains 21 source frames and about
4.51 degrees of joint travel. It passes all three offline planning routes.
Do not extend this candidate blindly: recorded EEF later differs from
FK(recorded joints) by up to 7.57 degrees, and the current pose-first IK selects
large wrist changes at frames 24/25 despite passing endpoint pose caps.
This exposes both source EEF consistency and IK continuity issues; it is not
evidence that changing mixed-embodiment normalization alone would fix control.

On 2026-11-13 all three routes completed frames 0–20 on the real robot,
360 paired commands per route in about 7.45 seconds. Maximum measured terminal
joint errors were 0.053 / 0.073 / 0.072 degrees respectively. All three ended
without driver faults and successfully homed after recording closed. This
validates only this short segment, not the later inconsistent frames or the
full towel task. Evidence is in
`~/.cache/songling_eval_orchestrator/training_replay_20261113/summary.json`.

## Right-arm EE tracking diagnostic

`ee_tracking_test.py` generates a deterministic reference without calling a
policy server. Default execution is a passive dry-run: subscribe to native
EE/joint/driver-health feedback, solve the whole path, and save its 50 Hz
command plan without constructing an action publisher.

```bash
/home/agilex/miniconda3/envs/aloha/bin/python3 \
  tools/agilex_eval_client/ee_tracking_test.py \
  --output-dir /absolute/path/to/new-diagnostic-directory --dry-run
```

The default test preserves the initial orientation, moves the right EE center
140 mm along its base X and 40 mm along base Z over six seconds, then performs
XYZ +/-20 mm stop-to-stop excursions at requested peak speeds 20/50/100 mm/s.
Each endpoint has a 0.6-second settle. It returns to its measured starting
configuration. At 10 Hz reference sampling and factor-5 joint interpolation,
the currently prepared trajectory has 758 reference points / 3790 commands,
75.8 seconds nominal duration, and approximately 20/45/80 mm/s sampled peaks.
Requested peak speeds are not claimed as achieved physical speeds. A fully
reachable IK path does not validate scene clearance or real tracking.

Physical execution requires `--execute-actions --plan-file <saved-plan>` and
the evaluator's managed Client lifecycle. The runtime verifies its PID,
session/package identity, released holder, and disabled pre/post automatic
home. Configure the diagnostic Client with `policyInferenceUsed=false` and
exclude it from benchmark scoring; keep the original model configuration to
restore afterwards. Do not start an independent CLI beside the web holder.
No production configuration is modified by dry-run. Only the right joint
topic is published; the right gripper target stays fixed and left/base topics
are untouched. Fresh starting feedback must match the saved plan. The tool
never resets/enables/disables motors or performs a separate home operation.

The evaluator's direct stop or a `STOP` file in the output directory ends
publication; faults, stale feedback, or lost evaluator ownership also end it.
The evaluator resumes stationary holding after Client exit. Delays extend
playback without catch-up bursts. Interrupted tests do not return to the old
starting pose automatically.

Artifacts: `ee_tracking_plan.json`, independent `feedback.jsonl`, per-command
`commands.jsonl`, `execution_result.json`, and `ee_tracking_metrics.json`.
Metrics compare the original generated reference, IK target FK, and published
command FK separately against measured native EE at the same timestamps;
they preserve position/rotation means, percentiles, maxima, coverage, and
2/5/10 mm threshold counts per segment. A lag sweep is diagnostic only.
Missing feedback is NA. Dry-run records no measured motion scores. Native EE
is encoder/firmware feedback, not external TCP metrology; asynchronous native
orientation fields can produce isolated feedback spikes.
