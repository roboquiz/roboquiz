# Native online agent with an optional forecast tool

This is a new batch, separate from historical forced-three-candidate Lingbot and
optional-three-candidate Ctrl-World runs. Those code versions and results remain
unchanged. The first model service is Ctrl-World POSTTRAIN_050000 only.

The deployed official base is `20dbb21e823030077ff4ddd4463cb91e36277515`.
The Mac development base is official `a8ed9fab9084c971d684136faf6d21e1afabd5b0`;
the native arms, motion, robot, feedback loop, knowledge prompt and deployment
configuration hashes match. Their play.py difference is the later CLI parser
refactor; the `play_episode` implementation is the same. Deployment uses its own
isolated clone and branch. No official source files are edited.

`ForecastToolkit` subclasses the original `ArmToolkit`. Ordinary calls delegate
directly to its Python and finish methods, including state, feedback, sandbox,
motion settling, gripper stopping and home. An identical B/C observer records
client commands and true RGB/EE history without advancing physics. Native native
task predicates remain authoritative. Normal failures are never outcome-retried.

## Agent and prediction contract

Both groups use `deepseek-v4.1-flash`, high reasoning, 8192 output tokens,
100 Python calls, 20 whole-episode text reminders, 5400 policy seconds,
on-demand images, pure feedback, no-VLA primitives, full native history, native
retry settings and no added 60-model-call ceiling. The wire adapter restores only
provider-returned reasoning for the exact assistant tool-call IDs, necessary for
DeepSeek tool replay. It does not compact history or change actions. Returned
model identifiers are recorded per request rather than inferred from the alias.

B exposes only the original tools. C adds `predict_video(action_plan, horizon_s,
reason)` and `extend_prediction(prediction_id)` plus their usage note. Horizon
may be omitted: default 5.12 seconds, at most one extension toward 7.68 seconds
total. These are engineering defaults awaiting development acceptance, not an
optimized horizon comparison. Calling either tool is optional. No forecast is injected at
fixed nodes and no candidate generation or score-only router is used.

```json
{
  "action_plan": [{"method":"move_to", "kwargs":{
    "xyz":[0.2,-0.15,0.95], "arm":"right", "pitch":90, "gripper":1
  }}],
  "horizon_s": 2.56,
  "reason": "Check whether the proposed contact is likely to lift the object."
}
```

Plans use native `move_to` / `set_gripper` arguments, including native
OPEN=-1/KEEP=0/CLOSE=1. Prediction never executes a plan. Execute or modify it
using ordinary Python afterward. Unknown keys, future-feedback conditions,
home and arbitrary programs are rejected by prediction only.

The initial compiler covers the first move's native planned body, before its
joint-error settling test, or the first two gripper commands before its first
opening-delta test. It does not assume future convergence, grip success or the
start state/time of later operations. The full submitted plan is retained and
the uncovered suffix is explicitly reported. This may produce a much shorter
usable forecast than a requested long horizon; it is a declared capability
limitation, not evidence that a whole program was predicted.

Defaults: initial requested horizon 5.12 s, maximum cumulative horizon 7.68 s,
one extension per prediction, 16 total prediction/extension calls, 64 model windows per
episode. Limits are explicit/configurable in `PredictionLimits`. Exceeding one
returns an error, not a silent cap. Actual coverage is quantized to 25 Hz and
limited by the deterministic prefix and remaining native action allowance.
Fixed 32-step denoisers receive an explicit hypothetical stationary tail when
needed; tail pixels are not presented as covered prediction or executed actions.

Each source instruction has a stable ID and a retained original call; optional
intent labels remain uninterpreted planner text. Coverage reports dense control
ranges and complete/partial/uncovered deterministic portions. A native call with
unknown feedback duration is never declared completely covered. No semantic
classifier asserts that an object has been grasped or lifted.

Extension binds the same initial snapshot and full plan hash. Compatible prior
32-step inputs/outputs are reused byte-for-byte and only subsequent windows are
inferred from their generated RGB/EE proxy. For a partial initial window, its
hypothetical tail may differ from the newly requested actions: the first changed
window and all successors are recomputed, with that range/cost explicitly
recorded. No GT is injected at the extension point. Complete videos and new
segment videos remain paired; returned panels show the added range with its
preceding synthetic boundary. Real execution, a new query/plan or changed state
retires the old ID. Native feedback boundaries can make extension unavailable;
there is no artificial continuation solely to fill 7.68 seconds.

The client/server protocol is `pyrualean.acwm.v1`: physical absolute link6 EE20,
column-major rot6D, gripper01, 25 Hz; 32 commands/window. Ctrl-World receives seven
real historical frames at stride 5 and returns 32 dense futures. Each new call
reanchors to true current RGB/EE history; later windows use generated RGB and
planned EE proxies, explicitly identified. The first deployment pins checkpoint,
source hashes, normalization and the 25-step sampler via existing verified
adapter capabilities. A different model is a new batch, never silently pooled.

The tool returns three timestamped PNG panels with literal image bytes through
the original runtime's multimodal user-message path. Anchor and future frames
are separately labeled REAL/SYNTHETIC. Native outputs, inputs, videos, plan hashes,
image hashes and execution associations are retained. `GatewayTransport` archives
the actual wire payload with content-addressed image references and its byte
digest, never credentials. A mere MP4 pathname is not visual delivery evidence.

## Evaluation and recovery

Six fixed ID pairs are recorded before new-batch model outputs in
`fixed_cases_v1.json`: cover_blocks_ID5, place_between_references_ID4,
clear_keyboard_then_close_laptop_ID3, stack_bowls_ID1,
match_and_pick_from_conveyor_ID1, hang_mugs_ID4. Development uses separate
cover_blocks_ID1 and clear_keyboard_then_close_laptop_ID1, with source-bound
initialization qualification before policy requests. Historical case outcomes or
trajectories are not provided to the new agent. Alternating B/C order is fixed.

The same single allocated A800, CUDA physics, native camera/renderer/actuator,
source inputs, seed and budgets are used by B/C. Both have the same idle model
residency; B makes zero forecast requests. The input adapters and validated
A800 CUDA/DLAA infrastructure are pinned from the prior source worktree, with
all differences from a public stock dataset deployment recorded separately.
The conveyor source retains its existing functional-development qualification
limitation; no new independent-holdout or official leaderboard claim is made.

Historical costs and resource floors persist. Hard boundaries remain 100 total
GPU hours, 30 development GPU hours and 2026-11-07 17:29:12 Asia/Shanghai.
The original start is 2026-11-02 17:29:12; no clock reset. Existing token/request
ledgers are updated, including separate historical local-model use without
double-counting its embedded prior. Unverified gateway charges are missing, not
zero. No GPT control or enlarged cohort is authorized in this batch.

Engineering recovery reserves at most 2 GPU hours within development limits and
three diagnosed repair cycles, each at most 90 minutes. Preserve original
requests, logs, inputs, costs and failed identities. Fix dependencies, startup,
transport, serialization or semantic bugs; verify actual postconditions and
resume unfinished fixed work under new version/identity when necessary. Do not
rerun normal policy failures, change seeds/tasks/prompts based on results, relax
success predicates or retry a deterministic failure blindly. Before expensive
work, reserve enough remaining GPU/wall time for its closure. Release only this
task's exact tagged processes and lease.

Freeze only after complete development interaction evidence, not just offline
tests. If the model does not call prediction, keep that observation and audit
discoverability/schema without inserting automatic forecasts. Final completion
requires all valid fixed pairs, actual wire-image audits, costs/videos, and a
bounded conclusion on decision influence, outcomes and bottlenecks. Fixed-state
image-removal replays can establish local decision effects only; without a
verified restored state and executed branch, no better physical counterfactual
outcome is known.

Development v1 used commit `255d5c9db2532cb13eb50d7943282d244be8ea76` before
the horizon/extension amendment. Its two complete native outcomes are retained
separately (cover ID1 success, laptop ID1 failure; zero forecasts). Both had a
post-episode version-recording cwd error after valid result/video finalization;
the raw parent nonzero exits remain, with separate derived adjudication. The
repair anchors git lookup to the source checkout; policy behavior is unaffected.
The amended interface receives its own development identity and formal freeze;
the old episodes are not pooled into the six formal pairs or outcome-retried.

The first amended-interface run ended at 208 controls due an upstream HTTP400
claiming a 4096 output limit, despite earlier successful8192 requests. Two
byte-identical replays both succeeded. Preserve that interrupted identity and
costs; it is not a normal policy failure. The gateway adapter now maps only this
diagnosed error to a retryable status at most twice consecutively, preserving
actual HTTP400, body, original8192/high configuration and all reservations.
The recovery identity completed with native success at320 controls and no
unrecovered provider error; all sampled GT phases and native predicates agree.

Global API inflight slots use shared POSIX locks, capped at8, independent of
native decisions. Short2/4/8 probes all passed; long-context rate/latency remains
an observed operating limit. The user authorized seven AIHC single-A800 jobs
plus bmk, at most8 GPUs, without changing the100 total/30 development GPU-hour
or wall boundaries. A fixed12-unit schedule is claimed atomically; each worker
holds one resident Ctrl-World and runs at most two units, one simulator at a time.
Only diagnosed engineering failures can obtain a new attempt identity; ordinary
policy outcomes stay final. Resource records publish atomically and preserve
historical identities. Pod/process/lease/device proof adapters are the existing
verified single-A800 infrastructure, without any old candidate policy code.

Outer worker/service bounds include startup, two5400-second native policies and
cleanup. They do not replace per-episode Python/time budgets. The public native
Cell's static max_episode_steps metadata can differ from the source-bound live
step_limit; actual client counters, verified native limits and tool-card budget
take precedence. Video frames include initial/terminal frames and are not
identical to the count of real control actions.

Development voluntary forecast use remained zero. A separate read-only archival
tool/real-model image-transport check accepted literal forecast pixels (27
controls,1.08s supported before feedback); it is not agent adoption, an executed
counterfactual or scientific benefit evidence. Its archival laptopID3 source
overlaps a formal identity; no rollout/action decision or tuning on its outcome
occurred. The six fixed identities predate this check. Do not claim independent
holdout status or that requested5.12/7.68 seconds necessarily fit a native prefix.
