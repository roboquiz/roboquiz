# Full episode ACWM horizon experiment

This package runs the original PyRUA code-cell agent through a complete native
RoboDojo episode. The terminal native evaluator is hidden from the online agent.
A smoke test or a successful prediction request is never the completion criterion.

The shared candidate harness compares `none`, `h128`, `h256`, `h384`: the same
three proposed 96-control compound plans are cropped to 0/32/64/96 prescribed
actions at 25 Hz. The world model is the fixed LingBot-VA step50000 checkpoint.
Later prediction windows use the preceding predicted RGB; every new decision
starts from current real RGB. All candidate modes use the same 0.05 rad maximum
joint increment and execute at most 32 controls, stopping at operation boundaries.
The additional `native` reference retains the original motion interface.

`preview_candidates` compiles feasible alternatives without moving. Nine neutral
image panels are returned as actual image content. `score_candidates` refuses to
move until the outgoing API audit contains those exact pixels. The VLM submits only three per-ID scores and visible evidence. The harness deterministically takes the highest score; exact ties use A, then B, then C. It never accepts a model-selected winner. A selected plan
is immutable, and execution records every control index, target and real outcome.
`continue_selected` is valid only while the actual state still matches its latest
observation. Prediction failure or an unqualified nominal-EE proxy is explicitly
recorded and uses current-real-only evidence.

`supervise` gives each episode 1800 seconds including boot and cleans only owned
descendants. `driver` executes the frozen schedule sequentially, preserves all
attempts and stops for engineering review on infrastructure/provider failures.
It never retries a strategy failure to find a success. Its owned model service
has a three-hour lifetime, with renewal between episodes. Phase limits preserve
the formal evaluation reserve.

The run directory is defined in `config.py`. It contains the frozen source
cohort, randomized schedule, per-request usage, literal image bytes and hashes,
native videos, trajectories, versioned recovery evidence and terminal results.
Credentials live only in the private runtime job directory. No checkpoint,
dataset or generated video belongs in this repository.

Fixed applied-command replays on the three development cases assess measured-joint FK frame agreement separately from command tracking during grasp, lift, push and insertion phases. They never call the VLM or enter online success-rate denominators. Source phase labels express intent; contact-force telemetry is unavailable. The source commands are resampled to 25 Hz and densified at the shared joint increment. Observed tracking violations require a real reanchor before any continuation.

Before formal calls, run `protocol --development-progress PATH` after all fifteen
development assignments and the real multiwindow qualification are complete.
It first completes these control qualifications, preserves their limitations, rechecks the remaining GPU reserve, and freezes behavior files and the source manifests. Every formal episode and API
request verifies those hashes. Formal behavior changes require a new version and
the declared paired-block recovery policy.

Run `diagnostics --episode NAME` for each h384 full episode. The prespecified first
task-interaction selection is replayed on the identical request and frozen plans,
changing only prediction pixels: proper replay, current pixels, cyclically wrong
candidate futures, and terminal-only futures. Counterfactual choices are saved
and never executed. Choice changes and whether the actual prefix reached a
different control are separate from success-rate benefit.

Run `analyze --progress PATH --output PATH` to audit literal image/choice/control
binding and produce complete-episode success rates, Wilson intervals, paired
rescued/damaged cases, exact McNemar tests and case bootstrap intervals stratified
by task. Small ID samples, a single seed and source-layout reset limit inference.
The nominal joint-FK future EE is a proxy for the model's measured-next-EE labels;
contact qualification and degradation must be reported rather than assumed.

The exact request model is `deepseek-v4.1-flash`; thinking is disabled for
all conditions after a documented development-only qualification showed that
thinking-enabled calls exhausted their output allowance without producing tools.
The transport audits the returned model ID and never substitutes another model.

The shared LingBot Python environment lost files during qualification. A private
`model_overlay_v4` pins existing dependency inodes with hard links and restores
missing files from exact-version official wheels, checking member hashes. The
base environment is not modified. This cache retains about 6.45 GB of existing
library blocks plus restored dependencies; keep it for reproduction or remove
the exact task cache later after confirming no process uses it.

Final evaluation is held by formal_hold.json until final-configuration interaction and budget validation. Historical development counts and engineering binding audits do not release this hold. Stronger-model capability diagnostics are development-only, explicitly marked, and cannot replace the primary agent or enter test. All historical budget ledgers and the original wall-clock start remain authoritative after restoring the Goal UI object.
