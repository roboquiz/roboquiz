# Forecast-call decision replay

`python -m pyrualean_full.decision_replay` is the entry point. Catalogue commands use only the Python standard library. Simulation, native ACWM and independent scoring use the source-bound pilot adapters and the existing remote environments. Source task, simulator and PyRUA-Lean versions come from each episode's receipt; they are independent of this package's Git revision.

## Frozen population and exact intervention

The first release contains **3,496 candidate questions**: ID 722, OOD 2,219, REC 555. A question is an episode identity plus a forecast ID. Three candidates lack an exact snapshot and remain in the catalogue. The coverage index also retains 77 other calls, for 3,573 total.

The input `inventory_v5` is immutable. Its 3,471 decision groups include 22 apparent joint groups. Exact tool-call and filename binding revealed 13 consumer aliases caused by identical image SHA values. The release preserves the original group IDs and correction evidence, and binds the actual requests: **3,484 consumption groups, 9 joint groups, 21 joint calls**. An equal image is not an interchangeable occurrence.

Each case stores the source receipt/version, task/stratum, snapshot/clock, real t0 reference and cameras, A0 controls/times, consumer request/history, exact JSON positions and panel SHA, scoring status, and stage qualifications. Sources remain read-only references; no source video library is copied. `index.json` loads one case on demand. `release.json` locks the catalogue, builder code and input freeze. `publication.json` binds full validation and per-case source gaps. Publication is distinct from physical or condition-execution admission.

Replacement uses **tool_call_id + labelled filename + ordered position + SHA**. Shared descriptions are retained; Blank appends a note explicitly limited to the target forecast. All non-target fields and images, including same-SHA history and other forecasts in the same request, are checked for exact equality. Effects mean changing this forecast with other predictions held fixed. Report related cases by episode cluster and retain decision group IDs.

## Commands

Run on a Linux GPU workstation from this repository. Use an unused output or repeat identity; outputs are never overwritten.

```sh
PY=python3
PILOT=./runs/evaluation
BASE=./runs/evaluation
RELEASE=$BASE/case_sets/c_v7_20261111_v1
RUN=$BASE/runs/MY_NEW_RUN
CASE=native_ds_v14_5b07_089_set_button_colors_ID4_C_01_fbe8125__f001

# Already published for the first release; use a NEW release path to rebuild.
$PY -m pyrualean_full.decision_replay build-cases --inventory "$PILOT/inventory_v5" --out "$NEW_RELEASE"
$PY -m pyrualean_full.decision_replay validate-cases --release "$NEW_RELEASE" --out "$NEW_VALIDATION"
$PY -m pyrualean_full.decision_replay publish-cases --release "$NEW_RELEASE" --validation "$NEW_VALIDATION"

# Recheck accepted real A0 trajectories and independently score them.
$PY -m pyrualean_full.decision_replay prepare-case --release "$RELEASE" --case-id "$CASE" \
  --run-root "$RUN" --reuse-pilot "$PILOT"
PREP=$RUN/cases/$CASE/prepare/0001/prepared.json

# Reuse a real response and execution, checking bindings and recomputing native scores.
$PY -m pyrualean_full.decision_replay run-case --release "$RELEASE" --case-id "$CASE" \
  --run-root "$RUN" --condition blank --preparation "$PREP" \
  --reuse-pilot "$PILOT" --reuse-condition blank_official_repeat1

# A NEW official VLM response and an actual, isolated single-A800 execution.
$PY -m pyrualean_full.decision_replay run-case --release "$RELEASE" --case-id "$CASE" \
  --run-root "$RUN" --condition blank --repeat 2 --preparation "$PREP" --send --execute
$PY -m pyrualean_full.decision_replay run-case --collect "$RUN/cases/$CASE/blank/0002"

$PY -m pyrualean_full.decision_replay summarize --run-root "$RUN" --out "$RUN/summary.json"
```

`prepare-case --reexecute` submits a fresh source short-window and two A0 branches with no model calls. Collect its prepare-stage path with `run-case --collect`. It verifies anchor fields/clocks, rendering invariance, source short-window agreement, repeated trajectories, complete real frames and independent native outcomes, then freezes the A0 label and GT before allowing requests. The first physical profile is the exact accepted button anchor. Other cases, including REC and missing inputs, emit diagnostic gaps rather than borrowing that anchor's qualification.

`run-case` without `--send` prepares the request. `--send` alone produces a proposal, not a scored execution. `--send --execute` submits an actual action branch. With reused evidence, `--reexecute` uses the selected existing response in a new simulator, without an extra API call. `--collect` is resumable and checks real platform terminal status; poll it until terminal or an explicit failure. No command starts a full campaign.

Fresh `lingbot_va` / `motus` conditions additionally take `--generation-config` pointing to a frozen native config. The command materializes only real t0, measured initial state and frozen A0, submits native prediction, then `--collect` renders exact common timestamps/cameras and advances the originally requested send/execute stages. Native model/environment/weight checks, own-prediction feedback and complete output evidence are inherited from the accepted adapter. It never reads future GT as model input, interpolates missing times, invents wrist views, or includes padded output beyond the frozen visible horizon. Ctrl-World and Pelican remain explicitly unsupported for condition execution; Pelican needs a separate common head-camera protocol.

New requests bind the official DeepSeek `deepseek-flash` route with one independent API slot. Credentials are read from the previously authorized protected file outside all artifacts. Legacy gateway results remain a separate cohort: deployment equivalence is unverified. The small acceptance cap is 8 new API requests per run. Do not use this as a full-matrix launch configuration.

AIHC tasks use one A800 each; queued and running owned tasks together are capped at four. All source mounts are read-only; only the selected new run root is writable. Every job uses a 40-minute timeout and existing device/lease/descendant cleanup checks. This new run's engineering allowance is 1.5 A800-hours; the old pilot resource closeout is referenced and its usage is not reset. These are engineering guards, not a new user cost authorization or method parameter. A missing owner release blocks further allowance conservatively and requires platform-terminal reconciliation.

## Evidence, qualification and recovery

Results live under `runs/<run_id>/cases/<case_id>/<condition>/<repeat>/`. Context binds the case release, package file hashes, Git commit, condition and repeat. Request, response, generated prediction, real actions, anchor recovery, physical evidence, independent score and video references are separate artifacts. A0 feasibility is frozen before new VLM outputs. Summaries separate ID, OOD and REC, pair only matching case/repeat/route/model/protocol, and report retention/harm on feasible A0 and correction on infeasible A0. Missing denominators are null. Repeats do not increase unique-case N. No formal confidence interval or method ranking is claimed by this engineering pilot.

`audit-isolation` checks all 47 frozen apparent joint members against actual source data, including wrong-position rejection and unchanged same-SHA non-target images. Its tiny marker is a test fixture, never a model prediction or a network request. Unit tests cover the aliasing regression and fail-closed paths:

```sh
python3 -m unittest discover -s pyrualean_full/decision_replay/tests -v
ruff check pyrualean_full/decision_replay/*.py pyrualean_full/decision_replay/tests/*.py
```

`legacy/ORIGIN.json` records pilot source hashes. Physics, action semantics and native rule logic are retained. Changed compatibility code parameterizes independent output/material-cache locations, uses the colocated platform scanner, and lets scoring read an explicitly recovered evidence file. One archived A0 gzip lacks its termination/trailer: repair is allowed only if all expected newline-terminated native rows exist. It recompresses the identical decompressed bytes into a new file, retains the original SHA and repair proof, then requires consecutive native clocks, all expected physics frames and exact independent rule/label agreement. Missing rows require new execution; they are never synthesized.

On failures, retain context, inputs, logs, platform state and `failure_*.json`; distinguish request/proposal, real execution, policy failure and engineering gaps. Fix dependencies or initialization only in independent versioned assets, verify actual postconditions, then continue from compatible completed stages under a new repeat/job identity. Do not overwrite old results, silently retry HTTP, change seed, alter physics/reward/local criteria, or use terminal outcomes to select cases. Source integrity failures are per-case execution blockers, not deletions. General Python history objects, observe/reforecast continuation, contact/fluid/dynamic/REC recovery and full-episode continuation still need their own qualification.

Code snapshots are stored outside the checkout in pyrualean_decision_replay/code_releases/<tree_sha>/. Historical committed code can be recovered byte-for-byte from Git when a compatible orchestration repair changes the checkout; the old evidence and code identity remain intact. The first catalogue was reproduced byte-for-byte by committed, frozen code (reproduction.json).

The attach-diagnostics command takes --release and --pilot-index and appends source-bound prior physical observations for all 11 retained pilot calls, including unqualified failed A0 and trajectory divergence. It does not transfer execution admission. physical_diagnostics_v1.json preserves historical findings and current corrected consumer groups. The summary distinguishes syntactic proposal changes from actual execution, reports failure records separately, and averages repeated outcomes within each case before averaging across questions.
