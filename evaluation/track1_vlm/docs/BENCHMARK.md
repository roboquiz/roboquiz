# The benchmark (Track 1)

## Suite

`configs/suite/roboquiz600.json` lists the 600 cases every model runs: RoboQuiz's shared evaluation cases, 24
tasks × 5 per condition. Each case is one recording of the shared bundle. The simulator (`simulator/`) places
its `layout.json`, and the engine restores the recording's measured frame 0 (object poses, robot joints) within
the same reset, so the model's first observation is the recorded start. The scene manifests
(`contracts/scenes/*.json`, built by `scripts/build_roboquiz600.py`, see [DATA.md](DATA.md)) bind every input
file by sha256 and are checked before a case starts. A case whose files differ does not run.

| Condition | Cases | Slots | What changes |
|---|---:|---|---|
| ID | 120 | ID1–ID5 | reference layouts and instructions |
| V | 120 | V1–V5 | camera pose, illumination or scene appearance (texture, clutter) |
| S | 120 | S1–S5 | paraphrased goals and constraints |
| B | 120 | B1–B5 | rule/order, scene composition or physics (mass, friction) |
| REC | 120 | REC1–REC5 | control after a replayed recorded failure |

The model-facing instruction is the bundle's evaluation instruction, unchanged. Cases that cannot run are
listed in the suite's `exclusions` with a reason. They are not scored and do not count as missing. Today these
are `hold_water_mug` B4 and B5 (upstream episode files that do not match their manifests; see
[ANSWER_REVIEW.md](ANSWER_REVIEW.md)).

**Budgets** (all models): 200 model requests, 4 h wall time (waiting for API quota excluded), and the task's native
control-step limit at 25 Hz. A planner budget of 64 calls per episode is shared with reachability queries.

## Protocol

1. **Reset once.** The simulator initializes the case from its recording. The model-facing instruction and the measured initial
   state are recorded before any question is asked.
2. **Initial-state probes** (ID, V, S, B) are asked in a separate conversation (no tools) on the reset scene. They cover basic
   perception (A), task understanding (B) and planning (C1).
3. **Closed-loop execution** with the frozen harness *H0* (`configs/harness/goal-motion-v1.json`). Physical
   commands are `reach` (planned motion to a pose), `fine` (bounded local motion), `gripper` and `hold`. Geometry
   helpers project, back-project and triangulate from pixels the model selects. The model chooses every object,
   arm, target pose and the action order.
4. **Process probes** (ID): at predefined checkpoints the controller's own context is branched with tools
   disabled, and the model is asked which stages are done (C2) and which action is admissible next (C3). The
   answers go only to the scorer.
5. **REC**: the recorded failure is replayed (the model observes but cannot act), then the model takes over with
   the same instruction and tools. REC has no initial VQA. A replay counts only if the takeover state matches
   the recording within the replay tolerances.

The probe sets that do not depend on the model's own trajectory are asked after the episodes, from frozen
inputs, so that every model answers identical questions (`e2rua bench probes`):

- **VQA v3 bank**: 3D center/yaw/size (A5), 2D pointing (A6) and grasp/release regions (C4), scored with binary
  grasp-usable thresholds (2 cm center, 8 px points, 10° yaw, max(1 cm, 10%) size, inside the region);
- **C2/C3**: for the inherited tasks, branched from the retained controller context at the predefined
  checkpoints; for the tasks with e²RUA milestones, at the subtask-completion checkpoint of the model's own episode.

## Scoring

Per case: progress *P* = 100 on native success, otherwise the credit of the reached stages (the simulator
task's stage scores, `reward_manager.get_score`; predefined milestones for the new tasks, capped at 90). Per task: the mean over its
cases. Per condition: the mean over tasks (each task weighs equally).

Probe accuracy per task: A = mean(A1, A5, A6), B, C = mean(C1, C4, C2, C3), VQA = (A + B + C) / 3. C2/C3 count
in ID only.

```
S_c      = 0.7 P_c + 0.3 Q_c            for c in {ID, V, S, B};   REC reports P only
Overall  = 0.7/5 (sum_c P_c + P_REC) + 0.3/4 sum_c Q_c                         (e²RUA paper, Eq. 1)
```

## Commands and outputs

```bash
e2rua bench plan   --model SLUG [--settings ID,V,S,B,REC]
e2rua bench run    --model SLUG --gpus 0,1 [--lanes-per-gpu 2] [--max-lanes N] [--settings ...]
                   [--only TASK[/SLOT] ...] [--limit N]
e2rua bench lanes  status|stop --model SLUG
e2rua bench store  sync|status [--model SLUG]
e2rua bench probes --model SLUG [--steps vqa3,process,process14] [--workers 4]
e2rua bench score  --model SLUG [--model SLUG2 ...] [--version NAME]
e2rua bench board  [--model SLUG ...] [--version roboquiz600]       leaderboard of every model with results
```

Results store (`results/` by default; `results_root` in the machine file or `$E2RUA_RESULTS`):

```text
results/
├── index.jsonl, coverage.{md,json}          one row per model x case: the selected episode and why
├── models/<slug>/runs/<slug>-<phase>-LNN/   episodes (engine output: result.json, events, frames, video, ...)
├── models/<slug>/cases/<setting>/<task>/<slot>/{attempt -> episode, selection.json}
├── models/<slug>/queue/, lanes/             lane queue and logs
├── vqa/e2rua-vqa-v3/{answers,scores}/       VQA v3 answers (first answer only) and grades
├── process/{checkpoint-v1,id24}/            C2/C3 questions, answers and scores
└── boards/<version>/{board.md,board.json,episodes.jsonl}
```

Every attempt records the sha256 of the scene manifests it ran on. After the scenes change, older attempts are
ignored instead of being mixed with new ones.

An episode ends as `success`, `failure` (native failure, step limit, budget, model stop) or `infra_error`
(endpoint, simulator or evidence failure). Infrastructure errors are retried (`--max-infra-retries`), held for
review afterwards, and never scored. When an episode ends with `model_unavailable`, all lanes of that model pause
for five minutes.
