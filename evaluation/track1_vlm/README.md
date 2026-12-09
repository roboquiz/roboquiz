# Track 1: VLM robot-use agents (the e²RUA benchmark)

Track 1 measures vision-language models (VLMs) that control the dual-arm robot themselves. Each case is reset
once. In ID, V, S and B the model answers initial questions and controls the robot through a fixed harness.
In REC the model takes over after a recorded failure and is scored on recovery alone. Track 1 runs on the same
600 cases and the same `simulator/` as the other tracks: 24 tasks × ID / V-OOD / S-OOD / B-OOD / REC ×
5 cases.

| Part | Where |
|---|---|
| episode engine: simulator session, harness H0, model clients, in-episode probes, graders, recording | `src/agentbench/` |
| benchmark runner, results store, post-episode probes, scorer and leaderboard | `src/e2rua/bench/` |
| model configs (one file per model) | `configs/models/` |
| frozen harness, probe and suite definitions | `configs/harness/`, `configs/process/`, `configs/suite/roboquiz600.json` |
| details | [docs/BENCHMARK.md](docs/BENCHMARK.md) (protocol, scoring), [docs/MODELS.md](docs/MODELS.md) (model interface), [docs/DATA.md](docs/DATA.md) (data and integrity), [docs/ENGINE.md](docs/ENGINE.md) |

## Relation to the e²RUA paper

The probes, the harness H0, the graders and the scoring are the same as in the e²RUA benchmark. Two things differ:

- **Scenes.** The paper evaluated 391 frozen cases, each on its own pinned simulator tree. Track 1 instead uses
  RoboQuiz's 600 shared evaluation cases on the repository's `simulator/`, with RoboQuiz's revised instructions.
  The post-episode probe bank was rebuilt on these scenes.
- **Scope.** The e²RUA agentic evaluator, which refines the harness, is not part of RoboQuiz. Track 1 always runs
  the frozen harness H0.

Because the scenes differ, Track 1 scores are not directly comparable with the paper's tables.

## Setup

1. **Simulator.** Install the RoboQuiz simulator environment ([`simulator/README.md`](../../simulator/README.md))
   with Isaac Lab and cuRobo available to the simulator interpreter. The conveyor task also requires the
   `isaacsim.asset.gen.conveyor` extension, which Track 1 enables before loading the scene.
   Set `ROBOQUIZ_ASSETS_DIR` and install the Track 1 package into that environment:

   ```bash
   cd evaluation/track1_vlm
   /path/to/sim/env/bin/python -m pip install -e '.[sim]'
   ```

   The runner, probes and scorer need only `numpy` and `Pillow`, so they can also run from a light client
   environment (`pip install -e .`).

2. **Machine file.** Copy `configs/machine.example.json` to `configs/machine.json` (ignored by git). Set at
   least `sim_python` (the simulator environment's interpreter), `hf_home`, `cache_root` and `tmp_root`.
   `roboquiz_data_root`, `data_root` and `simulator_root` are only needed when the defaults below do not apply.

3. **Data.** Download the simulator assets, the 600 shared scenes and the Track 1 package (from the repository
   root; no videos or raw HDF5 recordings are needed):

   ```bash
   python3 scripts/download_data.py --source auto --components assets eval_scenes track1
   ```

   ```text
   $ROBOQUIZ_DATA_ROOT/
   ├── Assets/                  simulator assets (ROBOQUIZ_ASSETS_DIR)
   ├── eval_scenes/             the 600 cases' episode files (all tracks)
   ├── data/eval/EVALUATION_INDEX.json   the 600-case index
   └── track1/                  the Track 1 package (default Track 1 data root)
       ├── MANIFEST.json        sha256 and size of every package file
       ├── contracts/           task scoring, OOD condition catalog, render and case calibration
       ├── ood24-assets/        the V-OOD condition files that are not in Assets/
       ├── recordings/ episodes/ source_mapping/ recovery/   frame-0 and REC replay slices, episode facts
       └── vqa/bank/            the shared VQA bank (480 ID/V/S/B scenes)
   ```

   The package holds no machine paths. Bind it to your roots once; this writes the 600 scene manifests and asset
   tables into `track1/contracts/` and registers them in `MANIFEST.json`:

   ```bash
   cd evaluation/track1_vlm
   python scripts/build_roboquiz600.py
   e2rua doctor --files
   ```

   `$E2RUA_DATA` (or `data_root` in the machine file) points Track 1 at a package elsewhere. See
   [docs/DATA.md](docs/DATA.md).

## Adding a model

Write `configs/models/<slug>.json`. For an OpenAI-compatible endpoint, start from
`configs/models/example-openai-api.json`:

```json
{
 "schema": "e2rua.model.v1",
 "slug": "my-vlm",
 "display": "My VLM",
 "profile": {"name": "my-vlm", "provider": "openai-compatible", "base_url": "https://api.example.com/v1",
             "model": "my-vlm-name", "key_env": "MY_VLM_API_KEY", "max_output_tokens": 32768,
             "reasoning_effort": null, "temperature": null, "extra_body": null},
 "secrets_env": "secrets/my-vlm.env",
 "max_lanes": 4
}
```

Put the key in `secrets/my-vlm.env` (`MY_VLM_API_KEY=...`, mode 600, ignored by git). Without `secrets_env`, the
key comes from `~/.config/e2rua/providers.env` or the environment. See [docs/MODELS.md](docs/MODELS.md) for self-hosted endpoints and Python adapters. Check the model before a run:

```bash
e2rua models check --model my-vlm     # one text request, one image request, one forced tool call
```

The harness needs image input and tool calls. For the full benchmark, use an OpenAI-compatible endpoint
or the Codex app server. The checkpoint probes also need `ffmpeg` on the runner's PATH.

## Running the 600 cases

```bash
scripts/run_track1.sh my-vlm 0,1,2,3 2      # MODEL GPUS [LANES_PER_GPU]
```

The script runs the four steps below and can be resumed: finished cases are kept, and a rerun continues with the
missing ones. The steps can also be run one at a time:

```bash
e2rua bench run    --model my-vlm --gpus 0,1,2,3 --lanes-per-gpu 2 --wait   # 600 episodes with in-episode probes
e2rua bench probes --model my-vlm                                           # post-episode probe bank
e2rua bench score  --model my-vlm --version my-vlm                          # this model's score
e2rua bench board                                                           # leaderboard of all models
```

`e2rua bench plan --model my-vlm` shows what a run would do. `--only TASK[/SLOT]` and `--limit N` restrict a run.
To smoke-test the setup without a model or an API key, use `configs/models/scripted-smoke.json`, which starts each
episode and holds still.

The leaderboard is written to `results/boards/roboquiz600/board.md` and `board.json`; episodes and probe answers
are kept under `results/models/<slug>/`.

## Scoring

Per case, progress *P* is 100 on the simulator task's success. Otherwise it is the credit of the stages
reached. Probe accuracy *Q* combines perception (A), task understanding (B) and planning / state tracking (C).
Each task weighs equally within a condition.

```text
S_c     = 0.7 P_c + 0.3 Q_c                               c in {ID, V, S, B}; REC reports P only
Overall = 0.7/5 (sum_c P_c + P_REC) + 0.3/4 sum_c Q_c
```

The one-command run checks coverage once at the end. A failed task still counts as an evaluated episode.
If episodes or required probe scores are missing, the command reports the gaps and exits with a nonzero
status. The partial results remain available. Fix the reported issue and rerun the same command to resume.
For a subset, use the individual commands above and check the coverage table on the board.

[docs/BENCHMARK.md](docs/BENCHMARK.md) has the protocol and the probe definitions.

## Tests

```bash
python -m pytest tests -q      # no simulator, data or API needed; data-dependent tests skip themselves
```
