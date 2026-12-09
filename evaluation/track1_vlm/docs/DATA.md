# Data

The code repository holds no scene data, assets, probe bank or scorer tables. Track 1 reads three things:

| Data | Used for | Configured by |
|---|---|---|
| the RoboQuiz simulator (`simulator/` in this repository) and its USD assets (`Assets/`) | the 24 tasks, their reset and their scores; robot and object assets; most V-OOD condition files | `ROBOQUIZ_ASSETS_DIR`; `sim_python` in `configs/machine.json`; `$ROBOQUIZ_SIMULATOR_ROOT` or `simulator_root` only for a simulator outside this checkout |
| the shared RoboQuiz evaluation scenes | the 600 cases: `eval_scenes/` (each episode's layout, configs and initial state) and the bundle index `data/eval/EVALUATION_INDEX.json` | `$ROBOQUIZ_DATA_ROOT` (or `roboquiz_data_root` in the machine file) |
| the Track 1 package (`track1/` on the Hub) | what `eval_scenes/` does not carry (below), task scoring, the OOD condition catalog, case calibration, the VQA bank | `$ROBOQUIZ_DATA_ROOT/track1` by default; `$E2RUA_DATA` or `data_root` for another place |

All three come from one download (no videos and no raw HDF5 recordings are needed):

```bash
python3 scripts/download_data.py --source auto --components assets eval_scenes track1   # from the repository root
```

Model checks, `e2rua bench plan`, scoring of existing results and the test suite need no data.

## The Track 1 data root

The data root is, in this order: `$E2RUA_DATA`, `data_root` in the machine file (`$E2RUA_MACHINE` or
`configs/machine.json`), `$ROBOQUIZ_DATA_ROOT/track1`, or `data/` inside the checkout (ignored by git).

```text
<data_root>/
├── MANIFEST.json      relative path -> sha256 and size of every file
├── contracts/
│   ├── roboquiz600.tasks.v1.json             per-task scoring and process-probe policy
│   ├── ood24.conditions.v1.json              V/S/B condition of every OOD case (files: Assets/ or ood24-assets/)
│   ├── ood24.render-calibration.v1.json      light-scale corrections of the V-OOD conditions
│   ├── id24.case-calibration.v1.json         per-case semantic traits/observability the oracle cannot measure (ID)
│   ├── ood24.case-calibration.wave1.json     the same for V/S/B
│   ├── scenes/unibench-{id,ood,rec}24-v1.json        built on your machine (below)
│   └── {id24,ood24,rec24}.asset-geometry.v1.json     built on your machine (below)
├── ood24-assets/      the 9 V-OOD condition files that are not in the public Assets/ (named by sha256)
├── recordings/        frame 0 of every recording dataset a case binds; for REC also the replay inputs up to the takeover
├── episodes/          the few episode facts eval_scenes/ lacks (per recording directory)
├── source_mapping/    each member's instruction and, for REC, its recorded failure metadata
├── recovery/          RoboQuiz's adopted REC recovery bounds (reduced copy; upstream sha256 kept)
└── vqa/bank/          478 ID/V/S/B case records with questions, camera views and references where applicable
```

The package contains no machine paths. The scene manifests bind each case to files on your machine (its episode
under `$ROBOQUIZ_DATA_ROOT/eval_scenes`, the package files, the simulator assets), so you build them once after
installing the data:

```bash
python scripts/build_roboquiz600.py
```

The builder reads `EVALUATION_INDEX.json` and freezes each member from its episode directory, the package's recording
slices and source mapping (V-OOD condition files are checked by sha256 under `Assets/`). Each case also pins the
simulator task module it runs on (`simulator/task/RoboDojo/tasks/<task>.py`, or `--simulator-root`). The builder
writes the three scene manifests and asset tables and registers them in `MANIFEST.json`. Its output depends only on
the input bytes; case digests replace your roots by tokens (`${ROBOQUIZ_DATA_ROOT}`, `${ROBOQUIZ_ASSETS_DIR}`, ...),
so two machines with the same data and simulator get the same cases, digests and instructions, and the shipped case
calibration and probe bank apply to both. The data root itself may be a symlink, but keep `eval_scenes/` and
`track1/` as directories inside it (as `download_data.py` writes them): a link from inside the root to another place
puts that place's path into the cases, and the shipped calibration then no longer matches them. After you update the
RoboQuiz data or `simulator/`, run the builder again: a case whose inputs or task module changed does not start until
it is rebuilt.

## Integrity checks

`MANIFEST.json` is the only place digests are kept. The engine checks its tables against it. Each case in
`contracts/scenes/*.json` binds every file it depends on by sha256: the layout, scene manifest, runtime config,
frame-0 slices of the recording, instruction source, OOD assets and, for REC, the recorded failure. Before any model
call the engine checks the selected case's files and the simulator sources it runs on (the task module and
config, the scene, layout, reward and seed managers). A case whose bytes differ does not start, so every model sees
the same 600 scenes. Each result records the simulator digests it ran on.

```bash
e2rua doctor            # machine file, simulator, data roots, scene manifests, probe bank, GPUs
e2rua doctor --files    # also: every file listed in MANIFEST.json present with the recorded size
```

To change a package, edit its files and rewrite the manifest; no code change is needed:

```bash
python scripts/data_manifest.py /path/to/data_root           # (re)write MANIFEST.json
python scripts/data_manifest.py /path/to/data_root --check   # verify every listed file (size and sha256)
```

Maintainers build the package from the original e²RUA contracts and the raw recordings (none of this is needed to
run the benchmark):

| Script | Writes |
|---|---|
| `scripts/package_track1_data.py --assets-listing <Hub Assets/ list>` | `contracts/` without source paths; V-OOD files referenced in `Assets/` by content, the rest copied to `ood24-assets/` |
| `scripts/extract_track1_inputs.py` | `recordings/`, `episodes/`, `source_mapping/`, `recovery/` from `raw/` and the bundle |
| `scripts/build_case_calibration.py --reviews docs/case_calibration_reviews.json` | the case-calibration tables from zero-model captures (`agentbench id24 qualification-batch`), carried rows of unchanged scenes and visual reviews; `--check` recompiles every capture with the automatic oracle |
| `e2rua bench vqa3 build --from-qualification <captures> --output <dir>` | `vqa/bank/` from the same captures; each capture's initial items are recompiled with the calibration tables |
| `scripts/export_track1_package.py <root>/track1 <out>/track1 --bank <dir>/bank` | the uploaded `track1/`: without the builder's machine-specific outputs, refused if any file names a host path |

The answers of the bank and every change against the paper release are listed in
[ANSWER_REVIEW.md](ANSWER_REVIEW.md).
