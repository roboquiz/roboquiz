# Data

The code repository holds no scene data, assets, probe bank or scorer tables. Track 1 reads three things:

| Data | Used for | Configured by |
|---|---|---|
| the RoboExam simulator (`simulator/` in this repository) and its USD assets | the 24 tasks, their reset and their scores; robot and object assets | `ROBOEXAM_ASSETS_DIR`; `sim_python` in `configs/machine.json`; `$ROBOEXAM_SIMULATOR_ROOT` or `simulator_root` only for a simulator outside this checkout |
| the shared RoboExam evaluation data | the 600 cases (bundle index, instructions, the recordings with their layouts, configs and frame-0 states) | `$ROBOEXAM_DATA_ROOT` (or `roboexam_data_root` in the machine file) |
| the Track 1 package | task scoring, the V-OOD condition catalog and its assets, render calibration, the post-episode probe bank | `$ROBOEXAM_DATA_ROOT/track1` by default; `$E2RUA_DATA` or `data_root` for another place |

Model checks, `e2rua bench plan`, scoring of existing results and the test suite need no data.

## The Track 1 data root

The data root is, in this order: `$E2RUA_DATA`, `data_root` in the machine file (`$E2RUA_MACHINE` or
`configs/machine.json`), `$ROBOEXAM_DATA_ROOT/track1`, or `data/` inside the checkout (ignored by git).

```text
<data_root>/
├── MANIFEST.json      relative path -> sha256 and size of every file
├── contracts/
│   ├── roboexam600.tasks.v1.json             per-task scoring and process-probe policy
│   ├── ood24.conditions.v1.json              V/S/B condition of every OOD case; asset paths relative to the root
│   ├── ood24.render-calibration.v1.json      light-scale corrections of the V-OOD conditions
│   ├── scenes/{id24,ood24,rec24}.json        built on your machine (below)
│   └── {id24,ood24,rec24}.asset-geometry.v1.json   built on your machine (below)
├── ood24-assets/      textures, materials and distractors the V-OOD conditions use (named by sha256)
└── vqa/bank/          the post-episode probe bank (questions, three camera views per case, references)
```

The package contains no machine paths. The scene manifests bind each case to absolute files on your machine
(the recording directory under `$ROBOEXAM_DATA_ROOT`, the simulator assets), so you build them once after
installing the data:

```bash
python scripts/build_roboexam600.py --contracts "$ROBOEXAM_DATA_ROOT/track1/contracts"
```

The builder reads `EVALUATION_INDEX.json` of the 600-case bundle and freezes each member from its recording
directory. Recorded absolute paths are rebased onto your roots through their `raw/` or `Assets/` part. The builder
writes the three scene manifests and asset tables and registers them in `MANIFEST.json`. Its output depends only
on the input bytes, so two machines with the same data get the same cases, input digests and instructions.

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

Maintainers build the package itself from the original e²RUA contracts with `scripts/package_track1_data.py`.
That script removes source paths, copies condition assets under their sha256, and writes `MANIFEST.json`.
