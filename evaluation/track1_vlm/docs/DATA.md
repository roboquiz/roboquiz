# Track 1 data

Download the evaluation data from the repository root.

```bash
python3 scripts/download_data.py --source auto --components assets eval_scenes track1
export ROBOQUIZ_DATA_ROOT="$PWD/data/roboquiz"
export ROBOQUIZ_ASSETS_DIR="$ROBOQUIZ_DATA_ROOT/Assets"
cd evaluation/track1_vlm
python scripts/build_roboquiz600.py
```

The download contains the shared robot and object assets in `Assets/`, the 600 evaluation layouts in
`eval_scenes/`, the scene index in `data/eval/EVALUATION_INDEX.json`, and the following Track 1 inputs.

| Directory inside `track1/` | Contents |
|---|---|
| `contracts/` | Task scoring rules, OOD conditions and the case calibration used for initial VQA |
| `ood24-assets/` | Nine additional visual OOD condition files |
| `recordings/` | The starting frame of each recording and the replay inputs up to REC takeover |
| `episodes/` | Additional episode information used to reconstruct the starting scene |
| `source_mapping/` | Scene instructions and recorded failure information for REC |
| `recovery/` | REC takeover boundaries |
| `vqa/bank/` | Shared questions, camera views and reference answers for ID, V, S and B |

The builder uses the scene index to match each layout to the simulator task and recording. It writes the scene
manifests and geometry tables under `track1/contracts/`. Run it again after updating the scenes or simulator.

By default Track 1 uses `$ROBOQUIZ_DATA_ROOT/track1`. To select a different Track 1 data directory, set
`E2RUA_DATA` or `data_root` in `configs/machine.json`. Keep `eval_scenes/` and `track1/` as directories
inside the downloaded data root. See [VQA coverage and eligibility](ANSWER_REVIEW.md) for the question bank and
[the setup guide](../README.md) for model configuration and evaluation.
