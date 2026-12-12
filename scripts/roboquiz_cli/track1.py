"""Track 1 · Embodied Agency: build manifests, run the VLM, and score its episodes."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

from .common import ROOT, absolute, add_action, add_track, gpu_list, location, positive, python_bin, pythonpath, slug

T1 = ROOT / "evaluation/track1_vlm"
SPLITS = ("id", "ood", "rec")    # build_roboquiz600.py writes scenes/unibench-<split>24-v1.json and <split>24 tables


def register(tracks):
    actions = add_track(tracks, "t1", "Embodied Agency", run)
    p = add_action(actions, "eval", "Evaluate a pretrained VLM. T1 has no training stage.")
    p.add_argument("--model", type=slug, required=True, help="Slug under evaluation/track1_vlm/configs/models/.")
    p.add_argument("--gpus", type=gpu_list, default="0")
    p.add_argument("--lanes-per-gpu", type=positive, default=2)
    p.add_argument("--machine", help="Track 1 machine JSON with the Isaac Sim interpreter and cache paths.")
    p.add_argument("--python", help="Track 1 client Python (defaults to $E2RUA_PYTHON or the current Python).")
    p.add_argument("--assets-dir")
    p.add_argument("--work-dir", help="Override the Track 1 results directory.")
    p.add_argument("--reuse-manifests", action="store_true",
                   help="Never build case manifests; require the ones already in the track1 data (the default "
                        "whenever they are all present).")


def run(a, flow):
    machine = absolute(a.machine) if a.machine else T1 / Path(os.environ.get("E2RUA_MACHINE", "configs/machine.json")).expanduser()
    machine_config = json.loads(machine.read_text()) if machine.is_file() else {}
    data = flow.data
    if not (a.data_root or os.environ.get("ROBOQUIZ_DATA_ROOT")) and machine_config.get("roboquiz_data_root"):
        data = T1 / Path(machine_config["roboquiz_data_root"]).expanduser()
    assets = location(a.assets_dir, "ROBOQUIZ_ASSETS_DIR", data / "Assets")
    package = os.environ.get("E2RUA_DATA") or machine_config.get("data_root")
    contracts = (T1 / Path(package).expanduser() if package else data / "track1") / "contracts"
    py = python_bin(a.python or os.environ.get("E2RUA_PYTHON") or sys.executable)
    env = {"ROBOQUIZ_DATA_ROOT": str(data), "ROBOQUIZ_ASSETS_DIR": str(assets),
           "E2RUA_MACHINE": str(machine), "E2RUA_DATA": str(contracts.parent), "E2RUA_PYTHON": py,
           "PYTHONPATH": pythonpath(T1 / "src")}
    flow.require(machine, "Copy evaluation/track1_vlm/configs/machine.example.json and set sim_python and cache paths.")
    flow.require(T1 / f"configs/models/{a.model}.json", "Add a model config as described in the Track 1 guide.")
    flow.require(assets, "Download the assets component or pass --assets-dir.", directory=True)
    flow.require(contracts, "Download the track1 component.", directory=True)
    if a.work_dir:
        env["E2RUA_RESULTS"] = str(absolute(a.work_dir))
    built = [contracts / "scenes" / f"unibench-{split}24-v1.json" for split in SPLITS]
    built += [contracts / f"{split}24.asset-geometry.v1.json" for split in SPLITS]
    present = [path.is_file() for path in built]
    if a.reuse_manifests or all(present):
        for path in built:
            flow.require(path, "Download the track1 component again, or drop --reuse-manifests to build it.")
    elif any(present):
        # The builder never overwrites; a partial set means an interrupted build or mixed releases.
        missing = ", ".join(str(path) for path, ok in zip(built, present) if not ok)
        raise ValueError(f"Incomplete Track 1 case manifests (missing {missing}). Remove {contracts / 'scenes'} and "
                         f"the *.asset-geometry.v1.json tables to rebuild them, or download the track1 component again.")
    else:
        flow.run("T1 · Build case manifests", py, "scripts/build_roboquiz600.py", cwd=T1, env=env)
    flow.run("T1 · Roll out, probe, and score", "bash", "scripts/run_track1.sh", a.model, a.gpus,
             a.lanes_per_gpu, cwd=T1, env=env)
