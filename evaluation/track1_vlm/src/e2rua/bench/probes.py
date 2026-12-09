"""Post-episode capability probes of one model (paper Sec. 3.2), run after ``e2rua bench run``.

Initial-state probes are asked inside every episode (perception, task understanding, planning: A/B/C1). Three
probe sets are asked afterwards, from frozen inputs, so that every model answers identical questions:

1. ``vqa3``      initial VQA v3 on the shared bank (3D geometry A5, 2D pointing A6, grasp/place region C4);
2. ``process``   C2 (completed stages) / C3 (next action) of the 10 tasks with e²RUA milestones, asked at the
                 subtask-completion checkpoint of the model's own episode (``process_ck``);
3. ``process14`` C2 / C3 of the 14 inherited RoboDojo tasks, branched from the model's retained controller
                 context at the predefined checkpoints (``agentbench id24 process-vqa run``).

Every step asks each question once (the first answer counts), keeps transport failures apart and resumes where it
stopped; after a provider outage it waits and continues. Scores land in the results store, where
``e2rua bench score`` reads them.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from . import catalog, process_ck, store, vqa3
from .paths import REPO, STORE

STEPS = ("vqa3", "process", "process14")
OUTAGE_WAIT = 300


def _until_done(ask, label, max_rounds=50, log=print):
    for n in range(1, max_rounds + 1):
        out = ask()
        log(f"[{label}] round {n}: {json.dumps(out, default=str)}")
        if not out.get("asked"):
            return out
        if out.get("outage"):
            log(f"[{label}] provider outage: waiting {OUTAGE_WAIT}s")
            time.sleep(OUTAGE_WAIT)
    return out


def process14_runs(slug) -> list[Path]:
    """Every run directory that holds one of the model's selected ID episodes."""
    runs = []
    for row in store.load_index():
        if row["model"] == slug and row["setting"] == "ID" and row.get("attempt"):
            run = Path(row["attempt"].split("/episodes/")[0])
            if run not in runs:
                runs.append(run)
    return runs


def process14(slug, log=print) -> dict:
    out_root = STORE / "process" / "id24" / slug
    out_root.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"))
    # Match the episode runner's provider selection. The child reads the file only if it needs to ask.
    model = catalog.load(slug)
    if model.get("secrets_env"):
        env["E2RUA_PROVIDERS_ENV"] = str(model["secrets_env"])
    done = []
    for run in process14_runs(slug):
        log(f"[process14] {run.name}")
        code = subprocess.call([sys.executable, "-B", "-m", "agentbench", "id24", "process-vqa", "run",
                                "--run", str(run), "--output", str(out_root / run.name)], cwd=REPO, env=env)
        done.append(dict(run=str(run), returncode=code))
    return dict(model=slug, runs=done)


def run(slug, steps=STEPS, workers=4, log=print) -> dict:
    store.sync(slugs=[slug])
    report = {}
    if "vqa3" in steps:
        report["vqa3"] = _until_done(lambda: vqa3.ask(slug, workers=workers), "vqa3", log=log)
        report["vqa3_score"] = vqa3.score(slug)
    if "process" in steps:
        report["process_build"] = process_ck.build([slug])
        report["process"] = _until_done(lambda: process_ck.ask(slug, workers=workers), "process", log=log)
        report["process_score"] = process_ck.score(slug)[1]
    if "process14" in steps:
        report["process14"] = process14(slug, log=log)
    return report
