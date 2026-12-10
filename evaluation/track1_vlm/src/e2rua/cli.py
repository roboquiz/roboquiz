"""RoboQuiz Track 1 (e²RUA benchmark): VLM robot-use agents in the shared 600-case RoboQuiz scenes.

  e2rua models [list]                  the model catalog (configs/models) and whether each key is available
  e2rua models check --model SLUG      a few tiny live requests: text, one image, one forced tool call
  e2rua doctor [--files]               machine file, simulator paths, data package, GPUs
  e2rua bench ...                      the benchmark (run, probes, score, board; see `e2rua bench -h`)
  e2rua engine ...                     the low-level episode engine (`agentbench run|report|id24`)
"""

from __future__ import annotations

import argparse
from collections import Counter
import os
import shutil
import subprocess
import sys
from pathlib import Path


def _models(argv) -> int:
    p = argparse.ArgumentParser(prog="e2rua models")
    p.add_argument("action", nargs="?", choices=["list", "check"], default="list")
    p.add_argument("--model", action="append")
    args = p.parse_args(argv)
    from .bench import catalog

    if args.action == "list":
        for m in catalog.load_all():
            problems = catalog.check_secrets(m)
            pr = m["profile"]
            print(f"{m['slug']:28s} {m['display']:30s} {pr.get('provider'):18s} {str(pr.get('model') or ''):30s} "
                  f"{'ok' if not problems else 'NOT READY: ' + '; '.join(problems)}")
        return 0
    if not args.model:
        p.error("check needs --model")
    from agentbench.config import api_key_for, model_profile_from_value
    from agentbench.doctor import check_model

    status = 0
    for slug in args.model:
        model = catalog.load(slug)
        profile = model_profile_from_value(catalog.engine_profile(model))
        report = check_model(profile, api_key_for(profile, env=catalog.secret_env(model)))
        for row in report["checks"]:
            print(f"{slug}: {row['check']:<18s} {'ok' if row['ok'] else 'FAILED'}"
                  + (f"  ({row.get('error') or row.get('detail') or ''})" if not row["ok"] else ""))
        print(f"{slug}: {'ready' if report['ok'] else 'NOT READY'}; accepted max output tokens "
              f"{report.get('accepted_max_output_tokens')}")
        status |= 0 if report["ok"] else 1
    return status


def _doctor(argv) -> int:
    p = argparse.ArgumentParser(prog="e2rua doctor")
    p.add_argument("--files", action="store_true",
                   help="also check each scene’s VQA references and the three generated asset tables")
    args = p.parse_args(argv)
    from agentbench import datapaths

    from .bench import paths, suite

    rows = []

    def row(name, ok, detail=""):
        rows.append(ok)
        print(f"{'ok  ' if ok else 'FAIL'} {name:26s} {detail}")

    machine = paths.machine()
    row("machine file", bool(machine), str(paths.machine_path()))
    simulator = datapaths.simulator_root()
    row("simulator", (simulator / "task/RoboDojo/tasks").is_dir(), str(simulator))
    shared = datapaths.roboquiz_data_root()
    row("ROBOQUIZ_DATA_ROOT", shared is not None and shared.is_dir(), str(shared))
    assets = datapaths.assets_root()
    row("ROBOQUIZ_ASSETS_DIR", assets is not None and assets.is_dir(), str(assets))
    python = Path(machine.get("sim_python") or "/nonexistent")
    row("sim_python", python.is_file(), str(python))
    root = datapaths.data_root()
    row("data package", (root / "contracts").is_dir(), str(root))
    try:
        value = suite.load(verify=True)
        row("suite + scene manifests", True, f"{value['total']} cases, scene files present")
    except Exception as error:
        row("suite + scene manifests", False, f"{type(error).__name__}: {error}")
    from .bench.vqa3 import SETTINGS, bank_dir
    bank = bank_dir()
    try:
        from .bench import suite as suite_mod
        wanted = [c for c in suite_mod.load()["cases"] if c["setting"] in SETTINGS]
        files = ("questions.json", "private/references.json") if args.files else ("questions.json",)
        have = Counter(c["setting"] for c in wanted
                       if all((bank / c["setting"] / c["task"] / c["slot"] / file).is_file() for file in files))
        total = Counter(c["setting"] for c in wanted)
        detail = ", ".join(f"{s} {have[s]}/{total[s]}" for s in SETTINGS)
        row("VQA v3 bank", have == total, f"{bank} ({detail})")
    except Exception as error:      # reported, never fatal for the other checks
        row("VQA v3 bank", False, f"{type(error).__name__}: {error}")
    row("results root", True, str(paths.STORE))
    if args.files:
        tables = [root / "contracts" / f"{group}.asset-geometry.v1.json" for group in ("id24", "ood24", "rec24")]
        missing = [table.name for table in tables if not table.is_file()]
        row("asset geometry", not missing, ", ".join(missing) if missing else "3 tables present")
    if shutil.which("nvidia-smi"):
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
        for line in out.splitlines():
            index, free, total = [x.strip() for x in line.split(",")]
            row(f"GPU {index}", int(free) >= 8192, f"{free}/{total} MiB free (a lane needs ~8 GB)")
    else:
        row("GPUs", False, "nvidia-smi not found")
    return 0 if all(rows) else 1


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    command, rest = argv[0], argv[1:]
    if command == "models":
        return _models(rest)
    if command == "doctor":
        return _doctor(rest)
    if command == "bench":
        from .bench.cli import main as bench_main
        return bench_main(rest)
    if command == "engine":
        from agentbench.cli import main as engine_main
        return engine_main(rest)
    print(f"unknown command {command!r}\n{__doc__}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
