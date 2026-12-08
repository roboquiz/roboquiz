#!/usr/bin/env python3
"""(Maintainers) Build the path-free Track 1 data package from the original e²RUA contracts.

    python scripts/package_track1_data.py --source <e2RUA data>/contracts --output <package root>

The package holds only what cannot be derived from ``$ROBOEXAM_DATA_ROOT`` and the simulator assets:

  contracts/roboexam600.tasks.v1.json      per-task scoring and probe policy (no source paths)
  contracts/ood24.conditions.v1.json       OOD condition catalog; asset paths relative to the package root
  contracts/ood24.render-calibration.v1.json  light-scale corrections (evidence paths removed)
  ood24-assets/<sha256><suffix>            the textures, materials and distractor assets the conditions use
  MANIFEST.json                            sha256 and size of every file (scripts/data_manifest.py)

Users then run ``scripts/build_roboexam600.py``, which writes the scene manifests and asset tables for their own
roots next to these files. Nothing here contains a machine path.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

TASK_FIELDS = ("task_name", "semantic_task_name", "scoring", "process_vqa_policy")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=1, sort_keys=True) + "\n")


def tasks(source):
    rows = []
    for row in json.loads((source / "id24.tasks.v1.json").read_text())["tasks"]:
        value = {k: copy.deepcopy(row[k]) for k in TASK_FIELDS}
        # the scoring entry is the RoboExam simulator task (scripts/build_roboexam600.py writes it per case)
        for key in ("entry", "success_entry", "online_update_entry"):   # paths into the recording owners' trees
            value["scoring"].pop(key, None)
        rows.append(value)
    return {"schema": "roboquiz.track1.tasks.v1", "tasks": sorted(rows, key=lambda r: r["task_name"])}


def conditions(source, output):
    """The catalog with every bound file copied to ood24-assets/ and referenced relative to the package root."""
    catalog = json.loads((source / "ood24.conditions.v1.json").read_text())
    copied = {}

    def localize(value):
        if isinstance(value, dict):
            if isinstance(value.get("path"), str) and isinstance(value.get("sha256"), str):
                path = Path(value["path"])
                if sha256(path) != value["sha256"]:
                    raise ValueError(f"condition asset changed: {path}")
                name = f"ood24-assets/{value['sha256']}{''.join(path.suffixes)}"
                if name not in copied:
                    target = output / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if not target.is_file():
                        shutil.copyfile(path, target)
                    copied[name] = path.name
                value = dict(value, path=name, source_name=path.name)
            return {k: localize(v) for k, v in value.items()}
        if isinstance(value, list):
            return [localize(v) for v in value]
        return value

    cases = []
    for case in catalog["cases"]:
        row = dict(case)
        for key in ("stage_ops", "config_edits", "case_borne"):
            if key in row:
                row[key] = localize(row[key])
        # provenance only: keep the evidence identity, not where it lay on the recording host
        row["evidence"] = [{"name": Path(e["path"]).name, "sha256": e.get("sha256")} if isinstance(e, dict)
                           and "path" in e else e for e in row.get("evidence") or []]
        if isinstance(row.get("raw_directory"), str) and "/raw/" in row["raw_directory"]:
            row["raw_directory"] = "raw/" + row["raw_directory"].split("/raw/", 1)[1]
        cases.append(row)
    leftover = [c["case_id"] if "case_id" in c else (c["task_name"], c["slot"]) for c in cases
                if machine_paths(c)]
    value = dict(catalog, cases=cases)
    for key in [k for k, v in value.items() if isinstance(v, str) and v.startswith("/")]:
        value.pop(key)
    return value, copied, leftover


def machine_paths(value):
    """Absolute path strings in ``value`` that exist on this machine (USD prim paths such as /World/.. do not)."""
    if isinstance(value, dict):
        return [p for v in value.values() for p in machine_paths(v)]
    if isinstance(value, list):
        return [p for v in value for p in machine_paths(v)]
    if isinstance(value, str) and value.startswith("/") and len(value) > 1 and "\n" not in value:
        try:
            return [value] if Path(value).exists() else []
        except OSError:
            return []
    return []


def render_calibration(source):
    value = json.loads((source / "ood24.render-calibration.v1.json").read_text())
    for row in value["rows"]:
        evidence = row.get("evidence") or {}
        evidence.pop("capture", None)
    return value


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", type=Path, required=True, help="the original e²RUA contracts directory")
    p.add_argument("--output", type=Path, required=True, help="package root (created)")
    args = p.parse_args()
    out = args.output
    write(out / "contracts/roboexam600.tasks.v1.json", tasks(args.source))
    catalog, copied, leftover = conditions(args.source, out)
    write(out / "contracts/ood24.conditions.v1.json", catalog)
    write(out / "contracts/ood24.render-calibration.v1.json", render_calibration(args.source))
    subprocess.run([sys.executable, str(Path(__file__).with_name("data_manifest.py")), str(out)], check=True)
    left = [p for f in sorted((out / "contracts").glob("*.json")) for p in machine_paths(json.loads(f.read_text()))]
    print(json.dumps({"output": str(out), "condition_assets": len(copied),
                      "machine_paths_left": len(left),
                      "conditions_with_machine_paths": leftover[:10]}, indent=1))


if __name__ == "__main__":
    main()
