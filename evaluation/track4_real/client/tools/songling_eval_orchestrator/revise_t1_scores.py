"""Apply the operator's T1 scoring revision to archived packages, with backups."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

EXCLUDED = "完成观察阶段且未提前按键"
REVISION = "t1_button_subgoals_20261116"


def revised_score(original):
    score = copy.deepcopy(original)
    if score.get("taskId") != "T1":
        return None
    objective = score["objective"]
    goals = objective["subgoals"]
    removed = [goal for goal in goals if goal.get("label") == EXCLUDED]
    if not removed:
        return None
    remaining = [goal for goal in goals if goal.get("label") != EXCLUDED]
    if len(removed) != 1 or len(remaining) != 4:
        raise ValueError("unexpected historical T1 subgoal schema; manual review required")
    if any(type(goal.get("completed")) is not bool for goal in remaining):
        raise ValueError("historical subgoal completion must be boolean")
    for index, goal in enumerate(remaining, 1):
        goal["index"] = index
    objective.update(subgoals=remaining, completedSubgoals=sum(g["completed"] for g in remaining),
                     totalSubgoals=len(remaining), subgoalRuleRevision=REVISION)
    objective["subgoalProgress"] = round(objective["completedSubgoals"] / len(remaining), 6)
    objective["excludedSubgoals"] = list(dict.fromkeys(objective.get("excludedSubgoals", []) + [EXCLUDED]))
    return score


def encode(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode()


def write_atomic(path, data):
    tmp = path.with_name(path.name + f".revision-{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def revise_package(package, apply=False):
    paths = {name: package / name for name in ("score.json", "manifest.json", "package_index.json")}
    if not paths["score.json"].exists():
        return None
    originals = {name: path.read_bytes() for name, path in paths.items()}
    old_score = json.loads(originals["score.json"])
    new_score = revised_score(old_score)
    if new_score is None:
        return None
    manifest = json.loads(originals["manifest.json"])
    index = json.loads(originals["package_index.json"])
    if manifest.get("status") != "finalized" or manifest.get("task", {}).get("id") != "T1":
        raise ValueError(f"{package.name}: only finalized T1 packages may be revised")
    if not (manifest["sessionId"] == old_score["sessionId"] == index["sessionId"]):
        raise ValueError("package identity mismatch")
    indexed = {entry["path"]: entry for entry in index["files"]}
    for name in ("score.json", "manifest.json"):
        if indexed[name]["sha256"] != hashlib.sha256(originals[name]).hexdigest():
            raise ValueError(f"{package.name}: existing {name} integrity check failed")
    report = {"package": package.name, "sessionId": manifest["sessionId"],
              "before": old_score["objective"]["subgoalProgress"],
              "after": new_score["objective"]["subgoalProgress"], "applied": False}
    if not apply:
        return report
    revision_dir = package / "scoring_revisions" / REVISION
    if revision_dir.exists():
        raise ValueError(f"revision backup already exists: {revision_dir}")
    revision_dir.mkdir(parents=True)
    for name, data in originals.items():
        (revision_dir / (name + ".before")).write_bytes(data)
    now = datetime.now().astimezone().isoformat(timespec="milliseconds")
    revision = {**report, "applied": True, "revisedAt": now, "ruleRevision": REVISION,
                "reason": "operator requested removal of the observation-stage subgoal",
                "excludedSubgoals": [EXCLUDED],
                "backupDirectory": str(revision_dir.relative_to(package)),
                "taskSuccessUnchanged": True, "humanEvaluationUnchanged": True,
                "originalSha256": {name: hashlib.sha256(data).hexdigest() for name, data in originals.items()}}
    (revision_dir / "revision.json").write_bytes(encode(revision))
    manifest["score"]["subgoalProgress"] = new_score["objective"]["subgoalProgress"]
    manifest["scoringRevision"] = revision
    manifest["updatedAt"] = now
    sources = sorted(path for path in package.rglob("*") if path.is_file() and path.name != "package_index.json")
    manifest["packageIndex"]["fileCount"] = len(sources)
    changed = {"score.json": encode(new_score), "manifest.json": encode(manifest)}
    try:
        for name, data in changed.items():
            if paths[name].read_bytes() != originals[name]:
                raise ValueError("package changed concurrently")
            write_atomic(paths[name], data)
        files = []
        for path in sources:
            relative = str(path.relative_to(package))
            st = path.stat()
            if relative in indexed and relative not in changed:
                entry = indexed[relative]
                if entry["sizeBytes"] != st.st_size:
                    raise ValueError(f"unexpected concurrent file change: {relative}")
                files.append(entry)
            else:
                files.append({"path": relative, "sizeBytes": st.st_size,
                              "modifiedAt": datetime.fromtimestamp(st.st_mtime).astimezone().isoformat(timespec="milliseconds"),
                              "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        index.update(files=files, generatedAt=now, scoringRuleRevision=REVISION)
        write_atomic(paths["package_index.json"], encode(index))
        for entry in files:
            if entry["path"] in changed or entry["path"].startswith("scoring_revisions/"):
                assert hashlib.sha256((package / entry["path"]).read_bytes()).hexdigest() == entry["sha256"]
        assert new_score["objective"]["taskSuccess"] == old_score["objective"]["taskSuccess"]
        assert new_score["humanEvaluation"] == old_score["humanEvaluation"]
        assert new_score.get("automaticMetrics") == old_score.get("automaticMetrics")
    except Exception:
        for name, data in originals.items():
            write_atomic(paths[name], data)
        raise
    return revision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    packages = [f.parent for f in sorted(args.root.glob("*/manifest.json"))
                if json.loads(f.read_text()).get("task", {}).get("id") == "T1"]
    # Validate every affected package before modifying the first one.
    plan = [r for p in packages if (r := revise_package(p)) is not None]
    results = [r for p in packages if (r := revise_package(p, True)) is not None] if args.apply else plan
    args.report.write_bytes(encode({"apply": args.apply, "count": len(results), "ruleRevision": REVISION, "packages": results}))
    print(json.dumps({"apply": args.apply, "count": len(results), "report": str(args.report)}))


if __name__ == "__main__":
    main()
