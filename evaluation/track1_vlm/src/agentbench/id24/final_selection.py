"""Select the one result that represents each model on each ID24 case.

For every model family and each of the 120 ID24 cases the source is, in order:

1. a frozen reused robodojo17 case (DeepSeek/GPT ``id24.legacy.v1.json``,
   GLM/Qwen/MiniMax ``id24.reuse.v1.json``), user policy 2026-10-25; Claude has none;
2. otherwise the sealed ID24 attempt (status success/failure, manifest present)
   produced by one of the family's model profiles; when several exist the
   earliest finished one is used. Scores are never read for selection.

``infra_error`` and unsealed attempts never represent a case; they are listed
as audit history. A case with no source is ``missing``.

evaluation24 v3 (``eval24_v3``): a sealed attempt or reused row represents a
case only if it ran that exact case contract with the current model wording.
Older results on revised or re-membered cases are kept as ``superseded``
history and the case is run again.
"""

from __future__ import annotations

import os

import json
import re
from pathlib import Path

from ..datapaths import contract
from ..storage import file_sha, read_json
from .eval24_v3 import counts_for_case, reuse_counts_for_case
from .manifest import OOD_RELEASE, REC_RELEASE, RELEASE, load_manifest
from .reuse import PATH as REUSE_PATH

RUNS = Path(os.environ.get("E2RUA_LEGACY_RUNS") or "/nonexistent/e2rua-legacy-runs")  # paper models only
LEGACY_PATH = Path(__file__).parents[1] / "data/id24.legacy.v1.json"
FAMILIES = {
    # family: (legacy source, profiles whose ID24 attempts count)
    "deepseek-v4.1-flash-1017-high": ("legacy:deepseek", (
        "deepseek-official-flash-high", "ali-deepseek-v4.1-flash-1017-high",
        "relay-deepseek-v4.1-flash-high")),
    "gpt-6.1-sol-xhigh": ("legacy:gpt", ("codex-gpt-6.1-sol-xhigh",)),
    "glm-5.3-flash-high": ("reuse:glm", (
        "relay2-glm-5.3-flash-high-128k", "relay2-glm-5.3-flash-high-128k-256k",
        "relay2-glm-5.3-flash-high-128k-provider-validated", "relay-glm-5.3-flash-high-128k-sse")),
    "qwen3.8-27b-xhigh": ("reuse:qwen", tuple(
        f"qwen38-27b-bf16-{lane}{suffix}"
        for lane in ("xhigh-optimized-a", "xhigh-optimized-b", "four-c", "four-d")
        for suffix in ("", "-512k-output128k"))),
    "minimax-m3.1-flash-high": ("reuse:minimax", ("minimax-official-m31-flash-high-512k",)),
    # New on evaluation24 v3: no robodojo17 rows, every case runs fresh.
    "mimo-v2.6-pro-high": (None, ("relay-mimo-v2.6-pro-high",)),
    # New model, no reused cases: all 120 cases are its own ID24 attempts (64K and 128K output ceilings).
    "claude-opus-5.5-xhigh": (None, ("relay-claude-opus55-xhigh",)),
}


# Run directory prefix per scene release; a run only counts for its own release.
RUN_PREFIX = {RELEASE: "id24-", OOD_RELEASE: "ood24-", REC_RELEASE: "rec24-"}


def _attempts(runs_root, release=RELEASE):
    """Every attempt of ``release`` under runs_root, keyed by model profile name."""
    out = {}
    for run in sorted(runs_root.glob(RUN_PREFIX[release] + "*")):
        meta = run / "run.json"
        if not meta.is_file():
            continue
        config = read_json(meta)["config"]
        scenes = config.get("scenes")
        if (scenes.get("name") if isinstance(scenes, dict) else scenes) != release:
            continue
        for attempt in sorted(run.glob("episodes/*/*/attempt_*")):
            if not re.fullmatch(r"attempt_[0-9]+", attempt.name):
                continue
            row = {"run": str(run), "attempt": str(attempt), "task_name": attempt.parents[1].name,
                   "layout_id": int(attempt.parent.name), "profile": config["model"]["name"]}
            sealed = (attempt / "result.json").is_file() and (attempt / "manifest.json").is_file()
            if sealed:
                result = read_json(attempt / "result.json")
                row.update(status=result.get("status"), finished_utc=result.get("finished_utc"),
                           result_sha256=file_sha(attempt / "result.json"),
                           instruction=result.get("instruction"))
            else:
                row.update(status="unsealed", finished_utc=None)
            out.setdefault(row["profile"], []).append(row)
    return out


def _reused(source):
    if source is None:
        return {}
    kind, name = source.split(":")
    if kind == "legacy":
        rows = [r for r in read_json(LEGACY_PATH)["rows"] if r["candidate"] == name]
    else:
        rows = read_json(REUSE_PATH)["candidates"][name]["rows"]
    return {(r["task_name"], r["slot_index"]): r for r in rows}


def select(manifest=None, runs_root=RUNS, families=FAMILIES, strict_v3=True):
    """Select per release. Reused robodojo17 cases exist for ID24 only; an
    OOD24 case is represented only by a sealed OOD24 attempt.

    ``strict_v3=False`` (final board, user policy 2026-11-02) keeps results
    recorded under the pre-v3 wording or members: same task, same scorer,
    budget-limited reuse. Run planning keeps the strict default."""
    manifest = manifest or load_manifest(contract("scenes/unibench-id24-v1.json"))
    release = manifest["name"]
    attempts = _attempts(Path(runs_root), release)
    result = {}
    for family, (source, profiles) in families.items():
        reused = _reused(source) if release == RELEASE else {}
        mine = [a for p in profiles for a in attempts.get(p, [])]
        cases = []
        for case in manifest["cases"]:
            key = case["task_name"], case["layout_id"]
            history = sorted((a for a in mine if (a["task_name"], a["layout_id"]) == key),
                             key=lambda a: a["attempt"])
            sealed = [a for a in history if a["status"] in {"success", "failure"}]
            current = [a for a in sealed
                       if not strict_v3 or counts_for_case(case, {"instruction": a.get("instruction")})]
            valid = sorted(current, key=lambda a: (a["finished_utc"], a["attempt"]))
            row = {"case_id": case["case_id"], "task_name": key[0], "layout_id": key[1]}
            superseded = [a["attempt"] for a in sealed if a not in current]
            if strict_v3 and key in reused and not reuse_counts_for_case(case, reused[key]):
                superseded.append(reused[key]["attempt_path"])
                reused = {k: v for k, v in reused.items() if k != key}
            if superseded:
                row["superseded_pre_v3"] = superseded
            if key in reused:
                old = reused[key]
                row.update(source="reused_robodojo17", status=old["status"], attempt=old["attempt_path"],
                           run=old["source_run"], profile=old.get("model_profile"),
                           result_sha256=old["result_sha256"], legacy_layout_id=old["layout_id"])
                if valid:
                    row["ignored_new_attempts"] = [a["attempt"] for a in valid]
            elif valid:
                chosen = valid[0]
                row.update(source="id24", status=chosen["status"], attempt=chosen["attempt"],
                           run=chosen["run"], profile=chosen["profile"], result_sha256=chosen["result_sha256"])
                if len(valid) > 1:
                    row["duplicate_sealed_attempts"] = [a["attempt"] for a in valid[1:]]
            else:
                row.update(source="missing", status=None)
            row["other_attempts"] = [{"attempt": a["attempt"], "status": a["status"]}
                                     for a in history if a["attempt"] != row.get("attempt")]
            for other in row["other_attempts"]:
                if other["attempt"] in superseded:
                    other["superseded_pre_v3"] = True
            cases.append(row)
        counts = {}
        for row in cases:
            counts[row["source"]] = counts.get(row["source"], 0) + 1
        result[family] = {"profiles": list(profiles), "reuse_source": source if release == RELEASE else None,
                          **({} if release == RELEASE else {"release": release}), "counts": counts,
                          "complete": counts.get("missing", 0) == 0, "cases": cases}
    return result


if __name__ == "__main__":
    print(json.dumps({f: {k: v for k, v in r.items() if k != "cases"} for f, r in select().items()}, indent=2))
