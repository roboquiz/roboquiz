"""Per-episode records for the board (internal): verify every selected episode and grade its in-episode probes.

``board.py`` turns these records into the e²RUA board (the paper's scoring, the only one). This module

* ID, V, B and S cases run by the episode engine: ``agentbench.id24.leaderboard.build`` re-verifies each sealed
  attempt with the code that recorded it and grades the initial VQA with lenient-matching.v3 (no model calls);
  reused robodojo17 ID cases use their frozen official-cohort grades; process C2/C3 (ID only) use the sealed
  process scores of the ID final leaderboard.
* Paper models only (``paper_inputs`` in the machine file): ID records verified for the original board and the S24
  campaign's verified S records are read from their frozen inputs; a fresh install has neither and needs neither.
* REC: subtask after takeover (replay fidelity and takeover checked), as on the board.
* Per task: Subtask, Success, A, B, C1 (VQA = mean of A, B, C1); per setting: mean over tasks;
  setting score = 0.7 Subtask + 0.3 VQA (REC: Subtask); overall = 0.7 mean Subtask (5 settings) + 0.3 mean VQA
  (ID, V, S, B), shown only when all five settings are present.

Only the selection differs: it is the results store's (one selected attempt per model and suite case), so every model
- old or new - is scored on the same 391 cases. ``as_of`` drops attempts finished after a time (equivalence checks
against an earlier board).
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from statistics import mean

from . import catalog, store, suite as suite_mod
from agentbench.datapaths import require

from .paths import REPO, SCENES, STORE, paper_input, read_json, write_json

SETTINGS = suite_mod.SETTINGS
# Sealed ID process (C2/C3) scores. New models: STORE/process/id24/<model>/<run> (written by `e2rua bench probes`).
# Paper models: the sealed scores of the original leaderboard (paper_inputs).
PROCESS_ROOT = paper_input("process_root")
EXTRA_PROCESS_INDEXES = tuple(paper_input("extra_process_indexes", []) or [])
S24_RECORDS = paper_input("s24_records")
ID_RECORDS = paper_input("id_records")
POLICY_ZERO_SLOTS = {"insert_key/100000/KEY_LIFTED"}   # user decision 2026-10-23 (ID board)
OOD_FAMILY = {"V": "visual", "S": "semantic", "B": "behavior"}


def mean_or_none(values):
    values = [v for v in values if v is not None]
    return mean(values) if values else None


# -- aggregation (verbatim from build_unibench_final.py) ---------------------------------------------------------
def task_rows(report):
    out = {}
    for task in report["tasks"]:
        m = task["metrics"]
        dims = [m.get(k) for k in ("A", "B", "C1")]
        vqa = mean(dims) if all(v is not None for v in dims) else None
        out[task["task_name"]] = {
            "Subtask": m.get("Execution"), "Success": m.get("Success"), "VQA": vqa,
            "A": m.get("A"), "B": m.get("B"), "C1": m.get("C1"),
            "C2": m.get("C2") if task["process_applicable"] else None,
            "C3": m.get("C3") if task["process_applicable"] else None,
            "process_applicable": task["process_applicable"], "cases": len(task["scenes"])}
    return out


def split_metrics(tasks, *, rec=False):
    if not tasks:
        return None
    m = {k: mean_or_none(t[k] for t in tasks.values()) for k in ("Subtask", "Success")}
    if rec:
        m.update(VQA=None, Score=m["Subtask"], score_gain=mean_or_none(t.get("score_gain") for t in tasks.values()))
    else:
        for k in ("VQA", "A", "B", "C1"):
            m[k] = mean_or_none(t[k] for t in tasks.values())
        applicable = [t for t in tasks.values() if t["process_applicable"]]
        for k in ("C2", "C3"):
            values = [t[k] for t in applicable]
            m[k] = mean(values) if applicable and all(v is not None for v in values) else None
        m["Score"] = .7 * m["Subtask"] + .3 * m["VQA"] if None not in (m["Subtask"], m["VQA"]) else None
    m["tasks"] = len(tasks)
    m["cases"] = sum(t["cases"] for t in tasks.values())
    return m


def rec_case(case, attempt):
    from agentbench.id24.rec24 import qualified

    if qualified(case) is False:
        return {"status": "excluded", "reason": "replay_not_qualified"}
    if attempt is None:
        return {"status": "missing"}
    result = read_json(Path(attempt) / "result.json", {}) or {}
    rec = result.get("rec24") or {}
    report = rec.get("report") or {}
    if not rec.get("takeover_reached"):
        return {"status": "invalid", "reason": "takeover_not_reached"}
    if not (report.get("fidelity") or {}).get("passed"):
        return {"status": "invalid", "reason": "replay_fidelity_failed"}
    native = result.get("native") or {}
    success = bool(result.get("success"))
    partial = bool(case["scoring"]["native_partial_score"])
    raw = native.get("native_score") if isinstance(native.get("native_score"), (int, float)) else 0.0
    final = 1.0 if success else (raw if partial else 0.0)
    at = (report.get("native_at_takeover") or {}).get("native_score")
    at = at / 100 if isinstance(at, (int, float)) and partial else 0.0
    return {"status": "scored", "Subtask": final, "Success": float(success), "score_gain": final - at,
            "failure_type": case["rec24"]["failure_type"]}


def apply_continuations(records, family, manifest_cases, rows):
    """Replace the outcome of a selected interrupted attempt by its completed continuation (as on the board)."""
    from agentbench.storage import file_sha

    path = REPO / "src/agentbench/data/final.continuations.v1.json"
    if not path.is_file():
        return []
    applied = []
    chosen = {r["case_id"]: r for r in rows if r["source"] != "missing"}
    for row in read_json(path)["rows"]:
        if row["family"] != family or row["case_id"] not in chosen:
            continue
        if str(Path(chosen[row["case_id"]]["attempt"]).resolve()) != str(Path(row["source_attempt"]).resolve()):
            continue
        parent = read_json(Path(row["source_attempt"]) / "result.json").get("episode_id")
        for link in row["chain"]:
            linked = read_json(Path(link) / "sim/evaluation_outcome.json")
            if linked.get("continuation_experiment") is not True or linked.get("source_episode_id") != parent:
                raise ValueError(f"continuation chain broken at {link}")
            parent = read_json(Path(link) / "controller/result.json").get("episode_id")
        final = Path(row["chain"][-1]) / "sim/evaluation_outcome.json"
        if file_sha(final) != row["outcome_sha256"]:
            raise ValueError(f"continuation outcome changed: {final}")
        outcome = read_json(final)
        if outcome.get("complete") is not True:
            raise ValueError(f"continuation did not reach a native end: {final}")
        partial = bool(manifest_cases[row["case_id"]]["scoring"]["native_partial_score"])
        score = outcome.get("native_score")
        records[row["case_id"]]["outcome"] = {
            "environment_valid": True, "status": "success" if outcome.get("native_success") else "failure",
            "native_success": bool(outcome.get("native_success")),
            "native_process_score_0_100": 100 * score if partial and score is not None else None}
        records[row["case_id"]].setdefault("notes", []).append("continued_to_native_end")
        applied.append(row["case_id"])
    return applied


# -- selection in the scorer's format ----------------------------------------------------------------------------
def _rows(index, slug, setting, as_of=None):
    rows = [r for r in index if r["model"] == slug and r["setting"] == setting]
    if as_of:
        rows = [dict(r, source="missing") if (r.get("finished_utc") or "") > as_of and r["source"] != "reused_robodojo17"
                else r for r in rows]
    return rows


def _scorer_selection(rows, manifest_cases):
    """Store rows -> final_selection rows (scorer source names: reused_robodojo17 | id24 | missing)."""
    cases = []
    for r in rows:
        case = manifest_cases[r["case_id"]]
        row = dict(case_id=r["case_id"], task_name=case["task_name"], layout_id=case["layout_id"])
        if r["source"] == "reused_robodojo17":
            row.update(source="reused_robodojo17", status=r["status"], attempt=r["attempt"], run=r.get("run"),
                       profile=r.get("profile"), result_sha256=r.get("result_sha256"), legacy_layout_id=r["used_layout"])
        elif r["source"] in ("own", "fallback_layout", "rerun"):     # a rerun is an own episode run again
            row.update(source="id24", status=r["status"], attempt=r["attempt"], run=r["run"], profile=r.get("profile"),
                       result_sha256=r.get("result_sha256"))
        else:
            row.update(source="missing", status=None)
        cases.append(row)
    counts = Counter(c["source"] for c in cases)
    return {"cases": cases, "counts": dict(counts), "complete": counts.get("missing", 0) == 0}


def _scoring_row(row, by_layout):
    if row["source"] != "fallback_layout":
        return row
    case = by_layout[(row["task"], row["used_layout"])]
    return dict(row, case_id=case["case_id"], suite_case_id=row["case_id"])


def _family(model):
    return (model.get("history") or {}).get("board_family") or model["slug"]


def _id_frozen():
    data = (read_json(ID_RECORDS, {}) or {}) if ID_RECORDS else {}
    out = {}
    for family, v in (data.get("families") or {}).items():
        for row in (v.get("selection") or {}).get("cases", []):
            if row.get("source") != "missing" and row["case_id"] in v["records"] and not v["records"][row["case_id"]].get("error"):
                out[(family, str(Path(row["attempt"]).resolve()))] = (row["case_id"], v["records"][row["case_id"]])
    return out


def _s24_frozen():
    data = (read_json(S24_RECORDS, {}) or {}) if S24_RECORDS else {}
    out = {}
    for family, v in (data.get("families") or {}).items():
        for cid, sel in (v.get("selection") or {}).items():
            out[(family, str(Path(sel["attempt"]).resolve()))] = (cid, v["records"][cid], v.get("policies"))
    return out


# -- build -------------------------------------------------------------------------------------------------------
def score_models(models, index, as_of=None):
    from agentbench.id24 import leaderboard as lb
    from agentbench.id24.cli import task_policies
    from agentbench.id24.initial_metrics import INITIAL_GROUPS
    from agentbench.id24.manifest import load_manifest
    from agentbench.id24.process_batch import process_scores_dirs

    lb.POLICY_ZERO_SLOTS = set(POLICY_ZERO_SLOTS)
    suite = suite_mod.load()
    id_manifest = load_manifest(require(SCENES["unibench-id24-v1"]))
    ood_manifest = load_manifest(require(SCENES["unibench-ood24-v1"]))
    rec_manifest = load_manifest(require(SCENES["unibench-rec24-v1"]))
    suite_ids = {c["case_id"] for c in suite["cases"]}
    bank = lb._bank(v2=False)
    process = [d for r in (sorted((PROCESS_ROOT / "id24").glob("*/*")) if PROCESS_ROOT else [])
               if (r / "index.json").is_file() for d in process_scores_dirs(r)]
    # process runs done by unibench (same sealed schema): STORE/process/id24/<family>/<source run>
    process += [d for r in sorted((STORE / "process" / "id24").glob("*/*")) if (r / "index.json").is_file()
                for d in process_scores_dirs(r)]
    for extra in EXTRA_PROCESS_INDEXES:
        process += [Path(x["path"]) for x in read_json(extra, []) or [] if x["case_id"].startswith("unibench-id24-v1/")]
    s24 = _s24_frozen()
    id_frozen = _id_frozen()
    tasks = {s: {} for s in SETTINGS}
    episodes, audit = [], {s: {} for s in SETTINGS}

    for model in models:
        slug, family = model["slug"], _family(model)
        for setting in ("ID", "V", "S", "B"):
            full = id_manifest if setting == "ID" else ood_manifest
            by_layout = {(c["task_name"], c["layout_id"]): c for c in full["cases"]}
            # a fallback row is scored as the case it actually ran (its own layout's manifest case)
            rows = [_scoring_row(r, by_layout) for r in _rows(index, slug, setting, as_of)]
            cases = {c["case_id"]: c for c in full["cases"]}
            manifest = {**full, "cases": [cases[r["case_id"]] for r in rows]}
            frozen_id = {}
            if setting == "ID":
                for r in rows:
                    hit = id_frozen.get((family, str(Path(r["attempt"]).resolve()))) if r.get("attempt") else None
                    if hit and hit[0] == r["case_id"]:
                        frozen_id[r["case_id"]] = dict(hit[1], source=r["source"])
            engine_rows = [r for r in rows if r["source"] != "s24" and r["case_id"] not in frozen_id]
            selection = {family: _scorer_selection(engine_rows, cases)}
            reports = lb.build(selection, manifest, id24_process_scores=process if setting == "ID" else [],
                               legacy_process_root=(PROCESS_ROOT / "legacy") if PROCESS_ROOT else None,
                               process_scores_mode="sealed")
            _, records = reports[family]
            records.update(frozen_id)
            continued = apply_continuations(records, family, cases, engine_rows) if setting == "ID" else []
            unverified = {}
            for r in rows:
                if r["source"] != "s24":
                    continue
                frozen = s24.get((family, str(Path(r["attempt"]).resolve())))
                if frozen is None:
                    records[r["case_id"]] = {"error": "S24 attempt not in the verified S24 records", "initial_rows": []}
                else:
                    records[r["case_id"]] = dict(frozen[1], source="s24")
            for cid, rec in records.items():
                if rec.get("error") and rec.get("source") != "missing":
                    unverified[cid] = rec["error"]
            present = [r for r in rows if r["source"] != "missing" and r["case_id"] not in unverified]
            if present:
                sub = {**manifest, "cases": [cases[r["case_id"]] for r in present]}
                report = lb.reduce_family(sub, {r["case_id"]: records[r["case_id"]] for r in present},
                                          task_policies(manifest), bank, INITIAL_GROUPS)
                tasks[setting][slug] = task_rows(report)
            audit[setting][slug] = dict(required=len(rows), scored=len(present), unverified=unverified,
                                        continuations=continued,
                                        missing=[f"{r['task']}/{r['slot']}" for r in rows if r["source"] == "missing"])
            for r in present:
                rec, case = records[r["case_id"]], cases[r["case_id"]]
                outcome = rec.get("outcome") or {}
                partial = case["scoring"]["native_partial_score"]
                subtask = ((outcome.get("native_process_score_0_100") or 0) / 100 if partial
                           else float(bool(outcome.get("native_success"))))
                episodes.append(dict(model=slug, setting=setting, task=r["task"], slot=r["slot"], case_id=r["case_id"],
                                     source=r["source"], attempt=r["attempt"], used_layout=r.get("used_layout"),
                                     success=outcome.get("native_success"), subtask=subtask if outcome else None,
                                     initial=rec.get("initial_rows", []), process=rec.get("process_slots") or []))
        # REC
        rec_cases = {c["case_id"]: c for c in rec_manifest["cases"]}
        by_layout = {(c["task_name"], c["layout_id"]): c for c in rec_manifest["cases"]}
        rows = [_scoring_row(r, by_layout) for r in _rows(index, slug, "REC", as_of)]
        scored = []
        for r in rows:
            out = rec_case(rec_cases[r["case_id"]], r.get("attempt") if r["source"] != "missing" else None)
            out.update(case_id=r["case_id"], task=r["task"], slot=r["slot"], source=r["source"], attempt=r.get("attempt"))
            scored.append(out)
        by_task = {}
        for x in scored:
            if x["status"] == "scored":
                by_task.setdefault(x["task"], []).append(x)
        if by_task:
            tasks["REC"][slug] = {t: {"Subtask": mean(x["Subtask"] for x in v), "Success": mean(x["Success"] for x in v),
                                      "score_gain": mean(x["score_gain"] for x in v), "cases": len(v),
                                      "process_applicable": False} for t, v in by_task.items()}
        audit["REC"][slug] = dict(required=len(rows), scored=sum(x["status"] == "scored" for x in scored),
                                  invalid=[f"{x['case_id']}: {x.get('reason')}" for x in scored if x["status"] == "invalid"],
                                  missing=[f"{x['task']}/{x['slot']}" for x in scored if x["status"] == "missing"])
        episodes += [dict(model=slug, setting="REC", task=x["task"], slot=x["slot"], case_id=x["case_id"],
                          source=x["source"], attempt=x["attempt"], success=bool(x["Success"]), subtask=x["Subtask"],
                          score_gain=x["score_gain"]) for x in scored if x["status"] == "scored"]
    return tasks, episodes, audit


def board_rows(models, tasks):
    rows = []
    for model in models:
        slug = model["slug"]
        row = dict(model=slug, label=model["display"], splits={})
        for s in SETTINGS:
            t = tasks[s].get(slug)
            row["splits"][s] = split_metrics(t, rec=s == "REC") if t else None
            if t:
                row["splits"][s]["per_task"] = t
        present = [s for s in SETTINGS if row["splits"][s]]
        if len(present) == len(SETTINGS):
            sub = mean(row["splits"][s]["Subtask"] for s in SETTINGS)
            vqa = [row["splits"][s]["VQA"] for s in SETTINGS if s != "REC"]
            row["overall"] = dict(Subtask=sub, VQA=mean(vqa) if None not in vqa else None,
                                  Overall=.7 * sub + .3 * mean(vqa) if None not in vqa else None)
        else:
            row["overall"] = None
        row["splits_present"] = present
        rows.append(row)
    rows.sort(key=lambda r: -(r["overall"] or {}).get("Overall", -1) if r["overall"] else 1)
    return rows


def pct(v):
    return "—" if v is None else f"{100 * v:.1f}"
