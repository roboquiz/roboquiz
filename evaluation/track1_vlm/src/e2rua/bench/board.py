"""The e²RUA board: the paper's scoring (the only scoring of the benchmark).

Per case (``records.score_models``): the selected episode is re-verified, its outcome read and its in-episode
initial-state probes graded (basic perception A1-A4, task understanding B, planning C1). Added here:

* the shared post-episode probe bank (``vqa3``): 3D geometry (A5: center, yaw, size), 2D pointing (A6) and the
  grasp/place region (C4), each scored with the binary grasp-usable thresholds;
* process probes (ID): stages done (C2) and next step (C3); inherited tasks are branched from the controller's
  retained context, the tasks with e²RUA milestones are asked at their subtask-completion checkpoint;
* milestone progress (``agentbench.e2rua.progress``) for the tasks without native stage scores: native success = 1,
  otherwise the reached milestones, capped at 0.9. REC keeps its post-takeover native score.

Per task and setting (each term is the mean over the task's cases; missing terms are left out):

    A = mean(A1-4, A5, A6)      B      C = mean(C1, C4, C2, C3)      VQA = (A + B + C) / 3

Setting score = 0.7 x P + 0.3 x VQA (REC: P); Overall = 0.7 x mean P over ID/V/S/B/REC + 0.3 x mean VQA over
ID/V/S/B (paper Eq. 1).
"""

from __future__ import annotations

import copy
import json
import os
from collections import defaultdict
from pathlib import Path
from statistics import mean

from . import catalog, records, store, vqa3
from .paths import STORE, paper_input, read_json, write_json

VERSION = "e2rua-scoring"
PROGRESS_ROOT = STORE / "progress" / "e2rua-progress-v1"
# progress records computed earlier (paper models); anything missing is computed from the episode and cached
PROGRESS_SEEDS = tuple(paper_input("progress_seeds", []) or []) + (PROGRESS_ROOT / "gpt-6-luna-xhigh/progress.jsonl",)
SETTINGS = records.SETTINGS
ACTIONABLE = True   # geometric probes use the binary grasp-usable thresholds (vqa3.THRESHOLDS)


def _mean(values):
    values = [v for v in values if v is not None]
    return mean(values) if values else None


def progress_table():
    """realpath(attempt) -> e2rua.progress.v1 record (seeds + computed cache)."""
    table = {}
    for path in PROGRESS_SEEDS + (PROGRESS_ROOT / "computed.jsonl",):
        if not Path(path).is_file():
            continue
        for line in Path(path).read_text().splitlines():
            r = json.loads(line)
            if r.get("progress"):
                table[os.path.realpath(r["attempt"])] = r["progress"]
    return table


def own_subtask(task, attempt, table, computed):
    from agentbench.e2rua import progress
    key = os.path.realpath(attempt)
    if key not in table:
        try:
            table[key] = progress.evaluate(task, attempt)
        except Exception as error:          # recorded; the native subtask stays
            computed.append(dict(attempt=attempt, task=task, progress=None, error=f"{type(error).__name__}: {error}"))
            return None
        computed.append(dict(attempt=attempt, task=task, progress=table[key], error=None))
    return table[key]["subtask"]


def v3_groups(slug, root=vqa3.ROOT):
    """(setting, task) -> {group: mean score}, plus pending counts per setting."""
    path = Path(root) / "scores" / f"{slug}.jsonl"
    cells, pending = defaultdict(lambda: defaultdict(list)), defaultdict(int)
    if path.is_file():
        for line in path.read_text().splitlines():
            g = json.loads(line)
            if g["status"] == "scored":
                cells[(g["setting"], g["task"])][g["group"]].append(g["score_actionable"] if ACTIONABLE else g["score"])
            elif g["status"] in ("pending", "infrastructure_missing"):
                pending[g["setting"]] += 1
    return {k: {grp: mean(v) for grp, v in d.items()} for k, d in cells.items()}, dict(pending)


def rescore(models, tasks, episodes):
    from agentbench.e2rua import progress
    table, computed = progress_table(), []
    by_task = defaultdict(list)
    for e in episodes:
        by_task[(e["model"], e["setting"], e["task"])].append(e)
    from . import process_ck
    out, notes = copy.deepcopy(tasks), {}
    for model in models:
        slug = model["slug"]
        groups, pending = v3_groups(slug)
        ck, ck_pending = process_ck.score(slug)
        notes[slug] = dict(v3_pending=pending, progress_missing=[], c2c3_checkpoint_pending=ck_pending)
        for setting in ("ID", "V", "S", "B"):
            for task, t in (out[setting].get(slug) or {}).items():
                t["Subtask_native"] = t["Subtask"]
                if task in progress.TASKS:
                    subs = []
                    for e in by_task[(slug, setting, task)]:
                        s = own_subtask(task, e["attempt"], table, computed) if e.get("attempt") else None
                        if s is None:
                            notes[slug]["progress_missing"].append(e["case_id"])
                            s = e.get("subtask")
                        subs.append(s)
                    if subs and None not in subs:
                        t["Subtask"] = mean(subs)
                if setting in process_ck.SETTINGS and task in progress.TASKS and (setting, task) in ck:
                    # own tasks: C2/C3 at the subtask-completion checkpoint (process_ck), user 2026-11-09
                    t.update(C2=ck[(setting, task)]["C2"], C3=ck[(setting, task)]["C3"], process_applicable=True,
                             process_protocol=process_ck.VERSION)
                g = groups.get((setting, task), {})
                t.update(A_v1=t["A"], C1_v1=t["C1"], VQA_v1=t["VQA"], A5=g.get("A5"), A6=g.get("A6"), C4=g.get("C4"))
                process = [t.get("C2"), t.get("C3")] if setting == "ID" and t.get("process_applicable") else []
                a = _mean([t["A"], g.get("A5"), g.get("A6")])
                c = _mean([t["C1"], g.get("C4")] + process)
                t["A"], t["C"] = a, c
                t["VQA"] = _mean([a, t["B"], c]) if None not in (a, t["B"], c) else None
    if computed:
        PROGRESS_ROOT.mkdir(parents=True, exist_ok=True)
        with open(PROGRESS_ROOT / "computed.jsonl", "a") as stream:
            for r in computed:
                stream.write(json.dumps(r, sort_keys=True, default=str) + "\n")
    return out, notes


def md(rows, audit, notes) -> str:
    pct = records.pct
    lines = ["# e²RUA board", "",
             "Per task: A = mean(basic perception, 3D geometry, 2D pointing); B = task understanding; "
             "C = mean(planning, grasp/place region, stages done, next step); VQA = (A + B + C) / 3 (stages done / "
             "next step in ID only). Progress P: native success = 100, otherwise the credit of the reached stages. "
             "Setting score = 0.7 P + 0.3 VQA (REC: P only). Overall = 0.7 x mean P (ID/V/S/B/REC) + 0.3 x mean VQA "
             "(ID/V/S/B).", "",
             "| Model | Overall | " + " | ".join(f"{s} score | {s} P | {s} VQA" if s != "REC" else "REC P"
                                              for s in SETTINGS) + " |",
             "|---|---:|" + "---:|" * (3 * 4 + 1)]
    for r in rows:
        cells = []
        for s in SETTINGS:
            m = r["splits"][s] or {}
            cells += ([pct(m.get("Score")), pct(m.get("Subtask")), pct(m.get("VQA"))] if s != "REC"
                      else [pct(m.get("Subtask"))])
        incomplete = any(audit[s][r["model"]]["scored"] < audit[s][r["model"]]["required"] for s in SETTINGS) \
            or any(notes[r["model"]]["v3_pending"].values()) or notes[r["model"]]["c2c3_checkpoint_pending"]
        overall = pct((r["overall"] or {}).get("Overall")) + ("*" if r["overall"] and incomplete else "")
        lines.append(f"| {r['label']} | {overall} | " + " | ".join(cells) + " |")
    lines += ["", "\\* incomplete: cases or probe answers still missing (table below).", "",
              "| Model | " + " | ".join(f"{s} cases" for s in SETTINGS)
              + " | probe answers pending | stage/next-step pending | progress missing |",
              "|---|" + "---:|" * (len(SETTINGS) + 3)]
    for r in rows:
        n = notes[r["model"]]
        lines.append(f"| {r['label']} | " + " | ".join(f"{audit[s][r['model']]['scored']}/{audit[s][r['model']]['required']}"
                                                         for s in SETTINGS)
                     + f" | {sum(n['v3_pending'].values())} | {n['c2c3_checkpoint_pending']} | {len(n['progress_missing'])} |")
    lines += ["", "Capability scores per setting", "",
              "| Model | Setting | Basic perception | 3D geometry | 2D pointing | A | Task underst. (B) | Planning | "
              "Grasp/place region | Stages done | Next step | C | VQA |", "|---|---|" + "---:|" * 11]
    for r in rows:
        for s in ("ID", "V", "S", "B"):
            m = r["splits"][s]
            if not m:
                continue
            pt = m["per_task"].values()
            f = lambda k: pct(_mean([t.get(k) for t in pt]))
            lines.append(f"| {r['label']} | {s} | {f('A_v1')} | {f('A5')} | {f('A6')} | {f('A')} | {f('B')} | "
                         f"{f('C1_v1')} | {f('C4')} | {pct(m.get('C2'))} | {pct(m.get('C3'))} | {f('C')} | "
                         f"{pct(m.get('VQA'))} |")
    return "\n".join(lines) + "\n"


def build(version, models, sync=False, out_root=None, as_of=None) -> str:
    models = [catalog.load(m) for m in models]
    if sync:
        store.sync(slugs=[m["slug"] for m in models])
    index = store.load_index()
    tasks, episodes, audit = records.score_models(models, index, as_of=as_of)
    new_tasks, notes = rescore(models, tasks, episodes)
    rows = records.board_rows(models, new_tasks)
    out = Path(out_root or STORE / "boards" / version)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "board.json", dict(version=version, scoring=VERSION, as_of=as_of, rows=rows, audit=audit, notes=notes))
    (out / "board.md").write_text(md(rows, audit, notes))
    (out / "episodes.jsonl").write_text("".join(json.dumps(e, ensure_ascii=False, default=str) + "\n" for e in episodes))
    return str(out / "board.md")


def require_complete(slug):
    """Only the end-to-end script requires a complete board. Keep partial scores for diagnosis."""
    from agentbench.e2rua import progress
    from agentbench.id24 import leaderboard
    from . import process_ck, suite

    out = STORE / "boards" / slug
    notes = read_json(out / "board.json")["notes"][slug]
    episodes = {e["case_id"]: e for e in map(json.loads, (out / "episodes.jsonl").read_text().splitlines())
                if e["model"] == slug}
    cases = suite.load()["cases"]
    required = {c["case_id"] for c in cases}
    gaps = []
    if missing := required - episodes.keys():
        gaps.append(f"{len(missing)} episodes missing, including {', '.join(sorted(missing)[:5])}")
    if notes["progress_missing"]:
        gaps.append("progress missing: " + ", ".join(notes["progress_missing"]))
    if notes["c2c3_checkpoint_pending"]:
        gaps.append(f"checkpoint answers pending: {notes['c2c3_checkpoint_pending']}")

    # The frozen bank includes scenes with no applicable questions.
    expected = set()
    for case in cases:
        if case["setting"] in vqa3.SETTINGS:
            path = vqa3.case_dir(vqa3.ROOT, case) / "private/references.json"
            references = json.loads(path.read_text())["items"]
            expected.update(item["instance_id"] for item in references if item["eligibility"]["status"] == "eligible")
    scores = vqa3.ROOT / "scores" / f"{slug}.jsonl"
    grades = map(json.loads, scores.read_text().splitlines()) if scores.exists() else ()
    scored = {g["instance_id"] for g in grades if g["status"] == "scored" and g["score_actionable"] is not None}
    if scored != expected or any(notes["v3_pending"].values()):
        gaps.append(f"VQA v3: {len(scored & expected)}/{len(expected)} eligible questions scored")

    # process14 slots on the board have already been verified against the selected attempt.
    leaderboard.POLICY_ZERO_SLOTS = set(records.POLICY_ZERO_SLOTS)
    for cid, e in episodes.items():
        if e["setting"] != "REC" and any(q["eligible"] and q["score"] is None for q in e["initial"]):
            gaps.append(f"initial answers missing: {cid}")
        if e["setting"] != "ID":
            continue
        if e["task"] in progress.TASKS:
            path = process_ck.ROOT / slug / "ID" / e["task"] / e["slot"] / "episode.json"
            if read_json(path, {}).get("attempt") != os.path.realpath(e["attempt"]):
                gaps.append(f"checkpoint missing for selected attempt: {cid}")
        elif not e["process"] or any(leaderboard.slot_origin(s) == "blocked" for s in e["process"]):
            gaps.append(f"process14 missing for selected attempt: {cid}")
    if gaps:
        raise SystemExit(f"{slug}: incomplete Track 1 results ({out})\n" + "\n".join(gaps))
    print(f"{slug}: complete ({len(required)} episodes, {len(expected)} shared questions). See {out / 'board.md'}")
