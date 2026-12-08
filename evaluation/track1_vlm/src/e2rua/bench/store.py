"""Results store: every model's results for the suite in one place.

Layout (root: paths.STORE, default ./results; see paths.py):

  README.md                       this layout, regenerated on every sync
  attempts.jsonl                  every attempt the scan found (cache; one row per attempt)
  index.jsonl                     one row per model x suite case: the selected attempt or "missing"
  coverage.{json,md}              per model and setting: selected / required, and what is missing
  models/<slug>/model.json        the model config (no secrets)
  models/<slug>/cases/<setting>/<task>/<slot>/
      attempt -> <attempt dir>    symlink to the selected attempt (absent when missing)
      selection.json              why this attempt: source, layout, run, profile, code commit, other attempts
  models/<slug>/runs/             episodes run by `e2rua bench run` (engine output root)
  models/<slug>/queue/, lanes/    the runner's queue and lane logs
  boards/<version>/               boards built from the store

Optional legacy runs (paths.LEGACY_RUNS, only for rebuilding the paper's own board) are indexed in place and never
moved or modified.

Selection per model and suite case (the rule of the 2026-11-02 board, extended by the user's reuse rule):
  1. ID only: the frozen robodojo17 case of the model's reuse table (source "reused_robodojo17");
  2. otherwise the earliest sealed finished attempt (success/failure, result.json + manifest.json) of one of the
     model's profiles on the case's layout (source "own"); for S also the S24 campaign (source "s24");
  3. otherwise the earliest sealed finished attempt on one of the case's fallback layouts not used by another slot
     (source "fallback_layout");
  4. otherwise "missing". Infra errors never count; a REC episode counts only if the replay reached the takeover
     with fidelity; a reused robodojo17 case counts only if its VQA can be graded (cohort grades, records verified
     for the 2026-11-02 board, or its own grading manifest).
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from . import catalog, suite as suite_mod
from .paths import LEGACY_RUNS, STORE, paper_input, read_json, write_json

FINISHED = {"success", "failure"}
SCAN_VERSION = 5   # rows of older scans are re-read
# attempts sealed before an unexplained deletion removed their manifest.json (2026-11-08, 2026-11-10); they count
# while result.json is unchanged (sha256 recorded in configs/unibench/sealed-before-*.json)
SEALED_BEFORE_DIR = paper_input("sealed_before_dir")
SKIP_RUN_PREFIXES = ("e2rua-rsi", "rsi-")
RERUNS_DIR = paper_input("reruns_dir")
S24_RELEASE = "unibench-s24-v1"


# -- scan ------------------------------------------------------------------------------------------------------
def _scenes_sha256(config) -> str | None:
    scenes = config.get("scenes")
    return scenes.get("sha256") if isinstance(scenes, dict) else None


def current_scenes() -> dict:
    """release -> sha256 of the scene manifest in the data root. Attempts recorded on another manifest (other scenes
    under the same case ids, e.g. the paper's original episodes) are never selected."""
    if "v" not in _SCENES:
        from .paths import SCENES
        _SCENES["v"] = {release: _file_sha(path) for release, path in SCENES.items() if Path(path).is_file()}
    return _SCENES["v"]


_SCENES = {}


def _release(config) -> str | None:
    scenes = config.get("scenes")
    if isinstance(scenes, dict):
        return scenes.get("name")
    if isinstance(scenes, str):
        return Path(scenes).stem if scenes.endswith(".json") else scenes
    return None


def _file_sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_roots(store=STORE, legacy=LEGACY_RUNS) -> list[Path]:
    roots = [Path(legacy)] if legacy and Path(legacy).is_dir() else []
    roots += sorted(Path(store).glob("models/*/runs"))
    return roots


def scan(store=STORE, legacy=LEGACY_RUNS, cache=True) -> list[dict]:
    """Every attempt under the run roots, one row each (cached by result.json/manifest.json mtimes)."""
    cache_path = Path(store) / "attempts.jsonl"
    old = {}
    if cache and cache_path.is_file():
        for line in cache_path.read_text().splitlines():
            row = json.loads(line)
            old[row["attempt"]] = row
    rows = []
    for root in run_roots(store, legacy):
        for run in sorted(p for p in root.iterdir() if p.is_dir()):
            if run.name.startswith(SKIP_RUN_PREFIXES) or not (run / "run.json").is_file():
                continue
            try:
                meta = json.loads((run / "run.json").read_text())
            except (OSError, ValueError):
                continue
            config = meta.get("config") or {}
            if config.get("harness_variant"):
                continue  # RSI candidates are not benchmark results
            model = config.get("model") if isinstance(config.get("model"), dict) else {}
            base = dict(run=str(run), run_name=run.name, release=_release(config), profile=model.get("name"),
                        commit=(meta.get("source") or {}).get("commit"), scenes_sha256=_scenes_sha256(config))
            for attempt in sorted(run.glob("episodes/*/*/attempt_*")):
                if not attempt.name[8:].isdigit():
                    continue
                result, manifest = attempt / "result.json", attempt / "manifest.json"
                stamp = [result.stat().st_mtime if result.is_file() else None,
                         manifest.stat().st_mtime if manifest.is_file() else None]
                key = str(attempt)
                if key in old and old[key].get("stamp") == stamp and old[key].get("v") == SCAN_VERSION:
                    row = old[key]
                    if not stamp[1] and not row.get("sealed") and row.get("result_sha256")                             and _sealed_before_loss().get(key) == row["result_sha256"]:
                        row.update(sealed=True, manifest_lost=True)   # the seal list grew since the cached scan
                    rows.append(row)
                    continue
                try:
                    layout = int(attempt.parent.name)
                except ValueError:
                    continue
                row = dict(base, attempt=key, task=attempt.parents[1].name, layout_id=layout, stamp=stamp,
                           sealed=bool(stamp[0] and stamp[1]), v=SCAN_VERSION)
                if stamp[0]:
                    try:
                        value = json.loads(result.read_text())
                    except (OSError, ValueError):
                        value = {}
                    rec = value.get("rec24") if isinstance(value.get("rec24"), dict) else None
                    if rec is not None or base["release"] == "unibench-rec24-v1":
                        # a REC episode counts only if the replay reached the takeover with fidelity (board rule)
                        report = (rec or {}).get("report") or {}
                        row["rec_ok"] = bool((rec or {}).get("takeover_reached")
                                             and (report.get("fidelity") or {}).get("passed"))
                    row.update(status=value.get("status"), end_reason=value.get("end_reason"),
                               success=value.get("success"), finished_utc=value.get("finished_utc"),
                               result_sha256=_file_sha(result))
                    if not stamp[1] and _sealed_before_loss().get(key) == row["result_sha256"]:
                        row.update(sealed=True, manifest_lost=True)
                else:
                    row.update(status="unsealed", finished_utc=None)
                rows.append(row)
    if cache:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_name("attempts.jsonl.tmp")
        tmp.write_text("".join(json.dumps(r, default=str) + "\n" for r in rows))
        os.replace(tmp, cache_path)
    return rows


# -- selection -------------------------------------------------------------------------------------------------
def _reuse_table(model) -> dict:
    source = (model.get("history") or {}).get("reuse")
    if not source:
        return {}
    from agentbench.id24.final_selection import _reused

    return _reused(source)


_LOSS = {}


def _sealed_before_loss() -> dict:
    if "v" not in _LOSS:
        merged = {}
        for path in sorted(SEALED_BEFORE_DIR.glob("sealed-before-*.json")) if SEALED_BEFORE_DIR else []:
            merged.update((read_json(path, {}) or {}).get("attempts", {}))
        _LOSS["v"] = merged
    return _LOSS["v"]


def _valid(row) -> bool:
    expected = current_scenes().get(row.get("release"))
    if expected is not None and row.get("scenes_sha256") not in (None, expected):
        return False
    return bool(row.get("sealed") and row.get("status") in FINISHED and row.get("rec_ok") is not False)


def _gradeable_reuse(model, old) -> bool:
    """A reused robodojo17 case counts only if the board can grade its VQA: official cohort grades (DeepSeek, GPT),
    records verified for the 2026-11-02 board, or the attempt's own grading manifest."""
    from agentbench.id24.leaderboard import COHORT_CANDIDATES

    family = (model.get("history") or {}).get("board_family")
    if family in COHORT_CANDIDATES:
        return True
    if (family, str(Path(old["attempt_path"]).resolve())) in _frozen_id_attempts():
        return True
    return (Path(old["attempt_path"]) / "private/grading_manifest.json").is_file()


_FROZEN = {}
_RERUNS = {}


def reruns() -> dict:
    """(model slug, case_id) -> rerun decision. A listed case is run again; its first finished attempt after
    after_utc replaces the selected one (source rerun), the old one stays listed under other_attempts."""
    if "v" not in _RERUNS:
        out = {}
        for path in sorted(RERUNS_DIR.glob("*.json")) if RERUNS_DIR and RERUNS_DIR.is_dir() else []:
            spec = read_json(path)
            for case_id in spec["cases"]:
                out[(spec["model"], case_id)] = dict(after_utc=spec["after_utc"], reason=spec["reason"], file=path.name)
        _RERUNS["v"] = out
    return _RERUNS["v"]


def _frozen_id_attempts() -> set:
    if "id" not in _FROZEN:
        from .records import ID_RECORDS
        data = (read_json(ID_RECORDS, {}) or {}) if ID_RECORDS else {}
        _FROZEN["id"] = {(f, str(Path(r["attempt"]).resolve())) for f, v in (data.get("families") or {}).items()
                         for r in (v.get("selection") or {}).get("cases", []) if r.get("attempt")}
    return _FROZEN["id"]


def select(model: dict, suite: dict, attempts: list[dict]) -> list[dict]:
    """One row per suite case for this model (see the module docstring for the rule)."""
    reuse = _reuse_table(model)
    by_key = defaultdict(list)          # (release, task, layout) -> attempts of this model
    for a in attempts:
        by_key[(a["release"], a["task"], a["layout_id"])].append(a)

    def pool(setting, release, task, layout):
        names = catalog.history_profiles(model, setting)
        found = [a for a in by_key.get((release, task, layout), []) if a["profile"] in names]
        if setting == "S":
            found += [a for a in by_key.get((S24_RELEASE, task, layout), []) if a["profile"] in names]
        return sorted((a for a in found if _valid(a)), key=lambda a: (a.get("finished_utc") or "", a["attempt"]))

    rows, used = [], set()
    cases = suite["cases"]
    for case in cases:                   # canonical layouts first
        setting, task, layout = case["setting"], case["task"], case["layout_id"]
        row = dict(model=model["slug"], setting=setting, task=task, slot=case["slot"], case_id=case["case_id"],
                   layout_id=layout)
        history = pool(setting, case["release"], task, layout)
        rerun = reruns().get((model["slug"], case["case_id"]))
        fresh = [a for a in history if (a.get("finished_utc") or "") >= rerun["after_utc"]] if rerun else []
        if rerun:
            row.update(rerun=rerun, rerun_pending=not fresh)
        if fresh:
            chosen = fresh[0]
            row.update(source="rerun", attempt=chosen["attempt"], status=chosen["status"], run=chosen["run"],
                       profile=chosen["profile"], used_layout=chosen["layout_id"], commit=chosen.get("commit"),
                       result_sha256=chosen.get("result_sha256"), finished_utc=chosen.get("finished_utc"))
        elif setting == "ID" and (task, layout) in reuse and _gradeable_reuse(model, reuse[(task, layout)]):
            old = reuse[(task, layout)]
            row.update(source="reused_robodojo17", attempt=old["attempt_path"], status=old["status"],
                       run=old.get("source_run"), profile=old.get("model_profile"), used_layout=old["layout_id"],
                       result_sha256=old.get("result_sha256"))
        elif history:
            chosen = history[0]
            row.update(source="s24" if chosen["release"] == S24_RELEASE else "own", attempt=chosen["attempt"],
                       status=chosen["status"], run=chosen["run"], profile=chosen["profile"],
                       used_layout=chosen["layout_id"], commit=chosen.get("commit"),
                       result_sha256=chosen.get("result_sha256"), finished_utc=chosen.get("finished_utc"))
        else:
            row.update(source="missing")
        if setting == "ID" and (task, layout) in reuse and row["source"] != "reused_robodojo17":
            row["reuse_not_gradeable"] = reuse[(task, layout)]["attempt_path"]
        row["other_attempts"] = [dict(attempt=a["attempt"], status=a.get("status"), end_reason=a.get("end_reason"),
                                      rec_ok=a.get("rec_ok"))
                                 for a in by_key.get((case["release"], task, layout), [])
                                 if a["profile"] in catalog.history_profiles(model, setting)
                                 and a["attempt"] != row.get("attempt")]
        if row.get("attempt"):
            used.add(row["attempt"])
        rows.append(row)
    for row, case in zip(rows, cases):   # then fallback layouts for what is still missing
        if row["source"] != "missing":
            continue
        for layout in case.get("fallback_layouts") or []:
            spare = [a for a in pool(case["setting"], case["release"], case["task"], layout) if a["attempt"] not in used]
            if spare:
                chosen = spare[0]
                used.add(chosen["attempt"])
                row.update(source="fallback_layout", attempt=chosen["attempt"], status=chosen["status"],
                           run=chosen["run"], profile=chosen["profile"], used_layout=layout,
                           commit=chosen.get("commit"), result_sha256=chosen.get("result_sha256"),
                           finished_utc=chosen.get("finished_utc"))
                break
    return rows


# -- write -------------------------------------------------------------------------------------------------------
def case_dir(store, slug, row) -> Path:
    return Path(store) / "models" / slug / "cases" / row["setting"] / row["task"] / row["slot"]


def write_model(store, model, rows):
    root = Path(store) / "models" / model["slug"]
    (root / "runs").mkdir(parents=True, exist_ok=True)
    write_json(root / "model.json", {k: v for k, v in model.items() if not k.startswith("_")})
    for row in rows:
        folder = case_dir(store, model["slug"], row)
        folder.mkdir(parents=True, exist_ok=True)
        link = folder / "attempt"
        target = row.get("attempt")
        if link.is_symlink() or link.exists():
            if target and os.readlink(link) == target:
                pass
            else:
                link.unlink()
        if target and not link.is_symlink():
            os.symlink(target, link)
        write_json(folder / "selection.json", row)


def coverage(suite, rows_by_model) -> dict:
    required = Counter(c["setting"] for c in suite["cases"])
    out = {}
    for slug, rows in rows_by_model.items():
        have = Counter(r["setting"] for r in rows if r["source"] != "missing")
        sources = Counter(r["source"] for r in rows)
        missing = defaultdict(list)
        for r in rows:
            if r["source"] == "missing":
                missing[r["setting"]].append(f"{r['task']}/{r['slot']}")
        out[slug] = dict(settings={s: [have[s], required[s]] for s in suite_mod.SETTINGS},
                         total=[sum(have.values()), len(suite["cases"])], sources=dict(sources),
                         missing={s: v for s, v in missing.items()})
    return out


def coverage_md(cov, models) -> str:
    display = {m["slug"]: m["display"] for m in models}
    lines = ["# Coverage of the e²RUA suite (391 cases per model)", "",
             "| Model | ID | V | S | B | REC | Total | Missing | Fallback layouts |",
             "|---|---|---|---|---|---|---|---|---|"]
    for slug, c in cov.items():
        cells = [f"{c['settings'][s][0]}/{c['settings'][s][1]}" for s in suite_mod.SETTINGS]
        lines.append(f"| {display.get(slug, slug)} | " + " | ".join(cells) +
                     f" | **{c['total'][0]}/{c['total'][1]}** | {c['total'][1] - c['total'][0]} |"
                     f" {c['sources'].get('fallback_layout', 0)} |")
    lines += ["", "Missing cases per model (setting: task/slot):", ""]
    for slug, c in cov.items():
        if not c["missing"]:
            continue
        lines.append(f"- **{display.get(slug, slug)}**")
        for setting, items in c["missing"].items():
            shown = ", ".join(items[:12]) + (f", … (+{len(items) - 12})" if len(items) > 12 else "")
            lines.append(f"  - {setting} ({len(items)}): {shown}")
    return "\n".join(lines) + "\n"


README = """# e²RUA results store

One place for every model's results on the e²RUA suite (391 cases per model). Built and kept up to date by
`e2rua bench store sync`.

- `coverage.md`                      what each model has, per setting, and what is missing
- `index.jsonl`                      one row per model x case: the selected attempt and why
- `models/<model>/cases/<setting>/<task>/<slot>/attempt`   symlink to the selected episode
- `models/<model>/cases/.../selection.json`              source, layout, run, profile, code commit, other attempts
- `models/<model>/runs/`             episodes run by `e2rua bench run` (new results land here)
- `boards/<version>/`                boards built from this store

Optional legacy runs are linked here, never copied or modified. Selection: the earliest sealed finished attempt
on the case's layout (for the paper models, ID may reuse a frozen earlier case and S the S24 campaign); a fallback
layout of the same setting and task stands in only when the canonical layout has no result (source
`fallback_layout`). Infra errors never count.
"""


def sync(store=STORE, legacy=LEGACY_RUNS, slugs=None, suite_name=suite_mod.NAME, cache=True) -> dict:
    suite = suite_mod.load(suite_name)
    models = [catalog.load(s) for s in (slugs or catalog.slugs())]
    attempts = scan(store, legacy, cache=cache)
    rows_by_model = {}
    for model in models:
        rows = select(model, suite, attempts)
        write_model(store, model, rows)
        rows_by_model[model["slug"]] = rows
    # The shared index and coverage always cover every catalog model: a partial sync replaces only the rows of
    # the models it selected and keeps the others from the last sync.
    everyone = [catalog.load(s) for s in catalog.slugs()]
    if slugs:
        kept = defaultdict(list)
        for r in load_index(store):
            if r["model"] not in rows_by_model:
                kept[r["model"]].append(r)
        all_rows = {m["slug"]: rows_by_model.get(m["slug"]) or kept.get(m["slug"], []) for m in everyone}
    else:
        all_rows = rows_by_model
    index = [r for m in everyone for r in all_rows.get(m["slug"], [])]
    Path(store).mkdir(parents=True, exist_ok=True)
    tmp = Path(store) / "index.jsonl.tmp"
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in index))
    os.replace(tmp, Path(store) / "index.jsonl")
    cov = coverage(suite, {k: v for k, v in all_rows.items() if v})
    write_json(Path(store) / "coverage.json", cov)
    (Path(store) / "coverage.md").write_text(coverage_md(cov, [m for m in everyone if all_rows.get(m["slug"])]))
    (Path(store) / "README.md").write_text(README)
    return rows_by_model


def load_index(store=STORE) -> list[dict]:
    path = Path(store) / "index.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []


def missing_cases(slug, store=STORE, include_fallback=False) -> list[dict]:
    """Suite cases this model still needs (from the last sync)."""
    rows = [read_json(p) for p in sorted((Path(store) / "models" / slug / "cases").glob("*/*/*/selection.json"))]
    return [r for r in rows if r and (r["source"] == "missing" or r.get("rerun_pending")
                                      or (include_fallback and r["source"] == "fallback_layout"))]
