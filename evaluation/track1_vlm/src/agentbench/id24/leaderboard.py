"""One scorer and one aggregation for every model on the 120 ID24 cases.

Sources per case come from ``final_selection``. Every model is graded the same
way, whatever the case origin:

* Initial VQA: ``agentbench.lenient-matching.v3`` on the frozen runtime item
  and the sealed first answer. New ID24 cases are re-verified and regraded by
  the ID24 reporter; reused robodojo17 cases use the official 2026-10-23
  cohort rows (DeepSeek/GPT, reproduced here before use) or the same regrade
  of their sealed attempts (GLM/Qwen). Only questions of the ID24 bank count,
  with the bank's capability groups.
* C2/C3: fixed native checkpoints of the model's own trajectory; unreached = 0.
* Execution: native partial score / 100, or native success 1/0 for tasks
  without a partial score (the ID24 task policy, applied to old cases too).
* Missing-score policy ``zero-unscorable`` (user approved 2026-10-23), applied
  to every model: a scorable initial question without a first answer because
  of infrastructure, and a reached checkpoint blocked only because the episode
  already failed, score 0. Frozen protocol-ineligible questions are excluded.
  Anything else unknown blocks the total.

Arithmetic (unchanged ID24 contract): question across the five cases ->
subgroup -> A/B/C1; checkpoints -> case -> task; Reasoning = (C1+C2+C3)/3 or
C1 without process questions; VQA = (A+B+Reasoning)/3; Overall = 0.7 *
Execution + 0.3 * VQA; tasks weighted equally.
"""

from __future__ import annotations

import csv
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import mean

from ..storage import file_sha, fingerprint, read_json
from ..structured_scoring import GRADER_REVISION, grade_structured_item
from .aggregation import native_execution
from .cli import task_policies
from .initial_metrics import INITIAL_GROUPS, summarize_initial
from .questions import load_question_bank

# Official GPT/DeepSeek VQA cohort grades of the reused robodojo17 ID cases (paper models only; E2RUA_PAPER_COHORT).
COHORT = Path(os.environ.get("E2RUA_PAPER_COHORT") or "/nonexistent/e2rua-paper-cohort")
COHORT_CANDIDATES = {"deepseek-v4.1-flash-1017-high": "deepseek", "gpt-6.1-sol-xhigh": "gpt"}
FAILED_TERMINAL = {"failed_terminal_checkpoint_has_no_legal_continuation",
                   "failed_terminal_no_continuation"}
PLAN_VERSION = "agentbench.initial-plan.v2"
# Reached checkpoints the user explicitly decided to score 0 (set by the build script).
POLICY_ZERO_SLOTS: set = set()


class Blocked(ValueError):
    """Evidence that cannot be scored under the fixed policy."""


V2_GROUPS = ("A1", "A2", "A3", "A4", "B1", "B3", "B_interaction_semantics", "C1")


def _bank(v2=False):
    bank = load_question_bank()
    out = {task: {q["question_id"]: (q["dimension"], q["aggregation_group"]) for q in v["questions"]}
           for task, v in bank["tasks"].items()}
    if v2:
        from .vqa_v2 import NEW
        for qid, spec in NEW.items():
            out[spec["task"]][qid] = (spec["dimension"], spec["group"])
    return out


def apply_v2(record, case_dir, bank, task):
    """Replace converted v1 rows with v2 closed-answer grades and add new v2 rows."""
    from .vqa_v2 import grade

    references = read_json(case_dir / "private/references.json")["items"]
    questions = {q["instance_id"]: q for q in read_json(case_dir / "questions.json")["questions"]}
    answers = case_dir / "answers"
    v2_rows = []
    for item in references:
        public = questions[item["instance_id"]]
        path = answers / f"{fingerprint(item['instance_id'])}.json"
        graded = grade(public, item, read_json(path) if path.is_file() else None)
        row = _initial_row(task, item["question_id"], item["eligibility"]["status"] == "eligible",
                           graded["status"], graded.get("score"), bank, answer_source="vqa_v2_closed_answer",
                           format_compliant=graded.get("format_compliant"))
        v2_rows.append(row)
    replaced = {r["question_id"] for r in v2_rows}
    record["initial_rows"] = [r for r in record["initial_rows"] if r["question_id"] not in replaced] + v2_rows


def _initial_row(task, qid, eligible, grade_status, score, bank, **extra):
    dimension, group = bank[task][qid]
    row = {"question_id": qid, "dimension": dimension, "group": group, "eligible": eligible,
           "status": grade_status, "score": None, "score_origin": None, **extra}
    if not eligible:
        return row
    if grade_status == "scored":
        row.update(score=float(score), score_origin="graded")
    elif grade_status == "infrastructure_missing":
        row.update(score=0.0, score_origin="policy_zero")
    return row  # any other status keeps score None and blocks


# ---------------------------------------------------------------- reused cases

def _cohort_tables():
    base = COHORT / "cohort-v3-zero-unscorable"
    if not base.is_dir():          # only the paper's reused historical cases are graded from the cohort
        return [], [], []
    initial = read_json(base / "initial-questions.json")["rows"]
    native = read_json(base / "native-cases.json")["rows"]
    slots = read_json(base / "process-slots.json")["rows"]
    return initial, native, slots


def regrade_attempt(attempt, items=None):
    """lenient-matching.v3 on the attempt's frozen items and sealed first answers."""
    attempt = Path(attempt)
    items = items or read_json(attempt / "private/grading_manifest.json")["items"]
    out = []
    for item in items:
        path = attempt / "initial/answers" / f"{fingerprint(item['instance_id'])}.json"
        answer = read_json(path) if path.is_file() else {"instance_id": item["instance_id"],
                                                           "status": "infrastructure_missing"}
        grade = grade_structured_item(item, answer)
        plan = (item.get("reference") or {}).get("canonical_plan")
        out.append({"item": item, "answer": answer, "grade": grade,
                    "plan_version": plan.get("version") if isinstance(plan, dict) else None})
    return out


def reused_case(case, family, bank, policies, cohort):
    task, attempt = case["task_name"], str(Path(case["attempt"]).resolve())
    result = read_json(Path(attempt) / "result.json")
    if result["status"] not in {"success", "failure"} or file_sha(Path(attempt) / "result.json") != case["result_sha256"]:
        raise Blocked("reused result changed or not sealed")
    notes = []
    if family in COHORT_CANDIDATES:
        cand = COHORT_CANDIDATES[family]
        initial_rows, native_rows, slot_rows = cohort
        mine = [r for r in initial_rows if r["candidate"] == cand and str(Path(r["attempt_path"]).resolve()) == attempt]
        rows = [_initial_row(task, r["question_id"], r["eligible"], r["status"], r["score"], bank,
                             answer_source="official_cohort_v3")
                for r in mine if r["question_id"] in bank[task]]
        native = [r for r in native_rows if r["candidate"] == cand and str(Path(r["attempt_path"]).resolve()) == attempt]
        if len(native) != 1:
            raise Blocked("reused case missing from the official cohort")
        progress = native[0]["mean_progress_value"]
        run = str(Path(native[0]["source_run"]).resolve())
        slots = [r for r in slot_rows if r["candidate"] == cand and str(Path(r["source_run"]).resolve()) == run
                 and r["task_name"] == task and r["layout_id"] == case["legacy_layout_id"]]
        process = [{"slot_id": s["slot_id"], "status": s["status"], "C2": s["C2_score"], "C3": s["C3_score"],
                    "score_origin": s.get("score_origin"), "reasons": s.get("reasons", [])} for s in slots]
    else:
        rows = []
        for graded in regrade_attempt(attempt):
            item, grade = graded["item"], graded["grade"]
            if item["question_id"] not in bank[task]:
                continue
            if item["dimension"] == "C" and graded["plan_version"] not in (None, PLAN_VERSION):
                notes.append(f"plan_reference_version:{item['question_id']}:{graded['plan_version']}")
            rows.append(_initial_row(task, item["question_id"], item["eligibility"]["status"] == "eligible",
                                     grade["status"], grade.get("score"), bank, answer_source="attempt_regrade_v3",
                                     format_compliant=grade.get("format_compliant")))
        progress = result.get("progress_score") or 0.0  # report.py rule: null progress counts 0
        process = None  # filled from the legacy native16 scores
    partial = policies[task]["partial_score_available"]
    outcome = {"environment_valid": True, "status": result["status"],
               "native_success": result["status"] == "success",
               "native_process_score_0_100": 100.0 * progress if partial else None}
    return {"initial_rows": rows, "outcome": outcome, "process_slots": process, "notes": notes}


def legacy_process_index(root):
    """slot rows of GLM/Qwen reused cases from native16 score directories."""
    index = {}
    if root is None:
        return index
    for scores in sorted(Path(root).glob("*/*/scores")):
        manifest = read_json(scores.parent / "attempt-manifest.json")
        run = str(Path(manifest["source_run"]).resolve())
        for slot in read_json(scores / "slots.json")["slots"]:
            if slot.get("attempt") is None:
                continue
            attempt = str((Path(run) / slot["attempt"]).resolve())
            index.setdefault(attempt, []).append({
                "slot_id": slot["slot_id"], "status": slot["status"], "C2": slot.get("C2_score"),
                "C3": slot.get("C3_score"), "score_origin": None, "reasons": slot.get("reasons", [])})
    return index


# ------------------------------------------------------------- shared reduction

def _slot_value(slot):
    status = slot["status"]
    if status in {"not_reached", "unreached"}:
        return 0.0, 0.0, "unreached_zero"
    if status == "scored":
        if slot.get("score_origin") == "policy_zero":
            return 0.0, 0.0, "policy_zero"
        return float(slot["C2"]), float(slot["C3"]), "graded"
    reasons = set(slot.get("reasons") or [])
    if status == "reached_reference_blocked" and (slot.get("score_origin") == "policy_zero"
                                                   or (reasons and reasons <= FAILED_TERMINAL)):
        return 0.0, 0.0, "policy_zero"
    # Explicit user decisions only: a reached checkpoint whose reply was the
    # model's own truncated output, or whose single first request failed in
    # transport (the initial-question infrastructure_missing rule).
    if slot["slot_id"] in POLICY_ZERO_SLOTS and status in {"reached_reference_blocked", "pending"}:
        return 0.0, 0.0, "policy_zero"
    raise Blocked(f"process slot {slot['slot_id']} is {status}: {sorted(reasons)}")


def slot_origin(slot):
    try:
        return _slot_value(slot)[2]
    except Blocked:
        return "blocked"


def reduce_family(manifest, records, policies, bank, groups=INITIAL_GROUPS):
    tasks = {}
    for case in manifest["cases"]:
        tasks.setdefault(case["task_name"], []).append(case)
    out_tasks, blocked = [], []
    for task, cases in sorted(tasks.items()):
        policy = policies[task]
        ids = [c["case_id"] for c in cases]
        rows, scenes = [], []
        for case in cases:
            record = records.get(case["case_id"])
            scene = {"case_id": case["case_id"], "source": record and record["source"], "C2": None, "C3": None,
                     "Execution": None}
            if record is None or record.get("error"):
                blocked.append(f"{case['case_id']}: {record and record.get('error') or 'missing case'}")
                scenes.append(scene)
                continue
            rows += [dict(r, report_case_id=case["case_id"]) for r in record["initial_rows"]]
            for r in record["initial_rows"]:
                if r["eligible"] and r["score"] is None:
                    blocked.append(f"{case['case_id']}/{r['question_id']}: initial {r['status']}")
            scene["Execution"] = native_execution(record["outcome"], partial_score_available=policy["partial_score_available"])
            if policy["process_applicable"]:
                try:
                    values = [_slot_value(s) for s in record["process_slots"] or []]
                    if not values:
                        raise Blocked("no process checkpoints recorded")
                    scene["C2"], scene["C3"] = mean(v[0] for v in values), mean(v[1] for v in values)
                    scene["slots"] = len(values)
                except Blocked as error:
                    blocked.append(f"{case['case_id']}: {error}")
            scenes.append(scene)
        questions = [{"question_id": q, "dimension": d, "group": g} for q, (d, g) in bank[task].items()]
        initial = summarize_initial(rows, questions=questions, case_ids=ids, groups=groups)
        metrics = dict(initial["metrics"])
        for key in ("C2", "C3", "Execution"):
            values = [s[key] for s in scenes]
            metrics[key] = mean(values) if all(v is not None for v in values) else None
        if not policy["process_applicable"]:
            metrics["C2"] = metrics["C3"] = None
            metrics["Reasoning"] = metrics["C1"]
        else:
            parts = [metrics[k] for k in ("C1", "C2", "C3")]
            metrics["Reasoning"] = mean(parts) if all(v is not None for v in parts) else None
        parts = [metrics[k] for k in ("A", "B", "Reasoning")]
        metrics["VQA"] = mean(parts) if all(v is not None for v in parts) else None
        metrics["Overall"] = (.7 * metrics["Execution"] + .3 * metrics["VQA"]
                              if metrics["Execution"] is not None and metrics["VQA"] is not None else None)
        success = [records.get(c["case_id"], {}).get("outcome", {}).get("native_success") for c in cases]
        metrics["Success"] = mean(map(float, success)) if all(type(v) is bool for v in success) else None
        out_tasks.append({"task_name": task, "process_applicable": policy["process_applicable"],
                          "partial_score_available": policy["partial_score_available"],
                          "sources": {s: sum(x["source"] == s for x in scenes) for s in {x["source"] for x in scenes}},
                          "metrics": metrics, "initial": initial, "scenes": scenes})
    overall = {}
    for key in ("A", "B", *groups, "C2", "C3", "Reasoning", "VQA", "Execution", "Success", "Overall"):
        domain = [t for t in out_tasks if (key not in {"C2", "C3"} or t["process_applicable"])
                  and (key not in groups or t["initial"]["metric_status"].get(key) != "not_applicable")]
        values = [t["metrics"][key] for t in domain]
        overall[key] = mean(values) if values and all(v is not None for v in values) else None
    return {"status": "complete" if overall["Overall"] is not None and not blocked else "incomplete",
            "metrics": overall, "tasks": out_tasks, "blocked": blocked}


BUILDERS = Path(__file__).parents[1] / "data/id24.process-builders.v1.json"


def verify_process_scores(path):
    """Verify one process score source with the code that built its bundle.

    A bundle binds the implementation files it was built with. When it was built
    by another commit listed in ``id24.process-builders.v1.json``, that commit's
    source (``git archive``) re-verifies it; nothing else is accepted.
    """
    from ..snapshot_v3.evidence import SnapshotEvidenceInvalid
    from .process_scoring import verify_id24_scores
    try:
        return verify_id24_scores(path)
    except SnapshotEvidenceInvalid as error:
        if str(error) != "id24_process_bundle_contract_changed":
            raise
        bundle = read_json(Path(read_json(Path(path) / "provenance.json")["bundle"]) / "bundle.json")
        builder = read_json(BUILDERS)["builders"].get(bundle.get("implementation_sha256"))
        if builder is None:
            raise
    source = _builder_source(builder["commit"])
    done = subprocess.run(
        [sys.executable, "-B", "-c", "import json, sys\nfrom agentbench.id24.process_scoring import verify_id24_scores\n"
         "print(json.dumps(verify_id24_scores(sys.argv[1])))", str(path)],
        env={**os.environ, "PYTHONPATH": str(source)}, cwd=source, capture_output=True, text=True)
    if done.returncode:
        raise ValueError(f"{path}: builder {builder['commit'][:12]} verification failed: {done.stderr[-400:]}")
    return json.loads(done.stdout)


def verified_new_record(case, run, meta, attempt, process_index):
    """Verify one sealed ID24 attempt, with the code of the run that recorded it if registered."""
    from .reporting import _new_record
    selected = ({"root": run.resolve(), "profile": meta["config"]["model"], "run_sha256": file_sha(run / "run.json")},
                attempt)
    try:
        return _new_record(case, selected, process_index)
    except ValueError:
        commit = (meta.get("source") or {}).get("commit")
        if commit not in read_json(BUILDERS).get("record_builders", {}):
            raise
    source = _builder_source(commit)
    request = {"case": case, "run": selected[0] | {"root": str(selected[0]["root"])}, "attempt": str(attempt),
               "process_index": {k: [v[0], str(v[1])] for k, v in process_index.items()}}
    script = ("import json, sys\nfrom pathlib import Path\nfrom agentbench.id24.reporting import _new_record\n"
              "r = json.load(sys.stdin)\nrun = dict(r['run'], root=Path(r['run']['root']))\n"
              "index = {k: (v[0], Path(v[1])) for k, v in r['process_index'].items()}\n"
              "print(json.dumps(_new_record(r['case'], (run, Path(r['attempt'])), index), default=str))")
    done = subprocess.run([sys.executable, "-B", "-c", script], input=json.dumps(request), cwd=source,
                          env={**os.environ, "PYTHONPATH": str(source)}, capture_output=True, text=True)
    if done.returncode:
        raise ValueError(f"builder {commit[:12]} verification failed: {done.stderr.strip()[-600:]}")
    record = json.loads(done.stdout)
    record["source"]["verified_by_commit"] = commit
    return record


def _builder_source(commit):
    root = Path(tempfile.gettempdir()) / f"agentbench-builder-{commit}"
    if not (root / "vendor").is_dir():  # grader kernels live in vendor/, scene data in configs/
        # unibench: old recording commits live in the AgentBench history, not in this repository
        # Episodes are re-verified with the code that recorded them: this repository's history, or (paper episodes
        # recorded before the release) the history repository named by E2RUA_HISTORY_REPO.
        repo = Path(os.environ.get("E2RUA_HISTORY_REPO") or os.environ.get("AGENTBENCH_HISTORY_REPO") or "/nonexistent")
        if not (repo / ".git").exists():
            repo = Path(__file__).resolve().parents[3]
        tmp = Path(tempfile.mkdtemp(dir=tempfile.gettempdir()))
        archive = subprocess.run(["git", "-C", str(repo), "archive", commit, "src", "vendor", "configs"], capture_output=True, check=True)
        subprocess.run(["tar", "-x", "-C", str(tmp)], input=archive.stdout, check=True)
        if root.exists():
            shutil.rmtree(root)
        os.replace(tmp, root)
    return root / "src"


def sealed_process_scores(path):
    """Process scores as sealed: every file must match the score directory's evidence
    manifest; the scores themselves are not recomputed (final board, 2026-11-02).
    Used where re-deriving them needs a request environment that has since changed
    (e.g. the Codex projection of GPT checkpoint asks)."""
    from ..storage import verify_directory
    root = Path(path).resolve(strict=True)
    verify_directory(root)
    summary = read_json(root / "summary.json")
    if summary.get("schema") != "agentbench.id24.process-scores.v1":
        raise ValueError(f"{path}: not a sealed process score")
    return summary if summary.get("status") == "complete" else None  # incomplete: case stays pending


def build(selection, manifest, *, id24_process_scores, legacy_process_root, vqa_v2_root=None,
          process_scores_mode="recompute"):
    """Score every selected case of every family; return per-family reports.

    ``process_scores_mode="sealed"`` accepts sealed process score directories
    after an integrity check instead of recomputing them."""
    from .process_scoring import verify_id24_scores
    from .reporting import _new_record

    bank = _bank(v2=vqa_v2_root is not None)
    groups = V2_GROUPS if vqa_v2_root is not None else INITIAL_GROUPS
    policies = task_policies(manifest)
    cohort = _cohort_tables()
    process_index = {}
    for path in id24_process_scores:
        summary = sealed_process_scores(path) if process_scores_mode == "sealed" else verify_process_scores(path)
        if summary is None:
            continue
        if summary["episode_id"] in process_index:
            raise ValueError("two process score sources for one episode")
        process_index[summary["episode_id"]] = (summary, Path(path).resolve())
    legacy_slots = legacy_process_index(legacy_process_root)
    cases_by_id = {c["case_id"]: c for c in manifest["cases"]}
    reports = {}
    for family, chosen in selection.items():
        records = {}
        for row in chosen["cases"]:
            case = cases_by_id[row["case_id"]]
            try:
                if row["source"] == "reused_robodojo17":
                    record = reused_case(row, family, bank, policies, cohort)
                    if record["process_slots"] is None:
                        record["process_slots"] = legacy_slots.get(str(Path(row["attempt"]).resolve()))
                elif row["source"] == "id24":
                    run = Path(row["run"])
                    meta = read_json(run / "run.json")
                    new = verified_new_record(case, run, meta, Path(row["attempt"]), process_index)
                    record = {"initial_rows": [
                        _initial_row(case["task_name"], r["question_id"], r["eligible"], r["status"], r["score"],
                                     bank, answer_source="id24_verified_regrade_v3",
                                     format_compliant=r.get("format_compliant"))
                        for r in new["source"]["initial_rows"]],
                        "outcome": new["outcome"], "notes": [],
                        "process_slots": [{"slot_id": s["slot_id"], "status": s["status"], "C2": s["C2"],
                                           "C3": s["C3"], "score_origin": None,
                                           "reasons": next((x.get("reasons", []) for x in
                                                            new["source"].get("process_scores", {}).get("slots", [])
                                                            if x["slot_id"] == s["slot_id"]), [])}
                                          for s in new.get("process", {}).get("slots", [])] or None}
                else:
                    records[row["case_id"]] = {"source": "missing", "error": "no sealed result"}
                    continue
            except (Blocked, ValueError, KeyError, OSError) as error:
                record = {"error": f"{type(error).__name__}: {error}", "initial_rows": []}
            record["source"] = row["source"]
            if vqa_v2_root is not None and not record.get("error"):
                _, task_name, slot = row["case_id"].split("/")
                try:
                    apply_v2(record, Path(vqa_v2_root) / family / task_name / slot, bank, task_name)
                except (ValueError, KeyError, OSError) as error:
                    record["error"] = f"vqa_v2: {type(error).__name__}: {error}"
            records[row["case_id"]] = record
        report = reduce_family(manifest, records, policies, bank, groups)
        report.update(family=family, grader_revision=GRADER_REVISION, case_sources=chosen["counts"],
                      notes=sorted({n for r in records.values() for n in r.get("notes", [])}))
        reports[family] = (report, records)
    return reports


def leaderboard_rows(reports):
    keys = ("Overall", "Execution", "Success", "VQA", "A", "B", "C1", "C2", "C3", "Reasoning")
    rows = []
    for family, (report, _records) in reports.items():
        rows.append({"model": family, "status": report["status"],
                     **{k: report["metrics"][k] for k in keys}, "blocked_items": len(report["blocked"])})
    return sorted(rows, key=lambda r: (r["Overall"] is None, -(r["Overall"] or 0)))


def csv_text(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def dumps(value):
    return json.dumps(value, ensure_ascii=False, indent=1, allow_nan=False, default=str)
