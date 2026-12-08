"""Fixed-denominator ID24 aggregation, with explicit N/A and missing evidence."""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import mean

from .planning import _cases
from .initial_metrics import INITIAL_GROUPS, summarize_initial
from ..storage import fingerprint


@dataclass(frozen=True)
class VerifiedSourcePolicy:
    """Reporter-only receipt for an independently verified retained source.

    The diagnostic JSON entry point never constructs this receipt. In
    particular a user-supplied ``planned_slot_ids`` list is not an override.
    """
    source_sha256: str
    expected_slot_ids: tuple[str, ...]
    partial_score_available: bool = True


@dataclass(frozen=True)
class VerifiedTaskInitial:
    """Source rows, never caller-selected metric overrides (v2)."""
    source_sha256: str
    origin: str
    case_ids: tuple[str, ...]
    rows: tuple[dict, ...]
    schema: str = "agentbench.id24.verified-task-initial.v2"


def verified_initial_sources(case_ids, records, *, origin):
    """Reporter calls this only after sealed/new or pinned/legacy verification."""
    if origin not in {"legacy_pinned", "id24_sealed"}:
        raise ValueError("Unknown initial source origin")
    ids = tuple(sorted(case_ids))
    index = {row["case_id"]: row for row in records}
    sources = [{"case_id": case, "source": index.get(case, {}).get("source")} for case in ids]
    rows = tuple(dict(row, report_case_id=case) for case in ids
                 for row in index.get(case, {}).get("source", {}).get("initial_rows", []))
    return VerifiedTaskInitial(fingerprint({"origin": origin, "sources": sources}), origin, ids, rows)


def _score(value, label):
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{label} must be a finite score in [0,1]")
    return float(value)


def native_execution(outcome, *, partial_score_available):
    """Preserve native partial progress even if the task ultimately fails."""
    if type(partial_score_available) is not bool:
        raise ValueError("Native scoring availability must be explicit")
    if outcome.get("environment_valid") is not True or outcome.get("status") not in {"success", "failure"}:
        return None
    success = outcome.get("native_success")
    if type(success) is not bool or success != (outcome["status"] == "success"):
        raise ValueError("Native success and episode outcome disagree")
    value = outcome.get("native_process_score_0_100")
    if partial_score_available:
        if value is None:
            return None
        if type(value) not in (int, float):
            raise ValueError("Native process score must be numeric")
        return _score(value / 100, "native_process_score/100")
    if value is not None:
        raise ValueError("Binary-only tasks cannot claim a native partial score")
    return float(success)


def scene_metrics(record, *, process_applicable, partial_score_available, expected_slot_ids=None):
    if type(process_applicable) is not bool:
        raise ValueError("Process applicability must come from the frozen question bank")
    initial = record.get("initial", {})
    metrics = {key: None for key in ("A", "B", *INITIAL_GROUPS, "C2", "C3", "Reasoning", "VQA", "Execution", "Overall")}
    for key in ("A", "B", *INITIAL_GROUPS):
        if initial.get(key) is not None:
            metrics[key] = _score(initial[key], key)
    process = record.get("process", {})
    if process_applicable:
        slots = process.get("slots", [])
        planned = process.get("planned_slot_ids")
        if expected_slot_ids is not None:
            if planned is not None and set(planned) != set(expected_slot_ids):
                raise ValueError("Process denominator differs from the frozen case catalogue")
            planned = expected_slot_ids
        if planned is not None:
            if not isinstance(planned, list) or not planned or len(set(planned)) != len(planned):
                raise ValueError("Applicable process questions require unique fixed slots")
            observed = [s.get("slot_id") for s in slots]
            if len(set(observed)) != len(observed) or set(observed) - set(planned):
                raise ValueError("Duplicate or extra process score slot")
            if set(observed) == set(planned):
                known = []
                for slot in slots:
                    if slot.get("status") == "not_reached":
                        if slot.get("C2") not in (None, 0) or slot.get("C3") not in (None, 0):
                            raise ValueError("Unreached slot has a nonzero score")
                        known.append((0.0, 0.0))
                    elif slot.get("status") == "scored":
                        known.append((_score(slot.get("C2"), "C2"), _score(slot.get("C3"), "C3")))
                    else:
                        # Unknown/reached-unanswered is not a normal unreached 0.
                        break
                if len(known) == len(planned):
                    metrics["C2"] = mean(v[0] for v in known)
                    metrics["C3"] = mean(v[1] for v in known)
        if all(metrics[k] is not None for k in ("C1", "C2", "C3")):
            metrics["Reasoning"] = mean(metrics[k] for k in ("C1", "C2", "C3"))
    else:
        if process.get("slots") or process.get("planned_slot_ids"):
            raise ValueError("N/A process tasks cannot receive fabricated stage questions")
        metrics["Reasoning"] = metrics["C1"]
    if all(metrics[k] is not None for k in ("A", "B", "Reasoning")):
        metrics["VQA"] = mean(metrics[k] for k in ("A", "B", "Reasoning"))
    metrics["Execution"] = native_execution(record.get("outcome", {}), partial_score_available=partial_score_available)
    if metrics["VQA"] is not None and metrics["Execution"] is not None:
        metrics["Overall"] = .7 * metrics["Execution"] + .3 * metrics["VQA"]
    return dict(metrics=metrics, process_status="applicable" if process_applicable else "not_applicable",
                complete=metrics["Overall"] is not None)


def aggregate(manifest, records, task_policies, *, verified_source_policies=None,
              verified_task_initial=None):
    """Each task has all five slots; all 24 tasks are needed for a final score.

    ``records`` are derived score records, not raw model answers. Callers must
    retain their evidence bindings. This reducer never fills missing grades.
    """
    cases = _cases(manifest)
    index = {r["case_id"]: r for r in records}
    scope = {c["case_id"] for c in cases}
    if len(index) != len(records) or set(index) - scope:
        raise ValueError("Duplicate or out-of-scope score record")
    source_policies = verified_source_policies or {}
    task_initial = verified_task_initial or {}
    if set(source_policies) - scope or set(task_initial) - {c["task_name"] for c in cases}:
        raise ValueError("Verified source receipt outside report scope")
    for receipt in [*source_policies.values(), *task_initial.values()]:
        if not isinstance(receipt, (VerifiedSourcePolicy, VerifiedTaskInitial)) or len(receipt.source_sha256) != 64:
            raise ValueError("Trusted source receipt required")
    tasks = {}
    for case in cases:
        policy = {key: value for key, value in task_policies[case["task_name"]].items() if key != "initial_questions"}
        if case["case_id"] in source_policies:
            receipt = source_policies[case["case_id"]]
            if not isinstance(receipt, VerifiedSourcePolicy) or not policy["process_applicable"]:
                raise ValueError("Retained source policy differs from process applicability")
            policy = {**policy, "expected_slot_ids": list(receipt.expected_slot_ids),
                      "partial_score_available": receipt.partial_score_available}
        elif manifest.get("schema") == "agentbench.id24.scenes.v1":
            from .process import build_process_catalog
            catalogue = build_process_catalog(case)
            if catalogue["applicable"] != policy["process_applicable"]:
                raise ValueError("Process applicability differs from the frozen case catalogue")
            policy = {**policy, "expected_slot_ids": [s["slot_id"] for s in catalogue["slots"]]}
        scored = scene_metrics(index.get(case["case_id"], {}), **policy)
        tasks.setdefault(case["task_name"], []).append(dict(case_id=case["case_id"], **scored))
    results = []
    for task, scenes in sorted(tasks.items()):
        metrics = {}
        for key in scenes[0]["metrics"]:
            values = [s["metrics"][key] for s in scenes]
            metrics[key] = mean(values) if all(v is not None for v in values) else None
        outcomes = [index.get(s["case_id"], {}).get("outcome", {}) for s in scenes]
        metrics["Success"] = mean(float(o["native_success"]) for o in outcomes) if all(
            o.get("environment_valid") is True and o.get("status") in {"success", "failure"}
            and type(o.get("native_success")) is bool for o in outcomes
        ) else None
        initial_detail = None
        if task in task_initial:
            receipt = task_initial[task]
            ids = [scene["case_id"] for scene in scenes]
            expected = verified_initial_sources(ids, records, origin=receipt.origin)
            if receipt != expected or receipt.schema != "agentbench.id24.verified-task-initial.v2":
                raise ValueError("Initial task rows differ from verified source records")
            if receipt.origin == "legacy_pinned":
                if not all(case in source_policies for case in ids):
                    raise ValueError("Legacy task denominator requires all five verified retained scenes")
                questions = None
            else:
                if any(case in source_policies for case in ids):
                    raise ValueError("New initial task receipt cannot relabel retained sources")
                questions = task_policies[task].get("initial_questions")
                if not questions:
                    raise ValueError("New initial task requires frozen question applicability")
            initial_detail = summarize_initial(receipt.rows, questions=questions, case_ids=ids)
            metrics.update(initial_detail["metrics"])
        elif "initial_questions" in task_policies[task]:
            # Scalar-only records are not a substitute for verified per-question
            # rows. Missing tasks retain their full frozen applicability domain.
            initial_detail = summarize_initial([], questions=task_policies[task]["initial_questions"],
                                               case_ids=[scene["case_id"] for scene in scenes])
            metrics.update(initial_detail["metrics"])
        if initial_detail is not None:
            metrics["Reasoning"] = mean(metrics[k] for k in ("C1", "C2", "C3")) if all(
                metrics[k] is not None for k in ("C1", "C2", "C3")) else None
            if not task_policies[task]["process_applicable"]:
                metrics["Reasoning"] = metrics["C1"]
            metrics["VQA"] = mean(metrics[k] for k in ("A", "B", "Reasoning")) if all(
                metrics[k] is not None for k in ("A", "B", "Reasoning")) else None
            metrics["Overall"] = .7 * metrics["Execution"] + .3 * metrics["VQA"] if all(
                metrics[k] is not None for k in ("Execution", "VQA")) else None
        results.append(dict(task_name=task, planned_scenes=5, complete_scenes=sum(s["complete"] for s in scenes),
                            metrics=metrics, scenes=scenes,
                            **({"initial_aggregation": initial_detail, "initial_source": {
                                "schema": task_initial[task].schema, "origin": task_initial[task].origin,
                                "source_sha256": task_initial[task].source_sha256}}
                               if initial_detail is not None and task in task_initial else
                               {"initial_aggregation": initial_detail} if initial_detail is not None else {})))
    metrics = {}
    for key in results[0]["metrics"]:
        # C2/C3 diagnostic summaries average only their predeclared domain.
        selected = [r for r in results if key not in {"C2", "C3"} or task_policies[r["task_name"]]["process_applicable"]]
        if key in INITIAL_GROUPS:
            selected = [row for row in selected if row.get("initial_aggregation", {}).get("metric_status", {}).get(key) != "not_applicable"]
        values = [r["metrics"][key] for r in selected]
        metrics[key] = mean(values) if values and all(v is not None for v in values) else None
    return dict(schema="agentbench.id24.report.v1", status="complete" if metrics["Overall"] is not None else "incomplete",
                planned_tasks=24, planned_scenes=120, observed_scenes=len(index), tasks=results, metrics=metrics,
                formula="Overall = 0.7 * Execution + 0.3 * VQA; VQA = (A+B+Reasoning)/3",
                weighting="initial question across five layouts -> subgroup -> A/B/C1; process slots -> scene -> task; 24 tasks equally weighted; subgroup summaries use their fixed applicable task domain",
                missing_policy="N/A excluded only by frozen protocol; missing evidence blocks final score")
