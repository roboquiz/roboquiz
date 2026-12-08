"""ID24 question/layout -> subgroup -> dimension aggregation, without grading."""
from __future__ import annotations

import math
from statistics import mean

INITIAL_GROUPS = ("A1", "A2", "A3", "B1", "B3", "B_interaction_semantics", "C1")
DIMENSIONS = {group: "A" if group.startswith("A") else "B" if group.startswith("B") else "C"
              for group in INITIAL_GROUPS}


def summarize_initial(rows, *, questions=None, case_ids=None, groups=INITIAL_GROUPS):
    """Missing rows block their fixed domain; explicit ineligible rows do not.

    ``questions`` binds task applicability independently of observed grades.
    Without it, pinned historical rows retain their original question/groups.
    ``report_case_id`` maps an old layout onto its budget-compatible ID slot;
    original source layout identities are not changed.
    """
    dimensions = {group: "A" if group.startswith("A") else "B" if group.startswith("B") else "C" for group in groups}
    rows = list(rows)
    key = lambda row: row.get("report_case_id", row.get("layout_id", "current"))
    cases = list(case_ids) if case_ids is not None else sorted({key(row) for row in rows}, key=str)
    if len(cases) != len(set(cases)):
        raise ValueError("Duplicate initial case denominator")
    headers = {}
    for row in questions if questions is not None else rows:
        header = (row["dimension"], row.get("group", row.get("aggregation_group")))
        if header[1] not in dimensions or dimensions[header[1]] != header[0]:
            raise ValueError("Unknown or inconsistent initial capability group")
        if row["question_id"] in headers and headers[row["question_id"]] != header:
            raise ValueError("Initial question group changed across cases")
        headers[row["question_id"]] = header
    index = {}
    for row in rows:
        identity = key(row), row["question_id"]
        if identity in index or identity[0] not in cases or identity[1] not in headers:
            raise ValueError("Duplicate or out-of-scope initial score row")
        if (row["dimension"], row["group"]) != headers[identity[1]] or type(row.get("eligible")) is not bool:
            raise ValueError("Initial row differs from fixed question domain")
        value = row.get("score")
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1):
            raise ValueError("Initial score must be finite in [0,1]")
        if not row["eligible"] and value is not None:
            raise ValueError("Ineligible initial row cannot carry a score")
        index[identity] = row
    question_values = {}
    for qid, (dimension, group) in headers.items():
        local = [index.get((case, qid)) for case in cases]
        missing = sum(row is None or row["eligible"] and row.get("score") is None for row in local)
        values = [row["score"] for row in local if row is not None and row["eligible"] and row.get("score") is not None]
        status = "missing" if missing or not cases else "available" if values else "not_applicable"
        question_values[qid] = {"dimension": dimension, "group": group, "status": status,
            "score": mean(values) if status == "available" else None,
            "planned_cases": len(cases), "scored_cases": len(values), "missing_cases": missing,
            "ineligible_cases": sum(row is not None and not row["eligible"] for row in local)}
    metrics, status, coverage = {}, {}, {}
    for group in groups:
        local = [value for value in question_values.values() if value["group"] == group]
        values = [value["score"] for value in local if value["status"] == "available"]
        state = "missing" if any(value["status"] == "missing" for value in local) else "available" if values else "not_applicable"
        metrics[group] = mean(values) if state == "available" else None
        status[group] = state
        coverage[group] = {"planned_questions": len(local), "applicable_questions": sum(value["status"] != "not_applicable" for value in local),
                           "missing_questions": sum(value["status"] == "missing" for value in local)}
    for dimension in ("A", "B"):
        members = [group for group in groups if dimensions[group] == dimension]
        state = "missing" if any(status[group] == "missing" for group in members) else "available" if any(status[group] == "available" for group in members) else "not_applicable"
        metrics[dimension] = mean(metrics[group] for group in members if status[group] == "available") if state == "available" else None
        status[dimension] = state
    return {"metrics": metrics, "metric_status": status, "coverage": coverage,
            "questions": question_values, "planned_cases": len(cases)}
