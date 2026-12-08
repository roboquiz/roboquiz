"""Fixed layout/question/group/task means; missing grading blocks official scores."""
from __future__ import annotations

from collections import Counter, defaultdict
import math

from .schema import ContractError, validate_manifest


def _complete_mean(values):
    return sum(values) / len(values) if values and all(v is not None for v in values) else None


def aggregate(manifest, graded_items, *, expected_task_count=25, expected_layouts_per_task=20):
    """Diagnose incomplete contracts explicitly, without redistributing their weight."""
    items = validate_manifest(manifest)
    results = {}
    for row in graded_items:
        if row.get("instance_id") in results:
            raise ContractError("duplicate graded instance_id")
        results[row.get("instance_id")] = row
    declared = {item["instance_id"] for item in items}
    if set(results) - declared:
        raise ContractError("graded result is not in frozen manifest")
    question_rows, task_layouts, task_groups = defaultdict(list), defaultdict(set), defaultdict(set)
    reasons, statuses = [], Counter()
    for item in items:
        task_layouts[item["task_name"]].add(item["layout_id"])
        task_groups[(item["task_name"], item["dimension"])].add(item["aggregation_group"])
        row = results.get(item["instance_id"], {"status": "result_missing", "score": None})
        for key in ("task_name", "layout_id", "question_id", "dimension", "aggregation_group"):
            if key in row and row[key] != item[key]:
                raise ContractError("graded metadata disagrees with contract")
        value = row.get("score")
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1):
            raise ContractError("score must be null or finite in [0,1]")
        status = row.get("status")
        statuses[status] += 1
        eligible = item["eligibility"]["status"] == "eligible"
        if eligible and (status != "scored" or value is None):
            reasons.append({"instance_id": item["instance_id"], "reason": status})
        if item["eligibility"]["status"] == "pending":
            reasons.append({"instance_id": item["instance_id"], "reason": "eligibility_pending"})
        question_rows[(item["task_name"], item["dimension"], item["aggregation_group"], item["question_id"])].append(
            {"layout_id": item["layout_id"], "eligible": eligible, "eligibility": item["eligibility"]["status"],
             "score": value if status == "scored" else None})
    question_scores, group_questions = [], defaultdict(list)
    for (task, dim, group, qid), rows in sorted(question_rows.items()):
        if len(rows) != expected_layouts_per_task or {r["layout_id"] for r in rows} != task_layouts[task]:
            reasons.append({"task_name": task, "question_id": qid,
                "reason": "question_layout_scope_mismatch"})
        eligible = [r for r in rows if r["eligible"]]
        score = _complete_mean([r["score"] for r in eligible])
        if any(r["eligibility"] == "pending" for r in rows):
            score = None
        if len(rows) != expected_layouts_per_task or {r["layout_id"] for r in rows} != task_layouts[task]:
            score = None
        q = {"task_name": task, "dimension": dim, "aggregation_group": group,
            "question_id": qid, "score": score, "eligible_layouts": len(eligible),
            "ineligible_layouts": sum(r["eligibility"] == "ineligible" for r in rows),
            "planned_layouts": len(rows), "scored_layouts": sum(r["score"] is not None for r in eligible)}
        question_scores.append(q)
        group_questions[(task, dim, group)].append(score)
        if not eligible:
            reasons.append({"question_id": qid, "task_name": task, "reason": "wholly_unscorable_planned_question"})
    group_scores, dimension_groups = [], defaultdict(list)
    for (task, dim, group), values in sorted(group_questions.items()):
        score = _complete_mean(values)
        group_scores.append({"task_name": task, "dimension": dim,
            "aggregation_group": group, "score": score, "questions": len(values)})
        dimension_groups[(task, dim)].append(score)
    task_scores, dimension_tasks = [], defaultdict(list)
    for task in sorted(task_layouts):
        row = {"task_name": task, "layouts": len(task_layouts[task])}
        if len(task_layouts[task]) != expected_layouts_per_task:
            reasons.append({"task_name": task, "reason": "layout_count_mismatch"})
        for dim in ("A", "B", "C"):
            row[dim] = _complete_mean(dimension_groups.get((task, dim), []))
            dimension_tasks[dim].append(row[dim])
            if row[dim] is None:
                reasons.append({"task_name": task, "dimension": dim, "reason": "incomplete_task_dimension"})
        row["VQA_project_composite"] = _complete_mean([row[d] for d in ("A", "B", "C")])
        task_scores.append(row)
    if len(task_layouts) != expected_task_count:
        reasons.append({"reason": "task_count_mismatch", "actual": len(task_layouts), "expected": expected_task_count})
    complete = not reasons
    dimensions = {dim: _complete_mean(values) for dim, values in dimension_tasks.items()}
    # Strict complete-scope gate: a partial subset is not an official dimension.
    official = dimensions if complete else {dim: None for dim in ("A", "B", "C")}
    return {"schema": "initial-vqa-formal-aggregate.v1", "official_score_eligible": complete,
        "A": official["A"], "B": official["B"], "C": official["C"],
        "VQA_project_composite": _complete_mean(list(official.values())),
        "project_composite_is_native_metric": False,
        "diagnostic_partial_scope_dimensions": dimensions,
        "task_scores": task_scores, "group_scores": group_scores,
        "question_scores": question_scores, "status_counts": dict(statuses),
        "blocking_reasons": reasons, "scoring_policy": "fixed_equal_layout_question_group_task_means_no_fault_reweighting"}

