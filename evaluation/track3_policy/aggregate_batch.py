"""Aggregate RoboDojo per-ID metrics into task and model summaries.

Usage: python aggregate_robodojo_batch.py BATCH_ROOT
The batch must contain id-cases.json and rank-*/TASK/episode_*/episode-result.json.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from collections import Counter
from pathlib import Path
from statistics import mean


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def average(values):
    valid = [float(value) for value in values if finite(value)]
    return mean(valid) if valid else None


def ratio(numerator: int, denominator: int):
    return numerator / denominator if denominator else None


def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                     prefix=path.name + ".", suffix=".tmp", delete=False) as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        temporary = Path(stream.name)
    os.replace(temporary, path)


def local_subtasks(metrics_dir: Path):
    files = list(metrics_dir.glob("*.actions.jsonl"))
    if len(files) != 1:
        return None
    catalogs = set()
    completed = set()
    active = set()
    lost_after_completed = set()
    for line in files[0].read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        kind = row.get("kind")
        if kind == "subtask_catalog":
            catalogs.add(row["id"])
        elif kind == "subtask":
            name = row.get("subtask")
            if row.get("event") == "completed":
                completed.add(name)
                active.add(name)
            elif row.get("event") == "lost":
                if name in completed:
                    lost_after_completed.add(name)
                active.discard(name)
    completed &= catalogs
    active &= catalogs
    lost_after_completed &= catalogs
    return {
        "registered_count": len(catalogs),
        "completed_once_count": len(completed),
        "active_at_end_count": len(active),
        "lost_after_completed_count": len(lost_after_completed),
        "dropped_by_end_count": len(completed - active),
        "completed_once_rate": ratio(len(completed), len(catalogs)),
        "active_at_end_rate": ratio(len(active), len(catalogs)),
        "drop_after_success_rate": ratio(len(completed - active), len(catalogs)),
        "completed_goal_retention": ratio(len(active), len(completed)),
    }


def read_episode(root: Path, task: str, episode: str):
    matches = list(root.glob(f"rank-*/{task}/{episode}/episode-result.json"))
    if len(matches) != 1:
        return {"task": task, "episode": episode, "status": "missing_or_duplicate",
                "error": f"expected one episode-result.json, found {len(matches)}"}
    result_file = matches[0]
    result = load(result_file)
    row = {"task": task, "episode": episode, "layout_id": result.get("layout_id"),
           "status": result.get("status"), "official_success_rate": None,
           "task_score": None, "metrics_available": False}
    if result.get("status") != "completed":
        return row
    run_file = result_file.parent / "run-result.json"
    if not run_file.is_file():
        row["status"] = "missing_run_result"
        return row
    run = load(run_file)
    official_paths = run.get("official_paths") or []
    metric_paths = run.get("metrics_paths") or []
    if len(official_paths) != 1 or len(metric_paths) != 1:
        row["status"] = "missing_or_ambiguous_official_metrics"
        return row
    official_file = result_file.parent / official_paths[0]
    metric_file = result_file.parent / metric_paths[0]
    if not official_file.is_file() or not metric_file.is_file():
        row["status"] = "missing_official_or_metrics_file"
        return row
    metrics = load(metric_file)
    aggregate = metrics.get("aggregate") or {}
    if not metrics.get("official_task_result", {}).get("available") or not metrics.get("episodes"):
        row["status"] = "incomplete_metrics"
        return row
    episode_metrics = metrics["episodes"][0]
    efficiency = episode_metrics.get("efficiency") or {}
    selection = episode_metrics.get("selection") or {}
    row.update({
        "official_success_rate": result.get("official_success_rate"),
        "task_score": result.get("official_score"),
        "metrics_available": True,
        "metrics_file": str(metric_file.relative_to(root)),
        "first_selection_correct": selection.get("first_selection_correct"),
        "first_selection_evaluable_count": aggregate.get("first_selection_evaluable_episodes", 0),
        "all_selection_correct_count": aggregate.get("sequential_correct_count", 0),
        "all_selection_evaluable_count": aggregate.get("sequential_evaluable_count", 0),
        "established_grasp_count": aggregate.get("established_grasp_count", 0),
        "grasp_invalid_count": aggregate.get("grasp_invalid_count", 0),
        "release_count": aggregate.get("release_count", 0),
        "drop_count": aggregate.get("drop_count", 0),
        "sparc_mean": aggregate.get("sparc_mean"),
        "end_displacement_mean_m": aggregate.get("end_displacement_mean_m"),
        "path_length_sum_m": aggregate.get("path_length_sum_m"),
        "time_to_success_s": efficiency.get("time_to_success_s"),
        "path_efficiency": efficiency.get("path_efficiency"),
        "time_efficiency": efficiency.get("time_efficiency"),
        "stage_transition_correct_count": aggregate.get("reasonable_transition_count", 0),
        "stage_transition_denominator": aggregate.get("stage_transition_denominator", 0),
        "local_subtasks": local_subtasks(metric_file.parent),
    })
    return row


def summarize_task(task: str, rows: list[dict]):
    valid = [row for row in rows if row.get("metrics_available")]
    counts = Counter(row["status"] for row in rows)
    totals = Counter()
    for row in valid:
        for key in ("all_selection_correct_count", "all_selection_evaluable_count",
                    "established_grasp_count", "grasp_invalid_count", "release_count",
                    "drop_count", "stage_transition_correct_count", "stage_transition_denominator"):
            totals[key] += row.get(key) or 0
        local = row.get("local_subtasks") or {}
        for key in ("registered_count", "completed_once_count", "active_at_end_count",
                    "lost_after_completed_count", "dropped_by_end_count"):
            totals["local_" + key] += local.get(key) or 0
    first = [row for row in valid if row.get("first_selection_evaluable_count")]
    success = sum(row.get("official_success_rate") == 1 for row in valid)
    release_drop = totals["release_count"] + totals["drop_count"]
    grasp_total = totals["established_grasp_count"] + totals["grasp_invalid_count"]
    registered = totals["local_registered_count"]
    once = totals["local_completed_once_count"]
    active = totals["local_active_at_end_count"]
    aggregate = {
        "task_success_rate": ratio(success, len(valid)),
        "task_success_count": success,
        "task_score": average(row.get("task_score") for row in valid),
        "first_selection_accuracy": ratio(sum(row["first_selection_correct"] is True for row in first), len(first)),
        "all_selection_accuracy": ratio(totals["all_selection_correct_count"], totals["all_selection_evaluable_count"]),
        "grasp_stability": ratio(totals["established_grasp_count"], grasp_total),
        "drop_rate": ratio(totals["drop_count"], release_drop),
        "local_success_once": ratio(once, registered),
        "local_success_at_end": ratio(active, registered),
        "drop_after_success": ratio(totals["local_dropped_by_end_count"], registered),
        "completed_goal_retention": ratio(active, once),
        "sparc_mean": average(row.get("sparc_mean") for row in valid),
        "end_displacement_mean_m": average(row.get("end_displacement_mean_m") for row in valid),
        "path_length_sum_m": sum(row["path_length_sum_m"] for row in valid if finite(row.get("path_length_sum_m"))),
        "path_length_mean_m": average(row.get("path_length_sum_m") for row in valid),
        "time_to_success_s": average(row.get("time_to_success_s") for row in valid),
        "path_efficiency_mean": average(row.get("path_efficiency") for row in valid),
        "time_efficiency_mean": average(row.get("time_efficiency") for row in valid),
        "stage_transition_accuracy": ratio(totals["stage_transition_correct_count"], totals["stage_transition_denominator"]),
    }
    return {"schema_version": 1, "task": task, "expected_episode_count": len(rows),
            "valid_episode_count": len(valid), "incomplete_episode_count": len(rows) - len(valid),
            "status_counts": dict(counts), "metric_denominators": dict(totals),
            "first_selection_evaluable_episode_count": len(first),
            "efficiency_evaluable_episode_count": sum(finite(row.get("path_efficiency")) and finite(row.get("time_efficiency")) for row in valid),
            "aggregate": aggregate, "episodes": rows}


def aggregate_batch(root: Path):
    plan = load(root / "id-cases.json")["tasks"]
    output = root / "summary"
    tasks = {}
    for task, cases in sorted(plan.items()):
        rows = [read_episode(root, task, case["episode"]) for case in cases]
        summary = summarize_task(task, rows)
        tasks[task] = summary
        write_json(output / f"{task}.json", summary)
    rates = [summary["aggregate"]["task_success_rate"] for summary in tasks.values()]
    models = set()
    for summary in tasks.values():
        for row in summary["episodes"]:
            metric_path = row.get("metrics_file")
            if not metric_path:
                continue
            parts = Path(metric_path).parts
            if "RoboDojo" in parts:
                index = parts.index("RoboDojo")
                if index + 2 < len(parts):
                    models.add(parts[index + 2])
    if len(models) != 1:
        raise ValueError(f"expected exactly one model in batch, found {sorted(models)}")
    overall = {
        "schema_version": 1, "model": next(iter(models)), "task_count": len(tasks),
        "expected_episode_count": sum(x["expected_episode_count"] for x in tasks.values()),
        "valid_episode_count": sum(x["valid_episode_count"] for x in tasks.values()),
        "incomplete_episode_count": sum(x["incomplete_episode_count"] for x in tasks.values()),
        "task_success_rate_macro_mean": average(rates),
        "task_success_rate_macro_denominator": sum(finite(rate) for rate in rates),
        "task_success_rate_definition": "arithmetic mean of per-task official success rates over valid episodes",
        "task_summaries": {task: f"{task}.json" for task in tasks},
        "task_success_rates": {task: summary["aggregate"]["task_success_rate"] for task, summary in tasks.items()},
    }
    write_json(output / "overall.json", overall)
    write_json(output / "summary.json", {"overall": overall, "tasks": {task: value["aggregate"] for task, value in tasks.items()}})
    return overall


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("batch_root", type=Path)
    args = parser.parse_args()
    print(json.dumps(aggregate_batch(args.batch_root.resolve()), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
