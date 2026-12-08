"""Fixed-slot C2/C3 leaderboard: slot → scene → task → model, without null drop."""

from __future__ import annotations

import math
from collections import Counter

from . import AGGREGATION_SCHEMA, PROTOCOL, Native16Invalid
from .protocol import planned_slots

_METRICS = ("C2_score", "C3_score")
_UNRESOLVED = {
    "missing_episode",
    "source_infra_error",
    "reached_reference_blocked",
    "ready",
    "pending",
}
_REACHED = {"reached_reference_blocked", "ready", "pending", "scored"}


def _number(value):
    return type(value) in {int, float} and math.isfinite(value) and 0 <= value <= 1


def _mean_complete(values):
    return (
        sum(values) / len(values)
        if values and all(x is not None for x in values)
        else None
    )


def _bounds(values):
    known = sum(value for value in values if value is not None)
    missing = sum(value is None for value in values)
    return {"lower": known / len(values), "upper": (known + missing) / len(values)}


def aggregate_scores(catalogue, slots, *, model_id=None):
    """Require the entire plan; unresolved reached/infra slots block a final total."""
    expected = {slot["slot_id"]: slot for slot in planned_slots(catalogue)}
    records = {}
    for original in slots:
        row = dict(original)
        slot_id = row.get("slot_id")
        if type(slot_id) is not str or slot_id not in expected:
            raise Native16Invalid("aggregation_slot_outside_plan")
        if slot_id in records:
            raise Native16Invalid("aggregation_duplicate_slot")
        if row.get("protocol", PROTOCOL) != PROTOCOL:
            raise Native16Invalid("aggregation_protocol_mismatch")
        plan = expected[slot_id]
        if (
            row.get("task_name") != plan["task_name"]
            or type(row.get("layout_id")) is not int
            or row["layout_id"] != plan["layout_id"]
        ):
            raise Native16Invalid("aggregation_slot_identity_mismatch")
        status = row.get("status")
        if status not in _UNRESOLVED | {"not_reached", "scored"}:
            raise Native16Invalid("aggregation_status_invalid")
        for metric in _METRICS:
            value = row.get(metric)
            if value is not None and not _number(value):
                raise Native16Invalid("aggregation_metric_invalid")
            if status == "not_reached":
                if value not in (None, 0):
                    raise Native16Invalid("aggregation_unreached_score_nonzero")
                row[metric] = 0
            elif status == "scored" and value is None:
                raise Native16Invalid("aggregation_scored_metric_missing")
            elif (
                status in {"missing_episode", "source_infra_error", "ready", "pending"}
                and value is not None
            ):
                raise Native16Invalid("aggregation_unresolved_score_present")
        records[slot_id] = row
    if set(records) != set(expected):
        raise Native16Invalid("aggregation_missing_planned_slots")

    scenes, tasks = [], []
    for task in catalogue["tasks"]:
        name = task.get("task_name", task.get("task"))
        local_scenes = []
        for layout in task["layouts"]:
            rows = [records[item["slot_id"]] for item in layout["slots"]]
            values = {metric: [row.get(metric) for row in rows] for metric in _METRICS}
            metrics = {metric: _mean_complete(values[metric]) for metric in _METRICS}
            scene = {
                "task_name": name,
                "layout_id": layout["layout_id"],
                "planned_slots": len(rows),
                "status": (
                    "complete"
                    if all(row["status"] in {"not_reached", "scored"} for row in rows)
                    else "incomplete"
                ),
                "metrics": metrics,
                "bounds": {metric: _bounds(values[metric]) for metric in _METRICS},
                "status_counts": dict(
                    sorted(Counter(row["status"] for row in rows).items())
                ),
            }
            scenes.append(scene)
            local_scenes.append(scene)
        tasks.append(
            {
                "task_name": name,
                "planned_scenes": len(local_scenes),
                "planned_slots": sum(scene["planned_slots"] for scene in local_scenes),
                "status": (
                    "complete"
                    if all(scene["status"] == "complete" for scene in local_scenes)
                    else "incomplete"
                ),
                "metrics": {
                    metric: _mean_complete(
                        [scene["metrics"][metric] for scene in local_scenes]
                    )
                    for metric in _METRICS
                },
                "bounds": {
                    metric: {
                        bound: sum(
                            scene["bounds"][metric][bound] for scene in local_scenes
                        )
                        / len(local_scenes)
                        for bound in ("lower", "upper")
                    }
                    for metric in _METRICS
                },
            }
        )
    all_rows = list(records.values())
    reached = [row for row in all_rows if row["status"] in _REACHED]
    conditional = {}
    for metric in _METRICS:
        known = [row[metric] for row in reached if row.get(metric) is not None]
        conditional[metric] = sum(known) / len(known) if known else None
    status_counts = Counter(row["status"] for row in all_rows)
    return {
        "schema": AGGREGATION_SCHEMA,
        "protocol": PROTOCOL,
        "model_id": model_id,
        "status": (
            "complete"
            if all(task["status"] == "complete" for task in tasks)
            else "incomplete"
        ),
        "metrics": {
            metric: _mean_complete([task["metrics"][metric] for task in tasks])
            for metric in _METRICS
        },
        "bounds": {
            metric: {
                bound: sum(task["bounds"][metric][bound] for task in tasks) / len(tasks)
                for bound in ("lower", "upper")
            }
            for metric in _METRICS
        },
        "weighting": "fixed slots equally within scene; all planned scenes equally within task; all planned tasks equally within model",
        "missing_slot_policy": "normal unreached=0; source/qualification/delivery unresolved retains denominator and blocks final total",
        "scenes": scenes,
        "tasks": tasks,
        "coverage": {
            "planned_tasks": len(tasks),
            "planned_scenes": len(scenes),
            "planned_slots": len(expected),
            "reached_slots": len(reached),
            "reached_fraction": len(reached) / len(expected),
            "not_reached_slots": status_counts["not_reached"],
            "scored_slots": status_counts["scored"],
            "unresolved_slots": sum(status_counts[status] for status in _UNRESOLVED),
            "status_counts": dict(sorted(status_counts.items())),
            "known_score_counts": {
                metric: sum(row.get(metric) is not None for row in all_rows)
                for metric in _METRICS
            },
        },
        "conditional": {
            "description": "diagnostic slot micro-average among reached slots with a known score; not the fixed-denominator leaderboard",
            "metrics": conditional,
            "scored_reached_counts": {
                metric: sum(row.get(metric) is not None for row in reached)
                for metric in _METRICS
            },
        },
    }
