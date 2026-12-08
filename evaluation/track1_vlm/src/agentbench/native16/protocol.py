"""Packaged, source-pinned 16-task milestone catalogue and strict JSON helpers."""

from __future__ import annotations

import json
import math
from importlib.resources import files
from pathlib import Path

from . import CATALOGUE_SCHEMA, PROTOCOL, Native16Invalid


def finite_json(value):
    if value is None or type(value) in {str, bool, int}:
        return True
    if type(value) is float:
        return math.isfinite(value)
    if type(value) is list:
        return all(finite_json(item) for item in value)
    if type(value) is dict:
        return all(
            type(key) is str and finite_json(item) for key, item in value.items()
        )
    return False


def strict_json_loads(text):
    """Read a whole JSON response without repairs, key loss or NaN coercion."""

    def pairs(items):
        value = {}
        for key, item in items:
            if key in value:
                raise Native16Invalid("duplicate_json_object_key")
            value[key] = item
        return value

    def constant(_value):
        raise Native16Invalid("non_finite_json_number")

    if type(text) is not str:
        raise Native16Invalid("non_text_json_response")
    try:
        value = json.loads(text, object_pairs_hook=pairs, parse_constant=constant)
        if not finite_json(value):
            raise Native16Invalid("non_finite_json_number")
    except Native16Invalid:
        raise
    except (ValueError, UnicodeError):
        raise Native16Invalid("malformed_json") from None
    except RecursionError:
        raise Native16Invalid("json_nesting_too_deep") from None
    return value


def same_json(left, right):
    """JSON equality treats booleans separately from numeric values."""
    if type(left) is bool or type(right) is bool:
        return type(left) is type(right) and left == right
    if type(left) in {int, float} and type(right) in {int, float}:
        return left == right
    if type(left) is not type(right):
        return False
    if type(left) is dict:
        return set(left) == set(right) and all(
            same_json(left[key], right[key]) for key in left
        )
    if type(left) is list:
        return len(left) == len(right) and all(
            same_json(a, b) for a, b in zip(left, right)
        )
    return left == right


def task_spec(catalogue, task_name):
    """Task IDs are exact: in particular push_T is not lowercased."""
    for task in catalogue["tasks"]:
        if task.get("task_name", task.get("task")) == task_name:
            return task
    raise Native16Invalid(f"unknown_task:{task_name}")


def layout_spec(task, layout_id):
    if type(layout_id) is not int:
        raise Native16Invalid("layout_id_not_integer")
    for layout in task["layouts"]:
        if layout["layout_id"] == layout_id:
            return layout
    raise Native16Invalid(f"unknown_layout:{layout_id}")


def planned_slots(catalogue):
    """Yield the fixed denominator; never derive it from observed episodes."""
    for task in catalogue["tasks"]:
        name = task.get("task_name", task.get("task"))
        for layout in task["layouts"]:
            for slot in layout["slots"]:
                yield {**slot, "task_name": name, "layout_id": layout["layout_id"]}


def _validate_catalogue(catalogue):
    if type(catalogue) is not dict or catalogue.get("protocol") != PROTOCOL:
        raise Native16Invalid("catalogue_protocol_mismatch")
    if catalogue.get("schema") != CATALOGUE_SCHEMA:
        raise Native16Invalid("catalogue_schema_mismatch")
    tasks = catalogue.get("tasks")
    if type(tasks) is not list or not tasks:
        raise Native16Invalid("catalogue_tasks_missing")
    names, identities, scene_count = set(), set(), 0
    for task in tasks:
        name = task.get("task_name", task.get("task"))
        if type(name) is not str or not name or name in names:
            raise Native16Invalid("catalogue_task_invalid_or_duplicate")
        names.add(name)
        stage_ids = [item["stage_id"] for item in task["stage_catalogue"]]
        if len(stage_ids) != len(set(stage_ids)):
            raise Native16Invalid("catalogue_stage_duplicate")
        layouts = task.get("layouts", [])
        seen_layouts = set()
        for layout in layouts:
            layout_id = layout.get("layout_id")
            if type(layout_id) is not int or layout_id in seen_layouts:
                raise Native16Invalid("catalogue_layout_invalid_or_duplicate")
            seen_layouts.add(layout_id)
            scene_count += 1
            slots = layout.get("slots", [])
            if len(slots) != layout.get("planned_slot_count") or not slots:
                raise Native16Invalid("catalogue_slot_count_mismatch")
            if layout.get("public_stage_ids") != [slot["stage_id"] for slot in slots]:
                raise Native16Invalid("catalogue_layout_stages_mismatch")
            for slot in slots:
                expected = f"{name}/{layout_id}/{slot['stage_id']}"
                if (
                    slot.get("slot_id") != expected
                    or expected in identities
                    or slot["stage_id"] not in stage_ids
                ):
                    raise Native16Invalid("catalogue_slot_invalid_or_duplicate")
                identities.add(expected)
    if catalogue.get("counts") != {
        "tasks": len(tasks),
        "scenes": scene_count,
        "planned_slots": len(identities),
    }:
        raise Native16Invalid("catalogue_total_count_mismatch")
    return catalogue


def load_catalogue(path=None):
    """Load package data without depending on a source checkout or review docs."""
    raw = (
        Path(path).read_text(encoding="utf-8")
        if path is not None
        else files("agentbench").joinpath("data/native16.v1.json").read_text("utf-8")
    )
    return _validate_catalogue(strict_json_loads(raw))
