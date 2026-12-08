"""Frozen scene sets: the fixed layouts every model is evaluated on.

A scene set lists, per task, the layouts chosen once for evaluation together
with the manifest and layout hashes recorded when they were frozen. Run
configs that name a scene set may only contain those layouts, and the runner
refuses to start when a layout's files no longer match the frozen hashes, so
every model sees the same scenes.
"""

from __future__ import annotations

from pathlib import Path

from .storage import file_sha, read_json

SCHEMA = "agentbench.frozen-scenes.v1"


class SceneSetError(ValueError):
    """A run does not match its frozen scene set."""


def load_scene_set(path) -> dict:
    path = Path(path)
    value = read_json(path)
    if value.get("schema") == "agentbench.id24.scenes.v1":
        from .id24.manifest import load_manifest

        return load_manifest(path)
    if value.get("schema") != SCHEMA:
        raise SceneSetError(f"{path} is not a frozen scene set")
    tasks = value.get("tasks")
    if not isinstance(tasks, dict) or not tasks:
        raise SceneSetError(f"{path} lists no tasks")
    for task, rows in tasks.items():
        ids = [row.get("layout_id") for row in rows if isinstance(row, dict)]
        if (
            len(ids) != len(rows)
            or not all(type(i) is int for i in ids)
            or len(set(ids)) != len(ids)
        ):
            raise SceneSetError(f"{path}: bad layout list for {task}")
        for row in rows:
            for key in ("manifest_sha256", "layout_sha256"):
                if not isinstance(row.get(key), str) or len(row[key]) != 64:
                    raise SceneSetError(f"{path}: {task}/{row['layout_id']} lacks {key}")
    return dict(value, sha256=file_sha(path))


def frozen_pairs(scene_set: dict) -> set[tuple[str, int]]:
    if scene_set.get("schema") == "agentbench.id24.scenes.v1":
        return {(row["task_name"], row["layout_id"]) for row in scene_set["cases"]}
    return {
        (task, row["layout_id"])
        for task, rows in scene_set["tasks"].items()
        for row in rows
    }


def check_membership(scene_set: dict, cases) -> None:
    """Every (task, layout) of a run config must belong to the frozen set."""
    extra = sorted(set(cases) - frozen_pairs(scene_set))
    if extra:
        listed = ", ".join(f"{task}/{layout}" for task, layout in extra)
        raise SceneSetError(f"Layouts outside the frozen scene set: {listed}")


def check_cases(scene_set: dict, cases) -> None:
    """Resolved cases must still have the frozen manifest and layout hashes."""
    if scene_set.get("schema") == "agentbench.id24.scenes.v1":
        from .id24.manifest import canonical_sha, resolve_cases

        frozen = {(r["task_name"], r["layout_id"]): r for r in scene_set["cases"]}
        expected = {(c.task_name, c.layout_id): c for c in resolve_cases(scene_set)}
        for case in cases:
            row = frozen.get((case.task_name, case.layout_id))
            if case.source != "unibench_id24" or row is None or (
                case.id24_record is None or canonical_sha(case.id24_record) != canonical_sha(row)
            ) or case != expected.get((case.task_name, case.layout_id)):
                raise SceneSetError("ID24 resolved identity differs from frozen manifest")
        return
    frozen = {
        (task, row["layout_id"]): row
        for task, rows in scene_set["tasks"].items()
        for row in rows
    }
    changed = []
    for case in cases:
        row = frozen.get((case.task_name, case.layout_id))
        if row is None:
            changed.append(f"{case.task_name}/{case.layout_id} (not frozen)")
        elif (case.manifest_sha256, case.layout_sha256) != (
            row["manifest_sha256"],
            row["layout_sha256"],
        ):
            changed.append(f"{case.task_name}/{case.layout_id} (files changed)")
    if changed:
        raise SceneSetError("Frozen scenes do not match: " + ", ".join(changed))
