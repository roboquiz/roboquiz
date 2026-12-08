"""Resolve the explicitly selected IDs against the current read-only catalog."""

from __future__ import annotations

from pathlib import Path
from .contracts import ROBODOJO_EVAL, Case
from .storage import file_sha, read_json

# RoboDojo's own evaluation scenes live in
# <native_root>/Assets/Eval_Layout/RoboDojo/<config>/<eval_seed>/<task>_<index>.json.
# Run configs name them with IDs EVAL_ID_BASE + EVAL_SEED_STRIDE * eval_seed + index
# (e.g. 100003 = eval seed 0, index 3), which never collide with our ID layouts.
EVAL_ID_BASE = 100000
EVAL_SEED_STRIDE = 1000
EVAL_CONFIG = "arx_x5"
EVAL_SIM = Path(__file__).parent / "data/robodojo_eval_sim.v1.json"


def is_robodojo_eval_id(layout_id: int) -> bool:
    return layout_id >= EVAL_ID_BASE


def robodojo_eval_id(eval_seed: int, index: int) -> int:
    if not 0 <= index < EVAL_SEED_STRIDE or eval_seed < 0:
        raise ValueError("RoboDojo eval seed/index out of range")
    return EVAL_ID_BASE + EVAL_SEED_STRIDE * eval_seed + index


# e²RUA RSI: further RoboDojo tasks, same per-task rule (see that file's purpose/source).
EVAL_SIM_RSI = Path(__file__).parent / "data/robodojo_eval_sim.e2rua-rsi.v1.json"


def robodojo_eval_sim(task_name: str, path: Path = EVAL_SIM, *, rsi_fallback: bool = True) -> dict:
    """Per-task simulator settings for eval scenes (same as the curated episodes)."""
    tasks = read_json(path)["tasks"]
    if task_name not in tasks and rsi_fallback and path == EVAL_SIM and EVAL_SIM_RSI.is_file():
        tasks = read_json(EVAL_SIM_RSI)["tasks"]
    if task_name not in tasks:
        raise ValueError(f"No eval-scene simulator settings for {task_name}")
    return dict(tasks[task_name])


def robodojo_eval_case(native_root: Path, task_name: str, layout_id: int) -> Case:
    """One RoboDojo eval scene; the layout file itself is the scene record."""
    if not is_robodojo_eval_id(layout_id):
        raise ValueError(f"{layout_id} is not a RoboDojo eval scene ID")
    eval_seed, index = divmod(layout_id - EVAL_ID_BASE, EVAL_SEED_STRIDE)
    directory = Path(native_root) / "Assets/Eval_Layout/RoboDojo" / EVAL_CONFIG / str(eval_seed)
    path = directory / f"{task_name}_{index}.json"
    if not path.is_file():
        raise ValueError(f"RoboDojo eval layout missing: {path}")
    digest = file_sha(path)
    return Case(
        task_name,
        layout_id,
        f"robodojo-eval:{EVAL_CONFIG}:{eval_seed}:{task_name}_{index}",
        index,
        directory,
        digest,
        digest,
        source=ROBODOJO_EVAL,
        native_seed=index,
        eval_seed=eval_seed,
    )


def load_cases(source: Path, selection: Path) -> list[Case]:
    source = Path(source).resolve(strict=True)
    chosen = read_json(selection)
    catalog = read_json(source / "catalog.indomain.json")
    if catalog.get("dataset_split") != "indomain":
        raise ValueError("Expected the explicit in-domain catalog")
    rows = catalog["episodes"]
    indexed = {row["episode_id"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("Duplicate episode IDs in catalog")
    cases = []
    for selected in chosen["episodes"]:
        row = indexed[selected["episode_id"]]
        if (
            row["task_name"] != selected["task_name"]
            or row["episode_index"] != selected["episode_index"]
            or row["manifest_sha256"] != selected["manifest_sha256"]
            or row.get("dataset_split") != "indomain"
        ):
            raise ValueError("Selected episode identity changed")
        manifest_path = (source / row["manifest"]).resolve(strict=True)
        if not manifest_path.is_relative_to(source):
            raise ValueError("Catalog path escaped the dataset root")
        if file_sha(manifest_path) != row["manifest_sha256"]:
            raise ValueError("Episode manifest checksum mismatch")
        manifest = read_json(manifest_path)
        layout = manifest_path.parent / "layout.json"
        if file_sha(layout) != manifest["layout_sha256"]:
            raise ValueError("Layout checksum mismatch")
        if (
            manifest["episode_id"] != row["episode_id"]
            or manifest["task_name"] != row["task_name"]
        ):
            raise ValueError("Manifest and catalog identity disagree")
        cases.append(
            Case(
                row["task_name"],
                row["episode_index"],
                row["episode_id"],
                row["scene_seed"],
                manifest_path.parent,
                row["manifest_sha256"],
                manifest["layout_sha256"],
            )
        )
    if len({case.key for case in cases}) != len(cases):
        raise ValueError("Duplicate selected task/layout")
    if len(cases) != chosen["episode_count"]:
        raise ValueError("Selected scope size changed")
    return cases
