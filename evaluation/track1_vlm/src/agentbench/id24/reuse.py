"""Case-level reuse of finished robodojo17 cases for ID24 continuation runs.

User decision (2026-10-25): every model keeps the robodojo17 cases it already
finished and runs only the remaining ID24 cases. DeepSeek/GPT keep their
original task-level selection (``id24.legacy.v1.json``); GLM, MiniMax and Qwen
use this case-level selection. The old formal layout at sorted position k of a
task covers ID24 slot k (layout_id k). Changed tasks are always new.
"""

from __future__ import annotations

from pathlib import Path

from ..storage import read_json

PATH = Path(__file__).parents[1] / "data/id24.reuse.v1.json"
SCHEMA = "agentbench.id24.case-reuse.v1"
CHANGED = {"match_and_pick_from_conveyor", "pack_mixed_objects_into_box_v1", "pour_liquid_into_cup"}
STATUSES = {"success", "failure", "in_flight_assumed_finished"}


def load_reuse(path=PATH):
    value = read_json(path)
    if value.get("schema") != SCHEMA:
        raise ValueError("Unsupported ID24 reuse selection")
    for name, candidate in value["candidates"].items():
        if not candidate.get("continuation_profiles"):
            raise ValueError(f"ID24 reuse candidate {name} has no continuation profile")
        seen = set()
        for row in candidate["rows"]:
            key = row["task_name"], row["slot_index"]
            if (key in seen or row["candidate"] != name or type(row["slot_index"]) is not int
                    or row["slot_index"] not in range(5) or row["task_name"] in CHANGED
                    or row["status"] not in STATUSES or not row.get("attempt_path")):
                raise ValueError(f"Invalid ID24 reuse row for {name}: {key}")
            seen.add(key)
    return value


def candidate_for(reuse, profile):
    """The reuse candidate whose continuation runs use this public model profile."""
    names = [name for name, c in reuse["candidates"].items() if profile in c["continuation_profiles"]]
    if len(names) > 1:
        raise ValueError("A model profile belongs to several ID24 reuse candidates")
    return names[0] if names else None


def reused_case_ids(manifest, reuse, candidate):
    """Cases a reused robodojo17 result still represents (evaluation24 v3:
    not for a reworded or re-membered case)."""
    from .eval24_v3 import reuse_counts_for_case
    rows = {(r["task_name"], r["slot_index"]): r for r in reuse["candidates"][candidate]["rows"]}
    return {c["case_id"] for c in manifest["cases"]
            if (c["task_name"], c["layout_id"]) in rows
            and reuse_counts_for_case(c, rows[(c["task_name"], c["layout_id"])])}


def remaining_cases(manifest, reuse, candidate):
    reused = reused_case_ids(manifest, reuse, candidate)
    return [c for c in manifest["cases"] if c["case_id"] not in reused]
