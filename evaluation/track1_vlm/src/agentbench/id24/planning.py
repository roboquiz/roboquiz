"""Explicit, score-independent dispatch planning for new and budget cohorts."""

from __future__ import annotations

import copy
from collections import Counter
from pathlib import Path

from ..storage import file_sha, fingerprint

LEGACY_SCHEMA = "agentbench.id24.legacy-selection.v1"
PLAN_SCHEMA = "agentbench.id24.dispatch-plan.v1"
LEGACY_ALIASES = {
    "deepseek": "deepseek", "deepseek-flash": "deepseek",
    "deepseek flash": "deepseek", "deepseek-official-flash-high": "deepseek",
    "gpt": "gpt", "gpt-6.1-sol": "gpt", "gpt-6-1-sol": "gpt",
    "codex-gpt-6.1-sol-xhigh": "gpt",
}


def canonical_candidate(candidate):
    if not isinstance(candidate, str) or not candidate.strip():
        raise ValueError("Candidate name is required")
    return LEGACY_ALIASES.get(candidate.strip().lower(), candidate.strip())


def _cases(manifest):
    rows = manifest["cases"]
    ids = [c["case_id"] for c in rows]
    pairs = [(c["task_name"], c["layout_id"]) for c in rows]
    if len(set(ids)) != len(rows) or len(set(pairs)) != len(rows):
        raise ValueError("Duplicate ID24 case identity")
    if len(rows) != 120 or set(Counter(c["task_name"] for c in rows).values()) != {5}:
        raise ValueError("ID24 requires 24 tasks with exactly five cases each")
    return rows


def validate_legacy(selection, *, verify_files=False):
    if selection.get("schema") != LEGACY_SCHEMA:
        raise ValueError("Unsupported legacy selection")
    if selection.get("selection_method") != "frozen_formal_attempts_no_score_selection":
        raise ValueError("Legacy selection must be fixed independently of score")
    seen = set()
    for row in selection["rows"]:
        key = row["candidate"], row["task_name"], row["slot_index"]
        if key in seen or type(row["slot_index"]) is not int or row["slot_index"] not in range(5):
            raise ValueError("Duplicate or invalid legacy coverage slot")
        seen.add(key)
        if row["status"] not in {"success", "failure"}:
            raise ValueError("Unfinished historical episode cannot cover a new slot")
        if row["task_name"] in {
            "match_and_pick_from_conveyor", "pick_from_conveyor_by_image",
            "pack_mixed_objects_into_box_v1", "pour_liquid_into_cup",
        }:
            raise ValueError("Changed task semantics require a new ID24 evaluation")
        for field in ("result_sha256", "layout_sha256"):
            digest = row.get(field)
            if not isinstance(digest, str) or len(digest) != 64:
                raise ValueError("Legacy row lacks original source hashes")
        if not row.get("attempt_path") or not row.get("source_run"):
            raise ValueError("Legacy row lacks exact run/attempt identity")
        if verify_files and file_sha(Path(row["attempt_path"]) / "result.json") != row["result_sha256"]:
            raise ValueError("Historical result changed")
    for ref in selection.get("source_files", []):
        if verify_files and file_sha(ref["path"]) != ref["sha256"]:
            raise ValueError("Frozen historical report changed")
    return selection


def make_plan(manifest, *, candidate, legacy=None, verify_legacy=False):
    """Create the dispatch list; never infer reuse from task names on disk."""
    rows = _cases(manifest)
    candidate = canonical_candidate(candidate)
    if candidate in {"deepseek", "gpt"} and legacy is None:
        raise ValueError("Historical candidates must retain completed cases under the approved budget policy")
    retained = {}
    if legacy is not None:
        validate_legacy(legacy, verify_files=verify_legacy)
        retained = {
            (r["task_name"], r["slot_index"]): r
            for r in legacy["rows"] if r["candidate"] == candidate
        }
        allowed = {(r["task_name"], r["layout_id"]) for r in rows}
        if set(retained) - allowed:
            raise ValueError("Legacy selection contains unknown ID24 coverage slots")
    from .eval24_v3 import reuse_counts_for_case
    planned = []
    for case in rows:
        old = retained.get((case["task_name"], case["layout_id"]))
        if old and not reuse_counts_for_case(case, old):
            # evaluation24 v3 reworded or re-membered this case: the retained
            # robodojo17 result ran other wording/scene, so it is evaluated anew.
            retained.pop((case["task_name"], case["layout_id"]))
            old = None
        row = dict(
            case_id=case["case_id"], task_name=case["task_name"],
            layout_id=case["layout_id"],
            action="retain_legacy" if old else "evaluate_new_id",
            source_protocol="robodojo17-v1" if old else manifest["name"],
            source_case_id=f"{old['task_name']}/{old['layout_id']}" if old else case["case_id"],
            same_layout_verified=False if old else None,
        )
        if old:
            row["legacy"] = copy.deepcopy(old)
            row["reuse_basis"] = "user_approved_budget_compatibility_not_scene_equivalence"
        planned.append(row)
    return dict(
        schema=PLAN_SCHEMA, candidate=candidate,
        scene_manifest_sha256=manifest.get("sha256") or fingerprint(manifest),
        cohort_kind="budget_mixed" if retained else "all_new_id",
        model_profile_required=copy.deepcopy(legacy.get("candidate_models", {}).get(candidate)) if retained else None,
        counts=dict(total=120, retained=len(retained), to_evaluate=120-len(retained)),
        cases=planned,
        model_calls=0, physical_steps=0,
        launch_authorized=False,
        launch_note="A dispatch plan is not a runtime qualification or a model call.",
    )


def run_config_from_plan(plan, *, name, model, machine, scenes):
    """Only pending slots enter a new run; retained episodes cannot be replayed."""
    if plan.get("schema") != PLAN_SCHEMA:
        raise ValueError("Unsupported dispatch plan")
    from ..config import NAME
    if not isinstance(name, str) or not NAME.fullmatch(name):
        raise ValueError("Run name must be a simple identifier")
    tasks = {}
    for row in plan["cases"]:
        if row["action"] == "evaluate_new_id":
            tasks.setdefault(row["task_name"], []).append(row["layout_id"])
        elif row["action"] != "retain_legacy":
            raise ValueError("Unknown dispatch action")
    if not tasks:
        raise ValueError("No pending case; do not start another run")
    return dict(name=name, model=model, machine=machine, scenes=scenes,
                tasks=tasks, gpu=0, allow_shared_gpu=False,
                budgets=dict(max_model_turns=200, max_wall_seconds=14400))
