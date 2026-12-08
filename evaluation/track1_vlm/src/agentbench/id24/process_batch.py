"""Run-level ID24 C2/C3: build, ask and score every applicable sealed episode.

This wraps the per-case ``process-vqa build/ask/score`` steps for one run
directory, matching the legacy ``process-vqa build --run`` workflow. Each case
keeps its own sealed bundle, campaign and score directory under ``output``:

    bundles/<task>/<layout>/   campaigns/<task>/<layout>/   scores/<task>/<layout>/

Re-running resumes: sealed bundles and scores are verified, never rebuilt, and
an existing campaign is resumed without re-asking a saved first answer. Scores
are written only once every eligible question has a saved first answer.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from ..datapaths import contract
from ..native16 import Native16Invalid
from ..storage import read_json
from .manifest import load_manifest
from .process import build_process_catalog
from .process_archive import build_id24_episode, validate_id24_bundle
from .process_qa import run_id24_campaign
from .process_scoring import score_id24_campaign, verify_id24_scores
from .reporting import _select_attempt

INDEX_SCHEMA = "agentbench.id24.process-batch-index.v1"
ERRORS = (Native16Invalid, ValueError, RuntimeError, OSError, KeyError, TypeError)


def _run_cases(run, manifest):
    config = read_json(run / "run.json")["config"]
    wanted = {(c["task_name"], c["layout_id"]) for c in config["cases"]}
    return [c for c in manifest["cases"] if (c["task_name"], c["layout_id"]) in wanted]


def _sealed_status(attempt):
    if not (attempt / "result.json").is_file() or not (attempt / "manifest.json").is_file():
        return None
    return read_json(attempt / "result.json").get("status")


def process_scores_dirs(root):
    """Score directories written by ``process_run`` under one output root."""
    root = Path(root).resolve(strict=True)
    return sorted(p for p in (root / "scores").glob("*/*") if (p / "summary.json").is_file())


def process_run(run, output, *, manifest=None, max_calls=None):
    """Advance C2/C3 for every applicable case of ``run``; return the index."""
    if max_calls is not None and (type(max_calls) is not int or max_calls < 0):
        raise ValueError("max_calls must be a nonnegative integer")
    run = Path(run).resolve(strict=True)
    output = Path(output).resolve()
    if output.is_relative_to(run) or run.is_relative_to(output):
        raise ValueError("process output must be outside the source run")
    manifest = manifest or load_manifest(contract("scenes/unibench-id24-v1.json"))
    output.mkdir(parents=True, exist_ok=True)
    calls, rows = 0, []
    for case in _run_cases(run, manifest):
        row = {"case_id": case["case_id"], "task_name": case["task_name"], "layout_id": case["layout_id"]}
        rows.append(row)
        if not build_process_catalog(case)["applicable"]:
            row["status"] = "not_applicable"
            continue
        selected = _select_attempt(case, [{"root": run}])
        if selected is None:
            row["status"] = "episode_not_run"
            continue
        attempt = selected[1].resolve()
        row["attempt"] = str(attempt)
        if _sealed_status(attempt) not in {"success", "failure"}:
            row["status"] = "episode_pending"
            continue
        part = Path(case["task_name"]) / str(case["layout_id"])
        bundle, campaign, scores = (output / kind / part for kind in ("bundles", "campaigns", "scores"))
        try:
            if bundle.exists():
                validate_id24_bundle(bundle)
                if Path(read_json(bundle / "bundle.json")["source_episode"]).resolve() != attempt:
                    raise ValueError("existing bundle belongs to a different attempt")
            else:
                bundle.parent.mkdir(parents=True, exist_ok=True)
                build_id24_episode(attempt, case, bundle, source_run=run)
            row["bundle"] = str(bundle)
            if scores.exists():
                summary = verify_id24_scores(scores)
            else:
                remaining = None if max_calls is None else max_calls - calls
                campaign.parent.mkdir(parents=True, exist_ok=True)
                state = run_id24_campaign(bundle, campaign, resume=campaign.exists(), max_calls=remaining)
                calls += state.get("model_calls_this_invocation") or 0
                row["campaign"] = str(campaign)
                if state.get("status") != "complete":
                    # Uncertain or unsent first answers stay pending; never rescored.
                    row.update(status="answers_pending", campaign_status=state.get("status"),
                               pending_questions=state.get("pending_questions"))
                    continue
                scores.parent.mkdir(parents=True, exist_ok=True)
                summary = score_id24_campaign(bundle, campaign, scores)
            row.update(status="scored", scores=str(scores), episode_id=summary["episode_id"])
        except ERRORS as error:
            row.update(status="error", reason=f"{type(error).__name__}: {error}")
    counts = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    index = {"schema": INDEX_SCHEMA, "source_run": str(run), "output": str(output),
             "counts": counts, "model_calls_this_invocation": calls, "max_calls": max_calls,
             "complete": all(r["status"] in {"scored", "not_applicable"} for r in rows), "cases": rows}
    # The index is a derived listing; the sealed per-case directories are evidence.
    temporary = output / ".index.json.tmp"
    temporary.write_text(json.dumps(index, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, output / "index.json")
    return index
