"""Summaries for one run directory: per task and overall.

Execution: success rate over success+failure episodes (infra_error episodes
are counted separately), mean native progress score, end-reason counts.
Initial VQA follows the fixed hierarchy: each question is averaged over
layouts with equal weight, questions over their capability subgroup,
subgroups over A/B/C; the overall value weights tasks equally. Each layout
uses its latest attempt.
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from statistics import mean

from .storage import read_json, utc

# Tasks removed from scoring for every model (user, 2026-10-21). Their episodes
# stay on disk and are listed under "excluded_tasks" in every summary.
SCORING_SCOPE = json.loads(
    (Path(__file__).parent / "data/scoring_scope.v1.json").read_text()
)

COLUMNS = (
    "task",
    "layouts",
    "success",
    "failure",
    "infra_error",
    "success_rate",
    "mean_progress",
    "A",
    "B",
    "C",
    "vqa_composite",
    "format_valid_rate",
    "model_requests",
    "prompt_tokens",
    "completion_tokens",
    "mean_elapsed_seconds",
)


def _mean(values):
    values = [v for v in values if v is not None]
    return mean(values) if values else None


def latest_results(run_dir: Path) -> list[tuple[Path, dict]]:
    rows = []
    for layout_dir in sorted(Path(run_dir).glob("episodes/*/*")):
        for attempt in sorted(layout_dir.glob("attempt_*"), reverse=True):
            path = attempt / "result.json"
            if path.is_file():
                rows.append((attempt, read_json(path)))
                break
    return rows


def _graded_items(attempt: Path):
    graded_path = attempt / "initial/graded.json"
    manifest_path = attempt / "private/grading_manifest.json"
    if not graded_path.is_file() or not manifest_path.is_file():
        return []
    items = {i["instance_id"]: i for i in read_json(manifest_path)["items"]}
    out = []
    for row in read_json(graded_path)["items"]:
        item = items.get(row["instance_id"], {})
        out.append(
            dict(
                question_id=item.get("question_id"),
                dimension=item.get("dimension"),
                group=item.get("aggregation_group") or item.get("dimension"),
                status=row["status"],
                score=row.get("score") if row["status"] == "scored" else None,
                format_compliant=row.get("format_compliant"),
            )
        )
    return out


def task_vqa(rows) -> dict:
    """rows: graded rows of one task across layouts."""
    by_question: dict[tuple, list[float]] = {}
    for row in rows:
        if row["score"] is not None:
            by_question.setdefault(
                (row["dimension"], row["group"], row["question_id"]), []
            ).append(row["score"])
    groups: dict[str, dict[str, list[float]]] = {}
    for (dimension, group, _), scores in by_question.items():
        groups.setdefault(dimension, {}).setdefault(group, []).append(mean(scores))
    dims = {d: mean(mean(v) for v in sub.values()) for d, sub in groups.items()}
    scored = [r for r in rows if r["score"] is not None]
    return dict(
        A=dims.get("A"),
        B=dims.get("B"),
        C=dims.get("C"),
        vqa_composite=mean(dims[d] for d in "ABC") if set("ABC") <= set(dims) else None,
        format_valid_rate=(
            sum(bool(r["format_compliant"]) for r in scored) / len(scored)
            if scored
            else None
        ),
        vqa_status_counts={
            s: sum(r["status"] == s for r in rows)
            for s in sorted({r["status"] for r in rows})
        },
    )


def summarize(run_dir: Path, *, graded_rows=None, scope=None) -> dict:
    """``graded_rows`` maps an attempt directory to offline-regraded rows (same
    keys as _graded_items); without it the run's own grades are used. Tasks
    in the scoring scope's exclusion list are reported separately."""
    run_dir = Path(run_dir)
    scope = SCORING_SCOPE if scope is None else scope
    excluded = scope.get("excluded_tasks", {})
    tasks: dict[str, list[tuple[Path, dict]]] = {}
    for attempt, result in latest_results(run_dir):
        tasks.setdefault(result["task_name"], []).append((attempt, result))

    def rows_of(attempt):
        if graded_rows is not None:
            return graded_rows.get(str(attempt), [])
        return _graded_items(attempt)

    excluded_rows = [
        dict(task=task, layouts=len(episodes), reason=excluded[task])
        for task, episodes in sorted(tasks.items())
        if task in excluded
    ]
    task_rows = []
    for task, episodes in sorted(tasks.items()):
        if task in excluded:
            continue
        decided = [r for _, r in episodes if r["status"] in ("success", "failure")]
        reasons: dict[str, int] = {}
        for _, result in episodes:
            reasons[result["end_reason"]] = reasons.get(result["end_reason"], 0) + 1
        usage = [((r.get("agent") or {}).get("token_usage") or {}) for _, r in episodes]
        row = dict(
            task=task,
            layouts=len(episodes),
            success=sum(r["status"] == "success" for r in decided),
            failure=sum(r["status"] == "failure" for r in decided),
            infra_error=sum(r["status"] == "infra_error" for _, r in episodes),
            success_rate=(
                (sum(r["status"] == "success" for r in decided) / len(decided))
                if decided
                else None
            ),
            mean_progress=(
                _mean([r.get("progress_score") or 0.0 for r in decided])
                if decided
                else None
            ),
            model_requests=sum(
                ((r.get("agent") or {}).get("model_calls") or 0) for _, r in episodes
            ),
            prompt_tokens=sum(u.get("prompt_tokens", 0) for u in usage),
            completion_tokens=sum(u.get("completion_tokens", 0) for u in usage),
            mean_elapsed_seconds=_mean([r.get("elapsed_seconds") for _, r in episodes]),
            end_reasons=reasons,
            **task_vqa([row for attempt, _ in episodes for row in rows_of(attempt)]),
        )
        task_rows.append(row)
    overall = dict(
        task="ALL",
        layouts=sum(r["layouts"] for r in task_rows),
        success=sum(r["success"] for r in task_rows),
        failure=sum(r["failure"] for r in task_rows),
        infra_error=sum(r["infra_error"] for r in task_rows),
        model_requests=sum(r["model_requests"] for r in task_rows),
        prompt_tokens=sum(r["prompt_tokens"] for r in task_rows),
        completion_tokens=sum(r["completion_tokens"] for r in task_rows),
        mean_elapsed_seconds=_mean([r["mean_elapsed_seconds"] for r in task_rows]),
        **{
            key: _mean([r[key] for r in task_rows])
            for key in (
                "success_rate",
                "mean_progress",
                "A",
                "B",
                "C",
                "vqa_composite",
                "format_valid_rate",
            )
        },
    )
    run_file = run_dir / "run.json"
    return dict(
        schema="agentbench.run-summary.v2",
        generated_utc=utc(),
        run=read_json(run_file) if run_file.is_file() else None,
        aggregation="layout-equal per question -> subgroup -> A/B/C; tasks weighted equally",
        scoring_scope=scope.get("revision"),
        excluded_tasks=excluded_rows,
        tasks=task_rows,
        overall=overall,
    )


def to_csv(summary) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=COLUMNS, extrasaction="ignore")
    writer.writeheader()
    for row in [*summary["tasks"], summary["overall"]]:
        writer.writerow(
            {k: ("" if row.get(k) is None else row.get(k)) for k in COLUMNS}
        )
    return buffer.getvalue()


def write_summary(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    summary = summarize(run_dir)
    (run_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    (run_dir / "summary.csv").write_text(to_csv(summary))
    return summary


def _fmt(value, percent=False):
    if value is None:
        return "-"
    return f"{value * 100:.1f}%" if percent else f"{value:.3f}"


def summary_lines(summary) -> list[str]:
    lines = [
        "task | layouts | success/failure/infra_error | success rate | mean progress | A | B | C | VQA"
    ]
    for row in [*summary["tasks"], summary["overall"]]:
        lines.append(
            f"{row['task']} | {row['layouts']} | {row['success']}/{row['failure']}/{row['infra_error']} | "
            f"{_fmt(row['success_rate'], True)} | {_fmt(row['mean_progress'])} | "
            f"{_fmt(row['A'])} | {_fmt(row['B'])} | {_fmt(row['C'])} | {_fmt(row['vqa_composite'])}"
        )
    return lines
