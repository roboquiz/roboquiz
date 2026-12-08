import json

from agentbench.report import summarize, summary_lines, to_csv, write_summary


def episode(
    run_dir, task, layout, attempt, status, *, progress=None, graded=(), reason=None
):
    root = run_dir / "episodes" / task / str(layout) / f"attempt_{attempt:02d}"
    (root / "initial").mkdir(parents=True)
    (root / "private").mkdir()
    (root / "result.json").write_text(
        json.dumps(
            dict(
                task_name=task,
                layout_id=layout,
                status=status,
                end_reason=reason or status,
                progress_score=progress,
                elapsed_seconds=10.0,
                agent=dict(
                    model_calls=4,
                    token_usage=dict(prompt_tokens=100, completion_tokens=20),
                ),
            )
        )
    )
    items, rows = [], []
    for index, (qid, dim, group, score) in enumerate(graded):
        iid = f"{task}/{layout}/{qid}"
        items.append(
            dict(
                instance_id=iid, question_id=qid, dimension=dim, aggregation_group=group
            )
        )
        rows.append(
            dict(
                instance_id=iid,
                status="scored" if score is not None else "infrastructure_missing",
                score=score,
                format_compliant=score is not None,
            )
        )
    (root / "private/grading_manifest.json").write_text(json.dumps(dict(items=items)))
    (root / "initial/graded.json").write_text(json.dumps(dict(items=rows)))


def test_summary_hierarchy_and_latest_attempt(tmp_path):
    graded_a = [
        ("count", "A", "A1", 1.0),
        ("color", "A", "A1", 0.0),
        ("center", "A", "A2", 1.0),
        ("goal", "B", "B", 1.0),
        ("plan", "C", "C", 0.5),
    ]
    graded_b = [
        ("count", "A", "A1", 1.0),
        ("color", "A", "A1", 1.0),
        ("center", "A", "A2", 0.0),
        ("goal", "B", "B", 0.0),
        ("plan", "C", "C", None),
    ]
    episode(tmp_path, "stack_bowls", 121, 1, "infra_error")
    episode(tmp_path, "stack_bowls", 121, 2, "success", progress=1.0, graded=graded_a)
    episode(
        tmp_path,
        "stack_bowls",
        122,
        1,
        "failure",
        progress=0.2,
        graded=graded_b,
        reason="step_limit",
    )
    episode(tmp_path, "push_T", 111, 1, "infra_error")
    summary = summarize(tmp_path)
    bowls = next(r for r in summary["tasks"] if r["task"] == "stack_bowls")
    assert bowls["layouts"] == 2 and bowls["success"] == 1 and bowls["failure"] == 1
    assert bowls["success_rate"] == 0.5 and abs(bowls["mean_progress"] - 0.6) < 1e-9
    # count: (1+1)/2=1, color: (0+1)/2=.5 -> A1=.75; A2=(1+0)/2=.5 -> A=.625
    assert abs(bowls["A"] - 0.625) < 1e-9 and bowls["B"] == 0.5 and bowls["C"] == 0.5
    assert bowls["end_reasons"] == {"success": 1, "step_limit": 1}
    push = next(r for r in summary["tasks"] if r["task"] == "push_T")
    assert push["success_rate"] is None and push["infra_error"] == 1
    assert summary["overall"]["success_rate"] == 0.5
    csv = to_csv(summary)
    assert csv.splitlines()[0].startswith("task,layouts,success")
    assert csv.splitlines()[-1].startswith("ALL,3,1,1,1")
    write_summary(tmp_path)
    assert (tmp_path / "summary.json").is_file()
    assert summary_lines(summary)[0].startswith("task")
