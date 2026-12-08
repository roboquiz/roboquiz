import json

from agentbench.motion_snapshots import INDEX, build_motion_snapshots


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def attempt(tmp_path, decisions, requests, *, terminal=None, traces=()):
    """decisions: (k, start, end); requests: (sid, decision, tick, model_call, request_id, sent)."""
    root = tmp_path / "attempt"
    write(
        root / "controller/history.json",
        [
            dict(
                decision=k,
                start_tick=start,
                end_tick=end,
                response=dict(request_id=f"r{k}"),
                source_detail="reach",
            )
            for k, start, end in decisions
        ],
    )
    for k, start, end in decisions:
        write(
            root / f"controller/goal_{k:03d}.json",
            dict(
                mode="reach",
                arm="left",
                executed_steps=end - start,
                stop_reason="target_reached",
            ),
        )
    archive = root / "private/controller_context"
    for sid, decision, tick, model_call, request_id, sent in requests:
        write(
            archive / f"requests/{sid}.json",
            dict(
                snapshot_id=sid,
                anchor=dict(
                    decision=decision,
                    native_tick=tick,
                    model_call=model_call,
                    request_id=request_id,
                ),
            ),
        )
        if sent:
            write(archive / f"dispatches/{sid}.json", dict(request_sha256="x"))
    for step in traces:
        write(root / f"private/process_trace/step-{step:06d}.json", dict(step=step))
    if terminal is not None:
        write(
            root / "private/controller_terminal/record.json",
            dict(snapshot_id=f"terminal-{terminal[0]}", cutoff_native_step=terminal[1]),
        )
    return root


def read_index(root):
    return json.loads((root / INDEX).read_text())


def test_each_motion_binds_to_the_first_following_request(tmp_path):
    root = attempt(
        tmp_path,
        decisions=[(0, 0, 12), (1, 12, 30)],
        requests=[
            ("000000", 0, 0, 0, None, True),
            ("000001", 0, 0, 1, "r0", True),
            ("000002", 1, 12, 2, "r1", True),
            ("000003", 1, 12, 3, "r1", True),
            ("000004", 2, 30, 4, "r2", True),
        ],
        traces=(12, 30),
    )
    summary = build_motion_snapshots(root)
    assert summary["motions"] == 2 and summary["sent_request"] == 2
    rows = read_index(root)["rows"]
    assert [row["issued_by_snapshot_id"] for row in rows] == ["000001", "000003"]
    assert [row["context"]["snapshot_id"] for row in rows] == ["000002", "000004"]
    assert rows[0]["state_path"] == "private/process_trace/step-000012.json"
    assert rows[1]["native_step_start"] == 12 and rows[1]["executed_steps"] == 18


def test_budget_end_uses_the_unsent_request_and_native_end_the_terminal_capture(
    tmp_path,
):
    unsent = attempt(
        tmp_path / "budget",
        decisions=[(0, 0, 12)],
        requests=[
            ("000000", 0, 0, 0, None, True),
            ("000001", 0, 0, 1, "r0", True),
            ("000002", 1, 12, 2, "r1", False),
        ],
        traces=(12,),
    )
    assert build_motion_snapshots(unsent)["unsent_request"] == 1
    terminal = attempt(
        tmp_path / "native",
        decisions=[(0, 0, 12), (1, 12, 800)],
        requests=[
            ("000000", 0, 0, 0, None, True),
            ("000001", 0, 0, 1, "r0", True),
            ("000002", 1, 12, 2, "r1", True),
        ],
        terminal=("000002", 800),
        traces=(12, 800),
    )
    summary = build_motion_snapshots(terminal)
    assert summary["terminal_capture"] == 1 and summary["missing_context"] == 0
    assert read_index(terminal)["rows"][1]["context"] == dict(
        kind="terminal_capture",
        snapshot_id="terminal-000002",
        path="private/controller_terminal/record.json",
    )


def test_unexecuted_decisions_are_skipped_and_gaps_are_counted(tmp_path):
    root = attempt(
        tmp_path,
        decisions=[(0, 0, 0), (1, 0, 9)],
        requests=[("000000", 0, 0, 0, None, True)],
    )
    summary = build_motion_snapshots(root)
    assert summary["motions"] == 1
    assert summary["missing_context"] == 1 and summary["missing_state"] == 1
    assert read_index(root)["rows"][0]["decision"] == 1


def test_episode_without_controller_history_has_an_empty_index(tmp_path):
    root = tmp_path / "attempt"
    root.mkdir()
    assert build_motion_snapshots(root)["motions"] == 0
    assert read_index(root)["rows"] == []
