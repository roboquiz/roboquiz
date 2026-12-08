"""Index of the snapshot left by every executed motion command.

Each row binds one executed ``robodojo_act`` (a controller decision that
advanced the native step) to the simulator state after it and to the model
context that carried its result. That context is one of:

- the first later request (sent, or prepared but never sent when the run
  stopped on a budget or early-stop rule);
- the terminal capture, when the native task ended right after the motion.

C2/C3 question moments are chosen from this index later. Building it reads
only files the episode already wrote; it never calls a model or the simulator.
"""

from __future__ import annotations

from pathlib import Path

from .storage import read_json, write_new

SCHEMA = "agentbench.motion-snapshots.v1"
INDEX = "private/motion_snapshots.json"


def _requests(root: Path) -> list[dict]:
    archive = root / "private/controller_context"
    rows = []
    for path in sorted((archive / "requests").glob("*.json")):
        record = read_json(path)
        sid = record["snapshot_id"]
        rows.append(
            dict(
                snapshot_id=sid,
                anchor=record.get("anchor") or {},
                path=path.relative_to(root).as_posix(),
                sent=(archive / "dispatches" / f"{sid}.json").is_file(),
            )
        )
    return sorted(rows, key=lambda row: row["anchor"].get("model_call", -1))


def _terminal(root: Path) -> dict | None:
    path = root / "private/controller_terminal/record.json"
    if not path.is_file():
        return None
    record = read_json(path)
    return dict(
        snapshot_id=record.get("snapshot_id"),
        native_step=record.get("cutoff_native_step"),
        path=path.relative_to(root).as_posix(),
    )


def _context(requests, terminal, decision, end):
    following = [
        row
        for row in requests
        if row["anchor"].get("decision") == decision + 1
        and row["anchor"].get("native_tick") == end
    ]
    if following:
        first = following[0]
        return dict(
            kind="sent_request" if first["sent"] else "unsent_request",
            snapshot_id=first["snapshot_id"],
            path=first["path"],
        )
    if terminal is not None and terminal["native_step"] == end:
        return dict(
            kind="terminal_capture",
            snapshot_id=terminal["snapshot_id"],
            path=terminal["path"],
        )
    return dict(kind="missing", snapshot_id=None, path=None)


def build_motion_snapshots(root) -> dict:
    """Write ``private/motion_snapshots.json`` and return its summary."""
    root = Path(root)
    history_path = root / "controller/history.json"
    history = read_json(history_path) if history_path.is_file() else []
    requests = _requests(root)
    terminal = _terminal(root)
    rows = []
    for entry in history:
        decision = entry.get("decision")
        start, end = entry.get("start_tick"), entry.get("end_tick")
        if not all(type(v) is int for v in (decision, start, end)) or end <= start:
            continue
        goal_path = root / f"controller/goal_{decision:03d}.json"
        goal = read_json(goal_path) if goal_path.is_file() else {}
        request_id = (entry.get("response") or {}).get("request_id")
        issued = [
            row["snapshot_id"]
            for row in requests
            if row["anchor"].get("decision") == decision
            and row["anchor"].get("request_id") == request_id
        ]
        state = root / f"private/process_trace/step-{end:06d}.json"
        rows.append(
            dict(
                motion=len(rows),
                decision=decision,
                mode=goal.get("mode", entry.get("source_detail")),
                arm=goal.get("arm"),
                native_step_start=start,
                native_step_end=end,
                executed_steps=goal.get("executed_steps", end - start),
                stop_reason=goal.get("stop_reason"),
                issued_by_snapshot_id=issued[-1] if issued else None,
                state_path=state.relative_to(root).as_posix() if state.is_file() else None,
                context=_context(requests, terminal, decision, end),
            )
        )
    kinds = [row["context"]["kind"] for row in rows]
    summary = dict(
        schema=SCHEMA,
        motions=len(rows),
        sent_request=kinds.count("sent_request"),
        unsent_request=kinds.count("unsent_request"),
        terminal_capture=kinds.count("terminal_capture"),
        missing_context=kinds.count("missing"),
        missing_state=sum(row["state_path"] is None for row in rows),
        path=INDEX,
    )
    write_new(root / INDEX, dict(summary, rows=rows))
    return summary
