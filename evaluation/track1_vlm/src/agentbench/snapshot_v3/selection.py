"""Native entry consumption and causal request selection; no task predicates."""

from __future__ import annotations

import copy

from ..controller_context import restore_payload, verify_context_snapshot
from ..controller_context_export import _boundary
from ..process_identity import resolve_process_rollout_identity
from ..process_semantics import AUDITED_NATIVE_SHA256, _canonical_program
from ..storage import file_sha, fingerprint, read_json
from .evidence import (
    ARCHIVE,
    SnapshotEvidenceInvalid,
    bound_path,
    sealed_episode,
    verify_original_delivery,
)


def _one(state, field):
    value = state.get(field)
    if not isinstance(value, list) or len(value) != 1:
        raise SnapshotEvidenceInvalid("native_state_field_unavailable:" + field)
    return value[0]


def registered_entry_events(
    registration, frames, *, source_kind="native_score_node", segment_ends=None
):
    """Pure native-manager diff. Identical ambiguous pending entries fail closed.

    Segment endpoints are declared consumed-queue counts, not reward values or
    a semantic interpretation of task prose. They must be supplied by a task's
    frozen selector/capture contract for sequential check-segment tasks.
    """
    if not frames:
        raise SnapshotEvidenceInvalid("native_frames_missing")
    collection = "check_list" if source_kind == "native_check_segment" else "score_list"
    original = _canonical_program(_one(registration, collection))
    if not isinstance(original, list):
        raise SnapshotEvidenceInvalid("native_registration_invalid")
    if collection == "check_list":
        if (
            not isinstance(segment_ends, list)
            or not segment_ends
            or any(
                type(n) is not int or n <= 0 or n > len(original) for n in segment_ends
            )
            or segment_ends != sorted(set(segment_ends))
        ):
            raise SnapshotEvidenceInvalid("native_check_segments_undeclared_or_invalid")
        mode = "sequential_segments"
    else:
        meta = _one(registration, "score_meta")
        mode = meta.get("mode") if isinstance(meta, dict) else None
        if mode not in {"transition", "paired", "by_count"}:
            raise SnapshotEvidenceInvalid("native_score_mode_unavailable")
        if mode in {"paired", "by_count"} and len(
            {fingerprint(x) for x in original}
        ) != len(original):
            raise SnapshotEvidenceInvalid("ambiguous_duplicate_registered_entries")
    pending_ids = list(range(len(original)))
    completed = 0
    events = []
    for step, frame in enumerate(frames):
        if frame.get("native_step_id") != step:
            raise SnapshotEvidenceInvalid("native_frame_step_gap")
        state = frame.get("reward_state", {})
        current = _canonical_program(_one(state, collection))
        consumed = []
        if mode == "transition":
            if current != original or _one(state, "score_meta") != _one(
                registration, "score_meta"
            ):
                raise SnapshotEvidenceInvalid("transition_registration_changed")
            count = _one(state, "score_completed_count")
            if type(count) is not int or not completed <= count <= len(original):
                raise SnapshotEvidenceInvalid("native_transition_count_invalid")
            if step > 0 and count - completed > 1:
                raise SnapshotEvidenceInvalid(
                    "native_transition_consumption_exceeds_one_step"
                )
            consumed = list(range(completed, count))
            completed = count
        elif mode == "sequential_segments":
            count = len(original) - len(current)
            if count < completed or current != original[count:]:
                raise SnapshotEvidenceInvalid(
                    "native_check_queue_not_registered_suffix"
                )
            consumed = [
                i for i, end in enumerate(segment_ends) if completed < end <= count
            ]
            completed = count
        else:
            current_ids = []
            for entry in current:
                matches = [i for i in pending_ids if original[i] == entry]
                if len(matches) != 1 or matches[0] in current_ids:
                    raise SnapshotEvidenceInvalid(
                        "native_pending_entry_identity_ambiguous"
                    )
                current_ids.append(matches[0])
            if current_ids != sorted(current_ids):
                raise SnapshotEvidenceInvalid("native_pending_entry_order_changed")
            consumed = [i for i in pending_ids if i not in current_ids]
            pending_ids = current_ids
            count = _one(state, "score_completed_count")
            if mode == "by_count" and (
                type(count) is not int or count != len(original) - len(current)
            ):
                raise SnapshotEvidenceInvalid(
                    "native_by_count_disagrees_with_consumption"
                )
            if _one(state, "score_meta") != _one(registration, "score_meta"):
                raise SnapshotEvidenceInvalid("native_score_registration_changed")
        if step == 0 and consumed:
            raise SnapshotEvidenceInvalid(
                "native_initial_consumption_has_no_recorded_baseline"
            )
        if consumed and not any(
            e.get("kind") == "check"
            and e.get("status") == "returned"
            and e.get("return_value") is True
            and e.get("native_control_step") == step
            for e in frame.get("events", [])
        ):
            raise SnapshotEvidenceInvalid(
                "native_consumption_without_observed_true_check"
            )
        for index in consumed:
            entries = (
                original[: segment_ends[index]]
                if mode == "sequential_segments"
                else original[index]
            )
            digest = fingerprint(entries)
            events.append(
                dict(
                    native_event_id=f"{collection}:{index:04d}:{digest}",
                    collection=collection,
                    entry_index=index,
                    entry_sha256=digest,
                    native_event_step=step,
                    mode=mode,
                    final_slot=index
                    == (
                        len(segment_ends) - 1
                        if mode == "sequential_segments"
                        else len(original) - 1
                    ),
                    evidence_paths=[
                        f"private/process_trace/step-{step - 1:06d}.json",
                        f"private/process_trace/step-{step:06d}.json",
                    ],
                )
            )
    return events


def _task(spec, task_name):
    matches = [row for row in spec["tasks"] if row["task_name"] == task_name]
    if len(matches) != 1:
        raise SnapshotEvidenceInvalid("task_not_in_snapshot_spec")
    return matches[0]


def extract_native_events(episode, spec):
    root, entries = sealed_episode(episode)
    result = read_json(bound_path(root, "result.json", entries))
    task = _task(spec, result["task_name"])
    contract = read_json(
        bound_path(root, "private/process_capture_contract.json", entries)
    )
    names = sorted(
        name
        for name in entries
        if name.startswith("private/process_trace/step-") and name.endswith(".json")
    )
    frames = [read_json(bound_path(root, name, entries)) for name in names]
    for frame in frames:
        if (
            frame.get("episode_id") != result["episode_id"]
            or frame.get("task_name") != result["task_name"]
        ):
            raise SnapshotEvidenceInvalid("native_frame_episode_mismatch")
    events, reasons = [], []
    source_qualified = False
    if task.get("native_source", {}).get("sha256"):
        try:
            native_sources = read_json(
                bound_path(root, "private/native_sources.json", entries)
            )
            expected = {
                "env/reward_manager/reward_manager.py": AUDITED_NATIVE_SHA256[
                    "env/reward_manager/reward_manager.py"
                ],
                f"task/RoboDojo/tasks/{result['task_name']}.py": task["native_source"][
                    "sha256"
                ],
            }
            for name, digest in expected.items():
                descriptor = native_sources["source_archive"][name]
                if descriptor.get("sha256") != digest:
                    raise SnapshotEvidenceInvalid("native_selector_source_pin_mismatch")
                path = bound_path(root, descriptor["path"], entries)
                if file_sha(path) != digest:
                    raise SnapshotEvidenceInvalid("native_selector_source_pin_mismatch")
            source_qualified = True
        except (ValueError, OSError, KeyError, TypeError):
            reasons.append("native_selector_source_not_qualified")
    try:
        events = registered_entry_events(
            contract["native_reward_registration"],
            frames,
            source_kind=task.get("source_kind", "native_score_node"),
            segment_ends=task.get(
                "checkpoint_segments", contract.get("native_checkpoint_segments")
            ),
        )
    except SnapshotEvidenceInvalid as error:
        reasons.append(str(error))
    # The first actual successful terminal signal may supply the unique final
    # slot when it predates the final original entry; initial success=True alone
    # is never termination proof.
    for frame in frames:
        environment = frame["reward_state"].get("environment", {})
        if environment.get("end_flag") == [True] and environment.get("success") == [
            True
        ]:
            step = frame["native_step_id"]
            existing = [event for event in events if event["final_slot"]]
            if not existing or step < existing[0]["native_event_step"]:
                events = [event for event in events if not event["final_slot"]]
                events.append(
                    dict(
                        native_event_id=f"native_success:{step:06d}",
                        collection="native_success",
                        entry_index=None,
                        entry_sha256=None,
                        native_event_step=step,
                        final_slot=True,
                        mode="actual_termination",
                        evidence_paths=[f"private/process_trace/step-{step:06d}.json"],
                    )
                )
            break
    for event in events:
        event["evidence"] = [
            copy.deepcopy(entries[name]) for name in event.pop("evidence_paths")
        ]
    return dict(
        schema="agentbench.native-snapshot-events.v3",
        events=sorted(
            events, key=lambda e: (e["native_event_step"], e["native_event_id"])
        ),
        verified=not reasons,
        reasons=reasons,
        native_frame_count=len(frames),
        native_source_qualified=source_qualified,
        source_manifest_sha256=file_sha(root / "EVIDENCE_MANIFEST.json"),
    )


def select_snapshots(episode, spec, diagnostic=False):
    """Map first, then qualify; uncertain boundaries are never skipped."""
    root, _ = sealed_episode(episode)
    identity = resolve_process_rollout_identity(root, verify_seal=False)
    if identity["diagnostic_only"] and not diagnostic:
        raise SnapshotEvidenceInvalid("diagnostic_source_requires_diagnostic_selection")
    event_report = extract_native_events(root, spec)
    actual, audit, exclusions = [], [], []
    for path in sorted(
        (root / ARCHIVE / "requests").glob("*.json"), key=lambda p: int(p.stem)
    ):
        receipt = verify_context_snapshot(root / ARCHIVE, path.stem)
        snapshot = receipt["snapshot"]
        if receipt["dispatch_status"] == "prepared_not_dispatched":
            exclusions.append(
                dict(snapshot_id=path.stem, reason="prepared_request_is_audit_only")
            )
            continue
        audit.append(path.stem)
        payload = restore_payload(root / ARCHIVE, path.stem)
        reason = _boundary(snapshot, payload, identity)
        if reason:
            exclusions.append(dict(snapshot_id=path.stem, reason=reason))
            continue
        proof = verify_original_delivery(root, path.stem)
        from ..process_context_probes import current_context_views

        try:
            views = current_context_views(
                payload, snapshot["anchor"]["native_tick"], snapshot
            )
            images_proven = set(views) == {
                "cam_head",
                "cam_left_wrist",
                "cam_right_wrist",
            }
        except ValueError:
            images_proven = False
        actual.append((snapshot, proof, images_proven))
    grouped = {}
    for event in event_report["events"]:
        match = next(
            (
                (s, p, images_proven)
                for s, p, images_proven in actual
                if s["anchor"]["native_tick"] >= event["native_event_step"]
            ),
            None,
        )
        if match is None:
            exclusions.append(
                dict(
                    native_event_id=event["native_event_id"],
                    reason="no_subsequent_actual_complete_request",
                )
            )
            continue
        snapshot, proof, images_proven = match
        sid = snapshot["snapshot_id"]
        if sid not in grouped:
            grouped[sid] = dict(
                snapshot_id=sid,
                snapshot_kind="decision_boundary",
                cutoff_native_step=snapshot["anchor"]["native_tick"],
                historical_wire_sha256=snapshot["wire_sha256"],
                native_event_ids=[],
                native_event_steps=[],
                observation_delays=[],
                delivery=proof,
                eligible=proof["eligible"]
                and event_report["verified"]
                and images_proven,
                reasons=sorted(
                    set(
                        [
                            *proof["reasons"],
                            *event_report["reasons"],
                            *(
                                []
                                if images_proven
                                else ["current_observation_images_not_proven"]
                            ),
                        ]
                    )
                ),
            )
        row = grouped[sid]
        row["native_event_ids"].append(event["native_event_id"])
        row["native_event_steps"].append(event["native_event_step"])
        row["observation_delays"].append(
            row["cutoff_native_step"] - event["native_event_step"]
        )
    # A terminal supplement needs the unmatched final slot, never a second
    # question after a final award already mapped to a real request. All other
    # unmatched events returned by that same final transaction share its one
    # snapshot and question; keep their event identities for honest coverage.
    unmatched_final = [
        event
        for event in event_report["events"]
        if event["final_slot"]
        and not any(
            event["native_event_id"] in row["native_event_ids"]
            for row in grouped.values()
        )
    ]
    if unmatched_final:
        from .terminal import load_terminal_capture

        try:
            terminal = load_terminal_capture(root)
            event = unmatched_final[0]
            meta = terminal["metadata"]
            if meta["cutoff_native_step"] < event["native_event_step"]:
                raise SnapshotEvidenceInvalid("terminal_precedes_final_event")
            already_bound = {
                identifier
                for row in grouped.values()
                for identifier in row["native_event_ids"]
            }
            terminal_events = [
                item
                for item in event_report["events"]
                if item["native_event_id"] not in already_bound
                and item["native_event_step"] <= meta["cutoff_native_step"]
            ]
            terminal_ids = {item["native_event_id"] for item in terminal_events}
            grouped[meta["snapshot_id"]] = dict(
                snapshot_id=meta["snapshot_id"],
                snapshot_kind="terminal_delivery",
                cutoff_native_step=meta["cutoff_native_step"],
                historical_wire_sha256=meta["historical_wire_sha256"],
                native_event_ids=[item["native_event_id"] for item in terminal_events],
                native_event_steps=[
                    item["native_event_step"] for item in terminal_events
                ],
                observation_delays=[
                    meta["cutoff_native_step"] - item["native_event_step"]
                    for item in terminal_events
                ],
                delivery=dict(
                    delivery_status="never_transmitted_terminal_material",
                    normal_response_proven=False,
                    eligible=True,
                    reasons=[],
                ),
                eligible=event_report["verified"],
                reasons=event_report["reasons"],
            )
            exclusions = [
                row
                for row in exclusions
                if not (
                    row.get("native_event_id") in terminal_ids
                    and row.get("reason") == "no_subsequent_actual_complete_request"
                )
            ]
        except (OSError, ValueError, RuntimeError, KeyError) as error:
            exclusions.append(
                dict(
                    snapshot_kind="terminal_delivery",
                    reason=str(error)
                    if isinstance(error, SnapshotEvidenceInvalid)
                    else "terminal_capture_unavailable",
                )
            )
    common = dict(
        episode_id=identity["episode_id"],
        task_name=identity["task_name"],
        layout_id=identity["layout_id"],
        source_manifest_sha256=identity["source_manifest_sha256"],
    )
    for row in grouped.values():
        row.update(common, diagnostic_only=identity["diagnostic_only"] or diagnostic)
    return dict(
        schema="agentbench.snapshot-selection.v3",
        protocol=spec["protocol"],
        spec_semantic_sha256=fingerprint(spec),
        **common,
        checkpoints=list(grouped.values()),
        events=event_report["events"],
        exclusions=exclusions,
        verified=event_report["verified"],
        reasons=event_report["reasons"],
        audit=dict(
            first_actual_snapshot_id=audit[0] if audit else None,
            last_actual_snapshot_id=audit[-1] if audit else None,
        ),
        diagnostic_only=identity["diagnostic_only"] or diagnostic,
        model_inference_calls=0,
        physical_control_steps_added=0,
    )
