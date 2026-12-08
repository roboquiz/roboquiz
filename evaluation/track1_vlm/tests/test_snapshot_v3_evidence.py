"""Zero API tests for actual delivery, registered events and terminal material."""

import base64
import copy
import hashlib
import io
import json

from PIL import Image
import pytest

from agentbench.controller_context import ControllerContextArchive
from agentbench.snapshot_v3.evidence import (
    SnapshotEvidenceInvalid,
    verify_original_delivery,
)
from agentbench.snapshot_v3.selection import (
    extract_native_events,
    registered_entry_events,
    select_snapshots,
)
from agentbench.snapshot_v3.terminal import (
    capture_terminal_delivery,
    capture_terminal_from_dispatch,
    export_snapshot_context,
    load_snapshot_context,
    load_terminal_capture,
)
from agentbench.storage import file_sha, fingerprint, seal_directory, write_new


def wire(value):
    return json.dumps(
        value, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode()


def images():
    pixels = io.BytesIO()
    Image.new("RGB", (4, 4), "red").save(pixels, "PNG")
    url = "data:image/png;base64," + base64.b64encode(pixels.getvalue()).decode()
    return [
        dict(type="image_url", image_url=dict(url=url, detail="high")) for _ in range(3)
    ]


def assistant():
    return dict(
        role="assistant",
        content=None,
        reasoning_content="OPAQUE_CURRENT_RESPONSE_NEVER_IN_REQUEST",
        tool_calls=[
            dict(
                id="action-final",
                type="function",
                function=dict(
                    name="robodojo_act", arguments='{"response":{"steps":1}}'
                ),
            )
        ],
    )


def registration(mode="transition", *, same=False):
    first = [["goal", {"label": "a"}]]
    second = copy.deepcopy(first) if same else [["goal", {"label": "b"}]]
    return dict(
        score_list=[[first, second]],
        score_meta=[dict(mode=mode, gradient=[0, 100])],
        score_completed_count=[0],
    )


def frames(reg=None):
    reg = reg or registration()
    rows = []
    for step, count in enumerate([0, 1, 2, 2]):
        state = copy.deepcopy(reg)
        state["score_completed_count"] = [count]
        state["environment"] = dict(end_flag=[False], success=[True])
        if state["score_meta"][0]["mode"] == "by_count":
            state["score_list"] = [reg["score_list"][0][count:]]
        rows.append(
            dict(
                native_step_id=step,
                episode_id="ep",
                task_name="stack_bowls",
                reward_state=state,
                events=[]
                if not step
                else [
                    dict(
                        kind="check",
                        status="returned",
                        return_value=True,
                        native_control_step=step,
                    )
                ],
            )
        )
    return rows


SPEC = dict(
    protocol="agentbench.snapshot-context-vqa.v3",
    tasks=[dict(task_name="stack_bowls", source_kind="native_score_node")],
)


def episode(tmp_path, *, ticks=(3,), statuses=None, seal=True):
    root = tmp_path / "episode"
    candidate = dict(
        model="fixture/model",
        provider="gateway-chat-completions",
        endpoint="https://fixture.invalid/v1/chat/completions",
        accepted_response_models=["fixture/version"],
    )
    write_new(
        root / "result.json",
        dict(
            schema="agentbench.episode-result.v2",
            episode_id="ep",
            task_name="stack_bowls",
            layout_id=121,
            mode="live",
            actual_online_episode=True,
            diagnostic_only=True,
            execution=dict(native_control_steps=3),
        ),
    )
    write_new(
        root / "controller/minimax_workspace/worker.json",
        dict(
            candidate,
            configured_generation_parameters=dict(
                temperature=1, tool_choice="required"
            ),
            diagnostic_only=True,
        ),
    )
    write_new(
        root / "private/process_capture_contract.json",
        dict(native_reward_registration=registration()),
    )
    for frame in frames():
        write_new(
            root / "private/process_trace" / f"step-{frame['native_step_id']:06d}.json",
            frame,
        )
    archive = ControllerContextArchive(root / "private/controller_context")
    snapshots = []
    for index, tick in enumerate(ticks):
        body = dict(
            model="fixture/model",
            messages=[
                dict(role="system", content="REAL_ORIGINAL_MANUAL"),
                dict(
                    role="assistant",
                    content=None,
                    tool_calls=[
                        dict(
                            id="prior",
                            type="function",
                            function=dict(name="robodojo_start", arguments="{}"),
                        )
                    ],
                ),
                dict(role="tool", tool_call_id="prior", content='{"success":true}'),
                dict(role="user", content=images()),
            ],
            tools=[dict(type="function", function=dict(name="robodojo_act"))],
            temperature=1,
            tool_choice="required",
        )
        snap = archive.before_dispatch(
            wire=wire(body),
            current_observation=dict(
                native_tick=tick,
                request_id=f"request-{index}",
                images=[
                    dict(
                        camera=camera,
                        source_reference=dict(
                            data_url_sha256=hashlib.sha256(
                                image["image_url"]["url"].encode()
                            ).hexdigest()
                        ),
                    )
                    for camera, image in zip(
                        ("cam_high", "cam_left_wrist", "cam_right_wrist"),
                        body["messages"][-1]["content"],
                    )
                ],
            ),
            anchor=dict(
                episode_id="ep",
                native_tick=tick,
                decision=index + 1,
                model_call=index,
                tool_call=index + 1,
                request_id=f"request-{index}",
                phase="act",
            ),
        )
        status = (statuses or ["normal"] * len(ticks))[index]
        if status != "prepared":
            archive.mark_dispatched(snap)
        if status == "error":
            archive.after_error(snap, category="transport_failure")
        if status in {"normal", "bad_json", "wrong_model"}:
            response = dict(
                model="wrong" if status == "wrong_model" else "fixture/version",
                choices=[dict(message=assistant(), finish_reason="tool_calls")],
            )
            raw = b"{invalid" if status == "bad_json" else wire(response)
            archive.after_response(snap, raw=raw, http_status=200)
            write_new(
                root
                / "controller/minimax_workspace"
                / f"model_{index:05d}_response.json",
                dict(
                    response=response,
                    transport=dict(
                        http_status=200,
                        transport_attempts=1,
                        request_model=candidate["model"],
                        response_model=response["model"],
                        endpoint=candidate["endpoint"],
                        payload_sha256=snap["wire_sha256"],
                        response_sha256=hashlib.sha256(raw).hexdigest(),
                    ),
                ),
            )
        snapshots.append(snap)
    # Identity needs at least one response projection, including an uncertain
    # first call in tests with a later accepted request.
    if not list((root / "controller/minimax_workspace").glob("model_*_response.json")):
        write_new(
            root / "controller/minimax_workspace/model_99999_response.json",
            dict(
                response=dict(model="fixture/version"),
                transport=dict(
                    request_model=candidate["model"],
                    response_model="fixture/version",
                    response_sha256="a" * 64,
                    transport_attempts=1,
                ),
            ),
        )
    if seal:
        seal_directory(root)
    return root, archive, snapshots


@pytest.mark.parametrize(
    "status,proven",
    [
        ("normal", True),
        ("prepared", False),
        ("uncertain", False),
        ("error", False),
        ("bad_json", False),
        ("wrong_model", False),
    ],
)
def test_only_normal_accepted_original_response_proves_delivery(
    tmp_path, status, proven
):
    root, _, snaps = episode(tmp_path, statuses=[status])
    proof = verify_original_delivery(root, snaps[0]["snapshot_id"])
    assert proof["normal_response_proven"] is proven
    assert proof["eligible"] is proven
    assert "OPAQUE_CURRENT" not in json.dumps(proof)


def test_zero_score_entries_retained_and_events_merge_at_actual_returned_snapshot(
    tmp_path,
):
    root, _, _ = episode(tmp_path)
    events = extract_native_events(root, SPEC)
    assert [event["entry_index"] for event in events["events"]] == [0, 1]
    report = select_snapshots(root, SPEC, diagnostic=True)
    assert "spec_sha256" not in report
    assert report["spec_semantic_sha256"] == fingerprint(SPEC)
    assert len(report["checkpoints"]) == 1
    row = report["checkpoints"][0]
    assert row["snapshot_id"] == "000000" and row["cutoff_native_step"] == 3
    assert row["native_event_steps"] == [1, 2] and row["observation_delays"] == [2, 1]
    assert row["eligible"]


def test_first_uncertain_actual_boundary_is_not_skipped_for_later_response(tmp_path):
    root, _, _ = episode(tmp_path, ticks=(1, 3), statuses=["uncertain", "normal"])
    rows = select_snapshots(root, SPEC, diagnostic=True)["checkpoints"]
    assert rows[0]["snapshot_id"] == "000000" and not rows[0]["eligible"]
    assert rows[0]["native_event_steps"] == [1]
    assert rows[1]["snapshot_id"] == "000001" and rows[1]["native_event_steps"] == [2]


def test_same_tick_is_not_request_identity_and_prepared_is_not_actual(tmp_path):
    root, _, _ = episode(
        tmp_path, ticks=(3, 3, 3), statuses=["prepared", "uncertain", "normal"]
    )
    report = select_snapshots(root, SPEC, diagnostic=True)
    assert report["checkpoints"][0]["snapshot_id"] == "000001"
    assert not report["checkpoints"][0]["eligible"]
    assert report["audit"]["first_actual_snapshot_id"] == "000001"
    assert report["audit"]["last_actual_snapshot_id"] == "000002"


def test_pending_difference_identifies_by_count_entries_not_gradient():
    reg = registration("by_count")
    rows = frames(reg)
    # Entry 1 was awarded first even though gradients only count awards.
    rows[1]["reward_state"]["score_list"] = [[reg["score_list"][0][0]]]
    result = registered_entry_events(reg, rows)
    assert [event["entry_index"] for event in result] == [1, 0]
    with pytest.raises(SnapshotEvidenceInvalid, match="duplicate"):
        registered_entry_events(
            registration("by_count", same=True),
            frames(registration("by_count", same=True)),
        )


def test_check_segments_use_explicit_registered_endpoints_not_score():
    reg = dict(check_list=[[1, 2, 3, 4]])
    rows = [
        dict(
            native_step_id=i,
            reward_state=dict(check_list=[[1, 2, 3, 4][count:]]),
            events=[]
            if not i
            else [
                dict(
                    kind="check",
                    status="returned",
                    return_value=True,
                    native_control_step=i,
                )
            ],
        )
        for i, count in enumerate([0, 1, 2, 3, 4])
    ]
    events = registered_entry_events(
        reg, rows, source_kind="native_check_segment", segment_ends=[2, 4]
    )
    assert [event["native_event_step"] for event in events] == [2, 4]
    with pytest.raises(SnapshotEvidenceInvalid, match="undeclared"):
        registered_entry_events(reg, rows, source_kind="native_check_segment")


def terminal_result():
    return dict(
        success=True,
        result=dict(
            episode_id="ep",
            task="stack_bowls",
            step_id=3,
            instruction="Stack the bowls.",
            rollout_finished=True,
            current_state=[0.0] * 14,
            current_eef={
                arm: dict(
                    position=[0, 0, 0], quaternion_wxyz=[1, 0, 0, 0], private_truth="NO"
                )
                for arm in ("left", "right")
            },
            previous_result=dict(
                executed_steps=1,
                terminal=True,
                native_success=True,
                response=dict(secret="NO"),
            ),
            result=dict(native_score=100, video_path="FUTURE_VIDEO", answers=["GOLD"]),
            history_path="MUTABLE_HISTORY",
        ),
    )


def test_terminal_whitelist_is_never_transmitted_and_does_not_reproject_or_change_source(
    tmp_path,
):
    root, archive, snaps = episode(tmp_path, ticks=(2,), seal=False)
    original = terminal_result()
    audit_path = "controller/minimax_workspace/call_00000_result.json"
    write_new(root / audit_path, original)
    receipt = capture_terminal_delivery(
        archive.root,
        snaps[0],
        assistant=assistant(),
        tool_results=[
            dict(
                role="tool",
                tool_call_id="action-final",
                content=wire(original).decode(),
            )
        ],
        attachments=images(),
        native_tick=3,
        episode_id="ep",
        image_config={},
        tool_result_paths=[audit_path],
    )
    assert original == terminal_result()
    assert (
        receipt["never_transmitted"] and receipt["context_projection_calls_added"] == 0
    )
    seal_directory(root)
    restored = load_terminal_capture(root)
    suffix = restored["payload"]["messages"][-2:]
    text = json.dumps(suffix)
    assert all(
        marker not in text
        for marker in (
            "native_score",
            "FUTURE_VIDEO",
            "GOLD",
            "MUTABLE_HISTORY",
            "private_truth",
        )
    )
    # Final award was already in the actual tick-2 request, so later terminal
    # capture must not create another final slot.
    assert len(select_snapshots(root, SPEC, diagnostic=True)["checkpoints"]) == 1


def test_terminal_rejects_unmatched_tool_calls(tmp_path):
    root, archive, snaps = episode(tmp_path, seal=False)
    response = assistant()
    response["tool_calls"].append(
        dict(
            id="never_executed",
            type="function",
            function=dict(name="robodojo_act", arguments="{}"),
        )
    )
    with pytest.raises(SnapshotEvidenceInvalid, match="unmatched|original_response"):
        capture_terminal_delivery(
            archive.root,
            snaps[0],
            assistant=response,
            tool_results=[
                dict(
                    role="tool",
                    tool_call_id="action-final",
                    content=wire(terminal_result()).decode(),
                )
            ],
            attachments=images(),
            native_tick=3,
            episode_id="ep",
            image_config={},
        )


def test_decision_context_wraps_exact_legacy_seed_and_private_proof_without_response_input(
    tmp_path,
):
    root, _, _ = episode(tmp_path)
    checkpoint = select_snapshots(root, SPEC, diagnostic=True)["checkpoints"][0]
    before = file_sha(root / "EVIDENCE_MANIFEST.json")
    export_snapshot_context(root, checkpoint, tmp_path / "context", diagnostic=True)
    loaded = load_snapshot_context(tmp_path / "context")
    assert loaded["metadata"]["snapshot_kind"] == "decision_boundary"
    assert "OPAQUE_CURRENT_RESPONSE" not in json.dumps(loaded["payload"])
    assert loaded["metadata"]["diagnostic_only"]
    assert file_sha(root / "EVIDENCE_MANIFEST.json") == before
    raw_file = next(
        (
            tmp_path
            / "context/private/original_delivery/private/controller_context/blobs"
        ).glob("*")
    )
    raw_file.write_bytes(b"tampered")
    with pytest.raises(ValueError):
        load_snapshot_context(tmp_path / "context")


def test_unmatched_final_slot_gets_only_terminal_supplement_and_restores_without_source(
    tmp_path,
):
    import shutil
    from types import SimpleNamespace

    root, archive, snaps = episode(tmp_path, ticks=(1,), seal=False)
    audit_path = "controller/minimax_workspace/call_00000_result.json"
    result = terminal_result()
    write_new(root / audit_path, result)
    policy = SimpleNamespace(
        messages=[
            dict(role="system", content="UNPROJECTED_HISTORY_MUST_NOT_BE_USED"),
            assistant(),
        ],
        call_index=1,
    )
    transport = SimpleNamespace(
        controller_context_archive=archive,
        controller_context_snapshot=snaps[0],
        config={},
    )
    rollout = SimpleNamespace(phase="done", tick=3, episode="ep")
    before = copy.deepcopy(policy.messages)
    returned = (result, images(), [])
    capture_terminal_from_dispatch(
        policy, transport, rollout, assistant()["tool_calls"][0], returned
    )
    assert policy.messages == before and returned[0] == terminal_result()
    seal_directory(root)
    report = select_snapshots(root, SPEC, diagnostic=True)
    assert [row["snapshot_kind"] for row in report["checkpoints"]] == [
        "decision_boundary",
        "terminal_delivery",
    ]
    checkpoint = report["checkpoints"][1]
    assert checkpoint["native_event_steps"] == [2]
    output = tmp_path / "terminal-context"
    export_snapshot_context(root, checkpoint, output, diagnostic=True)
    shutil.rmtree(root)
    loaded = load_snapshot_context(output)
    assert loaded["metadata"]["snapshot_kind"] == "terminal_delivery"
    text = json.dumps(loaded["payload"])
    assert "UNPROJECTED_HISTORY" not in text
    assert all(
        marker not in text
        for marker in (
            "native_score",
            "FUTURE_VIDEO",
            "GOLD",
            "MUTABLE_HISTORY",
            "private_truth",
        )
    )


def test_multiple_events_inside_final_tool_merge_into_one_terminal_question(tmp_path):
    root, archive, snaps = episode(tmp_path, ticks=(0,), seal=False)
    result = terminal_result()
    path = "controller/minimax_workspace/call_00000_result.json"
    write_new(root / path, result)
    capture_terminal_delivery(
        archive.root,
        snaps[0],
        assistant=assistant(),
        tool_results=[
            dict(
                role="tool", tool_call_id="action-final", content=wire(result).decode()
            )
        ],
        attachments=images(),
        native_tick=3,
        episode_id="ep",
        image_config={},
        tool_result_paths=[path],
    )
    seal_directory(root)
    report = select_snapshots(root, SPEC, diagnostic=True)
    assert len(report["checkpoints"]) == 1
    row = report["checkpoints"][0]
    assert row["snapshot_kind"] == "terminal_delivery"
    assert row["native_event_steps"] == [1, 2] and row["observation_delays"] == [2, 1]
    assert len(row["native_event_ids"]) == 2
    assert not any(
        item.get("reason") == "no_subsequent_actual_complete_request"
        for item in report["exclusions"]
    )


@pytest.mark.parametrize("mutation", ["future_cutoff", "clear_diagnostic"])
def test_export_refuses_forged_checkpoint_cutoff_or_cleared_diagnostic(
    tmp_path, mutation
):
    root, _, _ = episode(tmp_path)
    checkpoint = select_snapshots(root, SPEC, diagnostic=True)["checkpoints"][0]
    if mutation == "future_cutoff":
        checkpoint["cutoff_native_step"] = 999
    else:
        checkpoint["diagnostic_only"] = False
    with pytest.raises(SnapshotEvidenceInvalid, match="cutoff|diagnostic"):
        export_snapshot_context(root, checkpoint, tmp_path / "forged", diagnostic=True)


@pytest.mark.parametrize(
    "mutation",
    [
        "future_cutoff",
        "checkpoint_projection",
        "clear_diagnostic",
        "primary_eligibility",
        "future_event",
    ],
)
def test_resealed_wrapper_cannot_relabel_historical_cutoff_or_diagnostic_provenance(
    tmp_path, mutation
):
    from agentbench.storage import read_json

    root, _, _ = episode(tmp_path)
    checkpoint = select_snapshots(root, SPEC, diagnostic=True)["checkpoints"][0]
    output = tmp_path / "context"
    export_snapshot_context(root, checkpoint, output, diagnostic=True)
    path = output / "private/metadata.json"
    value = read_json(path)
    if mutation == "future_cutoff":
        value["cutoff_native_step"] = value["checkpoint"]["cutoff_native_step"] = 4
        value["checkpoint"]["observation_delays"] = [3, 2]
    elif mutation == "checkpoint_projection":
        value["checkpoint"]["cutoff_native_step"] = 4
    elif mutation == "clear_diagnostic":
        value["diagnostic_only"] = False
    elif mutation == "primary_eligibility":
        value["primary_column_eligible"] = False
    else:
        value["checkpoint"]["native_event_steps"] = [1, 4]
        value["checkpoint"]["observation_delays"] = [2, -1]
    path.unlink()
    write_new(path, value)
    (output / "EVIDENCE_MANIFEST.json").unlink()
    seal_directory(output)
    with pytest.raises(
        SnapshotEvidenceInvalid, match="cutoff|checkpoint|diagnostic|eligibility"
    ):
        load_snapshot_context(output)


