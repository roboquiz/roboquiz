"""Provider-neutral milestone archive checks without inference or a simulator."""

import copy
import hashlib
import json
import stat

import numpy as np
import pytest

from agentbench.controller_context import restore_payload, verify_context_snapshot
from agentbench.native16 import archive as subject
from agentbench.snapshot_v3.evidence import SnapshotEvidenceInvalid
from agentbench.snapshot_v3.terminal import capture_terminal_delivery
from agentbench.storage import (
    file_sha,
    read_json,
    seal_directory,
    verify_directory,
    write_new,
)
from test_snapshot_v3_evidence import assistant, episode, images, terminal_result, wire


def replace(path, value):
    path.write_text(json.dumps(value))


def fixture(
    tmp_path,
    monkeypatch,
    *,
    ticks=(3,),
    statuses=None,
    mode="transition",
    terminal=False,
    native_success=False,
):
    root, context, snaps = episode(tmp_path, ticks=ticks, statuses=statuses, seal=False)
    monkeypatch.setattr(subject, "AUDITED_NATIVE_SHA256", {})
    # These selector fixtures use an intentionally tiny synthetic native source;
    # the separate instruction-contract suite tests real table bindings.
    monkeypatch.setattr(subject, "verify_instruction", lambda *args: [])
    result = read_json(root / "result.json")
    result.update(
        diagnostic_only=False,
        status="failure",
        instruction={"model_facing": "Stack the bowls."},
    )
    replace(root / "result.json", result)
    worker = read_json(root / "controller/minimax_workspace/worker.json")
    worker["diagnostic_only"] = False
    replace(root / "controller/minimax_workspace/worker.json", worker)
    source_bytes = b"# pinned native task source; never executed\n"
    source_path = "private/native_source_archive/task.py"
    (root / source_path).parent.mkdir(parents=True, exist_ok=True)
    (root / source_path).write_bytes(source_bytes)
    digest = hashlib.sha256(source_bytes).hexdigest()
    task = dict(
        task="stack_bowls",
        native_source=dict(
            relative_path="task/RoboDojo/tasks/stack_bowls.py", sha256=digest
        ),
    )
    write_new(
        root / "private/native_sources.json",
        dict(
            source_archive={
                task["native_source"]["relative_path"]: dict(
                    path=source_path, sha256=digest
                )
            }
        ),
    )
    write_new(
        root / "private/initial_provenance.json",
        dict(
            source_manifest_sha256="a" * 64,
            layout_sha256="b" * 64,
            source_episode_id="source-scene",
        ),
    )
    layout = dict(
        layout_id=121,
        manifest_sha256="a" * 64,
        layout_sha256="b" * 64,
        source_episode_id="source-scene",
        slots=[
            dict(
                stage_id=f"STAGE_{index}",
                slot_id=f"stack_bowls/121/STAGE_{index}",
                trigger=dict(mode=mode, native_score_entry_index=index),
            )
            for index in range(2)
        ],
    )
    contract = read_json(root / "private/process_capture_contract.json")
    original = copy.deepcopy(contract["native_reward_registration"]["score_list"][0])
    contract["native_reward_registration"]["score_meta"][0]["mode"] = mode
    replace(root / "private/process_capture_contract.json", contract)
    for step in range(4):
        path = root / f"private/process_trace/step-{step:06d}.json"
        row = read_json(path)
        count = row["reward_state"]["score_completed_count"][0]
        row["reward_state"]["score_meta"][0]["mode"] = mode
        if mode in {"by_count", "paired"}:
            row["reward_state"]["score_list"] = [original[count:]]
        if native_success:
            row["reward_state"]["environment"]["end_flag"] = [step == 3]
        truth_path = f"private/sim_trace/step-{step:06d}.json"
        write_new(
            root / truth_path, dict(episode_id="ep", native_step_id=step, objects={})
        )
        row["truth"] = dict(path=truth_path, sha256=file_sha(root / truth_path))
        replace(path, row)
    if terminal:
        original_return = terminal_result()
        audit_path = "controller/minimax_workspace/call_00000_result.json"
        write_new(root / audit_path, original_return)
        capture_terminal_delivery(
            context.root,
            snaps[0],
            assistant=assistant(),
            tool_results=[
                dict(
                    role="tool",
                    tool_call_id="action-final",
                    content=wire(original_return).decode(),
                )
            ],
            attachments=images(),
            native_tick=3,
            episode_id="ep",
            image_config={},
            tool_result_paths=[audit_path],
        )
    seal_directory(root)
    return root, task, layout


def test_zero_score_entry_and_delayed_multi_event_first_return(tmp_path, monkeypatch):
    root, task, layout = fixture(tmp_path, monkeypatch)
    selection = subject.inspect_episode(root, task, layout)
    assert selection["registration"]["score_meta"][0]["gradient"] == [0, 100]
    assert [event["native_event_step"] for event in selection["events"]] == [1, 2]
    assert len(selection["checkpoints"]) == 1
    point = selection["checkpoints"][0]
    assert point["eligible"] and point["cutoff_native_step"] == 3
    assert (
        point["event_stage_ids"]
        == point["completed_stage_ids"]
        == ["STAGE_0", "STAGE_1"]
    )
    assert point["observation_delays"] == [2, 1]
    assert (
        selection["model_inference_calls"]
        == selection["physical_control_steps_added"]
        == 0
    )


def test_maps_first_real_return_before_later_normal_response(tmp_path, monkeypatch):
    root, task, layout = fixture(
        tmp_path, monkeypatch, ticks=(2, 3), statuses=("error", "normal")
    )
    selection = subject.inspect_episode(root, task, layout)
    point = selection["checkpoints"][0]
    assert point["snapshot_id"] == "000000" and point["cutoff_native_step"] == 2
    assert (
        not point["eligible"]
        and "original_request_has_error_record" in point["reasons"]
    )


def test_unsent_request_is_not_a_return_boundary(tmp_path, monkeypatch):
    root, task, layout = fixture(
        tmp_path, monkeypatch, ticks=(2, 3), statuses=("prepared", "normal")
    )
    point = subject.inspect_episode(root, task, layout)["checkpoints"][0]
    assert point["snapshot_id"] == "000001" and point["cutoff_native_step"] == 3


@pytest.mark.parametrize("mode", ["by_count", "paired"])
def test_actual_entry_identity_is_used_for_count_and_paired_modes(
    tmp_path, monkeypatch, mode
):
    root, task, layout = fixture(tmp_path, monkeypatch, mode=mode)
    selection = subject.inspect_episode(root, task, layout)
    assert [event["entry_index"] for event in selection["events"]] == [0, 1]
    assert selection["checkpoints"][0]["completed_stage_ids"] == ["STAGE_0", "STAGE_1"]


def test_missing_return_retains_reached_slots_as_blocked(tmp_path, monkeypatch):
    root, task, layout = fixture(tmp_path, monkeypatch, ticks=(0,))
    selection = subject.inspect_episode(root, task, layout)
    assert len(selection["events"]) == 2
    assert len(selection["checkpoints"]) == 2
    assert all(
        not point["eligible"] and point["snapshot_kind"] == "missing_return"
        for point in selection["checkpoints"]
    )


def test_initial_true_success_never_substitutes_for_consumed_score_entry(
    tmp_path, monkeypatch
):
    root, task, layout = fixture(tmp_path, monkeypatch, native_success=True)
    selection = subject.inspect_episode(root, task, layout)
    assert [event["collection"] for event in selection["events"]] == [
        "score_list",
        "score_list",
    ]


def test_whole_task_success_requires_actual_native_end_flag(tmp_path, monkeypatch):
    root, task, layout = fixture(tmp_path, monkeypatch)
    layout["slots"] = [
        dict(
            stage_id="DONE",
            slot_id="stack_bowls/121/DONE",
            trigger=dict(mode="native_success"),
        )
    ]
    assert subject.inspect_episode(root, task, layout)["events"] == []
    (root / "EVIDENCE_MANIFEST.json").unlink()
    path = root / "private/process_trace/step-000003.json"
    row = read_json(path)
    row["reward_state"]["environment"]["end_flag"] = [True]
    replace(path, row)
    seal_directory(root)
    selected = subject.inspect_episode(root, task, layout)
    assert [event["native_event_step"] for event in selected["events"]] == [3]


def test_bound_native_formal_success_is_terminal_proof_but_not_a_score_entry(
    tmp_path, monkeypatch
):
    root, task, layout = fixture(tmp_path, monkeypatch)
    (root / "EVIDENCE_MANIFEST.json").unlink()
    path = root / "result.json"
    result = read_json(path)
    result["source_episode_id"] = "source-scene"
    replace(path, result)
    write_new(
        root / "sim/evaluation_outcome.json",
        dict(
            complete=True,
            valid_for_success_rate=True,
            status="native_completed",
            native_success=True,
            native_control_steps=3,
            evaluation_case=dict(source_episode_id="source-scene"),
        ),
    )
    seal_directory(root)
    assert [
        event["collection"]
        for event in subject.inspect_episode(root, task, layout)["events"]
    ] == ["score_list", "score_list"]
    layout["slots"] = [
        dict(
            stage_id="DONE",
            slot_id="stack_bowls/121/DONE",
            trigger=dict(mode="native_success"),
        )
    ]
    selection = subject.inspect_episode(root, task, layout)
    assert [event["native_event_step"] for event in selection["events"]] == [3]
    assert subject.load_checkpoint_state(root, selection["checkpoints"][0], selection)[
        "formal_outcome"
    ]["verified"]


def test_press_segments_follow_expanded_native_queue(tmp_path, monkeypatch):
    root, task, layout = fixture(tmp_path, monkeypatch)
    (root / "EVIDENCE_MANIFEST.json").unlink()
    programs = [
        ["check", {"label": label}]
        for label in ["button0"] * 4
        + ["button2"] * 2
        + ["button1"] * 2
        + ["button2"] * 2
    ]
    path = root / "private/process_capture_contract.json"
    contract = read_json(path)
    contract["native_reward_registration"]["check_list"] = [programs]
    replace(path, contract)
    for step, count in enumerate((0, 6, 10, 10)):
        path = root / f"private/process_trace/step-{step:06d}.json"
        row = read_json(path)
        row["reward_state"]["check_list"] = [programs[count:]]
        replace(path, row)
    for slot in layout["slots"]:
        slot["trigger"]["mode"] = "native_check_segment"
    seal_directory(root)
    selection = subject.inspect_episode(root, task, layout)
    assert [event["entry_index"] for event in selection["events"]] == [0, 1]
    assert all(event["collection"] == "check_list" for event in selection["events"])


def test_generic_provider_uses_sealed_profile_without_old_allowlist(
    tmp_path, monkeypatch
):
    root, task, layout = fixture(tmp_path, monkeypatch)
    (root / "EVIDENCE_MANIFEST.json").unlink()
    path = root / "controller/minimax_workspace/worker.json"
    worker = read_json(path)
    worker["model_profile"] = dict(
        provider="openai-compatible",
        model="fixture/model",
        base_url="https://provider.invalid",
        reasoning_effort="high",
    )
    replace(path, worker)
    seal_directory(root)
    selection = subject.inspect_episode(root, task, layout)
    assert selection["model_identity"]["provider"] == "openai-compatible"
    assert selection["model_identity"]["reasoning_effort"] == "high"
    assert selection["checkpoints"][0]["eligible"]


def test_generic_api_routing_alias_is_bound_to_sealed_host_metadata(
    tmp_path, monkeypatch
):
    root, task, layout = fixture(tmp_path, monkeypatch)
    (root / "EVIDENCE_MANIFEST.json").unlink()
    path = root / "controller/minimax_workspace/worker.json"
    worker = read_json(path)
    worker.pop("accepted_response_models")
    worker["model_profile"] = dict(
        provider="openai-compatible",
        model="fixture/model",
        base_url="https://provider.invalid",
    )
    replace(path, worker)
    seal_directory(root)
    selection = subject.inspect_episode(root, task, layout)
    assert selection["model_identity"]["accepted_response_models"] == [
        "fixture/model",
        "fixture/version",
    ]
    assert (
        selection["model_identity"]["response_alias_scope"]
        == "sealed_host_response_metadata_and_request_model"
    )
    assert selection["checkpoints"][0]["eligible"]


def test_restore_is_independent_exact_private_and_excludes_current_response(
    tmp_path, monkeypatch
):
    root, task, layout = fixture(tmp_path, monkeypatch)
    selection = subject.inspect_episode(root, task, layout)
    point = selection["checkpoints"][0]
    target = tmp_path / "restored"
    metadata = subject.restore_checkpoint(root, point, target)
    verify_directory(target)
    assert (
        file_sha(target / metadata["payload_path"]) == point["historical_wire_sha256"]
    )
    original = restore_payload(root / subject.ARCHIVE, point["snapshot_id"])
    copied = restore_payload(target / "historical_archive", point["snapshot_id"])
    assert copied == original
    assert verify_context_snapshot(target / "historical_archive", point["snapshot_id"])[
        "verified"
    ]
    assert read_json(target / "vqa_seed.json")["tool_choice"] == "none"
    assert not list(target.rglob("responses"))
    assert (
        "OPAQUE_CURRENT_RESPONSE_NEVER_IN_REQUEST"
        not in (target / "historical_payload.json").read_text()
    )
    assert stat.S_IMODE(target.stat().st_mode) == 0o700
    assert all(
        stat.S_IMODE(path.stat().st_mode) == 0o600
        for path in target.rglob("*")
        if path.is_file()
    )
    with pytest.raises(FileExistsError):
        subject.restore_checkpoint(root, point, target)
    with pytest.raises(SnapshotEvidenceInvalid, match="outside_source"):
        subject.restore_checkpoint(root, point, root / "new")


def test_load_checkpoint_state_binds_truth_and_causal_motion_prefix(
    tmp_path, monkeypatch
):
    root, task, layout = fixture(tmp_path, monkeypatch)
    (root / "EVIDENCE_MANIFEST.json").unlink()
    write_new(
        root / "controller/history.json",
        [
            dict(
                decision=1,
                start_tick=0,
                end_tick=2,
                response=dict(arm="left", mode="gripper", reason="DO_NOT_USE_AS_TRUTH"),
                executed_steps=2,
            ),
            dict(
                decision=2,
                start_tick=2,
                end_tick=5,
                response=dict(arm="right", mode="gripper"),
                executed_steps=3,
            ),
            # A rejected command issued by the response to the current request
            # shares this cutoff tick, but was never in its causal history.
            dict(
                decision=3,
                start_tick=3,
                end_tick=3,
                response=dict(arm="right", mode="gripper", gripper_closed=True),
                executed_steps=0,
            ),
            dict(
                decision=4,
                start_tick=1,
                end_tick=2,
                response=dict(arm="right", mode="gripper", gripper_closed=True),
                executed_steps=0,
            ),
        ],
    )
    seal_directory(root)
    selection = subject.inspect_episode(root, task, layout)
    state = subject.load_checkpoint_state(root, selection["checkpoints"][0], selection)
    assert [frame["native_step_id"] for frame in state["frames"]] == [0, 1, 2, 3]
    assert [truth["native_step_id"] for truth in state["truths"]] == [0, 1, 2, 3]
    assert len(state["motion_history"]) == 1
    assert "reason" not in state["motion_history"][0]["response"]
    assert (
        len(state["public_frames"]) == 1
        and len(state["public_frames"][0]["images"]) == 3
    )


def test_actual_terminal_capture_can_supply_unique_return_context(
    tmp_path, monkeypatch
):
    root, task, layout = fixture(
        tmp_path, monkeypatch, ticks=(0,), terminal=True, native_success=True
    )
    layout["slots"] = [
        dict(
            stage_id="DONE",
            slot_id="stack_bowls/121/DONE",
            trigger=dict(mode="native_success"),
        )
    ]
    selection = subject.inspect_episode(root, task, layout)
    point = selection["checkpoints"][0]
    assert point["snapshot_kind"] == "terminal_delivery" and point["eligible"]
    metadata = subject.restore_checkpoint(root, point, tmp_path / "terminal_copy")
    payload = read_json(tmp_path / "terminal_copy" / metadata["payload_path"])
    assert len(payload["messages"]) > 4
    assert "FUTURE_VIDEO" not in json.dumps(payload)
    assert not list((tmp_path / "terminal_copy").rglob("responses"))


@pytest.mark.parametrize(
    "name",
    [
        "private/process_trace/step-000002.json",
        "private/native_source_archive/task.py",
        "private/controller_context/requests/000000.json",
        "private/initial_provenance.json",
    ],
)
def test_changed_or_missing_causal_evidence_is_not_unreached_zero(
    tmp_path, monkeypatch, name
):
    root, task, layout = fixture(tmp_path, monkeypatch)
    path = root / name
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(SnapshotEvidenceInvalid, match="changed_or_unsealed"):
        subject.inspect_episode(root, task, layout)


def test_missing_native_frame_gap_is_rejected_even_in_resealed_episode(
    tmp_path, monkeypatch
):
    root, task, layout = fixture(tmp_path, monkeypatch)
    (root / "EVIDENCE_MANIFEST.json").unlink()
    (root / "private/process_trace/step-000001.json").unlink()
    seal_directory(root)
    with pytest.raises(SnapshotEvidenceInvalid, match="step_gap"):
        subject.inspect_episode(root, task, layout)


def test_current_v4_manifest_name_is_supported_without_resealing(tmp_path, monkeypatch):
    root, task, layout = fixture(tmp_path, monkeypatch)
    (root / "EVIDENCE_MANIFEST.json").rename(root / "manifest.json")
    selection = subject.inspect_episode(root, task, layout)
    assert selection["source_manifest_sha256"] == file_sha(root / "manifest.json")
    assert selection["checkpoints"][0]["eligible"]
    subject.restore_checkpoint(root, selection["checkpoints"][0], tmp_path / "restored")


def test_raw_finger_mean_and_particles_are_bound_to_exact_tick(tmp_path, monkeypatch):
    from agentbench.process_evidence import GOAL_PHYSICAL_SCHEMA

    root, task, layout = fixture(tmp_path, monkeypatch)
    (root / "EVIDENCE_MANIFEST.json").unlink()
    for step in range(4):
        physical = f"private/process_robot_state/step-{step:06d}.npz"
        path = root / physical
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            schema=np.array(GOAL_PHYSICAL_SCHEMA),
            episode_id=np.array("ep"),
            native_step_id=np.array(step, dtype=np.int64),
            arm_joint_positions_rad=np.zeros((2, 6)),
            finger_joint_positions_m=np.array([[0.0, 0.044], [0.011, 0.011]]),
            eef_poses_environment_wxyz=np.array([[0, 0, 0, 1, 0, 0, 0]] * 2),
            gripper_scale_m=np.array([[0.0, 0.044]] * 2),
            gripper_move_sign=np.array([1, -1], dtype=np.int64),
            finger_joint_drive_targets_m=np.zeros((2, 2)),
            drive_target_available=np.array([False, False]),
        )
        particles = f"private/particles/step-{step:06d}.npz"
        path = root / particles
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, positions=np.ones((2, 3)) * step)
        frame_path = root / f"private/process_trace/step-{step:06d}.json"
        frame = read_json(frame_path)
        frame["robot_physical_source"] = dict(
            schema=GOAL_PHYSICAL_SCHEMA, path=physical, sha256=file_sha(root / physical)
        )
        frame["particles"] = [
            dict(
                status="captured",
                label="target",
                array="positions",
                kind="Garment",
                path=particles,
                sha256=file_sha(root / particles),
            )
        ]
        replace(frame_path, frame)
    seal_directory(root)
    selection = subject.inspect_episode(root, task, layout)
    view = subject.load_checkpoint_state(root, selection["checkpoints"][0], selection)
    assert view["frames"][-1]["_native_gripper_open_normalized"] == [0.5, 0.25]
    assert np.array_equal(view["particles"][(3, "target")], np.ones((2, 3)) * 3)
    assert "_native_gripper_open_normalized" not in read_json(
        root / "private/process_trace/step-000003.json"
    )


def test_diag_taint_remains_blocked_instead_of_unreached(tmp_path, monkeypatch):
    root, task, layout = fixture(tmp_path, monkeypatch)
    (root / "EVIDENCE_MANIFEST.json").unlink()
    path = root / "controller/minimax_workspace/worker.json"
    value = read_json(path)
    value["pilot_only"] = True
    replace(path, value)
    seal_directory(root)
    selection = subject.inspect_episode(root, task, layout)
    assert len(selection["events"]) == 2 and not selection["verified"]
    assert selection["checkpoints"][0]["reasons"] == ["source_is_diagnostic"]


def test_instruction_contract_failure_blocks_source_without_deleting_events(
    tmp_path, monkeypatch
):
    root, task, layout = fixture(tmp_path, monkeypatch)
    calls = []

    def instruction_contract(result, receipt, task_name, objects):
        calls.append((result["episode_id"], receipt, task_name, objects))
        return ["instruction_v2_receipt_unavailable"]

    monkeypatch.setattr(subject, "verify_instruction", instruction_contract)
    selection = subject.inspect_episode(root, task, layout)
    assert calls == [("ep", None, "stack_bowls", {})]
    assert selection["reasons"] == ["instruction_v2_receipt_unavailable"]
    assert len(selection["events"]) == 2
    assert not selection["checkpoints"][0]["eligible"]
    assert selection["checkpoints"][0]["completed_stage_ids"] == ["STAGE_0", "STAGE_1"]
