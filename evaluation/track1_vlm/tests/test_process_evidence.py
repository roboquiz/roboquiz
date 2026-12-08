"""Cross-file process recording and causal readers require no simulator or API."""

from copy import deepcopy

import numpy as np
import pytest

from agentbench.process_evidence import (
    ProcessEvidenceInvalid,
    open_process_prefix,
    verify_process_evidence,
    verify_initial_process_capture,
)
from agentbench.storage import file_sha, read_json, seal_directory, write_new


CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")


def descriptor(root, path):
    return {"path": path, "sha256": file_sha(root / path)}


def sample_recording(root, steps=2):
    write_new(
        root / "sim/reset.json",
        {"episode_id": "episode-a", "step_id": 0, "metadata": {"control_dt": 0.04}},
    )
    write_new(
        root / "sim/summary.json",
        {
            "episode_id": "episode-a",
            "step_id": steps,
            "video_frames": steps + 1,
            "native_score": 0.7,
            "control_dt": 0.04,
        },
    )
    write_new(root / "sim/evaluation_outcome.json", {"native_control_steps": steps})
    core = [
        "observation",
        "truth",
        "measurements",
        "reward_observer",
        "reward_state",
        "object_metadata",
    ]
    caps = {key: {"required": True, "status": "captured"} for key in core}
    write_new(
        root / "private/process_capture_contract.json",
        {
            "schema": "agentbench.process-capture-contract.v1",
            "frame_schema": "agentbench.process-frame.v1",
            "required_channels": core,
            "episode_id": "episode-a",
            "task_name": "store_tools_in_toolbox",
            "object_metadata": {},
            "capabilities": caps,
        },
    )
    for step in range(steps + 1):
        obs_path = f"sim/episode-a/observations/{step:06d}.npz"
        (root / obs_path).parent.mkdir(parents=True, exist_ok=True)
        arrays = {key: np.full((2, 3, 3), step, np.uint8) for key in CAMERAS}
        arrays.update(
            states=np.zeros(14, np.float32),
            eef_positions=np.zeros((2, 3), np.float32),
            eef_quaternions_wxyz=np.array([[1, 0, 0, 0]] * 2, np.float32),
            instruction="put objects away",
        )
        np.savez_compressed(root / obs_path, **arrays)
        truth_path = f"private/sim_trace/step-{step:06d}.json"
        write_new(
            root / truth_path,
            {
                "episode_id": "episode-a",
                "native_step_id": step,
                "native_success": step == steps,
                "native_progress_score": 0.7,
                "objects": {"secret": {"pose": [1, 2, 3, 1, 0, 0, 0]}},
            },
        )
        if step:
            write_new(
                root / f"sim/episode-a/action_{step - 1:06d}.json",
                {
                    "step_id": step,
                    "executed_action": [0.0] * 14,
                    "success": step == steps,
                    "terminated": step == steps,
                    "source": "gpt_eef",
                    "valid": True,
                    "obs": {"states": [0.0] * 14},
                },
            )
        cameras = {}
        for camera in CAMERAS:
            name = "cam_head" if camera == "cam_high" else camera
            cameras[name] = {
                "intrinsic_matrix": [[20, 0, 1], [0, 20, 1], [0, 0, 1]],
                "T_environment_camera_opencv": np.eye(4).tolist(),
                "image_shape_hwc": [2, 3, 3],
                "distortion_coefficients": [0.0] * 5,
            }
        row = {
            "schema": "agentbench.process-frame.v1",
            "episode_id": "episode-a",
            "task_name": "store_tools_in_toolbox",
            "native_step_id": step,
            "video_frame_index": step,
            "observation": descriptor(root, obs_path),
            "truth": descriptor(root, truth_path),
            "measurements": {
                "coordinate_frame": "environment_origin",
                "position_unit": "m",
                "quaternion_order": "wxyz",
                "cameras": cameras,
                "robot_measured_state": {
                    **{
                        f"{arm}_arm_joint_state": [0.0] * 6 for arm in ("left", "right")
                    },
                    **{f"{arm}_ee_joint_state": [0.0] for arm in ("left", "right")},
                    **{
                        f"{arm}_arm_ee_pose": [0, 0, 0, 1, 0, 0, 0]
                        for arm in ("left", "right")
                    },
                },
                "table_plane": None,
            },
            "preceding_action_path": (
                f"sim/episode-a/action_{step - 1:06d}.json" if step else None
            ),
            "preceding_action_status": (
                "pending_native_write" if step else "not_applicable"
            ),
            "clock": {
                "native_control_dt": 0.04,
                "nominal_time_seconds": step * 0.04,
                "actual_sim_time_seconds": 10 + step * 0.04,
                "actual_physics_step_index": step + 20,
                "episode_actual_time_seconds": step * 0.04,
                "wall_utc": "2026-10-14T00:00:00Z",
            },
            "capabilities": deepcopy(caps),
            "particles": [],
            "reward_state": {
                "check_list": [[]],
                "final_check_list": [[]],
                "trigger_check_list": [[]],
                "parser": {
                    "pre_state": [{}],
                    "robot_origin_endpose": [{}],
                    "joint_ratio_transition_state": [{}],
                },
            },
            "events": [],
            "object_metadata": {},
            "object_states": {},
        }
        write_new(root / f"private/process_trace/step-{step:06d}.json", row)
    return root


def replace_json(path, transform):
    row = read_json(path)
    transform(row)
    path.unlink()
    write_new(path, row)


def frame(root, step=1):
    return root / f"private/process_trace/step-{step:06d}.json"


def test_complete_evidence_is_verified_without_mutating_native_score(tmp_path):
    root = sample_recording(tmp_path / "episode")
    before = (root / "sim/summary.json").read_bytes()
    receipt = verify_process_evidence(root)
    assert receipt["verified"] and receipt["core_verified"]
    assert receipt["task_signal_status"] == "complete"
    assert receipt["native_control_steps"] == 2
    assert receipt["verified_frames"] == 3
    assert receipt["actions"][0]["sha256"] == file_sha(
        root / "sim/episode-a/action_000000.json"
    )
    assert receipt["native_task_score_modified"] is False
    assert (root / "sim/summary.json").read_bytes() == before
    assert read_json(root / "process_evidence_verification.json") == receipt
    assert verify_process_evidence(root) == receipt


def test_legacy_evidence_is_unavailable_without_new_file_or_native_changes(tmp_path):
    write_new(tmp_path / "sim/summary.json", {"native_score": 1.0})
    seal_directory(tmp_path)
    files = sorted(str(p) for p in tmp_path.rglob("*"))
    value = verify_process_evidence(tmp_path)
    assert value["status"] == "unavailable" and not value["core_verified"]
    assert files == sorted(str(p) for p in tmp_path.rglob("*"))
    with pytest.raises(ProcessEvidenceInvalid, match="capture_missing"):
        open_process_prefix(tmp_path, 0)


@pytest.mark.parametrize("step", [0, 1, 2])
def test_missing_native_frame_fails_closed(tmp_path, step):
    root = sample_recording(tmp_path)
    frame(root, step).unlink()
    with pytest.raises(ProcessEvidenceInvalid, match="frame_inventory"):
        verify_process_evidence(root)
    assert not (root / "process_evidence_verification.json").exists()


@pytest.mark.parametrize(
    "change,reason",
    [
        (lambda x: x.update(episode_id="wrong"), "frame_identity"),
        (lambda x: x.update(native_step_id=2), "frame_identity"),
        (lambda x: x.update(video_frame_index=0), "frame_identity"),
        (lambda x: x["observation"].update(sha256="0" * 64), "checksum"),
        (lambda x: x["truth"].update(sha256="0" * 64), "checksum"),
        (
            lambda x: x.update(
                preceding_action_path="sim/episode-a/action_000001.json"
            ),
            "action_mapping",
        ),
        (
            lambda x: x["capabilities"]["observation"].update(status="unavailable"),
            "required_channel",
        ),
        (lambda x: x["measurements"]["cameras"].pop("cam_head"), "calibration"),
        (
            lambda x: x["measurements"]["cameras"]["cam_head"].update(
                image_shape_hwc=[3, 3, 3]
            ),
            "calibration",
        ),
    ],
)
def test_wrong_frame_bindings_are_never_usable(tmp_path, change, reason):
    root = sample_recording(tmp_path)
    replace_json(frame(root), change)
    with pytest.raises(ProcessEvidenceInvalid, match=reason):
        verify_process_evidence(root)


def test_actual_action_ack_step_is_checked_not_inferred_from_filename(tmp_path):
    root = sample_recording(tmp_path)
    replace_json(
        root / "sim/episode-a/action_000000.json", lambda x: x.update(step_id=0)
    )
    with pytest.raises(ProcessEvidenceInvalid, match="action_ack"):
        verify_process_evidence(root)


@pytest.mark.parametrize("key", ["states", "eef_positions", "eef_quaternions_wxyz"])
def test_missing_public_array_is_recording_fault(tmp_path, key):
    root = sample_recording(tmp_path)
    p = root / "sim/episode-a/observations/000001.npz"
    with np.load(p, allow_pickle=False) as obs:
        arrays = {k: obs[k] for k in obs.files if k != key}
    np.savez_compressed(p, **arrays)
    replace_json(
        frame(root),
        lambda x: x.update(observation=descriptor(root, str(p.relative_to(root)))),
    )
    with pytest.raises(ProcessEvidenceInvalid, match="observation_arrays"):
        verify_process_evidence(root)


@pytest.mark.parametrize("kind", ["nonfinite", "wrong_shape", "missing_camera"])
def test_bad_observation_bytes_cannot_pass_with_updated_descriptor(tmp_path, kind):
    root = sample_recording(tmp_path)
    p = root / "sim/episode-a/observations/000001.npz"
    with np.load(p, allow_pickle=False) as obs:
        arrays = {k: obs[k] for k in obs.files}
    if kind == "nonfinite":
        arrays["states"][0] = np.nan
    elif kind == "wrong_shape":
        arrays["states"] = np.zeros(13)
    else:
        arrays.pop("cam_high")
    np.savez_compressed(p, **arrays)
    replace_json(
        frame(root),
        lambda x: x.update(observation=descriptor(root, str(p.relative_to(root)))),
    )
    with pytest.raises(ProcessEvidenceInvalid, match="observation_arrays"):
        verify_process_evidence(root)


@pytest.mark.parametrize("path", ["../outside.npz", "/absolute/observations.npz"])
def test_evidence_descriptor_cannot_escape_episode(tmp_path, path):
    root = sample_recording(tmp_path)
    replace_json(frame(root), lambda x: x["observation"].update(path=path))
    with pytest.raises(ProcessEvidenceInvalid, match="path"):
        verify_process_evidence(root)


def test_particle_sidecar_is_checked_and_optional_absence_is_explicit(tmp_path):
    root = sample_recording(tmp_path)
    p = root / "private/process_particles/000001-cloth.npz"
    p.parent.mkdir()
    np.savez_compressed(p, positions=np.zeros((4, 3), np.float32))
    particle = {
        "label": "cloth",
        "kind": "Garment",
        "status": "captured",
        **descriptor(root, str(p.relative_to(root))),
        "array": "positions",
        "coordinate_frame": "world",
        "source": "live_tensor",
        "backend_verified": True,
    }
    replace_json(frame(root), lambda x: x["particles"].append(particle))
    receipt = verify_process_evidence(root, write_receipt=False)
    assert receipt["verified"]
    p.write_bytes(b"changed particle arrays")
    with pytest.raises(ProcessEvidenceInvalid, match="checksum"):
        verify_process_evidence(root)


def test_unsealed_source_cannot_produce_public_prefix(tmp_path):
    root = sample_recording(tmp_path)
    with pytest.raises(ProcessEvidenceInvalid, match="source_seal"):
        open_process_prefix(root, 1)


def test_sealed_prefix_never_exports_private_or_future_evidence(tmp_path):
    root = sample_recording(tmp_path)
    verify_process_evidence(root)
    seal_directory(root)
    source_hash = file_sha(root / "EVIDENCE_MANIFEST.json")
    value = open_process_prefix(root, 1)
    assert value["cutoff_step"] == 1
    assert [row["step_id"] for row in value["frames"]] == [0, 1]
    assert value["actions"] == [{"step_id": 1, "executed_action": [0.0] * 14}]
    assert len(value["frames"][0]["images"]) == 3
    assert "000002" not in str(value)
    for token in (
        "private",
        "reward",
        "native_success",
        "terminated",
        "video",
        "verified_frames",
        "native_control_steps",
    ):
        assert token not in str(value)
    assert file_sha(root / "EVIDENCE_MANIFEST.json") == source_hash
    assert verify_process_evidence(root)["verified"]


@pytest.mark.parametrize("cutoff", [-1, 3, True, 0.5])
def test_invalid_cutoff_is_not_clamped_or_coerced(tmp_path, cutoff):
    root = sample_recording(tmp_path)
    seal_directory(root)
    with pytest.raises(ProcessEvidenceInvalid, match="cutoff"):
        open_process_prefix(root, cutoff)


def test_projection_rejects_private_measurement_fields_instead_of_forwarding(tmp_path):
    root = sample_recording(tmp_path)
    replace_json(
        frame(root), lambda x: x["measurements"].update(reference={"answer": "secret"})
    )
    seal_directory(root)
    with pytest.raises(ProcessEvidenceInvalid, match="public_measurements"):
        open_process_prefix(root, 1)


def test_source_seal_detects_frame_mutation_before_any_prefix_export(tmp_path):
    root = sample_recording(tmp_path)
    seal_directory(root)
    replace_json(frame(root), lambda x: x.update(reward_state={"changed": True}))
    with pytest.raises(ProcessEvidenceInvalid, match="source_seal"):
        open_process_prefix(root, 0)


def test_initial_gate_validates_step0_without_summary_or_actions(tmp_path):
    root = sample_recording(tmp_path, steps=0)
    (root / "sim/summary.json").unlink()
    receipt = verify_initial_process_capture(root, "episode-a")
    assert receipt["verified"] and receipt["core_verified"]
    assert not (root / "process_evidence_verification.json").exists()
    with pytest.raises(ProcessEvidenceInvalid, match="native_identity"):
        verify_initial_process_capture(root, "other")


def test_initial_gate_does_not_let_legacy_absence_pass(tmp_path):
    with pytest.raises(ProcessEvidenceInvalid, match="capture_missing"):
        verify_initial_process_capture(tmp_path, "episode-a")


def test_extra_depth_with_invalid_pixels_is_verified_but_not_public(tmp_path):
    root = sample_recording(tmp_path)
    p = root / "private/sensor_trace/step-000001.npz"
    p.parent.mkdir()
    np.savez_compressed(p, sensor_000=np.array([[1, np.inf], [np.nan, 2]], np.float32))
    descriptor_row = {
        **descriptor(root, str(p.relative_to(root))),
        "array_key": "sensor_000",
        "episode_id": "episode-a",
        "native_step_id": 1,
        "camera": "cam_head",
        "channel": "depth",
        "shape": [2, 2],
        "dtype": "float32",
        "finite_elements": 2,
        "nonfinite_elements": 2,
        "source": "existing_native_get_obs_packet",
        "info": {"unit": "m"},
        "info_status": "captured",
    }
    replace_json(frame(root), lambda x: x.update(extra_sensors=[descriptor_row]))
    receipt = verify_process_evidence(root)
    assert receipt["frames"][1]["extra_sensors"][0]["channel"] == "depth"
    seal_directory(root)
    assert "depth" not in str(open_process_prefix(root, 1))


@pytest.mark.parametrize(
    "change",
    [
        lambda x: x.update(native_step_id=2),
        lambda x: x.update(shape=[1, 2]),
        lambda x: x.update(finite_elements=0),
        lambda x: x.update(info_status="absent"),
    ],
)
def test_extra_sensor_descriptor_metadata_is_verified(tmp_path, change):
    root = sample_recording(tmp_path)
    p = root / "private/sensor_trace/step-000001.npz"
    p.parent.mkdir()
    np.savez_compressed(p, sensor_000=np.ones((2, 2), np.float32))
    row = {
        **descriptor(root, str(p.relative_to(root))),
        "array_key": "sensor_000",
        "episode_id": "episode-a",
        "native_step_id": 1,
        "camera": "cam_head",
        "channel": "depth",
        "shape": [2, 2],
        "dtype": "float32",
        "finite_elements": 4,
        "nonfinite_elements": 0,
        "source": "existing_native_get_obs_packet",
        "info": {"unit": "m"},
        "info_status": "captured",
    }
    change(row)
    replace_json(frame(root), lambda x: x.update(extra_sensors=[row]))
    with pytest.raises(ProcessEvidenceInvalid, match="extra_sensor"):
        verify_process_evidence(root)


def test_nested_measurement_private_payload_is_never_exported(tmp_path):
    root = sample_recording(tmp_path)
    replace_json(
        frame(root),
        lambda x: x["measurements"]["cameras"]["cam_head"].update(
            distortion_coefficients={"gold": 42}
        ),
    )
    seal_directory(root)
    with pytest.raises(ProcessEvidenceInvalid, match="public_measurements"):
        open_process_prefix(root, 1)


def test_required_particle_claim_without_sidecar_cannot_qualify(tmp_path):
    root = sample_recording(tmp_path)
    replace_json(
        frame(root),
        lambda x: x["capabilities"].update(
            {"particles:cloth": {"required": True, "status": "captured"}}
        ),
    )
    with pytest.raises(ProcessEvidenceInvalid, match="required_particle"):
        verify_process_evidence(root)


def test_events_cannot_claim_future_native_step(tmp_path):
    root = sample_recording(tmp_path)
    replace_json(
        frame(root),
        lambda x: x.update(
            events=[
                {
                    "kind": "predicate",
                    "status": "returned",
                    "sequence": 0,
                    "native_control_step": 2,
                }
            ]
        ),
    )
    with pytest.raises(ProcessEvidenceInvalid, match="native_events"):
        verify_process_evidence(root)


@pytest.mark.parametrize(
    "target,change,reason",
    [
        (
            "private/process_capture_contract.json",
            lambda x: x.update(episode_id="other"),
            "contract_identity",
        ),
        (
            "private/process_capture_contract.json",
            lambda x: x.update(task_name="other"),
            "contract_identity",
        ),
        ("sim/summary.json", lambda x: x.update(video_frames=2), "step_count"),
        (
            "sim/evaluation_outcome.json",
            lambda x: x.update(native_control_steps=1),
            "step_count",
        ),
        (
            "sim/episode-a/action_000000.json",
            lambda x: x.update(valid=False),
            "action_ack",
        ),
        (
            "sim/episode-a/action_000000.json",
            lambda x: x["obs"].update(states=[1.0] * 14),
            "state_binding",
        ),
        (
            "private/process_trace/step-000001.json",
            lambda x: x["reward_state"].pop("check_list"),
            "reward_state",
        ),
    ],
)
def test_independent_native_and_required_signal_bindings(
    tmp_path, target, change, reason
):
    root = sample_recording(tmp_path)
    replace_json(root / target, change)
    with pytest.raises(ProcessEvidenceInvalid, match=reason):
        verify_process_evidence(root)


def test_contract_labels_cannot_disappear_from_later_frames(tmp_path):
    root = sample_recording(tmp_path)
    metadata = {
        "block": {
            "kind": "Rigid",
            "metadata": {},
            "instance_config": {},
            "declared_config": {},
        }
    }
    replace_json(
        root / "private/process_capture_contract.json",
        lambda x: x.update(object_metadata=metadata),
    )
    replace_json(frame(root, 0), lambda x: x.update(object_metadata=metadata))
    with pytest.raises(ProcessEvidenceInvalid, match="object_metadata_missing"):
        verify_process_evidence(root)


def test_actual_process_recorder_schema_passes_the_shared_initial_gate(tmp_path):
    from types import SimpleNamespace

    from agentbench.runtime.process_capture import ProcessRecorder

    root = sample_recording(tmp_path, steps=0)
    previous = read_json(frame(root, 0))
    (root / "private/process_capture_contract.json").unlink()
    frame(root, 0).unlink()
    with np.load(root / previous["observation"]["path"], allow_pickle=False) as obs:
        arrays = {key: obs[key] for key in obs.files}
    calls = []
    manager = SimpleNamespace(
        check_list=[[]],
        final_check_list=[[]],
        trigger_check_list=[[]],
        func_parser=SimpleNamespace(
            pre_state=[{}], robot_origin_endpose=[{}], joint_ratio_transition_state=[{}]
        ),
        call_func_parser=lambda *args, **kwargs: calls.append("predicate") or 0.0,
        check_once=lambda *args, **kwargs: calls.append("check") or False,
    )
    env = SimpleNamespace(
        reward_manager=manager,
        take_action_cnt=[0],
        scene_manager=SimpleNamespace(
            get_objects=lambda **kwargs: {},
            layout_manager=SimpleNamespace(),
        ),
        sim=SimpleNamespace(current_time=10.0, current_time_step_index=20),
    )
    session = SimpleNamespace(
        episode_id="episode-a",
        step_id=0,
        metadata={"control_dt": 0.04},
        obs=arrays,
    )
    recorder = ProcessRecorder(env, {}, root, "store_tools_in_toolbox")
    recorder.install()
    recorder.record(
        session, truth_ref=previous["truth"], measurements=previous["measurements"]
    )
    assert calls == []
    assert verify_initial_process_capture(root, "episode-a")["verified"]
    assert verify_process_evidence(root)["verified"]


@pytest.mark.parametrize(
    "key",
    [
        "left_ee_joint_state",
        "right_ee_joint_state",
        "left_arm_ee_pose",
        "right_arm_ee_pose",
    ],
)
def test_all_robot_measurement_fields_bind_to_native_arrays(tmp_path, key):
    root = sample_recording(tmp_path)
    replace_json(
        frame(root),
        lambda x: x["measurements"]["robot_measured_state"][key].__setitem__(0, 1.0),
    )
    with pytest.raises(ProcessEvidenceInvalid, match="robot_binding"):
        verify_process_evidence(root)


@pytest.mark.parametrize(
    "key", ["pre_state", "robot_origin_endpose", "joint_ratio_transition_state"]
)
def test_missing_required_parser_cache_cannot_qualify(tmp_path, key):
    root = sample_recording(tmp_path)
    replace_json(frame(root), lambda x: x["reward_state"]["parser"].pop(key))
    with pytest.raises(ProcessEvidenceInvalid, match="parser_state"):
        verify_process_evidence(root)


@pytest.mark.parametrize(
    "target,change,reason",
    [
        (
            "sim/summary.json",
            lambda x: x.update(control_dt=0.08),
            "native_clock_binding",
        ),
        (
            "sim/reset.json",
            lambda x: x["metadata"].update(control_dt=0.08),
            "native_clock_binding",
        ),
        (
            "private/process_trace/step-000001.json",
            lambda x: x["clock"].update(
                native_control_dt=0.08, nominal_time_seconds=0.08
            ),
            "native_clock_binding",
        ),
        (
            "private/process_trace/step-000001.json",
            lambda x: x["clock"].update(actual_sim_time_seconds=9.0),
            "not_monotonic",
        ),
        (
            "private/process_trace/step-000001.json",
            lambda x: x["clock"].update(actual_physics_step_index=19),
            "not_monotonic",
        ),
        (
            "private/process_trace/step-000001.json",
            lambda x: x["clock"].update(episode_actual_time_seconds=0.4),
            "episode_clock_binding",
        ),
    ],
)
def test_clock_is_bound_to_native_dt_and_causal_sdk_history(
    tmp_path, target, change, reason
):
    root = sample_recording(tmp_path)
    replace_json(root / target, change)
    with pytest.raises(ProcessEvidenceInvalid, match=reason):
        verify_process_evidence(root)


def test_optional_actual_clock_can_be_unavailable_without_fabricating_time(tmp_path):
    root = sample_recording(tmp_path)
    for step in range(3):
        replace_json(
            frame(root, step),
            lambda x: x["clock"].update(
                actual_sim_time_seconds=None,
                actual_physics_step_index=None,
                episode_actual_time_seconds=None,
            ),
        )
    assert verify_process_evidence(root)["verified"]


def test_contract_cannot_omit_required_core_channels(tmp_path):
    root = sample_recording(tmp_path)
    replace_json(
        root / "private/process_capture_contract.json",
        lambda x: x.update(required_channels=["observation"]),
    )
    with pytest.raises(ProcessEvidenceInvalid, match="contract_invalid"):
        verify_process_evidence(root)


@pytest.mark.parametrize("where", ["parser", "metadata", "joints"])
def test_private_task_signals_cannot_contain_nonfinite_json(tmp_path, where):
    import json

    root = sample_recording(tmp_path)
    row = read_json(frame(root))
    if where == "parser":
        row["reward_state"]["parser"]["pre_state"][0]["invalid"] = float("nan")
    elif where == "metadata":
        row["object_metadata"]["invalid"] = {"metadata": {"position": float("inf")}}
    else:
        row["object_states"]["button"] = {"joints": {"position": float("inf")}}
    frame(root).write_text(json.dumps(row, allow_nan=True))
    with pytest.raises(ProcessEvidenceInvalid, match="signal_json_invalid"):
        verify_process_evidence(root)


NPC_FIELDS = {
    "imitate_sorting_sequence": {
        "query_support_times": [1],
        "support_checked": [False],
        "target_label": [[f"t{i}"] for i in range(5)],
        "aim_label": [[f"aim{i}"] for i in range(5)],
        "target_place_tag": [["inner"] for _ in range(5)],
        "support_arm_queue_remaining": [10],
        "support_arm_queue_scope": "lengths only; future commands not serialized",
    },
    "play_tic_tac_toe": {
        "query_support_times": [0],
        "pending_support_check": [None],
        "support_arm_queue_remaining": [0],
        "support_arm_queue_scope": "lengths only; future commands not serialized",
    },
}


def npc_recording(root, task, steps=2):
    root = sample_recording(root, steps=steps)
    state = deepcopy(NPC_FIELDS[task])
    channel = {"required": True, "status": "captured", "source": "native task cache"}

    def add_contract(value):
        value.update(
            task_name=task,
            task_state_fields=list(state),
            task_state=state,
            direct_parser_methods=(
                [
                    "is_A_xy_close_to_B_support_point",
                    "is_A_point_above_B_point_by_z_range",
                    "all_robot_back_to_origin",
                ]
                if task == "play_tic_tac_toe"
                else []
            ),
        )
        value["required_channels"].append("task_state")
        value["capabilities"]["task_state"] = channel

    replace_json(root / "private/process_capture_contract.json", add_contract)
    for step in range(steps + 1):

        def add_frame(value):
            value.update(task_name=task, task_state=state)
            value["capabilities"]["task_state"] = channel

        replace_json(frame(root, step), add_frame)
    return root


@pytest.mark.parametrize("task", list(NPC_FIELDS))
def test_required_npc_state_is_private_verified_and_never_in_prefix(tmp_path, task):
    root = npc_recording(tmp_path, task)
    assert verify_process_evidence(root)["verified"]
    seal_directory(root)
    prefix = open_process_prefix(root, 1)
    for field in (
        "task_state",
        "query_support_times",
        "support_arm_queue",
        "target_label",
        "pending_support_check",
    ):
        assert field not in str(prefix)


@pytest.mark.parametrize(
    "change,reason",
    [
        (lambda x: x.pop("task_state"), "task_state_missing"),
        (
            lambda x: x["task_state"].update(query_support_times=[True]),
            "counter_invalid",
        ),
        (
            lambda x: x["task_state"].update(support_arm_queue_remaining=[-1]),
            "counter_invalid",
        ),
        (lambda x: x["task_state"].update(support_checked=[1]), "flag_invalid"),
        (lambda x: x["task_state"].update(target_label=[["t0"]]), "mapping_invalid"),
        (
            lambda x: x["task_state"].update(support_arm_action=[["future command"]]),
            "task_state_missing",
        ),
        (
            lambda x: x["capabilities"]["task_state"].update(required=False),
            "required_channel",
        ),
    ],
)
def test_npc_state_cannot_be_omitted_or_self_declared_complete(
    tmp_path, change, reason
):
    root = npc_recording(tmp_path, "imitate_sorting_sequence")
    replace_json(frame(root), change)
    with pytest.raises(ProcessEvidenceInvalid, match=reason):
        verify_process_evidence(root)


@pytest.mark.parametrize("selected", [None, [0, 0], [3, 8]])
def test_tic_tac_toe_no_pending_actor_and_real_selection_are_distinct_valid_states(
    tmp_path, selected
):
    root = npc_recording(tmp_path, "play_tic_tac_toe")
    replace_json(
        frame(root), lambda x: x["task_state"].update(pending_support_check=[selected])
    )
    assert verify_process_evidence(root)["verified"]


@pytest.mark.parametrize("selected", [[4, 0], [0, 9], [True, 1], [1], "not_created"])
def test_tic_tac_toe_pending_selection_has_native_domain_bounds(tmp_path, selected):
    root = npc_recording(tmp_path, "play_tic_tac_toe")
    replace_json(
        frame(root), lambda x: x["task_state"].update(pending_support_check=[selected])
    )
    with pytest.raises(ProcessEvidenceInvalid, match="pending_invalid"):
        verify_process_evidence(root)


def test_npc_contract_cannot_omit_queue_scope_or_state_requirement(tmp_path):
    root = npc_recording(tmp_path, "imitate_sorting_sequence")
    replace_json(
        root / "private/process_capture_contract.json",
        lambda x: x["task_state_fields"].remove("support_arm_queue_scope"),
    )
    with pytest.raises(ProcessEvidenceInvalid, match="task_state_contract"):
        verify_process_evidence(root)


def test_tic_direct_parser_event_source_is_bound_to_actual_observed_method(tmp_path):
    root = npc_recording(tmp_path, "play_tic_tac_toe")
    event = {
        "kind": "predicate",
        "status": "returned",
        "sequence": 0,
        "native_control_step": 1,
        "observed_via": "parser_method",
        "function": "all_robot_back_to_origin",
    }
    replace_json(frame(root), lambda x: x.update(events=[event]))
    assert verify_process_evidence(root, write_receipt=False)["verified"]
    replace_json(
        frame(root), lambda x: x["events"][0].update(function="invented_predicate")
    )
    with pytest.raises(ProcessEvidenceInvalid, match="event_source_invalid"):
        verify_process_evidence(root)


def test_new_sdk_repair_receipt_binds_original_and_repair_evidence(tmp_path):
    root = sample_recording(tmp_path)
    write_new(
        root / "private/native_compatibility.json", {"original_predicate_adapter": True}
    )
    repair = {
        "schema": "agentbench.native-sdk-repairs.v1",
        "implementation_sha256": "1" * 64,
        "repairs": [
            {"id": "garment-gpu-sampler-root-pose.v1", "physical_steps_added": 0}
        ],
    }
    write_new(root / "private/native_sdk_repairs.json", repair)
    receipt = verify_process_evidence(root)
    bindings = {row["path"]: row for row in receipt["native_compatibility_bindings"]}
    assert bindings["private/native_sdk_repairs.json"]["repair_ids"] == [
        "garment-gpu-sampler-root-pose.v1"
    ]
    for path, row in bindings.items():
        assert row["sha256"] == file_sha(root / path)
    seal_directory(root)
    assert "native_compatibility_bindings" not in str(open_process_prefix(root, 1))


def test_old_sealed_receipt_stays_byte_exact_without_new_sdk_repair_file(tmp_path):
    root = sample_recording(tmp_path)
    write_new(
        root / "private/native_compatibility.json",
        {"numpy_pose_predicate_boundary": True},
    )
    receipt = verify_process_evidence(root)
    assert "native_compatibility_bindings" not in receipt
    before = (root / "process_evidence_verification.json").read_bytes()
    seal_directory(root)
    assert verify_process_evidence(root) == receipt
    assert (root / "process_evidence_verification.json").read_bytes() == before


def test_malformed_new_sdk_repair_receipt_is_not_silently_ignored(tmp_path):
    root = sample_recording(tmp_path)
    write_new(
        root / "private/native_sdk_repairs.json", {"schema": "unknown", "repairs": []}
    )
    with pytest.raises(ProcessEvidenceInvalid, match="sdk_compatibility"):
        verify_process_evidence(root)
