from collections import UserDict
from types import SimpleNamespace

import numpy as np
import pytest

from agentbench.runtime.process_capture import ProcessCaptureInvalid, ProcessRecorder
from agentbench.storage import file_sha, read_json, write_new


class Reward:
    def __init__(self):
        self.calls = 0
        self.checks = 0
        self.failure = None
        self.parser_calls = 0
        self.check_list = [[[("is_moved", {"label": "block", "update": True})]]]
        self.final_check_list = [[]]
        self.trigger_check_list = [[]]
        self.query_list = [[]]
        self.trigger_query_list = [[]]
        self.score_list = [[]]
        self.score_achieved = [[]]
        self.score_completed_count = [0]
        self.score_meta = [{"mode": "transition", "gradient": [25, 100]}]
        self.score_trigger_meta = [None]
        self.final_score_list = [[]]
        self.final_score_achieved = [[]]
        self.final_score_completed_count = [0]
        self.final_score_meta = [{"mode": None, "gradient": []}]
        self._gated_score_lst = [0]
        self.func_parser = SimpleNamespace(
            pre_state=[{"block": {"pose": np.zeros(7)}}],
            robot_origin_endpose=[{}],
            joint_ratio_transition_state=[{("button", None, 0.95, 0.5): "above"}],
            is_A_xy_close_to_B_support_point=self.native_parser_predicate,
            is_A_point_above_B_point_by_z_range=self.native_parser_predicate,
            all_robot_back_to_origin=self.native_parser_predicate,
        )

    def native_parser_predicate(self, args):
        self.parser_calls += 1
        return 1.0

    def call_func_parser(self, func, env_idx):
        self.calls += 1
        if self.failure is not None:
            raise self.failure
        self.func_parser.pre_state[env_idx]["block"]["pose"][0] += 1
        if func[0] in (
            "is_A_xy_close_to_B_support_point",
            "is_A_point_above_B_point_by_z_range",
            "all_robot_back_to_origin",
        ):
            return getattr(self.func_parser, func[0])(func[1])
        return 0.25

    def check_once(self, check, env_idx, op="or"):
        self.checks += 1
        return self.call_func_parser(check, env_idx) == 0.25


def scene(tmp_path, *, objects=None, layout=None, task="fixture_task"):
    objects = objects or {}
    layout = layout or {}
    metadata = {
        obj.instance_config["label"]: {
            "bbox": [[-0.1, -0.1, 0], [0.1, 0.1, 0.2]],
            "active": {"functional": {"tip": {"frame": [[0, 0, 0, 1, 0, 0, 0]]}}},
            "passive": {"support": {"top": {"center": [[0, 0, 0.2]]}}},
        }
        for obj in objects.values()
    }
    env = SimpleNamespace(
        reward_manager=Reward(),
        scene_manager=SimpleNamespace(
            get_objects=lambda **kwargs: objects,
            layout_manager=SimpleNamespace(
                get_instance_metadata=lambda **kwargs: metadata[kwargs["label"]]
            ),
        ),
        take_action_cnt=[0],
        sim=SimpleNamespace(current_time=10.0, current_time_step_index=300),
    )
    if task in ("imitate_sorting_sequence", "play_tic_tac_toe"):
        env.query_support_times = [1]
        env.support_arm_action = [[object(), object()]]
        if task == "imitate_sorting_sequence":
            env.support_checked = [False]
            env.target_label = [[f"target{i}"] for i in range(5)]
            env.aim_label = [[f"aim{i}"] for i in range(5)]
            env.target_place_tag = [[f"slot{i}"] for i in range(5)]
        else:
            env.pending_support_check = [(2, 4)]
    recorder = ProcessRecorder(env, layout, tmp_path, task)
    recorder.install()
    session = SimpleNamespace(
        episode_id="episode-a",
        step_id=0,
        metadata={"control_dt": 0.04},
        obs={
            **{
                name: np.zeros((4, 6, 3), dtype=np.uint8)
                for name in ("cam_high", "cam_left_wrist", "cam_right_wrist")
            },
            "states": np.zeros(14),
            "eef_positions": np.zeros((2, 3)),
            "eef_quaternions_wxyz": np.array([[1, 0, 0, 0], [1, 0, 0, 0]]),
            "instruction": "fixture instruction",
        },
    )
    measurements = {
        "coordinate_frame": "environment_origin",
        "position_unit": "m",
        "quaternion_order": "wxyz",
        "cameras": {
            name: {
                "intrinsic_matrix": [[200, 0, 3], [0, 200, 2], [0, 0, 1]],
                "T_environment_camera_opencv": np.eye(4).tolist(),
                "image_shape_hwc": [4, 6, 3],
                "distortion_coefficients": [0.0] * 5,
            }
            for name in ("cam_head", "cam_left_wrist", "cam_right_wrist")
        },
        "robot_measured_state": {
            f"{arm}_{field}": (
                [0.0] * 6
                if field == "arm_joint_state"
                else [0.0] if field == "ee_joint_state" else [0, 0, 0, 1, 0, 0, 0]
            )
            for arm in ("left", "right")
            for field in ("arm_joint_state", "ee_joint_state", "arm_ee_pose")
        },
        "table_plane": None,
    }
    return recorder, env, session, measurements


def record_frame(recorder, session, measurements):
    root = recorder.root
    obs = (
        root
        / "sim"
        / session.episode_id
        / "observations"
        / f"{session.step_id:06d}.npz"
    )
    obs.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(obs, **session.obs)
    truth = root / "private/sim_trace" / f"step-{session.step_id:06d}.json"
    digest = write_new(
        truth,
        dict(
            episode_id=session.episode_id,
            native_step_id=session.step_id,
            objects={},
            other_objects={},
            environment_origin_world=[0, 0, 0],
            native_progress_score=0,
            native_success=False,
        ),
    )
    return recorder.record(
        session,
        truth_ref={"path": truth.relative_to(root).as_posix(), "sha256": digest},
        measurements=measurements,
    )


def test_stateful_original_methods_are_called_once_and_only_native_state_changes(
    tmp_path,
):
    recorder, env, session, measurements = scene(tmp_path)
    check = ("is_moved", {"label": "block", "update": True})
    assert env.reward_manager.check_once(check, 0) is True
    assert env.reward_manager.calls == env.reward_manager.checks == 1
    assert env.reward_manager.func_parser.pre_state[0]["block"]["pose"][0] == 1
    before = env.reward_manager.calls
    row = record_frame(recorder, session, measurements)
    assert env.reward_manager.calls == before
    assert len(row["events"]) == 2
    assert [event["sequence"] for event in row["events"]] == [0, 1]
    assert row["reward_state"]["parser"]["pre_state"][0]["block"]["pose"][0] == 1


def test_original_exception_is_preserved_without_retry_or_exception_text(tmp_path):
    recorder, env, session, measurements = scene(tmp_path)
    original = RuntimeError("private exception content")
    env.reward_manager.failure = original
    with pytest.raises(RuntimeError) as caught:
        env.reward_manager.call_func_parser(("is_moved", {"update": True}), 0)
    assert caught.value is original
    assert env.reward_manager.calls == 1
    row = record_frame(recorder, session, measurements)
    assert row["events"][0]["status"] == "raised"
    assert row["events"][0]["exception_type"] == "RuntimeError"
    assert (
        "private exception content"
        not in (tmp_path / "private/process_trace/step-000000.json").read_text()
    )


def test_replaced_native_method_cannot_bypass_required_observer(tmp_path):
    recorder, env, session, measurements = scene(tmp_path)

    def broken(func, env_idx):
        env.reward_manager.calls += 1
        raise RuntimeError("private exception content")

    env.reward_manager.call_func_parser = broken
    # A changed native method cannot silently bypass instrumentation.
    with pytest.raises(ProcessCaptureInvalid, match="observer_replaced"):
        record_frame(recorder, session, measurements)
    assert env.reward_manager.calls == 0


def test_zero_and_n_step_paths_clock_and_pending_actions_are_exact(tmp_path):
    recorder, env, session, measurements = scene(tmp_path)
    zero = record_frame(recorder, session, measurements)
    assert zero["preceding_action_path"] is None
    assert zero["video_frame_index"] == 0
    assert zero["clock"]["nominal_time_seconds"] == 0
    assert zero["clock"]["episode_actual_time_seconds"] == 0
    session.step_id = 1
    env.take_action_cnt[0] = 1
    env.sim.current_time = 10.2
    env.sim.current_time_step_index = 306
    env.reward_manager.call_func_parser(("is_moved", {"update": True}), 0)
    one = record_frame(recorder, session, measurements)
    assert one["observation"]["path"] == "sim/episode-a/observations/000001.npz"
    assert one["preceding_action_path"] == "sim/episode-a/action_000000.json"
    assert one["preceding_action_status"] == "pending_native_write"
    assert not (tmp_path / one["preceding_action_path"]).exists()
    assert one["events"][0]["native_control_step"] == 1
    assert one["clock"]["nominal_time_seconds"] == 0.04
    assert one["clock"]["episode_actual_time_seconds"] == pytest.approx(0.2)
    assert one["clock"]["actual_physics_step_index"] == 306
    assert (
        file_sha(tmp_path / one["observation"]["path"]) == one["observation"]["sha256"]
    )
    assert read_json(tmp_path / "private/process_trace/step-000001.json") == one
    contract = read_json(tmp_path / "private/process_capture_contract.json")
    assert contract["frame_schema"] == "agentbench.process-frame.v1"
    assert contract["candidate_calls_added"] == 0
    assert not one["capabilities"]["contact"]["required"]
    assert one["capabilities"]["contact"]["status"] == "unavailable"


def test_required_observation_measurements_and_truth_are_not_filled_with_zeros(
    tmp_path,
):
    recorder, env, session, measurements = scene(tmp_path)
    measurements["cameras"]["cam_head"]["intrinsic_matrix"][0][0] = float("nan")
    with pytest.raises(ProcessCaptureInvalid, match="calibration_invalid"):
        record_frame(recorder, session, measurements)
    assert not (tmp_path / "private/process_trace/step-000000.json").exists()
    assert ProcessCaptureInvalid.category == "process_capture_incomplete"


def test_missing_declared_object_is_a_required_signal_failure(tmp_path):
    recorder, _, session, measurements = scene(
        tmp_path, layout={"Rigid": {"Block": [{"label": "block"}]}}
    )
    with pytest.raises(ProcessCaptureInvalid, match="declared_object_missing"):
        record_frame(recorder, session, measurements)


def test_metadata_keeps_bbox_functional_points_and_safe_instance_config(tmp_path):
    obj = SimpleNamespace(
        instance_config={
            "label": "block",
            "scale": [1, 2, 3],
            "API_KEY": "not-for-evidence",
        }
    )
    recorder, _, session, measurements = scene(
        tmp_path,
        objects={"block-instance": obj},
        layout={"Rigid": {"Block": [{"label": "block"}]}},
    )
    row = record_frame(recorder, session, measurements)
    meta = row["object_metadata"]["block"]
    assert meta["instance_config"]["scale"] == [1, 2, 3]
    assert meta["metadata"]["bbox"]
    assert meta["metadata"]["active"]["functional"]["tip"]["frame"]
    assert (
        "not-for-evidence"
        not in (tmp_path / "private/process_trace/step-000000.json").read_text()
    )
    assert meta["omitted_instance_config_keys"] == ["API_KEY"]


def test_real_cloth_view_is_read_without_static_usd_fallback(tmp_path):
    calls = []
    obj = SimpleNamespace(
        instance_config={"label": "shirt"},
        _cloth_prim_view=SimpleNamespace(
            _physics_view=SimpleNamespace(count=1),
            is_physics_handle_valid=lambda: True,
            get_world_positions=lambda: calls.append("live") or np.ones((1, 4, 3)),
        ),
    )
    recorder, _, session, measurements = scene(
        tmp_path,
        objects={"shirt-instance": obj},
        layout={"Garment": {"Shirt": [{"label": "shirt"}]}},
    )
    row = record_frame(recorder, session, measurements)
    particle = row["particles"][0]
    assert calls == ["live"]
    assert particle["backend_verified"] is True
    assert particle["coordinate_frame"] == "world"
    with np.load(tmp_path / particle["path"], allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["positions"], np.ones((4, 3)))
    assert file_sha(tmp_path / particle["path"]) == particle["sha256"]


def test_invalid_cloth_cannot_be_replaced_by_authoring_points(tmp_path):
    obj = SimpleNamespace(
        instance_config={"label": "shirt"},
        initial_points_positions=np.ones((4, 3)),
        _cloth_prim_view=SimpleNamespace(
            _physics_view=None,
            is_physics_handle_valid=lambda: False,
        ),
    )
    recorder, _, session, measurements = scene(
        tmp_path,
        objects={"shirt-instance": obj},
        layout={"Garment": {"Shirt": [{"label": "shirt"}]}},
    )
    with pytest.raises(ProcessCaptureInvalid, match="cloth_live_view_unavailable"):
        record_frame(recorder, session, measurements)


def test_fluid_uses_native_getter_and_does_not_claim_verified_physx(tmp_path):
    obj = SimpleNamespace(
        instance_config={"label": "water"},
        get_particle_positions=lambda: (np.ones((5, 3)),),
        init_pos=np.array([0.1, 0.2, 0.3]),
        init_ori=np.array([1, 0, 0, 0]),
    )
    recorder, _, session, measurements = scene(
        tmp_path,
        objects={"water-instance": obj},
        layout={"Fluid": {"Water": [{"label": "water"}]}},
    )
    row = record_frame(recorder, session, measurements)
    particle = row["particles"][0]
    assert particle["backend_verified"] is False
    assert particle["coordinate_frame"] == "native_fluid_local"
    assert particle["source"] == "native FluidObject.get_particle_positions()[0]"
    assert row["capabilities"]["particles:water"]["status"] == "captured"
    assert row["capabilities"]["fluid_backend:water"]["status"] == "unverified"


def test_particle_nonfinite_values_abort_required_capture(tmp_path):
    obj = SimpleNamespace(
        instance_config={"label": "water"},
        get_particle_positions=lambda: (np.full((3, 3), np.nan),),
    )
    recorder, _, session, measurements = scene(
        tmp_path,
        objects={"water-instance": obj},
        layout={"Fluid": {"Water": [{"label": "water"}]}},
    )
    with pytest.raises(ProcessCaptureInvalid, match="particle_positions_invalid"):
        record_frame(recorder, session, measurements)


def test_unknown_objects_are_not_repr_dumped(tmp_path):
    class Private:
        def __repr__(self):
            raise AssertionError("repr must not run")

    recorder, env, session, measurements = scene(tmp_path)
    env.reward_manager.func_parser.pre_state[0]["unexpected"] = Private()
    with pytest.raises(ProcessCaptureInvalid, match="unsupported_signal_value"):
        record_frame(recorder, session, measurements)


def test_install_is_idempotent_and_no_added_reward_calls(tmp_path):
    recorder, env, _, _ = scene(tmp_path)
    observer = env.reward_manager.call_func_parser
    recorder.install()
    assert env.reward_manager.call_func_parser is observer
    assert env.reward_manager.calls == 0


def test_missing_actual_clock_is_optional_and_never_uses_nominal_as_actual(tmp_path):
    recorder, env, session, measurements = scene(tmp_path)
    env.sim = SimpleNamespace()
    row = record_frame(recorder, session, measurements)
    assert row["clock"]["actual_sim_time_seconds"] is None
    assert row["clock"]["actual_physics_step_index"] is None
    assert row["capabilities"]["actual_clock"]["status"] == "unavailable"


def test_tuple_key_transition_cache_is_saved_without_repr(tmp_path):
    recorder, _, session, measurements = scene(tmp_path)
    row = record_frame(recorder, session, measurements)
    states = row["reward_state"]["parser"]["joint_ratio_transition_state"][0]
    assert states == {
        "entries": [{"key": ["button", None, 0.95, 0.5], "value": "above"}]
    }


def test_native_short_circuit_only_records_evaluated_checks(tmp_path):
    recorder, env, session, measurements = scene(tmp_path)
    env.reward_manager.call_func_parser(("actually_evaluated", {}), 0)
    row = record_frame(recorder, session, measurements)
    assert len(row["events"]) == 1
    assert row["events"][0]["predicate_name"] == "actually_evaluated"
    assert (
        "not_evaluated"
        in read_json(tmp_path / "private/process_capture_contract.json")[
            "predicate_event_semantics"
        ]
    )


def test_noncontiguous_or_cross_episode_records_fail_without_overwrite(tmp_path):
    recorder, env, session, measurements = scene(tmp_path)
    record_frame(recorder, session, measurements)
    session.step_id = 2
    env.take_action_cnt[0] = 2
    with pytest.raises(ProcessCaptureInvalid, match="step_mismatch"):
        record_frame(recorder, session, measurements)
    assert len(list((tmp_path / "private/process_trace").glob("*.json"))) == 1


@pytest.mark.parametrize("split_pose", [False, True])
def test_articulation_joints_and_link_pose_are_passive_and_support_native_shapes(
    tmp_path, split_pose
):
    calls = []
    pose = ([1, 2, 3], [1, 0, 0, 0]) if split_pose else [1, 2, 3, 1, 0, 0, 0]
    obj = SimpleNamespace(
        instance_config=UserDict({"label": "button"}),
        get_all_joints_info=lambda: calls.append("joints")
        or {"hinge": {"position": 0.1, "lower": 0, "upper": 1}},
        get_link_pose=lambda name: calls.append(name) or pose,
    )
    recorder, env, session, measurements = scene(
        tmp_path,
        objects={"button-instance": obj},
        layout={"Articulation": {"Button": [{"label": "button"}]}},
    )
    env.scene_manager.layout_manager.get_instance_metadata = lambda **kwargs: UserDict(
        {
            "bbox": [[0, 0, 0], [1, 1, 1]],
            "passive": {"functional": {"handle": {"base_link": "door"}}},
        }
    )
    row = record_frame(recorder, session, measurements)
    assert calls == ["joints", "door"]
    assert row["object_states"]["button"]["links"]["door"]["pose_world"] == [
        1,
        2,
        3,
        1,
        0,
        0,
        0,
    ]
    assert row["object_states"]["button"]["joints"]["hinge"]["position"] == 0.1
    assert env.reward_manager.calls == 0


def test_missing_articulation_joint_reader_is_explicit_required_failure(tmp_path):
    obj = SimpleNamespace(instance_config={"label": "button"})
    recorder, _, session, measurements = scene(
        tmp_path,
        objects={"button-instance": obj},
        layout={"Articulation": {"Button": [{"label": "button"}]}},
    )
    with pytest.raises(ProcessCaptureInvalid, match="joint_getter_missing"):
        record_frame(recorder, session, measurements)


def test_event_capture_failure_cannot_change_the_original_result_or_retry(tmp_path):
    class Unsupported:
        def __repr__(self):
            raise AssertionError("must not stringify native private object")

    recorder, env, session, measurements = scene(tmp_path)
    assert (
        env.reward_manager.call_func_parser(("native", {"private": Unsupported()}), 0)
        == 0.25
    )
    assert env.reward_manager.calls == 1
    with pytest.raises(ProcessCaptureInvalid, match="serialization_incomplete"):
        record_frame(recorder, session, measurements)
    assert env.reward_manager.calls == 1


def test_dynamic_calibration_is_captured_at_each_actual_step(tmp_path):
    recorder, env, session, measurements = scene(tmp_path)
    first = record_frame(recorder, session, measurements)
    measurements["cameras"]["cam_left_wrist"]["T_environment_camera_opencv"][0][3] = 0.3
    session.step_id = 1
    env.take_action_cnt[0] = 1
    second = record_frame(recorder, session, measurements)
    assert (
        first["measurements"]["cameras"]["cam_left_wrist"][
            "T_environment_camera_opencv"
        ][0][3]
        == 0
    )
    assert (
        second["measurements"]["cameras"]["cam_left_wrist"][
            "T_environment_camera_opencv"
        ][0][3]
        == 0.3
    )


def test_missing_parser_history_cache_is_required_failure(tmp_path):
    recorder, env, session, measurements = scene(tmp_path)
    del env.reward_manager.func_parser.pre_state
    with pytest.raises(ProcessCaptureInvalid, match="parser_state_missing"):
        record_frame(recorder, session, measurements)


def test_unavailable_optional_link_is_recorded_without_faking_a_pose(tmp_path):
    obj = SimpleNamespace(
        instance_config={"label": "button"},
        get_all_joints_info=lambda: {"hinge": {"position": 0.1}},
        get_link_pose=lambda name: np.full(7, np.nan),
    )
    recorder, env, session, measurements = scene(
        tmp_path,
        objects={"button-instance": obj},
        layout={"Articulation": {"Button": [{"label": "button"}]}},
    )
    env.scene_manager.layout_manager.get_instance_metadata = lambda **kwargs: {
        "passive": {"support": {"top": {"base_link": "door"}}},
    }
    row = record_frame(recorder, session, measurements)
    link = row["object_states"]["button"]["links"]["door"]
    assert link["status"] == "unavailable"
    assert "pose_world" not in link
    assert row["capabilities"]["link:button:door"]["required"] is False
    assert row["capabilities"]["link:button:door"]["status"] == "unavailable"


def test_actual_recorder_schema_passes_the_independent_initial_validator(tmp_path):
    from agentbench.process_evidence import verify_initial_process_capture

    recorder, _, session, measurements = scene(tmp_path)
    write_new(
        tmp_path / "sim/reset.json",
        dict(
            episode_id=session.episode_id,
            step_id=0,
            metadata={"control_dt": session.metadata["control_dt"]},
        ),
    )
    record_frame(recorder, session, measurements)
    receipt = verify_initial_process_capture(tmp_path, session.episode_id)
    assert receipt["core_verified"] is True
    assert receipt["frame_sha256"] == file_sha(
        tmp_path / "private/process_trace/step-000000.json"
    )


def test_native_rigid_dynamic_aliases_deduplicate_identical_instances(tmp_path):
    obj = SimpleNamespace(instance_config={"label": "block"})
    recorder, _, session, measurements = scene(
        tmp_path,
        objects={"env0_rigid_block": obj, "env0_dynamic_block": obj},
        layout={"Rigid": {"Block": [{"label": "block"}]}},
    )
    row = record_frame(recorder, session, measurements)
    assert list(row["object_metadata"]) == ["block"]


def test_same_label_on_distinct_instances_remains_a_capture_error(tmp_path):
    one = SimpleNamespace(instance_config={"label": "block"})
    two = SimpleNamespace(instance_config={"label": "block"})
    recorder, _, session, measurements = scene(
        tmp_path,
        objects={"first": one, "second": two},
        layout={"Rigid": {"Block": [{"label": "block"}]}},
    )
    with pytest.raises(ProcessCaptureInvalid, match="duplicate_native_object_label"):
        record_frame(recorder, session, measurements)


def test_actual_oriented_bbox_geometry_metadata_is_preserved(tmp_path):
    obj = SimpleNamespace(instance_config={"label": "block"})
    recorder, env, session, measurements = scene(
        tmp_path,
        objects={"block": obj},
        layout={"Rigid": {"Block": [{"label": "block"}]}},
    )
    vertices = [[x, y, z] for x in (-1, 1) for y in (-2, 2) for z in (0, 3)]
    env.scene_manager.layout_manager.get_instance_metadata = lambda **kwargs: {
        "geometry": {"oriented_bbox": {"vertices": vertices}},
    }
    row = record_frame(recorder, session, measurements)
    assert (
        row["object_metadata"]["block"]["metadata"]["geometry"]["oriented_bbox"][
            "vertices"
        ]
        == vertices
    )


def test_imitation_task_caches_and_queue_lengths_are_recorded_without_future_commands(
    tmp_path,
):
    recorder, env, session, measurements = scene(
        tmp_path, task="imitate_sorting_sequence"
    )
    row = record_frame(recorder, session, measurements)
    assert row["task_state"]["query_support_times"] == [1]
    assert row["task_state"]["support_checked"] == [False]
    assert row["task_state"]["target_label"] == [[f"target{i}"] for i in range(5)]
    assert row["task_state"]["support_arm_queue_remaining"] == [2]
    assert "support_arm_action" not in row["task_state"]
    assert row["capabilities"]["task_state"]["required"] is True
    contract = read_json(tmp_path / "private/process_capture_contract.json")
    assert "task_state" in contract["required_channels"]
    assert "target_label" in contract["task_state_fields"]
    assert env.reward_manager.calls == env.reward_manager.parser_calls == 0


def test_chess_direct_parser_call_and_nested_manager_call_preserve_original_counts(
    tmp_path,
):
    recorder, env, session, measurements = scene(tmp_path, task="play_tic_tac_toe")
    manager = env.reward_manager
    assert manager.func_parser.is_A_xy_close_to_B_support_point({"env_idx": 0}) == 1.0
    assert (
        manager.call_func_parser(
            ("is_A_point_above_B_point_by_z_range", {"env_idx": 0}), 0
        )
        == 1.0
    )
    assert manager.calls == 1 and manager.parser_calls == 2
    row = record_frame(recorder, session, measurements)
    assert [event["sequence"] for event in row["events"]] == [0, 1, 2]
    assert [event["observed_via"] for event in row["events"]] == [
        "parser_method",
        "reward_manager",
        "parser_method",
    ]
    assert row["task_state"]["pending_support_check"] == [[2, 4]]
    assert row["task_state"]["support_arm_queue_remaining"] == [2]
    assert manager.calls == 1 and manager.parser_calls == 2


def test_chess_pending_opponent_phase_after_playback_is_not_inferred_from_board(
    tmp_path,
):
    recorder, env, session, measurements = scene(tmp_path, task="play_tic_tac_toe")
    before = record_frame(recorder, session, measurements)
    env.support_arm_action[0].clear()
    env.pending_support_check[0] = None
    env.take_action_cnt[0] = session.step_id = 1
    after = record_frame(recorder, session, measurements)
    assert before["task_state"]["pending_support_check"] == [[2, 4]]
    assert after["task_state"]["pending_support_check"] == [None]
    assert after["task_state"]["support_arm_queue_remaining"] == [0]


def test_missing_required_npc_cache_is_not_silently_supported(tmp_path):
    recorder, env, session, measurements = scene(
        tmp_path, task="imitate_sorting_sequence"
    )
    del env.target_label
    with pytest.raises(
        ProcessCaptureInvalid, match="required_native_task_state_missing"
    ):
        record_frame(recorder, session, measurements)


def test_npc_imitation_mapping_shape_is_frozen_to_actual_five_targets(tmp_path):
    recorder, env, session, measurements = scene(
        tmp_path, task="imitate_sorting_sequence"
    )
    env.target_label = [["incomplete"]]
    with pytest.raises(ProcessCaptureInvalid, match="demonstration_mapping_invalid"):
        record_frame(recorder, session, measurements)


def test_replaced_direct_parser_method_cannot_bypass_observation(tmp_path):
    recorder, env, session, measurements = scene(tmp_path, task="play_tic_tac_toe")
    env.reward_manager.func_parser.all_robot_back_to_origin = lambda args: 1
    with pytest.raises(ProcessCaptureInvalid, match="native_parser_observer_replaced"):
        record_frame(recorder, session, measurements)


def test_actual_sdk_clock_is_read_through_the_native_rl_environment(tmp_path):
    recorder, env, session, measurements = scene(tmp_path)
    env.sim = SimpleNamespace(
        sim=SimpleNamespace(current_time=42.0, current_time_step_index=1234)
    )
    row = record_frame(recorder, session, measurements)
    assert row["clock"]["actual_sim_time_seconds"] == 42
    assert row["clock"]["actual_physics_step_index"] == 1234
    assert row["capabilities"]["actual_clock"]["source"].startswith("env.sim.sim")


@pytest.mark.parametrize("task", ["imitate_sorting_sequence", "play_tic_tac_toe"])
def test_npc_recorder_passes_independent_initial_contract_validation(tmp_path, task):
    from agentbench.process_evidence import verify_initial_process_capture

    recorder, _, session, measurements = scene(tmp_path, task=task)
    write_new(
        tmp_path / "sim/reset.json",
        dict(
            episode_id=session.episode_id,
            step_id=0,
            metadata={"control_dt": 0.04},
        ),
    )
    record_frame(recorder, session, measurements)
    assert verify_initial_process_capture(tmp_path, session.episode_id)["core_verified"]
