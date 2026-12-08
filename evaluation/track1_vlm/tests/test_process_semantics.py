"""Counterexamples for offline ground truth, without simulator/provider calls."""

from copy import deepcopy
from itertools import product
import json

import numpy as np
import pytest

from agentbench.process_semantics import (
    PredicateInterpreter,
    ProcessSemanticsInvalid,
    SemanticSession,
    _actuation_history,
    _TaskEvaluator,
    _program,
    evaluate_semantics,
    load_task_spec,
)
from agentbench.storage import file_sha, seal_directory, write_new


def atom(name, **args):
    return [name, args]


def fixture():
    poses = {
        "a": [2, 0, 0.2, 1, 0, 0, 0],
        "b": [3, 0, 0.2, 1, 0, 0, 0],
        "box": [0, 0, 0, 1, 0, 0, 0],
    }
    bbox = list(product([-1, 1], [-1, 1], [0, 1]))
    metadata = {
        label: {
            "kind": "Rigid",
            "metadata": {"geometry": {"oriented_bbox": {"vertices": bbox}}},
            "instance_config": {"inst_name": label},
            "declared_config": {"inst_name": label},
        }
        for label in poses
    }
    goal = [
        atom("is_A_in_B", label_A="a", label_B="box"),
        atom("is_axis_up", label="a", axis=[0, 0, 1], threshold=10),
        atom("is_A_in_B", label_A="b", label_B="box"),
        atom("is_axis_up", label="b", axis=[0, 0, 1], threshold=10),
    ]
    reward = dict(
        check_list=[[goal]],
        final_check_list=[[]],
        trigger_check_list=[[]],
        score_list=[[goal]],
        score_meta=[{"mode": "transition"}],
        score_completed_count=[0],
        query_list=[[]],
        environment=dict(success=[True], end_flag=[False]),
        parser=dict(
            pre_state=[{label: {"pose": pose} for label, pose in poses.items()}],
            robot_origin_endpose=[
                {arm: [0, 0, 0, 1, 0, 0, 0] for arm in ("left_arm", "right_arm")}
            ],
            joint_ratio_transition_state=[{}],
        ),
    )
    frame = dict(
        native_step_id=0,
        reward_state=reward,
        object_metadata=metadata,
        object_states={},
        task_state={},
        particles=[],
        events=[],
        measurements={
            "robot_measured_state": {
                **{
                    f"{arm}_arm_ee_pose": [0, 0, 0, 1, 0, 0, 0]
                    for arm in ("left", "right")
                },
                **{f"{arm}_ee_joint_state": [0.8] for arm in ("left", "right")},
            }
        },
    )
    truth = dict(
        objects={
            label: dict(exists=True, pose=pose, pose_world=pose)
            for label, pose in poses.items()
        },
        other_objects={},
        environment_origin_world=[0, 0, 0],
    )
    condition = dict(
        op="native_program", collection="check_list", index=0, mode="current"
    )
    spec = dict(
        task_name="fixture",
        terminal_policy="STOP",
        stages=[
            dict(
                stage_id="COMPLETE",
                description="completed",
                condition={
                    "op": "all",
                    "conditions": [{"op": "terminal", "status": "success"}, condition],
                },
            ),
            dict(
                stage_id="GOAL_READY",
                description="release and return",
                condition=condition,
            ),
            dict(
                stage_id="PLACE",
                description="place the remaining objects",
                condition={"op": "always"},
            ),
        ],
        operators=[],
        action_rules=[
            dict(
                skill="PLACE",
                source={
                    "collection": "check_list",
                    "index": 0,
                    "filter": {"names": ["is_A_in_B"]},
                },
                object_arg="label_A",
                parameter_args={"target": "label_B"},
                condition_group_by_object=True,
                stage_ids=["PLACE"],
            ),
            dict(skill="RESET_ARMS", source=None, stage_ids=["GOAL_READY"]),
        ],
    )
    return frame, truth, spec


def next_frame(frame):
    result = deepcopy(frame)
    result["native_step_id"] += 1
    return result


def test_multiple_legal_objects_and_no_future_action_ground_truth():
    frame, truth, spec = fixture()
    result = evaluate_semantics(spec, [frame], [truth])
    assert result["private"]["current_stage"] == "PLACE"
    assert {a["object"] for a in result["private"]["legal_actions"]} == {"a", "b"}
    altered = deepcopy(frame)
    altered["following_actual_action"] = {"object": "box", "skill": "UNRELATED"}
    assert evaluate_semantics(spec, [altered], [truth]) == result
    assert "a" not in json.dumps(result["public"]["operators"])


def test_completed_object_removed_but_orientation_error_keeps_corrective_action():
    frame, truth, spec = fixture()
    current = next_frame(frame)
    current_truth = deepcopy(truth)
    current_truth["objects"]["a"]["pose"][:3] = [0, 0, 0.2]
    result = evaluate_semantics(spec, [frame, current], [truth, current_truth])
    assert {a["object"] for a in result["private"]["legal_actions"]} == {"b"}
    current_truth["objects"]["a"]["pose"][3:] = [0, 1, 0, 0]
    result = evaluate_semantics(spec, [frame, current], [truth, current_truth])
    assert {a["object"] for a in result["private"]["legal_actions"]} == {"a", "b"}


def test_ever_achieved_does_not_imply_current_goal_after_regression():
    frame, truth, spec = fixture()
    current = next_frame(frame)
    current["reward_state"]["check_list"] = [[]]
    evaluator = _TaskEvaluator(
        spec, [frame, current], [truth, truth], {}, frame["reward_state"]
    )
    assert (
        evaluator.condition(
            dict(op="native_program", collection="check_list", index=0, mode="ever")
        ).value
        is True
    )
    assert (
        evaluator.condition(
            dict(op="native_program", collection="check_list", index=0, mode="current")
        ).value
        is False
    )
    result = evaluate_semantics(spec, [frame, current], [truth, truth])
    assert result["private"]["current_stage"] == "PLACE"


def test_native_env_idx_mutation_does_not_break_queue_history():
    frame, truth, spec = fixture()
    current = next_frame(frame)
    for predicate in current["reward_state"]["check_list"][0][0]:
        predicate[1]["env_idx"] = 0
    evaluator = _TaskEvaluator(
        spec, [frame, current], [truth, truth], {}, frame["reward_state"]
    )
    assert (
        evaluator.condition(
            dict(op="native_program", collection="check_list", index=0, mode="ever")
        ).value
        is False
    )


def test_short_circuited_stateful_predicate_is_unknown_not_false():
    frame, truth, _ = fixture()
    interpreter = PredicateInterpreter(frame, truth)
    missing = atom("is_moved", label="a", dis_threshold=0.01, update=True)
    assert _program(interpreter, [missing]).value is None
    known_false = atom("is_A_in_B", label_A="a", label_B="box")
    assert _program(interpreter, [known_false, missing]).value is False
    # An OR branch with an unknown alternative remains unknown.
    assert _program(interpreter, [[known_false, missing]]).value is None


def test_exact_current_native_event_resolves_stateful_signal_without_replay():
    frame, truth, _ = fixture()
    check = atom("is_moved", label="a", dis_threshold=0.01, update=True)
    frame["events"] = [
        dict(
            kind="predicate",
            status="returned",
            observed_via="reward_manager",
            native_control_step=0,
            sequence=0,
            predicate_name=check[0],
            arguments={"positional": [check, 0]},
            return_value=1.0,
        )
    ]
    before = deepcopy(frame)
    assert _program(PredicateInterpreter(frame, truth), [check]).value is True
    assert frame == before
    current = next_frame(frame)
    assert _program(PredicateInterpreter(current, truth), [check]).value is None


def test_missing_bbox_fails_closed_and_does_not_guess_asset_bounds():
    frame, truth, spec = fixture()
    frame["object_metadata"]["box"]["metadata"] = {}
    result = evaluate_semantics(spec, [frame], [truth])
    assert result["eligibility"]["C2"]["eligible"] is False
    assert "native_bbox_input_unavailable:box" in result["eligibility"]["C2"]["reasons"]


def test_trigger_history_ignores_only_native_env_idx_and_pre_status_mutation():
    frame, truth, spec = fixture()
    original = [
        [],
        [atom("is_A_in_B", label_A="a", label_B="box")],
        "rising_edge",
        False,
    ]
    frame["reward_state"]["trigger_check_list"] = [[original]]
    current = next_frame(frame)
    current["reward_state"]["trigger_check_list"][0][0][1][0][1]["env_idx"] = 0
    current["reward_state"]["trigger_check_list"][0][0][3] = True
    evaluator = _TaskEvaluator(
        spec, [frame, current], [truth, truth], {}, frame["reward_state"]
    )
    condition = dict(
        op="native_program", collection="trigger_check_list", index=0, mode="ever"
    )
    assert evaluator.condition(condition).value is False
    current["reward_state"]["trigger_check_list"] = [[]]
    assert evaluator.condition(condition).value is True


def test_contains_boundary_and_cover_polygon_match_native_distinction():
    frame, truth, _ = fixture()
    truth["objects"]["a"]["pose"][:3] = [1, 0, 0.2]
    interpreter = PredicateInterpreter(frame, truth)
    assert (
        interpreter.evaluate("is_A_in_B", {"label_A": "a", "label_B": "box"}).value
        is False
    )
    # Polygon.contains can contain its own footprint; point.contains excludes a boundary point.
    truth["objects"]["a"]["pose"][:3] = [0, 0, 0.1]
    assert (
        interpreter.evaluate("is_A_cover_B", {"label_A": "a", "label_B": "box"}).value
        is False
    )  # B's lower Z is not inside A.


def test_nested_native_or_and_tree_preserved():
    frame, truth, _ = fixture()
    yes = atom("is_axis_up", label="a", axis=[0, 0, 1], threshold=5)
    no = atom("is_A_in_B", label_A="a", label_B="box")
    interpreter = PredicateInterpreter(frame, truth)
    assert _program(interpreter, [[[yes, yes], [no, yes]]]).value is True
    assert _program(interpreter, [[[yes, no], [no, yes]]]).value is False


def test_current_native_mutable_baseline_not_initial_pose_is_used():
    frame, truth, _ = fixture()
    frame["reward_state"]["parser"]["pre_state"][0]["a"]["pose"] = [2, 0, 0.19]
    interpreter = PredicateInterpreter(frame, truth)
    assert (
        interpreter.evaluate("is_lift", {"label": "a", "z_threshold": 0.05}).value
        is False
    )


def test_normalized_gripper_boundary_is_inclusive():
    frame, truth, _ = fixture()
    assert (
        PredicateInterpreter(frame, truth)
        .evaluate("is_all_gripper_open", {"open_threshold": 0.8})
        .value
        is True
    )


def test_terminal_stop_requires_success_and_current_goal():
    frame, truth, spec = fixture()
    for label in ("a", "b"):
        truth["objects"][label]["pose"][:3] = [0, 0, 0.2]
    pending = evaluate_semantics(spec, [frame], [truth])
    assert pending["private"]["current_stage"] == "GOAL_READY"
    assert pending["private"]["legal_actions"][0]["skill"] == "RESET_ARMS"
    frame["reward_state"]["environment"]["end_flag"] = [True]
    complete = evaluate_semantics(spec, [frame], [truth])
    assert complete["private"]["legal_actions"] == [
        dict(skill="STOP", object=None, parameter=None)
    ]
    frame["reward_state"]["environment"]["success"] = [False]
    assert (
        evaluate_semantics(spec, [frame], [truth])["eligibility"]["C2"]["eligible"]
        is False
    )


def test_aggregated_category_labels_expand_and_completed_item_is_not_replaced():
    frame, truth, spec = fixture()
    group = [atom("is_all_A_in_B", label_A=[["a", "b"]], label_B="box")]
    frame["reward_state"]["check_list"] = [[group]]
    spec["action_rules"][0]["source"]["filter"]["names"] = ["is_all_A_in_B"]
    truth["objects"]["a"]["pose"][:3] = [0, 0, 0.2]
    result = evaluate_semantics(spec, [frame], [truth])
    assert result["private"]["legal_actions"] == [
        dict(skill="PLACE", object="b", parameter={"target": "box"})
    ]


def test_functional_parent_link_missing_is_unknown_not_root_fallback():
    frame, truth, _ = fixture()
    frame["object_metadata"]["a"]["metadata"]["active"] = {
        "functional": {"tip": {"base_link": "link1", "frame": [[0, 0, 0, 1, 0, 0, 0]]}}
    }
    result = PredicateInterpreter(frame, truth).evaluate(
        "is_A_functional_point_higher_than_z", {"label": "a", "point": "tip", "z": 0.1}
    )
    assert result.value is None and result.reasons == (
        "functional_link_pose_unavailable",
    )


def cloth_fixture():
    frame, truth, _ = fixture()
    frame["particles"] = [
        dict(
            label="a",
            kind="Garment",
            status="captured",
            coordinate_frame="world",
            backend_verified=True,
        )
    ]
    frame["object_metadata"]["a"]["metadata"]["passive"] = {
        "functional": {
            "sleeve": {"id": [0], "qpos": [1]},
            "chest": {"id": [1], "qpos": [1]},
        }
    }
    return frame, truth


def test_cloth_uses_live_vertices_not_root_pose_and_checks_topology():
    frame, truth = cloth_fixture()
    args = dict(
        label="a", point_A="sleeve", point_B="chest", x_lower=-0.01, x_upper=0.01
    )
    yes = PredicateInterpreter(
        frame, truth, particles={(0, "a"): np.array([[0, 0, 0], [0, 1, 0]])}
    )
    no = PredicateInterpreter(
        frame, truth, particles={(0, "a"): np.array([[0.2, 0, 0], [0, 1, 0]])}
    )
    assert (
        yes.evaluate("is_garment_pointA_close_to_pointB_by_x_range", args).value is True
    )
    assert (
        no.evaluate("is_garment_pointA_close_to_pointB_by_x_range", args).value is False
    )
    frame["object_metadata"]["a"]["metadata"]["passive"]["functional"]["sleeve"][
        "id"
    ] = [10]
    assert (
        yes.evaluate("is_garment_pointA_close_to_pointB_by_x_range", args).value is None
    )


def test_fluid_native_input_ratios_residual_and_scattered_components():
    frame, truth, _ = fixture()
    frame["particles"] = [
        dict(
            label="a",
            kind="Fluid",
            status="captured",
            coordinate_frame="native_fluid_local",
            backend_verified=False,
            init_pos=[0, 0, 0],
            init_ori=[1, 0, 0, 0],
        )
    ]
    args = dict(
        label_A="a", label_B="box", percentage_threshold=0.9, ignore_scattered=False
    )
    yes = PredicateInterpreter(
        frame, truth, particles={(0, "a"): np.array([[0, 0, 0.2]] * 10)}
    )
    no = PredicateInterpreter(
        frame,
        truth,
        particles={(0, "a"): np.array([[0, 0, 0.2]] * 8 + [[3, 0, 0.2]] * 2)},
    )
    assert yes.evaluate("is_A_fluid_in_B", args).value is True
    assert no.evaluate("is_A_fluid_in_B", args).value is False
    args.update(
        ignore_scattered=True,
        scatter_connect_radius=0.01,
        scatter_min_component_size=2,
        max_ignore_ratio=0.2,
    )
    scattered = PredicateInterpreter(
        frame, truth, particles={(0, "a"): np.array([[0, 0, 0.2]] * 9 + [[3, 0, 0.2]])}
    )
    assert scattered.evaluate("is_A_fluid_in_B", args).value is True
    args["max_ignore_ratio"] = 0.05
    assert scattered.evaluate("is_A_fluid_in_B", args).value is False


def test_press_phase_comes_from_consumed_queue_and_exact_counts():
    frame, truth, _ = fixture()
    program = []
    for label, count in (
        ("button0", 1),
        ("button2", 1),
        ("button1", 1),
        ("button2", 1),
    ):
        for _ in range(count):
            program.extend(
                [
                    [
                        atom(
                            "is_joint_position_below_ratio",
                            label=label,
                            percentage=0.5,
                            tag="press",
                        )
                    ],
                    [
                        atom(
                            "is_joint_position_above_ratio",
                            label=label,
                            percentage=0.9,
                            tag="press",
                        )
                    ],
                ]
            )
    frame["reward_state"]["check_list"] = [program]
    frame["reward_state"]["query_list"] = [[[[], 1, 0], [[], 1, 0], [[], 2, 0]]]
    current = next_frame(frame)
    current["reward_state"]["check_list"][0] = deepcopy(program[1:])
    current["reward_state"]["query_list"][0][0][2] = 1
    spec = load_task_spec("press_by_number")
    result = evaluate_semantics(spec, [frame, current], [truth, truth])
    assert result["private"]["current_stage"] == "RELEASE_BUTTON"
    assert result["private"]["legal_actions"] == [
        dict(skill="RELEASE_BUTTON", object="button0", parameter={"tag": "press"})
    ]
    current["reward_state"]["query_list"][0][0][2] = 2
    assert (
        evaluate_semantics(spec, [frame, current], [truth, truth])["eligibility"]["C3"][
            "eligible"
        ]
        is False
    )


def test_tic_waits_for_actual_pending_opponent_and_never_replays_rng():
    frame, truth, _ = fixture()
    frame["task_state"] = dict(
        query_support_times=[1],
        support_arm_queue_remaining=[10],
        pending_support_check=[[0, 3]],
    )
    result = evaluate_semantics(load_task_spec("play_tic_tac_toe"), [frame], [truth])
    assert result["private"]["current_stage"] == "WAIT_OPPONENT"
    assert result["private"]["legal_actions"] == [
        dict(skill="WAIT", object=None, parameter=None)
    ]


def test_distractors_do_not_enter_private_legal_set():
    frame, truth, spec = fixture()
    result = evaluate_semantics(spec, [frame], [truth])["private"]
    assert result["distractor_actions"]
    assert all(a not in result["legal_actions"] for a in result["distractor_actions"])
    assert all(a in result["action_space"] for a in result["legal_actions"])


def test_measured_button_history_hysteresis_does_not_count_unknown_initial_low():
    frame, _, _ = fixture()
    for index in range(3):
        label = f"button{index}"
        frame["object_metadata"][label] = dict(
            metadata={"passive": {"functional": {"press": {"parent_joint": "joint"}}}}
        )
        frame["object_states"][label] = dict(
            joints={"joint": dict(lower=0, upper=1, position=0.7)}
        )
    frames = []
    for step, ratio in enumerate((0.49, 0.96, 0.7, 0.49, 0.7, 0.96)):
        current = deepcopy(frame)
        current["native_step_id"] = step
        current["object_states"]["button0"]["joints"]["joint"]["position"] = ratio
        frames.append(current)
    events = _actuation_history(frames)
    assert events["reasons"] == []
    presses = [e for e in events["events"] if e["event"] == "press"]
    assert [(e["object"], e["step_id"]) for e in presses] == [("button0", 3)]
    assert not any(
        "query" in key or "target" in key for e in events["events"] for key in e
    )
    # A true native edge between sampled states cannot be invented from a
    # query counter; it explicitly invalidates the observer's count evidence.
    check = atom(
        "is_joint_position_ratio_change_from_above_to_below",
        label="button0",
        tag="press",
        above_threshold=0.95,
        below_threshold=0.5,
    )
    frames[-1]["events"] = [
        dict(
            predicate_name=check[0],
            status="returned",
            arguments={"positional": [check, 5]},
            return_value=1,
        )
    ]
    assert (
        "button_edge_between_observations_or_native_event_mismatch"
        in _actuation_history(frames)["reasons"]
    )


def test_initial_button_must_be_rearmed_before_a_counted_press():
    frame, truth, _ = fixture()
    frame["reward_state"]["query_list"] = [[[[], 1, 0], [[], 1, 0], [[], 2, 0]]]
    frame["reward_state"]["check_list"] = [
        [
            [
                atom(
                    "is_joint_position_below_ratio",
                    label="button0",
                    tag="press",
                    percentage=0.5,
                )
            ]
        ]
    ]
    for index in range(3):
        label = f"button{index}"
        frame["object_metadata"][label] = dict(
            metadata={"passive": {"functional": {"press": {"parent_joint": "joint"}}}}
        )
        frame["object_states"][label] = dict(
            joints={"joint": dict(lower=0, upper=1, position=0.7)}
        )
    spec = load_task_spec("press_by_number")
    result = evaluate_semantics(spec, [frame], [truth])
    assert result["private"]["current_stage"] == "RELEASE_BUTTON"
    assert result["private"]["legal_actions"][0]["object"] == "button0"


def test_dynamic_lowest_bowl_binding_is_resolved_from_current_pose():
    frame, truth, spec = fixture()
    selected = {
        "callable": "env.reward_manager.func_parser.Func_Parser.select_label_by_zmin"
    }
    check = atom(
        "is_axis_up",
        label=selected,
        label_args={"label_list": ["a", "b"]},
        axis=[0, 0, 1],
        threshold=7,
    )
    frame["reward_state"]["check_list"] = [[[check]]]
    truth["objects"]["a"]["pose"][2] = 0.1
    truth["objects"]["a"]["pose"][3:] = [
        np.cos(np.deg2rad(10)),
        np.sin(np.deg2rad(10)),
        0,
        0,
    ]
    spec["action_rules"][0].update(
        object_arg="label",
        parameter_args={},
        source={
            "collection": "check_list",
            "index": 0,
            "filter": {"names": ["is_axis_up"]},
        },
    )
    result = evaluate_semantics(spec, [frame], [truth])
    assert result["private"]["legal_actions"] == [
        dict(skill="PLACE", object="a", parameter=None)
    ]


def test_toast_slot_disjunction_and_existing_slice_are_preserved():
    frame, truth, spec = fixture()
    functional = {}
    for tag, center in (("slot1", 0), ("slot2", 0.6)):
        functional[tag] = {
            "frame": [
                [center + x, y, 0, 1, 0, 0, 0]
                for x, y in ((-0.1, -0.1), (0.1, -0.1), (0.1, 0.1), (-0.1, 0.1))
            ]
        }
    frame["object_metadata"]["box"]["metadata"]["passive"] = {"functional": functional}
    truth["objects"]["a"]["pose"][:3] = [0, 0, 0.2]
    goal = [
        [
            atom(
                "is_pointA_in_B_functional_bbox",
                label_A=obj,
                label_B="box",
                B_functional_tag=tag,
            )
            for obj in ("a", "b")
        ]
        for tag in ("slot1", "slot2")
    ]
    frame["reward_state"]["check_list"] = [[goal]]
    rule = spec["action_rules"][0]
    rule.update(
        source={
            "collection": "check_list",
            "index": 0,
            "filter": {"names": ["is_pointA_in_B_functional_bbox"]},
        },
        parameter_args={"target": "label_B", "slot": "B_functional_tag"},
        condition_group_by_object=False,
        goal_filter={"args_from_anchor": ["B_functional_tag"]},
        selection_policy="exclude_bread_currently_in_a_different_satisfied_toast_slot",
    )
    actions = evaluate_semantics(spec, [frame], [truth])["private"]["legal_actions"]
    assert actions == [
        dict(skill="PLACE", object="b", parameter={"target": "box", "slot": "slot2"})
    ]


def test_all_25_frozen_task_specs_load_and_use_closed_operators():
    from agentbench.process_questions import _parameter_schema

    path = (
        __import__("pathlib")
        .Path(
            __import__("agentbench.process_semantics", fromlist=["__file__"]).__file__
        )
        .parent
        / "data/process_tasks.v1.json"
    )
    tasks = json.loads(path.read_text())["tasks"]
    assert len(tasks) == 25
    for task in tasks:
        spec = load_task_spec(task)
        assert spec["native_source_sha256"] and len(spec["stages"]) >= 3
        for operator in spec["operators"]:
            _parameter_schema(operator["parameter_schema"])


def test_sealed_loader_binds_cutoff_and_preserves_source(monkeypatch, tmp_path):
    from test_process_evidence import sample_recording, replace_json
    import agentbench.process_semantics as semantics

    root = sample_recording(tmp_path / "episode")
    frame, truth, spec = fixture()
    spec["task_name"] = "store_tools_in_toolbox"
    for step in range(3):
        replace_json(
            root / f"private/process_trace/step-{step:06d}.json",
            lambda x: x["reward_state"].update(
                environment={"success": [True], "end_flag": [False]}
            ),
        )
    replace_json(
        root / "private/process_capture_contract.json",
        lambda x: x.update(native_reward_registration=frame["reward_state"]),
    )
    # The fixture has no physical objects, so a pure recorded terminal-status
    # stage tests loader causality, rather than pretending it is a native run.
    spec["stages"] = [
        dict(stage_id="RUNNING", description="running", condition={"op": "always"})
    ]
    spec["action_rules"] = [dict(skill="WAIT", source=None)]
    source_path = "private/native_source_archive/task.py"
    (root / source_path).parent.mkdir(parents=True, exist_ok=True)
    (root / source_path).write_text("# explicit validation fixture, never executed\n")
    spec["native_source_sha256"] = {"task.py": file_sha(root / source_path)}
    write_new(
        root / "private/native_sources.json",
        dict(
            source_archive={
                "task.py": {"path": source_path, "sha256": file_sha(root / source_path)}
            }
        ),
    )
    monkeypatch.setattr(semantics, "AUDITED_NATIVE_SHA256", {})
    with pytest.raises(ProcessSemanticsInvalid, match="sealed"):
        SemanticSession(root, spec)
    seal_directory(root)
    before = {
        p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()
    }
    session = SemanticSession(root, spec)
    later = session.at(2)
    earlier = session.at(0)
    assert later["source_bindings"]["cutoff_step"] == 2
    assert earlier["source_bindings"]["future_action_used_as_reference"] is False
    assert not any(
        "step-000001" in r["path"] for r in earlier["source_bindings"]["evidence"]
    )
    assert before == {
        p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()
    }
