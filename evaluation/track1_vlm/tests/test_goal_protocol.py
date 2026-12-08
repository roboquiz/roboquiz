import copy
import hashlib
import inspect
import json
import sys
from types import ModuleType, SimpleNamespace

import pytest

from agentbench.compat import load
from agentbench.goal_protocol import GOAL_PROTOCOL_REVISION, configure_goal_policy
from agentbench.goal_tools import DEFAULT_GOAL_CONFIG, GOAL_VERSION
from agentbench.public_geometry import PUBLIC_GEOMETRY_VERSION, geometry_tool_specs
from agentbench.storage import fingerprint, read_json
from agentbench.tool_contract import (
    TOOL_CONTRACT_REVISION,
    ToolContractError,
    validate_tool_calls,
)


@pytest.fixture
def policy(tmp_path):
    audit = tmp_path / "audit"
    audit.mkdir()
    (audit / "worker.json").write_text(
        json.dumps(
            dict(
                provider_field="preserved",
                model="fixture",
                tool_contract_revision=TOOL_CONTRACT_REVISION,
            )
        )
    )
    names = [
        "robodojo_start",
        "robodojo_act",
        "robodojo_stop",
        "view_image",
        "read_file",
        "list_files",
        "write_file",
        "calculate",
        "execute_python",
        "run_code",
        "unexpected_future_tool",
    ]
    specs = [
        dict(
            type="function",
            function=dict(
                name=name,
                description="original " + name,
                parameters=dict(type="object", properties={}),
            ),
        )
        for name in names
    ]
    original_handlers = {name: (lambda: "original") for name in names}
    prompt = (
        "OLD1..5 STEP CONTRACT\n# Gateway backend and tool boundary\n"
        "provider context using reasoning_effort=high\n"
        "Public history boundary remains.\nPython analysis sandbox: previously available\n"
    )
    return SimpleNamespace(
        output=tmp_path,
        audit=audit,
        agent=tmp_path / "agent",
        prompt=prompt,
        specs=specs,
        messages=[
            dict(role="system", content=prompt),
            dict(role="user", content="prior RGB observation"),
            dict(
                role="assistant",
                content=None,
                reasoning_content="opaque preserved",
                tool_calls=[],
            ),
        ],
        context_window=SimpleNamespace(
            _state=lambda rollout: {"original_state": "preserved"}
        ),
        _handlers=lambda rollout: original_handlers.copy(),
        transport=SimpleNamespace(budget=None),
    )


@pytest.fixture
def rollout():
    camera = dict(
        intrinsic_matrix=[[500, 0, 320], [0, 400, 240], [0, 0, 1]],
        T_environment_camera_opencv=[
            [1, 0, 0, 1],
            [0, 1, 0, 2],
            [0, 0, 1, 3],
            [0, 0, 0, 1],
        ],
        image_shape_hwc=[480, 640, 3],
    )
    measurements = dict(
        coordinate_frame="environment_origin",
        cameras={"cam_head": camera},
        table_plane=None,
    )
    queries = []

    def check_reachability(arm, position, quaternion_wxyz=None):
        queries.append(
            dict(arm=arm, position=position, quaternion_wxyz=quaternion_wxyz)
        )
        return dict(
            status="planned", planning_only=True, physical_steps=0, plan_id="q1"
        )

    return SimpleNamespace(
        public_observations={"exact-observation": measurements},
        embodiment={"pose_convention": "runtime fixture link frame"},
        goal_capabilities={
            "pose_frame": "fixture_frame",
            "collision_coverage": {"table": False},
        },
        observation_packet=dict(
            observation_id="exact-observation",
            public_measurements=measurements,
            planner_calls_used=1,
            planner_calls_remaining=63,
            remaining_goal_native_steps=500,
        ),
        history=[],
        phase="active",
        tick=0,
        queries=queries,
        check_reachability=check_reachability,
    )


def test_shared_goal_schema_and_prompt_replace_only_interface(policy):
    history = policy.messages[1:]
    history_copy = copy.deepcopy(history)
    old_safe_spec = copy.deepcopy(policy.specs[3])
    configure_goal_policy(policy, DEFAULT_GOAL_CONFIG)
    assert "OLD1..5" not in policy.prompt
    assert "# Gateway backend and tool boundary" in policy.prompt
    assert "Public history boundary remains." in policy.prompt
    assert "using the declared provider generation settings" in policy.prompt
    assert "Python analysis sandbox:" not in policy.prompt
    assert "0.11" not in policy.prompt
    assert policy.messages[1:] == history_copy
    assert policy.messages[1] is history[0]
    assert policy.messages[2] is history[1]
    assert policy.messages[0]["content"] == policy.prompt
    assert policy.prompt_sha256 == hashlib.sha256(policy.prompt.encode()).hexdigest()
    schemas = {spec["function"]["name"]: spec for spec in policy.specs}
    act = schemas["robodojo_act"]["function"]["parameters"]
    assert "output_dir" not in act["properties"]
    assert act["properties"]["response"]["properties"]["mode"]["enum"] == [
        "reach",
        "fine",
        "gripper",
        "hold",
    ]
    assert schemas["view_image"] == old_safe_spec
    assert {spec["name"] for spec in geometry_tool_specs()} <= schemas.keys()
    assert "goal_check_reachability" in schemas
    assert "goal_preview_pose" in schemas
    assert {"execute_python", "run_code", "unexpected_future_tool"}.isdisjoint(schemas)


@pytest.mark.parametrize("boundary", ["Gateway", "MiniMax"])
def test_either_provider_boundary_is_preserved(policy, boundary):
    policy.prompt = policy.prompt.replace("Gateway backend", boundary + " backend")
    configure_goal_policy(policy, {})
    assert "# " + boundary + " backend and tool boundary" in policy.prompt


def test_tail_does_not_reintroduce_legacy_numeric_or_step_contract(policy):
    from agentbench.legacy_input_feedback import LEGACY_INPUT_FEEDBACK_PROMPT
    from agentbench.legacy_quaternion import LEGACY_QUATERNION_PROMPT

    policy.prompt += (
        "\n" + LEGACY_INPUT_FEEDBACK_PROMPT + "\n" + LEGACY_QUATERNION_PROMPT
    )
    configure_goal_policy(policy, {})
    assert LEGACY_INPUT_FEEDBACK_PROMPT not in policy.prompt
    assert LEGACY_QUATERNION_PROMPT not in policy.prompt
    assert "original1–5 steps" not in policy.prompt


def test_all_candidate_manuals_and_audits_match_current_protocol(policy):
    configure_goal_policy(policy, {})
    receipt = read_json(policy.output / "harness_protocol.json")
    assert receipt["revision"] == GOAL_PROTOCOL_REVISION
    assert receipt["motion_version"] == GOAL_VERSION
    assert receipt["geometry_version"] == PUBLIC_GEOMETRY_VERSION
    assert receipt["tool_contract_revision"] == TOOL_CONTRACT_REVISION
    assert receipt["arbitrary_code_execution"] is False
    assert receipt["private_object_truth_access"] is False
    assert receipt["task_planning_owner"] == "candidate_model"
    assert receipt["tools_sha256"] == fingerprint(policy.specs)
    assert read_json(policy.audit / "tools.json") == policy.specs
    assert (policy.audit / "PROMPT.md").read_text() == policy.prompt
    worker = read_json(policy.audit / "worker.json")
    assert worker["provider_field"] == "preserved"
    assert worker["control_protocol"] == receipt
    assert worker["prompt_sha256"] == policy.prompt_sha256
    assert "execute_python" not in worker["analysis_tools"]
    assert worker["analysis_sandbox"]["enabled"] is False
    for name, digest in receipt["current_candidate_manual_sha256"].items():
        content = (policy.agent / name).read_bytes()
        assert hashlib.sha256(content).hexdigest() == digest
        assert b"Shared goal execution" in content
        assert b"OLD1..5" not in content


def test_geometry_kwargs_handler_survives_pinned_inspect_bind(policy, rollout):
    configure_goal_policy(policy, {})
    handlers = policy._handlers(rollout)
    args = dict(
        observation_id="exact-observation", camera="cam_head", pixel_uv=[320, 240]
    )
    inspect.signature(handlers["geometry_ray"]).bind(**args)
    result = handlers["geometry_ray"](**args)
    assert result["ray_direction_environment"] == pytest.approx([0, 0, 1])
    assert result["provenance"]["observation_id"] == "exact-observation"
    assert {"execute_python", "run_code", "unexpected_future_tool"}.isdisjoint(handlers)
    assert handlers["view_image"]() == "original"


def test_geometry_bad_input_is_pinned_input_error_and_executes_nothing(policy, rollout):
    configure_goal_policy(policy, {})
    handler = policy._handlers(rollout)["geometry_ray"]
    input_error = load("hybrid_rollout.robodojo.io").InputError
    with pytest.raises(input_error, match="Unknown public observation_id"):
        handler(observation_id="missing", camera="cam_head", pixel_uv=[320, 240])
    with pytest.raises(input_error, match="missing or unknown"):
        handler(
            observation_id="exact-observation",
            camera="cam_head",
            pixel_uv=[320, 240],
            object_name="bowl",
        )
    assert rollout.queries == []
    assert rollout.tick == 0


def test_reachability_is_exactly_one_nonexecuting_query_without_plan_reuse(
    policy, rollout
):
    configure_goal_policy(policy, {})
    handler = policy._handlers(rollout)["goal_check_reachability"]
    args = dict(arm="right", position=[0.1, 0.2, 0.3])
    inspect.signature(handler).bind(**args)
    result = handler(**args)
    assert rollout.queries == [dict(args, quaternion_wxyz=None)]
    assert result["physical_steps"] == 0
    assert rollout.tick == 0
    assert rollout.history == []
    schema = next(
        s for s in policy.specs if s["function"]["name"] == "goal_check_reachability"
    )
    assert "non-executing" in schema["function"]["description"]
    assert "shared planner-query" in schema["function"]["description"]


@pytest.mark.parametrize(
    "args",
    [
        dict(arm="both", position=[0, 0, 0]),
        dict(arm="left", position=[True, 0, 0]),
        dict(arm="left", position=[float("nan"), 0, 0]),
        dict(arm="left", position=[0, 0, 0], quaternion_wxyz=[0, 0, 0, 0]),
        dict(arm="left", position=[0, 0, 0], quaternion_wxyz=[2, 0, 0, 0]),
    ],
)
def test_invalid_query_never_enters_planner(policy, rollout, args):
    configure_goal_policy(policy, {})
    input_error = load("hybrid_rollout.robodojo.io").InputError
    with pytest.raises(input_error):
        policy._handlers(rollout)["goal_check_reachability"](**args)
    assert rollout.queries == []


def test_unknown_query_args_rejected_by_existing_signature_binding(policy, rollout):
    configure_goal_policy(policy, {})
    handler = policy._handlers(rollout)["goal_check_reachability"]
    with pytest.raises(TypeError):
        inspect.signature(handler).bind(arm="left", position=[0, 0, 0], execute=True)
    assert rollout.queries == []


def test_planner_value_error_is_recoverable_but_uncertain_transport_is_not(
    policy, rollout
):
    configure_goal_policy(policy, {})
    input_error = load("hybrid_rollout.robodojo.io").InputError

    def invalid(*args, **kwargs):
        raise ValueError("Target outside workspace")

    rollout.check_reachability = invalid
    with pytest.raises(input_error, match="workspace"):
        policy._handlers(rollout)["goal_check_reachability"](
            arm="left", position=[0, 0, 0]
        )

    def uncertain(*args, **kwargs):
        raise RuntimeError("RPC state unknown")

    rollout.check_reachability = uncertain
    with pytest.raises(RuntimeError, match="RPC state unknown"):
        policy._handlers(rollout)["goal_check_reachability"](
            arm="left", position=[0, 0, 0]
        )


def test_context_state_keeps_public_calibration_capabilities_history_and_budgets(
    policy, rollout
):
    policy.transport.budget = SimpleNamespace(
        config={"max_requests": 40},
        summary=lambda: dict(
            requests_dispatched=3,
            responses_received=3,
            elapsed_seconds=12,
            remaining_seconds=100,
            accounted_input_tokens=50,
            accounted_output_tokens=20,
            cost_status="unknown",
            private_account_detail="excluded",
        ),
    )
    rollout.history = [
        dict(
            decision=0,
            start_tick=0,
            end_tick=4,
            executed_steps=4,
            response=dict(
                mode="reach",
                arm="right",
                steps=40,
                position=[0.1, 0.2, 0.3],
                private_truth="excluded",
            ),
            goal_motion=dict(
                stop_reason="reached",
                executed_steps=4,
                planner_calls_used=1,
                corrections=0,
                resolved_target={"right": {"position": [0.1, 0.2, 0.3]}},
                private_truth="excluded",
            ),
        )
    ]
    configure_goal_policy(policy, {})
    state = policy.context_window._state(rollout)
    assert state["original_state"] == "preserved"
    assert state["motion_protocol"] == GOAL_PROTOCOL_REVISION
    assert state["goal_capabilities"] == rollout.goal_capabilities
    assert state["public_observation_ids"] == ["exact-observation"]
    assert state["observation_id"] == "exact-observation"
    assert (
        state["public_measurements"] == rollout.public_observations["exact-observation"]
    )
    assert state["planner_calls_remaining"] == 63
    assert state["recent_public_actions"][0]["command"]["mode"] == "reach"
    assert (
        state["recent_public_actions"][0]["goal_execution"]["stop_reason"] == "reached"
    )
    assert state["episode_resources"]["remaining_requests"] == 37
    assert "excluded" not in json.dumps(state)
    state["embodiment"]["pose_convention"] = "changed copy"
    assert rollout.embodiment["pose_convention"] != "changed copy"


def test_no_compaction_window_is_supported(policy):
    policy.context_window = None
    configure_goal_policy(policy, {})
    assert policy.context_window is None


def test_geometry_calls_do_not_relax_serial_contract(policy):
    configure_goal_policy(policy, {})
    names = {s["function"]["name"] for s in policy.specs}

    def tool(identifier, name, args):
        return dict(
            id=identifier,
            type="function",
            function=dict(name=name, arguments=json.dumps(args)),
        )

    geometry = tool(
        "g",
        "geometry_ray",
        dict(observation_id="x", camera="cam_head", pixel_uv=[0, 0]),
    )
    assert validate_tool_calls([geometry], declared_tool_names=names) == [geometry]
    with pytest.raises(ToolContractError, match="view_image_only"):
        validate_tool_calls(
            [geometry, tool("v", "view_image", {"path": "rgb.png"})],
            declared_tool_names=names,
        )
    views = [tool(str(i), "view_image", {"path": f"{i}.png"}) for i in range(3)]
    assert validate_tool_calls(views, declared_tool_names=names) is views


def test_real_pinned_dispatch_keeps_audits_and_rejection_semantics(tmp_path, rollout):
    class Analysis:
        sandbox_ready = True
        sandbox_reason = "fixture host supports a sandbox, but interface excludes it"

        def __init__(self, output, agent):
            pass

        def specs(self):
            return [
                dict(
                    type="function",
                    function=dict(
                        name="execute_python",
                        description="must not be exposed",
                        parameters=dict(
                            type="object", properties={"code": {"type": "string"}}
                        ),
                    ),
                )
            ]

        def execute_python(self, **arguments):
            raise AssertionError("A model must not execute arbitrary code")

    def forbidden_motion(**arguments):
        raise AssertionError("A geometric query must not invoke robot motion")

    rollout.start = rollout.act = forbidden_motion
    rollout.next_call = lambda: {"tool": "robodojo_act"}
    module = load("hybrid_rollout.robodojo.minimax_backend")
    original_dispatch = module.MiniMaxPolicy.dispatch
    policy = module.MiniMaxPolicy(
        tmp_path,
        SimpleNamespace(),
        analysis_factory=Analysis,
        context_compaction_v2=False,
        host_action_interface_v3=True,
    )
    configure_goal_policy(policy, {})
    assert module.MiniMaxPolicy.dispatch is original_dispatch

    def call(identifier, name, arguments):
        return dict(
            id=identifier,
            type="function",
            function=dict(name=name, arguments=json.dumps(arguments)),
        )

    result, attachments, references = policy.dispatch(
        rollout,
        call(
            "geometry-1",
            "geometry_ray",
            dict(
                observation_id="exact-observation",
                camera="cam_head",
                pixel_uv=[320, 240],
            ),
        ),
    )
    assert result["success"] is True
    assert result["result"]["scene_identity_read"] is False
    assert attachments == references == []
    record = read_json(policy.audit / "call_00000_result.json")
    assert record["success"] is True
    assert (
        read_json(policy.audit / "call_00000_request.json")["call_id"] == "geometry-1"
    )
    result, _, _ = policy.dispatch(
        rollout,
        call(
            "code-1",
            "execute_python",
            {"code": "raise AssertionError('should never run')"},
        ),
    )
    assert result["success"] is False
    assert result["result"]["no_execution"] is True
    record = read_json(policy.audit / "call_00001_result.json")
    assert record["rejection_category"] == "tool_format"
    assert policy.model_calls == rollout.tick == 0
    assert read_json(policy.audit / "worker.json")["analysis_sandbox"] == {
        "enabled": False,
        "status": "not_exposed_in_goal_interface",
        "host_analysis_available": True,
    }


@pytest.mark.parametrize("malformation", ["no_boundary", "no_action", "no_system"])
def test_missing_pinned_contract_fails_before_advertising_replacement(
    policy, malformation
):
    if malformation == "no_boundary":
        policy.prompt = "unrecognized prefix"
    elif malformation == "no_action":
        policy.specs = [
            s for s in policy.specs if s["function"]["name"] != "robodojo_act"
        ]
    else:
        policy.messages = [dict(role="user", content="not system")]
    with pytest.raises(ValueError):
        configure_goal_policy(policy, {})
    assert not (policy.output / "harness_protocol.json").exists()


def test_preview_schema_requires_explicit_pose_and_returns_path_without_auto_view(
    policy, rollout, monkeypatch
):
    configure_goal_policy(policy, {})
    calls = []
    module = ModuleType("agentbench.goal_preview")

    def preview_pose(
        received_rollout, observation_id, camera, position, quaternion_wxyz
    ):
        assert received_rollout is rollout
        calls.append(
            dict(
                observation_id=observation_id,
                camera=camera,
                position=position,
                quaternion_wxyz=quaternion_wxyz,
            )
        )
        return dict(
            path="/public/observations/_goal_previews/frame.png",
            pose_selected=False,
            physical_steps=0,
        )

    module.preview_pose = preview_pose
    monkeypatch.setitem(sys.modules, "agentbench.goal_preview", module)
    args = dict(
        observation_id="exact-observation",
        camera="cam_head",
        position=[0.1, 0.2, 0.3],
        quaternion_wxyz=[1, 0, 0, 0],
    )
    handler = policy._handlers(rollout)["goal_preview_pose"]
    inspect.signature(handler).bind(**args)
    result = handler(**args)
    assert result["path"].endswith("frame.png")
    assert calls == [args]
    assert rollout.queries == []
    assert rollout.tick == 0
    with pytest.raises(TypeError):
        inspect.signature(handler).bind(
            **{key: value for key, value in args.items() if key != "quaternion_wxyz"}
        )
    with pytest.raises(TypeError):
        inspect.signature(handler).bind(**dict(args, arm="left"))
    spec = next(
        s["function"]
        for s in policy.specs
        if s["function"]["name"] == "goal_preview_pose"
    )
    assert set(spec["parameters"]["required"]) == set(args)
    assert "arm" not in spec["parameters"]["properties"]
    assert "not gripper CAD" in spec["description"]
    assert (
        read_json(policy.output / "harness_protocol.json")["pose_preview_tool"]
        == "goal_preview_pose"
    )


def test_preview_validation_uses_pinned_input_error_but_io_failure_is_fatal(
    policy, rollout, monkeypatch
):
    configure_goal_policy(policy, {})
    module = ModuleType("agentbench.goal_preview")
    monkeypatch.setitem(sys.modules, "agentbench.goal_preview", module)
    args = dict(
        observation_id="exact-observation",
        camera="cam_head",
        position=[0.1, 0.2, 0.3],
        quaternion_wxyz=[1, 0, 0, 0],
    )

    def invalid(*args, **kwargs):
        raise ValueError("Invalid capture-bound pose")

    module.preview_pose = invalid
    input_error = load("hybrid_rollout.robodojo.io").InputError
    with pytest.raises(input_error, match="capture-bound pose"):
        policy._handlers(rollout)["goal_preview_pose"](**args)

    def io_failure(*args, **kwargs):
        raise OSError("Cannot archive preview")

    module.preview_pose = io_failure
    with pytest.raises(OSError, match="archive preview"):
        policy._handlers(rollout)["goal_preview_pose"](**args)


def test_real_preview_handler_archives_copy_for_existing_view_tool(
    policy, rollout, tmp_path
):
    from pathlib import Path
    from PIL import Image

    rollout.output = tmp_path / "rollout"
    directory = rollout.output / "observations/000"
    directory.mkdir(parents=True)
    source = directory / "cam_high.png"
    image = Image.new("RGB", (640, 480), (160, 170, 180))
    image.save(source)
    original = source.read_bytes()
    calibration = rollout.public_observations["exact-observation"]["cameras"][
        "cam_head"
    ]
    calibration["image_sha256"] = hashlib.sha256(original).hexdigest()
    calibration["rgb_array_sha256"] = hashlib.sha256(image.tobytes()).hexdigest()
    rollout.public_observation_images = {
        "exact-observation": [dict(camera="cam_high", path=str(source))]
    }
    configure_goal_policy(policy, {})
    result = policy._handlers(rollout)["goal_preview_pose"](
        observation_id="exact-observation",
        camera="cam_head",
        position=[1, 2, 5],
        quaternion_wxyz=[1, 0, 0, 0],
    )
    output = Path(result["path"])
    assert output.parent == rollout.output / "observations/_goal_previews"
    assert output.is_file()
    assert hashlib.sha256(output.read_bytes()).hexdigest() == result["sha256"]
    assert source.read_bytes() == original
    assert result["projected_points"]["origin"]["pixel_uv"] == pytest.approx([320, 240])
    assert result["physical_steps"] == result["candidate_api_calls"] == 0
    assert rollout.queries == []
    assert rollout.tick == 0
