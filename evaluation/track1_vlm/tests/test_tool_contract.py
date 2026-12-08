"""The shared tool boundary accepts complete read-only view packs unchanged."""

import copy
import json

import pytest

from agentbench.tool_contract import (
    TOOL_CONTRACT_REVISION,
    ToolContractError,
    validate_tool_calls,
)


def call(name="view_image", arguments=None, identifier="call_1"):
    return dict(
        id=identifier,
        type="function",
        function=dict(
            name=name,
            arguments=json.dumps(
                {"path": "observations/cam_head.png"}
                if arguments is None
                else arguments
            ),
        ),
    )


@pytest.mark.parametrize("count", [1, 2, 3])
def test_view_pack_is_returned_without_copy_reordering_or_argument_changes(count):
    calls = [
        call(arguments={"path": path}, identifier=identifier)
        for path, identifier in (
            ("observations/cam_right_wrist.png", "call_z"),
            ("observations/cam_head.png", "call_a"),
            ("observations/cam_left_wrist.png", "call_m"),
        )[:count]
    ]
    calls[0]["function"][
        "arguments"
    ] = '{ "path" : "observations/cam_right_wrist.png" }'
    before = copy.deepcopy(calls)

    result = validate_tool_calls(calls, declared_tool_names={"view_image"})

    assert result is calls
    assert result == before
    assert all(result[index] is calls[index] for index in range(count))
    assert TOOL_CONTRACT_REVISION == "agentbench.serial-actions-readonly-views.v1"


@pytest.mark.parametrize(
    "name",
    [
        "robodojo_start",
        "robodojo_act",
        "robodojo_stop",
        "read_file",
        "list_files",
        "write_file",
        "calculate",
        "execute_python",
    ],
)
def test_single_declared_tool_keeps_its_original_semantics(name):
    calls = [call(name=name, arguments={"opaque": [1, "model-authored"]})]
    assert validate_tool_calls(calls, declared_tool_names={name}) is calls


@pytest.mark.parametrize(
    "name",
    [
        "robodojo_start",
        "robodojo_act",
        "robodojo_stop",
        "read_file",
        "list_files",
        "write_file",
        "calculate",
        "execute_python",
        "unknown",
    ],
)
@pytest.mark.parametrize("position", [0, 1, 2])
def test_mixed_pack_is_rejected_wholly_before_any_handler(name, position):
    calls = [call(identifier=f"call_{index}") for index in range(3)]
    calls[position] = call(name=name, identifier=f"call_{position}")
    dispatched = []
    before = copy.deepcopy(calls)

    with pytest.raises(ToolContractError, match="serial_tool_contract_violation"):
        for item in validate_tool_calls(calls):
            dispatched.append(item)

    assert dispatched == []
    assert calls == before


@pytest.mark.parametrize("calls", [None, {}, (), [], "tools"])
def test_nonempty_list_is_required(calls):
    with pytest.raises(ToolContractError) as caught:
        validate_tool_calls(calls)
    assert caught.value.category == "serial_tool_contract_violation"
    assert caught.value.reason == "tool_calls_must_be_nonempty_list"


def test_more_than_three_views_cannot_be_silently_split():
    calls = [call(identifier=f"call_{index}") for index in range(4)]
    with pytest.raises(ToolContractError) as caught:
        validate_tool_calls(calls)
    assert caught.value.reason == "too_many_tool_calls"


@pytest.mark.parametrize(
    "bad_call",
    [
        None,
        [],
        {},
        dict(
            id="call_2", type="custom", function=dict(name="view_image", arguments="{}")
        ),
        dict(id="", type="function", function=dict(name="view_image", arguments="{}")),
        dict(id=2, type="function", function=dict(name="view_image", arguments="{}")),
        dict(id="call_2", type="function", function=[]),
        dict(id="call_2", type="function", function=dict(name="", arguments="{}")),
        dict(id="call_2", type="function", function=dict(name=2, arguments="{}")),
        dict(
            id="call_2", type="function", function=dict(name="view_image", arguments={})
        ),
    ],
)
def test_malformed_last_call_does_not_allow_a_valid_first_call(bad_call):
    dispatched = []
    with pytest.raises(ToolContractError):
        for item in validate_tool_calls([call(), bad_call]):
            dispatched.append(item)
    assert dispatched == []


@pytest.mark.parametrize(
    "arguments",
    [
        "broken JSON",
        "[]",
        "null",
        "true",
        '"text"',
        '{"path":"a.png","path":"b.png"}',
        '{"path":NaN}',
        '{"path":Infinity}',
        '{"path":-Infinity}',
        '{"path":1e1000}',
        '{"path":"a","nested":{"duplicate":1,"duplicate":2}}',
    ],
)
def test_arguments_must_be_an_unambiguous_finite_json_object(arguments):
    calls = [call(), call(identifier="call_2")]
    calls[-1]["function"]["arguments"] = arguments
    with pytest.raises(ToolContractError):
        validate_tool_calls(calls)


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"path": ""},
        {"path": " "},
        {"path": "x\u0000.png"},
        {"path": 1},
        {"path": "a", "other": 1},
    ],
)
def test_every_view_in_a_pack_needs_exact_path_argument(arguments):
    calls = [call(), call(identifier="call_2", arguments=arguments)]
    with pytest.raises(ToolContractError):
        validate_tool_calls(calls)


def test_duplicate_ids_in_pack_or_past_history_are_rejected():
    for calls, seen in (
        ([call(), call()], set()),
        ([call()], {"call_1"}),
    ):
        with pytest.raises(ToolContractError) as caught:
            validate_tool_calls(calls, seen_call_ids=seen)
        assert caught.value.reason == "duplicate_tool_call_id"


def test_seen_ids_are_not_extended_by_validation():
    seen = {"previous_call"}
    calls = [call(), call(identifier="call_2")]
    validate_tool_calls(calls, seen_call_ids=seen)
    assert seen == {"previous_call"}


def test_undeclared_view_function_cannot_be_enabled_by_batch_exception():
    with pytest.raises(ToolContractError) as caught:
        validate_tool_calls(
            [call(), call(identifier="call_2")], declared_tool_names={"robodojo_act"}
        )
    assert caught.value.reason == "undeclared_tool"


def test_path_authorization_is_left_to_existing_scoped_handler():
    calls = [
        call(arguments={"path": "/episode/controller/observations/frame.png"}),
        call(
            arguments={"path": "scratch/model-selected-crop.png"}, identifier="call_2"
        ),
    ]
    assert validate_tool_calls(calls) is calls


def test_opaque_provider_call_fields_are_preserved():
    calls = [call()]
    calls[0]["provider_extension"] = {"opaque": True}
    before = copy.deepcopy(calls)
    assert validate_tool_calls(calls) == before


def test_readonly_pack_cannot_bypass_existing_workspace_path_restrictions(tmp_path):
    from agentbench.compat import load

    workspace_module = load("hybrid_rollout.robodojo.kimi_workspace")
    root = tmp_path.resolve()
    controller, agent = root / "controller", root / "agent"
    public = controller / "observations" / "frame.png"
    private = controller / "private" / "truth.png"
    public.parent.mkdir(parents=True)
    private.parent.mkdir(parents=True)
    agent.mkdir()
    workspace = workspace_module.ScopedWorkspace(controller, agent, probe=False)
    calls = [
        call(arguments={"path": str(public)}),
        call(arguments={"path": str(private)}, identifier="call_2"),
    ]

    assert validate_tool_calls(calls) is calls
    assert workspace.path(str(public)) == public
    with pytest.raises(workspace_module.InputError, match="outside the permitted"):
        workspace.path(str(private))

    link = agent / "linked-image.png"
    link.symlink_to(public)
    with pytest.raises(workspace_module.InputError, match="Symlinks"):
        workspace.path(str(link))
