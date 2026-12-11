"""Actual common transport, archive and budget integration without API traffic."""

import hashlib
import json

import pytest

from agentbench.controller_context import ControllerContextArchive, restore_wire
from agentbench.gateway import GatewayChatTransport, GatewayFailure
from agentbench.gateway_stream import CURRENT_SSE_FORMAT, decode_saved_response
from agentbench.resources import BudgetedTransport, BudgetExceeded, EpisodeBudget
from agentbench.storage import read_json
from test_resources import Clock, config as resource_config


MODEL = "fixture/M3"
FORMAT = CURRENT_SSE_FORMAT
PRIVATE = "OPAQUE_REASONING_NOT_PUBLIC"


def event(value):
    return ("data: " + json.dumps(value) + "\n\n").encode()


def tools():
    return [
        dict(
            id=f"model-view-{index}",
            type="function",
            function=dict(
                name="view_image", arguments=json.dumps(dict(path=f"/cam{index}.png"))
            ),
        )
        for index in (2, 0, 1)
    ]


def streamed(calls=None, *, include_usage=True):
    calls = tools() if calls is None else calls
    pieces = [
        event(
            dict(
                model=MODEL,
                choices=[
                    dict(
                        index=0,
                        delta=dict(role="assistant", reasoning_content=PRIVATE),
                        finish_reason=None,
                    )
                ],
            )
        )
    ]
    for index, call in enumerate(calls):
        pieces.append(
            event(
                dict(
                    model=MODEL,
                    choices=[
                        dict(
                            index=0,
                            delta=dict(tool_calls=[dict(index=index, **call)]),
                            finish_reason=None,
                        )
                    ],
                )
            )
        )
    pieces.append(
        event(
            dict(
                model=MODEL,
                choices=[dict(index=0, delta={}, finish_reason="tool_calls")],
            )
        )
    )
    if include_usage:
        pieces.append(
            event(
                dict(
                    choices=[],
                    usage=dict(
                        prompt_tokens=123, completion_tokens=456, total_tokens=579
                    ),
                )
            )
        )
    pieces.append(b"data: [DONE]\n\n")
    return pieces


class Response:
    status = 200

    def __init__(self, pieces, *, after_read=None):
        self.pieces = list(pieces)
        self.after_read = after_read
        self.closed = False
        self.reads = 0

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.closed = True

    def read1(self, size):
        self.reads += 1
        if not self.pieces:
            return b""
        value = self.pieces.pop(0)
        if isinstance(value, BaseException):
            raise value
        if len(value) > size:
            self.pieces.insert(0, value[size:])
            value = value[:size]
        if self.after_read:
            self.after_read()
        return value

    def read(self, size):
        return self.read1(size)


class Opener:
    def __init__(self, response):
        self.response = response
        self.requests = []

    def open(self, request, **kwargs):
        assert request.get_header("Authorization") == "Bearer fixture-credential"
        self.requests.append(request)
        return self.response


def fixture(
    tmp_path, response, *, response_transport="sse", clock=None, max_elapsed_seconds=60
):
    cfg = dict(
        provider="gateway-chat-completions",
        endpoint="http://192.168.0.10:4407/v1/chat/completions",
        allow_private_http=True,
        model=MODEL,
        accepted_response_models=[MODEL],
        account_lock=str(tmp_path / "account.lock"),
        min_start_interval_seconds=0,
        timeout_seconds=900,
        response_transport=response_transport,
        diagnostic_only=True,
        omit_output_token_limit=True,
        omit_undeclared_reasoning_effort=True,
        parallel_tool_calls=False,
        tool_choice="required",
    )
    opener = Opener(response)
    base = GatewayChatTransport(cfg, "fixture-credential", opener=opener)
    archive = ControllerContextArchive(
        tmp_path / "private/context", secrets=["fixture-credential"]
    )
    base.controller_context_archive = archive
    body = dict(
        model=MODEL,
        stream=False,
        max_tokens=4096,
        max_completion_tokens=4096,
        messages=[
            dict(
                role="system", content="Original common 1-5-step operating instructions"
            )
        ],
        tools=[
            dict(type="function", function=dict(name=name))
            for name in ("view_image", "robodojo_act")
        ],
    )
    snapshot = base.stage_controller_payload(
        body,
        anchor=dict(
            episode_id="ep",
            native_tick=0,
            decision=0,
            model_call=0,
            tool_call=0,
            request_id="request-0",
            phase="act",
        ),
    )
    budget = EpisodeBudget(
        resource_config(
            max_requests=2,
            max_output_tokens=None,
            max_elapsed_seconds=max_elapsed_seconds,
        ),
        tmp_path / "resources",
        **({"clock": clock} if clock is not None else {}),
    )
    return BudgetedTransport(base, budget), body, opener, archive, snapshot, budget


def test_three_model_chosen_views_pass_common_transport_without_action_or_reordering(
    tmp_path,
):
    pieces = streamed()
    response = Response(pieces)
    wrapped, body, opener, archive, snapshot, budget = fixture(tmp_path, response)
    result, evidence = wrapped.complete(body)
    assert result["choices"][0]["message"]["tool_calls"] == tools()
    assert all(
        call["function"]["name"] == "view_image"
        for call in result["choices"][0]["message"]["tool_calls"]
    )
    assert len(opener.requests) == 1
    transmitted = json.loads(opener.requests[0].data)
    assert transmitted["stream"] is True
    assert transmitted["stream_options"] == dict(include_usage=True)
    assert (
        "max_tokens" not in transmitted and "max_completion_tokens" not in transmitted
    )
    assert transmitted["messages"] == body["messages"]
    assert (
        restore_wire(archive.root, snapshot["snapshot_id"]) == opener.requests[0].data
    )
    raw = b"".join(pieces)
    record = read_json(archive.root / "responses" / f"{snapshot['snapshot_id']}.json")
    assert record["response_format"] == evidence["response_format"] == FORMAT
    assert record["response_model"] == MODEL
    assert (archive.root / record["raw"]["path"]).read_bytes() == raw
    assert (
        record["raw"]["sha256"]
        == evidence["response_sha256"]
        == hashlib.sha256(raw).hexdigest()
    )
    assert (
        decode_saved_response(raw, response_format=FORMAT, accepted_models=[MODEL])
        == result
    )
    assert evidence["client_output_token_limit"] is None
    assert evidence["resources"]["observed_usage"] == dict(
        prompt_tokens=123, completion_tokens=456, total_tokens=579
    )
    assert budget.summary()["reported_output_tokens"] == 456
    assert budget.summary()["provider_reported_cost"] is None
    assert all(
        evidence[key] >= 0
        for key in ("first_byte_seconds", "max_inter_chunk_seconds", "duration_seconds")
    )
    assert response.closed is True
    assert PRIVATE not in json.dumps(evidence)
    assert PRIVATE not in json.dumps(budget.summary())


@pytest.mark.parametrize("failure", [TimeoutError(), ConnectionResetError()])
def test_interrupted_stream_archives_partial_bytes_and_unknown_usage_once(
    tmp_path, failure
):
    prefix = streamed()[0]
    response = Response([prefix, failure])
    wrapped, body, opener, archive, snapshot, budget = fixture(tmp_path, response)
    with pytest.raises(GatewayFailure, match="stream_transport_failure"):
        wrapped.complete(body)
    assert len(opener.requests) == 1
    record = read_json(archive.root / "errors" / f"{snapshot['snapshot_id']}.json")
    assert record["category"] == "stream_transport_failure"
    assert record["complete"] is False
    assert (archive.root / record["raw"]["path"]).read_bytes() == prefix
    receipt = read_json(budget.root / "requests/000001-result.json")
    assert receipt["status"] == "error"
    assert receipt["observed_usage"] == {}
    assert receipt["accounted_output_tokens"] is None
    assert budget.summary()["errors"] == 1
    assert PRIVATE not in json.dumps(receipt)
    assert response.closed is True


def test_absolute_budget_stop_retains_partial_stream_and_original_budget_exception(
    tmp_path,
):
    clock = Clock()

    def advance():
        clock.value = 6

    prefix = streamed()[0]
    response = Response([prefix, *streamed()[1:]], after_read=advance)
    wrapped, body, opener, archive, snapshot, budget = fixture(
        tmp_path, response, clock=clock, max_elapsed_seconds=5
    )
    with pytest.raises(BudgetExceeded, match="max_elapsed_seconds"):
        wrapped.complete(body)
    assert len(opener.requests) == response.reads == 1
    record = read_json(archive.root / "errors" / f"{snapshot['snapshot_id']}.json")
    assert record["category"] == "stream_execution_stopped"
    assert (archive.root / record["raw"]["path"]).read_bytes() == prefix
    assert record["complete"] is False
    receipt = read_json(budget.root / "requests/000001-result.json")
    assert receipt["error_type"] == "BudgetExceeded"
    assert receipt["execution_stop_reason"] == "max_elapsed_seconds"
    assert receipt["accounted_output_tokens"] is None
    assert response.closed is True


def test_complete_late_stream_retains_actual_usage_before_physical_budget_gate(
    tmp_path,
):
    clock = Clock()

    def advance():
        clock.value = 6

    response = Response([b"".join(streamed())], after_read=advance)
    wrapped, body, opener, archive, snapshot, budget = fixture(
        tmp_path, response, clock=clock, max_elapsed_seconds=5
    )
    _, evidence = wrapped.complete(body)
    assert evidence["resources"]["execution_stop_reason"] == "max_elapsed_seconds"
    assert evidence["resources"]["observed_usage"]["completion_tokens"] == 456
    assert budget.summary()["responses_received"] == 1
    with pytest.raises(BudgetExceeded, match="max_elapsed_seconds"):
        budget.check_execution()
    assert len(opener.requests) == 1
    assert (archive.root / "responses" / f"{snapshot['snapshot_id']}.json").exists()


def test_absent_stream_usage_remains_unknown_in_shared_resource_ledger(tmp_path):
    wrapped, body, _, _, _, budget = fixture(
        tmp_path, Response(streamed(include_usage=False))
    )
    result, evidence = wrapped.complete(body)
    assert "usage" not in result
    assert evidence["usage_present"] is False
    assert evidence["resources"]["observed_usage"] == {}
    assert budget.summary()["accounted_output_tokens"] is None
    assert budget.summary()["cost_status"] == "unknown"


def test_mixed_stream_tool_pack_is_rejected_as_whole_and_accounts_usage(tmp_path):
    calls = [
        tools()[0],
        dict(
            id="model-act",
            type="function",
            function=dict(name="robodojo_act", arguments='{"response":{"steps":5}}'),
        ),
    ]
    wrapped, body, opener, archive, snapshot, budget = fixture(
        tmp_path, Response(streamed(calls))
    )
    with pytest.raises(GatewayFailure, match="serial_tool_contract_violation"):
        wrapped.complete(body)
    assert len(opener.requests) == 1
    receipt = read_json(budget.root / "requests/000001-result.json")
    assert receipt["status"] == "response" and receipt["response_accepted"] is False
    assert receipt["observed_usage"]["completion_tokens"] == 456
    assert (archive.root / "errors" / f"{snapshot['snapshot_id']}.json").exists()


def test_legacy_json_transport_keeps_old_archive_shape_and_no_stream_receipt(tmp_path):
    value = dict(
        model=MODEL,
        choices=[
            dict(message=dict(role="assistant", content="ok"), finish_reason="stop")
        ],
        usage=dict(prompt_tokens=123, completion_tokens=456, total_tokens=579),
    )
    raw = json.dumps(value).encode()
    wrapped, body, opener, archive, snapshot, _ = fixture(
        tmp_path, Response([raw]), response_transport="json"
    )
    result, evidence = wrapped.complete(body)
    assert result == value
    assert json.loads(opener.requests[0].data)["stream"] is False
    assert "response_format" not in evidence
    record = read_json(archive.root / "responses" / f"{snapshot['snapshot_id']}.json")
    assert "response_format" not in record and "response_model" not in record
    assert record["raw"]["sha256"] == hashlib.sha256(raw).hexdigest()
