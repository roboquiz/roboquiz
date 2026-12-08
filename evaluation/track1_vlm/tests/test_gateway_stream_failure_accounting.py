"""One-attempt stream failures remain errors even when final usage is known."""

import copy
import json

import pytest

from agentbench.compat import load
from agentbench.gateway import GatewayFailure, GatewayVQA
from agentbench.gateway_stream import CURRENT_SSE_FORMAT, V2_SSE_FORMAT
from agentbench.resources import BudgetExceeded, EpisodeBudget
from agentbench.storage import read_json
from test_gateway_sse_transport import (
    MODEL,
    PRIVATE,
    Response,
    event,
    fixture,
    streamed,
)
from test_resources import config as resource_config


FORMAT = CURRENT_SSE_FORMAT
USAGE = dict(prompt_tokens=123, completion_tokens=456, total_tokens=579)


def reasoning_only(*, usage=None, done=True, trailer_last=True):
    parts = [
        event(
            dict(
                model=MODEL,
                choices=[
                    dict(
                        index=0,
                        delta=dict(role="assistant", content="", reasoning=PRIVATE),
                        finish_reason=None,
                    )
                ],
            )
        ),
        event(dict(choices=[], usage=USAGE if usage is None else usage)),
    ]
    if not trailer_last:
        parts.append(
            event(
                dict(
                    model=MODEL,
                    choices=[dict(index=0, delta=dict(reasoning="more"))],
                )
            )
        )
    if done:
        parts.append(b"data: [DONE]\n\n")
    return parts


def proof(**changes):
    value = dict(
        schema="agentbench.gateway-stream-failure.v1",
        category="stream_missing_finish",
        response_format=V2_SSE_FORMAT,
        done_marker=True,
        clean_eof=False,
        event_count=3,
        response_bytes=400,
        model_identity_verified=True,
        usage_updates=1,
        usage_trailer_last=True,
        reported_usage=copy.deepcopy(USAGE),
        reported_usage_final=True,
    )
    value.update(changes)
    return value


def test_reasoning_only_final_usage_is_error_once_without_an_executable_response(
    tmp_path,
):
    pieces = reasoning_only()
    wrapped, body, opener, archive, snapshot, budget = fixture(
        tmp_path, Response(pieces)
    )
    with pytest.raises(GatewayFailure) as caught:
        wrapped.complete(body)
    error = caught.value
    assert error.category == "stream_missing_finish"
    diagnostic = error.transport_evidence["stream_failure"]
    assert diagnostic["response_format"] == FORMAT
    assert diagnostic["reported_usage"] == USAGE
    assert diagnostic["reported_usage_final"] is True
    assert len(opener.requests) == 1
    assert not (archive.root / "responses" / f"{snapshot['snapshot_id']}.json").exists()
    archived = read_json(archive.root / "errors" / f"{snapshot['snapshot_id']}.json")
    assert archived["stream_diagnostic"] == diagnostic
    assert (archive.root / archived["raw"]["path"]).read_bytes() == b"".join(pieces)
    receipt = read_json(budget.root / "requests/000001-result.json")
    assert receipt["status"] == "error"
    assert receipt["response_accepted"] is False
    assert receipt["error_category"] == "stream_missing_finish"
    assert receipt["usage_status"] == "reported_on_failed_stream"
    assert receipt["observed_usage"] == USAGE
    assert receipt["accounted_input_tokens"] == 123
    assert receipt["accounted_output_tokens"] == 456
    assert receipt["provider_reported_cost"] is None
    assert budget.summary()["errors"] == 1
    assert budget.summary()["responses_received"] == 0
    assert budget.summary()["accounted_output_tokens"] == 456
    assert budget.summary()["usage_status"] == "reported_including_failed_streams"
    assert budget.summary()["cost_status"] == "unknown"
    assert PRIVATE not in json.dumps(diagnostic)
    assert PRIVATE not in json.dumps(receipt)
    with pytest.raises(ValueError, match="already reconciled"):
        budget.after_error(budget.requests[0], error)


def test_failed_usage_overrun_keeps_original_error_and_blocks_every_later_dispatch(
    tmp_path,
):
    reported = dict(prompt_tokens=30001, completion_tokens=456, total_tokens=30457)
    wrapped, body, opener, _, _, budget = fixture(
        tmp_path, Response(reasoning_only(usage=reported))
    )
    with pytest.raises(GatewayFailure) as caught:
        wrapped.complete(body)
    assert caught.value.category == "stream_missing_finish"
    receipt = caught.value.transport_evidence["resources"]
    assert receipt["status"] == "error" and receipt["response_accepted"] is False
    assert receipt["usage_status"] == "reported_on_failed_stream"
    assert receipt["execution_stop_reason"] == "input_token_ceiling_exceeded"
    assert receipt["accounted_input_tokens"] == 30001
    # This is the same public gate used immediately before physical dispatch.
    with pytest.raises(BudgetExceeded, match="input_token_ceiling_exceeded"):
        budget.check_execution()
    with pytest.raises(BudgetExceeded, match="input_token_ceiling_exceeded"):
        wrapped.complete(body)
    assert len(opener.requests) == budget.summary()["requests_dispatched"] == 1


@pytest.mark.parametrize(
    "changes",
    [
        dict(category="stream_transport_failure"),
        dict(response_format=None),
        dict(done_marker=False),
        dict(done_marker=1),
        dict(model_identity_verified=False),
        dict(usage_updates=0),
        dict(usage_updates=2),
        dict(usage_updates=True),
        dict(usage_trailer_last=False),
        dict(reported_usage_final=False),
        dict(reported_usage=None),
        dict(reported_usage={"prompt_tokens": 1, "completion_tokens": 2}),
        dict(reported_usage={**USAGE, "total_tokens": 580}),
        dict(reported_usage={**USAGE, "prompt_tokens": True}),
        dict(reported_usage={**USAGE, "prompt_tokens": 123.0}),
        dict(reported_usage={**USAGE, "completion_tokens": -1}),
        dict(reported_usage={**USAGE, "private_text": PRIVATE}),
        dict(private_text=PRIVATE),
    ],
)
def test_resource_layer_independently_rejects_unproven_failed_usage(tmp_path, changes):
    budget = EpisodeBudget(resource_config(max_output_tokens=None), tmp_path)
    reservation = budget.before_request(dict(model=MODEL, messages=[]))
    error = GatewayFailure(
        "stream_missing_finish",
        transport_evidence=dict(stream_failure=proof(**changes)),
    )
    receipt = budget.after_error(reservation, error)
    assert receipt["status"] == "error"
    assert receipt["usage_status"] == "unknown_reservation_retained"
    assert receipt["observed_usage"] == {}
    assert receipt["accounted_input_tokens"] == reservation["reserved_input_tokens"]
    assert receipt["accounted_output_tokens"] is None
    assert PRIVATE not in json.dumps(receipt)


def test_diagnostic_category_must_match_the_actual_failure(tmp_path):
    budget = EpisodeBudget(resource_config(max_output_tokens=None), tmp_path)
    reservation = budget.before_request(dict(model=MODEL, messages=[]))
    error = GatewayFailure(
        "stream_transport_failure", transport_evidence=dict(stream_failure=proof())
    )
    receipt = budget.after_error(reservation, error)
    assert receipt["usage_status"] == "unknown_reservation_retained"
    assert receipt["accounted_output_tokens"] is None


@pytest.mark.parametrize(
    "parts",
    [
        reasoning_only(done=False),
        reasoning_only(trailer_last=False),
        reasoning_only(usage={**USAGE, "total_tokens": 580}),
        reasoning_only(usage={**USAGE, "completion_tokens": True}),
        [event(dict(model="unaccepted", choices=[])), *reasoning_only()],
    ],
)
def test_live_untrusted_or_nonterminal_usage_keeps_unknown_reservation(tmp_path, parts):
    wrapped, body, opener, _, _, budget = fixture(tmp_path, Response(parts))
    with pytest.raises(GatewayFailure):
        wrapped.complete(body)
    receipt = read_json(budget.root / "requests/000001-result.json")
    assert len(opener.requests) == 1
    assert receipt["status"] == "error"
    assert receipt["usage_status"] == "unknown_reservation_retained"
    assert receipt["accounted_output_tokens"] is None


def test_initial_vqa_retains_safe_stream_diagnostic_and_failed_usage(
    tmp_path, monkeypatch
):
    wrapped, _, opener, _, _, budget = fixture(tmp_path, Response(reasoning_only()))
    wrapped.controller_context_archive = None
    provider = object.__new__(GatewayVQA)
    provider.config = wrapped.config
    provider.transport = wrapped
    monkeypatch.setattr("agentbench.gateway.messages_for", lambda *_args: [])
    answer = provider.answer({}, tmp_path)
    assert answer["status"] == "infrastructure_missing"
    assert answer["reason"] == "stream_missing_finish"
    assert answer["transport"]["stream_failure"]["reported_usage"] == USAGE
    assert answer["transport"]["resources"]["status"] == "error"
    assert len(opener.requests) == 1
    assert budget.summary()["accounted_output_tokens"] == 456
    assert PRIVATE not in json.dumps(answer)


def test_complete_current_reasoning_roundtrips_through_the_existing_policy(tmp_path):
    pieces = streamed()
    first = json.loads(pieces[0][6:].strip())
    first["choices"][0]["delta"]["reasoning"] = "SECOND_PRIVATE_REASONING_KEY"
    pieces[0] = event(first)
    wrapped, body, opener, archive, _, _ = fixture(tmp_path, Response(pieces))
    module = load("hybrid_rollout.robodojo.minimax_backend")
    policy = object.__new__(module.MiniMaxPolicy)
    policy.transport = wrapped
    policy._payload = lambda _rollout=None: body
    policy.model_calls = 0
    policy.last_visual_audit = policy.last_context_audit = None
    policy.token_usage = dict.fromkeys(USAGE, 0)
    policy.output = tmp_path / "policy"
    policy.audit = policy.output / "audit"
    policy.audit.mkdir(parents=True)
    assistant, finish = policy._model()
    assert finish == "tool_calls"
    assert assistant["reasoning_content"] == PRIVATE
    assert assistant["reasoning"] == "SECOND_PRIVATE_REASONING_KEY"
    assert len(opener.requests) == 1
    assert PRIVATE not in (policy.audit / "model_00000_response.json").read_text()
    assert (
        "SECOND_PRIVATE_REASONING_KEY"
        not in (policy.audit / "model_00000_response.json").read_text()
    )
    record = read_json(next((archive.root / "responses").glob("*.json")))
    assert record["response_format"] == FORMAT
