"""Rejected complete HTTP responses retain actual usage without dispatch/retry."""

import io
import json
import urllib.error

import pytest

from agentbench.gateway import GatewayChatTransport, GatewayFailure
from agentbench.resources import BudgetedTransport, BudgetExceeded, EpisodeBudget
from agentbench.storage import read_json
from test_gateway import Opener, config as gateway_config
from test_resources import Clock, config as resource_config


def fixture(tmp_path, *, billing=None, observed=None):
    candidate = dict(
        model="gpt-5.6-sol",
        choices=[
            dict(
                finish_reason="tool_calls",
                message=dict(
                    role="assistant",
                    content="PRIVATE_ASSISTANT_CANARY",
                    tool_calls=[
                        dict(
                            id="view",
                            type="function",
                            function=dict(
                                name="view_image", arguments='{"path":"/camera.png"}'
                            ),
                        ),
                        dict(
                            id="act",
                            type="function",
                            function=dict(
                                name="robodojo_act",
                                arguments='{"secret":"PRIVATE_ARGUMENT_CANARY"}',
                            ),
                        ),
                    ],
                ),
            )
        ],
        usage=(
            dict(prompt_tokens=101, completion_tokens=2345, total_tokens=2446)
            if observed is None
            else observed
        ),
    )
    if billing is not None:
        candidate["billing"] = billing
    cfg = gateway_config(tmp_path)
    cfg.pop("max_completion_tokens")
    cfg.update(
        diagnostic_only=True,
        omit_output_token_limit=True,
        parallel_tool_calls=False,
    )
    body = dict(
        model=cfg["model"],
        messages=[],
        tools=[
            dict(type="function", function=dict(name=name))
            for name in ("view_image", "robodojo_act")
        ],
        tool_choice="required",
    )
    return candidate, cfg, body


def assert_safe_ledger(root):
    for path in root.rglob("*.json"):
        text = path.read_text()
        for secret in (
            "PRIVATE_ASSISTANT_CANARY",
            "PRIVATE_ARGUMENT_CANARY",
            "private-key",
        ):
            assert secret not in text


def test_rejected_http_200_reconciles_usage_and_cost_exactly_once(tmp_path):
    candidate, cfg, body = fixture(tmp_path, billing=dict(amount=0.07, currency="usd"))
    opener = Opener(candidate)
    budget = EpisodeBudget(
        resource_config(max_requests=1, max_output_tokens=None), tmp_path / "resources"
    )
    transport = BudgetedTransport(
        GatewayChatTransport(cfg, "private-key", opener=opener), budget
    )
    with pytest.raises(
        GatewayFailure, match="serial_tool_contract_violation"
    ) as caught:
        transport.complete(body)
    assert len(opener.requests) == 1
    assert caught.value.provider_receipt == {
        "usage": candidate["usage"],
        "billing": dict(amount=0.07, currency="usd"),
    }
    receipt = read_json(budget.root / "requests/000001-result.json")
    assert receipt["status"] == "response"
    assert receipt["response_accepted"] is False
    assert receipt["rejection_category"] == "serial_tool_contract_violation"
    assert receipt["usage_status"] == "reported"
    assert receipt["observed_usage"] == candidate["usage"]
    assert caught.value.transport_evidence["resources"] == receipt
    summary = budget.summary()
    assert summary["requests_dispatched"] == summary["responses_received"] == 1
    assert summary["errors"] == 0
    assert summary["accounted_input_tokens"] == 101
    assert summary["accounted_output_tokens"] == 2345
    assert summary["provider_reported_cost"] == 0.07
    assert summary["provider_reported_currency"] == "USD"
    assert len(list((budget.root / "requests").glob("*-result.json"))) == 1
    with pytest.raises(BudgetExceeded, match="max_requests"):
        transport.complete(body)
    assert len(opener.requests) == 1
    assert_safe_ledger(budget.root)


@pytest.mark.parametrize(
    "billing",
    [
        dict(amount=-1, currency="USD"),
        dict(amount=True, currency="USD"),
        dict(amount="0.07", currency="USD"),
        dict(amount=float("nan"), currency="USD"),
        dict(amount=float("inf"), currency="USD"),
        dict(amount=0.07, currency="PRIVATE_CURRENCY_CANARY"),
        dict(amount=0.07),
    ],
)
def test_invalid_billing_stays_unknown_without_discarding_usage(tmp_path, billing):
    candidate, cfg, body = fixture(tmp_path, billing=billing)
    opener = Opener(candidate)
    budget = EpisodeBudget(
        resource_config(max_output_tokens=None), tmp_path / "resources"
    )
    with pytest.raises(
        GatewayFailure, match="serial_tool_contract_violation"
    ) as caught:
        BudgetedTransport(
            GatewayChatTransport(cfg, "private-key", opener=opener), budget
        ).complete(body)
    assert "billing" not in caught.value.provider_receipt
    assert budget.summary()["reported_output_tokens"] == 2345
    assert budget.summary()["cost_status"] == "unknown"
    assert budget.summary()["provider_reported_cost"] is None
    assert len(opener.requests) == 1
    assert_safe_ledger(budget.root)


def test_invalid_usage_fields_are_not_inferred_or_persisted(tmp_path):
    candidate, cfg, body = fixture(
        tmp_path,
        observed=dict(
            prompt_tokens=True,
            completion_tokens=2345,
            total_tokens="PRIVATE_USAGE_CANARY",
            private_detail="PRIVATE_ARGUMENT_CANARY",
        ),
    )
    opener = Opener(candidate)
    budget = EpisodeBudget(
        resource_config(max_output_tokens=None), tmp_path / "resources"
    )
    with pytest.raises(
        GatewayFailure, match="serial_tool_contract_violation"
    ) as caught:
        BudgetedTransport(
            GatewayChatTransport(cfg, "private-key", opener=opener), budget
        ).complete(body)
    assert caught.value.provider_receipt == {"usage": {"completion_tokens": 2345}}
    receipt = read_json(budget.root / "requests/000001-result.json")
    assert receipt["observed_usage"] == {"completion_tokens": 2345}
    assert receipt["accounted_input_tokens"] == 30000
    assert receipt["accounted_output_tokens"] == 2345
    assert receipt["usage_status"] == "partial_or_unknown_reservation_retained"
    assert "PRIVATE_USAGE_CANARY" not in json.dumps(receipt)
    assert_safe_ledger(budget.root)


def test_http_504_has_unknown_output_usage_and_is_not_retried(tmp_path):
    _, cfg, body = fixture(tmp_path)

    class TimeoutGateway:
        attempts = 0

        def open(self, request, **_kwargs):
            self.attempts += 1
            raise urllib.error.HTTPError(
                request.full_url,
                504,
                "Gateway Timeout",
                {},
                io.BytesIO(b'{"error":"PRIVATE_ERROR_CANARY"}'),
            )

    opener = TimeoutGateway()
    budget = EpisodeBudget(
        resource_config(max_output_tokens=None), tmp_path / "resources"
    )
    with pytest.raises(GatewayFailure, match="http_504") as caught:
        BudgetedTransport(
            GatewayChatTransport(cfg, "private-key", opener=opener), budget
        ).complete(body)
    assert caught.value.provider_receipt is None
    assert opener.attempts == 1
    receipt = read_json(budget.root / "requests/000001-result.json")
    assert receipt["status"] == "error"
    assert receipt["usage_status"] == "unknown_reservation_retained"
    assert receipt["accounted_output_tokens"] is None
    assert receipt["observed_usage"] == {}
    assert budget.summary()["provider_reported_cost"] is None
    assert "PRIVATE_ERROR_CANARY" not in json.dumps(receipt)
    assert_safe_ledger(budget.root)


def test_credential_echo_never_exposes_receipt_even_with_numeric_usage(tmp_path):
    candidate, cfg, body = fixture(tmp_path)
    candidate["choices"][0]["message"]["content"] = "private-key"
    opener = Opener(candidate)
    budget = EpisodeBudget(
        resource_config(max_output_tokens=None), tmp_path / "resources"
    )
    with pytest.raises(GatewayFailure, match="credential_echo") as caught:
        BudgetedTransport(
            GatewayChatTransport(cfg, "private-key", opener=opener), budget
        ).complete(body)
    assert caught.value.provider_receipt is None
    assert budget.summary()["accounted_output_tokens"] is None
    assert budget.summary()["errors"] == 1
    assert len(opener.requests) == 1
    assert_safe_ledger(budget.root)


def test_late_rejected_response_settles_usage_before_budget_stop(tmp_path):
    candidate, cfg, body = fixture(tmp_path)
    clock = Clock()

    class Late(Opener):
        def open(self, *args, **kwargs):
            clock.value = 6
            return super().open(*args, **kwargs)

    opener = Late(candidate)
    budget = EpisodeBudget(
        resource_config(max_output_tokens=None, max_elapsed_seconds=5),
        tmp_path / "resources",
        clock=clock,
    )
    with pytest.raises(BudgetExceeded, match="max_elapsed_seconds"):
        BudgetedTransport(
            GatewayChatTransport(cfg, "private-key", opener=opener), budget
        ).complete(body)
    receipt = read_json(budget.root / "requests/000001-result.json")
    assert receipt["observed_usage"] == candidate["usage"]
    assert receipt["response_accepted"] is False
    assert receipt["execution_stop_reason"] == "max_elapsed_seconds"
    assert len(opener.requests) == 1


def test_rejection_category_is_allowlisted_before_ledger_persistence(tmp_path):
    budget = EpisodeBudget(resource_config(), tmp_path / "resources")
    reservation = budget.before_request(
        dict(model="candidate", messages=[], max_tokens=100)
    )
    receipt = budget.after_response(
        reservation,
        dict(usage=dict(prompt_tokens=10, completion_tokens=20, total_tokens=30)),
        dict(response_rejection="PRIVATE_PROVIDER_CANARY: not a category"),
    )
    assert "rejection_category" not in receipt
    assert "response_accepted" not in receipt
    assert "PRIVATE_PROVIDER_CANARY" not in json.dumps(receipt)
