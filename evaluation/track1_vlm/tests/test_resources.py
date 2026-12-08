import base64
import io
import json

import pytest
from PIL import Image

from agentbench.resources import BudgetedTransport, BudgetExceeded, EpisodeBudget


class Clock:
    value = 0

    def __call__(self):
        return self.value


def config(**values):
    return dict(
        diagnostic_without_prices=True,
        max_input_tokens_per_request=30000,
        **values,
    )


def payload(**values):
    return dict(
        dict(
            model="candidate",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=100,
        ),
        **values,
    )


def usage(input_tokens=10, output_tokens=20):
    return dict(
        usage=dict(
            prompt_tokens=input_tokens,
            completion_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
        )
    )


def test_reservation_is_durable_before_network_and_all_calls_share_it(tmp_path):
    budget = EpisodeBudget(config(max_requests=2), tmp_path)

    class Transport:
        config = {"timeout_seconds": 300}
        heartbeat = None

        def prepare_payload(self, body):
            return dict(body, max_tokens=200)

        def complete(self, body):
            index = budget.summary()["requests_dispatched"]
            dispatch = json.loads(
                (tmp_path / "requests" / f"{index:06d}-dispatch.json").read_text()
            )
            assert dispatch["reserved_output_tokens"] == body["max_tokens"] == 200
            assert dispatch["reserved_input_tokens"] == 30000
            return usage(), {"transport_attempts": 1}

    first = BudgetedTransport(Transport(), budget)
    second = BudgetedTransport(Transport(), budget)
    callback = object()
    first.heartbeat = callback
    assert first.base_transport.heartbeat is callback
    for transport in (first, second):
        result, evidence = transport.complete(payload())
        assert result == usage()
        assert evidence["resources"]["observed_usage"]["prompt_tokens"] == 10
    budget.check_execution()  # Final response can still drive its physical command.
    with pytest.raises(BudgetExceeded, match="max_requests"):
        first.complete(payload())
    assert budget.summary()["requests_dispatched"] == 2
    assert budget.summary()["accounted_input_tokens"] == 20
    assert budget.summary()["accounted_output_tokens"] == 40


def test_failures_count_without_retry_or_secret_error_persistence(tmp_path):
    budget = EpisodeBudget(config(max_requests=1), tmp_path)

    class Transport:
        attempts = 0

        def prepare_payload(self, body):
            return body

        def complete(self, body):
            self.attempts += 1
            raise RuntimeError("sk-private-credential-and-provider-prompt")

    base = Transport()
    transport = BudgetedTransport(base, budget)
    with pytest.raises(RuntimeError, match="sk-private"):
        transport.complete(
            payload(messages=[{"role": "user", "content": "secret prompt"}])
        )
    with pytest.raises(BudgetExceeded, match="max_requests"):
        transport.complete(payload())
    assert base.attempts == 1
    summary = budget.summary()
    assert summary["errors"] == 1
    assert summary["accounted_input_tokens"] == 30000
    assert summary["accounted_output_tokens"] == 100
    assert summary["provider_reported_cost"] is None
    assert summary["cost_status"] == "unknown"
    for path in tmp_path.rglob("*.json"):
        assert "sk-private" not in path.read_text()
        assert "secret prompt" not in path.read_text()


def test_unknown_usage_retains_entire_reservation(tmp_path):
    budget = EpisodeBudget(config(max_input_tokens=50000), tmp_path)
    reservation = budget.before_request(payload())
    budget.after_response(reservation, {})
    summary = budget.summary()
    assert summary["accounted_input_tokens"] == 30000
    assert summary["accounted_output_tokens"] == 100
    with pytest.raises(BudgetExceeded, match="max_input_tokens"):
        budget.before_request(payload())
    assert summary["usage_status"] == "partial_or_unknown_reservation_retained"


def test_partial_usage_only_releases_observed_dimension(tmp_path):
    budget = EpisodeBudget(config(), tmp_path)
    reservation = budget.before_request(payload())
    receipt = budget.after_response(reservation, {"usage": {"prompt_tokens": 20}})
    assert receipt["accounted_input_tokens"] == 20
    assert receipt["accounted_output_tokens"] == 100


@pytest.mark.parametrize(
    "observed, reason",
    [
        (usage(30001, 1), "input_token_ceiling_exceeded"),
        (usage(1, 101), "output_token_ceiling_exceeded"),
    ],
)
def test_response_overrun_is_saved_then_blocks_physical_execution(
    tmp_path, observed, reason
):
    budget = EpisodeBudget(config(), tmp_path)
    reservation = budget.before_request(payload())
    receipt = budget.after_response(reservation, observed)
    assert receipt["execution_stop_reason"] == reason
    assert (tmp_path / "requests/000001-result.json").exists()
    with pytest.raises(BudgetExceeded) as caught:
        budget.check_execution()
    assert caught.value.reason == reason


def test_absolute_deadline_includes_model_thinking_and_late_response_survives(tmp_path):
    clock = Clock()
    budget = EpisodeBudget(config(max_elapsed_seconds=5), tmp_path, clock=clock)

    class Transport:
        config = {"timeout_seconds": 300}

        def prepare_payload(self, body):
            return body

        def complete(self, body):
            assert self.config["timeout_seconds"] == 5
            clock.value = 6
            return usage(), {"actual": "returned"}

    base = Transport()
    result, evidence = BudgetedTransport(base, budget).complete(payload())
    assert result == usage()
    assert evidence["resources"]["execution_stop_reason"] == "max_elapsed_seconds"
    assert base.config["timeout_seconds"] == 300
    with pytest.raises(BudgetExceeded, match="max_elapsed_seconds"):
        budget.check_execution()
    with pytest.raises(BudgetExceeded, match="max_elapsed_seconds"):
        budget.before_request(payload())


def test_deadline_rechecked_at_http_open_after_gateway_lock_wait(tmp_path):
    clock = Clock()
    budget = EpisodeBudget(config(max_elapsed_seconds=5), tmp_path, clock=clock)

    class Opener:
        attempts = 0

        def open(self, request, **kwargs):
            self.attempts += 1
            return object()

    class Transport:
        config = {"timeout_seconds": 300}
        opener = Opener()

        def prepare_payload(self, body):
            return body

        def complete(self, body):
            clock.value = 5
            self.opener.open(object(), timeout=300)

    base = Transport()
    opener = base.opener
    with pytest.raises(BudgetExceeded, match="max_elapsed_seconds"):
        BudgetedTransport(base, budget).complete(payload())
    assert opener.attempts == 0
    assert base.opener is opener
    assert base.config == {"timeout_seconds": 300}
    assert budget.summary()["requests_dispatched"] == 1


def test_actual_open_timeout_is_remaining_wall_time(tmp_path):
    clock = Clock()
    budget = EpisodeBudget(config(max_elapsed_seconds=5), tmp_path, clock=clock)

    class Opener:
        def open(self, request, **kwargs):
            assert kwargs["timeout"] == 2

    class Transport:
        config = {"timeout_seconds": 300}
        opener = Opener()

        def prepare_payload(self, body):
            return body

        def complete(self, body):
            clock.value = 3
            self.opener.open(object(), timeout=5)
            return usage(), {}

    BudgetedTransport(Transport(), budget).complete(payload())


@pytest.mark.parametrize(
    "name,value",
    [
        ("max_requests", 0),
        ("max_elapsed_seconds", float("inf")),
        ("max_input_tokens", True),
        ("currency", "private-secret-token"),
    ],
)
def test_config_validation(tmp_path, name, value):
    with pytest.raises(ValueError):
        EpisodeBudget(
            dict(
                config(),
                **{name: value},
                input_rate_ceiling_per_million=1,
                output_rate_ceiling_per_million=1,
            ),
            tmp_path,
        )
    assert not tmp_path.joinpath("config.json").exists()


def test_unpriced_diagnostic_is_explicit_and_money_requires_rates_and_verified_bound(
    tmp_path,
):
    with pytest.raises(ValueError, match="diagnostic_without_prices"):
        EpisodeBudget({}, tmp_path / "implicit")
    with pytest.raises(ValueError, match="verified input bound"):
        EpisodeBudget(dict(config(max_cost=1)), tmp_path / "unknown")
    with pytest.raises(ValueError, match="verified input bound"):
        EpisodeBudget(
            dict(
                config(max_cost=1),
                input_rate_ceiling_per_million=1,
                output_rate_ceiling_per_million=1,
                currency="CNY",
            ),
            tmp_path / "unverified",
        )


def test_rate_reserved_limit_and_billed_cost_stay_distinct(tmp_path):
    cfg = config(
        max_cost=0.0315,
        input_rate_ceiling_per_million=1,
        output_rate_ceiling_per_million=10,
        input_token_ceiling_verified=True,
        currency="CNY",
    )
    budget = EpisodeBudget(cfg, tmp_path)
    reservation = budget.before_request(payload())
    budget.after_response(reservation, usage())
    summary = budget.summary()
    assert summary["rate_based_accounted_cost"] == pytest.approx(0.00021)
    assert summary["provider_reported_cost"] is None
    assert summary["cost_status"] == "unknown"
    assert summary["verified_monetary_cap"] is True
    second = budget.before_request(payload())
    budget.after_response(
        second, dict(usage(), billing=dict(amount=0.001, currency="CNY"))
    )
    # One unknown billed amount means the aggregate bill remains unknown.
    assert budget.summary()["provider_reported_cost"] is None
    with pytest.raises(BudgetExceeded, match="max_cost"):
        budget.before_request(dict(payload(), max_tokens=200))


def test_all_provider_bills_are_required_for_aggregate_actual_amount(tmp_path):
    budget = EpisodeBudget(config(), tmp_path)
    for _ in range(2):
        request = budget.before_request(payload())
        budget.after_response(
            request, dict(usage(), billing=dict(amount=0.005, currency="CNY"))
        )
    assert budget.summary()["provider_reported_cost"] == 0.01
    assert budget.summary()["provider_reported_currency"] == "CNY"


def image_url(width=32, height=24):
    output = io.BytesIO()
    Image.new("RGB", (width, height)).save(output, format="PNG")
    return "data:image/png;base64," + base64.b64encode(output.getvalue()).decode()


def test_text_bound_uses_all_utf8_bytes_and_rejects_long_payload_before_dispatch(
    tmp_path,
):
    budget = EpisodeBudget(config(), tmp_path)
    with pytest.raises(BudgetExceeded, match="max_input_tokens_per_request"):
        budget.before_request(dict(payload(), tools=[{"description": "汉" * 12000}]))
    assert budget.summary()["requests_dispatched"] == 0


def test_image_bound_validates_dimensions_and_persists_no_pixels(tmp_path):
    budget = EpisodeBudget(config(), tmp_path)
    body = dict(
        payload(),
        messages=[
            {
                "role": "user",
                "content": [{"type": "image_url", "image_url": {"url": image_url()}}],
            }
        ],
    )
    reservation = budget.before_request(body)
    assert reservation["images"] == [{"width": 32, "height": 24}]
    assert reservation["payload_declared_bound"] > 8192
    assert reservation["input_bound_basis"] == "unverified_diagnostic_declaration"
    assert "base64" not in (tmp_path / "requests/000001-dispatch.json").read_text()


@pytest.mark.parametrize(
    "url,reason",
    [
        ("https://public.example/image.png", "unsupported_image_token_bound"),
        ("data:image/png;base64,broken", "unsupported_image_token_bound"),
        (image_url(1025, 1024), "image_pixel_limit"),
    ],
)
def test_unbounded_or_invalid_images_are_rejected(tmp_path, url, reason):
    budget = EpisodeBudget(config(), tmp_path)
    body = dict(
        payload(),
        messages=[
            {
                "role": "user",
                "content": [{"type": "image_url", "image_url": {"url": url}}],
            }
        ],
    )
    with pytest.raises(BudgetExceeded, match=reason):
        budget.before_request(body)
    assert budget.summary()["requests_dispatched"] == 0


def test_receipts_cannot_be_rewritten_or_reopened_with_fresh_budget(tmp_path):
    budget = EpisodeBudget(config(), tmp_path)
    reservation = budget.before_request(payload())
    dispatch = (tmp_path / "requests/000001-dispatch.json").read_bytes()
    budget.after_response(reservation, usage())
    assert (tmp_path / "requests/000001-dispatch.json").read_bytes() == dispatch
    result = (tmp_path / "requests/000001-result.json").read_bytes()
    with pytest.raises(ValueError, match="already reconciled"):
        budget.after_response(reservation, usage())
    assert (tmp_path / "requests/000001-result.json").read_bytes() == result
    with pytest.raises(FileExistsError):
        EpisodeBudget(config(), tmp_path)


def test_output_limit_is_mandatory_and_remaining_budget_checked_before_dispatch(
    tmp_path,
):
    budget = EpisodeBudget(config(max_output_tokens=50), tmp_path)
    with pytest.raises(BudgetExceeded, match="max_output_tokens"):
        budget.before_request(payload())
    with pytest.raises(ValueError, match="explicit output"):
        budget.before_request({"model": "candidate", "messages": []})
    with pytest.raises(ValueError, match="explicit output"):
        budget.before_request(dict(payload(), max_completion_tokens=100))
    assert budget.summary()["requests_dispatched"] == 0


@pytest.mark.parametrize(
    "currency,amount,reason",
    [("CNY", 0.04, "max_cost"), ("USD", 0.001, "billing_currency_mismatch")],
)
def test_provider_billing_overrun_or_currency_mismatch_blocks_execution(
    tmp_path, currency, amount, reason
):
    cfg = config(
        max_cost=0.0315,
        input_rate_ceiling_per_million=1,
        output_rate_ceiling_per_million=10,
        input_token_ceiling_verified=True,
        currency="CNY",
    )
    budget = EpisodeBudget(cfg, tmp_path)
    reservation = budget.before_request(payload())
    receipt = budget.after_response(
        reservation, dict(usage(), billing=dict(amount=amount, currency=currency))
    )
    assert receipt["provider_reported_cost"] == dict(amount=amount, currency=currency)
    assert receipt["execution_stop_reason"] == reason
    with pytest.raises(BudgetExceeded, match=reason):
        budget.check_execution()


def test_expired_network_error_is_resource_censored_but_short_error_is_not(tmp_path):
    clock = Clock()
    budget = EpisodeBudget(
        config(max_elapsed_seconds=5), tmp_path / "expired", clock=clock
    )

    class Transport:
        resource_guard = "original"

        def prepare_payload(self, body):
            return body

        def complete(self, body):
            assert isinstance(self.resource_guard, EpisodeBudget)
            clock.value = 6
            raise TimeoutError("private upstream details")

    base = Transport()
    with pytest.raises(BudgetExceeded) as caught:
        BudgetedTransport(base, budget).complete(payload())
    assert caught.value.category == "episode_resource_budget_exhausted"
    assert caught.value.reason == "max_elapsed_seconds"
    assert base.resource_guard == "original"
    result = json.loads((tmp_path / "expired/requests/000001-result.json").read_text())
    assert result["error_type"] == "TimeoutError"
    clock.value = 0
    shorter = EpisodeBudget(
        config(max_elapsed_seconds=10), tmp_path / "shorter", clock=clock
    )
    with pytest.raises(TimeoutError):
        BudgetedTransport(base, shorter).complete(payload())
    assert shorter.summary()["errors"] == 1


def test_nine_images_use_frozen_large_ceiling_and_usage_releases_reservation(tmp_path):
    cfg = dict(config(), max_input_tokens_per_request=131072)
    budget = EpisodeBudget(cfg, tmp_path)
    body = payload(
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_url()}}
                    for _ in range(9)
                ],
            }
        ]
    )
    reservation = budget.before_request(body)
    assert reservation["reserved_input_tokens"] == 131072
    assert reservation["payload_declared_bound"] >= 9 * 8192
    budget.after_response(reservation, usage(12000, 100))
    assert budget.summary()["accounted_input_tokens"] == 12000


def test_unusual_image_metadata_still_counts_toward_text_bound(tmp_path):
    budget = EpisodeBudget(config(), tmp_path)
    body = payload(
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": image_url(), "description": "x" * 40000},
                    }
                ],
            }
        ]
    )
    with pytest.raises(BudgetExceeded, match="max_input_tokens_per_request"):
        budget.before_request(body)


def test_inconsistent_provider_total_is_recorded_and_stops_physical_execution(tmp_path):
    budget = EpisodeBudget(config(), tmp_path)
    reservation = budget.before_request(payload())
    observed = usage()
    observed["usage"]["total_tokens"] = 100000
    receipt = budget.after_response(reservation, observed)
    assert receipt["usage_status"] == "inconsistent_reported_usage"
    with pytest.raises(BudgetExceeded, match="inconsistent_reported_usage"):
        budget.check_execution()


def test_explicit_diagnostic_can_omit_output_cap_and_records_only_reported_usage(
    tmp_path,
):
    budget = EpisodeBudget(config(max_output_tokens=None), tmp_path)

    class Transport:
        def prepare_payload(self, body):
            return body

        def complete(self, body):
            assert "max_tokens" not in body
            assert "max_completion_tokens" not in body
            dispatch = json.loads(
                (tmp_path / "requests/000001-dispatch.json").read_text()
            )
            assert dispatch["reserved_output_tokens"] is None
            assert dispatch["accounted_output_tokens"] is None
            assert budget.summary()["accounted_output_tokens"] is None
            assert budget.summary()["reported_output_tokens"] == 0
            return usage(10, 1000000), {"transport_attempts": 1}

    body = payload()
    body.pop("max_tokens")
    result, evidence = BudgetedTransport(Transport(), budget).complete(body)
    assert result["usage"]["completion_tokens"] == 1000000
    assert evidence["resources"]["accounted_output_tokens"] == 1000000
    assert budget.summary()["accounted_output_tokens"] == 1000000
    assert budget.summary()["reported_output_tokens"] == 1000000
    assert budget.summary()["cost_status"] == "unknown"
    assert budget.summary()["verified_monetary_cap"] is False
    budget.check_execution()


def test_uncapped_unknown_output_stays_null_while_known_usage_still_accumulates(
    tmp_path,
):
    budget = EpisodeBudget(config(max_output_tokens=None), tmp_path)
    body = payload()
    body.pop("max_tokens")
    first = budget.before_request(body)
    budget.after_response(first, usage(10, 42))
    second = budget.before_request(body)
    assert budget.summary()["accounted_output_tokens"] is None
    assert budget.summary()["reported_output_tokens"] == 42
    unknown = budget.after_error(second, TimeoutError("provider response absent"))
    assert unknown["accounted_output_tokens"] is None
    third = budget.before_request(body)
    budget.after_response(third, usage(10, 11))
    summary = budget.summary()
    assert summary["accounted_input_tokens"] == 30020
    assert summary["accounted_output_tokens"] is None
    assert summary["reported_output_tokens"] == 53
    assert summary["usage_status"] == "partial_or_unknown_reservation_retained"
    assert summary["rate_based_accounted_cost"] is None


def test_uncapped_diagnostic_still_enforces_requests_input_and_wall_time(tmp_path):
    clock = Clock()
    budget = EpisodeBudget(
        config(max_output_tokens=None, max_requests=1, max_elapsed_seconds=5),
        tmp_path / "requests",
        clock=clock,
    )
    body = payload()
    body.pop("max_tokens")
    first = budget.before_request(body)
    budget.after_response(first, usage())
    budget.check_execution()
    with pytest.raises(BudgetExceeded, match="max_requests"):
        budget.before_request(body)
    clock.value = 5
    with pytest.raises(BudgetExceeded, match="max_elapsed_seconds"):
        budget.check_execution()
    inputs = EpisodeBudget(
        config(max_output_tokens=None, max_input_tokens=50000), tmp_path / "inputs"
    )
    first = inputs.before_request(body)
    inputs.after_response(first, {})
    assert inputs.summary()["accounted_output_tokens"] is None
    with pytest.raises(BudgetExceeded, match="max_input_tokens"):
        inputs.before_request(body)


@pytest.mark.parametrize("strict", [False, True])
def test_uncapped_output_cannot_claim_a_monetary_cap_or_production_status(
    tmp_path, strict
):
    settings = config(
        max_output_tokens=None,
        max_cost=1 if not strict else None,
        input_token_ceiling_verified=True,
        input_rate_ceiling_per_million=1,
        output_rate_ceiling_per_million=1,
        currency="CNY",
    )
    if strict:
        settings["diagnostic_without_prices"] = False
    with pytest.raises(ValueError, match="explicit diagnostic without max_cost"):
        EpisodeBudget(settings, tmp_path)
    assert not (tmp_path / "config.json").exists()


def test_uncapped_episode_still_honors_an_explicit_per_request_limit(tmp_path):
    budget = EpisodeBudget(config(max_output_tokens=None), tmp_path)
    reservation = budget.before_request(payload())
    assert reservation["reserved_output_tokens"] == 100
    budget.after_response(reservation, usage(10, 101))
    with pytest.raises(BudgetExceeded, match="output_token_ceiling_exceeded"):
        budget.check_execution()


def test_uncapped_unknown_output_does_not_acquire_a_rate_based_estimate(tmp_path):
    budget = EpisodeBudget(
        config(
            max_output_tokens=None,
            input_rate_ceiling_per_million=1,
            output_rate_ceiling_per_million=1,
            currency="CNY",
        ),
        tmp_path,
    )
    uncapped = payload()
    uncapped.pop("max_tokens")
    first = budget.before_request(uncapped)
    budget.after_response(first, {})
    second = budget.before_request(payload())
    budget.after_response(second, usage())
    assert budget.summary()["rate_based_accounted_cost"] is None
    assert budget.summary()["cost_budget_accounted_amount"] is None
    assert budget.summary()["reported_output_tokens"] == 20


@pytest.mark.parametrize("invalid", [False, 0, -1, "none"])
def test_output_cap_accepts_only_positive_integer_or_explicit_diagnostic_null(
    tmp_path, invalid
):
    with pytest.raises(ValueError, match="max_output_tokens"):
        EpisodeBudget(config(max_output_tokens=invalid), tmp_path)
