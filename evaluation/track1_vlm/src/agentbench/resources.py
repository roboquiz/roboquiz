"""One durable resource ledger shared by all candidate calls in an episode.

Input reservations are declared per-request ceilings, never tokenizer estimates.
The preflight also checks UTF-8 text bytes and bounded image allowances against
that ceiling. A diagnostic can declare an unverified image allowance; that is
recorded explicitly and cannot support a verified monetary cap. Strict monetary
enforcement requires explicit rate ceilings and a provider-verified input bound.
Provider billing, rate-based estimates and token reservations remain distinct.
An explicit diagnostic max_output_tokens=None removes the client output cap;
missing output usage then stays unknown rather than acquiring a fake reserve.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import io
import json
import math
import re
import time
from pathlib import Path

from PIL import Image

from .storage import write_new


class BudgetExceeded(RuntimeError):
    """An explicit resource-censored outcome, not an inference/task failure."""

    def __init__(self, reason):
        self.reason = reason
        self.category = "episode_resource_budget_exhausted"
        super().__init__(reason)


_DEFAULTS = dict(
    max_requests=40,
    max_elapsed_seconds=1800,
    max_input_tokens=600000,
    max_output_tokens=80000,
    input_tokens_per_request_reservation=20000,
    max_input_tokens_per_request=65536,
    image_tokens_per_image_ceiling=8192,
    image_max_pixels=1048576,
    request_framing_token_allowance=2048,
    input_token_ceiling_verified=False,
    diagnostic_without_prices=False,
    max_cost=None,
    currency=None,
    input_rate_ceiling_per_million=None,
    output_rate_ceiling_per_million=None,
)


def _number(value, name, *, positive=True):
    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or (value <= 0 if positive else value < 0)
    ):
        raise ValueError(f"Invalid resource setting: {name}")


def _validated(config):
    if not isinstance(config, dict) or set(config) - set(_DEFAULTS):
        raise ValueError("Unknown episode resource setting")
    result = dict(_DEFAULTS, **config)
    for name in (
        "max_requests",
        "max_input_tokens",
        "input_tokens_per_request_reservation",
        "max_input_tokens_per_request",
        "image_tokens_per_image_ceiling",
        "image_max_pixels",
        "request_framing_token_allowance",
    ):
        if type(result[name]) is not int or result[name] <= 0:
            raise ValueError(f"Invalid resource setting: {name}")
    if result["max_output_tokens"] is not None and (
        type(result["max_output_tokens"]) is not int or result["max_output_tokens"] <= 0
    ):
        raise ValueError("Invalid resource setting: max_output_tokens")
    _number(result["max_elapsed_seconds"], "max_elapsed_seconds")
    for name in ("diagnostic_without_prices", "input_token_ceiling_verified"):
        if type(result[name]) is not bool:
            raise ValueError(f"Invalid resource setting: {name}")
    if result["max_output_tokens"] is None and (
        not result["diagnostic_without_prices"] or result["max_cost"] is not None
    ):
        raise ValueError(
            "Unbounded output requires an explicit diagnostic without max_cost"
        )
    rates = (
        result["input_rate_ceiling_per_million"],
        result["output_rate_ceiling_per_million"],
    )
    priced = all(rate is not None for rate in rates)
    if any(rate is not None for rate in rates) and not priced:
        raise ValueError("Both input and output rate ceilings are required")
    if result["currency"] is not None and not (
        isinstance(result["currency"], str)
        and len(result["currency"]) == 3
        and result["currency"].isalpha()
    ):
        raise ValueError("Currency must be an explicit three-letter code")
    if priced:
        for name in (
            "input_rate_ceiling_per_million",
            "output_rate_ceiling_per_million",
        ):
            _number(result[name], name, positive=False)
        if not isinstance(result["currency"], str) or not (
            len(result["currency"]) == 3 and result["currency"].isalpha()
        ):
            raise ValueError("Prices require an explicit three-letter currency")
        result["currency"] = result["currency"].upper()
    elif not result["diagnostic_without_prices"]:
        raise ValueError("Unpriced calls require diagnostic_without_prices=true")
    if result["max_cost"] is not None:
        _number(result["max_cost"], "max_cost")
        if not priced or not result["input_token_ceiling_verified"]:
            raise ValueError(
                "A monetary cap requires rate ceilings and a verified input bound"
            )
    elif not result["diagnostic_without_prices"]:
        raise ValueError("Production resources require an explicit max_cost")
    if (
        result["input_tokens_per_request_reservation"]
        > result["max_input_tokens_per_request"]
    ):
        raise ValueError("Input reservation exceeds the per-request ceiling")
    return result


def _payload_input_bound(payload, config):
    """Account for all non-image wire bytes; validate declared image envelopes.

    Byte-level text tokenizers cannot use more text tokens than UTF-8 bytes.
    Vision tokenization is provider-specific: its allowance is a declaration,
    explicitly marked verified or unverified in the frozen resource config.
    No remote image is fetched while constructing the reservation.
    """
    images = []

    def strip(value):
        if isinstance(value, dict):
            if value.get("type") == "image_url":
                image = value.get("image_url")
                url = image.get("url") if isinstance(image, dict) else image
                if not isinstance(url, str) or not url.startswith("data:image/"):
                    raise BudgetExceeded("unsupported_image_token_bound")
                try:
                    header, encoded = url.split(",", 1)
                    if not header.endswith(";base64"):
                        raise ValueError
                    raw = base64.b64decode(encoded, validate=True)
                    with Image.open(io.BytesIO(raw)) as pixels:
                        width, height = pixels.size
                    if width <= 0 or height <= 0:
                        raise ValueError
                except (ValueError, OSError, Image.DecompressionBombError):
                    raise BudgetExceeded("unsupported_image_token_bound") from None
                if width * height > config["image_max_pixels"]:
                    raise BudgetExceeded("image_pixel_limit")
                images.append(dict(width=width, height=height))
                remaining = {
                    key: strip(item)
                    for key, item in value.items()
                    if key != "image_url"
                }
                remaining["image_url"] = (
                    {
                        key: strip(item) if key != "url" else ""
                        for key, item in image.items()
                    }
                    if isinstance(image, dict)
                    else ""
                )
                return remaining
            return {key: strip(item) for key, item in value.items()}
        if isinstance(value, list):
            return [strip(item) for item in value]
        return value

    text = json.dumps(
        strip(payload), ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode("utf-8")
    bound = (
        len(text)
        + config["request_framing_token_allowance"]
        + len(images) * config["image_tokens_per_image_ceiling"]
    )
    return bound, len(text), images


def _failed_stream_usage(error):
    """Independently verify the narrow final-usage proof, never an answer."""
    from .gateway import GatewayFailure
    from .gateway_stream import SSE_FORMATS, validate_stream_diagnostic

    evidence = getattr(error, "transport_evidence", None)
    if not isinstance(error, GatewayFailure) or not isinstance(evidence, dict):
        return None, None
    diagnostic = evidence.get("stream_failure")
    if diagnostic is None:
        return None, None
    try:
        diagnostic = validate_stream_diagnostic(diagnostic)
    except ValueError:
        return None, None
    if diagnostic["category"] != error.category:
        return None, None
    if not (
        error.category == "stream_missing_finish"
        and diagnostic["response_format"] in SSE_FORMATS
        and diagnostic["done_marker"] is True
        and diagnostic["model_identity_verified"] is True
        and type(diagnostic["usage_updates"]) is int
        and diagnostic["usage_updates"] == 1
        and diagnostic["usage_trailer_last"] is True
        and diagnostic["reported_usage_final"] is True
    ):
        return None, diagnostic
    usage = diagnostic["reported_usage"]
    counts = {"prompt_tokens", "completion_tokens", "total_tokens"}
    if (
        not isinstance(usage, dict)
        or set(usage) != counts
        or any(type(usage[name]) is not int or usage[name] < 0 for name in counts)
        or usage["total_tokens"] != usage["prompt_tokens"] + usage["completion_tokens"]
    ):
        return None, diagnostic
    return copy.deepcopy(usage), diagnostic


class EpisodeBudget:
    """Serial, process-local episode budget with immutable request receipts.

    Reopening a populated root is rejected: it cannot reset counters and spend a
    second budget. Dispatches count even if HTTP fails or a process crashes.
    The root may already exist only when its resource config does not exist.
    """

    def __init__(self, config, root, *, clock=time.monotonic):
        self.config = _validated(config)
        self.root = Path(root)
        self.clock = clock
        self.started = clock()
        self.requests = []
        self._pending_execution_reason = None
        self._snapshot_index = 0
        write_new(
            self.root / "config.json",
            dict(schema="agentbench.episode-resources.v1", **self.config),
        )
        self._snapshot()

    def remaining_seconds(self):
        return max(0.0, self.config["max_elapsed_seconds"] - self._elapsed())

    def _elapsed(self):
        return max(0.0, self.clock() - self.started)

    def _totals(self, rows=None):
        rows = self.requests if rows is None else rows
        outputs = [row["accounted_output_tokens"] for row in rows]
        return (
            sum(row["accounted_input_tokens"] for row in rows),
            sum(outputs) if all(value is not None for value in outputs) else None,
        )

    def _rated(self, input_tokens, output_tokens):
        if (
            self.config["input_rate_ceiling_per_million"] is None
            or input_tokens is None
            or output_tokens is None
        ):
            return None
        return (
            input_tokens * self.config["input_rate_ceiling_per_million"]
            + output_tokens * self.config["output_rate_ceiling_per_million"]
        ) / 1000000

    def _accounted_cost(self, rows=None):
        if self.config["input_rate_ceiling_per_million"] is None:
            return None
        total = 0.0
        for row in self.requests if rows is None else rows:
            rated = self._rated(
                row["accounted_input_tokens"], row["accounted_output_tokens"]
            )
            if rated is None:
                return None
            billed = row.get("provider_reported_cost")
            if billed and billed["currency"] == self.config["currency"]:
                rated = max(rated, billed["amount"])
            total += rated
        return total

    def check_execution(self):
        """Called before physical dispatch and between individual controls.

        Spending the final allowed request does not discard its valid action.
        Time expiry and observed token/cost overruns do prohibit that action.
        """
        if self.remaining_seconds() <= 0:
            self._pending_execution_reason = "max_elapsed_seconds"
        if self._pending_execution_reason:
            raise BudgetExceeded(self._pending_execution_reason)

    def before_request(self, payload):
        self.check_execution()
        if any(row["status"] == "dispatched" for row in self.requests):
            raise RuntimeError("Episode transport calls must be serial")
        if len(self.requests) >= self.config["max_requests"]:
            raise BudgetExceeded("max_requests")
        limits = [
            payload[key]
            for key in ("max_tokens", "max_completion_tokens")
            if key in payload
        ]
        uncapped = not limits and self.config["max_output_tokens"] is None
        if not uncapped and (
            len(limits) != 1 or type(limits[0]) is not int or limits[0] <= 0
        ):
            raise ValueError("Every request requires one explicit output token limit")
        bound, text_bytes, images = _payload_input_bound(payload, self.config)
        ceiling = self.config["max_input_tokens_per_request"]
        if bound > ceiling:
            raise BudgetExceeded("max_input_tokens_per_request")
        # Reserve the whole declared input ceiling, not a convenient average.
        input_tokens, output_tokens = ceiling, None if uncapped else limits[0]
        current_input, current_output = self._totals()
        if current_input + input_tokens > self.config["max_input_tokens"]:
            raise BudgetExceeded("max_input_tokens")
        if self.config["max_output_tokens"] is not None and (
            current_output + output_tokens > self.config["max_output_tokens"]
        ):
            raise BudgetExceeded("max_output_tokens")
        reserved_cost = self._rated(input_tokens, output_tokens)
        previous_cost = self._accounted_cost()
        cost = (
            previous_cost + reserved_cost
            if previous_cost is not None and reserved_cost is not None
            else None
        )
        if self.config["max_cost"] is not None and cost > self.config["max_cost"]:
            raise BudgetExceeded("max_cost")
        wire = json.dumps(
            payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode()
        row = dict(
            request_index=len(self.requests) + 1,
            status="dispatched",
            elapsed_seconds=self._elapsed(),
            remaining_seconds=self.remaining_seconds(),
            payload_sha256=hashlib.sha256(wire).hexdigest(),
            payload_wire_bytes=len(wire),
            input_bound_basis=(
                "provider_verified_declaration"
                if self.config["input_token_ceiling_verified"]
                else "unverified_diagnostic_declaration"
            ),
            payload_declared_bound=bound,
            payload_text_bytes=text_bytes,
            images=images,
            reserved_input_tokens=input_tokens,
            reserved_output_tokens=output_tokens,
            accounted_input_tokens=input_tokens,
            accounted_output_tokens=output_tokens,
            rate_based_reserved_cost=self._rated(input_tokens, output_tokens),
        )
        # fsync + exclusive publication happen before network execution.
        write_new(
            self.root / "requests" / f"{row['request_index']:06d}-dispatch.json", row
        )
        self.requests.append(row)
        self._snapshot()
        return copy.deepcopy(row)

    def _row(self, reservation):
        index = reservation.get("request_index")
        if type(index) is not int or not 1 <= index <= len(self.requests):
            raise ValueError("Unknown resource reservation")
        row = self.requests[index - 1]
        if row != reservation or row["status"] != "dispatched":
            raise ValueError("Resource reservation was changed or already reconciled")
        return row

    def after_response(self, reservation, result, evidence=None):
        row = self._row(reservation)
        usage = result.get("usage") if isinstance(result, dict) else None
        usage = usage if isinstance(usage, dict) else {}
        observed = {}
        for name in ("prompt_tokens", "completion_tokens", "total_tokens"):
            if type(usage.get(name)) is int and usage[name] >= 0:
                observed[name] = usage[name]
        changes = dict(status="response", observed_usage=observed)
        rejection = (
            evidence.get("response_rejection") if isinstance(evidence, dict) else None
        )
        if isinstance(rejection, str) and re.fullmatch(
            r"[a-z][a-z0-9_]{0,95}", rejection, flags=re.ASCII
        ):
            changes.update(response_accepted=False, rejection_category=rejection)
        for name, field in (
            ("prompt_tokens", "accounted_input_tokens"),
            ("completion_tokens", "accounted_output_tokens"),
        ):
            changes[field] = observed.get(name, row[field])
        changes["usage_status"] = (
            "reported"
            if {"prompt_tokens", "completion_tokens"} <= observed.keys()
            else "partial_or_unknown_reservation_retained"
        )
        if {
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
        } <= observed.keys() and observed["total_tokens"] != observed[
            "prompt_tokens"
        ] + observed[
            "completion_tokens"
        ]:
            changes["usage_status"] = "inconsistent_reported_usage"
            self._pending_execution_reason = "inconsistent_reported_usage"
        # Only explicit provider amounts with a currency count as billed cost.
        billed = result.get("billing") if isinstance(result, dict) else None
        changes["provider_reported_cost"] = None
        if (
            isinstance(billed, dict)
            and type(billed.get("amount")) in (int, float)
            and math.isfinite(billed["amount"])
            and billed["amount"] >= 0
            and isinstance(billed.get("currency"), str)
            and len(billed["currency"]) == 3
            and billed["currency"].isalpha()
        ):
            changes["provider_reported_cost"] = dict(
                amount=billed["amount"], currency=billed["currency"].upper()
            )
        return self._finish(row, changes)

    def after_error(self, reservation, error):
        row = self._row(reservation)
        # Neither provider error messages nor credentials/prompt text are persisted.
        changes = dict(
            status="error",
            error_type=type(error).__name__,
            usage_status="unknown_reservation_retained",
            observed_usage={},
            provider_reported_cost=None,
        )
        usage, diagnostic = _failed_stream_usage(error)
        if diagnostic is not None:
            changes.update(
                stream_failure=diagnostic,
                error_category=diagnostic["category"],
                response_accepted=False,
            )
        if usage is not None:
            changes.update(
                usage_status="reported_on_failed_stream",
                observed_usage=usage,
                accounted_input_tokens=usage["prompt_tokens"],
                accounted_output_tokens=usage["completion_tokens"],
            )
        return self._finish(row, changes)

    def _finish(self, row, changes):
        receipt = dict(
            request_index=row["request_index"],
            response_elapsed_seconds=self._elapsed(),
            request_elapsed_seconds=max(0.0, self._elapsed() - row["elapsed_seconds"]),
            **changes,
        )
        for field in ("accounted_input_tokens", "accounted_output_tokens"):
            receipt.setdefault(field, row[field])
        # Detect violated declarations independently of aggregate availability.
        if changes.get("accounted_input_tokens", 0) > row["reserved_input_tokens"]:
            self._pending_execution_reason = "input_token_ceiling_exceeded"
        if (
            row["reserved_output_tokens"] is not None
            and changes.get("accounted_output_tokens", 0)
            > row["reserved_output_tokens"]
        ):
            self._pending_execution_reason = "output_token_ceiling_exceeded"
        proposed = dict(row, **changes)
        proposed_rows = [proposed if item is row else item for item in self.requests]
        input_total, output_total = self._totals(proposed_rows)
        if input_total > self.config["max_input_tokens"]:
            self._pending_execution_reason = "max_input_tokens"
        if (
            self.config["max_output_tokens"] is not None
            and output_total > self.config["max_output_tokens"]
        ):
            self._pending_execution_reason = "max_output_tokens"
        rated = self._accounted_cost(proposed_rows)
        if self.config["max_cost"] is not None and rated > self.config["max_cost"]:
            self._pending_execution_reason = "max_cost"
        billed = proposed.get("provider_reported_cost")
        if (
            self.config["max_cost"] is not None
            and billed
            and billed["currency"] != self.config["currency"]
        ):
            self._pending_execution_reason = "billing_currency_mismatch"
        if self.remaining_seconds() <= 0:
            self._pending_execution_reason = "max_elapsed_seconds"
        receipt["execution_stop_reason"] = self._pending_execution_reason
        write_new(
            self.root / "requests" / f"{row['request_index']:06d}-result.json", receipt
        )
        row.update(changes)
        self._snapshot()
        return receipt

    def summary(self):
        input_total, output_total = self._totals()
        billed = [row.get("provider_reported_cost") for row in self.requests]
        billed = [item for item in billed if item is not None]
        currencies = {item["currency"] for item in billed}
        complete_billing = bool(self.requests) and len(billed) == len(self.requests)
        amount = (
            sum(item["amount"] for item in billed)
            if complete_billing and len(currencies) == 1
            else None
        )
        return dict(
            schema="agentbench.episode-resources.v1",
            elapsed_seconds=self._elapsed(),
            remaining_seconds=self.remaining_seconds(),
            requests_dispatched=len(self.requests),
            responses_received=sum(
                row["status"] == "response" for row in self.requests
            ),
            errors=sum(row["status"] == "error" for row in self.requests),
            accounted_input_tokens=input_total,
            accounted_output_tokens=output_total,
            reported_output_tokens=sum(
                row.get("observed_usage", {}).get("completion_tokens", 0)
                for row in self.requests
            ),
            usage_status=(
                (
                    "reported"
                    if all(
                        row.get("usage_status") == "reported" for row in self.requests
                    )
                    else "reported_including_failed_streams"
                )
                if self.requests
                and all(
                    row.get("usage_status") in ("reported", "reported_on_failed_stream")
                    for row in self.requests
                )
                else "partial_or_unknown_reservation_retained"
            ),
            rate_based_accounted_cost=self._rated(input_total, output_total),
            cost_budget_accounted_amount=self._accounted_cost(),
            rate_currency=self.config["currency"],
            cost_status="provider_reported" if amount is not None else "unknown",
            provider_reported_cost=amount,
            provider_reported_currency=(
                next(iter(currencies)) if amount is not None else None
            ),
            verified_monetary_cap=self.config["max_cost"] is not None,
            execution_stop_reason=(
                "max_elapsed_seconds"
                if self.remaining_seconds() <= 0
                else self._pending_execution_reason
            ),
            config_path=str(self.root / "config.json"),
            snapshots_path=str(self.root / "snapshots"),
        )

    def _snapshot(self):
        self._snapshot_index += 1
        write_new(
            self.root / "snapshots" / f"{self._snapshot_index:06d}.json", self.summary()
        )


class _DeadlineOpener:
    def __init__(self, base, budget):
        self.base, self.budget = base, budget

    def open(self, request, *args, **kwargs):
        # Gateway lock/rate-limit waits may have consumed time since reservation.
        self.budget.check_execution()
        kwargs["timeout"] = min(
            kwargs.get("timeout", self.budget.remaining_seconds()),
            self.budget.remaining_seconds(),
        )
        return self.base.open(request, *args, **kwargs)


class BudgetedTransport:
    """Wrap either VQA or controller transport using one shared EpisodeBudget."""

    def __init__(self, base_transport, budget):
        object.__setattr__(self, "base_transport", base_transport)
        object.__setattr__(self, "budget", budget)

    def __getattr__(self, name):
        return getattr(self.base_transport, name)

    def __setattr__(self, name, value):
        if name in ("base_transport", "budget"):
            object.__setattr__(self, name, value)
        else:
            setattr(self.base_transport, name, value)

    def prepare_payload(self, payload):
        return self.base_transport.prepare_payload(payload)

    def complete(self, payload):
        prepared = self.prepare_payload(copy.deepcopy(payload))
        reservation = self.budget.before_request(prepared)
        config = getattr(self.base_transport, "config", None)
        old_config = copy.deepcopy(config) if config is not None else None
        opener = getattr(self.base_transport, "opener", None)
        guard_existed = hasattr(self.base_transport, "resource_guard")
        old_guard = getattr(self.base_transport, "resource_guard", None)
        try:
            self.base_transport.resource_guard = self.budget
            if config is not None:
                config["timeout_seconds"] = min(
                    config.get("timeout_seconds", 600), self.budget.remaining_seconds()
                )
            if opener is not None:
                self.base_transport.opener = _DeadlineOpener(opener, self.budget)
            result, evidence = self.base_transport.complete(prepared)
        except Exception as error:
            from .gateway import GatewayFailure

            if isinstance(error, GatewayFailure) and error.provider_receipt is not None:
                # Complete HTTP responses can be rejected before a tool is
                # dispatched. Their provider-reported usage is still real and
                # must settle this reservation once, without another request.
                receipt = self.budget.after_response(
                    reservation, error.provider_receipt, error.transport_evidence
                )
            else:
                receipt = self.budget.after_error(reservation, error)
            if isinstance(error, GatewayFailure):
                error.transport_evidence = dict(
                    error.transport_evidence or {}, resources=receipt
                )
            if receipt.get("usage_status") != "reported_on_failed_stream":
                self.budget.check_execution()
            # A rejected stream cannot drive a physical action. Preserve its
            # original failure; _finish has already retained any budget stop,
            # enforced before every later HTTP request or physical control.
            raise
        finally:
            if config is not None:
                config.clear()
                config.update(old_config)
            if opener is not None:
                self.base_transport.opener = opener
            if guard_existed:
                self.base_transport.resource_guard = old_guard
            else:
                del self.base_transport.resource_guard
        receipt = self.budget.after_response(reservation, result, evidence)
        return result, dict(evidence, resources=receipt)
