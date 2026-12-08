"""The control-only diagnostic really omits inherited output limits on the wire."""

import json
from types import SimpleNamespace

import pytest

from agentbench.gateway import GatewayChatTransport, gateway_policy
from agentbench.storage import write_new


def diagnostic_config(tmp_path):
    return dict(
        provider="local-openai",
        endpoint="http://localhost:18435/v1/chat/completions",
        model="fixture-model",
        account_lock=str(tmp_path / "account.lock"),
        min_start_interval_seconds=0,
        diagnostic_only=True,
        omit_output_token_limit=True,
        omit_undeclared_reasoning_effort=True,
        stop_on_output_truncation=True,
    )


@pytest.mark.parametrize("limit", ["max_tokens", "max_completion_tokens"])
def test_wire_omits_vendor_limit_and_records_provider_default(tmp_path, limit):
    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self, n):
            return json.dumps(
                dict(model="fixture-model", choices=[dict(message={"content": "ok"})])
            ).encode()

    class Opener:
        def open(self, request, **kwargs):
            body = json.loads(request.data)
            assert "max_tokens" not in body and "max_completion_tokens" not in body
            return Response()

    transport = GatewayChatTransport(diagnostic_config(tmp_path), None, opener=Opener())
    _, audit = transport.complete(
        dict(model="fixture-model", messages=[], **{limit: 16384})
    )
    assert audit["client_output_token_limit"] is None
    assert (
        not {"max_tokens", "max_completion_tokens"}
        & audit["actual_generation_parameters"].keys()
    )


@pytest.mark.parametrize(
    "change",
    [
        dict(diagnostic_only=False),
        dict(max_tokens=4096),
        dict(extra_body={"max_completion_tokens": 16384}),
    ],
)
def test_uncapped_setting_cannot_silently_override_formal_or_explicit_budget(
    tmp_path, change
):
    with pytest.raises(ValueError, match="explicit diagnostic"):
        GatewayChatTransport(dict(diagnostic_config(tmp_path), **change), None)


def test_control_metadata_has_no_inherited_limit_and_length_stops_after_saved_response(
    tmp_path, monkeypatch
):
    from agentbench import gateway

    class ProviderFailure(RuntimeError):
        def __init__(self, message, category):
            self.category = category

    module = SimpleNamespace(
        MODEL="old",
        EFFORT="old",
        PROVIDER="old",
        REVISION="old",
        adapted_text=lambda value: value,
        rejected_input=lambda *args: {},
        ProviderFailure=ProviderFailure,
    )

    class Policy:
        def __init__(self, output, transport, **kwargs):
            self.audit = output / "audit"
            self.audit.mkdir(parents=True)
            self.agent = self.audit / "agent"
            (self.agent / "context").mkdir(parents=True)
            self.prompt = "fixture"
            self.messages = [{"role": "system", "content": self.prompt}]
            self.specs = []
            self.model_calls = 0
            self.context_payload_metadata = dict(
                model="fixture-model", max_completion_tokens=16384
            )
            write_new(self.audit / "worker.json", dict(max_completion_tokens=16384))

        def _payload(self, rollout=None):
            return dict(self.context_payload_metadata, messages=[], tools=self.specs)

        def _model(self, rollout=None):
            self.model_calls += 1
            write_new(
                self.audit / "saved-first-response.json", {"finish_reason": "length"}
            )
            return {"content": "", "tool_calls": []}, "length"

    module.MiniMaxPolicy = Policy
    others = [
        SimpleNamespace(MODEL="old", EFFORT="old", PROVIDER="old") for _ in range(3)
    ]
    modules = dict(
        zip(
            (
                "hybrid_rollout.robodojo.minimax_backend",
                "hybrid_rollout.robodojo.settings",
                "hybrid_rollout.robodojo.robodojo_server.client",
                "hybrid_rollout.robodojo.robodojo_server.gpt_only_client",
            ),
            [module] + others,
        )
    )
    monkeypatch.setattr(gateway, "load", modules.__getitem__)
    output = tmp_path / "controller"
    with gateway_policy(output, diagnostic_config(tmp_path), None) as policy:
        assert "max_completion_tokens" not in policy._payload()
        assert "max_tokens" not in policy.context_payload_metadata
        worker = json.loads((policy.audit / "worker.json").read_text())
        assert "max_completion_tokens" not in worker
        assert worker["omit_output_token_limit"] is True
        with pytest.raises(ProviderFailure) as caught:
            policy._model()
        assert caught.value.category == "provider_output_truncated"
        assert policy.model_calls == 1
        assert (policy.audit / "saved-first-response.json").exists()
        receipt = json.loads((output / "provider_output_truncation.json").read_text())
        assert receipt["automatic_continuation"] is False
        assert receipt["client_output_token_limit_omitted"] is True
