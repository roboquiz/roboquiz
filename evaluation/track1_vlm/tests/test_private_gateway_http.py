"""Private gateway HTTP is explicit and preserves the external identity path."""

import json

import pytest

from agentbench.gateway import GatewayChatTransport
from agentbench.process_campaign import _config
from agentbench.process_context_probes import qa_configuration
from agentbench.storage import fingerprint


def configuration(tmp_path, host="10.0.0.2"):
    return {
        "provider": "gateway-chat-completions",
        "model": "fixture/M3",
        "endpoint": f"http://{host}:4407/v1/chat/completions",
        "accepted_response_models": ["fixture/M3"],
        "account_lock": str(tmp_path / "account.lock"),
        "allow_private_http": True,
        "min_start_interval_seconds": 0,
    }


@pytest.mark.parametrize(
    "host",
    ["10.0.0.1", "10.255.255.254", "172.16.0.1", "172.31.255.254", "192.168.1.5"],
)
def test_explicit_private_http_accepts_only_rfc1918_literals(tmp_path, host):
    transport = GatewayChatTransport(configuration(tmp_path, host), "private-key")
    assert transport.local is False


@pytest.mark.parametrize(
    "host",
    [
        "127.0.0.1",
        "localhost",
        "gateway.internal",
        "10.0.0.2.example.com",
        "172.15.255.255",
        "172.32.0.1",
        "192.169.0.1",
        "8.8.8.8",
        "169.254.169.254",
        "100.64.0.1",
        "192.0.2.1",
        "0.0.0.0",
        "[::1]",
        "[fd00::1]",
    ],
)
def test_opt_in_does_not_allow_dns_public_loopback_or_other_special_ranges(
    tmp_path, host
):
    with pytest.raises(ValueError, match="HTTPS"):
        GatewayChatTransport(configuration(tmp_path, host), "private-key")


@pytest.mark.parametrize("value", [None, 0, 1, "true", [], {}])
def test_private_http_flag_is_strict_boolean(tmp_path, value):
    config = configuration(tmp_path)
    config["allow_private_http"] = value
    with pytest.raises(ValueError, match="boolean"):
        GatewayChatTransport(config, "private-key")


@pytest.mark.parametrize("flag", [False, "absent"])
def test_private_http_requires_opt_in(tmp_path, flag):
    config = configuration(tmp_path)
    if flag == "absent":
        config.pop("allow_private_http")
    else:
        config["allow_private_http"] = flag
    with pytest.raises(ValueError, match="HTTPS"):
        GatewayChatTransport(config, "private-key")


@pytest.mark.parametrize("credential", [None, "", 7])
def test_private_http_still_requires_external_gateway_auth(tmp_path, credential):
    with pytest.raises(ValueError, match="absent"):
        GatewayChatTransport(configuration(tmp_path), credential)


def test_private_http_preserves_gateway_evidence_without_credential(tmp_path):
    config = configuration(tmp_path)

    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self, size):
            return json.dumps(
                {"model": config["model"], "choices": [{"message": {"content": "ok"}}]}
            ).encode()

    class Opener:
        def open(self, request, **kwargs):
            assert request.full_url == config["endpoint"]
            assert request.get_header("Authorization") == "Bearer private-key"
            assert "allow_private_http" not in json.loads(request.data)
            return Response()

    _, evidence = GatewayChatTransport(config, "private-key", opener=Opener()).complete(
        {"model": config["model"], "messages": []}
    )
    assert evidence["provider"] == "user-supplied-openai-compatible-gateway"
    assert evidence["endpoint"] == config["endpoint"]
    assert evidence["transport_attempts"] == 1
    assert "private-key" not in json.dumps(evidence)
    assert fingerprint(config) != fingerprint(dict(config, allow_private_http=False))


def test_private_route_survives_both_deferred_qa_configuration_paths(tmp_path):
    config = configuration(tmp_path)
    assert _config(config) == config
    identity = {
        "model": config["model"],
        "provider": config["provider"],
        "endpoint": config["endpoint"],
        "accepted_response_models": config["accepted_response_models"],
        "version": {},
    }
    metadata = {"source": {"candidate_identity": identity, "controller_generation": {}}}
    stage = qa_configuration(metadata, config)
    assert stage["provider"] == "gateway-chat-completions"
    assert stage["allow_private_http"] is True
    assert stage["endpoint"] == config["endpoint"]
    GatewayChatTransport(stage, "configuration-validation-only")
