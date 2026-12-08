"""All QA transmission tests use fake HTTP/RPC peers; no inference/network."""

import copy
import http.client
import io
import json
import socket
import urllib.error
from dataclasses import replace
from pathlib import Path

import pytest

from agentbench.config import ModelProfile, load_model_profile
from agentbench.gateway_stream import CURRENT_SSE_FORMAT
from agentbench.native16 import qa_transport as transport


ROOT = Path(__file__).parents[1]
PROFILE = ModelProfile(
    name="qa-test",
    model="frozen-model",
    base_url="https://provider.example/v1",
    transport="json",
    retries=9,
    timeout_seconds=73,
)
BODY = dict(
    model="frozen-model",
    messages=[
        dict(role="system", content="Original instructions."),
        dict(
            role="user",
            content=[
                dict(
                    type="image_url",
                    image_url=dict(url="data:image/png;base64,ORIGINAL-BYTES"),
                ),
                dict(type="text", text="Answer the frozen question."),
            ],
        ),
    ],
    tools=[
        dict(
            type="function",
            function=dict(name="robodojo_act", parameters=dict(type="object")),
        )
    ],
    tool_choice="none",
    parallel_tool_calls=False,
    stream=False,
    reasoning_effort="high",
    max_tokens=65536,
    thinking=dict(type="enabled"),
)


def wire(body):
    # Preserve intentionally different whitespace: the transport may not
    # serialize it again even though the semantic object matches.
    return json.dumps(body, ensure_ascii=False, indent=3).encode()


def response(
    *, content="exact unedited content", finish="stop", model="frozen-model", **message
):
    return json.dumps(
        dict(
            id="response-1",
            model=model,
            choices=[
                dict(
                    index=0,
                    message=dict(role="assistant", content=content, **message),
                    finish_reason=finish,
                )
            ],
            usage=dict(prompt_tokens=10, completion_tokens=2, total_tokens=12),
        )
    ).encode()


class FakeResponse:
    def __init__(self, chunks, status=200):
        self.chunks = list(chunks)
        self.status = status
        self.closed = False

    def read1(self, size):
        if not self.chunks:
            return b""
        value = self.chunks.pop(0)
        if isinstance(value, Exception):
            raise value
        if len(value) > size:
            self.chunks.insert(0, value[size:])
            return value[:size]
        return value

    read = read1

    def close(self):
        self.closed = True


class FakeOpener:
    def __init__(self, value):
        self.value = value
        self.calls = []

    def open(self, request, timeout):
        self.calls.append((request, timeout))
        if isinstance(self.value, Exception):
            raise self.value
        return self.value


def fake_http(monkeypatch, value):
    opener = FakeOpener(value)
    handlers = []

    def build(*given):
        handlers.extend(given)
        return opener

    monkeypatch.setattr(transport.urllib.request, "build_opener", build)
    return opener, handlers


def call(body=None, profile=PROFILE):
    body = copy.deepcopy(BODY if body is None else body)
    return transport.transmit(
        profile, body, wire(body), "test-credential", accepted_models=["frozen-model"]
    )


def test_exact_wire_and_generation_image_bytes_no_proxy_redirect_or_retry(monkeypatch):
    peer = FakeResponse([response()])
    opener, handlers = fake_http(monkeypatch, peer)
    original = copy.deepcopy(BODY)
    raw_wire = wire(original)
    result = transport.transmit(
        PROFILE, original, raw_wire, "test-credential", accepted_models=["frozen-model"]
    )
    assert result["complete"] is True and result["error"] is None
    assert result["raw"] == response() and peer.closed
    assert len(opener.calls) == 1
    request, timeout = opener.calls[0]
    assert request.data is raw_wire
    assert request.full_url == "https://provider.example/v1/chat/completions"
    assert request.method == "POST" and timeout == 73
    assert request.headers["Authorization"] == "Bearer test-credential"
    assert original == BODY
    assert (
        next(
            item
            for item in handlers
            if isinstance(item, transport.urllib.request.ProxyHandler)
        ).proxies
        == {}
    )
    assert (
        next(
            item for item in handlers if isinstance(item, transport._NoRedirect)
        ).redirect_request(None, None, None, None, None, None)
        is None
    )


@pytest.mark.parametrize("status", [302, 400, 401, 429, 500, 503])
def test_http_errors_keep_raw_body_and_never_retry(monkeypatch, status):
    raw = b'{"error":"provider body retained privately"}'
    error = urllib.error.HTTPError(
        "https://provider.example", status, "error", {}, io.BytesIO(raw)
    )
    opener, _ = fake_http(monkeypatch, error)
    result = call()
    assert result["raw"] == raw and result["http_status"] == status
    assert result["complete"] is False and result["error"] == f"http_{status}"
    assert len(opener.calls) == 1


@pytest.mark.parametrize(
    "failure,category",
    [
        (socket.timeout("secret-detail"), "timeout"),
        (urllib.error.URLError(socket.timeout()), "timeout"),
        (urllib.error.URLError("secret-detail"), "connection"),
        (ConnectionError("secret-detail"), "connection"),
    ],
)
def test_connection_failures_do_not_leak_exception_text_or_retry(
    monkeypatch, failure, category
):
    opener, _ = fake_http(monkeypatch, failure)
    result = call()
    assert result["error"] == category and result["raw"] is None
    assert "secret-detail" not in json.dumps(result)
    assert len(opener.calls) == 1


@pytest.mark.parametrize(
    "failure,partial,category",
    [
        (socket.timeout(), b"", "timeout"),
        (http.client.IncompleteRead(b"tail", 100), b"tail", "transport_interrupted"),
        (ConnectionError(), b"", "transport_interrupted"),
    ],
)
def test_partial_json_bytes_retained(monkeypatch, failure, partial, category):
    fake_http(monkeypatch, FakeResponse([b'{"model":"', failure]))
    result = call()
    assert result["raw"] == b'{"model":"' + partial
    assert not result["complete"] and result["error"] == category


@pytest.mark.parametrize(
    "raw,category",
    [
        (b"{broken", "saved_response_invalid_json"),
        (b'{"model":"frozen-model","model":"other"}', "stream_duplicate_json_field"),
        (response(model="unfrozen-model"), "model_identity_mismatch"),
        (b'{"error":{"message":"provider text"}}', "provider_error"),
    ],
)
def test_invalid_envelopes_preserve_original_raw(monkeypatch, raw, category):
    opener, _ = fake_http(monkeypatch, FakeResponse([raw]))
    result = call()
    assert result["raw"] == raw and result["error"] == category
    assert not result["complete"] and len(opener.calls) == 1


@pytest.mark.parametrize(
    "content,finish,extra",
    [
        ("", "stop", {}),
        ("{partial", "length", {}),
        (
            None,
            "tool_calls",
            {
                "tool_calls": [
                    dict(
                        id="call-1",
                        type="function",
                        function=dict(name="robodojo_act", arguments="{}"),
                    )
                ]
            },
        ),
        (None, "stop", {"refusal": "declined"}),
    ],
)
def test_transport_does_not_judge_or_repair_first_answer(
    monkeypatch, content, finish, extra
):
    raw = response(content=content, finish=finish, **extra)
    fake_http(monkeypatch, FakeResponse([raw]))
    result = call()
    value = transport.decode_response(
        **{
            key: result[key]
            for key in ("raw", "http_status", "response_format", "complete", "error")
        },
        accepted_models=["frozen-model"],
    )
    assert result["complete"] and result["raw"] == raw
    assert value["choices"][0]["message"]["content"] == content
    assert value["choices"][0]["finish_reason"] == finish


def sse(*, finish=True, model="frozen-model"):
    chunks = [
        dict(
            id="r",
            model=model,
            choices=[
                dict(
                    index=0,
                    delta=dict(role="assistant", content="{answer}"),
                    finish_reason=None,
                )
            ],
        )
    ]
    if finish:
        chunks.append(
            dict(
                id="r",
                model=model,
                choices=[dict(index=0, delta={}, finish_reason="stop")],
            )
        )
    return (
        b"".join(b"data: " + json.dumps(chunk).encode() + b"\n\n" for chunk in chunks)
        + b"data: [DONE]\n\n"
    )


def test_sse_uses_shared_strict_decoder_and_preserves_raw(monkeypatch):
    raw = sse()
    fake_http(monkeypatch, FakeResponse([raw[:19], raw[19:]]))
    result = call(dict(BODY, stream=True))
    assert result["response_format"] == CURRENT_SSE_FORMAT
    assert result["complete"] and result["raw"] == raw
    decoded = transport.decode_response(
        **{
            key: result[key]
            for key in ("raw", "http_status", "response_format", "complete", "error")
        },
        accepted_models=["frozen-model"],
    )
    assert decoded["choices"][0]["message"]["content"] == "{answer}"


@pytest.mark.parametrize(
    "raw,category",
    [
        (sse(finish=False), "stream_missing_finish"),
        (sse(model="wrong-model"), "model_identity_mismatch"),
    ],
)
def test_sse_errors_retain_raw_and_do_not_retry(monkeypatch, raw, category):
    opener, _ = fake_http(monkeypatch, FakeResponse([raw]))
    result = call(dict(BODY, stream=True))
    assert not result["complete"] and result["error"] == category
    assert result["raw"] == raw and len(opener.calls) == 1


def test_sse_interrupted_read_preserves_partial(monkeypatch):
    raw = b'data: {"model":"frozen-model"'
    fake_http(monkeypatch, FakeResponse([raw, socket.timeout()]))
    result = call(dict(BODY, stream=True))
    assert not result["complete"] and result["raw"] == raw
    assert result["error"] == "stream_transport_failure"


@pytest.mark.parametrize(
    "mutation",
    [dict(tool_choice="auto"), dict(parallel_tool_calls=True), dict(model="different")],
)
def test_invalid_frozen_request_is_rejected_before_any_network(monkeypatch, mutation):
    opener, _ = fake_http(monkeypatch, FakeResponse([response()]))
    result = call(dict(BODY, **mutation))
    assert result["error"] == "qa_transport_request_invalid" and not opener.calls


def test_wire_mismatch_and_scripted_provider_cannot_be_sent(monkeypatch):
    opener, _ = fake_http(monkeypatch, FakeResponse([response()]))
    assert (
        transport.transmit(
            PROFILE, BODY, b"{}", "key", accepted_models=["frozen-model"]
        )["error"]
        == "qa_transport_request_invalid"
    )
    assert (
        call(profile=replace(PROFILE, provider="scripted"))["error"]
        == "qa_transport_provider_unsupported"
    )
    assert not opener.calls


def test_response_limit_retains_bounded_oversize_evidence(monkeypatch):
    monkeypatch.setattr(transport, "MAX_RESPONSE_BYTES", 8)
    fake_http(monkeypatch, FakeResponse([b"0123456789"]))
    result = call()
    assert result["error"] == "response_too_large" and result["raw"] == b"012345678"


@pytest.mark.parametrize("stream", [False, True])
def test_declared_content_length_early_eof_is_not_complete(monkeypatch, stream):
    raw = sse() if stream else response()

    class Socket:
        def makefile(self, mode):
            return io.BytesIO(
                b"HTTP/1.1 200 OK\r\nContent-Length: "
                + str(len(raw) + 13).encode()
                + b"\r\n\r\n"
                + raw
            )

    # HTTPResponse.read1 returns an empty body without raising IncompleteRead
    # here; the remaining .length is the decisive transport-integrity signal.
    peer = http.client.HTTPResponse(Socket())
    peer.begin()
    fake_http(monkeypatch, peer)
    result = call(dict(BODY, stream=stream))
    assert result["raw"] == raw and result["error"] == "transport_interrupted"
    assert not result["complete"]


def test_saved_decoder_rejects_response_model_even_if_receipt_claims_complete():
    with pytest.raises(ValueError, match="model_identity_mismatch"):
        transport.decode_response(
            response(model="unbound"),
            http_status=200,
            response_format="json",
            complete=True,
            error=None,
            accepted_models=["frozen-model"],
        )


def codex_profile(tmp_path):
    original = load_model_profile(ROOT / "tests/fixtures/engine_profiles/codex-gpt-6.1-sol-xhigh.json")
    return replace(
        original,
        codex=dict(
            original.codex,
            home=str(tmp_path / "qa-codex-home"),
            catalog=str(ROOT / "configs/models/codex-catalogs/gpt-6.1-sol.json"),
        ),
    )


def codex_body():
    return dict(BODY, model="gpt-6.1-sol", reasoning_effort="xhigh", max_tokens=None)


def test_codex_preflight_pins_empty_tool_catalogue_and_rejects_unknown_home_config(
    tmp_path,
):
    profile = codex_profile(tmp_path)
    good = transport.preflight_profile(profile)
    assert (
        good["supported"]
        and good["catalogue_sha256"] == transport.CODEX_QA_CATALOGUE_SHA256
    )
    assert good["dynamic_tools"] == good["tool_handlers"] == []
    home = Path(profile.codex["home"])
    home.mkdir()
    (home / "config.toml").write_text(
        '[mcp_servers.unapproved]\ncommand="secret-command"\n'
    )
    bad = transport.preflight_profile(profile)
    assert not bad["supported"] and bad["error"] == "codex_qa_home_config_not_qualified"
    assert "secret-command" not in json.dumps(bad)


def test_codex_unknown_catalogue_is_not_supported(tmp_path):
    profile = codex_profile(tmp_path)
    catalog = tmp_path / "catalog.json"
    catalog.write_text('{"models":[]}')
    changed = replace(profile, codex=dict(profile.codex, catalog=str(catalog)))
    assert (
        transport.preflight_profile(changed)["error"]
        == "codex_qa_catalogue_not_qualified"
    )


class FakeRPC:
    def __init__(self, *, quota=False, model="gpt-6.1-sol"):
        self.calls, self.closed, self.quota = [], False, quota
        self.model = model
        self.events = [
            dict(
                method="rawResponseItem/completed",
                params=dict(
                    turnId="turn1",
                    item=dict(
                        type="message",
                        role="assistant",
                        content=[dict(type="output_text", text="FIRST ANSWER")],
                    ),
                ),
            ),
            dict(
                method="rawResponse/completed",
                params=dict(
                    turnId="turn1",
                    usage=dict(input_tokens=1, output_tokens=1, total_tokens=2),
                    responseId="response1",
                ),
            ),
        ]

    def request(self, method, params, deadline):
        self.calls.append((method, copy.deepcopy(params)))
        if method == "initialize":
            return dict(userAgent="fake-agentbench")
        if method == "thread/start":
            return dict(thread=dict(id="thread1"), model=self.model)
        if method == "turn/start":
            if self.quota:
                from agentbench.models.codex_app_server import _QuotaExhausted

                raise _QuotaExhausted("private quota text")
            return dict(turn=dict(id="turn1"))
        return {}

    def notify(self, method, params=None):
        self.calls.append((method, copy.deepcopy(params)))

    def next(self, deadline):
        return self.events.pop(0)

    def respond(self, ident, **kwargs):
        self.calls.append(("rpc_response", dict(id=ident, **kwargs)))

    def close(self):
        self.closed = True


def test_codex_qa_projects_history_with_no_tools_and_samples_once(
    tmp_path, monkeypatch
):
    from agentbench.models.codex_app_server import CodexAppServerClient, to_responses

    profile, body = codex_profile(tmp_path), codex_body()
    peer = FakeRPC()
    starts = []

    def start(self):
        starts.append(self)
        return peer

    monkeypatch.setattr(CodexAppServerClient, "_start", start)
    original = copy.deepcopy(body)
    result = transport.transmit(
        profile, body, wire(body), None, accepted_models=["gpt-6.1-sol"]
    )
    assert result["complete"] and peer.closed and len(starts) == 1
    assert (
        json.loads(result["raw"])["choices"][0]["message"]["content"] == "FIRST ANSWER"
    )
    methods = [name for name, _ in peer.calls]
    assert methods.count("turn/start") == 1
    params = dict(peer.calls)
    assert params["thread/start"]["dynamicTools"] == []
    assert params["thread/start"]["sandbox"] == "read-only"
    assert (
        params["thread/inject_items"]["items"] == to_responses(original["messages"])[1]
    )
    assert params["turn/start"]["effort"] == "xhigh"
    assert body == original
    assert result["projection"]["original_tools_declarations"] == body["tools"]
    assert result["projection"]["registered_tool_handlers"] == []
    assert transport.verify_projection(
        profile, body, result["projection"], wire=wire(body)
    )
    changed = copy.deepcopy(result["projection"])
    changed["thread_start"]["dynamicTools"] = body["tools"]
    with pytest.raises(ValueError, match="thread_projection_changed"):
        transport.verify_projection(profile, body, changed, wire=wire(body))


def test_codex_quota_stops_after_one_attempt_without_wait_or_retry(
    tmp_path, monkeypatch
):
    from agentbench.models.codex_app_server import CodexAppServerClient

    profile, body = codex_profile(tmp_path), codex_body()
    peer = FakeRPC(quota=True)
    starts = []

    def start(self):
        starts.append(self)
        return peer

    monkeypatch.setattr(CodexAppServerClient, "_start", start)
    monkeypatch.setattr(
        CodexAppServerClient,
        "_wait_for_quota",
        lambda *args: pytest.fail("quota retry forbidden"),
    )
    result = transport.transmit(
        profile, body, wire(body), None, accepted_models=["gpt-6.1-sol"]
    )
    assert result["error"] == "codex_usage_limit" and not result["complete"]
    assert result["raw"] and peer.closed and len(starts) == 1
    assert [name for name, _ in peer.calls].count("turn/start") == 1


def test_codex_unknown_configuration_rejected_before_app_server(tmp_path, monkeypatch):
    from agentbench.models.codex_app_server import CodexAppServerClient

    profile, body = codex_profile(tmp_path), codex_body()
    home = Path(profile.codex["home"])
    home.mkdir()
    (home / "config.toml").write_text("unknown_setting = true\n")
    monkeypatch.setattr(
        CodexAppServerClient, "_start", lambda self: pytest.fail("must not start")
    )
    result = transport.transmit(
        profile, body, wire(body), None, accepted_models=["gpt-6.1-sol"]
    )
    assert (
        not result["complete"]
        and result["error"] == "codex_qa_home_config_not_qualified"
    )
    assert result["projection"]["app_server_started"] is False


def test_codex_tool_attempt_is_recorded_without_tool_execution(tmp_path, monkeypatch):
    from agentbench.models.codex_app_server import CodexAppServerClient

    profile, body = codex_profile(tmp_path), codex_body()
    peer = FakeRPC()
    peer.events = [
        dict(id=900, method="item/tool/requestUserInput", params=dict(turnId="turn1")),
        dict(
            method="rawResponseItem/completed",
            params=dict(
                turnId="turn1",
                item=dict(
                    type="function_call",
                    call_id="call1",
                    name="request_user_input",
                    arguments="{}",
                ),
            ),
        ),
        dict(
            method="rawResponse/completed",
            params=dict(turnId="turn1", usage={}, responseId="r"),
        ),
    ]
    monkeypatch.setattr(CodexAppServerClient, "_start", lambda self: peer)
    result = transport.transmit(
        profile, body, wire(body), None, accepted_models=["gpt-6.1-sol"]
    )
    assert result["complete"] and result["error"] is None
    value = transport.decode_response(
        **{
            key: result[key]
            for key in ("raw", "http_status", "response_format", "complete", "error")
        },
        accepted_models=["gpt-6.1-sol"],
    )
    assert (
        value["choices"][0]["message"]["tool_calls"][0]["function"]["name"]
        == "request_user_input"
    )
    assert not [row for row in peer.calls if row[0] == "rpc_response"]
    assert dict(peer.calls)["thread/start"]["dynamicTools"] == []


def test_codex_projection_cannot_claim_dispatch_for_unqualified_profile(tmp_path):
    profile, body = codex_profile(tmp_path), codex_body()
    profile = replace(profile, temperature=0.2)
    projection = transport.request_projection(profile, body, wire=wire(body))
    projection["app_server_started"] = True
    with pytest.raises(ValueError, match="unsupported_configuration_dispatched"):
        transport.verify_projection(profile, body, projection, wire=wire(body))


# Luna is separately qualified by the exact catalogue reviewed for this run.
# These tests never create an app-server or inference request.
def luna_profile(tmp_path):
    original = codex_profile(tmp_path)
    return replace(
        original,
        name="codex-gpt-6-luna-xhigh",
        model="gpt-6-luna",
        codex=dict(original.codex,
                   catalog=str(ROOT / "configs/models/codex-catalogs/gpt-6-luna.json")),
    )


@pytest.mark.parametrize("model", ["gpt-6.1-sol", "gpt-6-luna"])
def test_reviewed_codex_qa_model_catalogue_pair_is_locally_qualified(tmp_path, monkeypatch, model):
    from agentbench.models.codex_app_server import CodexAppServerClient

    def forbidden(self):
        raise AssertionError("pure capability check must not start any process")

    monkeypatch.setattr(CodexAppServerClient, "_start", forbidden)
    profile = luna_profile(tmp_path) if model == "gpt-6-luna" else codex_profile(tmp_path)
    expected = transport.CODEX_QA_CATALOGUE_SHA256_BY_MODEL[model]
    check = transport.preflight_profile(profile)
    assert check["supported"] and check["qualified_model"] == model
    assert check["catalogue_sha256"] == expected
    assert check["dynamic_tools"] == check["tool_handlers"] == []
    assert check["automatic_retry"] is False
    assert "mcp_servers={}" in check["startup_config"]
    assert "project_doc_max_bytes=0" in check["startup_config"]


@pytest.mark.parametrize("mutation", ["sol_catalogue", "unknown_model", "model_prefix", "edited_catalogue", "unsupported_effort"])
def test_luna_qa_unknown_pair_or_effort_cannot_dispatch(tmp_path, monkeypatch, mutation):
    from agentbench.models.codex_app_server import CodexAppServerClient

    profile = luna_profile(tmp_path)
    if mutation == "sol_catalogue":
        profile = replace(profile, codex=dict(profile.codex,
            catalog=str(ROOT / "configs/models/codex-catalogs/gpt-6.1-sol.json")))
    elif mutation == "unknown_model":
        profile = replace(profile, model="unknown")
    elif mutation == "model_prefix":
        profile = replace(profile, model="gpt-6-luna-unreviewed")
    elif mutation == "edited_catalogue":
        changed = tmp_path / "catalogue.json"
        changed.write_bytes(Path(profile.codex["catalog"]).read_bytes() + b" ")
        profile = replace(profile, codex=dict(profile.codex, catalog=str(changed)))
    elif mutation == "unsupported_effort":
        profile = replace(profile, reasoning_effort="ultra")

    starts = []
    def forbidden(self):
        starts.append(True)
        raise AssertionError("unqualified model/catalogue cannot start app-server")

    monkeypatch.setattr(CodexAppServerClient, "_start", forbidden)
    check = transport.preflight_profile(profile)
    assert not check["supported"]
    body = dict(codex_body(), model=profile.model, reasoning_effort=profile.reasoning_effort)
    result = transport.transmit(profile, body, wire(body), None,
                                accepted_models=[profile.model])
    assert result["error"] == check["error"] and not result["complete"]
    assert starts == []


@pytest.mark.parametrize("mutation", ["slug", "shell", "search", "tools", "tool_mode", "multi_agent", "model_messages", "reasoning"])
def test_luna_qa_shape_checks_remain_fail_closed_even_for_pinned_bytes(tmp_path, monkeypatch, mutation):
    import hashlib

    profile = luna_profile(tmp_path)
    value = json.loads(Path(profile.codex["catalog"]).read_bytes())
    entry = value["models"][0]
    if mutation == "slug": entry["slug"] = "gpt-6.1-sol"
    elif mutation == "shell": entry["shell_type"] = "local"
    elif mutation == "search": entry["supports_search_tool"] = True
    elif mutation == "tools": entry["experimental_supported_tools"] = ["shell"]
    elif mutation == "tool_mode": entry["tool_mode"] = "auto"
    elif mutation == "multi_agent": entry["multi_agent"] = True
    elif mutation == "model_messages": entry["model_messages"] = {"instructions": "untrusted"}
    elif mutation == "reasoning": entry["supported_reasoning_levels"] = [{"effort": "high"}]
    changed = tmp_path / "invalid-shape.json"
    changed.write_text(json.dumps(value))
    # Simulate an incorrectly registered candidate: shape isolation still wins.
    monkeypatch.setitem(transport.CODEX_QA_CATALOGUE_SHA256_BY_MODEL,
                        "gpt-6-luna", hashlib.sha256(changed.read_bytes()).hexdigest())
    profile = replace(profile, codex=dict(profile.codex, catalog=str(changed)))
    check = transport.preflight_profile(profile)
    assert not check["supported"] and check["error"] == "codex_qa_catalogue_tools_not_empty"


def test_luna_qa_uses_exact_model_xhigh_no_tools_single_first_turn(tmp_path, monkeypatch):
    from agentbench.models.codex_app_server import CodexAppServerClient

    profile = luna_profile(tmp_path)
    body = dict(codex_body(), model="gpt-6-luna")
    original = copy.deepcopy(body)
    peer = FakeRPC(model="gpt-6-luna")
    starts = []
    def start(self):
        starts.append(self)
        return peer
    monkeypatch.setattr(CodexAppServerClient, "_start", start)
    result = transport.transmit(profile, body, wire(body), None,
                                accepted_models=["gpt-6-luna"])
    assert result["complete"] and result["error"] is None
    assert len(starts) == 1 and peer.closed
    assert body == original
    methods = [name for name, _ in peer.calls]
    assert methods.count("thread/start") == methods.count("turn/start") == 1
    params = dict(peer.calls)
    assert params["thread/start"]["model"] == "gpt-6-luna"
    assert params["thread/start"]["sandbox"] == "read-only"
    assert params["thread/start"]["dynamicTools"] == []
    assert params["turn/start"]["effort"] == "xhigh"
    assert result["projection"]["registered_tool_handlers"] == []
    assert transport.verify_projection(profile, body, result["projection"], wire=wire(body))


def test_luna_qa_wrong_returned_model_is_not_accepted(tmp_path, monkeypatch):
    from agentbench.models.codex_app_server import CodexAppServerClient

    profile = luna_profile(tmp_path)
    body = dict(codex_body(), model="gpt-6-luna")
    peer = FakeRPC(model="gpt-6.1-sol")
    monkeypatch.setattr(CodexAppServerClient, "_start", lambda self: peer)
    result = transport.transmit(profile, body, wire(body), None,
                                accepted_models=["gpt-6-luna"])
    assert not result["complete"] and result["error"] == "codex_qa_model_identity_mismatch"
    assert not any(method == "turn/start" for method, _ in peer.calls)
    assert peer.closed
