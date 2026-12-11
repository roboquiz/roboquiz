import json
import io
import threading
import urllib.error
from types import SimpleNamespace
import pytest
from agentbench.gateway import (
    GatewayChatTransport,
    GatewayFailure,
    GatewayJSONJudge,
    GatewayVQA,
    gateway_policy,
)
from agentbench.storage import file_sha, write_new
from agentbench.structured_scoring import grade_structured_item


def test_http_rejection_records_safe_parser_diagnosis_without_echoing_error_body(
    tmp_path,
):
    secret = "do-not-persist-provider-prompt-or-key"
    body = json.dumps(
        {
            "error": {
                "message": 'tool_choice="required" requires --tool-call-parser to be set',
                "type": "BadRequestError",
                "param": "tool_choice",
                "private_request": secret,
            }
        }
    ).encode()

    class Rejected:
        def open(self, request, **kwargs):
            raise urllib.error.HTTPError(
                request.full_url, 400, "Bad Request", {}, io.BytesIO(body)
            )

    transport = GatewayChatTransport(
        {
            "provider": "local-openai",
            "model": "fixture/Qwen",
            "endpoint": "http://127.0.0.1:18435/v1/chat/completions",
            "account_lock": str(tmp_path / "account.lock"),
        },
        None,
        opener=Rejected(),
    )
    with pytest.raises(GatewayFailure) as caught:
        transport.complete({"model": "fixture/Qwen", "messages": []})
    assert caught.value.category == "http_400"
    diagnostic = caught.value.transport_error
    assert diagnostic["detail_secondary"] == "tool_parser_required"
    assert diagnostic["body_prefix_bytes"] == len(body)
    assert secret not in json.dumps(diagnostic)


def question(tmp_path):
    images = []
    for view in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
        image = tmp_path / f"{view}.png"
        image.write_bytes(b"public test image")
        images.append(dict(view=view, path=image.name, sha256=file_sha(image)))
    return dict(
        instance_id="t/1/count",
        task_name="t",
        layout_id=1,
        question_id="count",
        dimension="A",
        input_kind="images_only",
        question_en="How many blocks?",
        images=images,
        answer_protocol="agentbench.structured-vqa.v1",
        answer_schema={"type": "object", "properties": {"count": {"type": "integer"}}},
        response_contract={"output": "one JSON object"},
    )


class Response:
    status = 200

    def __init__(self, value):
        self.raw = json.dumps(value).encode()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def read(self, n):
        return self.raw


class Opener:
    def __init__(self, result):
        self.result = result
        self.requests = []

    def open(self, request, **kwargs):
        self.requests.append(request)
        return Response(self.result)


def config(tmp_path):
    return dict(
        endpoint="https://gateway.example/v1/chat/completions",
        model="gpt-5.6-sol",
        accepted_response_models=["gpt-5.6-sol", "pa/gpt-5.6-sol"],
        account_lock=str(tmp_path / "lock"),
        min_start_interval_seconds=0,
        reasoning_effort="high",
        max_completion_tokens=16384,
    )


def score_first_answer(q, answer):
    item = {
        key: q[key]
        for key in (
            "instance_id",
            "task_name",
            "layout_id",
            "question_id",
            "dimension",
        )
    }
    item.update(
        aggregation_group="quantity",
        scoring_type="scalar_exact",
        reference={"value": 4},
        eligibility={"status": "eligible", "reason": None},
    )
    return grade_structured_item(item, dict(answer, instance_id=q["instance_id"]))


def test_only_explicit_upstream_alias_is_accepted_and_saved(tmp_path):
    opener = Opener(
        dict(model="pa/gpt-5.6-sol", choices=[dict(message={"content": "4"})])
    )
    result, evidence = GatewayChatTransport(
        config(tmp_path), "private-key", opener=opener
    ).complete(dict(model="gpt-5.6-sol", messages=[]))
    assert result["model"] == "pa/gpt-5.6-sol"
    assert evidence["request_model"] == "gpt-5.6-sol"
    assert evidence["response_model"] == "pa/gpt-5.6-sol"
    assert "private-key" not in json.dumps(evidence)
    assert len(opener.requests) == 1


def test_unapproved_model_is_not_silently_renamed(tmp_path):
    opener = Opener(dict(model="other-model", choices=[dict(message={"content": "4"})]))
    with pytest.raises(GatewayFailure, match="model_identity_mismatch"):
        GatewayChatTransport(config(tmp_path), "private-key", opener=opener).complete(
            dict(model="gpt-5.6-sol", messages=[])
        )
    assert len(opener.requests) == 1


def test_credential_echo_is_not_returned_or_recorded(tmp_path):
    opener = Opener(
        dict(model="gpt-5.6-sol", choices=[dict(message={"content": "private-key"})])
    )
    with pytest.raises(GatewayFailure, match="credential_echo"):
        GatewayChatTransport(config(tmp_path), "private-key", opener=opener).complete(
            dict(model="gpt-5.6-sol", messages=[])
        )


@pytest.mark.parametrize("tool_choice", ["none", "required", "auto"])
def test_readonly_qa_keeps_illegal_multiple_calls_as_first_candidate_response(
    tmp_path, tool_choice
):
    from agentbench.process_campaign import _response

    candidate = dict(
        model="gpt-5.6-sol",
        choices=[
            dict(
                finish_reason="tool_calls",
                message=dict(
                    role="assistant",
                    content=None,
                    tool_calls=[
                        dict(
                            id=identifier,
                            type="function",
                            function=dict(name="robodojo_act", arguments="{}"),
                        )
                        for identifier in ("first", "second")
                    ],
                ),
            )
        ],
        usage=dict(prompt_tokens=101, completion_tokens=27, total_tokens=128),
    )
    cfg = dict(config(tmp_path), parallel_tool_calls=False)
    opener = Opener(candidate)
    transport = GatewayChatTransport(cfg, "private-key", opener=opener)
    payload = dict(
        model=cfg["model"],
        messages=[],
        tools=[dict(type="function", function=dict(name="robodojo_act"))],
        tool_choice=tool_choice,
    )
    if tool_choice == "none":
        result, evidence = transport.complete(payload)
        assert result == candidate
        first = _response(
            result, evidence, cfg, evidence["payload_sha256"], "private-key"
        )
        assert first["status"] == "normal"
        assert first["protocol_violation"] == "unexpected_tool_call"
        assert first["usage"]["completion_tokens"] == 27
        assert first["answer_text"] == ""
    else:
        with pytest.raises(GatewayFailure, match="serial_tool_contract_violation"):
            transport.complete(payload)
    assert len(opener.requests) == 1


def test_vqa_first_answer_excludes_private_reasoning_and_keeps_actual_model(tmp_path):
    provider = GatewayVQA(config(tmp_path), "private-key")
    provider.transport.opener = Opener(
        dict(
            model="pa/gpt-5.6-sol",
            choices=[
                dict(
                    message={"content": "4", "reasoning_content": "private reasoning"},
                    finish_reason="stop",
                )
            ],
            usage={"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
        )
    )
    answer = provider.answer(question(tmp_path), tmp_path)
    assert answer["answer_text"] == "4"
    assert answer["response_model"] == "pa/gpt-5.6-sol"
    assert "private reasoning" not in json.dumps(answer)


def test_judge_preserves_safe_gateway_failure_category(tmp_path):
    judge = GatewayJSONJudge(config(tmp_path), "private-key")

    def fail(_payload):
        raise GatewayFailure("http_503")

    judge.transport.complete = fail
    with pytest.raises(judge.module.JudgeFailure, match="gateway_judge_http_503"):
        judge.complete_json(dict(stage="plan_alignment"))


def test_serial_tool_flag_is_sent_without_editing_function_arguments(tmp_path):
    call = dict(
        id="call-1",
        type="function",
        function=dict(name="read_file", arguments='{"path":"x"}'),
    )
    opener = Opener(
        dict(model="pa/gpt-5.6-sol", choices=[dict(message={"tool_calls": [call]})])
    )
    cfg = dict(config(tmp_path), parallel_tool_calls=False)
    result, evidence = GatewayChatTransport(cfg, "private-key", opener=opener).complete(
        dict(model=cfg["model"], messages=[], tools=[{"type": "function"}])
    )
    assert json.loads(opener.requests[0].data)["parallel_tool_calls"] is False
    assert result["choices"][0]["message"]["tool_calls"] == [call]
    assert evidence["serial_tool_calls_requested"] is True


def test_parallel_reply_is_rejected_under_declared_serial_protocol(tmp_path):
    opener = Opener(
        dict(model="pa/gpt-5.6-sol", choices=[dict(message={"tool_calls": [{}, {}]})])
    )
    cfg = dict(config(tmp_path), parallel_tool_calls=False)
    with pytest.raises(GatewayFailure, match="serial_tool_contract_violation"):
        GatewayChatTransport(cfg, "private-key", opener=opener).complete(
            dict(model=cfg["model"], messages=[], tools=[{"type": "function"}])
        )


def test_local_loopback_can_omit_auth_and_preserves_first_answer(tmp_path):
    cfg = dict(
        config(tmp_path),
        provider="local-openai",
        endpoint="http://127.0.0.1:18435/v1/chat/completions",
    )
    provider = GatewayVQA(cfg, None)
    opener = Opener(
        dict(
            model=cfg["model"],
            choices=[dict(message={"content": '{"count":4}'}, finish_reason="stop")],
        )
    )
    provider.transport.opener = opener
    answer = provider.answer(question(tmp_path), tmp_path)
    assert answer["status"] == "normal"
    assert answer["answer_text"] == '{"count":4}'
    assert opener.requests[0].get_header("Authorization") is None
    text = json.loads(opener.requests[0].data)["messages"][1]["content"][0]["text"]
    assert "answer_schema" in text and "response_contract" in text
    assert answer["transport"]["provider"] == "local-openai"


@pytest.mark.parametrize(
    "endpoint",
    [
        "http://192.168.0.10/v1/chat/completions",
        "http://example.com/v1/chat/completions",
        "https://localhost/v1/chat/completions",
        "http://127.0.0.1.evil.test/v1/chat/completions",
    ],
)
def test_local_provider_never_relaxes_remote_tls_or_identity(endpoint, tmp_path):
    cfg = dict(config(tmp_path), provider="local-openai", endpoint=endpoint)
    with pytest.raises(ValueError, match="loopback"):
        GatewayChatTransport(cfg, None)


def test_external_provider_still_requires_https_and_auth(tmp_path):
    with pytest.raises(ValueError, match="absent"):
        GatewayChatTransport(config(tmp_path), None)
    cfg = dict(config(tmp_path), endpoint="http://127.0.0.1/v1/chat/completions")
    with pytest.raises(ValueError, match="HTTPS"):
        GatewayChatTransport(cfg, "private-key")


@pytest.mark.parametrize(
    "content,finish",
    [
        (None, "length"),
        (None, "stop"),
        ("not JSON", "stop"),
        ("", "stop"),
        ("<think>unfinished private reasoning", "length"),
    ],
)
def test_empty_truncated_or_format_invalid_model_output_is_not_infrastructure_missing(
    content, finish, tmp_path
):
    provider = GatewayVQA(config(tmp_path), "private-key")
    provider.transport.opener = Opener(
        dict(
            model="gpt-5.6-sol",
            choices=[
                dict(
                    message={
                        "content": content,
                        "reasoning_content": "private reasoning",
                    },
                    finish_reason=finish,
                )
            ],
        )
    )
    row = provider.answer(question(tmp_path), tmp_path)
    assert row["status"] == "normal"
    assert row["answer_text"] == ("not JSON" if content == "not JSON" else "")
    assert "private reasoning" not in json.dumps(row)


@pytest.mark.parametrize(
    "content,finish,violation,score",
    [
        ('<think>withheld reasoning</think>{"count":4}', "stop", None, 1.0),
        ('<THINK>withheld reasoning</THINK>{"count":4}', "length", None, 1.0),
        ("<think>withheld reasoning", "stop", "unclosed_reasoning", 0.0),
        ("<think>withheld reasoning", "length", "unclosed_reasoning", 0.0),
        ("<think withheld reasoning", "stop", "unclosed_reasoning", 0.0),
        ('{"count":4}</think>withheld reasoning', "stop", "unclosed_reasoning", 0.0),
        (
            '<tool_call>{"name":"read_file","arguments":"withheld"}</tool_call>',
            "stop",
            "unexpected_text_tool_call",
            0.0,
        ),
        (
            '{"tool_calls":[{"function":{"name":"read_file"}}]}',
            "stop",
            "unexpected_text_tool_call",
            0.0,
        ),
        ("not JSON", "stop", None, 0.0),
    ],
)
def test_http200_candidate_formats_use_common_deterministic_zero_or_one(
    content, finish, violation, score, tmp_path
):
    q = question(tmp_path)
    provider = GatewayVQA(config(tmp_path), "private-key")
    opener = Opener(
        dict(
            model="pa/gpt-5.6-sol",
            choices=[dict(message={"content": content}, finish_reason=finish)],
            usage={"prompt_tokens": 5, "completion_tokens": 8, "total_tokens": 13},
        )
    )
    provider.transport.opener = opener
    row = provider.answer(q, tmp_path)
    assert row["status"] == "normal"
    assert row.get("protocol_violation") == violation
    assert row["response_model"] == "pa/gpt-5.6-sol"
    assert row["finish_reason"] == finish
    assert row["usage"]["total_tokens"] == 13
    assert row["transport"]["http_status"] == 200
    assert len(opener.requests) == 1
    assert "withheld" not in json.dumps(row)
    if violation:
        assert row["answer_text"] == ""
    graded = score_first_answer(q, row)
    assert graded["score"] == score
    assert graded["status"] == "scored"


@pytest.mark.parametrize("field", ["tool_calls", "function_call"])
def test_http200_vqa_unrequested_tool_call_is_scored_zero_without_saving_content(
    field, tmp_path
):
    q = question(tmp_path)
    provider = GatewayVQA(config(tmp_path), "private-key")
    call = {"name": "read_file", "arguments": "withheld tool input"}
    opener = Opener(
        dict(
            model="gpt-5.6-sol",
            choices=[
                dict(
                    message={
                        "content": '{"count":4}',
                        field: [call] if field == "tool_calls" else call,
                    },
                    finish_reason="tool_calls",
                )
            ],
            usage={"total_tokens": 9},
        )
    )
    provider.transport.opener = opener
    row = provider.answer(q, tmp_path)
    assert row["status"] == "normal"
    assert row["protocol_violation"] == "unexpected_tool_call"
    assert row["usage"] == {"total_tokens": 9}
    assert row["answer_text"] == ""
    assert "withheld" not in json.dumps(row)
    assert len(opener.requests) == 1
    assert score_first_answer(q, row)["score"] == 0.0


@pytest.mark.parametrize(
    "message,model,reason",
    [
        ({"content": "private-key"}, "gpt-5.6-sol", "credential_echo"),
        ({"content": '{"count":4}'}, "different-model", "model_identity_mismatch"),
        (None, "gpt-5.6-sol", "malformed_response"),
        ({"content": {"count": 4}}, "gpt-5.6-sol", "nontext_answer"),
        (
            {"content": "sk-generatedSensitiveToken1234"},
            "gpt-5.6-sol",
            "sensitive_answer",
        ),
    ],
)
def test_http200_actual_schema_identity_and_secret_failures_remain_null(
    message, model, reason, tmp_path
):
    q = question(tmp_path)
    provider = GatewayVQA(config(tmp_path), "private-key")
    opener = Opener(
        dict(model=model, choices=[dict(message=message, finish_reason="stop")])
    )
    provider.transport.opener = opener
    row = provider.answer(q, tmp_path)
    assert row["status"] == "infrastructure_missing"
    assert row["reason"] == reason
    assert "answer_text" not in row
    assert "SensitiveToken" not in json.dumps(row)
    assert "private-key" not in json.dumps(row)
    assert len(opener.requests) == 1
    assert score_first_answer(q, row)["score"] is None


@pytest.mark.parametrize("http_code", [401, 503])
def test_real_http_failure_path_preserves_null_and_does_not_retry(http_code, tmp_path):
    import urllib.error

    class FailedOpener(Opener):
        def open(self, request, **kwargs):
            self.requests.append(request)
            raise urllib.error.HTTPError(
                request.full_url, http_code, "withheld provider error", {}, None
            )

    q = question(tmp_path)
    provider = GatewayVQA(config(tmp_path), "private-key")
    opener = FailedOpener(None)
    provider.transport.opener = opener
    row = provider.answer(q, tmp_path)
    assert row["status"] == "infrastructure_missing"
    assert row["reason"] == f"http_{http_code}"
    assert "withheld" not in json.dumps(row)
    assert len(opener.requests) == 1
    assert score_first_answer(q, row)["score"] is None


@pytest.mark.parametrize(
    "failure", ["http_401", "transport_failure", "model_identity_mismatch"]
)
def test_actual_infrastructure_failures_remain_null_candidates(failure, tmp_path):
    provider = GatewayVQA(config(tmp_path), "private-key")

    def fail(payload):
        raise GatewayFailure(failure)

    provider.transport.complete = fail
    row = provider.answer(question(tmp_path), tmp_path)
    assert row["status"] == "infrastructure_missing"
    assert row["reason"] == failure
    assert "answer_text" not in row


def test_generation_settings_reach_wire_and_match_actual_audit(tmp_path):
    cfg = dict(config(tmp_path))
    cfg.pop("max_completion_tokens")
    cfg.update(
        provider="local-openai",
        endpoint="http://[::1]:18435/v1/chat/completions",
        max_tokens=128,
        temperature=0.2,
        extra_body={"top_k": 20, "chat_template_kwargs": {"enable_thinking": False}},
    )
    opener = Opener(dict(model="gpt-5.6-sol", choices=[dict(message={"content": "4"})]))
    transport = GatewayChatTransport(cfg, None, opener=opener)
    _, evidence = transport.complete(
        dict(
            model=cfg["model"], messages=[], temperature=1, max_completion_tokens=16384
        )
    )
    wire = json.loads(opener.requests[0].data)
    assert wire["max_tokens"] == 128 and "max_completion_tokens" not in wire
    assert wire["temperature"] == 0.2 and wire["top_k"] == 20
    assert wire["chat_template_kwargs"] == {"enable_thinking": False}
    assert evidence["actual_generation_parameters"] == {
        key: wire[key]
        for key in (
            "reasoning_effort",
            "temperature",
            "top_k",
            "max_tokens",
            "chat_template_kwargs",
        )
    }


@pytest.mark.parametrize(
    "extra",
    [
        {"messages": []},
        {"model": "other"},
        {"tools": []},
        {"chat_template_kwargs": {"private_truth": "gold"}},
        {"temperature": float("nan")},
    ],
)
def test_generation_override_cannot_change_identity_inputs_or_tools(extra, tmp_path):
    cfg = dict(config(tmp_path), extra_body=extra)
    with pytest.raises(ValueError):
        GatewayChatTransport(cfg, "private-key")


@pytest.mark.parametrize("serial_location", ["top_level", "generation", "extra_body"])
def test_policy_overrides_actual_payload_preserves_full_tools_and_restores_globals(
    serial_location, tmp_path, monkeypatch
):
    from agentbench import gateway

    module = SimpleNamespace(
        MODEL="old",
        EFFORT="old",
        PROVIDER="old",
        REVISION="old",
        adapted_text=lambda text: text,
        rejected_input=lambda *args: {},
    )

    class Policy:
        def __init__(self, output, transport, **kwargs):
            self.transport = transport
            self.audit = output / "audit"
            self.audit.mkdir(parents=True)
            self.agent = self.audit / "agent"
            (self.agent / "context").mkdir(parents=True)
            self.prompt = "MiniMax M3.1 Flash Preview"
            self.messages = [{"role": "system", "content": self.prompt}]
            self.specs = [
                {"type": "function", "function": {"name": name}}
                for name in ("robodojo_start", "robodojo_act", "read_file", "calculate")
            ]
            self.context_payload_metadata = dict(
                model=module.MODEL,
                reasoning_effort="high",
                temperature=1,
                max_completion_tokens=16384,
                stream=False,
                tool_choice="auto",
            )
            write_new(
                self.audit / "worker.json",
                dict(temperature=1, max_completion_tokens=16384, pilot_only=True),
            )

        def _payload(self, rollout=None):
            return dict(self.context_payload_metadata, messages=[], tools=self.specs)

    module.MiniMaxPolicy = Policy
    others = [
        SimpleNamespace(MODEL="old", EFFORT="old", PROVIDER="old") for _ in range(3)
    ]
    loaded = dict(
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
    monkeypatch.setattr(gateway, "load", loaded.__getitem__)
    cfg = dict(config(tmp_path))
    cfg.pop("max_completion_tokens")
    cfg.pop("reasoning_effort")
    cfg.update(
        provider="local-openai",
        endpoint="http://localhost:18435/v1/chat/completions",
        max_tokens=96,
        temperature=0.3,
        tool_choice="required",
        pilot_only=False,
        model_revision="frozen-test-revision",
    )
    if serial_location == "top_level":
        cfg["parallel_tool_calls"] = False
    else:
        cfg[serial_location] = {"parallel_tool_calls": False}
    callback = lambda: None
    with gateway_policy(tmp_path / "control", cfg, None, heartbeat=callback) as policy:
        assert policy.transport.heartbeat is callback
        payload = policy._payload()
        assert payload["max_tokens"] == 96 and "max_completion_tokens" not in payload
        assert payload["temperature"] == 0.3 and payload["tool_choice"] == "required"
        assert "reasoning_effort" not in payload
        assert len(payload["tools"]) == 4
        assert payload["parallel_tool_calls"] is False
        assert "one tool call per response, except a pack" in policy.prompt
        assert "two or three view_image calls" in policy.prompt
        assert "Never combine robot" in policy.prompt
        assert policy.messages[0]["content"] == policy.prompt
        worker = json.loads((policy.audit / "worker.json").read_text())
        assert worker["pilot_only"] is False and worker["max_tokens"] == 96
        assert worker["parallel_tool_calls"] is False
        assert "max_completion_tokens" not in worker
        assert worker["candidate_config_sha256"] == gateway.fingerprint(cfg)
        assert worker["candidate_identity_receipt"] == {
            "schema": "agentbench.candidate-identity.v1",
            "model": cfg["model"],
            "provider": "local-openai",
            "endpoint": cfg["endpoint"],
            "accepted_response_models": cfg.get(
                "accepted_response_models", [cfg["model"]]
            ),
            "version": {"model_revision": "frozen-test-revision"},
        }
    assert module.MODEL == module.REVISION == "old"
    assert all(item.MODEL == "old" for item in others)


def test_transport_keepalive_wraps_one_request_without_parallel_simulator_rpc(
    tmp_path, monkeypatch
):
    from agentbench import gateway
    from agentbench.calls import completion_with_heartbeat

    current = threading.get_ident()
    release = threading.Event()
    network_threads, heartbeat_threads = [], []

    class SlowOpener(Opener):
        def open(self, request, **kwargs):
            network_threads.append(threading.get_ident())
            assert release.wait(2)
            return super().open(request, **kwargs)

    monkeypatch.setattr(
        gateway,
        "completion_with_heartbeat",
        lambda fn, heartbeat: completion_with_heartbeat(
            fn, heartbeat, interval_seconds=0.005
        ),
    )
    opener = SlowOpener(
        dict(model="gpt-5.6-sol", choices=[dict(message={"content": "first"})])
    )
    transport = GatewayChatTransport(config(tmp_path), "private-key", opener=opener)

    def heartbeat():
        heartbeat_threads.append(threading.get_ident())
        release.set()

    transport.heartbeat = heartbeat
    result, evidence = transport.complete(dict(model="gpt-5.6-sol", messages=[]))
    assert len(opener.requests) == 1 and evidence["transport_attempts"] == 1
    assert result["choices"][0]["message"]["content"] == "first"
    assert network_threads[0] != current and heartbeat_threads == [current]


def test_transport_metadata_failure_drains_first_request_without_retry(
    tmp_path, monkeypatch
):
    from agentbench import gateway
    from agentbench.calls import completion_with_heartbeat

    release, finished = threading.Event(), threading.Event()
    monkeypatch.setattr(
        gateway,
        "completion_with_heartbeat",
        lambda fn, heartbeat: completion_with_heartbeat(
            fn, heartbeat, interval_seconds=0.005
        ),
    )
    transport = GatewayChatTransport(config(tmp_path), "private-key")
    calls = []

    def request(payload):
        calls.append(payload)
        assert release.wait(2)
        finished.set()
        return {}, {}

    def heartbeat():
        release.set()
        raise RuntimeError("metadata-unavailable")

    transport._complete_once = request
    transport.heartbeat = heartbeat
    with pytest.raises(RuntimeError, match="metadata-unavailable"):
        transport.complete(dict(model="gpt-5.6-sol", messages=[]))
    assert len(calls) == 1 and finished.is_set()
