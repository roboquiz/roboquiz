import json

import pytest

from agentbench.config import ModelProfile
from agentbench.models import ChatClient, ModelUnavailable, ScriptedClient, make_client
from agentbench.models.sse import SSECollector, StreamError
from fake_openai_server import FakeOpenAI, sse_text_chunks

KEY = "sk-test-secret-123456"


def profile(server, **change):
    values = dict(
        name="m",
        model="vendor/m",
        base_url=server.base_url,
        key_env="M_KEY",
        transport="json",
        max_output_tokens=4096,
        retries=3,
        timeout_seconds=10,
    )
    values.update(change)
    return ModelProfile(**values)


def client(server, sleeps=None, **change):
    sleeps = [] if sleeps is None else sleeps
    return ChatClient(profile(server, **change), KEY, sleep=sleeps.append)


MESSAGES = [dict(role="user", content="hi")]


def test_json_completion_and_minimal_payload():
    with FakeOpenAI() as server:
        server.add_reply("hello", model="m")
        result = client(server).complete(MESSAGES)
        request = server.requests[0]
    assert result.message == dict(role="assistant", content="hello")
    assert result.finish_reason == "stop" and not result.truncated
    assert result.usage == dict(prompt_tokens=3, completion_tokens=2, total_tokens=5)
    assert request["path"] == "/v1/chat/completions"
    assert request["headers"]["Authorization"] == f"Bearer {KEY}"
    assert request["body"] == dict(
        model="vendor/m", messages=MESSAGES, max_tokens=4096, stream=False
    )
    assert result.warnings == []


def test_optional_generation_fields_and_tools():
    with FakeOpenAI() as server:
        server.add_reply("x")
        client(
            server,
            temperature=1.0,
            reasoning_effort="high",
            output_token_field="max_completion_tokens",
        ).complete(MESSAGES, tools=[dict(type="function")], tool_choice="required")
        body = server.requests[0]["body"]
    assert body["temperature"] == 1.0 and body["reasoning_effort"] == "high"
    assert body["max_completion_tokens"] == 4096 and "max_tokens" not in body
    assert body["tool_choice"] == "required" and body["parallel_tool_calls"] is False


def test_sse_tolerates_created_and_model_changes():
    with FakeOpenAI() as server:
        chunks = sse_text_chunks(
            "answer text", created=(100, 101, 103), reasoning="think"
        )
        chunks[1]["model"] = "m-alias"
        server.add_sse(chunks)
        result = client(server, transport="sse").complete(MESSAGES)
        body = server.requests[0]["body"]
    assert body["stream"] is True and body["stream_options"] == dict(include_usage=True)
    assert result.message["content"] == "answer text"
    assert result.message["reasoning_content"] == "think"
    assert result.usage["reasoning_tokens"] == 2 and result.usage["total_tokens"] == 11
    assert result.stream_metadata["created"] == [100, 101, 103]
    assert result.stream_metadata["models"] == ["m", "m-alias", "m"]


def test_sse_tool_call_reassembly():
    chunks = [
        dict(
            model="m",
            choices=[
                dict(
                    index=0,
                    delta=dict(
                        tool_calls=[
                            dict(
                                index=0,
                                id="call_a",
                                type="function",
                                function=dict(name="robodojo_act", arguments='{"a":'),
                            )
                        ]
                    ),
                )
            ],
        ),
        dict(
            model="m",
            choices=[
                dict(
                    index=0,
                    delta=dict(
                        tool_calls=[dict(index=0, function=dict(arguments=" 1}"))]
                    ),
                )
            ],
        ),
        dict(model="m", choices=[dict(index=0, delta={}, finish_reason="tool_calls")]),
    ]
    with FakeOpenAI() as server:
        server.add_sse(chunks, done=False)
        result = client(server, transport="sse").complete(MESSAGES, tools=[{}])
    assert result.tool_calls == [
        dict(
            id="call_a",
            type="function",
            function=dict(name="robodojo_act", arguments='{"a": 1}'),
        )
    ]
    assert json.loads(result.tool_calls[0]["function"]["arguments"]) == {"a": 1}


def test_retry_then_success_uses_backoff():
    sleeps = []
    with FakeOpenAI() as server:
        server.add_status(502, "bad gateway")
        server.add_status(429, "slow down")
        server.add_reply("ok")
        result = client(server, sleeps).complete(MESSAGES)
    assert result.message["content"] == "ok"
    assert sleeps == [10.0, 30.0]
    assert [a["category"] for a in result.attempts] == ["http_502", "http_429", "ok"]


def test_retries_exhausted_raise_model_unavailable():
    sleeps = []
    with FakeOpenAI() as server:
        for _ in range(3):
            server.add_status(504)
        with pytest.raises(ModelUnavailable) as error:
            client(server, sleeps, retries=2).complete(MESSAGES)
    assert error.value.category == "http_504"
    assert len(error.value.attempts) == 3 and len(sleeps) == 2


def test_client_error_not_retried_and_key_redacted():
    sleeps = []
    with FakeOpenAI() as server:
        server.add_status(401, f"invalid key {KEY}")
        with pytest.raises(ModelUnavailable) as error:
            client(server, sleeps).complete(MESSAGES)
    assert error.value.category == "http_401" and sleeps == []
    assert KEY not in str(error.value) and "***" in error.value.detail


def test_interrupted_stream_is_retried():
    with FakeOpenAI() as server:
        server.add_sse(sse_text_chunks("partial")[:2], done=False)
        server.add_sse(sse_text_chunks("complete"))
        result = client(server, transport="sse").complete(MESSAGES)
    assert result.message["content"] == "complete"
    assert result.attempts[0]["category"] == "stream_interrupted"


def test_truncated_reply_returned_to_caller():
    with FakeOpenAI() as server:
        server.add_reply("cut", finish="length")
        result = client(server).complete(MESSAGES)
    assert result.truncated


def test_malformed_body_retried():
    with FakeOpenAI() as server:
        server.add_json(dict(model="m", choices=[]))
        server.add_reply("fine")
        result = client(server).complete(MESSAGES)
    assert result.attempts[0]["category"] == "malformed_response"


def test_response_model_mismatch_only_warns():
    with FakeOpenAI() as server:
        server.add_reply("x", model="other")
        result = client(server).complete(MESSAGES)
    assert result.warnings == ["response_model_differs:other"]


def test_sse_collector_completion_rules():
    collector = SSECollector()
    collector.feed(
        b'data: {"model":"m","choices":[{"index":0,"delta":{"content":"a"}}]}\n\n'
    )
    collector.feed(b"data: [DONE]\n\n")
    collector.close()
    assert collector.result()["choices"][0]["message"]["content"] == "a"
    broken = SSECollector()
    broken.feed(
        b'data: {"model":"m","choices":[{"index":0,"delta":{"content":"a"}}]}\n\n'
    )
    broken.close()
    with pytest.raises(StreamError, match="stream_interrupted"):
        broken.result()
    with pytest.raises(StreamError, match="stream_invalid_json"):
        SSECollector().feed(b"data: {nope\n\n")
    with pytest.raises(StreamError, match="stream_provider_error"):
        SSECollector().feed(b'data: {"error":{"message":"overloaded"}}\n\n')


def scripted(script):
    return ModelProfile(
        name="s", model="scripted", provider="scripted", script=tuple(script)
    )


def test_scripted_client_vqa_steps_and_next_call():
    script = [
        dict(vqa=True, content='{"count": 3}'),
        dict(
            tool_calls=[
                dict(function=dict(name="robodojo_start", arguments="$NEXT_CALL"))
            ]
        ),
        dict(tool_calls=[dict(function=dict(name="robodojo_act", arguments={"x": 1}))]),
    ]
    model = make_client(scripted(script), None)
    assert isinstance(model, ScriptedClient)
    assert model.complete(MESSAGES).message["content"] == '{"count": 3}'
    assert model.complete(MESSAGES).message["content"] == '{"count": 3}'
    first = model.complete(
        [
            dict(
                role="user",
                content='Go. First call: {"tool": "robodojo_start", "task": "stack_bowls"}',
            )
        ],
        tools=[{}],
    )
    assert json.loads(first.tool_calls[0]["function"]["arguments"]) == {
        "task": "stack_bowls"
    }
    assert first.finish_reason == "tool_calls"
    assert first.tool_calls[0]["id"].startswith("call_")
    second = model.complete(MESSAGES, tools=[{}])
    assert json.loads(second.tool_calls[0]["function"]["arguments"]) == {"x": 1}
    with pytest.raises(ModelUnavailable, match="script_exhausted"):
        model.complete(MESSAGES, tools=[{}])


def test_scripted_next_call_from_tool_result():
    script = [
        dict(
            tool_calls=[
                dict(function=dict(name="robodojo_act", arguments="$NEXT_CALL"))
            ]
        )
    ]
    model = ScriptedClient(scripted(script))
    packet = dict(
        success=True, result=dict(next_call=dict(tool="robodojo_act", request_id="r7"))
    )
    result = model.complete(
        [
            dict(role="user", content="First call: {}"),
            dict(role="tool", content=json.dumps(packet)),
        ],
        tools=[{}],
    )
    assert json.loads(result.tool_calls[0]["function"]["arguments"]) == {
        "request_id": "r7"
    }


def test_images_are_sent_as_jpeg_at_profile_quality():
    import base64
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), (0, 200, 0)).save(buffer, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
    messages = [
        dict(role="user", content=[dict(type="image_url", image_url=dict(url=url))])
    ]
    with FakeOpenAI() as server:
        server.add_reply("green")
        result = client(server).complete(messages)
        sent = server.requests[0]["body"]["messages"][0]["content"][0]["image_url"][
            "url"
        ]
    assert sent.startswith("data:image/jpeg;base64,")
    assert result.image_audit == dict(
        image_count=1,
        transmitted_encoded_bytes=result.image_audit["transmitted_encoded_bytes"],
        quality=90,
    )
    assert messages[0]["content"][0]["image_url"]["url"] == url


class Recorder:
    def __init__(self):
        self.events = []

    def dispatched(self):
        self.events.append(("dispatched",))

    def responded(self, raw, status, model, response_format):
        self.events.append(("responded", raw, status, model, response_format))

    def failed(self, category, status, raw):
        self.events.append(("failed", category, status))


def test_observer_sees_exact_wire_and_raw_response():
    recorder = Recorder()
    with FakeOpenAI() as server:
        server.add_status(502)
        server.add_sse(sse_text_chunks("done"))
        model = client(server, transport="sse")
        prepared = model.prepare(MESSAGES)
        result = model.send(prepared, recorder)
        sent = server.requests[-1]["body"]
    assert json.loads(prepared.wire) == sent == prepared.body
    assert (
        result.request_sha256 == __import__("hashlib").sha256(prepared.wire).hexdigest()
    )
    kinds = [event[0] for event in recorder.events]
    assert kinds == ["dispatched", "responded"]
    _, raw, status, response_model, response_format = recorder.events[1]
    assert raw.startswith(b"data: ") and b"[DONE]" in raw
    assert status == 200 and response_model == "m"
    assert response_format == "openai-chat-sse.v3"


def test_observer_sees_final_failure():
    recorder = Recorder()
    with FakeOpenAI() as server:
        server.add_status(401)
        with pytest.raises(ModelUnavailable):
            client(server).complete(MESSAGES, observer=recorder)
    assert recorder.events == [("dispatched",), ("failed", "http_401", 401)]


def test_scripted_act_placeholder_uses_latest_observation():
    hold = dict(reason="hold", arm="left", mode="hold", steps=2)
    script = [
        dict(
            tool_calls=[
                dict(function=dict(name="robodojo_act", arguments={"$act": hold}))
            ]
        )
    ]
    model = ScriptedClient(scripted(script))
    packet = dict(
        success=True, result=dict(request_id="rq9", observation_path="/obs/001.json")
    )
    result = model.complete([dict(role="tool", content=json.dumps(packet))], tools=[{}])
    arguments = json.loads(result.tool_calls[0]["function"]["arguments"])
    assert arguments == dict(
        observation_path="/obs/001.json", response=dict(hold, request_id="rq9")
    )


def test_extra_body_fields_are_sent():
    with FakeOpenAI() as server:
        server.add_reply("12")
        client(
            server,
            extra_body={"thinking": {"type": "disabled"}, "reasoning_split": True},
        ).complete(MESSAGES)
        body = server.requests[0]["body"]
    assert body["thinking"] == {"type": "disabled"} and body["reasoning_split"] is True
    assert body["stream"] is False and body["max_tokens"] == 4096


def _ali_deepseek_wire_client(**change):
    values = dict(
        name="ali-deepseek-v41-flash-high",
        model="ali/deepseek-v4.1-flash-1017",
        assistant_content_null_as_empty=True,
        base_url="http://127.0.0.1:1/v1",
        key_env="ALI_TEST_KEY",
        max_output_tokens=65536,
        reasoning_effort="high",
        transport="sse",
        extra_body={"thinking": {"type": "enabled"}},
    )
    values.update(change)
    if values["model"] != "ali/deepseek-v4.1-flash-1017":
        values["assistant_content_null_as_empty"] = False
    return ChatClient(ModelProfile(**values), None)


def test_ali_deepseek_reasoning_only_null_assistant_wire():
    import copy

    # A length response may exhaust all 65,536 tokens in private reasoning.
    # No textual answer or tool action exists, but its history must remain.
    messages = [
        {"role": "user", "content": "Continue the task."},
        {"role": "assistant", "content": None,
         "reasoning_content": "synthetic private reasoning"},
        {"role": "user", "content": "Continue with the next tool call."},
    ]
    before = copy.deepcopy(messages)
    model = _ali_deepseek_wire_client()
    prepared = model.prepare(messages)
    actual = json.loads(prepared.wire)
    expected = {
        "model": "ali/deepseek-v4.1-flash-1017",
        "messages": copy.deepcopy(before),
        "max_tokens": 65536,
        "reasoning_effort": "high",
        "thinking": {"type": "enabled"},
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    expected["messages"][1]["content"] = ""
    assert actual == expected
    assert prepared.body == expected
    assert messages == before
    assert prepared.body["messages"][1] is not messages[1]
    assert actual["messages"][1]["reasoning_content"] == before[1]["reasoning_content"]


def test_ali_deepseek_null_assistant_with_tool_calls_is_unchanged():
    import copy

    messages = [{"role": "assistant", "content": None,
                 "reasoning_content": "synthetic reasoning",
                 "tool_calls": [{"id": "call_1", "type": "function",
                    "function": {"name": "synthetic_tool", "arguments": "{}"}}]}]
    before = copy.deepcopy(messages)
    actual = json.loads(_ali_deepseek_wire_client().prepare(messages).wire)
    assert actual["messages"] == before
    assert messages == before


@pytest.mark.parametrize("content", ["", "A final answer", [{"type": "text", "text": "Answer"}]])
def test_ali_deepseek_non_null_assistant_content_is_unchanged(content):
    import copy

    messages = [{"role": "assistant", "content": content,
                 "reasoning_content": "synthetic reasoning"}]
    before = copy.deepcopy(messages)
    actual = json.loads(_ali_deepseek_wire_client().prepare(messages).wire)
    assert actual["messages"] == before
    assert messages == before


@pytest.mark.parametrize("model", ["deepseek-v4.1-flash-1017", "relay2/glm-5.3-flash", "gpt-6.1-sol"])
def test_other_model_reasoning_only_null_assistant_wire_is_unchanged(model):
    messages = [{"role": "assistant", "content": None,
                 "reasoning_content": "synthetic reasoning"}]
    actual = json.loads(_ali_deepseek_wire_client(model=model).prepare(messages).wire)
    assert actual["messages"] == messages
    assert actual["messages"][0]["content"] is None


def test_ali_deepseek_wire_normalization_preserves_tools_and_non_assistant_messages():
    import copy

    messages = [{"role": "user", "content": None},
                {"role": "assistant", "content": None, "tool_calls": [],
                 "reasoning_content": "synthetic reasoning"}]
    tools = [{"type": "function", "function": {"name": "synthetic_tool",
             "parameters": {"type": "object", "properties": {}}}}]
    before, tool_before = copy.deepcopy(messages), copy.deepcopy(tools)
    actual = json.loads(_ali_deepseek_wire_client().prepare(
        messages, tools=tools, tool_choice="auto").wire)
    assert actual["messages"][0] == before[0]
    assert actual["messages"][1] == dict(before[1], content="")
    assert actual["tools"] == tool_before
    assert actual["tool_choice"] == "auto"
    assert actual["parallel_tool_calls"] is False
    assert messages == before and tools == tool_before


QUOTA_BODY = json.dumps(dict(type="error", error=dict(type="rate_limit_error", http_code="429",
                        message="已达到 Token Plan 用量上限：请升级 Token Plan 套餐或购买积分补充用量。 (2056)")),
                        ensure_ascii=False)


def test_plan_usage_limit_waits_and_rechecks_without_spending_retries():
    """rsi/backend 2026-11-10: a MiniMax Token Plan limit (429, code 2056) waits 10 min per re-check."""
    sleeps = []
    with FakeOpenAI() as server:
        for _ in range(5):  # more quota answers than retries: none may count as a failed attempt
            server.add_status(429, QUOTA_BODY)
        server.add_reply("back")
        c = client(server, sleeps)
        result = c.complete(MESSAGES)
    assert result.message["content"] == "back"
    assert sleeps == [600] * 5 and c.quota_wait_seconds == 3000 and len(c.quota_waits) == 5
    assert [a["category"] for a in result.attempts] == ["ok"]


def test_plain_rate_limit_still_uses_the_normal_retries():
    sleeps = []
    with FakeOpenAI() as server:
        server.add_status(429, "slow down")
        server.add_reply("ok")
        c = client(server, sleeps)
        result = c.complete(MESSAGES)
    assert [a["category"] for a in result.attempts] == ["http_429", "ok"] and c.quota_wait_seconds == 0


def test_plan_usage_limit_beyond_the_cap_is_fatal():
    with FakeOpenAI() as server:
        for _ in range(3):
            server.add_status(429, QUOTA_BODY)
        with pytest.raises(ModelUnavailable) as error:
            client(server, quota_wait_max_seconds=1000).complete(MESSAGES)
    assert error.value.category == "usage_limit"


def test_payg_without_balance_waits_instead_of_failing():
    body = json.dumps(dict(type="error", error=dict(type="insufficient_balance_error",
                                                    message="insufficient balance (1008)", http_code="402")))
    sleeps = []
    with FakeOpenAI() as server:
        server.add_status(402, body)
        server.add_status(402, body)
        server.add_reply("topped up")
        c = client(server, sleeps)
        result = c.complete(MESSAGES)
    assert result.message["content"] == "topped up" and sleeps == [600, 600]


def test_any_402_waits_like_a_balance_error():
    sleeps = []
    with FakeOpenAI() as server:
        server.add_status(402, "payment required")
        server.add_reply("back")
        result = client(server, sleeps).complete(MESSAGES)
    assert result.message["content"] == "back" and sleeps == [600]


PAYG = "sk-payg-secret-654321"


def test_plan_limit_switches_to_the_fallback_key_without_waiting():
    """rsi/backend 2026-11-12: subscription quota used up -> the pay-as-you-go key, at once."""
    sleeps = []
    with FakeOpenAI() as server:
        server.add_status(429, QUOTA_BODY)
        server.add_reply("paid")
        c = ChatClient(profile(server), KEY, sleep=sleeps.append, fallback_api_key=PAYG)
        result = c.complete(MESSAGES)
        auth = [r["headers"]["Authorization"] for r in server.requests]
    assert result.message["content"] == "paid" and sleeps == [] and c.quota_wait_seconds == 0
    assert auth == [f"Bearer {KEY}", f"Bearer {PAYG}"] and c.key_switches[0]["to"] == "fallback"


def test_both_keys_exhausted_wait_then_retry_the_first():
    sleeps = []
    balance = json.dumps(dict(type="error", error=dict(type="insufficient_balance_error",
                                                       message="insufficient balance (1008)")))
    with FakeOpenAI() as server:
        server.add_status(429, QUOTA_BODY)   # primary exhausted -> fallback
        server.add_status(402, balance)      # fallback without balance -> wait, back to primary
        server.add_reply("window reset")
        c = ChatClient(profile(server), KEY, sleep=sleeps.append, fallback_api_key=PAYG)
        result = c.complete(MESSAGES)
        auth = [r["headers"]["Authorization"] for r in server.requests]
    assert result.message["content"] == "window reset" and sleeps == [600]
    assert auth == [f"Bearer {KEY}", f"Bearer {PAYG}", f"Bearer {KEY}"]


def test_fallback_key_profile_field(tmp_path):
    from agentbench.config import ConfigError, load_model_profile
    base = dict(name="m", model="x", base_url="https://a/v1", key_env="A_KEY", max_output_tokens=10)
    path = tmp_path / "p.json"
    path.write_text(json.dumps(dict(base, fallback_key_env="B_KEY")))
    p = load_model_profile(path)
    assert p.fallback_key_env == "B_KEY" and p.public()["fallback_key_env"] == "B_KEY"
    path.write_text(json.dumps(base))
    assert "fallback_key_env" not in load_model_profile(path).public()  # earlier run.json files still match
    path.write_text(json.dumps(dict(base, fallback_key_env="A_KEY")))
    with pytest.raises(ConfigError):
        load_model_profile(path)


@pytest.mark.parametrize("status,body", [(429, QUOTA_BODY), (402, "payment required")])
def test_unlimited_quota_wait_recovers_beyond_old_eight_day_limit(status, body, caplog):
    sleeps = []
    with FakeOpenAI() as server:
        for _ in range(2):
            server.add_status(status, body)
        server.add_reply("recovered")
        c = client(server, sleeps, quota_wait_max_seconds=None)
        c.quota_wait_seconds = 8 * 86400
        result = c.complete(MESSAGES)
    assert result.message["content"] == "recovered"
    assert sleeps == [600, 600]
    assert c.quota_wait_seconds == 8 * 86400 + 1200
    assert [a["category"] for a in result.attempts] == ["ok"]
    assert "quota_wait" in caplog.text and "quota_recovered" in caplog.text
    assert KEY not in caplog.text and body not in caplog.text


@pytest.mark.parametrize("status", [401, 429, 500])
def test_unlimited_quota_wait_does_not_hide_other_errors(status):
    sleeps = []
    with FakeOpenAI() as server:
        server.add_status(status, "ordinary provider error")
        c = client(server, sleeps, quota_wait_max_seconds=None, retries=0)
        with pytest.raises(ModelUnavailable) as error:
            c.complete(MESSAGES)
    assert error.value.category == f"http_{status}"
    assert sleeps == [] and c.quota_wait_seconds == 0


def test_quota_wait_limit_profile_field(tmp_path):
    from agentbench.config import ConfigError, load_model_profile
    base = dict(name="m", model="x", base_url="https://a/v1", key_env="A_KEY", max_output_tokens=10)
    path = tmp_path / "p.json"
    path.write_text(json.dumps(base))
    default = load_model_profile(path)
    assert default.quota_wait_max_seconds == 8 * 86400
    assert "quota_wait_max_seconds" not in default.public()
    for value in [None, 1200]:
        path.write_text(json.dumps(dict(base, quota_wait_max_seconds=value)))
        configured = load_model_profile(path)
        assert configured.quota_wait_max_seconds == value
        assert configured.public()["quota_wait_max_seconds"] == value
    for value in [True, False, 0, -1, 1.5, "unlimited"]:
        path.write_text(json.dumps(dict(base, quota_wait_max_seconds=value)))
        with pytest.raises(ConfigError, match="quota_wait_max_seconds"):
            load_model_profile(path)
    path.write_text(json.dumps(dict(base, provider="openai-responses", quota_wait_max_seconds=None)))
    with pytest.raises(ConfigError, match="openai-compatible"):
        load_model_profile(path)
