"""No API: the official Responses transport converts, retries and archives like Codex."""
import base64
import io
import json
import urllib.error

import pytest
from PIL import Image

from agentbench.config import ConfigError, ModelProfile, load_model_profile
from agentbench.controller_context import ControllerContextArchive, _SECRET
from agentbench.models.client import ModelUnavailable, make_client
from agentbench.models.openai_responses import OpenAIResponsesClient


def profile(**kw):
    value = dict(name="luna", model="gpt-6-luna", provider="openai-responses",
                 base_url="https://api.openai.com/v1", key_env="K", transport="json",
                 max_output_tokens=1000, reasoning_effort="xhigh",
                 responses=dict(proxy="http://127.0.0.1:1"), retries=1)
    value.update(kw)
    return ModelProfile(**value)


def cipher():
    text = "A" * 160 + "-sk-" + "Q" * 1400
    assert base64.urlsafe_b64encode(base64.urlsafe_b64decode(text)).decode() == text
    return text


def api_response(**kw):
    value = dict(id="resp_1", object="response", model="gpt-6-luna-2026", status="completed",
                 error=None, output=[
                     dict(id="rs_1", type="reasoning", content=[], summary=[],
                          encrypted_content=cipher()),
                     dict(id="fc_1", type="function_call", status="completed",
                          call_id="call_1", name="robot", arguments='{"x":1}')],
                 usage=dict(input_tokens=10, output_tokens=5, total_tokens=15,
                            input_tokens_details=dict(cached_tokens=2),
                            output_tokens_details=dict(reasoning_tokens=3)))
    value.update(kw)
    return value


class Opener:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []

    def open(self, request, timeout=None):
        self.requests.append(json.loads(request.data))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        body = json.dumps(reply).encode()
        response = io.BytesIO(body)
        response.status = 200
        return response


def png_url():
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), (10, 20, 30)).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


MESSAGES = [
    dict(role="system", content="You operate the robot."),
    dict(role="user", content=[dict(type="text", text="go"),
                               dict(type="image_url", image_url=dict(url=png_url()))]),
]
TOOLS = [dict(type="function", function=dict(name="robot", description="act",
                                              parameters=dict(type="object", properties={})))]


def test_profile_and_factory():
    client = make_client(profile(), "secret")
    assert isinstance(client, OpenAIResponsesClient)
    assert client.url == "https://api.openai.com/v1/responses"
    public = profile().public()
    assert public["responses"] == dict(proxy="http://127.0.0.1:1")
    assert "responses" not in ModelProfile(name="x", model="m").public()


def test_profile_validation(tmp_path):
    path = tmp_path / "p.json"
    path.write_text(json.dumps(dict(name="luna", model="gpt-6-luna", provider="openai-responses",
                                    base_url="https://api.openai.com/v1", key_env="K",
                                    max_output_tokens=10, responses=dict(proxy="ftp://x"))))
    with pytest.raises(ConfigError, match="proxy"):
        load_model_profile(path, tmp_path)
    path.write_text(json.dumps(dict(name="x", model="m", base_url="https://h/v1", key_env="K",
                                    max_output_tokens=10, responses=dict(proxy=None))))
    with pytest.raises(ConfigError, match="Only openai-responses"):
        load_model_profile(path, tmp_path)


def test_request_and_response_conversion():
    opener = Opener(api_response())
    client = OpenAIResponsesClient(profile(), "secret", opener=opener, sleep=lambda s: None)
    completion = client.complete(MESSAGES, tools=TOOLS)
    sent = opener.requests[0]
    assert sent["instructions"] == "You operate the robot."
    assert sent["reasoning"] == dict(effort="xhigh") and sent["store"] is False
    assert sent["include"] == ["reasoning.encrypted_content"]
    assert sent["parallel_tool_calls"] is False and sent["max_output_tokens"] == 1000
    assert sent["tools"][0]["name"] == "robot" and "function" not in sent["tools"][0]
    assert sent["input"][0]["content"][1]["type"] == "input_image"
    assert completion.tool_calls[0]["function"] == dict(name="robot", arguments='{"x":1}')
    assert completion.finish_reason == "tool_calls"
    assert completion.usage == dict(prompt_tokens=10, completion_tokens=5, total_tokens=15,
                                    reasoning_tokens=3, cached_tokens=2)
    # the reasoning item (without empty content) is replayed on the next request
    history = MESSAGES + [completion.message,
                          dict(role="tool", tool_call_id="call_1", content="done")]
    opener.replies.append(api_response())
    client.complete(history, tools=TOOLS)
    replay = opener.requests[1]["input"]
    assert replay[1]["type"] == "reasoning" and "content" not in replay[1]
    assert replay[1]["encrypted_content"] == cipher()
    assert replay[2]["type"] == "function_call" and replay[3]["type"] == "function_call_output"


def test_incomplete_is_retried_then_unavailable():
    incomplete = api_response(status="incomplete",
                              incomplete_details=dict(reason="max_output_tokens"))
    opener = Opener(incomplete, incomplete)
    client = OpenAIResponsesClient(profile(), "secret", opener=opener, sleep=lambda s: None)
    with pytest.raises(ModelUnavailable) as error:
        client.complete(MESSAGES, tools=TOOLS)
    assert error.value.category == "truncated"


def test_http_400_is_fatal_and_redacted():
    error = urllib.error.HTTPError("u", 400, "bad", {}, io.BytesIO(b'{"error":"secret bad"}'))
    client = OpenAIResponsesClient(profile(), "secret", opener=Opener(error), sleep=lambda s: None)
    with pytest.raises(ModelUnavailable) as caught:
        client.complete(MESSAGES, tools=TOOLS)
    assert caught.value.category == "http_400" and "secret" not in caught.value.detail


def test_archive_accepts_the_responses_envelope(tmp_path):
    opener = Opener(api_response())
    client = OpenAIResponsesClient(profile(), "secret", opener=opener, sleep=lambda s: None)
    prepared = client.prepare(MESSAGES, tools=TOOLS)
    archive = ControllerContextArchive(tmp_path / "trusted", trusted_provider="openai-responses",
                                       secrets=("secret",))
    anchor = dict(episode_id="e", native_tick=0, decision=0, model_call=0, tool_call=0,
                  request_id="r", phase="act")
    snap = archive.before_dispatch(wire=prepared.wire, anchor=anchor)
    raw = {}

    class Observer:
        def dispatched(self):
            pass

        def responded(self, data, status, model, response_format):
            raw.update(data=data, format=response_format)

        def failed(self, *a):
            pass

    client.send(prepared, Observer())
    assert raw["format"] == "json" and _SECRET.search(raw["data"])
    archive.after_response(snap, raw=raw["data"], http_status=200,
                           response_format="json", response_model="gpt-6-luna")
    untrusted = ControllerContextArchive(tmp_path / "plain", secrets=("secret",))
    snap = untrusted.before_dispatch(wire=prepared.wire, anchor=anchor)
    with pytest.raises(Exception, match="credential"):
        untrusted.after_response(snap, raw=raw["data"], http_status=200,
                                 response_format="json", response_model="gpt-6-luna")
