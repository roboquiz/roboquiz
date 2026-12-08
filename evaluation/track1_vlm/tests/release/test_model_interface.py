"""The one-file model interface: python adapters, providers, credentials, catalog validation."""

import json
import textwrap

import pytest

from agentbench.config import ConfigError, api_key_for, credential_env, model_profile_from_value
from agentbench.models import make_client


def _adapter(tmp_path, body):
    path = tmp_path / "adapter.py"
    path.write_text(textwrap.dedent(body))
    return f"{path}:Model"


def test_python_adapter_round_trip_with_tool_call(tmp_path):
    target = _adapter(tmp_path, '''
        class Model:
            def __init__(self, *, model, api_key, scale=1):
                self.model, self.scale, self.seen = model, scale, []
            def complete(self, messages, tools=None, tool_choice=None):
                self.seen.append((messages, tools))
                return {"content": None, "finish_reason": "tool_calls", "usage": {"prompt_tokens": 3},
                        "tool_calls": [{"id": "c1", "type": "function",
                                        "function": {"name": "robodojo_act", "arguments": {"arm": "left"}}}]}
    ''')
    profile = model_profile_from_value(dict(name="adapter", model="m", provider="python",
                                            python={"class": target, "kwargs": {"scale": 2}}))
    assert api_key_for(profile, env={}) is None
    client = make_client(profile, None)
    import base64
    import io
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), (200, 30, 30)).save(buffer, format="PNG")
    image = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
    messages = [{"role": "user", "content": [{"type": "text", "text": "act"},
                                            {"type": "image_url", "image_url": {"url": image}}]}]
    tools = [{"type": "function", "function": {"name": "robodojo_act", "parameters": {"type": "object"}}}]
    done = client.complete(messages, tools=tools)
    assert done.tool_calls[0]["function"] == {"name": "robodojo_act", "arguments": '{"arm": "left"}'}
    assert done.finish_reason == "tool_calls" and done.usage == {"prompt_tokens": 3}
    sent, sent_tools = client.model.seen[0]
    assert sent[0]["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,")   # same JPEG transport
    assert sent_tools == tools and client.model.scale == 2


def test_python_adapter_errors_are_retried_then_model_unavailable(tmp_path):
    from agentbench.models import ModelUnavailable

    target = _adapter(tmp_path, '''
        class Model:
            calls = 0
            def __init__(self, **kw): pass
            def complete(self, messages, tools=None, tool_choice=None):
                Model.calls += 1
                raise RuntimeError("cuda out of memory")
    ''')
    profile = model_profile_from_value(dict(name="adapter", model="m", provider="python", retries=2,
                                            python={"class": target}))
    client = make_client(profile, None)
    client.sleep = lambda s: None
    with pytest.raises(ModelUnavailable) as error:
        client.complete([{"role": "user", "content": "x"}])
    assert error.value.category == "adapter_error" and len(error.value.attempts) == 3


def test_profile_validation_rejects_bad_python_settings():
    with pytest.raises(ConfigError):
        model_profile_from_value(dict(name="a", model="m", provider="python", python={"class": "no_colon"}))
    with pytest.raises(ConfigError):
        model_profile_from_value(dict(name="a", model="m", provider="python", python={"class": "a:B", "x": 1}))
    with pytest.raises(ConfigError):
        model_profile_from_value(dict(name="a", model="m", provider="openai-compatible", base_url="http://h/v1",
                                      key_env="K", max_output_tokens=10, python={"class": "a:B"}))


def test_null_content_switch_is_a_profile_field_not_a_model_name():
    from agentbench.models.client import ChatClient

    base = dict(name="g", model="any/model", provider="openai-compatible", base_url="http://h/v1", key_env="K",
                max_output_tokens=10, transport="json")
    messages = [{"role": "assistant", "content": None, "reasoning_content": "r"}]
    plain = json.loads(ChatClient(model_profile_from_value(base), "k").prepare(messages).wire)
    switched = json.loads(ChatClient(model_profile_from_value(dict(base, assistant_content_null_as_empty=True)),
                                     "k").prepare(messages).wire)
    assert plain["messages"][0]["content"] is None and switched["messages"][0]["content"] == ""


def test_keys_come_from_environment_without_a_providers_file(tmp_path, monkeypatch):
    monkeypatch.delenv("E2RUA_PROVIDERS_ENV", raising=False)
    monkeypatch.delenv("AGENTBENCH_PROVIDERS_ENV", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("MY_TEST_KEY", "secret-value")
    from agentbench import config
    monkeypatch.setattr(config, "DEFAULT_PROVIDERS_ENV", tmp_path / "none.env")
    assert credential_env()["MY_TEST_KEY"] == "secret-value"
    profile = model_profile_from_value(dict(name="a", model="m", base_url="http://h/v1", key_env="MY_TEST_KEY",
                                            max_output_tokens=10))
    assert api_key_for(profile) == "secret-value"


def test_providers_file_wins_and_must_be_private(tmp_path, monkeypatch):
    path = tmp_path / "providers.env"
    path.write_text("MY_TEST_KEY=from-file\n")
    path.chmod(0o600)
    monkeypatch.setenv("E2RUA_PROVIDERS_ENV", str(path))
    monkeypatch.setenv("MY_TEST_KEY", "from-env")
    assert credential_env()["MY_TEST_KEY"] == "from-file"
    path.chmod(0o644)
    with pytest.raises(ConfigError):
        credential_env()


def test_every_shipped_model_config_is_valid():
    from e2rua.bench import catalog

    for model in catalog.load_all():
        for lane in range(3):
            model_profile_from_value(catalog.engine_profile(model, lane))


def test_scripted_repeat_entry_is_not_consumed():
    profile = model_profile_from_value(dict(name="s", model="s", provider="scripted", script=[
        {"tool_calls": [{"function": {"name": "first", "arguments": "{}"}}]},
        {"repeat": True, "tool_calls": [{"function": {"name": "again", "arguments": "{}"}}]}]))
    client = make_client(profile, None)
    tools = [{"type": "function", "function": {"name": "x", "parameters": {"type": "object"}}}]
    names = [client.complete([{"role": "user", "content": "go"}], tools=tools).tool_calls[0]["function"]["name"]
             for _ in range(4)]
    assert names == ["first", "again", "again", "again"]


def test_board_without_paper_inputs_has_no_historical_records(monkeypatch):
    from e2rua.bench import records as board, store

    monkeypatch.setattr(board, "ID_RECORDS", None)
    monkeypatch.setattr(board, "S24_RECORDS", None)
    store._FROZEN.clear()
    assert board._id_frozen() == {} and board._s24_frozen() == {} and store._frozen_id_attempts() == set()
    from agentbench.id24 import leaderboard
    from pathlib import Path
    monkeypatch.setattr(leaderboard, "COHORT", Path("/nonexistent/cohort"))
    assert leaderboard._cohort_tables() == ([], [], [])
