import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import pytest

from agentbench.config import (
    ConfigError,
    ModelProfile,
    api_key_for,
    load_model_profile,
)
from agentbench.doctor import check_model, red_square_data_url
from agentbench.models import ModelUnavailable, make_client
from agentbench.models.codex_app_server import (
    CONFIG,
    FEATURES_OFF,
    AppServer,
    CodexAppServerClient,
    CodexSettings,
    codex_arguments,
    codex_environment,
    decode_output_items,
    encode_output_items,
    request_plan,
    to_dynamic_tools,
    to_responses,
    wait_for_episode_headroom,
)

ROOT = Path(__file__).resolve().parents[1]
FAKE = Path(__file__).parent / "fake_codex_app_server.py"
PROFILE = "tests/fixtures/engine_profiles/codex-gpt-6.1-sol-xhigh.json"
IMAGE = red_square_data_url()
TOOLS = [
    dict(
        type="function",
        function=dict(
            name="robodojo_act",
            description="Move the arm.",
            parameters=dict(type="object", properties=dict(mode=dict(type="string"))),
        ),
    )
]
MESSAGES = [
    dict(role="system", content="SYSTEM PROMPT"),
    dict(role="user", content="Start."),
    dict(
        role="assistant",
        content=None,
        tool_calls=[
            dict(
                id="call_1",
                type="function",
                function=dict(name="robodojo_act", arguments='{"mode":"hold"}'),
            )
        ],
    ),
    dict(role="tool", tool_call_id="call_1", content='{"success":true}'),
    dict(
        role="user",
        content=[
            dict(type="text", text="Observation."),
            dict(type="image_url", image_url=dict(url=IMAGE, detail="high")),
        ],
    ),
]


def profile(**change):
    return replace(load_model_profile(PROFILE, ROOT), **change)


def client_for(tmp_path, monkeypatch, scenario, **kwargs):
    log = tmp_path / "fake.log"
    monkeypatch.setenv("FAKE_CODEX_SCENARIO", scenario)
    monkeypatch.setenv("FAKE_CODEX_LOG", str(log))
    monkeypatch.setenv("FAKE_CODEX_COUNTER", str(tmp_path / "count"))
    monkeypatch.setenv("FAKE_RESET", str(int(time.time()) + 600))
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-reach-codex")
    settings = CodexSettings(
        home=tmp_path / "codex-home",
        catalog=ROOT / "configs/models/codex-catalogs/gpt-6.1-sol.json",
        proxy="http://127.0.0.1:7890",
    )
    sleeps = []
    client = CodexAppServerClient(
        profile(),
        settings=settings,
        server_factory=lambda argv, env, cwd: AppServer(
            [sys.executable, str(FAKE), *argv[1:]], env, cwd
        ),
        sleep=sleeps.append,
        **kwargs,
    )
    return client, log, sleeps


def sent(log):
    return [json.loads(line) for line in log.read_text().splitlines()]


def methods(log):
    return [m.get("method") for m in sent(log) if "method" in m]


# -- conversion --------------------------------------------------------------


def test_messages_become_instructions_and_responses_items():
    instructions, items = to_responses(MESSAGES)
    assert instructions == "SYSTEM PROMPT"
    assert items == [
        dict(type="message", role="user", content=[dict(type="input_text", text="Start.")]),
        dict(
            type="function_call",
            call_id="call_1",
            name="robodojo_act",
            arguments='{"mode":"hold"}',
        ),
        dict(type="function_call_output", call_id="call_1", output='{"success":true}'),
        dict(
            type="message",
            role="user",
            content=[
                dict(type="input_text", text="Observation."),
                dict(type="input_image", image_url=IMAGE, detail="high"),
            ],
        ),
    ]


def test_saved_items_replay_with_the_message_call_ids():
    saved = [
        dict(type="reasoning", id="rs_1", summary=[], encrypted_content="ENC"),
        dict(type="function_call", call_id="call_x", name="robodojo_act", arguments="{}"),
    ]
    message = dict(
        role="assistant",
        content=None,
        reasoning_content=encode_output_items(saved),
        tool_calls=[
            dict(
                id="call_x_7",
                type="function",
                function=dict(name="robodojo_act", arguments="{}"),
            )
        ],
    )
    _, items = to_responses([message])
    assert items[0]["encrypted_content"] == "ENC"
    assert items[1]["call_id"] == "call_x_7"
    # A truncated reply whose calls were dropped falls back to plain items.
    message.pop("tool_calls")
    message["content"] = "partial"
    _, items = to_responses([message])
    assert items == [
        dict(
            type="message",
            role="assistant",
            content=[dict(type="output_text", text="partial")],
        )
    ]


def test_later_system_message_is_a_developer_item_and_tools_convert():
    _, items = to_responses([dict(role="user", content="a"), dict(role="system", content="b")])
    assert items[1]["role"] == "developer"
    assert to_dynamic_tools(TOOLS) == [
        dict(
            type="function",
            name="robodojo_act",
            description="Move the arm.",
            inputSchema=TOOLS[0]["function"]["parameters"],
        )
    ]
    with pytest.raises(ValueError):
        request_plan(dict(model="m", messages=[], tool_choice="required"))
    assert decode_output_items("plain reasoning text") is None


def test_codex_process_gets_only_our_settings(tmp_path):
    settings = CodexSettings(home=tmp_path, catalog=tmp_path / "c.json", proxy="http://p:1")
    argv = codex_arguments(settings)
    assert argv[:2] == ["codex", "app-server"]
    values = argv[3::2]
    assert values[0] == f'model_catalog_json="{tmp_path / "c.json"}"'
    assert set(CONFIG) <= set(values)
    assert {f"features.{name}=false" for name in FEATURES_OFF} <= set(values)
    env = codex_environment(
        settings,
        dict(PATH="/bin", OPENAI_API_KEY="k", ALL_PROXY="x", https_proxy="y"),
    )
    assert env["CODEX_HOME"] == str(tmp_path)
    assert env["HOME"] == str(tmp_path / "home")
    assert env["HTTPS_PROXY"] == env["https_proxy"] == "http://p:1"
    assert "OPENAI_API_KEY" not in env and "ALL_PROXY" not in env


# -- requests through the fake app-server ------------------------------------


def test_tool_call_turn_is_stopped_and_mapped(tmp_path, monkeypatch):
    client, log, sleeps = client_for(tmp_path, monkeypatch, "tool_call")
    completion = client.complete(MESSAGES, tools=TOOLS, tool_choice="auto")
    assert completion.finish_reason == "tool_calls"
    assert completion.tool_calls == [
        dict(
            id="call_abc",
            type="function",
            function=dict(name="robodojo_act", arguments='{"mode":"hold"}'),
        )
    ]
    items = decode_output_items(completion.message["reasoning_content"])
    assert [i["type"] for i in items] == ["reasoning", "function_call"]
    assert completion.usage == dict(
        prompt_tokens=1000,
        completion_tokens=50,
        total_tokens=1050,
        reasoning_tokens=40,
        cached_tokens=800,
    )
    assert completion.response_model == "gpt-6.1-sol" and not sleeps
    records = sent(log)
    start = records[0]
    assert start["env"]["CODEX_HOME"] == str(tmp_path / "codex-home")
    assert start["env"]["OPENAI_API_KEY"] is None
    assert start["env"]["HTTPS_PROXY"] == "http://127.0.0.1:7890"
    assert start["cwd"] == str(tmp_path / "codex-home" / "work")
    by_method = {m["method"]: m.get("params") for m in records if "method" in m}
    thread = by_method["thread/start"]
    assert thread["baseInstructions"] == "SYSTEM PROMPT"
    assert thread["developerInstructions"] is None and thread["ephemeral"] is True
    assert [t["name"] for t in thread["dynamicTools"]] == ["robodojo_act"]
    injected = by_method["thread/inject_items"]["items"]
    assert injected == request_plan(client.prepare(MESSAGES, tools=TOOLS).body)["items"]
    image = injected[-1]["content"][1]
    assert image["image_url"].startswith("data:image/jpeg;base64,")
    assert image["detail"] == "high"
    assert by_method["turn/start"] == dict(threadId="th1", input=[], effort="xhigh")
    assert "turn/interrupt" in by_method
    # The tool call is never answered: Codex does not execute or reply to it.
    assert not [m for m in records if m.get("id") == 900]


def test_text_answer_and_archive_observer(tmp_path, monkeypatch):
    client, log, _ = client_for(tmp_path, monkeypatch, "text")
    seen = []

    class Observer:
        def dispatched(self):
            seen.append("dispatched")

        def responded(self, raw, status, model, response_format):
            seen.append((json.loads(raw)["codex"]["transport"], status, response_format))

        def failed(self, *args):
            seen.append("failed")

    completion = client.complete([dict(role="user", content="Say OK")], observer=Observer())
    assert completion.message["content"] == "OK"
    assert completion.finish_reason == "stop"
    assert seen == ["dispatched", ("agentbench.codex-app-server.v1", 200, "json")]
    thread = next(m for m in sent(log) if m.get("method") == "thread/start")
    assert thread["params"]["baseInstructions"] == ""
    assert thread["params"]["dynamicTools"] == []


def test_usage_limit_waits_for_reset_without_using_retries(tmp_path, monkeypatch):
    client, log, sleeps = client_for(
        tmp_path, monkeypatch, "quota_then_tool", wall_clock=lambda: 1000.0
    )
    monkeypatch.setenv("FAKE_RESET", "1300")
    completion = client.complete(MESSAGES, tools=TOOLS)
    assert completion.finish_reason == "tool_calls"
    assert sleeps == [120.0]  # re-checks every 2 min instead of sleeping until the reset (360 s away)
    assert client.quota_wait_seconds == 120.0
    assert len(client.quota_waits) == 1 and client.quota_waits[0]["resets_at"] == 1300
    assert [a["category"] for a in completion.attempts] == ["ok"]


def test_usage_limit_beyond_the_wait_cap_is_fatal(tmp_path, monkeypatch):
    client, _, sleeps = client_for(tmp_path, monkeypatch, "quota", wall_clock=lambda: 0.0)
    client.settings = replace(client.settings, quota_recheck_seconds=86400)  # cap only
    monkeypatch.setenv("FAKE_RESET", str(10 * 86400))
    with pytest.raises(ModelUnavailable) as error:
        client.complete(MESSAGES, tools=TOOLS)
    assert error.value.category == "usage_limit"
    assert sum(sleeps) <= 8 * 86400


def test_unauthorized_is_fatal_and_disconnect_is_retried(tmp_path, monkeypatch):
    client, _, sleeps = client_for(tmp_path, monkeypatch, "unauthorized")
    with pytest.raises(ModelUnavailable) as error:
        client.complete(MESSAGES, tools=TOOLS)
    assert error.value.category == "http_401" and sleeps == []
    client, _, sleeps = client_for(tmp_path / "b", monkeypatch, "disconnect_then_tool")
    completion = client.complete(MESSAGES, tools=TOOLS)
    assert [a["category"] for a in completion.attempts] == ["stream_interrupted", "ok"]
    assert sleeps == [10]


def test_missing_codex_binary_is_reported(tmp_path):
    client = CodexAppServerClient(
        profile(),
        settings=CodexSettings(
            home=tmp_path, catalog=tmp_path / "c.json", binary=str(tmp_path / "no-codex")
        ),
        sleep=lambda s: None,
    )
    with pytest.raises(ModelUnavailable) as error:
        client.complete([dict(role="user", content="x")])
    assert error.value.category == "codex_unavailable"


def test_account_status_and_doctor(tmp_path, monkeypatch):
    client, _, _ = client_for(tmp_path, monkeypatch, "text")
    status = client.account_status()
    assert status["account_type"] == "chatgpt" and status["plan_type"] == "pro"
    report = check_model(profile(), None, client_factory=lambda p: client)
    names = [row["check"] for row in report["checks"]]
    assert names[:2] == ["codex_login", "text"]
    assert report["checks"][0]["ok"] and report["checks"][1]["ok"]


# -- configuration -----------------------------------------------------------


def test_profile_loads_without_key_or_endpoint():
    loaded = load_model_profile(PROFILE, ROOT)
    assert loaded.provider == "codex-app-server" and loaded.model == "gpt-6.1-sol"
    assert loaded.reasoning_effort == "xhigh" and loaded.max_output_tokens is None
    assert api_key_for(loaded, env={}) is None
    assert loaded.public()["codex"]["proxy"] == "http://127.0.0.1:7890"
    assert isinstance(make_client(loaded, None), CodexAppServerClient)


def test_other_profiles_record_no_codex_field():
    deepseek = load_model_profile("tests/fixtures/engine_profiles/deepseek-official-flash-high.json", ROOT)
    assert "codex" not in deepseek.public()
    plain = ModelProfile(name="x", model="m")
    assert "codex" not in plain.public()


@pytest.mark.parametrize(
    "change, message",
    [
        (dict(codex=None), "needs codex settings"),
        (dict(codex=dict(catalog="c.json")), "codex.home"),
        (dict(base_url="https://x/v1"), "cannot set base_url"),
        (dict(key_env="X"), "cannot set key_env"),
        (dict(max_output_tokens=1000), "no output limit"),
        (dict(transport="sse"), "json"),
    ],
)
def test_bad_codex_profiles_are_rejected(tmp_path, change, message):
    value = json.loads((ROOT / PROFILE).read_text())
    value.update(change)
    path = tmp_path / "p.json"
    path.write_text(json.dumps(value))
    with pytest.raises(ConfigError, match=message):
        load_model_profile(path, ROOT)


def test_codex_settings_only_on_codex_profiles(tmp_path):
    value = json.loads((ROOT / "tests/fixtures/engine_profiles/deepseek-official-flash-high.json").read_text())
    value["codex"] = dict(home="h", catalog="c")
    path = tmp_path / "p.json"
    path.write_text(json.dumps(value))
    with pytest.raises(ConfigError, match="Only codex-app-server"):
        load_model_profile(path, ROOT)


def test_catalog_gives_plain_function_tools():
    catalog = json.loads((ROOT / "configs/models/codex-catalogs/gpt-6.1-sol.json").read_text())
    (entry,) = catalog["models"]
    assert entry["slug"] == "gpt-6.1-sol"
    for key in ("tool_mode", "multi_agent", "multi_agent_version", "model_messages"):
        assert key not in entry
    assert entry["experimental_supported_tools"] == []
    assert entry["default_verbosity"] == "medium"
    assert entry["truncation_policy"]["limit"] >= 1000000
    assert entry["shell_type"] == "disabled"
    assert "xhigh" in [level["effort"] for level in entry["supported_reasoning_levels"]]


def test_episode_waits_for_usage_headroom_before_starting():
    states = iter([dict(used=95, reset=1500), dict(used=95, reset=1500), dict(used=3, reset=None)])

    class Account:
        settings = CodexSettings(home=Path("/h"), catalog=Path("/c"))

        def account_status(self):
            state = next(states)
            return dict(rate_limits=dict(primary=dict(
                usedPercent=state["used"], resetsAt=state["reset"])))

    sleeps, lines = [], []
    result = wait_for_episode_headroom(
        None, client=Account(), sleep=sleeps.append, log=lines.append,
        wall_clock=lambda: 1000.0,
    )
    assert result == dict(used_percent=[3])
    assert sleeps == [560.0, 560.0] and len(lines) == 2

    class Broken(Account):
        def account_status(self):
            raise OSError("no network")

    assert wait_for_episode_headroom(None, client=Broken(), log=lines.append) is None
