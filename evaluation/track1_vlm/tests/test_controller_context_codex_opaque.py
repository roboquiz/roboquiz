"""No API: typed provider ciphertext is not a plaintext API credential."""
import base64
import copy
import json

import pytest

from agentbench.controller_context import (
    ControllerContextArchive, ControllerContextError, _SECRET, restore_wire,
)


def wire(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode()


def anchor():
    return dict(episode_id="same-episode", native_tick=0, decision=0,
                model_call=0, tool_call=0, request_id="r", phase="act")


def cipher():
    # Canonical base64url, with a legal random-looking sk- run inside it.
    text = "A" * 160 + "-sk-" + "Q" * 1400
    assert base64.urlsafe_b64encode(base64.urlsafe_b64decode(text)).decode() == text
    assert _SECRET.search(text.encode())
    return text


def response():
    items = [dict(type="reasoning", id="rs_fixture", summary=[],
                  encrypted_content=cipher()),
             dict(type="function_call", id="fc_fixture", call_id="call_fixture",
                  name="robot", arguments="{}")]
    return dict(object="codex.app_server.turn", model="fixture",
        choices=[dict(index=0, message=dict(role="assistant", content=None,
            reasoning_content=wire({"codex_output_items_v1": items}).decode(),
            tool_calls=[dict(id="call_fixture", type="function",
                function=dict(name="robot", arguments="{}"))]), finish_reason="tool_calls")],
        codex=dict(transport="agentbench.codex-app-server.v1", output_items=items))


def request(message=None):
    messages = [dict(role="user", content="act")]
    if message is not None:
        messages = [message, dict(role="tool", tool_call_id="call_fixture", content="done"), *messages]
    return dict(model="fixture", messages=messages, tools=[], stream=False)


def archive(tmp_path, *, trusted=True, secrets=()):
    return ControllerContextArchive(tmp_path, trusted_provider=("codex-app-server" if trusted else None), secrets=secrets)


def accepted(a, value=None, **kwargs):
    snap = a.before_dispatch(wire=wire(request()), anchor=anchor())
    value = value or response()
    return a.after_response(snap, raw=wire(value), http_status=200,
                            response_format="json", response_model="fixture", **kwargs)


def rejected(a, value):
    snap = a.before_dispatch(wire=wire(request()), anchor=anchor())
    with pytest.raises(ControllerContextError, match="credential_echo"):
        a.after_response(snap, raw=wire(value), http_status=200,
                         response_format="json", response_model="fixture")
    return snap


def sync_nested(value):
    value["choices"][0]["message"]["reasoning_content"] = wire({
        "codex_output_items_v1": value["codex"]["output_items"]}).decode()


def test_real_false_positive_reproduced_and_original_bytes_preserved(tmp_path):
    value = response()
    assert _SECRET.search(wire(value))
    a = archive(tmp_path)
    receipt = accepted(a, value)
    assert (a.root / receipt["raw"]["path"]).read_bytes() == wire(value)
    original = wire(request(value["choices"][0]["message"]))
    snap = a.before_dispatch(wire=original, anchor=anchor())
    assert restore_wire(a.root, snap["snapshot_id"]) == original
    assert "<opaque-ciphertext>" not in restore_wire(a.root, snap["snapshot_id"]).decode()


def test_reopen_requires_own_accepted_response_bindings(tmp_path):
    a = archive(tmp_path)
    accepted(a)
    reopened = archive(tmp_path)
    body = wire(request(response()["choices"][0]["message"]))
    snap = reopened.before_dispatch(wire=body, anchor=anchor())
    assert restore_wire(reopened.root, snap["snapshot_id"]) == body


@pytest.mark.parametrize("where", ["cipher", "content", "arguments"])
def test_exact_known_secret_always_scans_entire_original(tmp_path, where):
    value = response()
    exact = "Q" * 64
    if where == "content": value["choices"][0]["message"]["content"] = exact
    if where == "arguments": value["codex"]["output_items"][1]["arguments"] = exact; sync_nested(value)
    a = archive(tmp_path, secrets=(exact,))
    rejected(a, value)
    assert all(exact.encode() not in p.read_bytes() for p in tmp_path.rglob("*") if p.is_file())


@pytest.mark.parametrize("mode", ["default", "wrong_transport", "wrong_object", "wrong_role", "dual_mismatch", "short", "noncanonical", "bad_base64", "summary", "unknown_reasoning_key", "bad_id", "duplicate_id", "toolargs", "plain_content", "extra_choice"])
def test_only_strict_typed_codex_ciphertext_can_be_projected(tmp_path, mode):
    value = response()
    if mode == "wrong_transport": value["codex"]["transport"] = "untrusted"
    elif mode == "wrong_object": value["object"] = "chat.completion"
    elif mode == "wrong_role": value["choices"][0]["message"]["role"] = "user"
    elif mode == "dual_mismatch": value["choices"][0]["message"]["reasoning_content"] = "{}"
    elif mode == "short": value["codex"]["output_items"][0]["encrypted_content"] = "sk-" + "Q" * 40; sync_nested(value)
    elif mode == "noncanonical": value["codex"]["output_items"][0]["encrypted_content"] += "A"; sync_nested(value)
    elif mode == "bad_base64": value["codex"]["output_items"][0]["encrypted_content"] += "!"; sync_nested(value)
    elif mode == "summary": value["codex"]["output_items"][0]["summary"] = [dict(type="summary_text", text="sk-" + "Q" * 30)]; sync_nested(value)
    elif mode == "unknown_reasoning_key": value["codex"]["output_items"][0]["extra"] = True; sync_nested(value)
    elif mode == "bad_id": value["codex"]["output_items"][0]["id"] = "fake"; sync_nested(value)
    elif mode == "duplicate_id": value["codex"]["output_items"].append(copy.deepcopy(value["codex"]["output_items"][0])); sync_nested(value)
    elif mode == "toolargs": value["codex"]["output_items"][1]["arguments"] = wire(dict(type="reasoning", encrypted_content=cipher())).decode(); sync_nested(value)
    elif mode == "plain_content": value["choices"][0]["message"]["content"] = "sk-" + "Q" * 40
    elif mode == "extra_choice": value["choices"].append(copy.deepcopy(value["choices"][0]))
    rejected(archive(tmp_path, trusted=mode != "default"), value)


@pytest.mark.parametrize("mode", ["fresh", "other_archive", "cipher_changed", "id_changed", "user", "tool", "plain_content", "toolargs"])
def test_request_requires_same_archive_accepted_provider_receipt(tmp_path, mode):
    a = archive(tmp_path / "own")
    if mode not in {"fresh", "other_archive"}: accepted(a)
    if mode == "other_archive": accepted(archive(tmp_path / "other"))
    value = response()
    if mode == "cipher_changed": value["codex"]["output_items"][0]["encrypted_content"] = "BBBB" + cipher()[4:]; sync_nested(value)
    if mode == "id_changed": value["codex"]["output_items"][0]["id"] = "rs_changed"; sync_nested(value)
    message = value["choices"][0]["message"]
    if mode in {"user", "tool"}: message["role"] = mode
    if mode == "plain_content": message["content"] = cipher()
    if mode == "toolargs": message["tool_calls"][0]["function"]["arguments"] = cipher()
    with pytest.raises(ControllerContextError, match="credential_in_request"):
        a.before_dispatch(wire=wire(request(message)), anchor=anchor())


def test_rejected_body_never_persists_and_diagnostic_has_no_values(tmp_path):
    a = archive(tmp_path)
    value = response()
    secret = "sk-" + "REJECTED_ONLY_VALUE" * 4
    value["choices"][0]["message"]["content"] = secret
    snap = rejected(a, value)
    error = json.loads((a.root / "errors" / f"{snap['snapshot_id']}.json").read_text())
    assert error["raw"] is None
    assert error["credential_diagnostic"]["generic_matches"] >= 1
    assert error["credential_diagnostic"]["fields"]
    assert all(secret.encode() not in p.read_bytes() for p in tmp_path.rglob("*") if p.is_file())


def test_request_exact_secret_in_accepted_cipher_still_refused(tmp_path):
    a = archive(tmp_path)
    accepted(a)
    a._secrets = (b"Q" * 64,)
    with pytest.raises(ControllerContextError, match="credential_in_request"):
        a.before_dispatch(wire=wire(request(response()["choices"][0]["message"])), anchor=anchor())


def test_default_archive_configuration_unchanged_and_provider_cannot_switch(tmp_path):
    a = archive(tmp_path, trusted=False)
    assert "credential_scan" not in json.loads((a.root / "archive.json").read_text())
    with pytest.raises(ControllerContextError, match="archive_configuration_mismatch"):
        archive(tmp_path)


def test_noncanonical_response_cannot_claim_opaque_exception(tmp_path):
    a = archive(tmp_path)
    snap = a.before_dispatch(wire=wire(request()), anchor=anchor())
    with pytest.raises(ControllerContextError, match="credential_echo"):
        a.after_response(snap, raw=json.dumps(response(), indent=2).encode(), http_status=200,
                         response_format="json", response_model="fixture")


@pytest.mark.parametrize("provider,real_client,expected", [
    ("codex-app-server", True, "codex-app-server"),
    ("codex-app-server", False, None),
    ("openai-compatible", True, None),
    ("scripted", False, None),
])
def test_harness_requires_real_client_and_profile_provenance(tmp_path, provider, real_client, expected):
    from pathlib import Path
    from types import SimpleNamespace
    from agentbench.config import Budgets, ModelProfile
    from agentbench.harness import harness_agent
    from agentbench.models.codex_app_server import CodexAppServerClient, CodexSettings
    profile = ModelProfile(name="fixture", model="fixture", provider=provider)
    actual_profile = ModelProfile(name="codex", model="fixture", provider="codex-app-server")
    client = (CodexAppServerClient(actual_profile, settings=CodexSettings(
        home=tmp_path / "not-started", catalog=tmp_path / "not-read")) if real_client
        else SimpleNamespace(controller_context_provider="codex-app-server"))
    goal = json.loads((Path(__file__).parent / "fixtures/harness_golden/worker.json").read_text())["control_protocol"]["goal_config"]
    output = tmp_path / "controller"
    output.mkdir()
    with harness_agent(output, client, profile, goal, Budgets()) as agent:
        assert agent.archive._trusted_provider == expected
    assert not (tmp_path / "not-started").exists()
