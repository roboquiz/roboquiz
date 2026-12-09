"""All transmissions are mocked: no model, server, simulator or key is used."""

import copy
import fcntl
import hashlib
from pathlib import Path

import pytest

from agentbench.config import ModelProfile, load_model_profile
from agentbench.native16 import Native16Invalid
from agentbench.native16 import qa as subject
from agentbench.native16 import qa_transport as transport
from agentbench.storage import encoded, file_sha, fingerprint, read_json, write_new


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    source = tmp_path / "runs" / "original"
    source.mkdir(parents=True)
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    profile = ModelProfile(
        name="fixture",
        model="fixture/model",
        base_url="https://example.invalid/v1",
        key_env="FAKE_KEY",
        transport="json",
        max_output_tokens=100,
        reasoning_effort="high",
        extra_body={"thinking": {"type": "enabled"}},
    )
    public = profile.public()
    write_new(source / "run.json", {"config": {"model": public}})
    identity = dict(
        provider=profile.provider,
        model=profile.model,
        endpoint=profile.base_url,
        reasoning_effort=profile.reasoning_effort,
        accepted_response_models=[profile.model],
        generation={
            k: copy.deepcopy(public[k])
            for k in (
                "temperature",
                "max_output_tokens",
                "output_token_field",
                "replay_reasoning",
                "extra_body",
                "transport",
            )
        },
    )
    questions = []
    for index in range(3):
        body = dict(
            subject._generation(profile),
            tool_choice="none",
            parallel_tool_calls=False,
            tools=[],
            messages=[{"role": "user", "content": f"question {index}"}],
        )
        path = bundle / f"request{index}.json"
        write_new(path, body)
        questions.append(
            dict(
                question_id=f"q_{index}",
                eligible=index < 2,
                request_path=path.name,
                request_sha256=file_sha(path),
            )
        )
    data = dict(
        diagnostic_only=False,
        source_run=str(source),
        model_identity=identity,
        model_id=fingerprint(identity),
        implementation_sha256="1" * 64,
        questions=questions,
    )
    write_new(bundle / "bundle.json", data)
    monkeypatch.setattr(
        subject,
        "validate_bundle",
        lambda root: dict(bundle_sha256=file_sha(Path(root) / "bundle.json")),
    )
    monkeypatch.setattr(
        subject, "_capture_implementation", lambda: {"fixture": "a" * 64}
    )
    monkeypatch.setattr(
        subject, "api_key_for", lambda profile: "fake-protected-credential"
    )
    calls = []

    def transmit(profile, body, wire, credential, *, accepted_models):
        calls.append(
            dict(
                profile=profile,
                body=copy.deepcopy(body),
                wire=wire,
                aliases=accepted_models,
                credential=credential,
            )
        )
        return response()

    monkeypatch.setattr(transport, "transmit", transmit)
    return dict(
        bundle=bundle,
        source=source,
        profile=profile,
        data=data,
        calls=calls,
        output=tmp_path / "campaign",
    )


def response(
    text='{"completed":[],"next_action":null}',
    *,
    finish="stop",
    model="fixture/model",
    **message,
):
    raw = encoded(
        dict(
            id="r_1",
            model=model,
            choices=[
                dict(
                    index=0,
                    finish_reason=finish,
                    message=dict(role="assistant", content=text, **message),
                )
            ],
        )
    )
    return dict(
        raw=raw, http_status=200, response_format="json", complete=True, error=None
    )


def run(frozen, **kwargs):
    return subject.run_campaign(frozen["bundle"], frozen["output"], **kwargs)


def change_bundle(frozen, mutate):
    data = read_json(frozen["bundle"] / "bundle.json")
    mutate(data)
    (frozen["bundle"] / "bundle.json").write_bytes(encoded(data))


def test_exact_frozen_wire_eligible_only_private_files_and_finished_resume(frozen):
    result = run(frozen)
    assert result["status"] == "complete"
    assert result["qa_dispatch_count"] == result["model_calls_this_invocation"] == 2
    assert len(frozen["calls"]) == 2
    assert result["max_calls_scope"] == "new_dispatches_this_invocation"
    assert result["first_response_scope"] == "source_run_registry"
    for index, call in enumerate(frozen["calls"]):
        assert call["wire"] == (frozen["bundle"] / f"request{index}.json").read_bytes()
        assert call["body"]["tool_choice"] == "none"
        assert call["body"]["parallel_tool_calls"] is False
        assert call["aliases"] == ["fixture/model"]
    verified = subject.verify_campaign(frozen["bundle"], frozen["output"])
    assert len(verified["records"]) == 2
    assert all(row["response_status"] == "normal" for row in verified["records"])
    assert run(frozen, resume=True)["model_calls_this_invocation"] == 0
    assert len(frozen["calls"]) == 2
    for path in frozen["output"].rglob("*"):
        assert path.stat().st_mode & 0o777 == (0o700 if path.is_dir() else 0o600)


def test_per_invocation_cap_and_resume_never_reask(frozen):
    first = run(frozen, max_calls=1)
    assert first["qa_dispatch_count"] == 1 and first["pending_questions"] == 1
    first_manifest = file_sha(frozen["output"] / "questions/q_0/EVIDENCE_MANIFEST.json")
    final = run(frozen, resume=True, max_calls=1)
    assert final["qa_dispatch_count"] == 2 and final["model_calls_this_invocation"] == 1
    assert final["campaign_plan_sha256"] == first["campaign_plan_sha256"]
    assert final["campaign_sha256"] != first["campaign_sha256"]
    assert (
        file_sha(frozen["output"] / "questions/q_0/EVIDENCE_MANIFEST.json")
        == first_manifest
    )
    assert len(frozen["calls"]) == 2


def test_explicit_subset_only_dispatches_and_verifies_selected_question(frozen):
    result = run(frozen, question_ids=["q_1"])
    assert result["qa_dispatch_count"] == result["normal_responses"] == 1
    assert result["question_selection"] == {
        "mode": "explicit_subset",
        "question_ids": ["q_1"],
    }
    assert len(frozen["calls"]) == 1
    assert (
        frozen["calls"][0]["wire"] == (frozen["bundle"] / "request1.json").read_bytes()
    )
    assert not (frozen["output"] / "questions/q_0").exists()
    verified = subject.verify_campaign(frozen["bundle"], frozen["output"])
    assert [row["question_id"] for row in verified["records"]] == ["q_1"]
    # Omitted CLI selectors resume the same frozen subset, rather than expand it.
    assert run(frozen, resume=True)["model_calls_this_invocation"] == 0
    assert len(frozen["calls"]) == 1


def test_explicit_subset_order_is_canonical_and_cannot_change_on_resume(frozen):
    run(frozen, question_ids=["q_1", "q_0"], max_calls=0)
    plan = read_json(frozen["output"] / "campaign.json")
    assert plan["question_selection"]["question_ids"] == ["q_0", "q_1"]
    assert [q["question_id"] for q in plan["questions"]] == ["q_0", "q_1"]
    original_sha = file_sha(frozen["output"] / "campaign.json")
    with pytest.raises(Native16Invalid, match="question_selection_changed"):
        run(frozen, question_ids=["q_1"], resume=True)
    assert not frozen["calls"]
    assert file_sha(frozen["output"] / "campaign.json") == original_sha
    assert (
        run(frozen, question_ids=["q_0", "q_1"], resume=True, max_calls=0)[
            "model_calls_this_invocation"
        ]
        == 0
    )


@pytest.mark.parametrize(
    "ids,reason",
    [
        ([], "selection_invalid"),
        (["q_0", "q_0"], "selection_duplicate"),
        (["q_unknown"], "selection_unknown"),
        (["q_2"], "selection_blocked"),
        ([1], "selection_invalid"),
        ("q_0", "selection_invalid"),
    ],
)
def test_invalid_subset_is_rejected_before_output_or_dispatch(frozen, ids, reason):
    with pytest.raises(Native16Invalid, match=reason):
        run(frozen, question_ids=ids)
    assert not frozen["output"].exists()
    assert not frozen["calls"]


def test_subset_cannot_reask_a_first_answer_in_another_campaign(frozen):
    run(frozen, question_ids=["q_1"])
    other = frozen["output"].with_name("other-subset")
    with pytest.raises(Native16Invalid, match="already_claimed"):
        subject.run_campaign(frozen["bundle"], other, question_ids=["q_1"])
    assert len(frozen["calls"]) == 1


def test_subset_rejects_unselected_question_evidence_before_dispatch(frozen):
    run(frozen, question_ids=["q_1"], max_calls=0)
    (frozen["output"] / "questions/q_0").mkdir(parents=True)
    with pytest.raises(Native16Invalid, match="unselected_question_evidence"):
        subject.verify_campaign(frozen["bundle"], frozen["output"])
    with pytest.raises(Native16Invalid, match="unselected_question_evidence"):
        run(frozen, resume=True)
    assert not frozen["calls"]


def test_mutated_subset_plan_does_not_expand_question_scope(frozen):
    run(frozen, question_ids=["q_1"], max_calls=0)
    path = frozen["output"] / "campaign.json"
    plan = read_json(path)
    plan["question_selection"]["question_ids"] = ["q_0", "q_1"]
    path.write_bytes(encoded(plan))
    with pytest.raises(Native16Invalid, match="source_or_implementation_changed"):
        subject.verify_campaign(frozen["bundle"], frozen["output"])
    assert not frozen["calls"]


@pytest.mark.parametrize(
    "answer,finish,extra,violation",
    [
        ("", "stop", {}, None),
        ("malformed answer", "length", {}, None),
        (
            None,
            "tool_calls",
            {
                "tool_calls": [
                    {
                        "id": "forbidden",
                        "type": "function",
                        "function": {"name": "move", "arguments": "{}"},
                    }
                ]
            },
            "tool_calls_forbidden",
        ),
        ([{"type": "text", "text": "bad"}], "stop", {}, "answer_content_type_invalid"),
    ],
)
def test_normal_first_answers_are_frozen_without_repair_or_retry(
    frozen, monkeypatch, answer, finish, extra, violation
):
    calls = []
    monkeypatch.setattr(
        transport,
        "transmit",
        lambda *a, **k: (calls.append(1) or response(answer, finish=finish, **extra)),
    )
    assert run(frozen)["normal_responses"] == 2
    records = subject.verify_campaign(frozen["bundle"], frozen["output"])["records"]
    assert records[0]["answer_text"] == (answer if isinstance(answer, str) else "")
    assert records[0]["response_violation"] == violation
    run(frozen, resume=True)
    assert len(calls) == 2


def test_uncertain_dispatch_never_reissued_and_resume_continues_next(
    frozen, monkeypatch
):
    calls = []

    def crash(*args, **kwargs):
        calls.append(1)
        raise KeyboardInterrupt()

    monkeypatch.setattr(transport, "transmit", crash)
    with pytest.raises(KeyboardInterrupt):
        run(frozen)
    assert len(calls) == 1
    result = subject.verify_campaign(frozen["bundle"], frozen["output"])
    assert result["metadata"]["status"] == "uncertain"
    assert result["records"][0]["capture_error"] == "uncertain_dispatch"
    monkeypatch.setattr(
        transport, "transmit", lambda *a, **k: (calls.append(1) or response())
    )
    assert run(frozen, resume=True)["model_calls_this_invocation"] == 1
    assert len(calls) == 2
    assert run(frozen, resume=True)["model_calls_this_invocation"] == 0


def test_partial_raw_retained_error_stops_and_resume_only_next(frozen, monkeypatch):
    partial = b'{"model":"fixture/model", "choices":['
    monkeypatch.setattr(
        transport,
        "transmit",
        lambda *a, **k: dict(
            raw=partial,
            http_status=200,
            response_format="json",
            complete=False,
            error="transport_interrupted",
        ),
    )
    assert run(frozen)["qa_dispatch_count"] == 1
    assert (frozen["output"] / "questions/q_0/response.raw").read_bytes() == partial
    monkeypatch.setattr(transport, "transmit", lambda *a, **k: response())
    assert run(frozen, resume=True)["model_calls_this_invocation"] == 1
    assert (
        subject.verify_campaign(frozen["bundle"], frozen["output"])["records"][0][
            "response_status"
        ]
        == "infra_error"
    )


def test_uncertain_sigkill_pending_evidence_is_preserved_and_not_root_sealed(
    frozen, monkeypatch
):
    calls = []

    def interrupted(*args, **kwargs):
        calls.append(1)
        path = frozen["output"] / "questions/q_0/.response.raw.999.pending"
        path.write_bytes(b"partial bytes before abrupt process termination")
        raise KeyboardInterrupt()

    monkeypatch.setattr(transport, "transmit", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run(frozen)
    pending = frozen["output"] / "questions/q_0/.response.raw.999.pending"
    original = pending.read_bytes()
    monkeypatch.setattr(
        transport, "transmit", lambda *a, **k: (calls.append(1) or response())
    )
    result = run(frozen, resume=True)
    assert result["status"] == "uncertain" and result["pending_questions"] == 0
    assert result["model_calls_this_invocation"] == 1
    assert pending.read_bytes() == original
    assert not (frozen["output"] / "EVIDENCE_MANIFEST.json").exists()
    assert (
        subject.verify_campaign(frozen["bundle"], frozen["output"])["metadata"][
            "status"
        ]
        == "uncertain"
    )
    assert run(frozen, resume=True)["model_calls_this_invocation"] == 0
    assert len(calls) == 2


@pytest.mark.parametrize(
    "raw",
    [
        b"{}",
        b'{"model":"fixture/model","choices":[]}',
        b'{"model":"fixture/model","choices":[{"index":0,"finish_reason":"stop","message":{"role":"user","content":"x"}}]}',
        encoded(
            dict(
                model="fixture/model",
                choices=[
                    dict(
                        index=3,
                        finish_reason="stop",
                        message=dict(role="assistant", content="x"),
                    )
                ],
            )
        ),
        b'{"model":"other","choices":[]}',
    ],
)
def test_invalid_provider_envelope_is_sealed_and_never_reasked(
    frozen, monkeypatch, raw
):
    calls = []
    monkeypatch.setattr(
        transport,
        "transmit",
        lambda *a, **k: (
            calls.append(1)
            or dict(
                raw=raw,
                http_status=200,
                response_format="json",
                complete=True,
                error=None,
            )
        ),
    )
    result = run(frozen)
    assert result["qa_dispatch_count"] == 1 and result["pending_questions"] == 1
    record = subject.verify_campaign(frozen["bundle"], frozen["output"])["records"][0]
    assert record["response_status"] == "infra_error"
    assert record["capture_error"] == "response_protocol_invalid"
    run(frozen, resume=True)
    assert len(calls) == 2


def test_new_output_cannot_reask_same_frozen_questions(frozen):
    run(frozen, max_calls=1)
    other = frozen["output"].with_name("other-campaign")
    with pytest.raises(Native16Invalid, match="already_claimed"):
        subject.run_campaign(frozen["bundle"], other)
    assert len(frozen["calls"]) == 1


def test_registry_removal_invalidates_dispatched_answer(frozen):
    run(frozen, max_calls=1)
    next((frozen["source"].parent / ".native16-qa-registry").glob("*.json")).unlink()
    with pytest.raises(Native16Invalid, match="registry_binding_missing"):
        subject.verify_campaign(frozen["bundle"], frozen["output"])


def test_lock_prevents_concurrent_resume(frozen):
    run(frozen, max_calls=0)
    with (frozen["output"] / ".lock").open("rb") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(Native16Invalid, match="already_running"):
            run(frozen, resume=True)
    assert not frozen["calls"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("base_url", "https://changed.invalid"),
        ("reasoning_effort", "low"),
        ("max_output_tokens", 1),
        ("provider", "scripted"),
    ],
)
def test_profile_or_identity_drift_rejected_before_output(frozen, field, value):
    run_path = frozen["source"] / "run.json"
    data = read_json(run_path)
    data["config"]["model"][field] = value
    run_path.write_bytes(encoded(data))
    with pytest.raises(Native16Invalid):
        run(frozen)
    assert not frozen["output"].exists() and not frozen["calls"]


def test_source_change_after_campaign_rejected(frozen):
    run(frozen, max_calls=1)
    path = frozen["source"] / "run.json"
    data = read_json(path)
    data["unrelated"] = "still source drift"
    path.write_bytes(encoded(data))
    with pytest.raises(Native16Invalid, match="source_or_implementation_changed"):
        run(frozen, resume=True)
    assert len(frozen["calls"]) == 1


def test_request_generation_drift_rejected_even_if_hash_rebound(frozen):
    path = frozen["bundle"] / "request0.json"
    body = read_json(path)
    body["reasoning_effort"] = "low"
    path.write_bytes(encoded(body))
    change_bundle(
        frozen, lambda data: data["questions"][0].update(request_sha256=file_sha(path))
    )
    with pytest.raises(Native16Invalid, match="request_generation_mismatch"):
        run(frozen)


def test_evidence_mutation_rejected(frozen):
    run(frozen, max_calls=1)
    (frozen["output"] / "questions/q_0/response.raw").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        subject.verify_campaign(frozen["bundle"], frozen["output"])


@pytest.mark.parametrize("escaped", [False, True])
def test_credential_echo_not_persisted_even_in_reasoning(frozen, monkeypatch, escaped):
    secret = "fake-protected-credential"
    value = response("answer", reasoning_content=secret)
    if escaped:
        value["raw"] = value["raw"].replace(
            secret.encode(), b"".join(f"\\u{ord(ch):04x}".encode() for ch in secret)
        )
    raw_hash = hashlib.sha256(value["raw"]).hexdigest()
    monkeypatch.setattr(transport, "transmit", lambda *a, **k: value)
    assert run(frozen)["qa_dispatch_count"] == 1
    record = read_json(frozen["output"] / "questions/q_0/response.json")
    assert record["error"] == "credential_echo" and record["raw_sha256"] == raw_hash
    assert not (frozen["output"] / "questions/q_0/response.raw").exists()
    for path in frozen["output"].rglob("*"):
        if path.is_file():
            assert secret.encode() not in path.read_bytes()
    assert (
        subject.verify_campaign(frozen["bundle"], frozen["output"])["records"][0][
            "response_status"
        ]
        == "infra_error"
    )


def test_credential_in_public_config_or_wire_prevents_persistence(frozen):
    path = frozen["bundle"] / "request0.json"
    data = read_json(path)
    data["messages"][0]["content"] = "fake-protected-credential"
    path.write_bytes(encoded(data))
    change_bundle(
        frozen, lambda data: data["questions"][0].update(request_sha256=file_sha(path))
    )
    with pytest.raises(Native16Invalid, match="credential_in_frozen"):
        run(frozen)
    assert not (frozen["output"] / "campaign.json").exists()
    assert not frozen["calls"]


def test_unsupported_capability_rejected_before_output(frozen, monkeypatch):
    monkeypatch.setattr(
        transport,
        "preflight_profile",
        lambda profile: dict(supported=False, error="test_unsupported"),
    )
    monkeypatch.setattr(
        subject, "api_key_for", lambda profile: pytest.fail("must not load key")
    )
    with pytest.raises(Native16Invalid, match="preflight_failed"):
        run(frozen)
    assert not frozen["output"].exists()


def test_qualified_codex_projection_is_saved_and_reverified(
    frozen, monkeypatch, tmp_path
):
    base = Path(__file__).resolve().parents[1]
    original = load_model_profile(base / "tests/fixtures/engine_profiles/codex-gpt-6.1-sol-xhigh.json")
    profile = ModelProfile(
        **dict(
            original.public(),
            codex=dict(
                original.codex,
                home=str(tmp_path / "codex-home"),
                catalog=str(base / "configs/models/codex-catalogs/gpt-6.1-sol.json"),
            ),
        )
    )
    public = profile.public()
    (frozen["source"] / "run.json").write_bytes(encoded({"config": {"model": public}}))
    identity = dict(
        provider=profile.provider,
        model=profile.model,
        endpoint="codex-app-server",
        reasoning_effort=profile.reasoning_effort,
        accepted_response_models=[profile.model],
        generation={
            k: public[k]
            for k in (
                "temperature",
                "max_output_tokens",
                "output_token_field",
                "replay_reasoning",
                "extra_body",
                "transport",
            )
        },
    )
    data = copy.deepcopy(frozen["data"])
    data.update(model_identity=identity, model_id=fingerprint(identity))
    for index in range(3):
        path = frozen["bundle"] / f"request{index}.json"
        body = dict(
            subject._generation(profile),
            tool_choice="none",
            parallel_tool_calls=False,
            tools=[],
            messages=[{"role": "user", "content": "question"}],
        )
        path.write_bytes(encoded(body))
        data["questions"][index]["request_sha256"] = file_sha(path)
    (frozen["bundle"] / "bundle.json").write_bytes(encoded(data))

    def transmit(profile, body, wire, credential, *, accepted_models):
        projection = transport.request_projection(profile, body, wire=wire)
        projection.update(
            app_server_started=True,
            model_calls=1,
            thread_start=dict(
                model=body["model"],
                cwd=str(tmp_path / "codex-home" / "work"),
                approvalPolicy="never",
                sandbox="read-only",
                baseInstructions=projection["base_instructions"],
                developerInstructions=None,
                dynamicTools=[],
                ephemeral=True,
                experimentalRawEvents=True,
            ),
            turn_start=dict(
                threadId="fake-thread", input=[], effort=profile.reasoning_effort
            ),
        )
        return dict(response(model=profile.model), projection=projection)

    monkeypatch.setattr(transport, "transmit", transmit)
    monkeypatch.setattr(subject, "api_key_for", lambda profile: None)
    assert run(frozen)["normal_responses"] == 2
    saved = read_json(frozen["output"] / "questions/q_0/response.json")
    assert saved["projection"]["dynamic_tools"] == []
    assert saved["projection"]["original_tool_choice"] == "none"
    assert (
        subject.verify_campaign(frozen["bundle"], frozen["output"])["metadata"][
            "status"
        ]
        == "complete"
    )


def test_scripted_smoke_can_only_verify_an_empty_process_ledger(frozen):
    data = frozen["data"]
    path = frozen["source"] / "run.json"
    run_data = read_json(path)
    run_data["config"]["model"].update(provider="scripted", name="scripted-smoke", model="scripted-smoke")
    path.write_bytes(encoded(run_data))
    data["model_identity"].update(provider="scripted", model="scripted-smoke")
    with pytest.raises(Native16Invalid, match="provider_not_qualified"):
        subject._profile(data)
    data["questions"] = []
    assert subject._profile(data)[0].provider == "scripted"
    data["model_identity"]["endpoint"] = "https://changed.invalid"
    with pytest.raises(Native16Invalid, match="identity_mismatch"):
        subject._profile(data)
    assert not frozen["calls"]
