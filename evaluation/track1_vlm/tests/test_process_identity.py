"""Own-rollout gates use only sealed identity evidence; no real API is called."""

import pytest

from agentbench.process_campaign import (
    ProcessCampaignInvalid,
    run_process_campaign,
    score_process_campaign,
)
from agentbench.process_identity import (
    ProcessIdentityInvalid,
    ProcessIdentityVerifier,
    resolve_process_rollout_identity,
)
from agentbench.storage import (
    file_sha,
    fingerprint,
    read_json,
    seal_directory,
    write_new,
)
from test_process_campaign import FakeTransport, configuration, probe, reply


def source_episode(
    tmp_path, *, result_changes=None, worker_changes=None, fingerprint_value=None
):
    root = tmp_path / "source"
    config = configuration(tmp_path)
    result = {
        "schema": "agentbench.episode-result.v2",
        "task_name": "insert_tubes",
        "layout_id": 1,
        "episode_id": "episode-1",
        "mode": "live",
        "actual_online_episode": True,
        "execution": {"status": "completed", "native_control_steps": 2},
        **(result_changes or {}),
    }
    worker = {
        "model": config["model"],
        "provider": "local-openai",
        "endpoint": config["endpoint"],
        "accepted_response_models": config["accepted_response_models"],
        "candidate_config_sha256": fingerprint(config),
        "configured_generation_parameters": {"max_tokens": 8192, "temperature": 1},
        "pilot_only": False,
        "flow_smoke_single_action": False,
        **(worker_changes or {}),
    }
    response = {"model": "fixture/alias", "id": "source-r1"}
    if fingerprint_value is not None:
        response["system_fingerprint"] = fingerprint_value
    write_new(root / "result.json", result)
    write_new(root / "controller/minimax_workspace/worker.json", worker)
    write_new(
        root / "controller/minimax_workspace/model_00000_response.json",
        {
            "response": response,
            "transport": {
                "request_model": config["model"],
                "response_model": response["model"],
                "response_sha256": "a" * 64,
                "transport_attempts": 1,
            },
        },
    )
    write_new(root / "private/secret.json", {"answer": "PRIVATE_TRUTH_AND_FUTURE"})
    seal_directory(root)
    identity = resolve_process_rollout_identity(root)
    return root, {
        "task_name": result["task_name"],
        "layout_id": result["layout_id"],
        "episode_id": result["episode_id"],
        "episode": str(root),
        "source_manifest_sha256": identity["source_manifest_sha256"],
        "rollout_identity": identity,
    }


def test_identity_is_hash_bound_small_and_free_of_private_contents(tmp_path):
    root, source = source_episode(tmp_path)
    resolved = source["rollout_identity"]
    assert resolved["trajectory_kind"] == "live_candidate_rollout"
    assert resolved["candidate_identity"]["accepted_response_models"] == [
        "fixture/alias",
        "fixture/model",
    ]
    assert resolved["episode_result"]["sha256"] == file_sha(root / "result.json")
    assert resolved["controller_config_sha256"] == fingerprint(configuration(tmp_path))
    assert "PRIVATE_TRUTH_AND_FUTURE" not in str(resolved)
    assert resolved["immutable_snapshot_verified"] is False
    assert resolve_process_rollout_identity(root, verify_seal=False) == resolved


@pytest.mark.parametrize(
    "changes",
    [
        {"mode": "initialize-only", "actual_online_episode": False},
        {"mode": "offline"},
        {"actual_online_episode": False},
        {"diagnostic_only": True},
        {"validation_fixture": True},
        {"execution": {"diagnostic_only": True}},
        {"execution": {"pilot_native_control_budget": 50}},
    ],
)
def test_diagnostic_or_offline_sources_fail_formal_before_output_and_api(
    tmp_path, changes
):
    _, source = source_episode(tmp_path, result_changes=changes)
    p = probe(tmp_path, source_extras=source)
    cfg = configuration(tmp_path)
    transport = FakeTransport(cfg, [reply("unused")])
    output = tmp_path / "answers"
    with pytest.raises(ProcessCampaignInvalid, match="live_candidate_rollout"):
        run_process_campaign([p], output, cfg, transport=transport)
    assert not output.exists() and not transport.calls


@pytest.mark.parametrize("flag", ["pilot_only", "flow_smoke_single_action"])
def test_controller_smoke_flags_permanently_diagnostic(tmp_path, flag):
    _, source = source_episode(tmp_path, worker_changes={flag: True})
    p = probe(tmp_path, source_extras=source)
    cfg = configuration(tmp_path)
    transport = FakeTransport(cfg, [reply('{"current_stage":"S0"}')])
    output = tmp_path / "answers"
    with pytest.raises(ProcessCampaignInvalid, match="live_candidate_rollout"):
        run_process_campaign([p], output, cfg, transport=transport)
    result = run_process_campaign(
        [p], output, cfg, transport=transport, diagnostic=True
    )
    assert result["diagnostic_only"] is True
    assert result["leaderboard_eligible"] is False
    saved = read_json(next((output / "jobs").iterdir()) / "first_response.json")
    assert saved["diagnostic_only"] is True and saved["leaderboard_eligible"] is False
    scored = score_process_campaign(output, tmp_path / "scores")
    assert scored["score_scope"] == "diagnostic_deferred_observer_not_leaderboard"
    assert scored["leaderboard_eligible"] is False
    assert scored["items"][0]["leaderboard_eligible"] is False
    with pytest.raises(ProcessCampaignInvalid):
        run_process_campaign([p], output, cfg, transport=transport, resume=True)
    assert len(transport.calls) == 1


@pytest.mark.parametrize(
    "change",
    [
        {"model": "other-model"},
        {
            "provider": "gateway-chat-completions",
            "endpoint": "https://fixture.invalid/v1/chat/completions",
        },
        {"endpoint": "http://127.0.0.1:18888/v1/chat/completions"},
        {"accepted_response_models": ["fixture/model"]},
        {"model_revision": "different-snapshot"},
    ],
)
def test_core_candidate_identity_mismatch_is_zero_call(tmp_path, change):
    _, source = source_episode(tmp_path)
    p = probe(tmp_path, source_extras=source)
    cfg = {**configuration(tmp_path), **change}
    with pytest.raises(ProcessCampaignInvalid, match="own_rollout_candidate"):
        run_process_campaign([p], tmp_path / "answers", cfg, max_calls=0)
    assert not (tmp_path / "answers").exists()


def test_generation_settings_differ_but_route_alias_set_and_version_match(tmp_path):
    _, source = source_episode(tmp_path)
    p = probe(tmp_path, source_extras=source)
    cfg = configuration(tmp_path)
    cfg["accepted_response_models"].reverse()
    cfg.update(max_tokens=256, temperature=0.3)
    result = run_process_campaign([p], tmp_path / "answers", cfg, max_calls=0)
    assert result["leaderboard_eligible"] is True
    frozen = read_json(tmp_path / "answers/campaign.json")
    assert frozen["model_config"]["max_tokens"] == 256
    assert source["rollout_identity"]["controller_generation_sha256"] != fingerprint(
        {"max_tokens": 256, "temperature": 0.3}
    )


def test_frozen_candidate_version_is_checked_without_reading_later_config_path(
    tmp_path,
):
    cfg = configuration(tmp_path)
    receipt = {
        "schema": "agentbench.candidate-identity.v1",
        "model": cfg["model"],
        "provider": cfg["provider"],
        "endpoint": cfg["endpoint"],
        "accepted_response_models": cfg["accepted_response_models"],
        "version": {"model_snapshot": "snapshot-20261014"},
    }
    _, source = source_episode(
        tmp_path, worker_changes={"candidate_identity_receipt": receipt}
    )
    verifier = ProcessIdentityVerifier({**cfg, "model_snapshot": "snapshot-20261014"})
    assert verifier.verify(source)["leaderboard_eligible"] is True
    with pytest.raises(ProcessIdentityInvalid, match="own_rollout_candidate"):
        ProcessIdentityVerifier(cfg).verify(source)


def test_source_hash_and_copied_identity_cannot_be_forged(tmp_path):
    _, source = source_episode(tmp_path)
    verifier = ProcessIdentityVerifier(configuration(tmp_path))
    for key, value in (
        ("source_manifest_sha256", "c" * 64),
        ("rollout_identity", {}),
        ("layout_id", 2),
    ):
        with pytest.raises(ProcessIdentityInvalid):
            verifier.verify({**source, key: value})


def test_missing_source_or_unsealed_controller_is_not_formal(tmp_path):
    cfg = configuration(tmp_path)
    with pytest.raises(ProcessIdentityInvalid, match="source_episode_required"):
        ProcessIdentityVerifier(cfg).verify({})
    assert (
        ProcessIdentityVerifier(cfg, diagnostic=True).verify({})["leaderboard_eligible"]
        is False
    )
    root, _ = source_episode(tmp_path)
    (root / "controller/minimax_workspace/worker.json").write_text("{}")
    with pytest.raises(ProcessIdentityInvalid):
        resolve_process_rollout_identity(root, verify_seal=False)


def test_one_full_seal_per_invocation_and_critical_file_recheck(tmp_path, monkeypatch):
    import agentbench.process_identity as module

    root, source = source_episode(tmp_path)
    original = module.verify_directory
    calls = []

    def counted(path):
        calls.append(path)
        return original(path)

    monkeypatch.setattr(module, "verify_directory", counted)
    verifier = ProcessIdentityVerifier(configuration(tmp_path))
    for _ in range(18):
        verifier.verify(source)
    assert calls == [root]
    worker = root / source["rollout_identity"]["controller_worker"]["path"]
    worker.write_text("{}")
    with pytest.raises(ProcessIdentityInvalid, match="identity_changed"):
        verifier.verify(source)
    assert calls == [root]
    with pytest.raises(ProcessIdentityInvalid):
        ProcessIdentityVerifier(configuration(tmp_path)).verify(source)
    assert calls == [root, root]


@pytest.mark.parametrize("value", ["new-fp", None, "same-fp"])
def test_available_fingerprint_drift_keeps_first_answer_and_stops_queue(
    tmp_path, value
):
    _, source = source_episode(tmp_path, fingerprint_value="same-fp")
    probes = [
        probe(tmp_path, source_extras=source),
        probe(tmp_path, "C3A", source_extras=source),
    ]
    cfg = configuration(tmp_path)
    extra = {} if value is None else {"system_fingerprint": value}
    transport = FakeTransport(
        cfg,
        [
            reply('{"current_stage":"S0"}', **extra),
            reply('{"next_action":"A"}', **extra),
        ],
    )
    output = tmp_path / "answers"
    result = run_process_campaign(probes, output, cfg, transport=transport)
    if value == "new-fp":
        assert (
            len(transport.calls) == 1 and result["status"] == "infrastructure_missing"
        )
        assert result["leaderboard_eligible"] is False
        saved = read_json(next((output / "jobs").iterdir()) / "first_response.json")
        assert saved["answer_text"] == '{"current_stage":"S0"}'
        assert saved["system_fingerprint"] == "new-fp"
        assert saved["reason"] == "rollout_model_identity_mismatch"
        assert saved["leaderboard_eligible"] is False
        again = run_process_campaign(
            probes, output, cfg, transport=transport, resume=True
        )
        assert again["new_calls"] == 0 and len(transport.calls) == 1
        scored = score_process_campaign(output, tmp_path / "scores")
        assert scored["metrics"]["StageAcc"] is None
        assert scored["leaderboard_eligible"] is False
    else:
        assert result["status"] == "complete" and len(transport.calls) == 2


def test_actual_response_model_must_match_observed_controller_model(tmp_path):
    _, source = source_episode(tmp_path)
    p = probe(tmp_path, source_extras=source)
    cfg = configuration(tmp_path)
    result = run_process_campaign(
        [p],
        tmp_path / "answers",
        cfg,
        transport=FakeTransport(
            cfg, [reply('{"current_stage":"S0"}', model="fixture/model")]
        ),
    )
    assert result["status"] == "infrastructure_missing"
    saved = read_json(
        next((tmp_path / "answers/jobs").iterdir()) / "first_response.json"
    )
    assert saved["response_model"] == "fixture/model" and saved["answer_text"]
    assert saved["reason"] == "rollout_model_identity_mismatch"


def test_formal_outputs_cannot_modify_sealed_source_episode(tmp_path):
    root, source = source_episode(tmp_path)
    p = probe(tmp_path, source_extras=source)
    cfg = configuration(tmp_path)
    before = file_sha(root / "EVIDENCE_MANIFEST.json")
    with pytest.raises(ProcessCampaignInvalid, match="outside_rollout_sources"):
        run_process_campaign([p], root / "answers", cfg, max_calls=0)
    assert file_sha(root / "EVIDENCE_MANIFEST.json") == before
    assert not (root / "answers").exists()
    run_process_campaign([p], tmp_path / "answers", cfg, max_calls=0)
    with pytest.raises(ProcessCampaignInvalid, match="outside_rollout_sources"):
        score_process_campaign(tmp_path / "answers", root / "scores")
    assert not (root / "scores").exists()


def test_source_identity_deletion_during_call_preserves_first_response(tmp_path):
    root, source = source_episode(tmp_path)
    p = probe(tmp_path, source_extras=source)
    cfg = configuration(tmp_path)

    class DeletingTransport(FakeTransport):
        def complete(self, body):
            result = super().complete(body)
            (root / "controller/minimax_workspace/worker.json").unlink()
            return result

    transport = DeletingTransport(cfg, [reply('{"current_stage":"S0"}')])
    output = tmp_path / "answers"
    result = run_process_campaign([p], output, cfg, transport=transport)
    assert result["status"] == "infrastructure_missing" and len(transport.calls) == 1
    saved = read_json(next((output / "jobs").iterdir()) / "first_response.json")
    assert saved["answer_text"] == '{"current_stage":"S0"}'
    assert saved["reason"] == "rollout_model_identity_mismatch"


def test_legacy_sealed_answers_can_only_rescore_as_diagnostic(tmp_path):
    p = probe(tmp_path)
    cfg = configuration(tmp_path)
    output = tmp_path / "answers"
    run_process_campaign(
        [p],
        output,
        cfg,
        transport=FakeTransport(cfg, [reply('{"current_stage":"S0"}')]),
    )
    (output / "EVIDENCE_MANIFEST.json").unlink()
    campaign = read_json(output / "campaign.json")
    for key in (
        "diagnostic_only",
        "leaderboard_eligible",
        "score_scope",
        "rollout_identities",
        "trajectory_policy",
    ):
        campaign.pop(key)
    (output / "campaign.json").unlink()
    write_new(output / "campaign.json", campaign)
    for job in (output / "jobs").iterdir():
        (job / "EVIDENCE_MANIFEST.json").unlink()
        for name in ("request.json", "dispatch.json", "first_response.json"):
            value = read_json(job / name)
            value.pop("diagnostic_only")
            value.pop("leaderboard_eligible")
            (job / name).unlink()
            write_new(job / name, value)
        seal_directory(job)
    seal_directory(output)
    manifest_before = file_sha(output / "EVIDENCE_MANIFEST.json")
    scored = score_process_campaign(output, tmp_path / "scores")
    assert scored["metrics"]["StageAcc"] == 1
    assert scored["diagnostic_only"] is True and scored["leaderboard_eligible"] is False
    assert file_sha(output / "EVIDENCE_MANIFEST.json") == manifest_before
    with pytest.raises(ProcessCampaignInvalid, match="configuration_or_source_changed"):
        run_process_campaign([p], output, cfg, resume=True, max_calls=0)


def test_legacy_probe_without_rollout_receipt_requires_explicit_diagnostic(tmp_path):
    p = probe(tmp_path)
    source_path = p / "private/source.json"
    source = read_json(source_path)
    source.pop("rollout_identity")
    (p / "EVIDENCE_MANIFEST.json").unlink()
    source_path.unlink()
    write_new(source_path, source)
    seal_directory(p)
    cfg = configuration(tmp_path)
    with pytest.raises(ProcessCampaignInvalid, match="rollout_identity_mismatch"):
        run_process_campaign([p], tmp_path / "formal", cfg, max_calls=0)
    result = run_process_campaign(
        [p], tmp_path / "diagnostic", cfg, max_calls=0, diagnostic=True
    )
    assert result["diagnostic_only"] is True and result["leaderboard_eligible"] is False
