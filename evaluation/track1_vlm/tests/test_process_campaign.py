"""One-shot process inference and independently sealed score derivatives."""

import copy
import hashlib
import json

import pytest
from PIL import Image

from agentbench.gateway import GatewayChatTransport, GatewayFailure
from agentbench.process_campaign import (
    ProcessCampaignInvalid,
    messages_for_process,
    run_process_campaign,
    score_process_campaign,
)
from agentbench.process_questions import (
    build_c2_question,
    build_c3a_question,
    build_c3b_question,
)
from agentbench.process_identity import resolve_process_rollout_identity
from agentbench.process_probes import POLICY_SHA256 as _PROBE_POLICY_SHA256
from agentbench.process_semantics import load_task_spec as _load_task_spec
from agentbench.storage import fingerprint as _fingerprint
from agentbench.storage import seal_directory as _seal_directory
from agentbench.storage import (
    file_sha,
    read_json,
    seal_directory,
    verify_directory,
    write_new,
)


def configuration(tmp_path):
    return {
        "provider": "local-openai",
        "endpoint": "http://127.0.0.1:18435/v1/chat/completions",
        "model": "fixture/model",
        "accepted_response_models": ["fixture/model", "fixture/alias"],
        "account_lock": str(tmp_path / "account.lock"),
        "min_start_interval_seconds": 0,
        "max_tokens": 128,
        "temperature": 0,
        "retry_count": 0,
    }


def probe(
    tmp_path,
    kind="C2",
    *,
    checkpoint="q001",
    layout=1,
    stage="S0",
    parameter_schema=None,
    reference_parameter=None,
    cutoff=0,
    source_extras=None,
):
    root = tmp_path / f"probe-{kind}-{checkpoint}-{layout}"
    images = []
    for camera in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
        path = root / "public/images" / f"{camera}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (2, 2), (10, 20, 30)).save(path)
        images.append(
            {"camera": camera, "path": "images/" + path.name, "sha256": file_sha(path)}
        )
    prefix = {
        "schema": "agentbench.process-prefix.v1",
        "task_name": "insert_tubes",
        "episode_id": f"episode-{layout}",
        "cutoff_step": cutoff,
        "instruction": "Insert the tubes.",
        "history_policy": "native_observer_prefix",
        "frames": [
            {
                "step_id": 0,
                "clock": {"native_control_dt": 0.04, "nominal_time_seconds": 0},
                "measurements": {
                    "coordinate_frame": "environment_origin",
                    "position_unit": "m",
                    "cameras": {},
                    "robot_measured_state": {},
                    "table_plane": None,
                },
                "images": images,
            }
        ],
        "actions": [],
    }
    template = prefix["frames"][0]
    prefix["frames"] = [copy.deepcopy(template) for _ in range(cutoff + 1)]
    for step, frame in enumerate(prefix["frames"]):
        frame["step_id"] = step
        frame["clock"]["nominal_time_seconds"] = step * 0.04
    prefix["actions"] = [
        {"step_id": step, "executed_action": [0.0] * 14}
        for step in range(1, cutoff + 1)
    ]
    if kind == "C2":
        question = build_c2_question(
            prefix,
            checkpoint,
            [
                {"stage_id": "S0", "description": "Approach a tube."},
                {"stage_id": "S1", "description": "Insert a tube."},
            ],
        )
        reference = {
            "question_type": kind,
            "correct_stage_id": stage,
            "stage_ids": ["S0", "S1"],
        }
    elif kind == "C3A":
        question = build_c3a_question(
            prefix,
            checkpoint,
            [
                {
                    "action_id": identifier,
                    "description": f"Insert tube {i}.",
                    "skill": "INSERT",
                    "object": f"tube_{i}",
                    "parameter": {"target": "rack_1"},
                }
                for i, identifier in enumerate("ABCD", 1)
            ],
            public_objects=[
                {"object_id": f"tube_{i}", "description": f"Visible tube {i}."}
                for i in range(1, 5)
            ],
        )
        reference = {"question_type": kind, "legal_action_ids": ["A", "C"]}
    else:
        question = build_c3b_question(
            prefix,
            checkpoint,
            [
                {
                    "skill": "INSERT",
                    "description": "Insert a tube.",
                    "object_mode": "required",
                    "parameter_schema": (
                        parameter_schema
                        if parameter_schema is not None
                        else {
                            "type": "object",
                            "properties": {"target": {"const": "rack_1"}},
                            "required": ["target"],
                            "additionalProperties": False,
                        }
                    ),
                },
            ],
            [{"object_id": "tube_1", "description": "The visible tube."}],
        )
        reference = {
            "question_type": kind,
            "references": [
                {
                    "skill": "INSERT",
                    "object": "tube_1",
                    "parameter": (
                        reference_parameter
                        if reference_parameter is not None
                        else {"target": "rack_1"}
                    ),
                }
            ],
            "partial_credit": [],
        }
    episode = tmp_path / f"source-episode-{layout}"
    if not episode.exists():
        cfg = configuration(tmp_path)
        write_new(
            episode / "result.json",
            {
                "schema": "agentbench.episode-result.v2",
                "task_name": "insert_tubes",
                "episode_id": prefix["episode_id"],
                "layout_id": layout,
                "mode": "live",
                "actual_online_episode": True,
                "execution": {"status": "completed", "diagnostic_only": False},
            },
        )
        write_new(
            episode / "controller/minimax_workspace/worker.json",
            {
                "model": cfg["model"],
                "provider": cfg["provider"],
                "endpoint": cfg["endpoint"],
                "accepted_response_models": cfg["accepted_response_models"],
                "configured_generation_parameters": {"max_tokens": 4096},
                "pilot_only": False,
                "flow_smoke_single_action": False,
            },
        )
        write_new(
            episode / "controller/minimax_workspace/model_00000_response.json",
            {
                "response": {"model": "fixture/alias", "id": "controller-r1"},
                "transport": {"transport_attempts": 1, "response_sha256": "b" * 64},
            },
        )
        seal_directory(episode)
    rollout_identity = resolve_process_rollout_identity(episode)
    write_new(root / "public/question.json", question)
    write_new(root / "private/reference.json", reference)
    write_new(
        root / "private/source.json",
        {
            "task_name": "insert_tubes",
            "layout_id": layout,
            "episode_id": prefix["episode_id"],
            "cutoff_step": cutoff,
            "episode": str(episode),
            "source_manifest_sha256": rollout_identity["source_manifest_sha256"],
            "rollout_identity": rollout_identity,
            "private_future": "never pass this to the model",
            **(source_extras or {}),
        },
    )
    seal_directory(root)
    return root


class FakeTransport:
    def __init__(self, cfg, results):
        self.config = copy.deepcopy(cfg)
        self.preparer = GatewayChatTransport(cfg, None)
        self.results = list(results)
        self.calls = []

    def prepare_payload(self, body):
        return self.preparer.prepare_payload(body)

    def complete(self, body):
        self.calls.append(copy.deepcopy(body))
        result = self.results.pop(0)
        if isinstance(result, BaseException):
            raise result
        wire = json.dumps(
            self.prepare_payload(body),
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode()
        return copy.deepcopy(result), {
            "payload_sha256": hashlib.sha256(wire).hexdigest(),
            "response_sha256": hashlib.sha256(json.dumps(result).encode()).hexdigest(),
            "transport_attempts": 1,
            "http_status": 200,
            "request_model": self.config["model"],
            "response_model": result["model"],
        }


def reply(text, **extra):
    return {
        "id": "response-123",
        "model": "fixture/alias",
        "choices": [
            {"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}
        ],
        "usage": {"prompt_tokens": 20, "completion_tokens": 3, "total_tokens": 23},
        **extra,
    }


def test_fresh_public_requests_first_response_and_idempotent_resume(tmp_path):
    probes = [probe(tmp_path), probe(tmp_path, "C3B")]
    cfg = configuration(tmp_path)
    transport = FakeTransport(
        cfg,
        [
            reply('{"current_stage":"S0"}'),
            reply(
                '{"skill":"INSERT","object":"tube_1","parameter":{"target":"rack_1"}}'
            ),
        ],
    )
    root = tmp_path / "answers"
    result = run_process_campaign(probes, root, cfg, transport=transport)
    assert result["status"] == "complete" and result["new_calls"] == 2
    assert len(transport.calls) == 2
    for call in transport.calls:
        assert [m["role"] for m in call["messages"]] == ["system", "user"]
        assert "private_future" not in json.dumps(call)
        assert "never pass" not in json.dumps(call)
    assert 'current_stage":"S0' not in json.dumps(transport.calls[1])
    manifests = {
        p.name: file_sha(p / "EVIDENCE_MANIFEST.json")
        for p in (root / "jobs").iterdir()
    }
    for job in (root / "jobs").iterdir():
        verify_directory(job)
        saved = read_json(job / "first_response.json")
        assert saved["response_id"] == "response-123"
        assert saved["response_model"] == "fixture/alias"
        assert saved["usage"]["total_tokens"] == 23
        assert file_sha(job / "request.body.json") == saved["request_sha256"]
    again = run_process_campaign(probes, root, cfg, transport=transport, resume=True)
    assert again["new_calls"] == 0 and len(transport.calls) == 2
    assert manifests == {
        p.name: file_sha(p / "EVIDENCE_MANIFEST.json")
        for p in (root / "jobs").iterdir()
    }


def test_errors_null_and_stop_queue_also_on_resume(tmp_path):
    probes = [probe(tmp_path), probe(tmp_path, "C3B")]
    cfg = configuration(tmp_path)
    transport = FakeTransport(cfg, [GatewayFailure("http_429"), reply("unused")])
    root = tmp_path / "answers"
    result = run_process_campaign(probes, root, cfg, transport=transport)
    assert result["status"] == "infrastructure_missing" and len(transport.calls) == 1
    again = run_process_campaign(probes, root, cfg, transport=transport, resume=True)
    assert again["new_calls"] == 0 and len(transport.calls) == 1
    scored = score_process_campaign(root, tmp_path / "scores")
    assert scored["metrics"]["StageAcc"] is None
    assert all(row["score"] is None for row in scored["items"])
    assert scored["coverage"]["infrastructure_missing"] == 1
    assert scored["coverage"]["not_called"] == 1


def test_uncertain_dispatch_never_reanswers(tmp_path):
    p = probe(tmp_path)
    cfg = configuration(tmp_path)
    transport = FakeTransport(cfg, [KeyboardInterrupt(), reply("unused")])
    root = tmp_path / "answers"
    with pytest.raises(KeyboardInterrupt):
        run_process_campaign([p], root, cfg, transport=transport)
    result = run_process_campaign([p], root, cfg, transport=transport, resume=True)
    assert result["status"] == "infrastructure_missing" and len(transport.calls) == 1
    row = read_json(next((root / "jobs").iterdir()) / "first_response.json")
    assert row["reason"] == "completion_outcome_uncertain"


def test_preflight_max_calls_zero_freezes_inputs_without_transport(tmp_path):
    p = probe(tmp_path)
    root = tmp_path / "answers"
    result = run_process_campaign([p], root, configuration(tmp_path), max_calls=0)
    assert result["status"] == "pending" and result["new_calls"] == 0
    assert not (root / "jobs").exists()
    assert (root / "campaign.json").is_file()


def test_invalid_normal_answer_is_zero_and_scores_are_separate(tmp_path):
    p = probe(tmp_path)
    cfg = configuration(tmp_path)
    root = tmp_path / "answers"
    run_process_campaign(
        [p], root, cfg, transport=FakeTransport(cfg, [reply("not JSON")])
    )
    before = file_sha(root / "EVIDENCE_MANIFEST.json")
    scored = score_process_campaign(root, tmp_path / "scores")
    assert scored["metrics"]["StageAcc"] == 0
    assert scored["coverage"]["answered"] == 1
    verify_directory(tmp_path / "scores")
    assert file_sha(root / "EVIDENCE_MANIFEST.json") == before
    with pytest.raises(ProcessCampaignInvalid):
        score_process_campaign(root, root / "new-scores")


def test_changed_probe_or_config_fails_before_more_calls(tmp_path):
    p = probe(tmp_path)
    cfg = configuration(tmp_path)
    root = tmp_path / "answers"
    run_process_campaign([p], root, cfg, max_calls=0)
    transport = FakeTransport(cfg, [reply("unused")])
    with pytest.raises(ProcessCampaignInvalid):
        run_process_campaign(
            [p], root, dict(cfg, temperature=0.5), transport=transport, resume=True
        )
    assert transport.calls == []
    image = next((p / "public/images").iterdir())
    image.write_bytes(b"changed")
    with pytest.raises(ProcessCampaignInvalid):
        run_process_campaign([p], root, cfg, transport=transport, resume=True)
    assert transport.calls == []


def test_public_unknown_fields_cannot_leak_even_with_rehashed_question(tmp_path):
    p = probe(tmp_path)
    question = read_json(p / "public/question.json")
    question["reference"] = {"correct_stage_id": "S0"}
    with pytest.raises(ProcessCampaignInvalid):
        messages_for_process(question, p / "public")


def test_reasoning_is_not_persisted(tmp_path):
    p = probe(tmp_path)
    cfg = configuration(tmp_path)
    obj = reply('<think>HIDDEN_THOUGHT</think>{"current_stage":"S0"}')
    obj["choices"][0]["message"]["reasoning_content"] = "HIDDEN_FIELD"
    root = tmp_path / "answers"
    run_process_campaign([p], root, cfg, transport=FakeTransport(cfg, [obj]))
    row = read_json(next((root / "jobs").iterdir()) / "first_response.json")
    assert row["answer_text"] == '{"current_stage":"S0"}'
    assert "HIDDEN" not in json.dumps(row)
    assert row["raw_response_policy"] == "public_final_fields_only"


def test_request_wire_mismatch_is_infrastructure_not_model_zero(tmp_path):
    p = probe(tmp_path)
    cfg = configuration(tmp_path)
    transport = FakeTransport(cfg, [reply('{"current_stage":"S0"}')])
    complete = transport.complete

    def mismatch(body):
        obj, evidence = complete(body)
        evidence["payload_sha256"] = "0" * 64
        return obj, evidence

    transport.complete = mismatch
    root = tmp_path / "answers"
    run_process_campaign([p], root, cfg, transport=transport)
    result = score_process_campaign(root, tmp_path / "scores")
    assert result["items"][0]["score"] is None
    assert result["items"][0]["reason"] == "request_wire_mismatch"


def test_duplicate_probes_and_inline_credentials_rejected(tmp_path):
    p = probe(tmp_path)
    cfg = configuration(tmp_path)
    with pytest.raises(ProcessCampaignInvalid):
        run_process_campaign([p, p], tmp_path / "answers", cfg, max_calls=0)
    with pytest.raises(ProcessCampaignInvalid):
        run_process_campaign(
            [p], tmp_path / "answers", dict(cfg, api_key="PRIVATE_KEY"), max_calls=0
        )


@pytest.mark.parametrize(
    "content", (None, "", '{"current_stage":', {"current_stage": "S0"})
)
def test_missing_and_invalid_model_final_is_zero_not_infrastructure(tmp_path, content):
    p = probe(tmp_path)
    cfg = configuration(tmp_path)
    root = tmp_path / "answers"
    run_process_campaign([p], root, cfg, transport=FakeTransport(cfg, [reply(content)]))
    scored = score_process_campaign(root, tmp_path / "scores")
    assert scored["items"][0]["score"] == 0
    assert scored["items"][0]["answer_status"] == "normal"


@pytest.mark.parametrize(
    "text",
    (
        '{"skill":"INSERT","object":"tube_1","parameter":{"target":"rack_1","extra":1}}',
        '{"skill":"INSERT","object":"tube_1","parameter":{"target":1}}',
        '{"skill":"INSERT","object":"unknown_tube","parameter":{"target":"rack_1"}}',
        '{"skill":"UNKNOWN","object":"tube_1","parameter":{"target":"rack_1"}}',
    ),
)
def test_c3b_public_closed_schema_violation_has_zero_and_format_failure(tmp_path, text):
    p = probe(tmp_path, "C3B")
    cfg = configuration(tmp_path)
    root = tmp_path / "answers"
    run_process_campaign([p], root, cfg, transport=FakeTransport(cfg, [reply(text)]))
    item = score_process_campaign(root, tmp_path / "scores")["items"][0]
    assert item["score"] == 0 and item["format_compliant"] is False
    assert item["reason"] == "answer_outside_public_operator_schema"


def test_task_layout_macro_does_not_overweight_more_checkpoints(tmp_path):
    probes = [
        probe(tmp_path, checkpoint="q001", layout=1),
        probe(tmp_path, checkpoint="q002", layout=1),
        probe(tmp_path, layout=2),
    ]
    cfg = configuration(tmp_path)
    transport = FakeTransport(
        cfg,
        [
            reply('{"current_stage":"S0"}'),
            reply('{"current_stage":"S0"}'),
            reply('{"current_stage":"S1"}'),
        ],
    )
    root = tmp_path / "answers"
    run_process_campaign(probes, root, cfg, transport=transport)
    result = score_process_campaign(root, tmp_path / "scores")
    assert result["metrics"]["StageAcc"] == pytest.approx(2 / 3)
    assert result["task_layout_macro"]["StageAcc"] == 0.5
    assert result["task_macro"]["StageAcc"] == 0.5
    assert (
        result["metrics"]["MacroF1"] == 0.4
    )  # S1 has predicted support and no positive reference
    assert result["coverage_by_question_type"]["C2"]["scored_coverage"] == 1
    assert result["coverage_by_question_type"]["C3B"]["scored_coverage"] is None


def test_partial_limit_resume_calls_only_remaining_jobs(tmp_path):
    probes = [probe(tmp_path), probe(tmp_path, "C3B")]
    cfg = configuration(tmp_path)
    transport = FakeTransport(
        cfg,
        [
            reply('{"current_stage":"S0"}'),
            reply(
                '{"skill":"INSERT","object":"tube_1","parameter":{"target":"rack_1"}}'
            ),
        ],
    )
    root = tmp_path / "answers"
    assert (
        run_process_campaign(probes, root, cfg, transport=transport, max_calls=1)[
            "status"
        ]
        == "pending"
    )
    partial = score_process_campaign(root, tmp_path / "partial-scores")
    assert partial["coverage"]["answer_coverage"] == 0.5
    partial_manifest = file_sha(tmp_path / "partial-scores/EVIDENCE_MANIFEST.json")
    assert (
        run_process_campaign(probes, root, cfg, transport=transport, resume=True)[
            "new_calls"
        ]
        == 1
    )
    assert len(transport.calls) == 2
    assert (
        file_sha(tmp_path / "partial-scores/EVIDENCE_MANIFEST.json") == partial_manifest
    )
    complete = score_process_campaign(root, tmp_path / "complete-scores")
    assert complete["coverage"]["answer_coverage"] == 1
    assert complete["metrics"]["SSCS"] == 1


def test_saved_response_before_seal_resumes_without_call(tmp_path, monkeypatch):
    import agentbench.process_campaign as module

    p = probe(tmp_path)
    cfg = configuration(tmp_path)
    transport = FakeTransport(cfg, [reply('{"current_stage":"S0"}')])
    root = tmp_path / "answers"
    original = module.seal_directory

    def crash(path):
        if path.parent.name == "jobs":
            raise KeyboardInterrupt()
        return original(path)

    monkeypatch.setattr(module, "seal_directory", crash)
    with pytest.raises(KeyboardInterrupt):
        run_process_campaign([p], root, cfg, transport=transport)
    assert (next((root / "jobs").iterdir()) / "first_response.json").is_file()
    monkeypatch.setattr(module, "seal_directory", original)
    result = run_process_campaign([p], root, cfg, transport=transport, resume=True)
    assert result["new_calls"] == 0 and len(transport.calls) == 1


def test_terminal_result_before_campaign_seal_resumes_without_call(
    tmp_path, monkeypatch
):
    import agentbench.process_campaign as module

    p = probe(tmp_path)
    cfg = configuration(tmp_path)
    transport = FakeTransport(cfg, [reply('{"current_stage":"S0"}')])
    root = tmp_path / "answers"
    original = module.seal_directory

    def crash(path):
        if path == root:
            raise KeyboardInterrupt()
        return original(path)

    monkeypatch.setattr(module, "seal_directory", crash)
    with pytest.raises(KeyboardInterrupt):
        run_process_campaign([p], root, cfg, transport=transport)
    assert (root / "result.json").is_file()
    monkeypatch.setattr(module, "seal_directory", original)
    result = run_process_campaign([p], root, cfg, transport=transport, resume=True)
    assert result["new_calls"] == 0 and len(transport.calls) == 1
    verify_directory(root)


def test_model_alias_mismatch_null_and_optional_fingerprint_bound(tmp_path):
    p = probe(tmp_path)
    cfg = configuration(tmp_path)
    root = tmp_path / "answers"
    obj = reply(
        '{"current_stage":"S0"}', model="different/model", system_fingerprint="fp-001"
    )
    run_process_campaign([p], root, cfg, transport=FakeTransport(cfg, [obj]))
    result = score_process_campaign(root, tmp_path / "scores")
    assert result["items"][0]["score"] is None
    assert result["items"][0]["reason"] == "model_identity_mismatch"
    p2 = probe(tmp_path, checkpoint="q002")
    root2 = tmp_path / "answers2"
    run_process_campaign(
        [p2],
        root2,
        cfg,
        transport=FakeTransport(
            cfg, [reply('{"current_stage":"S0"}', system_fingerprint="fp-002")]
        ),
    )
    saved = read_json(next((root2 / "jobs").iterdir()) / "first_response.json")
    assert saved["system_fingerprint"] == "fp-002"
    scored = score_process_campaign(root2, tmp_path / "scores2")
    assert scored["model_identity"]["observed_system_fingerprints"] == ["fp-002"]
    assert scored["model_identity"]["immutable_snapshot_verified"] is False


def test_actual_gateway_serialization_matches_saved_request_with_fake_http(tmp_path):
    p = probe(tmp_path)
    cfg = configuration(tmp_path)
    calls = []

    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self, count):
            return json.dumps(reply('{"current_stage":"S0"}')).encode()

    class Opener:
        def open(self, request, **kwargs):
            calls.append(request.data)
            return Response()

    transport = GatewayChatTransport(cfg, None, opener=Opener())
    root = tmp_path / "answers"
    run_process_campaign([p], root, cfg, transport=transport)
    job = next((root / "jobs").iterdir())
    assert calls == [(job / "request.body.json").read_bytes()]
    saved = read_json(job / "first_response.json")
    assert saved["transport"]["payload_sha256"] == hashlib.sha256(calls[0]).hexdigest()
    assert saved["transport"]["actual_generation_parameters"]["max_tokens"] == 128


def test_private_thought_and_exception_text_never_written(tmp_path):
    p = probe(tmp_path)
    cfg = configuration(tmp_path)
    root = tmp_path / "answers"
    run_process_campaign(
        [p],
        root,
        cfg,
        transport=FakeTransport(
            cfg, [RuntimeError("PRIVATE_PROVIDER_KEY_AND_REQUEST")]
        ),
    )
    row = read_json(next((root / "jobs").iterdir()) / "first_response.json")
    assert row["reason"] == "unexpected_transport_failure"
    assert "PRIVATE_PROVIDER" not in json.dumps(row)


@pytest.mark.parametrize("answer", ("A", "C"))
def test_c3a_accepts_every_displayed_legal_alternative_with_public_grounding(
    tmp_path, answer
):
    p = probe(tmp_path, "C3A")
    cfg = configuration(tmp_path)
    root = tmp_path / "answers"
    transport = FakeTransport(cfg, [reply(json.dumps({"action_id": answer}))])
    run_process_campaign([p], root, cfg, transport=transport)
    assert "public_objects" in transport.calls[0]["messages"][1]["content"][0]["text"]
    scored = score_process_campaign(root, tmp_path / "scores")
    assert scored["metrics"]["NextAcc"] == 1
    assert scored["items"][0]["random_baseline"] == 0.5


def test_nested_parameter_arrays_ranges_and_boolean_types_are_closed(tmp_path):
    schema = {
        "type": "object",
        "properties": {
            "targets": {
                "type": "array",
                "minItems": 1,
                "maxItems": 2,
                "items": {
                    "type": "object",
                    "properties": {
                        "count": {"type": "integer", "minimum": 1, "maximum": 3}
                    },
                    "required": ["count"],
                    "additionalProperties": False,
                },
            },
            "mode": {
                "anyOf": [
                    {"const": "fast"},
                    {"type": "integer", "minimum": 1, "maximum": 2},
                ]
            },
            "flag": {"const": {"enabled": True}},
        },
        "required": ["targets", "mode", "flag"],
        "additionalProperties": False,
    }
    valid = {"targets": [{"count": 2}], "mode": "fast", "flag": {"enabled": True}}
    p = probe(tmp_path, "C3B", parameter_schema=schema, reference_parameter=valid)
    cfg = configuration(tmp_path)
    invalid = {"targets": [{"count": 0}], "mode": "fast", "flag": {"enabled": 1}}
    root = tmp_path / "answers"
    transport = FakeTransport(
        cfg,
        [
            reply(
                json.dumps(
                    {"skill": "INSERT", "object": "tube_1", "parameter": invalid}
                )
            )
        ],
    )
    run_process_campaign([p], root, cfg, transport=transport)
    scored = score_process_campaign(root, tmp_path / "scores")
    assert scored["items"][0]["score"] == 0
    assert scored["items"][0]["format_compliant"] is False


def test_oneof_requires_exactly_one_branch_and_bad_reference_blocks_preflight(tmp_path):
    schema = {"oneOf": [{"type": "integer", "minimum": 0, "maximum": 3}, {"const": 2}]}
    cfg = configuration(tmp_path)
    p = probe(tmp_path, "C3B", parameter_schema=schema, reference_parameter=3)
    root = tmp_path / "answers"
    run_process_campaign(
        [p],
        root,
        cfg,
        transport=FakeTransport(
            cfg, [reply('{"skill":"INSERT","object":"tube_1","parameter":2}')]
        ),
    )
    assert (
        score_process_campaign(root, tmp_path / "scores")["items"][0][
            "format_compliant"
        ]
        is False
    )
    bad = probe(
        tmp_path,
        "C3B",
        checkpoint="q002",
        parameter_schema=schema,
        reference_parameter=2,
    )
    with pytest.raises(
        ProcessCampaignInvalid, match="reference_action_outside_public_operator_schema"
    ):
        run_process_campaign([bad], tmp_path / "bad-answers", cfg, max_calls=0)


def test_score_cannot_append_inside_sealed_probe(tmp_path):
    p = probe(tmp_path)
    cfg = configuration(tmp_path)
    root = tmp_path / "answers"
    run_process_campaign(
        [p], root, cfg, transport=FakeTransport(cfg, [reply('{"current_stage":"S0"}')])
    )
    before = file_sha(p / "EVIDENCE_MANIFEST.json")
    with pytest.raises(ProcessCampaignInvalid, match="outside_probe"):
        score_process_campaign(root, p / "scores")
    assert file_sha(p / "EVIDENCE_MANIFEST.json") == before
    verify_directory(p)


def test_unexpected_campaign_file_stops_resume_before_call(tmp_path):
    p = probe(tmp_path)
    cfg = configuration(tmp_path)
    root = tmp_path / "answers"
    run_process_campaign([p], root, cfg, max_calls=0)
    (root / "untrusted-progress.json").write_text("{}")
    transport = FakeTransport(cfg, [reply("unused")])
    with pytest.raises(ProcessCampaignInvalid, match="unexpected_campaign_file"):
        run_process_campaign([p], root, cfg, transport=transport, resume=True)
    assert transport.calls == []


def test_scoring_refuses_concurrent_inference_snapshot(tmp_path):
    import fcntl

    p = probe(tmp_path)
    cfg = configuration(tmp_path)
    root = tmp_path / "answers"
    run_process_campaign([p], root, cfg, max_calls=0)
    with root.with_name("." + root.name + ".process-campaign.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        with pytest.raises(ProcessCampaignInvalid, match="in_progress"):
            score_process_campaign(root, tmp_path / "scores")


def test_supported_stage_macro_f1_preserves_perfect_partial_stage_answers(tmp_path):
    p = probe(tmp_path)
    cfg = configuration(tmp_path)
    root = tmp_path / "answers"
    run_process_campaign(
        [p], root, cfg, transport=FakeTransport(cfg, [reply('{"current_stage":"S0"}')])
    )
    result = score_process_campaign(root, tmp_path / "scores")
    assert result["metrics"]["StageAcc"] == 1
    assert result["metrics"]["MacroF1"] == 1
    assert result["stage_coverage_by_task"]["insert_tubes"] == {
        "declared_stage_vocabulary": ["S0", "S1"],
        "reached_reference_stages": ["S0"],
        "reached_stage_coverage": 0.5,
    }


def test_selection_exclusions_are_frozen_and_kept_in_score_derivative(tmp_path):
    from agentbench.process_release import process_inventory

    probe_set, _, _ = minimal_probe_set(tmp_path)
    inventory = process_inventory([probe_set])
    cfg = configuration(tmp_path)
    root = tmp_path / "answers"
    run_process_campaign(
        inventory["probe_roots"],
        root,
        cfg,
        transport=FakeTransport(cfg, [reply('{"current_stage":"S0"}')]),
        selection_inventory=inventory,
        diagnostic=True,
    )
    scored = score_process_campaign(root, tmp_path / "scores")
    assert scored["selection_coverage"]["totals"]["C3A_excluded"] == 1
    assert scored["selection_coverage"]["totals"]["C3B_excluded"] == 1
    assert read_json(root / "campaign.json")["selection_inventory"] == inventory


def test_forged_selection_counts_or_root_matcher_fail_before_calls(tmp_path):
    from agentbench.process_release import process_inventory

    probe_set, _, _ = minimal_probe_set(tmp_path)
    inventory = process_inventory([probe_set])
    inventory["coverage"]["totals"]["C2_eligible"] = 999
    with pytest.raises(ProcessCampaignInvalid, match="selection_inventory"):
        run_process_campaign(
            inventory["probe_roots"],
            tmp_path / "answers",
            configuration(tmp_path),
            max_calls=0,
            selection_inventory=inventory,
        )


def minimal_probe_set(
    tmp_path, *, report_changes=None, source_changes=None, name="probe-set"
):
    episode = tmp_path / (name + "-episode")
    write_new(
        episode / "result.json",
        {
            "task_name": "insert_tubes",
            "layout_id": 1,
            "episode_id": "episode-1",
            "validation_fixture": True,
        },
    )
    _seal_directory(episode)
    manifest_sha = file_sha(episode / "EVIDENCE_MANIFEST.json")
    root = tmp_path / name
    source = {
        "episode": str(episode),
        "source_manifest_sha256": manifest_sha,
        "rollout_identity": resolve_process_rollout_identity(episode),
        "task_spec_sha256": _fingerprint(_load_task_spec("insert_tubes")),
        **(source_changes or {}),
    }
    bundle = probe(root, cutoff=1, source_extras=source)
    question = read_json(bundle / "public/question.json")
    rows = [
        {
            "checkpoint_id": "q001",
            "cutoff_step": 1,
            "question_type": "C2",
            "eligible": True,
            "reasons": [],
            "probe_root": str(bundle),
            "probe_manifest_sha256": file_sha(bundle / "EVIDENCE_MANIFEST.json"),
            "public_input_sha256": question["public_input_sha256"],
        }
    ]
    rows.extend(
        {
            "checkpoint_id": "q001",
            "cutoff_step": 1,
            "question_type": kind,
            "eligible": False,
            "reasons": ["fixture_no_c3_reference"],
        }
        for kind in ("C3A", "C3B")
    )
    report = {
        "schema": "agentbench.process-probes.v1",
        "task_name": "insert_tubes",
        "layout_id": 1,
        "episode_id": "episode-1",
        "episode": str(episode),
        "source_manifest_sha256": manifest_sha,
        "policy_sha256": _PROBE_POLICY_SHA256,
        "selection": "frozen_default",
        "rows": rows,
        "model_inference_calls": 0,
        "physical_control_steps_added": 0,
        **(report_changes or {}),
    }
    write_new(root / "probes.json", report)
    _seal_directory(root)
    return root, bundle, episode
