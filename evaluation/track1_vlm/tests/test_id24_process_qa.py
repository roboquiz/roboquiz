"""Mock transports only: no model, API key, network, server or physics calls."""

from pathlib import Path
import json

import pytest

from agentbench.id24 import process_qa as subject
from agentbench.id24 import process_scoring
from agentbench.native16 import Native16Invalid
from agentbench.native16 import qa_transport
from agentbench.storage import encoded, file_sha, read_json, write_new
from test_native16_qa import frozen as legacy_transport_fixture, response


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    data = legacy_transport_fixture.__wrapped__(tmp_path, monkeypatch)
    validation = lambda root: {"bundle_sha256": file_sha(Path(root) / "bundle.json")}
    monkeypatch.setattr(subject, "validate_id24_bundle", validation)
    monkeypatch.setattr(process_scoring, "validate_id24_bundle", validation)
    monkeypatch.setattr(subject, "_capture_implementation", lambda: {"fixture": "a" * 64})
    monkeypatch.setattr(subject, "api_key_for", lambda _: "fake-protected-credential")
    monkeypatch.setattr(qa_transport, "preflight_profile", lambda _: {"supported": True})
    bundle = read_json(data["bundle"] / "bundle.json")
    bundle.update(case_id="test/case", case_contract_sha256="b" * 64, episode_id="test-episode", slots=[])
    compilation = {
        "public": {"subtasks": [{"subtask_id": "S"}], "objects": [],
                   "operators": [{"skill": "STOP", "object_domain": {"enum": [None]},
                       "parameter_schema": {"type": "object", "properties": {}, "required": [], "additionalProperties": False}}]},
        "reference": {"completed_subtasks": ["S"], "legal_next_actions": [{"skill": "STOP", "object": None, "parameter": {}}]},
        "eligibility": {"C2": {"eligible": True}, "C3": {"eligible": True}},
        "evidence": {"legal_actions_complete": True},
    }
    for i, q in enumerate(bundle["questions"][:2]):
        q.update(slot_ids=[f"S{i}"], compilation_path=f"compilation{i}.json")
        bundle["slots"].append({"slot_id": f"S{i}", "status": "ready", "C2_score": None, "C3_score": None})
        write_new(data["bundle"] / q["compilation_path"], compilation)
    bundle["questions"] = bundle["questions"][:2]
    bundle["slots"].append({"slot_id": "unreached", "status": "unreached", "C2_score": 0, "C3_score": 0})
    (data["bundle"] / "bundle.json").write_bytes(encoded(bundle))
    calls = []
    data["calls"] = calls
    good = json.dumps({"completed_subtasks": ["S"], "next_action": {"skill": "STOP", "object": None, "parameter": {}}})
    def transmit(*args, **kwargs):
        calls.append((args, kwargs))
        return response(good)
    monkeypatch.setattr(qa_transport, "transmit", transmit)
    return data


def test_id24_first_answer_capture_resume_and_offline_fixed_slot_score(frozen, tmp_path):
    out = subject.run_id24_campaign(frozen["bundle"], frozen["output"])
    assert out["status"] == "complete" and out["qa_dispatch_count"] == 2
    assert len(frozen["calls"]) == 2 and out["tool_calls_executed"] == 0
    assert ".id24-qa-registry" in out["registry_path"]
    assert subject.run_id24_campaign(frozen["bundle"], frozen["output"], resume=True)["model_calls_this_invocation"] == 0
    assert len(frozen["calls"]) == 2
    score = process_scoring.score_id24_campaign(frozen["bundle"], frozen["output"], tmp_path / "score")
    assert score["C2"] == score["C3"] == pytest.approx(2 / 3)
    assert score["fixed_slot_count"] == 3 and score["unreached_slots"] == 1
    assert score["scoring_model_calls"] == 0 and len(frozen["calls"]) == 2
    assert process_scoring.verify_id24_scores(tmp_path / "score") == score


def test_id24_zero_dispatch_preparation_and_registry_prevents_reasking(frozen, tmp_path):
    prepared = subject.run_id24_campaign(frozen["bundle"], frozen["output"], max_calls=0)
    assert prepared["model_calls_this_invocation"] == 0 and not frozen["calls"]
    subject.run_id24_campaign(frozen["bundle"], frozen["output"], resume=True, max_calls=1)
    with pytest.raises(Native16Invalid, match="already_claimed"):
        subject.run_id24_campaign(frozen["bundle"], tmp_path / "second_campaign")
    assert len(frozen["calls"]) == 1


def test_id24_bad_format_is_zero_without_second_attempt(frozen, monkeypatch, tmp_path):
    calls = []
    def transmit(*args, **kwargs):
        calls.append(1)
        return response('```json\n{"completed_subtasks":["S"],"next_action":{"skill":"STOP","object":null,"parameter":{}}}\n```')
    monkeypatch.setattr(qa_transport, "transmit", transmit)
    subject.run_id24_campaign(frozen["bundle"], frozen["output"])
    scored = process_scoring.score_id24_campaign(frozen["bundle"], frozen["output"], tmp_path / "scores")
    assert scored["C2"] == scored["C3"] == 0
    assert calls == [1, 1]
    assert all(not r["format_valid"] for r in read_json(tmp_path / "scores/answers-scored.json")["records"])


def test_id24_transport_failure_stays_null_and_is_never_reasked(frozen, monkeypatch, tmp_path):
    calls = []
    def failed(*args, **kwargs):
        calls.append(1)
        raise RuntimeError("fixture exception")
    monkeypatch.setattr(qa_transport, "transmit", failed)
    out = subject.run_id24_campaign(frozen["bundle"], frozen["output"])
    assert out["qa_dispatch_count"] == 1
    subject.run_id24_campaign(frozen["bundle"], frozen["output"], resume=True)
    assert calls == [1, 1]
    assert subject.run_id24_campaign(frozen["bundle"], frozen["output"], resume=True)["model_calls_this_invocation"] == 0
    scored = process_scoring.score_id24_campaign(frozen["bundle"], frozen["output"], tmp_path / "scores")
    assert scored["status"] == "incomplete" and scored["C2"] is None and scored["C3"] is None


def test_all_unreached_needs_no_credentials_or_provider_preflight(frozen, monkeypatch, tmp_path):
    bundle = read_json(frozen["bundle"] / "bundle.json")
    bundle["questions"] = []
    for slot in bundle["slots"]:
        slot.update(status="unreached", C2_score=0, C3_score=0)
    (frozen["bundle"] / "bundle.json").write_bytes(encoded(bundle))
    def forbidden(*args, **kwargs): raise AssertionError("zero question requires no provider or key")
    monkeypatch.setattr(subject, "api_key_for", forbidden)
    monkeypatch.setattr(qa_transport, "preflight_profile", forbidden)
    monkeypatch.setattr(qa_transport, "transmit", forbidden)
    result = subject.run_id24_campaign(frozen["bundle"], frozen["output"])
    assert result["qa_dispatch_count"] == result["model_calls_this_invocation"] == 0
    score = process_scoring.score_id24_campaign(frozen["bundle"], frozen["output"], tmp_path / "score")
    assert score["status"] == "complete" and score["C2"] == score["C3"] == 0
