"""Offline HTTP-shape tests; no sockets, live credentials or paid model calls."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import urllib.error

from .cli import main
from .judge import CachedProvider, FixtureProvider, JSONChatProvider, JudgeFailure, SemanticJudge
from .schema import EvidenceError, span_for, validate_span
from .test_scoring import item, prediction, unit_item, units_response, plan_item, plan_responses
from .scoring import grade_item


class Response:
    def __init__(self, value):
        self.value = value if isinstance(value, bytes) else json.dumps(value).encode()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def read(self, limit):
        return self.value[:limit]


class Opener:
    def __init__(self, response):
        self.response = response
        self.requests = []

    def open(self, request, timeout):
        self.requests.append((request, timeout))
        if isinstance(self.response, Exception):
            raise self.response
        return Response(self.response)


def reply(content=None, **extra):
    return {"model": "fixed-test-model", "choices": [{"finish_reason": "stop",
        "message": {"content": json.dumps(content or {"value": 4, "spans": []})}}],
        "usage": {"total_tokens": 12}, **extra}


def config(**extra):
    return {"model": "fixed-test-model", "endpoint": "https://provider.example/v1/chat/completions",
        "key_env": "VQA_FORMAL_TEST_KEY", **extra}


class TransportTests(unittest.TestCase):
    def test_fixed_provider_payload_and_audit_without_secret(self):
        opener = Opener(reply())
        provider = JSONChatProvider(config(), opener=opener, api_key="offline_dummy_key")
        value = provider.complete_json({"stage": "normalize_value", "answer_text": "four"})
        self.assertEqual(value["value"], 4)
        request, timeout = opener.requests[0]
        wire = json.loads(request.data)
        self.assertEqual((wire["model"], wire["temperature"], timeout), ("fixed-test-model", 1, 600))
        self.assertNotIn("tools", wire)
        self.assertNotIn("offline_dummy_key", json.dumps(provider.audit))
        self.assertEqual(provider.audit[0]["usage"]["total_tokens"], 12)

    def test_environment_secret_removed_from_process_environment(self):
        with patch.dict(os.environ, {"VQA_FORMAL_TEST_KEY": "offline_dummy_key"}):
            JSONChatProvider(config(), opener=Opener(reply()))
            self.assertNotIn("VQA_FORMAL_TEST_KEY", os.environ)

    def test_secret_in_configuration_forbidden(self):
        with self.assertRaises(ValueError):
            JSONChatProvider(config(api_key="not_allowed"), api_key="offline_dummy_key")

    def test_missing_key_configuration_failure(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                JSONChatProvider(config())

    def test_plain_http_and_embedded_credentials_forbidden(self):
        for endpoint in ("http://provider.example/v1", "https://user:password@provider.example/v1",
                         "https://provider.example/v1?key=bad"):
            with self.assertRaises(ValueError):
                JSONChatProvider(config(endpoint=endpoint), api_key="offline_dummy_key")

    def test_credential_echo_rejected_without_leaking_value(self):
        provider = JSONChatProvider(config(), opener=Opener(reply({"leak": "offline_dummy_key"})),
            api_key="offline_dummy_key")
        with self.assertRaises(JudgeFailure) as caught:
            provider.complete_json({"stage": "match_units"})
        self.assertNotIn("offline_dummy_key", str(caught.exception))

    def test_invalid_outer_and_inner_json_are_grader_faults(self):
        for response in (b"bad json", {"choices": [{"message": {"content": "bad json"}}]}):
            provider = JSONChatProvider(config(), opener=Opener(response), api_key="offline_dummy_key")
            with self.assertRaises(JudgeFailure):
                provider.complete_json({"stage": "match_units"})

    def test_timeout_is_not_retried(self):
        opener = Opener(TimeoutError())
        provider = JSONChatProvider(config(), opener=opener, api_key="offline_dummy_key")
        with self.assertRaises(JudgeFailure):
            provider.complete_json({"stage": "match_units"})
        self.assertEqual(len(opener.requests), 1)

    def test_wrong_model_rejected(self):
        provider = JSONChatProvider(config(), opener=Opener(reply(model="other-model")), api_key="offline_dummy_key")
        with self.assertRaises(JudgeFailure):
            provider.complete_json({"stage": "match_units"})

    def test_truncated_response_rejected(self):
        response = reply()
        response["choices"][0]["finish_reason"] = "length"
        provider = JSONChatProvider(config(), opener=Opener(response), api_key="offline_dummy_key")
        with self.assertRaises(JudgeFailure):
            provider.complete_json({"stage": "match_units"})

    def test_unexpected_tool_call_rejected(self):
        response = reply()
        response["choices"][0]["message"]["tool_calls"] = [{"name": "invented_tool"}]
        provider = JSONChatProvider(config(), opener=Opener(response), api_key="offline_dummy_key")
        with self.assertRaises(JudgeFailure):
            provider.complete_json({"stage": "match_units"})

    def test_private_reasoning_never_entered_audit(self):
        response = reply()
        response["choices"][0]["message"]["reasoning_content"] = "private_reasoning_sentinel"
        provider = JSONChatProvider(config(), opener=Opener(response), api_key="offline_dummy_key")
        provider.complete_json({"stage": "match_units"})
        self.assertNotIn("private_reasoning_sentinel", json.dumps(provider.audit))

    def test_shared_lock_and_sibling_start_time_interval(self):
        with tempfile.TemporaryDirectory() as tmp:
            lock = Path(tmp) / "account.lock"
            state = Path(str(lock) + ".start-time")
            state.write_text("98")
            provider = JSONChatProvider(config(account_lock=str(lock), minimum_interval_seconds=5),
                opener=Opener(reply()), api_key="offline_dummy_key")
            with patch("hybrid_rollout.robodojo.vqa_formal.judge.time.time", return_value=100), \
                 patch("hybrid_rollout.robodojo.vqa_formal.judge.time.sleep") as sleep:
                provider.complete_json({"stage": "match_units"})
            sleep.assert_called_once_with(3)
            self.assertEqual(state.read_text(), "100")
            self.assertEqual(lock.read_text(), "")


class CacheTests(unittest.TestCase):
    def test_valid_replay_does_not_call_provider_again(self):
        with tempfile.TemporaryDirectory() as tmp:
            contract, answer = unit_item(), "Semantic free-text answer."
            fixture = FixtureProvider([units_response(answer, [True, False])])
            cached = CachedProvider(fixture, tmp, identity=config())
            judge = SemanticJudge(cached)
            first = grade_item(contract, prediction(contract, answer), judge=judge)
            second = grade_item(contract, prediction(contract, answer), judge=judge)
            self.assertEqual((first["score"], second["score"]), (.5, .5))
            self.assertEqual(len(fixture.requests), 1)
            self.assertEqual(len(list(Path(tmp).glob("*.json"))), 1)
            self.assertTrue(cached.audit[-1]["cache_hit"])

    def test_invalid_quote_not_committed(self):
        with tempfile.TemporaryDirectory() as tmp:
            contract, answer = unit_item(), "Semantic free-text answer."
            response = units_response(answer, [True, False])
            response["units"][0]["span"]["quote"] = "forged"
            cached = CachedProvider(FixtureProvider([response]), tmp, identity=config())
            result = grade_item(contract, prediction(contract, answer), judge=SemanticJudge(cached))
            self.assertEqual(result["status"], "normalization_error")
            self.assertEqual(list(Path(tmp).glob("*.json")), [])
            self.assertEqual(cached.pending, [])

    def test_bad_plan_match_rolls_back_both_stages(self):
        with tempfile.TemporaryDirectory() as tmp:
            contract, answer = plan_item(), "Pick and place."
            responses = list(plan_responses(answer))
            responses[1]["variants"][0]["matches"][0]["predicted_id"] = "invented"
            cached = CachedProvider(FixtureProvider(responses), tmp, identity=config())
            result = grade_item(contract, prediction(contract, answer), judge=SemanticJudge(cached))
            self.assertEqual(result["status"], "normalization_error")
            self.assertEqual(list(Path(tmp).glob("*.json")), [])

    def test_plan_two_stages_cached_after_formula_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            contract, answer = plan_item(), "Pick and place."
            fixture = FixtureProvider(plan_responses(answer))
            cached = CachedProvider(fixture, tmp, identity=config())
            judge = SemanticJudge(cached)
            first = grade_item(contract, prediction(contract, answer), judge=judge)
            second = grade_item(contract, prediction(contract, answer), judge=judge)
            self.assertEqual((first["score"], second["score"]), (1, 1))
            self.assertEqual(len(fixture.requests), 2)
            self.assertEqual(len(list(Path(tmp).glob("*.json"))), 2)

    def test_contract_change_invalidates_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            contract, answer = unit_item(), "Semantic free-text answer."
            fixture = FixtureProvider([units_response(answer, [True, False]), units_response(answer, [True, True])])
            judge = SemanticJudge(CachedProvider(fixture, tmp, identity=config()))
            first = grade_item(contract, prediction(contract, answer), judge=judge)
            contract["reference"]["required_units"][1]["text_en"] = "Changed frozen fact."
            second = grade_item(contract, prediction(contract, answer), judge=judge)
            self.assertEqual((first["score"], second["score"]), (.5, 1))
            self.assertEqual(len(fixture.requests), 2)

    def test_judge_config_change_invalidates_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            contract, answer = unit_item(), "Semantic free-text answer."
            fixture = FixtureProvider([units_response(answer, [True, False]), units_response(answer, [True, True])])
            first = grade_item(contract, prediction(contract, answer),
                judge=SemanticJudge(CachedProvider(fixture, tmp, identity=config())))
            second = grade_item(contract, prediction(contract, answer),
                judge=SemanticJudge(CachedProvider(fixture, tmp, identity=config(model="different-model"))))
            self.assertEqual((first["score"], second["score"]), (.5, 1))

    def test_corrupted_cache_blocks_scoring_without_provider_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            contract, answer = unit_item(), "Semantic free-text answer."
            fixture = FixtureProvider([units_response(answer, [True, False])])
            cached = CachedProvider(fixture, tmp, identity=config())
            judge = SemanticJudge(cached)
            grade_item(contract, prediction(contract, answer), judge=judge)
            path = next(Path(tmp).glob("*.json"))
            record = json.loads(path.read_text())
            record["result_sha256"] = "broken"
            path.write_text(json.dumps(record))
            result = grade_item(contract, prediction(contract, answer), judge=judge)
            self.assertEqual(result["status"], "judge_infrastructure_error")
            self.assertEqual(len(fixture.requests), 1)


class CLITests(unittest.TestCase):
    def files(self, root):
        contracts = [item(dim=dim, group=group) for dim, group in (("A", "A1"), ("B", "B1"), ("C", "C1"))]
        manifest, predictions = root / "manifest.json", root / "predictions.jsonl"
        manifest.write_text(json.dumps({"items": contracts}))
        predictions.write_text("\n".join(json.dumps(prediction(c, "4")) for c in contracts) + "\n")
        return manifest, predictions

    def test_offline_cli_full_chain(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, predictions = self.files(root)
            output = root / "result.json"
            code = main(["--manifest", str(manifest), "--predictions", str(predictions),
                "--output", str(output), "--expected-task-count", "1", "--expected-layouts-per-task", "1"])
            self.assertEqual(code, 0)
            result = json.loads(output.read_text())
            self.assertEqual(result["judge_mode"], "deterministic_only")
            self.assertEqual(result["aggregate"]["VQA_project_composite"], 1)

    def test_existing_result_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, predictions = self.files(root)
            output = root / "result.json"
            output.write_text("existing user work")
            with self.assertRaises(SystemExit):
                main(["--manifest", str(manifest), "--predictions", str(predictions), "--output", str(output)])
            self.assertEqual(output.read_text(), "existing user work")

    def test_incomplete_formal_scope_cli_exit_two_with_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, predictions = self.files(root)
            output = root / "result.json"
            self.assertEqual(main(["--manifest", str(manifest), "--predictions", str(predictions),
                "--output", str(output)]), 2)
            self.assertIsNone(json.loads(output.read_text())["aggregate"]["VQA_project_composite"])


class SpanTests(unittest.TestCase):
    def test_unicode_character_offsets_not_utf8_bytes(self):
        answer = "数字是 blue."
        span = span_for(answer, "blue")
        self.assertEqual(span["start"], 4)
        self.assertEqual(validate_span(answer, span), span)

    def test_false_quote_and_out_of_bounds_rejected(self):
        for span in ({"start": 0, "end": 4, "quote": "fake"},
                     {"start": -1, "end": 2, "quote": "ab"}):
            with self.assertRaises(EvidenceError):
                validate_span("real", span)


if __name__ == "__main__":
    unittest.main()
