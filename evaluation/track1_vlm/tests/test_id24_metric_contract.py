"""Frozen capability labels, unchanged question contracts, and model isolation."""
import copy
from collections import Counter
from pathlib import Path

import pytest

from agentbench.id24 import metric_contract as contract
from agentbench.id24.questions import build_questions, load_question_bank
from agentbench.storage import file_sha, read_json
from agentbench import datapaths

ROOT = Path(__file__).parents[1]




def test_bank_changes_only_29_groups_and_four_image_only_role_clarifications():
    baseline = read_json(ROOT / "tests/fixtures/id24-question-wording-checkpoint.v1.json")
    bank = load_question_bank()
    policy = contract.verify_bank()
    changes = 0
    for task, previous in baseline["tasks"].items():
        current = bank["tasks"][task]
        assert set(previous) == set(current)
        for old, new in zip(previous["questions"], current["questions"], strict=True):
            allowed = copy.deepcopy(old)
            allowed["aggregation_group"] = new["aggregation_group"]
            changes += old["aggregation_group"] != new["aggregation_group"]
            clarification = policy["wording_clarifications"].get(new["question_id"])
            if clarification:
                assert old["question_en"] == clarification["old"]
                assert new["question_en"] == clarification["new"]
                allowed["question_en"] = clarification["new"]
            assert new == allowed
    assert changes == 29 and len(policy["wording_clarifications"]) == 4
    assert bank["scorer"] == baseline["scorer"] == "agentbench.lenient-matching.v3"


@pytest.mark.parametrize("field", ["aggregation_group", "dimension", "scoring_type", "question_en", "input_kind"])
def test_frozen_metric_contract_rejects_silent_question_or_group_edit(field):
    bank = load_question_bank()
    bank["tasks"]["build_tower"]["questions"][0][field] = "changed"
    with pytest.raises(ValueError, match="metric_bank_changed"):
        contract.verify_bank(bank)


def test_tampered_policy_table_is_rejected(tmp_path, monkeypatch):
    path = tmp_path / "policy.json"
    path.write_bytes(contract.PATH.read_bytes() + b"\n")
    monkeypatch.setattr(contract, "PATH", path)
    with pytest.raises(ValueError, match="metric_contract_changed"):
        contract.verify_bank()


def test_report_policy_uses_the_same_frozen_bank_as_the_automatic_oracle(monkeypatch):
    from agentbench.id24 import reporting
    bank = load_question_bank()
    bank["tasks"]["build_tower"]["questions"][0]["aggregation_group"] = "A3"
    monkeypatch.setattr(reporting, "load_question_bank", lambda: bank)
    with pytest.raises(ValueError, match="metric_bank_changed"):
        reporting._policies({"cases": []})


@pytest.mark.needs_data
def test_all_120_cases_share_one_metric_policy_without_public_truth_or_metric_leakage():
    cases = read_json(datapaths.contract("scenes/unibench-id24-v1.json"))["cases"]
    policy = contract.verify_bank()
    expected = {r["question_id"]: r for r in policy["questions"]}
    signatures = {}
    for case in cases:
        compiled = build_questions(case)
        receipt = contract.metric_receipt(case["task_name"])
        assert receipt["contract_sha256"] == contract.CONTRACT_SHA256
        signature = [(q["question_id"], q["group"]) for q in receipt["questions"]]
        assert signatures.setdefault(case["task_name"], signature) == signature
        for public, item in zip(compiled["public_questions"], compiled["private_items"], strict=True):
            assert item["aggregation_group"] == expected[item["question_id"]]["group"]
            assert not {"aggregation_group", "metrics_contract", "reference", "canonical_plan"}.intersection(public)
            assert ("public_instruction_en" in public) is (public["dimension"] != "A")
    assert len(cases) == 120 and len(signatures) == 24
