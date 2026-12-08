"""Frozen legacy subgroup definitions shared by all new ID24 candidates.

The bank itself contains the classification used for arithmetic. This private
contract verifies it; it never rewrites a question, reference or old result.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from ..storage import file_sha, fingerprint, read_json

PATH = Path(__file__).parents[1] / "data/id24.metric-groups.v1.json"
BANK_PATH = PATH.with_name("id24.questions.v1.json")
CONTRACT_SHA256 = "71b0d693f3edd69200c4f8d2132ec85657bfb8cc24afdd4a66d71eceab257a0c"
GROUP_DIMENSIONS = {
    "A1": "A", "A2": "A", "A3": "A", "B1": "B", "B3": "B",
    "B_interaction_semantics": "B", "C1": "C",
}


def verify_bank(bank=None):
    """Verify the shipped taxonomy and exact question contracts, without IO to scenes."""
    if file_sha(PATH) != CONTRACT_SHA256:
        raise ValueError("id24_metric_contract_changed")
    contract = read_json(PATH)
    if bank is None:
        bank = read_json(BANK_PATH)
    if (contract.get("schema") != "agentbench.id24.metric-groups.v1"
            or file_sha(BANK_PATH) != contract["question_bank_sha256"]
            or bank != read_json(BANK_PATH)
            or set(contract["taxonomy"]) != set(GROUP_DIMENSIONS)):
        raise ValueError("id24_metric_bank_changed")
    rows = contract["questions"]
    indexed = {r["question_id"]: r for r in rows}
    current = [(task, q) for task, value in bank["tasks"].items() for q in value["questions"]]
    if (len(rows) != len(indexed) or len(current) != 129 or len(bank["tasks"]) != 24
            or set(indexed) != {q["question_id"] for _, q in current}):
        raise ValueError("id24_metric_scope_changed")
    for task, question in current:
        row = indexed[question["question_id"]]
        group = question["aggregation_group"]
        if (row["task_name"] != task or row["dimension"] != question["dimension"]
                or row["group"] != group or GROUP_DIMENSIONS.get(group) != question["dimension"]
                or row["template_sha256"] != fingerprint(question)
                or row["basis_kind"] == "exact_legacy17_question_group" and row["legacy_group"] != group):
            raise ValueError("id24_metric_question_changed:" + question["question_id"])
    counts = dict(sorted(Counter(q["aggregation_group"] for _, q in current).items()))
    if counts != contract["counts"]["groups"]:
        raise ValueError("id24_metric_counts_changed")
    return contract


def metric_receipt(task_name):
    contract = verify_bank()
    rows = [r for r in contract["questions"] if r["task_name"] == task_name]
    if not rows:
        raise ValueError("id24_metric_task_unknown")
    return {
        "schema": "agentbench.id24.metric-receipt.v1",
        "version": contract["version"], "task_name": task_name,
        "contract_sha256": file_sha(PATH), "implementation_sha256": file_sha(Path(__file__)),
        "question_bank_sha256": contract["question_bank_sha256"],
        "questions": [{k: row[k] for k in ("question_id", "dimension", "group", "template_sha256")} for row in rows],
        "aggregation": contract["aggregation"],
    }
