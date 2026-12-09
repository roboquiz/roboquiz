import pytest
import copy
import hashlib
import json
from pathlib import Path

from agentbench import grading_equivalence as eq
from agentbench.storage import fingerprint
from agentbench import datapaths

ROOT = Path(__file__).parents[1]
RECEIPT = datapaths.contract("asset-context-receipts/imitate-glm-qwen-20261027.json")
ORIGINAL_CONTEXTS = "7512029df0cfba6e236b0def002efcd5d0e31f3f8a6fced507687c4602cd945d"


@pytest.mark.legacy_data
@pytest.mark.needs_data
def test_registrations_are_appended_and_backed_by_the_receipt():
    contexts = eq.TABLES["verified_asset_contexts"]
    receipt = json.loads(RECEIPT.read_text())
    assert fingerprint(contexts[:10]) == ORIGINAL_CONTEXTS
    assert contexts[10:] == [row["entry"] for row in receipt["rows"]]
    assert receipt["previous_table_sha256"] in eq.REGISTRATION_ONLY_PREDECESSORS
    proof = eq.TABLES["asset_context_proofs_sha256"]["verified_asset_contexts:imitate-glm-qwen-20261027"]
    assert proof == hashlib.sha256(RECEIPT.read_bytes()).hexdigest()
    keys = [(e["snapshot_sha256"], e["bindings_sha256"]) for e in contexts]
    assert len(keys) == len(set(keys))
    for row in receipt["rows"]:
        assert all(check["present_same_category"] for check in row["asset_checks"])
        reference = [e for e in contexts if e["snapshot_sha256"] == row["reference_entry_snapshot_sha256"]]
        assert len(reference) == 1 and reference[0]["assets"] == row["entry"]["assets"]


def test_grade_equality_allows_only_the_table_identity_of_a_registration_only_predecessor():
    sealed = {"status": "scored", "score": 0.6, "equivalences_sha256": eq.REGISTRATION_ONLY_PREDECESSORS[0],
              "trace": {"table": eq.REGISTRATION_ONLY_PREDECESSORS[0], "units": [1, 0]}}
    current = json.loads(json.dumps(sealed).replace(eq.REGISTRATION_ONLY_PREDECESSORS[0], eq.SHA256))
    assert eq.same_grade_modulo_registration(current, sealed)
    assert eq.same_grade_modulo_registration(current, current)
    changed = copy.deepcopy(current)
    changed["score"] = 0.8
    assert not eq.same_grade_modulo_registration(changed, sealed)
    unknown = dict(sealed, equivalences_sha256="0" * 64)
    assert not eq.same_grade_modulo_registration(current, unknown)
