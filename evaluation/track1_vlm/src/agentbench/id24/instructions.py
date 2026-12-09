"""Explicit, source-bound model wording receipts; raw scene records stay intact."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from ..storage import fingerprint, case_digest

POLICY_PATH = Path(__file__).parents[1] / "data/id24.instruction-normalization.v1.json"


class InstructionBindingError(ValueError):
    """A wording correction is not authorized for this source binding."""


def model_instruction(case):
    """Return effective text plus a private normalization audit receipt.

    Only ``text`` goes into the model request. The five reviewed Play cases are
    bound to their original instruction, layout bytes and native asset group.
    A newly edited scene must be reviewed instead of inheriting this exception.
    """
    source = case.get("instruction", {})
    original = source.get("text") if isinstance(source, dict) else source
    if not isinstance(original, str) or not original.strip():
        raise InstructionBindingError("case_instruction_missing")
    raw = POLICY_PATH.read_bytes()
    policy = json.loads(raw)
    receipt = {
        "schema": "agentbench.id24.model-instruction.v1",
        "case_id": case.get("case_id"),
        "case_contract_sha256": case_digest(case),
        "text": original,
        "original_text": original,
        "original_instruction_sha256": hashlib.sha256(original.encode()).hexdigest(),
        "policy_sha256": hashlib.sha256(raw).hexdigest(),
        "changed": False,
        "rule": None,
    }
    from .eval24_v3 import INSTRUCTIONS, RULE, revised_instruction
    roboquiz = (case.get("runtime") or {}).get("family") == "roboquiz"
    revised = None if roboquiz else revised_instruction(case)
    if roboquiz:
        # The shared RoboQuiz evaluation set's own (revised) instruction, shown unchanged.
        receipt["source"] = "roboquiz_evaluation_instruction"
    elif revised is not None:
        # evaluation24 v3 wording (2026-10-29), bound to this case contract.
        # Scene files keep the recording's text (``scene_bound_instruction``).
        receipt.update(text=revised["text"], changed=True, rule=RULE,
                       policy_sha256=hashlib.sha256(INSTRUCTIONS.read_bytes()).hexdigest(),
                       source="evaluation24_v3_instruction_view",
                       evidence={"mapping": revised["eval24_v3"]["mapping"],
                                 "previous_model_text": revised["previous_model_text"]})
    elif case.get("ood24") is not None or case.get("rec24") is not None:
        # OOD24 and REC24 (failure) both show the evaluation24 view.
        # The approved evaluation24 instruction view is the OOD model text; it
        # already names the purple Play pieces "five-pointed star". The ID
        # Play rewording below is bound to its five reviewed ID cases only.
        receipt["source"] = "evaluation24_instruction_view"
    elif case.get("task_name") == policy["task_name"]:
        row = next((r for r in policy["cases"] if r["case_id"] == case.get("case_id")), None)
        layout = case.get("source_documents", {}).get("layout.json")
        binding = case.get("source_document_bindings", {}).get("layout.json", {})
        if (not row or row["case_contract_sha256"] != receipt["case_contract_sha256"]
            or row["original_instruction_sha256"] != receipt["original_instruction_sha256"]
            or row["layout_content_sha256"] != fingerprint(layout)
            or row["layout_file_sha256"] != binding.get("file_sha256")):
            raise InstructionBindingError("play_wording_source_binding_mismatch")
        objects = [r for categories in layout.values() if isinstance(categories, dict)
                   for rows in categories.values() if isinstance(rows, list)
                   for r in rows if isinstance(r, dict)]
        labels = sorted(r["label"] for r in objects
                        if r.get("category") == policy["asset_category"]
                        and r.get("category_idx") == policy["asset_category_idx"])
        mentions = re.findall(r"all\s+(\d+)\s+pentagonal\s+pieces", original)
        if labels != sorted(row["category0_labels"]) or len(mentions) != 1 or int(mentions[0]) != len(labels):
            raise InstructionBindingError("play_wording_asset_group_mismatch")
        receipt.update(text=re.sub(r"\bpentagonal\b", policy["model_term"], original),
                       changed=True, rule=policy["rule_id"], evidence=row["evidence"])
    receipt["model_instruction_sha256"] = hashlib.sha256(receipt["text"].encode()).hexdigest()
    return receipt


def scene_bound_instruction(record):
    """Text that the case's own scene/program files must carry.

    ID24 cases show the model exactly that text. An OOD24 case shows the
    approved evaluation24 view (a paraphrase for semantic OOD) while its scene
    files still carry the recording's original task text.
    """
    instruction = record.get("instruction") or {}
    if record.get("ood24") is not None or instruction.get("raw_episode_instruction") is not None:
        return instruction.get("raw_episode_instruction") or instruction.get("text")
    return instruction.get("text")
