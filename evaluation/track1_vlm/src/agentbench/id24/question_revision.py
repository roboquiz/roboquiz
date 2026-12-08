"""One explicit wording-only migration from the frozen ID24 question bank.

This is not a general question-contract override.  The complete source bank,
static contracts and unreviewed questions must prove the three exact changes.
Selectors, schemas, parameters and all other fields remain byte-for-byte JSON
equivalent.  Pixel reviews and runtime colour-pair rendering are separate.
"""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path

from ..initial_truth import ITEM_FIELDS
from ..storage import file_sha, fingerprint, read_json


VERSION = "agentbench.id24.question-wording.v1"
BANK_RELATIVE = "data/id24.questions.v1.json"
OLD_BANK_SHA256 = "c12792febe17b9fc4a2373d4977057d7c31606674a4faafd469442fa5ec21afa"
CHANGES = {
    "build_tower.revised.support_block_shape": (
        "Based on the provided images, what is the main geometric shape of the green block on the left side of the head-camera image?",
        "Based on the provided images, what is the main geometric shape of the green block?",
    ),
    "hang_mugs.revised.visible_handle": (
        "Based on the head-camera image, is a handle visible on the mug slightly left of the center?",
        "Based on the head-camera image, is a handle visible on the mug with the smallest horizontal distance to the image center among mugs to its left?",
    ),
    "hang_mugs.revised.mug_center": (
        "Based on the provided images, robot state, and calibration, estimate the overall center coordinates [x, y, z] of the mug slightly left of the center in the head-camera image in the environment_origin frame, in meters.",
        "Based on the provided images, robot state, and calibration, estimate the overall center coordinates [x, y, z] of the mug with the smallest horizontal distance to the head-camera image center among mugs to its left in the environment_origin frame, in meters.",
    ),
}


def legacy_recipe_contract(item, *, public_question_id):
    """Bridge only the three approved ID24 texts to unchanged legacy recipes.

    The returned item is private compiler input, never a public question.  This
    does not alter selectors, measurements or the legacy compiler's strict text
    guard.  Historical old wording continues through that guard unchanged.
    """
    qid = item.get("question_id")
    text = item.get("question_en")
    if public_question_id not in CHANGES and qid not in CHANGES:
        _require(text not in {after for _, after in CHANGES.values()}, "recipe_bridge_wrong_question_id")
        return copy.deepcopy(item), None
    _require(qid == public_question_id and qid in CHANGES, "recipe_bridge_wrong_question_id")
    old, new = CHANGES[qid]
    _require(text in (old, new), "recipe_bridge_unapproved_text")
    expected = {"task_name": qid.split(".")[0], "dimension": "A",
                "input_kind": "images_and_public_calibration" if qid.endswith(".mug_center") else "images_only",
                "scoring_type": "point3d_2cm" if qid.endswith(".mug_center") else "enum_exact"}
    _require(all(item.get(key) == value for key, value in expected.items()), "recipe_bridge_contract_mismatch")
    copied = copy.deepcopy(item)
    if text == old:
        return copied, None
    copied["question_en"] = old
    digest = lambda value: hashlib.sha256(value.encode("utf-8")).hexdigest()
    return copied, {"schema": "agentbench.id24.private-recipe-wording-bridge.v1",
                    "revision": VERSION, "question_id": qid,
                    "public_text_sha256": digest(new), "recipe_text_sha256": digest(old),
                    "module_sha256": file_sha(Path(__file__)),
                    "measurement_recipe_unchanged": True}


def _require(condition, reason):
    if not condition:
        raise ValueError("id24_question_revision:" + reason)


def headers(items):
    return [{k: copy.deepcopy(v) for k, v in item.items() if k in ITEM_FIELDS} for item in items]


def rewrite_rows(rows, *, reverse=False):
    """Change only exact allowlisted text, preserving row order and every key."""
    _require(isinstance(rows, list) and all(isinstance(row, dict) for row in rows), "invalid_rows")
    output = copy.deepcopy(rows)
    ids = [row.get("question_id") for row in output]
    _require(all(isinstance(qid, str) for qid in ids) and len(ids) == len(set(ids)), "invalid_question_ids")
    for row in output:
        if row["question_id"] in CHANGES and "question_en" in row:
            before, after = CHANGES[row["question_id"]]
            if reverse:
                before, after = after, before
            _require(row["question_en"] == before, "unexpected_allowlisted_text:" + row["question_id"])
            row["question_en"] = after
    return output


def verify_bank_revision(old_path, new_path):
    old_path, new_path = Path(old_path), Path(new_path)
    _require(file_sha(old_path) == OLD_BANK_SHA256, "old_bank_not_frozen")
    old, new = read_json(old_path), read_json(new_path)
    expected = copy.deepcopy(old)
    seen = []
    for task in expected["tasks"].values():
        for row in task["questions"]:
            if row["question_id"] in CHANGES:
                seen.append(row["question_id"])
        task["questions"] = rewrite_rows(task["questions"])
    _require(sorted(seen) == sorted(CHANGES), "bank_allowlist_coverage")
    _require(new == expected, "bank_changed_beyond_exact_wording")
    return {"old_bank_sha256": OLD_BANK_SHA256, "new_bank_sha256": file_sha(new_path)}


def verify_revision(*, version, case, old_checkout, new_checkout, old_bindings,
                    new_bindings, old_public, old_items, new_public, new_items):
    """Return proof plus separately sealable pre-review/static contract files."""
    _require(version == VERSION, "unknown_revision")
    old_bank = Path(old_checkout) / "src/agentbench" / BANK_RELATIVE
    new_bank = Path(new_checkout) / "src/agentbench" / BANK_RELATIVE
    bank = verify_bank_revision(old_bank, new_bank)
    for bindings, digest in ((old_bindings, bank["old_bank_sha256"]), (new_bindings, bank["new_bank_sha256"])):
        _require(bindings["id24_compiler_files"].get(BANK_RELATIVE) == digest, "bank_binding_mismatch")
    module_sha = file_sha(Path(__file__))
    _require(new_bindings["id24_compiler_files"].get("id24/question_revision.py") == module_sha, "revision_module_not_bound")
    from .questions import build_questions
    current = build_questions(case)
    new_contract = {"headers": headers(current["private_items"]), "public": current["public_questions"]}
    old_contract = {key: rewrite_rows(value, reverse=True) for key, value in new_contract.items()}
    _require(fingerprint(old_contract) == old_bindings["question_contract_sha256"], "old_static_contract_not_identical")
    _require(fingerprint(new_contract) == new_bindings["question_contract_sha256"], "new_static_contract_not_identical")
    _require(isinstance(old_public, dict) and set(old_public) == {"items"}, "invalid_original_public")
    old_before = {"public": old_public, "headers": headers(old_items)}
    new_before = {"public": {"items": new_public}, "headers": headers(new_items)}
    expected = {"public": {"items": rewrite_rows(old_public["items"])}, "headers": rewrite_rows(headers(old_items))}
    _require(new_before == expected, "unreviewed_contract_changed_beyond_exact_wording")
    applied = [{"question_id": row["question_id"], "old_question_en": CHANGES[row["question_id"]][0],
                "new_question_en": CHANGES[row["question_id"]][1]}
               for row in old_public["items"] if row["question_id"] in CHANGES]
    evidence = {"private/question_revision/old_static_contract.json": old_contract,
                "private/question_revision/new_static_contract.json": new_contract,
                "private/question_revision/old_pre_review.json": old_before,
                "private/question_revision/new_pre_review.json": new_before}
    proof = {"version": VERSION, **bank, "module_sha256": module_sha, "applied_changes": applied,
             "old_question_contract_sha256": fingerprint(old_contract),
             "new_question_contract_sha256": fingerprint(new_contract),
             "evidence": {path: {"content_sha256": fingerprint(value)} for path, value in evidence.items()}}
    return proof, evidence
