"""OOD24 VQA variant tags: which questions are the ID template and which changed.

Every OOD question carries a tag naming its family, axis and variant. Only
the frozen variant policy may change public wording; references are always
recompiled from the case's own reset and program.
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

POLICY_PATH = Path(__file__).parents[1] / "data/ood24.vqa-variants.v1.json"


@lru_cache(maxsize=1)
def _policy():
    raw = POLICY_PATH.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def has_clutter(ood):
    note = _policy()[0]["clutter_scope_note"]
    condition = ood.get("condition") or {}
    return (ood.get("axis") in note["applies_to_axes"]
            or any(op.get("op") in note["applies_when_stage_ops"] for op in condition.get("stage_ops") or [])
            or any(row.get("kind") in note["applies_when_case_borne"] for row in condition.get("case_borne") or []))


def variant(case, question_id):
    """Return None for ID24 records, else the OOD tag for one template."""
    ood = case.get("ood24")
    if ood is None:
        return None
    policy, digest = _policy()
    tag = {"release": ood["release"], "family": ood["family"], "slot": ood["slot"], "axis": ood["axis"],
           "variant": policy["default_variant"], "policy_sha256": digest}
    note = policy["clutter_scope_note"]
    if question_id in note["templates"] and has_clutter(ood):
        tag.update(variant=note["variant"], prefix=note["text"])
    return tag


def apply(text, tag):
    return text if not tag or not tag.get("prefix") else f"{tag['prefix']} {text}"
