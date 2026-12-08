"""Question-scoped ID24 vocabulary; no changes to the frozen v3 word tables."""
from __future__ import annotations

import copy
from pathlib import Path
import re

from ..storage import file_sha, fingerprint, read_json

PATH = Path(__file__).parents[1] / "data/id24.word-equivalences.v1.json"
POLICY = read_json(PATH)


def _values(value, path):
    if not path:
        if isinstance(value, dict):
            return [value[k] for k in ("kind", "category") if k in value]
        return [value]
    key, *rest = path
    if key == "*":
        return [v for item in value for v in _values(item, rest)] if isinstance(value, list) else []
    return _values(value[key], rest) if isinstance(value, dict) and key in value else []


def _reference(item):
    reference = item["reference"]
    return {
        "value": reference.get("value"), "values": reference.get("value"),
        "facts": [u["canonical_fact"] for u in reference.get("required_units", []) if "canonical_fact" in u],
        "steps": [node for variant in reference.get("canonical_plan", {}).get("variants", []) for node in variant["nodes"]],
    }


def _rules(item):
    reference = _reference(item)
    return [rule for rule in POLICY["questions"].get(item["question_id"], [])
            if rule["canonical"] in _values(reference, rule["path"])]


def _receipt(item):
    return {"version": POLICY["version"], "table_sha256": file_sha(PATH),
            "implementation_sha256": file_sha(Path(__file__)),
            "base_grader_revision": POLICY["base_grader_revision"],
            "case_contract_sha256": item["provenance"]["case_contract_sha256"],
            "question_id": item["question_id"], "reference_sha256": fingerprint(item["reference"])}


def bind_item(item):
    """Add only equivalences whose canonical term occurs in this reference."""
    applicable = _rules(item)
    if not applicable:
        return item
    for rule in applicable:
        if rule["mode"] != "reference":
            continue
        field = "token_aliases" if rule["path"][0] == "values" else "aliases"
        terms = item["reference"].setdefault(field, {}).setdefault(rule["canonical"], [])
        terms.extend(word for word in rule["aliases"] if word not in terms)
    item["id24_word_policy"] = _receipt(item)
    return item


def active_policy(item):
    value = item.get("id24_word_policy")
    if value is None:
        return None
    task, layout = item.get("task_name"), item.get("layout_id")
    binding = item.get("provenance", {}).get("case_contract_sha256")
    if (item.get("truth_mode") != "runtime" or _release_case_prefix(item) is None
        or not isinstance(binding, str) or re.fullmatch(r"[0-9a-f]{64}", binding) is None
        or not item.get("question_id", "").startswith(str(task) + ".")
        or not item.get("instance_id", "").startswith(_release_case_prefix(item))
        or not _rules(item) or value != _receipt(item)):
        raise ValueError("id24_word_policy_binding_invalid")
    return copy.deepcopy(value)


def _phrase(value):
    if not isinstance(value, str):
        return None
    words = re.sub(r"\s+", " ", value.lower().replace("_", " ").replace("-", " ")).strip()
    return re.sub(r"^(?:a|an|the) ", "", words)


def normalize_answer(item, answer):
    """Normalize complete approved phrases in their declared semantic fields.

    No missing fields are filled. Other attributes, numbers, order, IDs and
    unknown fields survive unchanged for the original strict validator.
    """
    if active_policy(item) is None:
        return answer, []
    result, changes = copy.deepcopy(answer), []

    def apply(value, path, rule, location=()):
        if not path:
            if isinstance(value, str) and _phrase(value) in {_phrase(v) for v in rule["aliases"]}:
                changes.append({"path": list(location), "from": value, "to": rule["canonical"]})
                return rule["canonical"]
            return value
        key, *rest = path
        if key == "*" and isinstance(value, list):
            return [apply(v, rest, rule, location + (i,)) for i, v in enumerate(value)]
        if isinstance(value, dict) and key in value:
            value[key] = apply(value[key], rest, rule, location + (key,))
        return value

    for rule in _rules(item):
        if rule["mode"] == "normalize":
            result = apply(result, rule["path"], rule)
    return result, changes


def _release_case_prefix(item):
    """``<release>/<task>/<slot>/`` for an ID24 or OOD24 item, else None."""
    from .manifest import RELEASES, ManifestError, case_key
    instance = item.get("instance_id", "")
    release = instance.split("/", 1)[0]
    layout = item.get("layout_id")
    if release not in RELEASES or type(layout) is not int or layout not in RELEASES[release]["layout_ids"]:
        return None
    try:
        return case_key(release, item.get("task_name"), layout) + "/"
    except ManifestError:
        return None
