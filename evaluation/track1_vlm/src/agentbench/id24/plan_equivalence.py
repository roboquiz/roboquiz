"""Explicit ID24-only legal numerical plan constraints, additive to frozen v3.

This checks what a plan states, not whether a physical trajectory can achieve
it. It never supplies missing parameters or changes object/action/order rules.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path
import re

from ..storage import file_sha, read_json

PATH = Path(__file__).parents[1] / "data/id24.plan-equivalences.v1.json"
POLICY = read_json(PATH)
VERSION = POLICY["version"]
SHA256 = file_sha(PATH)


def receipt(case_contract_sha256):
    return dict(version=VERSION, table_sha256=SHA256,
                implementation_sha256=file_sha(Path(__file__)),
                base_grader_revision=POLICY["base_grader_revision"],
                case_contract_sha256=case_contract_sha256)


def active_policy(item):
    """Return a validated explicit opt-in; legacy/unmarked items are untouched."""
    value = item.get("id24_plan_policy")
    if value is None:
        return None
    task, layout = item.get("task_name"), item.get("layout_id")
    binding = item.get("provenance", {}).get("case_contract_sha256")
    if (task not in POLICY["tasks"] or item.get("dimension") != "C"
        or item.get("aggregation_group") != "C1" or item.get("scoring_type") != "C_plan_partial"
        or item.get("truth_mode") != "runtime" or _release_case_prefix(item) is None
        or not isinstance(binding, str) or re.fullmatch(r"[0-9a-f]{64}", binding) is None
        or not item.get("instance_id", "").startswith(_release_case_prefix(item))
        or value != receipt(binding)):
        raise ValueError("id24_plan_policy_binding_invalid")
    return copy.deepcopy(value)


def invalid_parameter_types(task, parameters):
    """New numerical fields keep strict JSON types, including integer counts."""
    for key in POLICY["tasks"][task]:
        if key not in parameters:
            continue
        value = parameters[key]
        if key == "count":
            if type(value) is not int:
                return True
        elif not _finite_number(value):
            return True
    return False


def _finite_number(value):
    # Arbitrary-size JSON integers are finite; converting them to float solely
    # to check finiteness can overflow and would invent an unsupported horizon.
    return type(value) is int or type(value) is float and math.isfinite(value)


def contradictory_actor(task, node):
    """An explicitly fixed/reference Mirror actor cannot be moved as loose.

    Inspect only the object's leading identity or typed group. Descriptions
    such as 'loose short board matching the reference' and target parameters
    still use the normal matcher. A contradiction is content, not JSON format.
    """
    if task != "mirror_pair_layout" or node.get("action") not in {"place", "orient"}:
        return False
    obj = node.get("object")
    terms = [obj] if isinstance(obj, str) else [obj.get(k) for k in ("kind", "name", "group")] if isinstance(obj, dict) else []
    for term in terms:
        if not isinstance(term, str):
            continue
        words = re.findall(r"[a-z0-9]+", term.lower())
        while words and words[0] in {"a", "an", "the", "both", "two"}:
            words.pop(0)
        if words and words[0] in {"reference", "fixed"}:
            return True
    return False


def normalize_for_reference(task, predicted, reference):
    """Return an equivalent parameter dict, or None for invalid constraints.

    Only present fields already required by this matched reference node can
    be normalized. The caller still applies the original v3 parameter matcher.
    """
    expected = reference["parameters"]
    if invalid_parameter_types(task, predicted):
        return None
    result = copy.deepcopy(predicted)
    # Boolean constraints cannot be supplied as integer/string approximations.
    for key, want in expected.items():
        if isinstance(want, bool) and (type(predicted.get(key)) is not bool or predicted[key] is not want):
            return None
    keys = set(POLICY["tasks"][task]) & set(expected) & set(predicted)
    for key in keys:
        value, want, rule = predicted[key], expected[key], POLICY["rules"][key]
        if rule["relation"] == "positive_integer_modulo":
            if (reference["action"] != "press" or reference["object"].get("kind") != "button"
                or type(want) is not int or want <= 0 or value <= 0
                or value % rule["modulus"] != want % rule["modulus"]):
                return None
        else:
            if not _finite_number(want):
                raise ValueError("id24_reference_numeric_constraint_invalid")
            if ("minimum" in rule and value < rule["minimum"]
                or "minimum_exclusive" in rule and value <= rule["minimum_exclusive"]
                or "maximum" in rule and value > rule["maximum"]
                or rule["relation"] == "at_least" and value < want
                or rule["relation"] == "at_most" and value > want):
                return None
        result[key] = want
    if {"height_delta_min_m", "height_delta_max_m"} <= set(expected):
        low, high = predicted.get("height_delta_min_m"), predicted.get("height_delta_max_m")
        if low is not None and high is not None and low > high:
            return None
    return result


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
