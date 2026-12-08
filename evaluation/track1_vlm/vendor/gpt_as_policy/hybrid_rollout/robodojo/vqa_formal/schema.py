"""Validate evaluator contracts and exact source evidence; never infer truth."""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping

SCORING_TYPES = frozenset(("scalar_exact", "enum_exact", "object_fact_units",
    "binding_units", "structured_semantic_units", "multiset_f1", "sequence_pairs",
    "equation_tokens", "point3d_2cm", "C_plan_partial"))
UNIT_TYPES = frozenset(("object_fact_units", "binding_units", "structured_semantic_units"))


class ContractError(ValueError):
    """Evaluator data/configuration error; never a model's zero score."""


class EvidenceError(ValueError):
    """Normalization evidence is invalid or unsupported by the submitted answer."""


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def nonempty(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"{label} must be a nonempty string")
    return value


def unique_ids(entries, label):
    if not isinstance(entries, list):
        raise ContractError(f"{label} must be a list")
    ids = [nonempty(e.get("id"), label + ".id") for e in entries if isinstance(e, dict)]
    if len(ids) != len(entries) or len(set(ids)) != len(ids):
        raise ContractError(f"{label} must contain mappings with unique IDs")
    return set(ids)


def xyz(value, label="coordinate"):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ContractError(f"{label} must contain three numbers")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
           for v in value):
        raise ContractError(f"{label} must contain finite numbers")
    return [float(v) for v in value]


def validate_item(item):
    if not isinstance(item, Mapping):
        raise ContractError("item must be a mapping")
    for key in ("instance_id", "task_name", "question_id", "dimension",
                "aggregation_group", "question_en"):
        nonempty(item.get(key), key)
    if item["dimension"] not in ("A", "B", "C"):
        raise ContractError("dimension must be A, B or C")
    if isinstance(item.get("layout_id"), bool) or not isinstance(item.get("layout_id"), int):
        raise ContractError("layout_id must be an integer")
    kind = item.get("scoring_type")
    if kind not in SCORING_TYPES:
        raise ContractError("unknown scoring_type")
    eligibility = item.get("eligibility")
    if not isinstance(eligibility, dict) or eligibility.get("status") not in (
            "eligible", "ineligible", "pending"):
        raise ContractError("explicit eligibility status is required")
    if eligibility["status"] != "eligible":
        nonempty(eligibility.get("reason"), "eligibility.reason")
        return item
    ref = item.get("reference")
    if not isinstance(ref, dict):
        raise ContractError("eligible item requires reference")
    if kind == "scalar_exact":
        value = ref.get("value")
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ContractError("scalar reference must be a nonnegative integer")
    elif kind == "enum_exact":
        if "value" not in ref and not ref.get("accepted_values"):
            raise ContractError("enum reference needs value or accepted_values")
    elif kind in ("multiset_f1", "sequence_pairs", "equation_tokens"):
        values = ref.get("sequences") if kind == "sequence_pairs" and "sequences" in ref else [ref.get("value")]
        if not isinstance(values, list) or not values or any(not isinstance(v, list) for v in values):
            raise ContractError("token reference must be a list, or sequences a list of lists")
        if kind != "multiset_f1" and any(not v for v in values):
            raise ContractError("empty sequence/equation requires ineligible status")
    elif kind in UNIT_TYPES:
        unique_ids(ref.get("required_units"), "required_units")
        if not ref["required_units"]:
            raise ContractError("empty units require ineligible status")
        for unit in ref["required_units"]:
            nonempty(unit.get("text_en"), "required_unit.text_en")
    elif kind == "point3d_2cm":
        unique_ids(ref.get("objects"), "objects")
        if not ref["objects"]:
            raise ContractError("empty coordinates require ineligible status")
        for obj in ref["objects"]:
            xyz(obj.get("center_m"), "reference center")
        if ref.get("frame", "environment_origin") != "environment_origin":
            raise ContractError("reference frame must be environment_origin")
    elif kind == "C_plan_partial":
        unique_ids(ref.get("variants"), "variants")
        if not ref["variants"]:
            raise ContractError("plan requires at least one coherent reference")
        fact_ids = unique_ids(ref.get("grounded_facts", []), "grounded_facts")
        for variant in ref["variants"]:
            ids = unique_ids(variant.get("nodes"), "plan nodes")
            if not ids:
                raise ContractError("empty plan requires ineligible status")
            for node in variant["nodes"]:
                nonempty(node.get("text_en"), "plan node.text_en")
                if not set(node.get("critical_fact_ids", [])).issubset(fact_ids):
                    raise ContractError("critical fact ID is not frozen")
            validate_edges(variant.get("edges"), ids, "reference edges", acyclic=True)
    return item


def validate_edges(edges, ids, label, *, acyclic=False):
    if not isinstance(edges, list):
        raise ContractError(label + " must be an explicit list")
    normalized = []
    for pair in edges:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2 or any(p not in ids for p in pair):
            raise ContractError(label + " references unknown IDs")
        normalized.append(tuple(pair))
    if acyclic:
        closure = transitive_closure(ids, normalized)
        if any((node, node) in closure for node in ids):
            raise ContractError(label + " must be acyclic")
    return normalized


def transitive_closure(ids, edges):
    outgoing = {node: set() for node in ids}
    for a, b in edges:
        outgoing[a].add(b)
    closure = set()
    for start in ids:
        pending, seen = list(outgoing[start]), set()
        while pending:
            node = pending.pop()
            if node not in seen:
                seen.add(node)
                pending.extend(outgoing[node] - seen)
        closure.update((start, destination) for destination in seen)
    return closure


def span_for(answer, quote, occurrence=0):
    """Create exact character offsets, including repeated mentions deterministically."""
    start = -1
    for _ in range(occurrence + 1):
        start = answer.find(quote, start + 1)
        if start < 0:
            raise EvidenceError("quote absent from answer")
    return {"start": start, "end": start + len(quote), "quote": quote}


def validate_span(answer, span, *, allow_absent=False):
    if span is None and allow_absent:
        return None
    if not isinstance(span, dict) or set(span) != {"start", "end", "quote"}:
        raise EvidenceError("span requires exactly start, end, quote")
    start, end, quote = span["start"], span["end"], span["quote"]
    if isinstance(start, bool) or isinstance(end, bool) or not isinstance(start, int) or not isinstance(end, int):
        raise EvidenceError("span offsets must be integers")
    if not isinstance(quote, str) or not quote or not 0 <= start < end <= len(answer):
        raise EvidenceError("span offsets/quote invalid")
    if answer[start:end] != quote:
        raise EvidenceError("evidence quote does not equal answer slice")
    return span


def validate_manifest(manifest):
    items = manifest.get("items") if isinstance(manifest, dict) else manifest
    if not isinstance(items, list) or not items:
        raise ContractError("manifest requires nonempty items")
    seen = set()
    for item in items:
        validate_item(item)
        if item["instance_id"] in seen:
            raise ContractError("duplicate instance_id")
        seen.add(item["instance_id"])
    return items

