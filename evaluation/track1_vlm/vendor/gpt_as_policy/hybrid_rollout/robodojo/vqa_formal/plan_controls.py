"""Recognize proven loop-control closures without inventing extra actions.

Only an unmatched, source-preserving pure closure of an already correctly
matched explicit loop is neutral. Repeated physical operations remain actions.
"""
from __future__ import annotations

import re


HEADER = re.compile(r"For\s+(every|each)\s+([a-z][a-z '\-]*)[.]?", re.I)
CLOSURE = re.compile(r"Repeat\s+(?:(?:this|the)\s+(?:process|steps?)\s+)?for\s+(all|every|each)\s+([a-z][a-z '\-]*)[.]?", re.I)
ROLE_MODIFIERS = {"movable", "stacking", "toy", "digit", "number", "building", "target", "required"}


def _phrase(text):
    return re.sub(r"\s+", " ", str(text).strip().lower()).rstrip(".")


def _singular_words(text):
    words = _phrase(text).split()
    if words and words[-1].endswith("s") and not words[-1].endswith("ss"):
        words[-1] = words[-1][:-1]
    return words


def _same_scope(header, closure, reference):
    first, last = _singular_words(header), _singular_words(closure)
    if first == last:
        return True
    if len(last) != 1 or not first or first[-1] != last[-1] or not set(first[:-1]).issubset(ROLE_MODIFIERS):
        return False
    # Omitted task-role modifiers are safe only when the frozen matched scope
    # itself declares a plain quantified noun as an acceptable equivalent.
    terms = [reference.get("text_en", "")] + reference.get("acceptable_equivalents", [])
    for term in terms:
        match = re.fullmatch(r"(?:for\s+)?(?:all|each|every)\s+([a-z][a-z '\-]*)[.]?", _phrase(term), re.I)
        if match and _singular_words(match.group(1)) == last:
            return True
    return False


def neutral_loop_closures(sources, predicted, correct_matches, required, explicitly_matched):
    headers = []
    for reference_id, predicted_id in correct_matches:
        node, reference = predicted[predicted_id], required[reference_id]
        source = sources[node["source_id"]]
        match = HEADER.fullmatch(source["span"]["quote"])
        if not match or not reference.get("macro_entailment_allowed") or _phrase(source.get("text_en")) != _phrase(source["span"]["quote"]):
            continue
        attrs = source.get("attributes", {})
        if set(attrs) - {"selector", "quantity"} or _phrase(attrs.get("quantity", "")) != match.group(1).lower():
            continue
        if _phrase(attrs.get("selector", "")) != _phrase(match.group(1) + " " + match.group(2)):
            continue
        headers.append((source, reference, match.group(2)))
    neutral, audit = set(), []
    for node_id, node in predicted.items():
        if node_id in explicitly_matched:
            continue
        source = sources[node["source_id"]]
        closure = CLOSURE.fullmatch(source["span"]["quote"])
        if not closure or _phrase(source.get("action")) not in {"repeat", "loop_closure"}:
            continue
        if _phrase(node.get("action")) != _phrase(source.get("action")) or _phrase(node.get("text_en")) != _phrase(source.get("text_en")):
            continue
        if _phrase(source.get("text_en")) != _phrase(source["span"]["quote"]):
            continue
        attrs = source.get("attributes", {})
        if set(attrs) - {"selector", "quantity"} or set(node.get("attributes", {})) - {"selector", "quantity"}:
            continue
        if _phrase(attrs.get("quantity", "")) != closure.group(1).lower() or _phrase(attrs.get("selector", "")) != _phrase(closure.group(1) + " " + closure.group(2)):
            continue
        compatible = [(header, reference) for header, reference, scope in headers
            if header["span"]["end"] <= source["span"]["start"] and _same_scope(scope, closure.group(2), reference)]
        if not compatible:
            continue
        # The nearest matched loop scope is the governing loop. A mismatched
        # nearer loop cannot be bypassed in favor of an older compatible one.
        preceding = [entry for entry in sources.values() if HEADER.fullmatch(entry["span"]["quote"])
            and entry["span"]["end"] <= source["span"]["start"]]
        nearest = max(preceding, key=lambda entry: entry["span"]["start"])
        if nearest["id"] not in {header["id"] for header, _ in compatible}:
            continue
        neutral.add(node_id)
        audit.append({"predicted_id": node_id, "source_id": source["id"],
            "loop_header_source_id": nearest["id"], "source_span": source["span"],
            "loop_header_span": nearest["span"], "method": "proven_pure_loop_control_closure",
            "reason": "Same quantified scope as a correctly matched explicit loop; no additional operation, target or repeat count."})
    return neutral, audit
