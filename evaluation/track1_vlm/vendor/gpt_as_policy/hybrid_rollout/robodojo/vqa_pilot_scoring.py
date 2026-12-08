"""Small deterministic scoring kernel for the recorded initial-VQA pilot.

This module consumes *already normalized and audited evidence*. It never reads
images, infers visibility, extracts prose, selects a semantic match, contacts a
model, or executes a robot. Callers must freeze required facts, filter legitimate
optional/exempt observations, expand macros/loops, and supply one coherent
reference variant before calling these functions.

``None`` ground truth/evidence means unavailable grading, not a candidate error.
``None`` predictions mean an empty answer to an otherwise valid question; API
failures must be kept out of scoring by the caller. A genuine empty list truth
can score 1, whereas an empty eligible sequence/plan is ineligible.
"""

from collections import Counter
from collections.abc import Iterable
import math
from typing import Any


def _not_scored(reason: str, *, status: str = "pending") -> dict[str, Any]:
    return {"score": None, "status": status, "reason": reason}


def _count(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be a normalized nonnegative integer")
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")
    return value


def _tokens(value: Iterable | None, name: str, *, allow_missing: bool = False) -> list:
    if value is None:
        return []
    if isinstance(value, (str, bytes, dict)):
        raise TypeError(f"{name} must be a token sequence, not raw text or a mapping")
    result = list(value)
    for token in result:
        if token is None and allow_missing:
            continue
        if isinstance(token, bool) or not isinstance(token, (str, int, float)):
            raise TypeError(f"{name} tokens must be normalized strings or numbers")
        if isinstance(token, float) and not math.isfinite(token):
            raise ValueError(f"{name} tokens must be finite")
    return result


def score_units(correct: int | None, required: int | None, bad_extra: int = 0) -> dict:
    """Compute T/(N+F); a wrong existing slot is not an extra false positive."""
    if required is None:
        return _not_scored("required_units_unavailable")
    n = _count(required, "required")
    if n == 0:
        return _not_scored("no_eligible_required_units", status="ineligible")
    if correct is None:
        return _not_scored("normalized_correct_count_unavailable")
    t, f = _count(correct, "correct"), _count(bad_extra, "bad_extra")
    if t > n:
        raise ValueError("correct cannot exceed required")
    return {
        "score": t / (n + f),
        "status": "scored",
        "correct": t,
        "required": n,
        "bad_extra": f,
        "missing_or_wrong": n - t,
    }


def score_scalar(required: int | None, predicted: int | None) -> dict:
    """Compare normalized integers, without parsing words or allowing +/-1."""
    if required is None:
        return _not_scored("scalar_ground_truth_unavailable")
    expected = _count(required, "required")
    if predicted is None:
        return {"score": 0.0, "status": "scored", "required": expected, "predicted": None}
    if isinstance(predicted, bool) or not isinstance(predicted, int):
        raise TypeError("predicted must be a normalized integer")
    # A negative integer is an ordinary incorrect count, not a grader fault.
    actual = predicted
    return {"score": float(actual == expected), "status": "scored", "required": expected, "predicted": actual}


def _multiset_counts(required: list, predicted: list) -> dict:
    r, p = Counter(required), Counter(predicted)
    tp = sum((r & p).values())
    fp, fn = len(predicted) - tp, len(required) - tp
    denominator = 2 * tp + fp + fn
    return {
        "score": 2 * tp / denominator if denominator else 1.0,
        "status": "scored",
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "required": len(required),
        "predicted": len(predicted),
        "precision": tp / len(predicted) if predicted else float(not required),
        "recall": tp / len(required) if required else 1.0,
    }


def score_multiset(required: Iterable | None, predicted: Iterable | None) -> dict:
    """Compute one-to-one multiset F1; category de-duplication is upstream.

    Real optional hidden objects must be filtered using frozen annotations before
    this call. A novel token is not assumed to be a correct hidden object.
    """
    if required is None:
        return _not_scored("multiset_ground_truth_unavailable")
    return _multiset_counts(_tokens(required, "required"), _tokens(predicted, "predicted"))


def score_sequence(required: Iterable | None, predicted: Iterable | None) -> dict:
    """Compute member-F1 times (0.5+0.5*relative-order accuracy).

    Without public unique instance labels, reference labels appearing more than
    once are excluded from order comparisons (but retain their multiplicity in
    member F1). Give unique public IDs upstream to measure those instance pairs.
    A unique required label repeated in a prediction is bound to its *first*
    occurrence, never the most favorable one; further copies remain extras.
    """
    if required is None:
        return _not_scored("sequence_ground_truth_unavailable")
    r, p = _tokens(required, "required"), _tokens(predicted, "predicted")
    if not r:
        return _not_scored("no_eligible_required_members", status="ineligible")
    result = _multiset_counts(r, p)
    membership_f1 = result["score"]
    occurrences = Counter(r)
    unambiguous = [token for token in r if occurrences[token] == 1]
    reference_pairs = [
        (left, right)
        for i, left in enumerate(unambiguous)
        for right in unambiguous[i + 1 :]
    ]
    first_position = {}
    for position, token in enumerate(p):
        first_position.setdefault(token, position)
    matched_pairs = [(a, b) for a, b in reference_pairs if a in first_position and b in first_position]
    correct = sum(first_position[a] < first_position[b] for a, b in matched_pairs)
    k, comparable = len(reference_pairs), len(matched_pairs)
    order = correct / comparable if comparable else None
    effective = order if order is not None else float(k == 0)
    result.update({
        "score": membership_f1 * (0.5 + 0.5 * effective),
        "membership_f1": membership_f1,
        "pairwise_order": order,
        "order_effective": effective,
        "reference_order_pairs": k,
        "matched_order_pairs": comparable,
        "correct_order_pairs": correct,
        "pair_coverage": comparable / k if k else None,
        "excluded_reference_pairs": len(r) * (len(r) - 1) // 2 - k,
        "prediction_duplicate_order_policy": "first_occurrence_no_posthoc_optimization",
        "exact_accuracy": float(membership_f1 == 1 and effective == 1),
    })
    return result


def score_equation(required: Iterable | None, predicted: Iterable | None) -> dict:
    """Compare normalized whole tokens at fixed slots; do not solve the blank.

    Operator aliases are normalized upstream. A ``None`` predicted slot is an
    audited omitted token, preserving later slots instead of shifting them.
    """
    if required is None:
        return _not_scored("equation_ground_truth_unavailable")
    r = _tokens(required, "required")
    p = _tokens(predicted, "predicted", allow_missing=True)
    if not r:
        return _not_scored("no_eligible_required_tokens", status="ineligible")
    correct = sum(i < len(p) and p[i] is not None and p[i] == token for i, token in enumerate(r))
    result = score_units(correct, len(r), max(0, len(p) - len(r)))
    result["equation_exact_accuracy"] = float(len(p) == len(r) and correct == len(r))
    return result


def _node_ids(value: Iterable | None, name: str) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (str, bytes, dict)):
        raise TypeError(f"{name} must be a sequence of unique node IDs")
    result = list(value)
    if any(not isinstance(node, str) or not node for node in result):
        raise TypeError(f"{name} node IDs must be nonempty strings")
    if len(set(result)) != len(result):
        raise ValueError(f"{name} contains duplicate node IDs")
    return result


def _pairs(value: Iterable | None, name: str, left: set[str], right: set[str]) -> list[tuple[str, str]]:
    if value is None:
        return []
    if isinstance(value, (str, bytes, dict)):
        raise TypeError(f"{name} must be a sequence of ID pairs")
    result = []
    for pair in value:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise TypeError(f"{name} entries must be two-element ID pairs")
        a, b = pair
        if not isinstance(a, str) or not isinstance(b, str) or a not in left or b not in right:
            raise ValueError(f"{name} references an unknown node ID")
        result.append((a, b))
    return result


def _closure(nodes: list[str], edges: list[tuple[str, str]]) -> set[tuple[str, str]]:
    outgoing = {node: set() for node in nodes}
    for a, b in edges:
        outgoing[a].add(b)
    closure = set()
    for start in nodes:
        pending = list(outgoing[start])
        seen = set()
        while pending:
            node = pending.pop()
            if node not in seen:
                seen.add(node)
                pending.extend(outgoing[node] - seen)
        closure.update((start, destination) for destination in seen)
    return closure


def score_plan(
    required_nodes: Iterable | None,
    predicted_nodes: Iterable | None,
    matched_pairs: Iterable | None,
    reference_edges: Iterable | None,
    predicted_before: Iterable | None,
) -> dict:
    """Score audited semantic action matches separately from chronology.

    Node IDs identify *expanded semantic units*, not sentences. ``matched_pairs``
    is (reference-ID, predicted-ID), one-to-one; the kernel does not infer it.
    ``reference_edges`` and ``predicted_before`` use IDs in their respective
    graphs. Before relations may encode audited macro entailments. A cyclic
    reference is a grading fault. A cyclic prediction does not lose content but
    cannot satisfy a pair for which both before directions are asserted/implied.
    """
    if required_nodes is None:
        return _not_scored("required_nodes_unavailable")
    required = _node_ids(required_nodes, "required_nodes")
    if not required:
        return _not_scored("no_eligible_required_nodes", status="ineligible")
    predicted = _node_ids(predicted_nodes, "predicted_nodes")
    if matched_pairs is None:
        return _not_scored("normalized_matching_evidence_unavailable")
    if reference_edges is None:
        return _not_scored("reference_order_unavailable")
    if predicted_before is None:
        return _not_scored("predicted_order_evidence_unavailable")
    rset, pset = set(required), set(predicted)
    matches = _pairs(matched_pairs, "matched_pairs", rset, pset)
    if len({a for a, _ in matches}) != len(matches) or len({b for _, b in matches}) != len(matches):
        raise ValueError("matched_pairs must be one-to-one without repeated pairs")
    ref = _closure(required, _pairs(reference_edges, "reference_edges", rset, rset))
    if any((node, node) in ref for node in required):
        raise ValueError("reference_edges must be acyclic")
    before = _closure(predicted, _pairs(predicted_before, "predicted_before", pset, pset))
    bound = dict(matches)
    comparable = [(a, b) for a, b in ref if a in bound and b in bound]
    correct = sum((bound[a], bound[b]) in before and (bound[b], bound[a]) not in before for a, b in comparable)
    contradictory = sum((bound[a], bound[b]) in before and (bound[b], bound[a]) in before for a, b in comparable)
    n, prediction_count, m = len(required), len(predicted), len(matches)
    as_f1 = 2 * m / (n + prediction_count)
    poa = correct / len(comparable) if comparable else None
    effective = poa if poa is not None else float(not ref)
    return {
        "score": as_f1 * (0.5 + 0.5 * effective),
        "status": "scored",
        "as_f1": as_f1,
        "poa": poa,
        "poa_effective": effective,
        "required_nodes": n,
        "predicted_nodes": prediction_count,
        "matched_nodes": m,
        "missing_nodes": n - m,
        "unmatched_predictions": prediction_count - m,
        "reference_order_pairs": len(ref),
        "matched_order_pairs": len(comparable),
        "correct_order_pairs": correct,
        "contradictory_order_pairs": contradictory,
        "constraint_coverage": len(comparable) / len(ref) if ref else None,
        "content_precision": m / prediction_count if prediction_count else 0.0,
        "content_recall": m / n,
        "spa": float(as_f1 == 1 and correct == len(ref)),
    }
