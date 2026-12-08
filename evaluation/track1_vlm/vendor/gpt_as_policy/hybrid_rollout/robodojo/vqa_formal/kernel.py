"""Type-specific invariant formula engine, consuming normalized evidence only."""
from __future__ import annotations

import math
import statistics

from ..vqa_pilot_scoring import (score_scalar, score_units, score_multiset,
    score_sequence as _pilot_score_sequence, score_equation, score_plan)
from .schema import ContractError, xyz


def score_enum(accepted_values, predicted):
    return {"status": "scored", "score": float(predicted in accepted_values),
            "predicted": predicted}


def score_sequence(required, predicted, *, required_pairs=None):
    """Frozen observability may exclude uncertain order pairs, not their members."""
    result = _pilot_score_sequence(required, predicted)
    if required_pairs is None or result["status"] != "scored":
        return result
    from collections import Counter
    counts = Counter(required)
    pairs, seen = [], set()
    for pair in required_pairs:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ContractError("required_pairs entries must contain two tokens")
        left, right = pair
        if left == right or counts[left] != 1 or counts[right] != 1:
            raise ContractError("frozen comparable pair needs unique required members")
        if (left, right) in seen or (right, left) in seen:
            raise ContractError("duplicate or contradictory frozen order pair")
        if required.index(left) >= required.index(right):
            raise ContractError("frozen order pair disagrees with reference sequence")
        seen.add((left, right))
        pairs.append((left, right))
    positions = {}
    for i, member in enumerate(predicted):
        positions.setdefault(member, i)
    comparable = [(a, b) for a, b in pairs if a in positions and b in positions]
    correct = sum(positions[a] < positions[b] for a, b in comparable)
    order = correct / len(comparable) if comparable else None
    effective = order if order is not None else float(not pairs)
    total = len(required) * (len(required) - 1) // 2
    result.update({"score": result["membership_f1"] * (.5 + .5 * effective),
        "pairwise_order": order, "order_effective": effective,
        "reference_order_pairs": len(pairs), "matched_order_pairs": len(comparable),
        "correct_order_pairs": correct, "pair_coverage": len(comparable) / len(pairs) if pairs else None,
        "excluded_reference_pairs": total - len(pairs),
        "reference_pair_observability_coverage": len(pairs) / total if total else None,
        "exact_accuracy": float(result["membership_f1"] == 1 and effective == 1)})
    return result


def score_points(objects, predicted, *, exempt_ids=(), exempt_objects=(), frame="environment_origin"):
    """Bind by public identity, never by coordinate proximity; first duplicate wins."""
    if not objects:
        return {"status": "ineligible", "score": None, "reason": "no_required_objects"}
    reference = {obj["id"]: xyz(obj["center_m"]) for obj in objects}
    if len(reference) != len(objects):
        raise ContractError("reference coordinate IDs must be unique")
    exempt_reference = {obj["id"]: xyz(obj["center_m"]) for obj in exempt_objects}
    if len(exempt_reference) != len(exempt_objects) or set(exempt_reference) & set(reference):
        raise ContractError("exempt coordinate IDs must be unique and distinct from required")
    exempt, assigned, extras = set(exempt_ids), {}, 0
    seen_exempt, exempt_neutral, exempt_bad = set(), 0, 0
    for entry in predicted:
        identity = entry["object_id"]
        center = xyz(entry["center_m"], "prediction center")
        if identity in exempt_reference:
            valid = (identity not in seen_exempt and frame == "environment_origin" and
                     math.dist(exempt_reference[identity], center) <= .02 + 1e-12)
            seen_exempt.add(identity)
            if valid:
                exempt_neutral += 1
            else:
                extras += 1
                exempt_bad += 1
            continue
        if identity in exempt:
            continue
        if identity not in reference or identity in assigned:
            extras += 1
            continue
        assigned[identity] = center
    errors = {identity: math.dist(reference[identity], value) for identity, value in assigned.items()}
    # Invalid explicitly submitted frame is an ordinary wrong coordinate answer.
    valid_frame = frame == "environment_origin"
    denominator = len(reference) + extras
    def hits(tolerance):
        return sum(valid_frame and error <= tolerance + 1e-12 for error in errors.values())
    values = sorted(errors.values())
    p90 = None
    if values:
        location = (len(values) - 1) * .9
        lo, hi = math.floor(location), math.ceil(location)
        p90 = values[lo] + (values[hi] - values[lo]) * (location - lo)
    return {"status": "scored", "score": hits(.02) / denominator,
        "required": len(reference), "submitted_required": len(assigned),
        "missing": len(reference) - len(assigned), "bad_extra": extras,
        "neutral_exempt_outputs": exempt_neutral, "incorrect_or_duplicate_exempt_outputs": exempt_bad,
        "accuracy_1cm": hits(.01) / denominator,
        "accuracy_2cm": hits(.02) / denominator,
        "accuracy_5cm": hits(.05) / denominator,
        "coverage": len(assigned) / len(reference), "frame_valid": valid_frame,
        "numerical_epsilon_m": 1e-12,
        "legacy_unverified_exemption_ids": sorted(exempt - set(exempt_reference)),
        "errors_m": errors, "mean_error_m": statistics.mean(values) if values else None,
        "median_error_m": statistics.median(values) if values else None, "p90_error_m": p90}


def filter_exempt_tokens(required, predicted, exempt):
    """First reserve required multiplicities, then neutralize genuine exempt instances."""
    from collections import Counter
    needed, allowance, used = Counter(required), Counter(exempt), Counter()
    kept = []
    for token in predicted:
        if used[token] < needed[token]:
            kept.append(token)
            used[token] += 1
        elif allowance[token]:
            allowance[token] -= 1
        else:
            kept.append(token)
    return kept


def choose_plan_variant(results):
    """Select one entire coherent variant; deterministic tie breaking, no mixing."""
    if not results:
        raise ContractError("no reference variants scored")
    return sorted(results, key=lambda r: (-r["score"], -r["as_f1"],
        -r["poa_effective"], r["variant_id"]))[0]
