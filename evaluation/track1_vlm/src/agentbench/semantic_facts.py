"""Pure, auditable semantic matching for structured initial B facts.

The caller selects B semantic items and applies the existing score kernel to
the returned counts. This module has no inference, simulator or kernel path.
"""

from __future__ import annotations

import copy

from .semantic_rules import (
    ARTICLES,
    IMPLICATIONS,
    NEGATIVE_PREFIXES,
    NOUN_VARIANTS,
    POLICIES,
    RELATIONS,
    REVISION,
    ROLE_ALIASES,
    RULES_SHA256,
)
from .structured_reference import canon

__all__ = ["POLICIES", "REVISION", "RULES_SHA256", "match_facts"]


def _text(value):
    return " ".join(canon(value).split())


def _typed(value):
    """Hashable canonical data, retaining JSON type and every selector key."""
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, (int, float)):
        return ("number", value)
    if isinstance(value, str):
        return ("str", _text(value))
    if isinstance(value, dict):
        return ("dict", tuple(sorted((k, _typed(v)) for k, v in value.items())))
    if isinstance(value, list):
        return ("list", tuple(_typed(v) for v in value))
    return ("null", None)


def _noun(value):
    words = _text(value).split()
    if len(words) > 1 and words[0] in ARTICLES:
        words = words[1:]
    return " ".join(NOUN_VARIANTS.get(word, word) for word in words)


def _subject(value, aliases):
    if isinstance(value, str):
        normalized = _noun(value)
        return aliases.get(normalized, normalized)
    if isinstance(value, dict):
        # No attribute is dropped or inferred, including source/receiver roles.
        return {key: _subject(val, {}) for key, val in value.items()}
    if isinstance(value, list):
        return [_subject(val, {}) for val in value]
    return value


def _relation(slot, value):
    if not isinstance(value, str):
        return None
    name = _text(value)
    negative = False
    for prefix in NEGATIVE_PREFIXES:
        if name.startswith(prefix + " "):
            negative = True
            name = _text(name[len(prefix) + 1 :])
            break
    row = next((r for alias, r in RELATIONS.items() if _text(alias) == name), None)
    if row is None or slot not in {_text(s) for s in row["slots"]}:
        return None
    atoms = frozenset(row["atoms"])
    if negative and any(not polarity for _, polarity in atoms):
        # Do not turn negated alternatives into an affirmative target claim.
        return None
    if negative and len(atoms) > 1:
        return {"atoms": frozenset(), "denied": (atoms,)}
    if negative:
        atoms = frozenset((atom, not polarity) for atom, polarity in atoms)
    return {"atoms": atoms, "denied": ()}


def _claims(relation):
    atoms = set(relation["atoms"])
    for atom, polarity in relation["atoms"]:
        if polarity:
            atoms.update(IMPLICATIONS.get(atom, ()))
    return atoms


def _relation_key(relation):
    return (
        tuple(sorted(relation["atoms"])),
        tuple(sorted(tuple(sorted(bundle)) for bundle in relation["denied"])),
    )


def _relation_trace(relation):
    if relation is None:
        return {"atoms": None, "denied_bundles": []}
    return {
        "atoms": [
            dict(atom=atom, polarity=polarity)
            for atom, polarity in sorted(relation["atoms"])
        ],
        "denied_bundles": [
            [dict(atom=atom, polarity=polarity) for atom, polarity in sorted(bundle)]
            for bundle in relation["denied"]
        ],
    }


def _role_aliases(item, required):
    aliases = {}
    # Role removal is question-specific: a moved bowl denotes the generic goal
    # role only where that role actually occurs in this task's required facts.
    expected_subjects = {
        _noun(row["subject"])
        for row in required
        if isinstance(row["subject"], str)
        and _text(row["slot"]) in {"stack alignment", "stack structure"}
    }
    for role, variants in ROLE_ALIASES.get(item.get("task_name"), {}).items():
        if role in expected_subjects:
            aliases.update({_noun(variant): role for variant in variants})
    return aliases


def _unresolved(trace, row, reason):
    trace["unresolved_facts"].append(
        {
            "fact_index": row["index"],
            "fact": copy.deepcopy(row["fact"]),
            "reason": reason,
        }
    )


def match_facts(item: dict, facts: list[dict]) -> dict:
    """Return unit counts and evidence without modifying inputs or scoring."""
    if not isinstance(facts, list):
        raise ValueError("facts_must_be_list")
    expected = item["structured_reference"]["facts"]
    aliases = _role_aliases(item, expected)
    trace = {
        "revision": REVISION,
        "rules_sha256": RULES_SHA256,
        "required_units": [],
        "normalized_facts": [],
        "matched_required_unit_indices": [],
        "duplicate_facts": [],
        "supplements": [],
        "conflicts": [],
        "unresolved_facts": [],
    }
    units = []
    for index, unit in enumerate(expected):
        subject = _subject(unit["subject"], aliases)
        slot = _text(unit["slot"])
        units.append(
            {
                "index": index,
                "slot": slot,
                "subject": subject,
                "subject_key": _typed(subject),
                "value": _typed(unit["value"]),
                "relation": _relation(slot, unit["value"]),
            }
        )
    rows = []
    seen = {}
    malformed = 0
    for index, fact in enumerate(facts):
        if (
            not isinstance(fact, dict)
            or set(fact) != {"slot", "subject", "value"}
            or not isinstance(fact["slot"], str)
        ):
            malformed += 1
            trace["unresolved_facts"].append(
                {
                    "fact_index": index,
                    "fact": copy.deepcopy(fact),
                    "reason": "malformed_fact",
                }
            )
            continue
        subject = _subject(fact["subject"], aliases)
        slot = _text(fact["slot"])
        relation = _relation(slot, fact["value"])
        subject_key = _typed(subject)
        signature = (
            (subject_key, "semantic", _relation_key(relation))
            if relation is not None
            else (subject_key, "exact", slot, _typed(fact["value"]))
        )
        row = {
            "index": index,
            "fact": fact,
            "slot": slot,
            "subject": subject,
            "subject_key": subject_key,
            "relation": relation,
            "value": _typed(fact["value"]),
        }
        trace["normalized_facts"].append(
            {
                "fact_index": index,
                "slot": slot,
                "subject": copy.deepcopy(subject),
                "value": copy.deepcopy(fact["value"]),
                **_relation_trace(relation),
            }
        )
        if signature in seen:
            trace["duplicate_facts"].append(
                {"fact_index": index, "equivalent_to_fact_index": seen[signature]}
            )
            continue
        seen[signature] = index
        rows.append(row)

    used = set()
    expected_atoms = set()
    matched_atoms = set()
    for unit in units:
        same_subject = [
            row for row in rows if row["subject_key"] == unit["subject_key"]
        ]
        related = []
        blocking = []
        relation = unit["relation"]
        if relation is None:
            related = [row for row in same_subject if row["slot"] == unit["slot"]]
            values = {row["value"] for row in related}
            matched = values == {unit["value"]}
            if len(values) > 1:
                blocking = [row["index"] for row in related]
                trace["conflicts"].append(
                    {
                        "required_unit_index": unit["index"],
                        "fact_indices": blocking,
                        "reason": "incompatible_exact_values",
                    }
                )
        else:
            required_atoms = relation["atoms"]
            required_names = {atom for atom, _ in required_atoms}
            expected_atoms.update(
                (unit["subject_key"], atom) for atom, _ in _claims(relation)
            )
            available = {}
            for row in same_subject:
                semantic = row["relation"]
                if semantic is None:
                    continue
                names = {atom for atom, _ in _claims(semantic)}
                names.update(
                    atom for bundle in semantic["denied"] for atom, _ in bundle
                )
                if names & required_names:
                    related.append(row)
                for atom, polarity in _claims(semantic):
                    available.setdefault((atom, polarity), []).append(row["index"])
            for atom, polarity in required_atoms:
                blocking.extend(available.get((atom, not polarity), []))
            for row in same_subject:
                semantic = row["relation"]
                if semantic is not None:
                    for bundle in semantic["denied"]:
                        # A denied conjunction only disputes the whole bundle,
                        # never each conjunct independently.
                        if bundle <= required_atoms:
                            blocking.append(row["index"])
            matched = (
                bool(required_atoms)
                and all(pair in available for pair in required_atoms)
                and not blocking
            )
            if relation["denied"]:
                # Negative compound references keep strict equality fallback.
                related = [row for row in same_subject if row["slot"] == unit["slot"]]
                matched = {row["value"] for row in related} == {unit["value"]}
            if blocking:
                trace["conflicts"].append(
                    {
                        "required_unit_index": unit["index"],
                        "fact_indices": sorted(set(blocking)),
                        "reason": "opposite_or_denied_required_atoms",
                    }
                )
            if matched:
                matched_atoms.update(
                    (unit["subject_key"], pair) for pair in required_atoms
                )
        used.update(row["index"] for row in related)
        sources = sorted(row["index"] for row in related)
        trace["required_units"].append(
            {
                "required_unit_index": unit["index"],
                "slot": unit["slot"],
                "required_value": copy.deepcopy(expected[unit["index"]]["value"]),
                "subject": copy.deepcopy(unit["subject"]),
                **_relation_trace(relation),
                "matched": matched,
                "source_fact_indices": sources,
                "blocking_fact_indices": sorted(set(blocking)),
            }
        )
        if matched:
            trace["matched_required_unit_indices"].append(unit["index"])

    bad = malformed
    grouped = {}
    denied = {}
    for row in rows:
        semantic = row["relation"]
        if semantic is None:
            if row["index"] not in used:
                _unresolved(trace, row, "unregistered_supplement")
            elif not any(
                row["value"] == unit["value"]
                and row["slot"] == unit["slot"]
                and row["subject_key"] == unit["subject_key"]
                for unit in units
            ):
                _unresolved(trace, row, "unrecognized_or_incorrect_existing_value")
            continue
        for atom, polarity in _claims(semantic):
            grouped.setdefault((row["subject_key"], atom), {}).setdefault(
                polarity, []
            ).append(row["index"])
        for bundle in semantic["denied"]:
            denied.setdefault((row["subject_key"], bundle), []).append(row["index"])
        if row["index"] not in used:
            single_stack = all(
                (row["subject_key"], (atom, True)) in matched_atoms
                for atom in ("stack.present", "stack.single", "stack.stable")
            )
            entailed = (
                item.get("task_name") == "stack_bowls"
                and single_stack
                and semantic["atoms"] == frozenset({("support.bowl", True)})
                and not semantic["denied"]
            )
            if entailed:
                trace["supplements"].append(
                    {
                        "fact_index": row["index"],
                        "reason": "entailed_by_stable_single_stack",
                    }
                )
            else:
                _unresolved(trace, row, "unrequested_registered_claim")
    for key, polarities in grouped.items():
        if set(polarities) == {False, True} and key not in expected_atoms:
            bad += 1
            trace["conflicts"].append(
                {
                    "fact_indices": sorted(polarities[False] + polarities[True]),
                    "reason": "contradictory_extra_atom",
                    "atom": key[1],
                }
            )
    for (subject, bundle), indices in denied.items():
        outside = not any((subject, atom) in expected_atoms for atom, _ in bundle)
        asserted = all(
            polarity in grouped.get((subject, atom), {}) for atom, polarity in bundle
        )
        if outside and asserted:
            bad += 1
            trace["conflicts"].append(
                {
                    "fact_indices": sorted(indices),
                    "reason": "contradictory_extra_bundle",
                }
            )
    return {
        "correct": len(trace["matched_required_unit_indices"]),
        "required": len(units),
        "bad_extra": bad,
        "format_errors": malformed,
        "semantic_matching": trace,
    }
