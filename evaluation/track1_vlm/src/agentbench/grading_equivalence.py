"""Versioned, model-neutral equivalences for structured VQA grading.

Correct content is never scored as wrong; a broken answer format still scores
0. The fixed tables in ``data/grading_equivalences.v3.json`` widen only how a
well-formed answer may *name* a reference term (word forms, color and value
synonyms, per-asset names checked against the head images, plan role names,
parameter key spellings). They never decide which term is correct, and they
are the same for every model.

``resolve_facts`` rewrites a candidate fact into the form of the one required
unit it names (subject, slot and value), so the existing fact matchers score
it. A fact is only rewritten when the match is unique and consistent; anything
else is left as written and scored as before.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from contextlib import contextmanager
from contextvars import ContextVar
from itertools import permutations
from pathlib import Path

from .structured_reference import canon

PATH = Path(__file__).parent / "data/grading_equivalences.v3.json"
TABLES = json.loads(PATH.read_text())
REVISION = TABLES["revision"]
SHA256 = hashlib.sha256(PATH.read_bytes()).hexdigest()
# Earlier tables that differ from this one only by appended verified asset
# registrations (receipts in data/asset-context-receipts/). A grade sealed under
# one of them is reproducible when it is identical apart from the table SHA.
REGISTRATION_ONLY_PREDECESSORS = (
    "a31589e911514ddbc7b5861a186c8ca5544af63497b2e8e1bc91aaed11718f97",
)
_SCENE_CONTEXT = ContextVar("agentbench_verified_scoring_scene", default=None)


def asset_context_receipt(item):
    """Pure receipt for the same verified asset binding used during scoring.

    Publication may require ``registered`` for tasks with variant aliases.
    Unknown scenes never inherit a known scene's animal or vehicle identity.
    """
    provenance = item.get("initial_truth_provenance") or {}
    task = item.get("task_name")
    result = {
        "status": "unregistered",
        "registered": False,
        "task_name": task,
        "layout_id": item.get("layout_id"),
        "snapshot_sha256": provenance.get("snapshot_sha256"),
        "bindings_sha256": provenance.get("bindings_sha256"),
        "assets": {},
        "equivalences_sha256": SHA256,
        "proof_sha256": copy.deepcopy(TABLES["asset_context_proofs_sha256"]),
    }
    if task not in TABLES["asset_variant_names"]:
        return result | {
            "status": "not_applicable",
            "reason": "task_has_no_variant_aliases",
        }
    if (
        item.get("truth_mode") != "runtime"
        or item.get("truth_status") != "verified"
        or provenance.get("mode") != "runtime"
        or provenance.get("status") != "verified"
    ):
        return result | {"reason": "runtime_provenance_not_verified"}
    if provenance.get("id24_asset_context") is not None:
        from .id24.asset_geometry import verified_asset_context
        proof = verified_asset_context(item)
        if proof is None:
            return result | {"reason": "id24_asset_context_not_verified"}
        return result | {"status": "registered", "registered": True,
                         "source": "id24_case_assets_and_actual_reset",
                         "assets": proof["assets"], "id24_asset_context": proof}
    generator = provenance.get("generator") or {}
    registered = [
        entry
        for entry in TABLES["verified_asset_contexts"]
        if entry["task_name"] == task
        and entry["snapshot_sha256"] == provenance.get("snapshot_sha256")
        and entry["bindings_sha256"] == provenance.get("bindings_sha256")
        and (
            "task_source_sha256" not in generator
            or generator["task_source_sha256"] == entry["source_task_sha256"]
        )
        and (
            "native_source_receipt_sha256" not in generator
            or generator["native_source_receipt_sha256"]
            == entry["source_native_receipt_sha256"]
        )
    ]
    if len(registered) != 1:
        return result | {"reason": "asset_receipt_key_not_uniquely_registered"}
    entry = registered[0]
    return result | {
        "status": "registered",
        "registered": True,
        "source_task_sha256": entry["source_task_sha256"],
        "source_native_receipt_sha256": entry["source_native_receipt_sha256"],
        "assets": copy.deepcopy(entry["assets"]),
    }


def same_grade_modulo_registration(calculated, sealed):
    """True when sealed is calculated graded under a registration-only predecessor."""
    if calculated == sealed:
        return True
    previous = sealed.get("equivalences_sha256") if isinstance(sealed, dict) else None
    if previous not in REGISTRATION_ONLY_PREDECESSORS or calculated.get("equivalences_sha256") != SHA256:
        return False
    return json.dumps(sealed, sort_keys=True).replace(previous, SHA256) == json.dumps(calculated, sort_keys=True)


@contextmanager
def scoring_context(item):
    """Keep verified scene aliases local to one scoring call, never a model."""
    context = None
    provenance = item.get("initial_truth_provenance") or {}
    if (
        item.get("truth_mode") == "runtime"
        and item.get("truth_status") == "verified"
        and provenance.get("mode") == "runtime"
        and provenance.get("status") == "verified"
    ):
        raw_groups = (
            ((provenance.get("generator") or {}).get("model_instruction") or {})
            .get("parameters", {})
            .get("groups")
        )
        groups = None
        if isinstance(raw_groups, list) and all(
            isinstance(g, dict)
            and isinstance(g.get("shape"), str)
            and type(g.get("count")) is int
            and g["count"] > 0
            for g in raw_groups
        ):
            groups = tuple((g["shape"], g["count"]) for g in raw_groups)
        receipt = asset_context_receipt(item)
        assets = tuple(receipt["assets"].items()) if receipt["registered"] else ()
        context = {
            "task": item.get("task_name"),
            "layout": item.get("layout_id"),
            "groups": groups,
            "assets": assets,
        }
    token = _SCENE_CONTEXT.set(context)
    try:
        yield
    finally:
        _SCENE_CONTEXT.reset(token)


WORD_FORMS = TABLES["word_forms"]
COLOR = {w: cls[0] for cls in TABLES["color_synonyms"] for w in cls}
FILLERS = {
    "the", "a", "an", "inside", "in", "into", "onto", "on", "to", "at", "of",
    "toward", "towards", "is", "are", "it", "its", "one", "all", "each",
    "every", "both", "should", "be", "must", "with",
}
DIRECTIONS = {
    "left", "right", "middle", "center", "front", "back", "top", "bottom",
    "upper", "lower", "leftmost", "rightmost", "above", "below",
}
PREPOSITIONS = {"on", "of", "in", "into", "onto", "at", "with", "from", "near",
                "beside", "under", "over", "inside", "toward", "towards", "for"}
POSITION_FORMS = {"leftmost": "left", "rightmost": "right", "center": "middle",
                  "centre": "middle"}
COLORS = {
    "red", "green", "blue", "yellow", "white", "black", "purple", "orange",
    "pink", "brown", "gray", "cream", "beige", "silver", "gold", "violet",
    "cyan", "magenta", "turquoise", "light", "dark", "bright",
}


def stem(word):
    if len(word) > 4 and word.endswith("es") and word[-3] in "sxz":
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def word(w):
    w = stem(w)
    if w.endswith("-shaped") and len(w) > 7:
        w = w[: -len("-shaped")]
    w = WORD_FORMS.get(w, w)
    return COLOR.get(w, w)


def words(value):
    text = str(canon(value)).replace("_", " ")
    text = re.sub(r"\b([a-z]+)[ -]shaped\b", r"\1-shaped", text)
    for mark in ",.;:!?\"'()[]{}":
        text = text.replace(mark, " ")
    return [word(w) for w in text.split()]


def phrase(value):
    return " ".join(words(value))


_SYNONYM_CLASS = {
    phrase(term): index
    for index, terms in enumerate(TABLES["value_synonyms"])
    for term in terms
}
_ENTAILED_BY = {
    phrase(term): {phrase(t) for t in implied}
    for term, implied in TABLES["value_entailments"].items()
}


def asset_names(task, term):
    """Registered names that denote reference term ``term`` in ``task``."""
    table = TABLES["asset_names"].get(task or "", {})
    target = phrase(term)
    out = []
    for key, names in table.items():
        if not key.startswith("_") and phrase(key) == target:
            out.extend(names)
    context = _SCENE_CONTEXT.get()
    if context is not None and context["task"] == task:
        assets = dict(context["assets"])
        for key, variants in TABLES["asset_variant_names"].get(task or "", {}).items():
            if phrase(key) == target and assets.get(key) in variants:
                out.extend(variants[assets[key]]["names"])
    return out


def asset_variant_consistent(candidate, term, task=None):
    context = _SCENE_CONTEXT.get()
    task = task or (context["task"] if context is not None else None)
    key = next(
        (
            k
            for k in TABLES["asset_variant_names"].get(task or "", {})
            if phrase(k) == phrase(term)
        ),
        None,
    )
    if key is None:
        return True
    if isinstance(candidate, dict):
        values = [candidate[k] for k in ("kind", "name", "category") if k in candidate]
    else:
        values = [candidate]
    stated = {w for value in values for w in words(value)} & set(
        TABLES["asset_identity_markers"].get(key, [])
    )
    if not stated:
        return True
    asset = (
        dict(context["assets"]).get(key)
        if context is not None and context["task"] == task
        else None
    )
    variant = TABLES["asset_variant_names"][task][key].get(asset, {})
    return stated <= set(variant.get("identity_words", []))


def asset_description_matches(candidate, term, task=None):
    patterns = TABLES["asset_descriptions"].get(task or "", {}).get(str(term), [])
    if not patterns:
        return False
    if isinstance(candidate, dict):
        if set(candidate) - {"kind", "name", "color", "position", "group"}:
            return False
        identities = [candidate[k] for k in ("kind", "name") if k in candidate]
        if not identities:
            return False
    elif isinstance(candidate, str):
        identities = [candidate]
    else:
        return False
    for pattern in patterns:
        context = _SCENE_CONTEXT.get()
        if (
            context is None
            or context["task"] != task
            or dict(context["assets"]).get(str(term)) not in pattern["asset_sha256"]
        ):
            continue
        nouns, attrs = describe(candidate)
        if attrs.get("color") != [pattern["color"]]:
            continue
        if all(
            [w for w in describe(identity)[0] if w not in _DESCRIPTORS]
            == words(pattern["kind"])
            for identity in identities
        ):
            return True
    return False


def _asset_selector_matches(candidate, term, task=None):
    if not isinstance(candidate, dict):
        return False
    normalized = dict(candidate)
    for field in ("kind", "name", "category"):
        if isinstance(normalized.get(field), str):
            text = normalized[field]
            prefix = re.split(r"\s+(?:on|in|wearing)\s+", str(canon(text)), maxsplit=1)[
                0
            ]
            if not _identity_ok(words(text), words(term)):
                return False
            normalized[field] = prefix
    return selector_matches(normalized, {"kind": term}, task=task)


def asset_identity_consistent(candidate, term, task=None):
    if (
        not isinstance(candidate, dict)
        or not asset_names(task, term)
        or asset_description_matches(candidate, term, task)
    ):
        return True
    return all(
        field not in candidate
        or phrase(candidate[field]) in {"object", "item", "task object"}
        or _asset_selector_matches({"kind": candidate[field]}, term, task=task)
        for field in ("kind", "category")
    )


def role_names(kind):
    return list(TABLES["role_names"].get(str(kind), []))


def open_role(kind):
    return str(kind) in TABLES["open_roles"]["roles"]


def equivalent_terms(term, task=None):
    """Spellings a model may use for reference term ``term``."""
    out = []
    key = phrase(term)
    if key in _SYNONYM_CLASS:
        out.extend(TABLES["value_synonyms"][_SYNONYM_CLASS[key]])
    out.extend(_ENTAILED_BY.get(key, ()))
    out.extend(asset_names(task, term))
    return [t for t in out if phrase(t) != key]


def extend_aliases(aliases, values, task=None):
    """Reference alias map plus the v2 equivalent spellings of each value."""
    out = {k: list(v) for k, v in (aliases or {}).items()}
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (str, int)):
            continue
        extra = equivalent_terms(value, task)
        if extra:
            out.setdefault(str(value), [])
            out[str(value)].extend(t for t in extra if t not in out[str(value)])
    return out


def same_term(pred, ref, task=None):
    if not isinstance(pred, (str, int, float)) or isinstance(pred, bool):
        return False
    if not isinstance(ref, (str, int, float)) or isinstance(ref, bool):
        return False
    left, right = phrase(pred), phrase(ref)
    if left == right:
        return True
    return left in {phrase(t) for t in equivalent_terms(ref, task)}


def descriptive_value_matches(pred, ref):
    """Closed, full-sentence grammars for registered state/feature values.

    This does not search for a correct word inside arbitrary prose. Every
    word must belong to one whole registered affirmative description.
    """
    if not isinstance(pred, str) or not isinstance(ref, str):
        return False
    text = str(canon(pred)).replace("_", " ")
    text = re.sub(r"[’']s\b", "", text)
    text = re.sub(r"[.,;:!?]", " ", text)
    text = " ".join(text.split())
    for value, patterns in TABLES["descriptive_value_patterns"].items():
        if same_term(ref, value) and any(re.fullmatch(p, text) for p in patterns):
            return True
    return False


def _position_qualified_head(value):
    if not isinstance(value, str):
        return None
    direction = r"(?:upper|lower|top|bottom|front|back|left|right|middle|center)"
    match = re.fullmatch(
        rf"(.+?) at (?:the )?{direction}(?:[- ]{direction})?(?: (?:side|corner))?",
        str(canon(value)),
    )
    return match[1] if match is not None else None


def value_matches(pred, ref, task=None):
    """A candidate value states the reference value (no contradiction)."""
    from .structured_scoring import _lenient_choice

    if isinstance(ref, bool):
        # Typed truth values are not strings (v1 rule: "false" != false).
        return isinstance(pred, bool) and pred == ref
    if isinstance(ref, (int, float)):
        if isinstance(pred, bool):
            return False
        if isinstance(pred, (int, float)):
            return pred == ref
        if isinstance(pred, str):
            try:
                return float(pred.strip()) == float(ref)
            except ValueError:
                return False
        return False
    if isinstance(ref, str):
        if not asset_variant_consistent(pred, ref, task):
            return False
        if not asset_identity_consistent(pred, ref, task):
            return False
        if asset_description_matches(pred, ref, task):
            return True
        if (
            isinstance(pred, dict)
            and "kind" in pred
            and set(pred)
            <= {"kind", "name", "category", "color", "position", "group", "head_index"}
            and asset_names(task, ref)
            and _asset_selector_matches({"kind": pred["kind"]}, ref, task=task)
            and (
                "category" not in pred
                or _asset_selector_matches({"kind": pred["category"]}, ref, task=task)
            )
            and _asset_selector_matches(pred, ref, task=task)
        ):
            return True
        typed = TABLES["typed_value_selectors"].get(ref)
        if isinstance(pred, dict) and typed is not None:
            if set(pred) <= {"kind", "name", "color", "position", "part"}:
                part = pred.get("part")
                kind_ok = "kind" not in pred or selector_matches(
                    {"kind": pred["kind"]}, typed, task=task
                )
                if kind_ok and (
                    part is None
                    or phrase(part)
                    in {"inside", "interior", "opening", "opening or interior"}
                ):
                    return selector_matches(pred, typed, task=task)
            return False
        if isinstance(pred, dict):
            pred = _as_phrase(pred)
        if not isinstance(pred, str):
            return False
        if same_term(pred, ref, task):
            return True
        if descriptive_value_matches(pred, ref):
            return True
        position_head = _position_qualified_head(pred)
        if (
            position_head is not None
            and _identity_ok(words(pred), words(ref))
            and not set(words(pred))
            & {"no", "not", "neither", "nor", "without", "except", "or"}
            and value_matches(position_head, ref, task)
        ):
            return True
        names = [ref] + equivalent_terms(ref, task)
        text = " ".join(w for w in words(pred) if w not in _DESCRIPTORS)
        terms = {" ".join(words(n)): phrase(ref) for n in names}
        return _lenient_choice(text, list(terms), terms) is not None
    if isinstance(ref, dict):
        return (
            isinstance(pred, dict)
            and set(pred) == set(ref)
            and all(value_matches(pred[k], ref[k], task) for k in ref)
        )
    if isinstance(ref, list):
        return (
            isinstance(pred, list)
            and len(pred) == len(ref)
            and all(value_matches(a, b, task) for a, b in zip(pred, ref))
        )
    return False


# ---------------------------------------------------------------- facts


_DESCRIPTORS = set(TABLES["fact_descriptor_fillers"])


def _subject_words(subject):
    # "far demonstration group toy car": the group words repeat the question.
    if isinstance(subject, dict):
        parts = []
        for key in ("position", "color", "kind", "category", "name", "part"):
            if key in subject:
                parts.append(str(subject[key]))
        text = " ".join(parts)
    else:
        text = subject
    return [w for w in words(text) if w not in FILLERS and w not in _DESCRIPTORS]


def _as_phrase(value):
    """A dict value names its kind/category/name ({"kind": "toy car"})."""
    if isinstance(value, dict):
        if set(value) == {"part"} and isinstance(value["part"], str):
            return value["part"]
        parts = [str(value[k]) for k in ("color", "kind", "category", "name") if isinstance(value.get(k), str)]
        return " ".join(parts) if parts else None
    return value


def _order_key(subject):
    if isinstance(subject, dict) and isinstance(subject.get("head_index"), int):
        return subject["head_index"]
    ws = _subject_words(subject)
    for rank, name in enumerate(("left", "middle", "right")):
        if name in ws:
            return rank
    return None


def _distinguishing(ws):
    return any(w in DIRECTIONS or w in COLORS or w.isdigit() for w in ws)


def _identity(ws):
    return {
        w
        for token in ws
        for w in token.replace("-", " ").split()
        if w in DIRECTIONS or w in COLORS or w.isdigit()
    }


def _identity_ok(c, u):
    """The candidate keeps every identity attribute of the unit subject
    (color, position, digit) and contradicts none; it may add attributes of a
    class the unit leaves open ("the gray T pad")."""
    ci, ui = _identity(c), _identity(u)
    if ui - ci:
        return False
    for group in (COLORS, DIRECTIONS):
        if (ci & group) and (ui & group) and (ci & group) != (ui & group):
            return False
    return True


def _plural(subject):
    if not isinstance(subject, str):
        return False
    raw = canon(subject).replace("_", " ").split()
    if any(w in ("all", "each", "every", "both") for w in raw):
        return True
    last = raw[-1] if raw else ""
    return len(last) > 3 and last.endswith("s") and not last.endswith("ss")


def _subject_matches(cand, subject, task):
    """How a candidate subject phrase names one unit subject, or None.
    Selector subjects keep every attribute (v1 rule) and are never relaxed;
    the head noun must agree; a singular phrase never names a plural unit."""
    if set(_subject_words(cand)) & {
        "no",
        "not",
        "neither",
        "nor",
        "without",
        "except",
        "or",
    }:
        return None
    if not isinstance(subject, dict) and not asset_identity_consistent(
        cand, subject, task
    ):
        return None
    if not isinstance(subject, dict) and not asset_variant_consistent(
        cand, subject, task
    ):
        return None
    if isinstance(subject, dict):
        # Selector subjects keep every attribute (v1 rule): exact only.
        same = isinstance(cand, dict) and json.dumps(
            canon(subject), sort_keys=True
        ) == json.dumps(canon(cand), sort_keys=True)
        return "exact" if same else None
    compound = TABLES["compound_fact_subjects"].get(task or "", {}).get(subject)
    if compound and isinstance(cand, str):
        if set(words(cand)) & {"not", "no", "never", "without", "or"}:
            return None
        parts = re.split(r"\s+and\s+", str(canon(cand)).replace("_", " "))
        components = compound["components"]
        if (
            len(parts) == 1
            and compound.get("implicit_other_when_actor_named") is True
            and nouns_match(describe(cand)[0], {"kind": components[0]}, task=task)
        ):
            return "compound_subject"
        orders = permutations(components) if compound["unordered"] else [components]
        if len(parts) == len(components) and any(
            all(
                selector_matches(part, {"kind": kind}, task=task)
                for part, kind in zip(parts, order)
            )
            for order in orders
        ):
            return "compound_subject"
        return None
    ordered = TABLES["ordered_fact_subjects"].get(task or "", {}).get(subject)
    if ordered and isinstance(cand, str):
        if set(words(cand)) & {"not", "no", "never", "without", "or", "and"}:
            return None
        parts = re.split(r"\s+to\s+", str(canon(cand)).replace("_", " "))
        if len(parts) == 1 and nouns_match(
            describe(cand)[0], {"kind": ordered[0]}, task=task
        ):
            return "ordered_actor"
        if len(parts) == len(ordered) and all(
            nouns_match(describe(part)[0], {"kind": kind}, task=task)
            for part, kind in zip(parts, ordered)
        ):
            return "ordered_relation"
        return None
    c = _subject_words(cand)
    u = _subject_words(subject)
    if not c or not u:
        return None
    if c == u:
        return "exact"
    if not _identity_ok(c, u):
        return None
    if asset_description_matches(cand, subject, task):
        return "registered_asset_description"
    description = _as_phrase(cand)
    if isinstance(description, str):
        primary = re.split(
            r"\s+(?:near|beside|next to|in front of)\s+",
            str(canon(description)),
            maxsplit=1,
        )[0]
        if primary != str(canon(description)):
            return _subject_matches(primary, subject, task)
        position_head = _position_qualified_head(description)
        if position_head is not None and _subject_matches(position_head, subject, task):
            return "position_qualified_subject"
        # Registered names keep their object role in a longer description:
        # "wooden boards on the table", "plush doll wearing blue clothing".
        prefix = re.split(
            r"\s+(?:on|in|wearing)\s+", str(canon(description)), maxsplit=1
        )[0]
        if prefix != str(canon(description)) and _subject_matches(
            prefix, subject, task
        ):
            return "qualified_subject"
    if _plural(subject) and not _plural(cand):
        return None
    names = [u] + [_subject_words(n) for n in asset_names(task, subject)]
    for n in names:
        if not n:
            continue
        if n == c:
            return "asset_name"
        extra = [w for w in c if w not in n]
        if set(n) <= set(c) and len(extra) <= 3 and c[-1] == n[-1]:
            return "contains"
        if set(c) <= set(n) and c[-1] == n[-1]:
            return "shortened"
    return None


def _resolve_subject(cand, subjects, task, slot_subjects=None):
    """Unit subjects the candidate subject names (empty when none). Several
    are returned only for a plural phrase naming all units of one head noun
    ("the number cards" -> left_card, right_card)."""
    hits = [s for s in subjects if _subject_matches(cand, s, task)]
    if hits:
        scoped = [s for s in hits if slot_subjects is not None and s in slot_subjects]
        if scoped:
            hits = scoped
        exact = [
            s
            for s in hits
            if _subject_matches(cand, s, task) in {"exact", "compound_subject"}
        ]
        return exact or hits
    c = _subject_words(cand)
    if not c or c[-1] in ("object", "item", "thing"):
        return []
    # Same head noun only: "star-shaped pieces" is not "toy pieces" unless the
    # fact is about a slot that unit actually has.
    pool = subjects if slot_subjects is None else [s for s in subjects if s in slot_subjects]
    compounds = TABLES["compound_fact_subjects"].get(task or "", {}) | TABLES[
        "ordered_fact_subjects"
    ].get(task or "", {})
    same_head = [
        s
        for s in pool
        if not (isinstance(s, str) and s in compounds)
        and _subject_words(s)[-1:] == c[-1:]
    ]
    if not same_head:
        return []
    if _plural(cand) and not _identity(c) and len(same_head) > 1:
        return same_head
    return [
        s
        for s in same_head
        if not isinstance(s, dict)
        and _identity_ok(c, _subject_words(s))
        and _plural(s) == _plural(cand)
    ]


def _indexed_subject(cand, subjects):
    """Bind a public head_index only to a complete positional same-kind set.

    No hidden geometry or value is used. Unknown attributes and conflicts do
    not disappear during the binding.
    """
    if not isinstance(cand, dict) or set(cand) - {"kind", "head_index", "position"}:
        return None
    index = cand.get("head_index")
    if type(index) is not int or index < 1:
        return None
    kind = phrase(cand.get("kind", ""))
    positions = ["left", "middle", "right"]
    for noun, spellings in TABLES["indexed_fact_kinds"].items():
        if kind not in {phrase(s) for s in spellings}:
            continue
        choices = {}
        for subject in subjects:
            if not isinstance(subject, str):
                return None
            ws = _subject_words(subject)
            if len(ws) != 2 or ws[0] not in positions or ws[1] != word(noun):
                return None
            if ws[0] in choices:
                return None
            choices[ws[0]] = subject
        allowed = [{"left", "right"}, {"left", "middle", "right"}]
        if set(choices) not in allowed or index > len(choices):
            return None
        position = [p for p in positions if p in choices][index - 1]
        if "position" in cand and phrase(cand["position"]) != position:
            return None
        return choices[position]
    return None


def _relative_fact_value_matches(value, unit, task):
    """Read a direction only in its registered actor/reference frame.

    Orthogonal qualifiers (left and above) retain the horizontal relation;
    opposing directions, negations and another anchor never pass the grammar.
    """
    if unit["slot"] != "relative_position" or unit["value"] not in ("left", "right"):
        return False
    frame = TABLES["relative_fact_frames"].get(task or "", {}).get(unit["subject"])
    if frame is None:
        return False
    if isinstance(value, dict):
        if set(value) != {"relation", "reference"} or not isinstance(
            value["relation"], str
        ):
            return False
        anchor = _as_phrase(value["reference"])
        relation = phrase(value["relation"])
        return (
            isinstance(anchor, str)
            and re.fullmatch(frame, phrase(anchor)) is not None
            and relation in {unit["value"], unit["value"] + " of"}
        )
    if not isinstance(value, str):
        return False
    text = " ".join(
        re.sub(r"[.,;:!?]", " ", str(canon(value)).replace("_", " ")).split()
    )
    direction = unit["value"]
    horizontal = rf"(?:to (?:the )?)?{direction}(?: of)?"
    vertical = r"(?:slightly )?(?:above|below)"
    relation = rf"(?:{horizontal}(?: and {vertical})?|{vertical} and {horizontal})"
    context = r"(?: in (?:the )?head[- ]camera (?:view|image))?"
    return re.fullmatch(rf"{relation}(?: (?:the )?{frame})?{context}", text) is not None


def resolve_facts(task, units, facts):
    """Facts rewritten to the units they uniquely name, with notes."""
    if not isinstance(facts, list):
        return facts, []
    subjects = []
    for u in units:
        if u["subject"] not in subjects:
            subjects.append(u["subject"])
    out, notes, emitted = [], [], []

    def emit(index, slot, subject, value, rule):
        fact = {"slot": slot, "subject": copy.deepcopy(subject), "value": copy.deepcopy(value)}
        key = json.dumps(fact, sort_keys=True, default=str)
        if rule and key in emitted:
            # A rewrite that repeats a fact already given adds no claim.
            notes.append({"fact_index": index, "rule": "duplicate_dropped"})
            return
        emitted.append(key)
        out.append(fact)
        if rule:
            notes.append({"fact_index": index, "rule": rule, "fact": fact})

    for index, fact in enumerate(facts):
        if (
            not isinstance(fact, dict)
            or set(fact) != {"slot", "subject", "value"}
            or not isinstance(fact["slot"], str)
        ):
            out.append(fact)
            continue
        slot, cand, value = fact["slot"], fact["subject"], fact["value"]
        scope_rule = TABLES["selected_group_scopes"].get(task or "")
        if (
            scope_rule is not None
            and slot == scope_rule["slot"]
            and any(
                selector_matches(
                    cand, {"kind": "toy_piece", "category": category}, task=task
                )
                for category in scope_rule["categories"]
            )
        ):
            # "All stars" does not assert "all toy pieces". Same-head
            # fallback must not erase an explicitly narrower subject.
            out.append(fact)
            notes.append({"fact_index": index, "rule": "subset_scope_not_generic"})
            continue
        slot_subjects = [u["subject"] for u in units if canon(u["slot"]) == canon(slot)]
        indexed = (
            None
            if any(not isinstance(s, str) for s in slot_subjects)
            else _indexed_subject(cand, list(dict.fromkeys(slot_subjects)))
        )
        if indexed is not None:
            named = [indexed]
        elif isinstance(cand, dict) and "head_index" in cand:
            # An unbound/conflicting index is an identity claim. It cannot
            # disappear in the string-subject fallback below.
            named = [
                s
                for s in subjects
                if isinstance(s, dict) and _subject_matches(cand, s, task)
            ]
        else:
            named = _resolve_subject(cand, subjects, task, slot_subjects)
        rules = []
        if not named:
            same_slot = [u for u in units if canon(u["slot"]) == canon(slot)]
            if (
                len({json.dumps(u["subject"], sort_keys=True) for u in same_slot}) == 1
                and not isinstance(cand, dict)
                and not isinstance(same_slot[0]["subject"], dict)
                and same_slot[0]["subject"]
                not in TABLES["compound_fact_subjects"].get(task or "", {})
                and same_slot[0]["subject"]
                not in TABLES["ordered_fact_subjects"].get(task or "", {})
            ):
                c = _subject_words(cand)
                u = _subject_words(same_slot[0]["subject"])
                if (
                    len(set(c) & set(u)) >= 2
                    and _identity_ok(c, u)
                    and not set(c)
                    & {"no", "not", "neither", "nor", "without", "except", "or"}
                    and head(
                        describe(
                            _position_qualified_head(_as_phrase(cand))
                            or _as_phrase(cand)
                        )[0]
                    )
                    == head(u)
                    and not (_plural(same_slot[0]["subject"]) and not _plural(cand))
                ):
                    named, rules = [same_slot[0]["subject"]], ["subject_by_slot"]
        if not named:
            roles = [s for s in subjects if isinstance(s, str) and open_role(s)]
            matching = [
                u
                for u in units
                if u["subject"] in roles
                and value_matches(value, u["value"], task)
                and (
                    not isinstance(cand, dict)
                    or (
                        selector_matches(cand, {"kind": u["subject"]}, task=task)
                        and not (
                            "kind" in cand
                            and any(
                                selector_matches(
                                    {"kind": cand["kind"]}, {"kind": k}, task=task
                                )
                                for k in TABLES["role_names"]
                                if not open_role(k)
                            )
                        )
                    )
                )
            ]
            if len(matching) == 1:
                named, rules = [matching[0]["subject"]], ["open_role"]
        if not named and isinstance(value, list) and value and all(
            isinstance(_as_phrase(v), str) for v in value
        ):
            # "material: [wooden blocks, wooden boards]" lists the subjects of
            # boolean units of that slot.
            slot_units = [u for u in units if canon(u["slot"]) == canon(slot)]
            if slot_units and all(u["value"] is True for u in slot_units):
                picked = []
                for v in value:
                    kinds = TABLES["listed_fact_subject_kinds"].get(task or "", {})
                    if kinds:
                        description = (
                            re.split(r"[:;]", v, maxsplit=1)[0]
                            if isinstance(v, str)
                            else v
                        )
                        nouns = [
                            w
                            for w in describe(description)[0]
                            if not w.isdigit()
                            and w
                            not in {
                                "one",
                                "two",
                                "three",
                                "four",
                                "five",
                                "six",
                                "seven",
                                "eight",
                                "nine",
                                "ten",
                            }
                        ]
                        hit = [
                            u["subject"]
                            for u in slot_units
                            if u["subject"] in kinds
                            and nouns_match(
                                nouns, {"kind": kinds[u["subject"]]}, task=task
                            )
                        ]
                    else:
                        hit = _resolve_subject(
                            _as_phrase(v),
                            [u["subject"] for u in slot_units],
                            task,
                            [u["subject"] for u in slot_units],
                        )
                    if len(hit) == 1 and hit[0] not in picked:
                        picked.append(hit[0])
                if picked:
                    for s in picked:
                        emit(index, slot_units[0]["slot"], s, True, "listed_subjects")
                    continue
        if not named:
            out.append(fact)
            continue
        if len(named) > 1:
            if _distinguishing(_subject_words(cand)):
                out.append(fact)
                continue
            group = [u for u in units if u["subject"] in named and canon(u["slot"]) == canon(slot)]
            if not group:
                group = [u for u in units if u["subject"] in named and value_matches(value, u["value"], task)]
            keys = [_order_key(u["subject"]) for u in group]
            if (
                isinstance(value, list)
                and len(value) == len(group) > 1
                and None not in keys
                and len(set(keys)) == len(keys)
            ):
                ordered = [u for _, u in sorted(zip(keys, group), key=lambda p: p[0])]
                for u, v in zip(ordered, value):
                    ok = value_matches(v, u["value"], task)
                    emit(index, u["slot"], u["subject"], u["value"] if ok else v, "ordered_list")
                continue
            if group and not isinstance(value, list):
                for u in group:
                    ok = value_matches(value, u["value"], task)
                    emit(index, u["slot"], u["subject"], u["value"] if ok else value, "collective")
                continue
            out.append(fact)
            continue
        subject = named[0]
        if subject != cand:
            rules.append("subject")
        own = [u for u in units if u["subject"] == subject]
        same = [u for u in own if canon(u["slot"]) == canon(slot)]
        if len(same) == 1:
            ok = value_matches(
                value, same[0]["value"], task
            ) or _relative_fact_value_matches(value, same[0], task)

            if ok and not _identical(value, same[0]["value"]):
                rules.append("value")
            emit(index, same[0]["slot"], subject, same[0]["value"] if ok else value, "+".join(rules))
            continue
        if not same:
            agreeing = [u for u in own if value_matches(value, u["value"], task)]
            if len(agreeing) == 1:
                rules.append("slot")
                emit(index, agreeing[0]["slot"], subject, agreeing[0]["value"], "+".join(rules))
                continue
        emit(index, slot, subject, value, "+".join(rules))
    # A stated fact may entail a required unit of another slot ("result:
    # neat_compact" for the garment states that it is folded).
    for rule in TABLES["fact_entailments"]:
        want = rule["unit"]
        implied = {phrase(v) for v in rule["entailed_by"]["values"]}
        for u in units:
            if canon(u["slot"]) != canon(want["slot"]) or not value_matches(want["value"], u["value"], task):
                continue
            if any(
                isinstance(f, dict)
                and canon(f.get("slot", "")) == canon(rule["entailed_by"]["slot"])
                and f.get("subject") == u["subject"]
                and isinstance(f.get("value"), str)
                and phrase(f["value"]) in implied
                for f in out
            ):
                emit(-1, u["slot"], u["subject"], u["value"], "entailed")
    # A few published canonical predicates explicitly state several required
    # facts. Read the original typed claim before a weaker unit normalizes it.
    # Contradictory claims about the same source or target are never repaired.
    def names_subject(candidate, subject, explicit_components=False):
        if explicit_components:
            compound = TABLES["compound_fact_subjects"].get(task or "", {}).get(subject)
            return (
                compound is not None
                and isinstance(candidate, str)
                and len(re.split(r"\s+and\s+", str(canon(candidate)).replace("_", " ")))
                == len(compound["components"])
                and _subject_matches(candidate, subject, task) is not None
            )
        return _subject_matches(
            candidate, subject, task
        ) is not None or selector_matches(candidate, {"kind": subject}, task=task)

    valid_facts = [
        f
        for f in facts
        if isinstance(f, dict) and set(f) == {"slot", "subject", "value"}
    ]
    for rule in TABLES["typed_fact_entailments"].get(task or "", []):
        source = rule["source"]
        source_facts = [
            f
            for f in valid_facts
            if canon(f["slot"]) == canon(source["slot"])
            and names_subject(
                f["subject"],
                source["subject"],
                source.get("explicit_components", False),
            )
        ]
        if not any(
            _identical(canon(f["value"]), canon(source["value"])) for f in source_facts
        ):
            continue
        if any(
            not _identical(canon(f["value"]), canon(source["value"]))
            and not value_matches(source["value"], f["value"], task)
            for f in source_facts
        ):
            continue
        for target in rule["targets"]:
            targets = [
                u
                for u in units
                if canon(u["slot"]) == canon(target["slot"])
                and u["subject"] == target["subject"]
                and value_matches(target["value"], u["value"], task)
            ]
            if len(targets) != 1:
                continue
            if any(
                canon(f["slot"]) == canon(target["slot"])
                and names_subject(f["subject"], target["subject"])
                and not _identical(canon(f["value"]), canon(source["value"]))
                and not value_matches(f["value"], target["value"], task)
                and not value_matches(target["value"], f["value"], task)
                for f in valid_facts
            ):
                continue
            u = targets[0]
            for f in out:
                if (
                    canon(f.get("slot", "")) == canon(u["slot"])
                    and names_subject(f.get("subject"), u["subject"])
                    and (
                        _identical(canon(f.get("value")), canon(source["value"]))
                        or (
                            value_matches(u["value"], f.get("value"), task)
                            and not value_matches(f.get("value"), u["value"], task)
                        )
                    )
                ):
                    f.update(
                        subject=copy.deepcopy(u["subject"]),
                        value=copy.deepcopy(u["value"]),
                    )
                    notes.append(
                        {
                            "fact_index": -1,
                            "rule": "typed_canonical_component",
                            "fact": copy.deepcopy(f),
                        }
                    )
            emit(-1, u["slot"], u["subject"], u["value"], "typed_canonical_entailment")
    scope_rule = TABLES["selected_group_scopes"].get(task or "")
    if scope_rule is not None:
        scope_units = [
            u
            for u in units
            if (u["subject"], u["slot"], u["value"])
            == (scope_rule["subject"], scope_rule["slot"], scope_rule["value"])
        ]
        conflict = any(
            canon(f["slot"]) == canon(scope_rule["slot"])
            and names_subject(f["subject"], scope_rule["subject"])
            and not value_matches(f["value"], scope_rule["value"], task)
            for f in valid_facts
        )
        explicit_all = any(
            f["slot"] == "reset_after"
            and names_subject(f["subject"], "robot_arm")
            and isinstance(f["value"], dict)
            and f["value"].get("completed_operation", "place") == "place"
            and f["value"].get("goal", "arm_home") == "arm_home"
            and all(
                key not in f["value"] or canon(f["value"][key]) == canon(token)
                for key, token in scope_rule["reset_after_tokens"].items()
            )
            and any(
                canon(f["value"].get(key)) == canon(token)
                for key, token in scope_rule["reset_after_tokens"].items()
            )
            for f in valid_facts
        )
        context = _SCENE_CONTEXT.get()
        groups = (
            context["groups"]
            if context is not None and context["task"] == task
            else None
        )
        expected_groups = (
            {phrase(shape): count for shape, count in groups}
            if groups is not None
            else {}
        )
        complete_counts = False
        quantities_conflict = False
        if (
            groups is not None
            and len(expected_groups) == len(groups)
            and set(expected_groups) == set(scope_rule["categories"])
        ):
            selected, counts_valid = {}, True
            for f in valid_facts:
                if f["slot"] not in scope_rule["quantity_slots"]:
                    continue
                selector = f["subject"]
                if isinstance(selector, dict) and set(selector) - {
                    "kind",
                    "category",
                    "color",
                }:
                    counts_valid = False
                    continue
                categories = [
                    cat
                    for cat in expected_groups
                    if selector_matches(
                        selector, {"kind": "toy_piece", "category": cat}, task=task
                    )
                ]
                if len(categories) != 1:
                    text = _as_phrase(selector)
                    ws = set(words(text)) if isinstance(text, str) else set()
                    if ws <= {"toy", "piece", "all", "movable"} and "piece" in ws:
                        if type(f["value"]) is not int or f["value"] != sum(
                            expected_groups.values()
                        ):
                            counts_valid = False
                    elif ws & {"toy", "piece", "star", "rectangle", "square", "circle"}:
                        counts_valid = False
                    continue
                category, value = categories[0], f["value"]
                if (
                    type(value) is not int
                    or value != expected_groups[category]
                    or (category in selected and selected[category] != value)
                ):
                    counts_valid = False
                selected[category] = value
            complete_counts = counts_valid and selected == expected_groups
            quantities_conflict = not counts_valid
        if (
            len(scope_units) == 1
            and not conflict
            and not quantities_conflict
            and (explicit_all or complete_counts)
        ):
            u = scope_units[0]
            emit(
                -1,
                u["slot"],
                u["subject"],
                u["value"],
                (
                    "explicit_all_scope"
                    if explicit_all
                    else "verified_instruction_group_coverage"
                ),
            )
    # A generic support relation can be stated separately for every registered
    # subtype. This never supplies an omitted all_movable/scope obligation.
    for rule in TABLES["subtype_fact_unions"].get(task or "", []):
        for u in units:
            if (u["subject"], u["slot"]) != (rule["subject"], rule["slot"]):
                continue
            covered = set()
            for f in facts:
                if not isinstance(f, dict) or set(f) != {"slot", "subject", "value"}:
                    continue
                if f["slot"] not in rule["source_slots"] or not value_matches(
                    f["value"], u["value"], task
                ):
                    continue
                subject = f["subject"]
                if isinstance(subject, dict):
                    if set(subject) - {"kind", "category", "color"}:
                        continue
                    name = subject.get("category", subject.get("kind"))
                else:
                    name = subject
                if not isinstance(name, str):
                    continue
                ws = set(words(name))
                if ws & {"not", "no", "or", "and", "never", "without"}:
                    continue
                matches = ws & set(rule["categories"])
                if (
                    len(matches) == 1
                    and not any(w.isdigit() or w in {"one", "single"} for w in ws)
                    and selector_matches(
                        subject,
                        {"kind": "toy_piece", "category": next(iter(matches))},
                        task=task,
                    )
                ):
                    covered |= matches
            if covered == set(rule["categories"]):
                emit(-1, u["slot"], u["subject"], u["value"], "complete_subtype_union")
    return out, notes


def _identical(a, b):
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


# ---------------------------------------------------------------- plans


def full_words(selector):
    """Every word of a plan object description, attributes included."""
    if isinstance(selector, str):
        return [w for w in words(selector) if w not in FILLERS]
    if isinstance(selector, dict):
        out = []
        for key in ("color", "kind", "category", "name", "part", "position"):
            if isinstance(selector.get(key), str):
                out.extend(w for w in words(selector[key]) if w not in FILLERS)
        return out
    return []


def describe(selector):
    """(noun words, attributes) of a plan object selector or phrase."""
    attrs = {}
    nouns = []
    if isinstance(selector, str):
        ws = words(selector)
        for i, w in enumerate(ws):
            if w == "of" and nouns and nouns[-1] in TABLES["part_words"]:
                # "handle of the left yellow mug": the mug, at its handle.
                attrs.setdefault("part", []).append(nouns.pop())
                continue
            if w in PREPOSITIONS and nouns and any(
                x not in FILLERS and x not in DIRECTIONS and x not in COLORS
                for x in ws[i + 1:]
            ):
                # "matching peg on white pegboard": the rest describes another
                # object; "white basket on the right" keeps its position.
                break
            if w in FILLERS:
                continue
            if w in COLORS and w not in ("light", "dark", "bright"):
                attrs.setdefault("color", []).append(w)
            elif w in DIRECTIONS:
                attrs.setdefault("position", []).append(POSITION_FORMS.get(w, w))
            elif w.isdigit():
                attrs.setdefault("digit", []).append(w)
            elif w == "free":
                attrs["free"] = [True]
            elif w not in ("light", "dark", "bright"):
                nouns.append(w)
        return nouns, attrs
    if not isinstance(selector, dict):
        return nouns, attrs
    # The category is the identity when present; the kind is then only a role.
    identity = ("category",) if "category" in selector else ("kind", "name")
    for key, value in selector.items():
        if key in identity:
            sub_nouns, sub_attrs = describe(str(value))
            nouns.extend(sub_nouns)
            for k, v in sub_attrs.items():
                attrs.setdefault(k, []).extend(v)
        elif key == "color":
            attrs.setdefault("color", []).append(phrase(value))
        elif key == "position":
            attrs.setdefault("position", []).append(
                " ".join(POSITION_FORMS.get(w, w) for w in words(value))
            )
        elif key in ("digit", "symbol"):
            attrs.setdefault("digit", []).append(str(value).strip())
        elif key == "head_index":
            attrs.setdefault("head_index", []).append(value)
        elif key == "part":
            attrs.setdefault("part", []).append(phrase(value))
        elif key == "free":
            attrs["free"] = [bool(value)]
        elif key == "group":
            attrs.setdefault("group", []).append(phrase(value))
    return nouns, attrs


def generic_only(selector):
    if isinstance(selector, dict):
        values = [v for k, v in selector.items() if k in ("kind", "name", "category")]
        if len(values) != len(selector):
            return False
        text = " ".join(str(v) for v in values)
    elif isinstance(selector, str):
        text = selector
    else:
        return False
    ws = words(text)
    generic = {word(w) for w in TABLES["generic_all_words"]}
    return bool(ws) and all(w in generic for w in ws)


def expected_names(expected, aliases=(), task=None):
    names = []
    keys = ("category",) if "category" in expected else ("kind", "name")
    for key in keys:
        if key in expected and isinstance(expected[key], str):
            names.append(expected[key])
            names.extend(asset_names(task, expected[key]))
            if key != "category":
                names.extend(role_names(expected[key]))
    names.extend(a for a in aliases if isinstance(a, str))
    return [[w for w in words(n) if w not in FILLERS] for n in names if n]


GENERIC_HEADS = {"piece", "block", "object", "item", "thing", "shape"}


def head(ws):
    """Last word that is not a generic head ("star piece" -> star)."""
    core = [w for w in ws if w not in GENERIC_HEADS]
    return (core or ws or [""])[-1]


def nouns_match(nouns, expected, aliases=(), task=None):
    if not nouns or set(nouns) & {
        "no",
        "not",
        "neither",
        "nor",
        "without",
        "except",
        "or",
    }:
        return False
    for name in expected_names(expected, aliases, task):
        if not name:
            continue
        extra = [w for w in nouns if w not in name]
        generic_name = all(w in GENERIC_HEADS for w in name)
        if set(name) <= set(nouns) and len(extra) <= 3 and (
            generic_name or head(nouns) == head(name)
        ):
            return True
        if set(nouns) <= set(name) and head(nouns) == head(name):
            return True
    return False


def _kind_level(nouns, kind):
    """The description names the reference kind itself, not a subtype."""
    generic = {"block", "object", "item", "piece", "thing"}
    left = [w for w in nouns if w not in generic]
    right = [w for w in words(kind or "") if w not in generic]
    return not left or left == right


def _attr_ok(key, stated, expected):
    if key == "color":
        # "mustard-yellow" is a yellow; "white polka-dot" is a white.
        want = phrase(expected)
        parts = set(want.replace("-", " ").split())
        return all(s == want or set(s.replace("-", " ").split()) <= parts for s in stated)
    if key == "position":
        want = " ".join(POSITION_FORMS.get(w, w) for w in words(expected))
        return all(s == want for s in stated)
    if key == "digit":
        return all(str(s) == str(expected).strip() for s in stated)
    if key == "head_index":
        return all(not isinstance(s, bool) and s == expected for s in stated)
    if key == "part":
        want = phrase(expected)
        return all(s == want or same_term(s, expected) for s in stated)
    if key == "free":
        return all(s == bool(expected) for s in stated)
    return True


def consistent(pred, expected):
    """A phrase states no color, position or digit that contradicts the
    expected object ("white mug" is not the mustard-yellow mug)."""
    if not isinstance(expected, dict):
        return True
    nouns, attrs = describe(pred)
    for key, attr in (("color", "color"), ("position", "position"),
                      ("digit", "digit"), ("symbol", "digit")):
        if key in expected and attr in attrs and not _attr_ok(attr, attrs[attr], expected[key]):
            return False
    return True


def selector_matches(pred, expected, aliases=(), task=None, others=(), identify=False):
    """v2: the description names the expected object and contradicts none of
    its stated attributes; attributes the reference leaves open are neutral.
    ``identify`` requires at least one of the reference's color/position to be
    stated (a target basket must be told apart from the other baskets)."""
    if not isinstance(expected, dict) or isinstance(pred, dict) and (
        "all" in pred or "var" in pred
    ):
        return False
    identity_values = (
        [pred]
        if isinstance(pred, str)
        else (
            [pred[k] for k in ("kind", "name", "category", "group") if k in pred]
            if isinstance(pred, dict)
            else []
        )
    )
    if any(
        set(words(v)) & {"no", "not", "neither", "nor", "without", "except", "or"}
        for v in identity_values
    ):
        return False
    if isinstance(pred, dict) and set(pred) == {"group"}:
        group = group_role(pred["group"])
        if group is not None and group == expected.get("kind"):
            return True
    if isinstance(pred, dict) and "group" in pred and "group" in expected:
        left, right = group_role(pred["group"]), group_role(expected["group"])
        if not (left is not None and left == right) and phrase(pred["group"]) != phrase(
            expected["group"]
        ):
            return False
    nouns, attrs = describe(pred)
    full = full_words(pred)
    groups = [nouns]
    if isinstance(pred, dict):
        for key in ("kind", "name", "category"):
            if isinstance(pred.get(key), str):
                groups.append(describe(pred[key])[0])
    kind = expected.get("kind")
    part_named = False
    if isinstance(expected.get("part"), str):
        # "left sleeve" names the left_sleeve part of the garment.
        part = [w for w in words(expected["part"]) if w not in FILLERS]
        rest = [w for w in nouns if w not in part]
        if part and set(part) <= set(full) and (
            not rest or nouns_match(rest, expected, aliases, task)
        ):
            part_named = True
            attrs.pop("position", None)
            attrs.pop("part", None)
    if part_named:
        pass
    elif kind is not None and open_role(kind):
        if not nouns and not attrs:
            return False
        if any(nouns_match(nouns, o, (), task) for o in others):
            return False
        # An open role is filled by an object of its own, never by an object
        # kind the tables already know (a key, a basket, the robot arm).
        if any(
            nouns_match(nouns, {"kind": k}, (), task)
            for k in TABLES["role_names"]
        ):
            return False
    elif kind in TABLES["symbol_roles"] and "digit" in attrs and not any(
        nouns_match(g, {"kind": k}, (), task)
        for g in groups
        for k in TABLES["role_names"]
        if k not in TABLES["symbol_roles"]
    ):
        # {"symbol": "+"} is the "+" tile; the role is filled by its symbol.
        part_named = True
    elif nouns:
        if not any(nouns_match(g, expected, aliases, task) for g in groups + [full]):
            return False
    elif not attrs:
        # Attribute-only descriptions ({"color": "white", "position": "left"})
        # are compared on their attributes below.
        return False
    mapping = {"color": "color", "position": "position", "digit": "digit",
               "symbol": "digit", "head_index": "head_index", "part": "part",
               "free": "free"}
    seen = set()
    for key, attr in mapping.items():
        if key == "head_index" and not _kind_level(nouns, expected.get("kind")):
            # head_index counts within the stated kind (protocol): "star 1"
            # is the first star, not the first piece, so it is not compared.
            continue
        if key in expected and attr in attrs:
            if not _attr_ok(attr, attrs[attr], expected[key]):
                return False
            seen.add(key)
    if not nouns and not full and not seen and not part_named:
        return False
    if identify and any(k in expected for k in ("color", "position")):
        # A mandatory target must be told apart from the other objects of its
        # kind: at least one of the reference's color/position is stated (the
        # instruction itself names "the left basket"); none may contradict.
        if not seen & {"color", "position"}:
            return False
    return True


def parameter_alternatives(params, key):
    """Values a candidate gives for parameter ``key`` under any spelling."""
    if not isinstance(params, dict):
        return []
    keys = [key] + list(TABLES["parameter_keys"].get(key, ()))
    return [(k, params[k]) for k in keys if k in params]


def parameter_spelling(key):
    """The canonical parameter a candidate key spells, or the key itself."""
    for canonical, spellings in TABLES["parameter_keys"].items():
        if key in spellings:
            return canonical
    return key


def normalize_parameters(params, task=None):
    """Canonical parameter keys; split target fields merged into the target."""
    if not isinstance(params, dict):
        return params
    out = dict(params)
    for canonical, spellings in TABLES["parameter_keys"].items():
        if canonical in out:
            continue
        for spelling in spellings:
            if spelling in out:
                out[canonical] = out.pop(spelling)
                break
    target = out.get("target")
    for key in list(out):
        for field in ("color", "position"):
            if key != field and key.endswith("_" + field) and key.split("_")[0] in (
                "target", "basket", "bowl", "box", "pad", "peg",
            ):
                if isinstance(target, str):
                    target = {"name": target}
                if isinstance(target, dict):
                    target = dict(target)
                    target.setdefault(field, out.pop(key))
    if target is not None:
        out["target"] = target
    return out


def goals_equivalent(a, b, step=None):
    if a == b:
        return True
    if any(a in cls and b in cls for cls in TABLES["goal_equivalents"]):
        return True
    if b == "reference_image_match" and a == "matching_candidate" and step is not None:
        return reference_match_declared(step)
    for rule in TABLES["conditional_goal_equivalents"]:
        if b == rule["goal"] and a == rule["accepts"] and step is not None:
            values = json.dumps((step.get("parameters") or {}), default=str)
            if any(f'"{v}"' in values for v in rule["when_a_parameter_value_is"]):
                return True
    return False


def actions_equivalent(pred_action, ref_action, goal):
    if pred_action == ref_action or pred_action == "complete":
        return True
    allowed = TABLES["action_equivalents"].get(goal, ())
    return pred_action in allowed and ref_action in allowed


def implied_parameter(goal, key, value):
    """The goal already states this parameter; "*" means the protocol never
    asks for it (equation tokens are read in A, not restated in a plan)."""
    implied = TABLES["implied_parameters"].get(goal, {})
    return key in implied and (implied[key] == "*" or canon(implied[key]) == canon(value))


def instrument_target(step):
    """For "cover the block with the cup" written as object=cup, target=block:
    the target, carrying the cup's position when it states none."""
    if step.get("action") not in TABLES["instrument_actions"]["actions"]:
        return None
    params = step.get("parameters") or {}
    target = next((v for _, v in parameter_alternatives(params, "target")), None)
    if target is None:
        return None
    _, tool = describe(step.get("object"))
    if isinstance(target, str):
        target = {"name": target}
    if not isinstance(target, dict):
        return None
    target = dict(target)
    if "position" not in target and tool.get("position"):
        target["position"] = tool["position"][0]
    return target


def grasp_detail(params):
    if not isinstance(params, dict):
        return params is None
    if set(params) - set(TABLES["grasp_detail_parameters"]) - {"facts"}:
        return False
    if "facts" not in params:
        return True
    facts = params["facts"]
    return isinstance(facts, list) and all(
        isinstance(f, dict)
        and set(f) == {"slot", "subject", "value"}
        and f["slot"] in {"held_part", "free_part", "contact_part"}
        and isinstance(_as_phrase(f["value"]), str)
        for f in facts
    )


def assembled_goal_subject(selector, goal):
    rule = TABLES["assembled_goal_subjects"].get(goal)
    if rule is None:
        return False
    if isinstance(selector, dict):
        if not selector or set(selector) - {"kind", "name", "group"}:
            return False
        text = " ".join(str(v) for v in selector.values())
    elif isinstance(selector, str):
        text = selector
    else:
        return False
    ws = set(words(text))
    required = set(rule["required"]) <= ws or any(
        set(v) <= ws for v in rule.get("alternative_required", [])
    )
    return required and ws <= set(rule["allowed"])


def group_role(value):
    if not isinstance(value, str):
        return None
    name = phrase(value)
    for role, names in TABLES["group_role_names"].items():
        if name in {phrase(v) for v in names}:
            return role
    return None


def reference_match_declared(step):
    if step.get("action") not in {"match", "select"}:
        return False
    if step.get("goal") == "reference_image_match":
        return True
    if step.get("goal") != "matching_candidate":
        return False
    params = step.get("parameters") or {}
    if not any(
        same_term(params.get(k), "visual_reference_match")
        for k in ("selection_criterion", "selection_rule")
    ):
        return False
    for key in ("reference", "target"):
        ref = params.get(key)
        if isinstance(ref, str) and phrase(ref) in {
            "board image",
            "reference board image",
            "image on reference board",
        }:
            return True
        if not isinstance(ref, dict):
            continue
        if (
            set(ref) == {"kind", "group"}
            and phrase(ref["kind"]) == "image"
            and phrase(ref["group"]) in {"board", "reference board"}
        ):
            return True
        if (
            set(ref) == {"kind", "part"}
            and phrase(ref["kind"]) == "board"
            and phrase(ref["part"]) == "reference image"
        ):
            return True
    return False


def same_candidate(left, right):
    if _identical(canon(left), canon(right)):
        return True
    if isinstance(left, str) and isinstance(right, str):
        descriptions = [describe(s) for s in (left, right)]
        if not descriptions[0][0] or descriptions[0][0] != descriptions[1][0]:
            return False
        if any(
            set(words(s)) & {"no", "not", "or", "nor", "without"} for s in (left, right)
        ):
            return False
        attrs = [d[1] for d in descriptions]
        if any(attrs[0][k] != attrs[1][k] for k in attrs[0].keys() & attrs[1].keys()):
            return False
        sources = [
            re.findall(
                r"\b(?:on|from) (?:the )?(conveyor(?: belt)?|table(?:top)?)\b",
                phrase(s),
            )
            for s in (left, right)
        ]
        return not (sources[0] and sources[1] and sources[0] != sources[1])
    if not isinstance(left, dict) or not isinstance(right, dict):
        return False
    for key in ("kind", "name", "category", "color", "head_index"):
        if (
            key in left
            and key in right
            and not _identical(canon(left[key]), canon(right[key]))
        ):
            return False
    if "position" in left and "position" in right:
        positions = [
            tuple(POSITION_FORMS.get(w, w) for w in words(s["position"]))
            for s in (left, right)
        ]
        if positions[0] != positions[1]:
            return False
    if "group" in left and "group" in right:
        groups = [group_role(s["group"]) or phrase(s["group"]) for s in (left, right)]
        if groups[0] != groups[1]:
            return False
    if "name" in left and "name" in right:
        return True
    if left.get("kind") not in (None, "object") and left.get("kind") == right.get(
        "kind"
    ):
        return True
    shared_conveyor = (
        group_role(left.get("group")) == group_role(right.get("group")) == "conveyor"
    )
    pointers = {phrase(v) for v in TABLES["candidate_pointer_names"]}
    return shared_conveyor and any(
        phrase(s.get("name", "")) in pointers for s in (left, right)
    )


def counterpart_binding_declared(step):
    if (
        step.get("action") not in {"match", "select"}
        or step.get("goal") != "matching_foreground_counterpart"
    ):
        return False
    params = step.get("parameters") or {}
    for key in ("count", "selected_quantity"):
        if key in params and (type(params[key]) is not int or params[key] != 1):
            return False
    if not any(
        same_term(params.get(k), "visual_reference_match")
        for k in ("selection_rule", "selection_criterion")
    ):
        return False
    obj, target = step.get("object"), params.get("target")

    def foreground(selector):
        return (
            isinstance(selector, dict)
            and set(selector) == {"group"}
            and group_role(selector["group"]) == "execution_group"
        )

    return (foreground(obj) and target == {"var": "item"}) or (
        obj == {"var": "item"} and foreground(target)
    )


def counterpart_pointer(selector):
    return (
        isinstance(selector, dict)
        and len(selector) == 1
        and next(iter(selector)) in {"name", "group"}
        and phrase(next(iter(selector.values())))
        in {phrase(v) for v in TABLES["counterpart_pointer_names"]}
    )


def class_selector_matches(selector, expected, task=None):
    """A named material group can fill a pure class-level material role.

    Explicit instance or attribute requirements use the ordinary strict
    selector path. Prepositional tails never turn a different head noun into
    a material ("cup near wooden blocks" is a cup).
    """
    if expected != {"kind": "building_material"} or not isinstance(selector, dict):
        return False
    if set(selector) - {"kind", "name", "group", "color"}:
        return False
    description = next(
        (
            selector[k]
            for k in ("kind", "name", "group")
            if isinstance(selector.get(k), str)
        ),
        None,
    )
    if description is None:
        return False
    prefix = re.split(r"\binitially\b|\bin the initial\b", description, maxsplit=1)[0]
    nouns = describe(prefix)[0]
    if not set(nouns) & {
        "block",
        "board",
        "plank",
        "beam",
        "brick",
        "cuboid",
        "prism",
        "wooden",
    }:
        return False
    words_kept = [w for w in nouns if w not in TABLES["material_class_qualifiers"]]
    return nouns_match(words_kept, expected, task=task)
