"""Conservative answer parsing: ambiguity is a grading fault, never a guessed zero."""
from __future__ import annotations

import json
import math
import re
from collections import Counter

from .schema import EvidenceError, span_for, validate_span, xyz
from .assertions import definite_nonanswer, validate_value_assertion

NUMBER_WORDS = {word: i for i, word in enumerate(("zero", "one", "two", "three",
    "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
    "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"))}
COLORS = ("white", "black", "red", "green", "blue", "yellow", "orange", "purple",
    "violet", "turquoise", "pink", "brown", "gray", "grey", "blue-green")
DEFAULT_ENUM_ALIASES = {value: [value] for value in COLORS}
DEFAULT_ENUM_ALIASES.update({"left": ["left", "to the left", "left of"],
    "right": ["right", "to the right", "right of"], "above": ["above", "over"],
    "below": ["below", "underneath", "under"], "yes": ["yes"], "no": ["no"]})

# Deterministic parsing is for direct answers, not semantic inference from an
# incidental numeral/color mention. These contexts are delegated to the public
# normalizer, which distinguishes a candidate error from a grader ambiguity.
SEMANTIC_CONTEXT = re.compile(r"\b(?:not|never|neither|nor|cannot|can't|couldn't|"
    r"isn't|aren't|don't|doesn't|unsure|uncertain|maybe|perhaps|probably|possibly|"
    r"whether|guess|guessing|example|examples|hypothetical|suppose|assuming|"
    r"word|words|mention|mentioned|answer|refuse|refusal|unable|unknown|"
    r"approximately|approximate|about|around|nearly|almost|roughly|"
    r"more|less|fewer|least|most|up to|or more|or fewer|between|range|"
    r"missing|absent|excluded|exclude|remaining|additional|extra|removed|"
    r"hypothetically|allegedly|incorrect|incorrectly|false|falsely|claimed)\b", re.I)


def _clean_statement(answer):
    return re.sub(r"[*_`]", "", answer.strip()).strip()


def _direct_quantity_statement(answer, number_match):
    clean = _clean_statement(answer)
    if SEMANTIC_CONTEXT.search(clean) or "?" in clean or "\n" in clean:
        return False
    number_pattern = r"(?:-?\d+|" + "|".join(NUMBER_WORDS) + r")"
    # A bare value, cardinal noun phrase or simple definite counting statement.
    # Contextual qualifications/conjunctions require semantic normalization.
    prefixes = r"(?:(?:there (?:are|is)|i count)\s+(?:exactly\s+)?)?"
    # Permit direct cardinal noun phrases used by these tasks; arbitrary prose
    # after a numeral may change what is counted and belongs to the Judge.
    qualifiers = r"(?:\s+(?:digit|number|bread|building|wooden|movable|toy|circular|colored|colourful)){0,3}"
    nouns = r"(?:digits?|numbers?|blocks?|pieces?|objects?|pads?|mugs?|cards?|circles?|buttons?|slices?(?: of bread)?)"
    tail = r"(?:" + qualifiers + r"\s+" + nouns + r")?"
    if not re.fullmatch(prefixes + number_pattern + tail + r"[.]?", clean, re.I):
        return False
    remainder = re.sub(number_pattern, "", clean, count=1, flags=re.I)
    return not re.search(r"\b(?:but|or|if|unless|except|seems?|might|may|can|could|should|would|will|is|are)\b",
        re.sub(r"^(?:there (?:are|is)|i count)\s+", "", remainder.strip(), flags=re.I), re.I)


def _affirmative_enum_tail(answer):
    clean = _clean_statement(answer)
    if SEMANTIC_CONTEXT.search(clean) or "?" in clean or "\n" in clean:
        return None
    # Work only in the asserted predicate, so the subject's incidental color
    # ("the blue button is on the right") cannot answer a color question.
    pattern = r"(?:(?:the [a-z][a-z -]{0,100}|it|this|that)\s+(?:is|are)\s+|(?:a|an)\s+)([^.!?;]+)[.]?"
    match = re.fullmatch(pattern, clean, re.I)
    if not match or re.search(r"\b(?:but|or|if|unless|except|seems?|might|may|can|could|should|would)\b", match.group(1), re.I):
        return None
    subject = clean[:match.start(1)]
    subject_colors = {color for color in COLORS if re.search(r"\b" + re.escape(color) + r"\b", subject, re.I)}
    predicate_colors = {color for color in COLORS if re.search(r"\b" + re.escape(color) + r"\b", match.group(1), re.I)}
    if subject_colors and predicate_colors:
        # Do not overlook conflicting or multi-attribute subject descriptors.
        return None
    # Return offsets in the original answer; decoration removal is not itself
    # valid evidence, so category matching still quotes the original string.
    return match.group(1)


def normalized_text(value):
    return re.sub(r"\s+", " ", str(value).strip().lower()).strip(" .,!;:\"'")


def token(value):
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        return int(value) if int(value) == value else value
    text = normalized_text(value)
    if text in NUMBER_WORDS:
        return NUMBER_WORDS[text]
    if re.fullmatch(r"-?\d+", text):
        return int(text)
    return {"×": "*", "x": "*", "÷": "/", "−": "-", "_": "?",
        "□": "?", "blank": "?", "empty": "?", "equals": "="}.get(text, text)


def ambiguous(reason):
    return {"status": "ambiguous", "reason": reason}


def parsed(kind, value, spans, **extra):
    return {"status": "parsed", "kind": kind, "value": value, "spans": spans,
            "normalizer": "deterministic.v1", **extra}


def json_answer(answer):
    text = answer.strip()
    if text.startswith("```"):
        match = re.fullmatch(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
        if not match:
            return None
        text = match.group(1)
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        return None


def _single_enum(answer, ref):
    data = json_answer(answer)
    if isinstance(data, dict) and set(data) == {"answer"}:
        data = data["answer"]
    accepted = ref.get("accepted_values", [ref.get("value")])
    requested = {normalized_text(v) for v in accepted}
    if requested & set(COLORS):
        default_categories = set(COLORS)
    elif requested & {"left", "right"}:
        default_categories = {"left", "right"}
    elif requested & {"above", "below"}:
        default_categories = {"above", "below"}
    elif requested & {"yes", "no"}:
        default_categories = {"yes", "no"}
    else:
        default_categories = set()
    aliases = {category: DEFAULT_ENUM_ALIASES[category] for category in default_categories}
    for canonical, terms in ref.get("aliases", {}).items():
        aliases[str(canonical)] = list(terms) + [str(canonical)]
    for value in accepted:
        aliases.setdefault(str(value), [str(value)])
    text = str(data) if isinstance(data, (str, int, float)) and not isinstance(data, bool) else answer
    if isinstance(data, (int, float)) and not isinstance(data, bool):
        return token(data), [span_for(answer, answer.strip())]
    whole = normalized_text(text)
    exact = [canonical for canonical, terms in aliases.items()
             if whole in {normalized_text(term) for term in terms}]
    if len(set(exact)) == 1:
        return token(exact[0]), [span_for(answer, answer.strip())]
    predicate = _affirmative_enum_tail(answer)
    if predicate is None:
        return None
    hits = {}
    for canonical, terms in aliases.items():
        for term in sorted(terms, key=len, reverse=True):
            if not re.search(r"(?<!\w)" + re.escape(str(term)) + r"(?!\w)", predicate, re.I):
                continue
            match = re.search(r"(?<!\w)" + re.escape(str(term)) + r"(?!\w)", answer, re.I)
            if match:
                hits[canonical] = {"start": match.start(), "end": match.end(), "quote": match.group()}
                break
    if len(hits) == 1:
        canonical, span = next(iter(hits.items()))
        # An unqualified negative mention is not affirmative evidence.
        prefix = answer[max(0, span["start"] - 12):span["start"]].lower()
        if re.search(r"\b(?:not|isn't|is not|never)\s*$", prefix):
            return None
        return token(canonical), [span]
    return None


def _number_list(answer):
    data = json_answer(answer)
    if isinstance(data, dict) and set(data) in ({"answer"}, {"digits"}, {"values"}, {"order"}):
        data = next(iter(data.values()))
    if isinstance(data, list) and all(isinstance(v, (int, str)) and not isinstance(v, bool) for v in data):
        return [token(v) for v in data], [span_for(answer, answer.strip())]
    # Plain numeral lists/arrow chains only: surrounding factual prose needs a Judge.
    if re.fullmatch(r"\s*\[?\s*-?\d+(?:\s*(?:,|→|->|and)\s*-?\d+)*\s*\]?\s*[.]?\s*", answer):
        matches = list(re.finditer(r"-?\d+", answer))
        return [int(m.group()) for m in matches], [
            {"start": m.start(), "end": m.end(), "quote": m.group()} for m in matches]
    return None


def _single_target_allowed(reference, question):
    return len(reference["objects"]) == 1 and not re.search(r"\b(?:each|every|all|centers|positions)\b", question or "", re.I)


def _points(answer, reference, question=""):
    data = json_answer(answer)
    frame = "environment_origin"
    if isinstance(data, dict) and "points" in data:
        if set(data) - {"points", "frame", "unit"}:
            return None
        frame = data.get("frame", frame)
        if data.get("unit", "m") != "m":
            return None
        data = data["points"]
    # Only a uniquely requested target may inherit the question's identity;
    # this never uses coordinate proximity or the target's position truth.
    if isinstance(data, list) and len(data) == 3 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in data):
        if not _single_target_allowed(reference, question):
            return None
        try:
            center = xyz(data)
        except ValueError:
            return None
        return [{"object_id": reference["objects"][0]["id"], "center_m": center}], frame
    if isinstance(data, dict):
        entries = [{"object": name, "center_m": center} for name, center in data.items()]
    elif isinstance(data, list):
        entries = data
    else:
        return None
    alias_map = {}
    for obj in reference["objects"] + reference.get("exempt_objects", []):
        for alias in [obj["id"]] + obj.get("aliases", []):
            alias_map.setdefault(normalized_text(alias), set()).add(obj["id"])
    points = []
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) - {"object", "object_id", "center_m", "xyz", "position"}:
            return None
        name = entry.get("object", entry.get("object_id"))
        if not isinstance(name, (str, int)) or isinstance(name, bool):
            return None
        identity = alias_map.get(normalized_text(name), set())
        if len(identity) > 1:
            return None
        try:
            center = xyz(entry.get("center_m", entry.get("xyz", entry.get("position"))))
        except ValueError:
            return None
        points.append({"object_id": next(iter(identity)) if identity else "unbound:" + str(name),
                       "center_m": center})
    return points, frame


def parse_answer(item, answer):
    """Only unambiguous syntax/declared aliases pass; free semantics use fixed Judge."""
    kind, ref = item["scoring_type"], item["reference"]
    invalid_reason = definite_nonanswer(kind, answer)
    if invalid_reason:
        return {"status": "candidate_invalid", "kind": kind, "reason": invalid_reason,
            "spans": [span_for(answer, answer.strip())], "normalizer": "candidate_assertion_guard.v1"}
    if not answer.strip():
        empties = {"scalar_exact": None, "enum_exact": None, "point3d_2cm": [],
            "multiset_f1": [], "sequence_pairs": [], "equation_tokens": []}
        if kind == "sequence_pairs" and "sequences" in ref:
            empties[kind] = [[] for _ in ref["sequences"]]
        if kind in empties:
            return parsed(kind, empties[kind], [], frame="environment_origin")
        if kind in ("object_fact_units", "binding_units", "structured_semantic_units"):
            return {"status": "parsed", "kind": kind, "units": [
                {"unit_id": u["id"], "correct": False, "span": None, "reason": "omitted"}
                for u in ref["required_units"]], "bad_extra": [], "normalizer": "empty_answer.v1"}
        if kind == "C_plan_partial":
            return {"status": "parsed", "kind": kind,
                "extracted_plan": {"nodes": [], "before": [], "diagnostics": []},
                "variants": [{"variant_id": v["id"], "predicted_nodes": [], "matches": [],
                    "predicted_before": [], "optional_predicted_ids": [], "diagnostics": []}
                    for v in ref["variants"]], "normalizer": "empty_answer.v1"}
    if kind == "scalar_exact":
        data = json_answer(answer)
        if isinstance(data, dict) and set(data) == {"answer"}:
            data = data["answer"]
        if isinstance(data, int) and not isinstance(data, bool):
            return parsed(kind, data, [span_for(answer, answer.strip())])
        matches = list(re.finditer(r"(?<![\w.])-?\d+(?![\w.])|\b(?:" + "|".join(NUMBER_WORDS) + r")\b", answer, re.I))
        if len(matches) == 1:
            m = matches[0]
            if not _direct_quantity_statement(answer, m):
                return ambiguous("count_context_requires_semantic_normalization")
            return parsed(kind, token(m.group()), [{"start": m.start(), "end": m.end(), "quote": m.group()}])
        return ambiguous("not_one_unambiguous_integer")
    if kind == "enum_exact":
        result = _single_enum(answer, ref)
        return parsed(kind, *result) if result else ambiguous("enum_meaning_requires_semantic_normalization")
    if kind in ("multiset_f1", "sequence_pairs"):
        result = _number_list(answer)
        if result:
            return parsed(kind, *result)
        data = json_answer(answer)
        if kind == "sequence_pairs" and "sequences" in ref and isinstance(data, list) and all(isinstance(v, list) for v in data):
            return parsed(kind, [[token(t) for t in seq] for seq in data], [span_for(answer, answer.strip())])
        if isinstance(data, list) and all(isinstance(v, str) for v in data):
            return parsed(kind, [token(v) for v in data], [span_for(answer, answer.strip())])
        return ambiguous("list_members_and_scope_require_normalization")
    if kind == "equation_tokens":
        data = json_answer(answer)
        if isinstance(data, list):
            return parsed(kind, [token(v) for v in data], [span_for(answer, answer.strip())])
        if re.fullmatch(r"\s*[?□\d+*/×÷−=_ .-]+\s*", answer) and "=" in answer:
            matches = list(re.finditer(r"\d+|[?□+*/×÷−=_-]", answer))
            return parsed(kind, [token(m.group()) for m in matches], [
                {"start": m.start(), "end": m.end(), "quote": m.group()} for m in matches])
        return ambiguous("equation_slots_require_normalization")
    if kind == "point3d_2cm":
        result = _points(answer, ref, item["question_en"])
        if result:
            value, frame = result
            return parsed(kind, value, [span_for(answer, answer.strip())], frame=frame)
        return ambiguous("coordinate_binding_or_format_requires_normalization")
    if kind in ("object_fact_units", "binding_units", "structured_semantic_units"):
        # A full exact frozen alias may entail one or more declared semantic units.
        # Never accept a candidate's self-assigned correctness/score booleans.
        units, any_alias = [], False
        for unit in ref["required_units"]:
            terms = [unit["text_en"]] + unit.get("accepted_aliases", [])
            exact = next((term for term in terms if normalized_text(answer) == normalized_text(term)), None)
            if exact:
                any_alias = True
            units.append({"unit_id": unit["id"], "correct": bool(exact),
                "span": span_for(answer, answer.strip()) if exact else None,
                "reason": "frozen_exact_alias" if exact else "omitted"})
        if any_alias:
            return {"status": "parsed", "kind": kind, "units": units, "bad_extra": [],
                    "normalizer": "frozen_exact_alias.v1"}
    return ambiguous("free_text_requires_frozen_semantic_judge")


def validate_normalized(answer, evidence):
    if not isinstance(evidence, dict) or evidence.get("status") != "parsed":
        raise EvidenceError("only parsed evidence is gradeable")
    kind = evidence.get("kind")
    if kind in ("scalar_exact", "enum_exact", "multiset_f1", "sequence_pairs", "equation_tokens", "point3d_2cm"):
        if "value" not in evidence or not isinstance(evidence.get("spans"), list):
            raise EvidenceError("value normalization requires explicit value and spans")
        value = evidence["value"]
        if kind == "scalar_exact" and value is not None and (isinstance(value, bool) or not isinstance(value, int)):
            raise EvidenceError("scalar normalization must be integer or explicit missing null")
        if kind == "enum_exact" and value is not None and (isinstance(value, bool) or not isinstance(value, (str, int, float))):
            raise EvidenceError("enum normalization must be one category or explicit missing null")
        if kind in ("multiset_f1", "sequence_pairs", "equation_tokens", "point3d_2cm") and not isinstance(value, list):
            raise EvidenceError("list normalization requires explicit list")
    def walk(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if key == "span":
                    validate_span(answer, child, allow_absent=True)
                elif key == "spans":
                    if not isinstance(child, list):
                        raise EvidenceError("spans must be a list")
                    for span in child:
                        validate_span(answer, span)
                else:
                    walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)
    walk(evidence)
    if answer.strip() and "value" in evidence and evidence["value"] is not None and not evidence.get("spans"):
        raise EvidenceError("nonempty parsed values require source evidence")
    if kind in ("scalar_exact", "multiset_f1", "sequence_pairs", "equation_tokens", "point3d_2cm") and evidence.get("value") is not None:
        _validate_numeric_source(answer, evidence)
    validate_value_assertion(answer, evidence)
    return evidence


def _validate_numeric_source(answer, evidence):
    """Numeric normalization cannot replace the candidate's submitted numbers.

    Exact spans establish provenance; this additional invariant checks numeric
    content, including declared cm/mm-to-meter conversion. Language judgments
    still decide identity and semantic categories from their public vocabulary.
    """
    spans = evidence.get("spans", [])
    intervals = sorted((span["start"], span["end"]) for span in spans)
    merged = []
    for start, end in intervals:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    source = " ".join(answer[start:end] for start, end in merged)
    literals = [float(match.group()) for match in re.finditer(
        r"(?<![\w.])[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?(?![\w.])", source)]
    literals += [float(NUMBER_WORDS[match.group().lower()]) for match in re.finditer(
        r"\b(?:" + "|".join(NUMBER_WORDS) + r")\b", source, re.I)]
    values = evidence["value"]
    if evidence["kind"] == "point3d_2cm":
        if re.search(r"\b(?:millimeters?|millimetres?|mm)\b", source, re.I):
            scales = [0.001]
        elif re.search(r"\b(?:centimeters?|centimetres?|cm)\b", source, re.I):
            scales = [0.01]
        else:
            scales = [1.]
        # Explicitly mixed physical units require semantic parsing per tuple;
        # do not guess one scale for the whole answer.
        if re.search(r"\b(?:meters?|metres?|m)\b", source, re.I) and scales != [1.]:
            scales.append(1.)
        submitted = [coordinate for point in values if isinstance(point, dict)
                     for coordinate in point.get("center_m", [])]
    else:
        scales = [1.]
        def numeric_tokens(value):
            if isinstance(value, list):
                return [number for member in value for number in numeric_tokens(member)]
            normalized = token(value)
            return [normalized] if isinstance(normalized, (int, float)) and not isinstance(normalized, bool) else []
        submitted = numeric_tokens(values)
        if evidence["kind"] in ("multiset_f1", "sequence_pairs", "equation_tokens"):
            available, needed = Counter(literals), Counter(submitted)
            if any(count > available[value] for value, count in needed.items()):
                raise EvidenceError("normalized numeric multiplicity exceeds quoted candidate evidence")
    for value in submitted:
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
            raise EvidenceError("normalized numeric value must be finite")
        if not any(abs(value - literal * scale) <= 1e-9 * max(1., abs(value)) for literal in literals for scale in scales):
            raise EvidenceError("normalized number is absent from quoted candidate evidence")


def validate_coordinate_sources(item, evidence, answer):
    """Require each identity/ordered XYZ tuple to be grounded in its own quote.

    A bag of scattered numerals cannot become an object coordinate. JSON tuples
    and explicit x/y/z labels preserve axis order. No geometry truth is read.
    """
    if item["scoring_type"] != "point3d_2cm":
        return
    reference = item["reference"]
    number = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
    # Treat only known LaTeX spacing as lexical whitespace, without deleting
    # candidate characters or shifting the source positions of ordered tuples.
    space = r"(?:\s|\\[,;:!]|\\(?:qquad|quad)(?![A-Za-z]))*"
    vector = re.compile(r"[\[(]" + space + "(" + number + ")" + space + r"[,;]" + space
        + "(" + number + ")" + space + r"[,;]" + space + "(" + number + ")" + space + r"[\])]")
    axes = re.compile(r"\bx\s*[:=]\s*(" + number + r")\s*[,;]?\s*y\s*[:=]\s*(" + number + r")\s*[,;]?\s*z\s*[:=]\s*(" + number + r")", re.I)
    unit = re.compile(r"\b(mm|millimeters?|millimetres?|cm|centimeters?|centimetres?|m|meters?|metres?)\b", re.I)
    def scale(name):
        return .001 if name.lower().startswith(("mm", "milli")) else .01 if name.lower().startswith(("cm", "centi")) else 1.
    aliases = {obj["id"]: [str(obj["id"])] + [str(alias) for alias in obj.get("aliases", [])]
        for obj in reference["objects"] + reference.get("exempt_objects", [])}
    tuples, tuple_indices = [], {}
    data = json_answer(answer)
    anonymous_json = isinstance(data, list) and len(data) == 3 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in data)
    if isinstance(data, dict) and set(data) <= {"points", "frame", "unit"}:
        anonymous_json = isinstance(data.get("points"), list) and len(data["points"]) == 3 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in data["points"])
    for span in evidence.get("spans", []):
        quoted = answer[span["start"]:span["end"]]
        matches = sorted(list(vector.finditer(quoted)) + list(axes.finditer(quoted)), key=lambda match: match.start())
        previous_end = 0
        for match in matches:
            # The most recent object description must bind this particular
            # tuple. Do not collect names from preceding object-coordinate rows.
            context = quoted[previous_end:match.start()]
            suffix = quoted[match.end():]
            suffix_unit = re.match(r"\s*(?:in\s+)?(" + unit.pattern.removeprefix(r"\b").removesuffix(r"\b") + r")", suffix, re.I)
            declared = {scale(found.group()) for found in unit.finditer(quoted)}
            factor = scale(suffix_unit.group(1)) if suffix_unit else next(iter(declared)) if len(declared) == 1 else 1. if not declared else None
            if factor is not None:
                record = {"xyz": [float(value) * factor for value in match.groups()],
                    "context": context, "source_start": span["start"] + match.start(),
                    "source_end": span["start"] + match.end()}
                key = (record["source_start"], record["source_end"])
                if key not in tuple_indices:
                    tuple_indices[key] = len(tuples)
                    tuples.append(record)
                elif len(record["context"]) > len(tuples[tuple_indices[key]]["context"]):
                    tuples[tuple_indices[key]]["context"] = record["context"]
            previous_end = match.end()
    consumed = set()
    for point in evidence["value"]:
        if not isinstance(point, dict) or set(point) != {"object_id", "center_m"}:
            raise EvidenceError("coordinate normalization must preserve object identity and tuple")
        identity = point["object_id"]
        if not isinstance(identity, str) or not identity.strip():
            raise EvidenceError("coordinate object_id must be a nonempty string")
        terms = aliases.get(identity, [identity.removeprefix("unbound:")])
        candidates = []
        for i, record in enumerate(tuples):
            if i in consumed or not all(abs(a - b) <= 1e-9 * max(1., abs(a)) for a, b in zip(xyz(point["center_m"]), record["xyz"])):
                continue
            named = any(re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", record["context"], re.I) for term in terms)
            anonymous_single = _single_target_allowed(reference, item["question_en"]) and identity == reference["objects"][0]["id"] and (anonymous_json or not record["context"].strip())
            if named or anonymous_single:
                candidates.append(i)
        if not candidates:
            raise EvidenceError("normalized XYZ tuple/identity is not supported by its own candidate quote")
        # Use source order, never geometry proximity or favorable score.
        consumed.add(candidates[0])
