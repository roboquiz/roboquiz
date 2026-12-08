"""Candidate-only guards against normalizing rejected values as assertions.

These guards never receive the grading reference. They recognize a deliberately
small set of definite nonanswers and reject positive extraction from negative,
uncertain, comparative or metalinguistic contexts. Other semantics remain the
fixed normalizer's responsibility.
"""
from __future__ import annotations

import re

from .schema import EvidenceError


CARDINALS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
NUMBER = r"(?:-?\d+|" + "|".join(CARDINALS) + r")"
QUALIFIERS = r"(?:\s+(?:digit|number|bread|building|wooden|movable|toy|circular|colored|colourful)){0,3}"
NOUNS = r"(?:digits?|numbers?|blocks?|pieces?|objects?|pads?|mugs?|cards?|circles?|buttons?|slices?(?: of bread)?)"
CORRECTION = re.compile(r"\b(?:but|however|rather|instead)\b", re.I)
CLAUSE_BOUNDARY = re.compile(r"[.!?;\n]")
UNASSERTED = re.compile(r"\b(?:not|never|neither|nor|cannot|can't|couldn't|isn't|aren't|don't|doesn't|"
    r"unsure|uncertain|uncertainty|maybe|perhaps|probably|possibly|whether|might|seems?|guess|guessing|"
    r"example|examples|hypothetical|hypothetically|suppose|assuming|word|words|mention|mentioned|"
    r"refuse|refusal|unable|unknown|approximately|approximate|about|around|nearly|almost|roughly|"
    r"more|less|fewer|least|most|between|range|missing|absent|excluded|removed|allegedly|"
    r"incorrect|incorrectly|false|falsely|claimed)\b", re.I)


def _clean(text):
    return re.sub(r"[*_`]", "", text.strip()).strip()


def definite_nonanswer(kind, answer):
    """Return a reason only for a complete, plainly nonaffirmative response."""
    if kind not in ("scalar_exact", "enum_exact"):
        return None
    clean = _clean(answer)
    # A correction or another statement may supply a legitimate answer. Do not
    # turn 'not three but four' or 'not blue; orange' into an automatic zero.
    if CORRECTION.search(clean) or re.search(r"[.;!?]\s*\S", clean):
        return None
    if kind == "scalar_exact" and re.fullmatch(
        r"(?:there (?:are|is)|i count)\s+not\s+(?:exactly\s+)?" + NUMBER +
        r"(?:" + QUALIFIERS + r"\s+" + NOUNS + r")?[.]?", clean, re.I):
        return "explicit_negation_without_an_asserted_count"
    if re.fullmatch(r"i\s+(?:cannot|can't|am unable to)\s+(?:tell|determine|answer|say|identify|decide|know)\b[^.!?;]*[.]?", clean, re.I):
        return "explicit_inability_without_an_asserted_answer"
    if kind == "enum_exact" and re.fullmatch(
        r"(?:it|this|that|the (?:digit |number |wooden |toy )?(?:blocks?|objects?|pieces?|pads?|buttons?))\s+(?:is|are)\s+not\s+[^.!?;]+[.]?", clean, re.I):
        return "explicit_negation_without_an_asserted_category"
    return None


def _clause(answer, start, end):
    boundaries = list(CLAUSE_BOUNDARY.finditer(answer))
    left = max([0] + [m.end() for m in boundaries if m.end() <= start])
    right = min([len(answer)] + [m.start() for m in boundaries if m.start() >= end])
    return left, right


def _positive_context(answer, start, end):
    left, right = _clause(answer, start, end)
    if right < len(answer) and answer[right] == "?":
        return False
    corrections = list(CORRECTION.finditer(answer, left, right))
    # 'not only ... but also ...' adds another claim rather than replacing the
    # rejected value with a single definite answer.
    additive = bool(re.search(r"\bnot\s+only\b", answer[left:right], re.I))
    if corrections and not additive:
        # The rejected side of a correction cannot support its submitted value.
        if start < corrections[-1].end():
            return False
        left = corrections[-1].end()
    context = answer[left:right]
    # Epistemic 'could/may be blue' differs from a task permission such as
    # 'the lever may be pressed after both slices are inserted'. Scope these
    # modal words to a directly supplied value, not every rule sentence.
    if re.search(r"\b(?:may|could)\s+(?:be\s+)?(?:an?\s+)?$", answer[left:start], re.I):
        return False
    return not UNASSERTED.search(context)


def validate_value_assertion(answer, evidence):
    """Reject a positive scalar/category inferred from an unasserted mention.

    Examine original-answer clauses, even if the normalizer quotes only the
    numeral/color and omits the word 'not'. A correction is scoped: the value
    after 'but' can be asserted while the rejected earlier value cannot.
    """
    kind, value = evidence.get("kind"), evidence.get("value")
    if kind not in ("scalar_exact", "enum_exact") or value is None:
        return
    if definite_nonanswer(kind, answer):
        raise EvidenceError("normalized positive value contradicts explicit nonanswer")
    spans = evidence.get("spans", [])
    if kind == "scalar_exact" or isinstance(value, (int, float)):
        terms = [str(value)]
        if isinstance(value, int) and 0 <= value < len(CARDINALS):
            terms.append(CARDINALS[value])
    else:
        terms = [str(value).replace("_", " "), str(value)]
    pattern = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(t) for t in terms) + r")(?!\w)", re.I)
    occurrences = [m for m in pattern.finditer(answer) if any(
        span["start"] <= m.start() < m.end() <= span["end"] for span in spans)]
    # The yes/no category itself is a valid answer, including 'No. ...'.
    if kind == "enum_exact" and str(value).lower() in ("yes", "no") and occurrences:
        return
    if occurrences:
        if not any(_positive_context(answer, m.start(), m.end()) for m in occurrences):
            raise EvidenceError("normalized value has only negated, uncertain or contextual mentions")
    elif spans:
        # A canonical alias need not be literal (e.g. handle_opening). In that
        # case still prohibit an entirely negative/uncertain quoted statement.
        if not any(_positive_context(answer, span["start"], span["end"]) for span in spans):
            raise EvidenceError("normalized category has no affirmative source context")
