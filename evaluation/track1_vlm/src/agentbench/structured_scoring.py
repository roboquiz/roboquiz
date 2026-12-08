"""Deterministic structured VQA grading; no provider, prompt, or model branch."""

from __future__ import annotations
import copy
import json
import math
from . import grading_equivalence as eq
from .compat import load
from .storage import fingerprint
from .structured_protocol import VERSION, ACTIONS, GOALS, CONDITIONS, SELECTOR_KEYS
from .structured_reference import compile_item, canon, SEMANTIC


class CandidateInvalid(ValueError):
    pass


# Lenient content matching (user decision, 2026-10-19). The answer format stays
# strict; inside a valid answer, a phrase that names exactly one reference term
# ("inside the box" -> box, "bottom bowl" -> bowl, "digit 7" -> 7) counts as that
# term. Negations, conjunctions and phrases naming several terms never match.
# v2 (user decision, 2026-10-21): any format error scores the whole answer 0,
# and the fixed equivalence tables in grading_equivalence widen how a
# well-formed answer may name a reference term (same tables for every model).
GRADER_REVISION = "agentbench.lenient-matching.v3"
_NEGATIONS = {"not", "no", "never", "without", "except", "neither", "nor", "none"}
_CONJUNCTIONS = {"and", "or", "plus", "versus", "vs", "&", "/"}
_FILLERS = {
    "the", "a", "an", "inside", "in", "into", "onto", "on", "to", "at", "of",
    "toward", "towards", "is", "are", "it", "its", "one",
}
_MAX_EXTRA_WORDS = 3
# A term from one of these groups is not matched when the phrase also uses a
# different word of the same group ("left, slightly right"; "blue with red").
_CONTRAST_GROUPS = (
    {"left", "right", "above", "below", "up", "down", "front", "behind", "back",
     "top", "bottom", "inside", "outside", "over", "under", "upper", "lower",
     "center", "middle"},
    {"red", "green", "blue", "yellow", "white", "black", "purple", "orange",
     "pink", "brown", "gray", "grey", "cream", "beige", "silver", "gold",
     "violet", "cyan", "magenta"},
    {"yes", "true", "false"},
    {"open", "closed", "upright", "sideway", "sideways", "empty", "full"},
)


def _stem(word):
    if len(word) > 4 and word.endswith("es") and word[-3] in "sxz":
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def _words(value):
    # Word forms ("rectangular" -> rectangle) and color synonyms
    # (purple -> violet) come from the v2 equivalence tables.
    return eq.words(value)


def _contains(words, part):
    n = len(part)
    return n > 0 and any(words[i : i + n] == part for i in range(len(words) - n + 1))


def _lenient_choice(predicted, candidates, canonical=None):
    """The single candidate a free-text phrase names, or None."""
    if not isinstance(predicted, str):
        return None
    words = _words(predicted)
    if not words or set(words) & (_NEGATIONS | _CONJUNCTIONS) or "/" in predicted:
        return None
    hits = []
    for candidate in candidates:
        if canonical is not None and not eq.asset_variant_consistent(
            predicted, canonical[candidate]
        ):
            continue
        part = _words(candidate)
        if _contains(words, part):
            start = next(
                i
                for i in range(len(words) - len(part) + 1)
                if words[i : i + len(part)] == part
            )
            prefix = words[:start]
            if any(
                _contains(prefix, _words(boundary))
                for boundary in ("next to", "beside", "near", "in front of")
            ):
                # "picture next to the unfolded garment" names the picture.
                continue
            extra = [w for w in words if w not in part and w not in _FILLERS]
            if len(extra) <= _MAX_EXTRA_WORDS:
                hits.append((candidate, part))
    if not hits:
        return None
    # "dark blue" against {"blue", "dark blue"} names the longer term.
    longest = max(len(part) for _, part in hits)
    best = {c for c, part in hits if len(part) == longest}
    meanings = {canonical[c] for c, _ in hits} if canonical is not None else None
    same_meaning = meanings is not None and len(meanings) == 1
    if not same_meaning and (
        len(best) != 1
        or any(
            not _contains(max(hits, key=lambda h: len(h[1]))[1], part)
            for _, part in hits
        )
    ):
        return None
    # Two registered spellings of one value are not alternative answers:
    # "stuffed toy" and "toy dog" both name the same plush toy.
    choice = sorted(best)[0]
    part = set(_words(choice))
    for group in _CONTRAST_GROUPS:
        if part & group and (set(words) & group) - part:
            return None
    return choice


class EvaluationFault(ValueError):
    pass


def _json(text):
    if len(text) > 262144:
        raise CandidateInvalid("answer_too_large")

    def pairs(rows):
        out = {}
        for k, v in rows:
            if k in out:
                raise CandidateInvalid("duplicate_json_key")
            out[k] = v
        return out

    def constant(value):
        raise CandidateInvalid("non_finite_json")

    try:
        value = json.loads(text, object_pairs_hook=pairs, parse_constant=constant)
    except (ValueError, TypeError, RecursionError) as e:
        raise CandidateInvalid("invalid_json") from e
    if not isinstance(value, dict):
        raise CandidateInvalid("answer_must_be_object")
    return value


def _equal(left, right):
    if isinstance(left, bool) != isinstance(right, bool):
        return False
    if isinstance(left, dict) and isinstance(right, dict):
        return set(left) == set(right) and all(_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _equal(a, b) for a, b in zip(left, right)
        )
    return canon(left) == canon(right)


def _canonical(value, aliases=None):
    result = canon(value)
    if isinstance(result, (int, float)) and not isinstance(result, bool):
        result = (
            str(int(result))
            if isinstance(result, int) or result.is_integer()
            else str(result)
        )
    if isinstance(result, str):
        for name, terms in (aliases or {}).items():
            if any(result == canon(t) for t in [name] + terms):
                return canon(name)
    return result


def _term_map(values, aliases):
    """Every accepted spelling (value or alias term) -> its canonical value."""
    terms = {}
    for v in values:
        if isinstance(v, (str, int)) and not isinstance(v, bool):
            terms[str(v)] = _canonical(v, aliases)
    for name, alternatives in (aliases or {}).items():
        for term in [name] + list(alternatives):
            terms[str(term)] = _canonical(name, aliases)
    return terms


def _selector(selector):
    if isinstance(selector, str) and selector.strip():
        return selector
    if (
        not isinstance(selector, dict)
        or not selector
        or set(selector)
        - set(SELECTOR_KEYS)
        - {"position", "free", "source_color", "target_color"}
    ):
        raise CandidateInvalid("invalid_object_selector")
    for k, v in selector.items():
        if k == "all":
            _selector(v)
        elif k in ("head_index",):
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise CandidateInvalid("invalid_head_index")
        elif not isinstance(v, (str, int, bool)) or isinstance(v, float):
            raise CandidateInvalid("invalid_selector_value")
    return selector


def _matches_selector(pred, expected, aliases=()):
    if isinstance(pred, str):
        names = list(aliases) + [expected.get("name", ""), expected.get("kind", "")]
        return canon(pred) in [canon(a) for a in names] or (
            _lenient_choice(pred, [n for n in names if n]) is not None
        )
    if not isinstance(pred, dict) or "all" in pred or "var" in pred:
        return False
    if "part" in pred and "part" not in expected and isinstance(pred.get("kind"), str):
        # {"kind": "robot", "part": "arm"} names a robot_arm.
        merged = {k: v for k, v in pred.items() if k != "part"}
        merged["kind"] = f"{pred['kind']} {pred['part']}"
        return _matches_selector(merged, expected, aliases)
    return bool(pred) and all(
        k in expected
        and (
            canon(v) == canon(expected[k])
            or (k == "kind" and _same_kind(v, expected[k]))
        )
        for k, v in pred.items()
    )


_GENERIC_KIND_WORDS = {"block", "object", "item", "piece", "thing"}
_GENERIC_VALUE_WORDS = {"value"}
# An "all ..." selector on an inherently collective action stays one step.
_COLLECTIVE_ACTIONS = {"sort"}


def _same_value(a, b):
    """"digit" and "digit_value" are the same parameter value."""
    if _equal(a, b):
        return True
    if not isinstance(a, str) or not isinstance(b, str):
        return False
    left = [w for w in _words(a) if w not in _GENERIC_VALUE_WORDS]
    right = [w for w in _words(b) if w not in _GENERIC_VALUE_WORDS]
    return bool(left) and left == right


def _same_kind(a, b):
    """"digit" and "digit_block" name the same kind; generic words are ignored."""
    if not isinstance(a, str) or not isinstance(b, str):
        return False
    left = [w for w in _words(a) if w not in _GENERIC_KIND_WORDS]
    right = [w for w in _words(b) if w not in _GENERIC_KIND_WORDS]
    return bool(left) and left == right


def _runtime_matches_selector(pred, expected, aliases=()):
    """Only explicitly declared current semantic names bridge generic roles."""
    if isinstance(pred, dict) and isinstance(pred.get("kind"), str):
        known_names = list(aliases) + (
            [expected["category"]] if "category" in expected else []
        )
        if canon(pred["kind"]) in [canon(name) for name in known_names]:
            expected = dict(expected, kind=pred["kind"])
    return _matches_selector(pred, expected, aliases)


def _points(item, answer, kernel):
    reference = item["reference"]
    entries = answer.get("objects")
    if not isinstance(entries, list):
        raise CandidateInvalid("objects_must_be_list")
    inventory = reference.get("objects", []) + reference.get("exempt_objects", [])
    selectors = {
        row["id"]: row["selector"]
        for row in item["structured_reference"]["point_inventory"]
    }
    rows = []
    invalid = 0
    malformed = 0
    reserved = set()
    for entry in entries:
        if not isinstance(entry, dict) or "object" not in entry:
            invalid += 1
            malformed += 1
            continue
        try:
            selector = _selector(entry["object"])
            ids = []
            for obj in inventory:
                # Aliases are evaluator-only public descriptions, not private ids.
                attrs = selectors[obj["id"]]
                explicit_selector = isinstance(obj.get("selector"), dict)
                if isinstance(selector, str):
                    ok = (
                        _matches_selector(selector, attrs, obj.get("aliases", []))
                        if explicit_selector
                        else canon(selector)
                        in [canon(a) for a in obj.get("aliases", [])]
                    )
                    if not ok and explicit_selector:
                        # "open box" names the box; "digit 7" names digit 7.
                        names = [str(v) for v in attrs.values()] + list(
                            obj.get("aliases", [])
                        )
                        ok = _lenient_choice(selector, names) is not None
                else:
                    names = obj.get("aliases", [])
                    ok = _matches_selector(selector, attrs, names) if attrs else False
                    # Runtime references provide an explicit public selector.
                    # Old digit/index aliases must not override an already
                    # valid current selector or coerce bools into numeric IDs.
                    if explicit_selector:
                        ok = bool(selector) and all(
                            key in attrs and _equal(value, attrs[key])
                            for key, value in selector.items()
                        )
                    if "digit" in selector and not explicit_selector:
                        ok = (
                            any(str(selector["digit"]) == str(a) for a in names)
                            and set(selector) <= {"kind", "digit"}
                            and (
                                "kind" not in selector
                                or canon(selector["kind"]) == canon(attrs["kind"])
                            )
                        )
                    if "head_index" in selector and not explicit_selector:
                        ok = (
                            any(str(selector["head_index"]) == str(a) for a in names)
                            and set(selector) <= {"kind", "head_index"}
                            and (
                                "kind" not in selector
                                or canon(selector["kind"]) == canon(attrs["kind"])
                            )
                        )
                    if "name" in selector and not explicit_selector:
                        ok = (
                            canon(selector["name"]) in [canon(a) for a in names]
                            and set(selector) <= {"name", "kind"}
                            and (
                                "kind" not in selector
                                or canon(selector["kind"]) == canon(attrs["kind"])
                            )
                        )
                    if "color" in selector and not explicit_selector:
                        ok = any(
                            canon(a)
                            == canon(
                                str(selector["color"])
                                + " "
                                + str(selector.get("kind", ""))
                            )
                            for a in names
                        )
                if ok:
                    ids.append(obj["id"])
            identity = ids[0] if len(ids) == 1 else None
            duplicate = identity in reserved if identity is not None else False
            if identity is not None:
                reserved.add(identity)
            try:
                xyz = entry.get("center_m")
                if (
                    set(entry) != {"object", "center_m"}
                    or not isinstance(xyz, list)
                    or len(xyz) != 3
                    or any(
                        isinstance(v, bool)
                        or not isinstance(v, (int, float))
                        or not math.isfinite(v)
                        for v in xyz
                    )
                ):
                    raise CandidateInvalid("invalid_xyz")
            except CandidateInvalid:
                malformed += 1
                # A malformed coordinate for a known existing slot is a miss,
                # not a second extra assertion. Later copies cannot repair it.
                if identity is None or duplicate:
                    invalid += 1
                continue
            rows.append(
                {
                    "object_id": (
                        identity
                        if identity is not None and not duplicate
                        else f"unbound:{len(rows)}"
                    ),
                    "center_m": xyz,
                }
            )
        except CandidateInvalid:
            invalid += 1
            malformed += 1
    # Points whose name binds no single object are paired with the remaining
    # required objects by position (one-to-one, least total distance). The
    # question asks for positions, not names; unpaired points stay extras.
    # Objects already claimed by name (even with a malformed coordinate) are not
    # offered again, so a later copy cannot repair a claimed slot.
    free_refs = [obj for obj in reference["objects"] if obj["id"] not in reserved]
    free_rows = [i for i, row in enumerate(rows) if row["object_id"].startswith("unbound:")]
    pairs = _assign_by_distance([rows[i]["center_m"] for i in free_rows], free_refs)
    for index, object_id in pairs:
        rows[free_rows[index]]["object_id"] = object_id
    by_position = len(pairs)
    rows.extend(
        {"object_id": f"invalid:{i}", "center_m": [0, 0, 0]} for i in range(invalid)
    )
    result = kernel.score_points(
        reference["objects"],
        rows,
        exempt_objects=reference.get("exempt_objects", []),
        frame=answer.get("frame", "environment_origin"),
    )
    result["format_errors"] = malformed
    result["bound_by_position"] = by_position
    return result


def _assign_by_distance(points, objects):
    """One-to-one (point index, object id) pairs with the least total distance."""
    if not points or not objects:
        return []
    import itertools

    def dist(i, obj):
        return math.dist(points[i], obj["center_m"])

    if min(len(points), len(objects)) <= 7 and max(len(points), len(objects)) <= 9:
        best, best_cost = [], None
        if len(points) <= len(objects):
            for chosen in itertools.permutations(range(len(objects)), len(points)):
                cost = sum(dist(i, objects[j]) for i, j in enumerate(chosen))
                if best_cost is None or cost < best_cost - 1e-12:
                    best, best_cost = list(enumerate(chosen)), cost
            return [(i, objects[j]["id"]) for i, j in best]
        for chosen in itertools.permutations(range(len(points)), len(objects)):
            cost = sum(dist(i, objects[j]) for j, i in enumerate(chosen))
            if best_cost is None or cost < best_cost - 1e-12:
                best, best_cost = [(i, j) for j, i in enumerate(chosen)], cost
        return [(i, objects[j]["id"]) for i, j in best]
    edges = sorted(
        (dist(i, obj), i, j) for i in range(len(points)) for j, obj in enumerate(objects)
    )
    used_points, used_objects, pairs = set(), set(), []
    for _, i, j in edges:
        if i not in used_points and j not in used_objects:
            used_points.add(i)
            used_objects.add(j)
            pairs.append((i, objects[j]["id"]))
    return pairs


def _units(item, answer, kernel, *, semantic_policy="semantic-v1"):
    expected = item["structured_reference"]["facts"]
    facts = answer.get("facts")
    if not isinstance(facts, list):
        raise CandidateInvalid("facts_must_be_list")
    # v2: a fact naming exactly one required unit (subject spelling, collective
    # subject, left-to-right list, other slot with the same value) is written
    # in that unit's form first; the matchers below are unchanged.
    rewrites = []
    if semantic_policy != "exact-v2":
        facts, rewrites = eq.resolve_facts(item.get("task_name"), expected, facts)
    if item["dimension"] == "B" and semantic_policy == "semantic-v1":
        from .semantic_facts import match_facts

        matched = match_facts(item, facts)
        result = kernel.score_units(
            matched["correct"], matched["required"], matched["bad_extra"]
        )
        result["format_errors"] = matched["format_errors"]
        result["semantic_matching"] = matched["semantic_matching"]
        result["fact_rewrites"] = rewrites
        return result
    seen = set()
    correct = bad = malformed = 0
    for fact in facts:
        if not isinstance(fact, dict) or set(fact) != {"slot", "subject", "value"}:
            bad += 1
            malformed += 1
            continue
        slot, subject = fact["slot"], canon(fact["subject"])
        matched = [
            i
            for i, u in enumerate(expected)
            if u["slot"] == slot and canon(u["subject"]) == subject
        ]
        if len(matched) != 1 or matched[0] in seen:
            bad += 1
            continue
        i = matched[0]
        seen.add(i)
        correct += int(_equal(fact["value"], expected[i]["value"]))
    result = kernel.score_units(correct, len(expected), bad)
    result["format_errors"] = malformed
    result["fact_rewrites"] = rewrites
    return result


def _substitute(value, bound):
    if isinstance(value, dict):
        if value == {"var": "item"}:
            return copy.deepcopy(bound)
        if (
            value.get("var") == "item"
            and isinstance(bound, dict)
            and not (set(value) - set(SELECTOR_KEYS))
        ):
            attributes = {k: v for k, v in value.items() if k != "var"}
            if all(
                k not in bound or _equal(v, bound[k]) for k, v in attributes.items()
            ):
                return copy.deepcopy(bound | attributes)
        return {k: _substitute(v, bound) for k, v in value.items()}
    if isinstance(value, list):
        return [_substitute(v, bound) for v in value]
    return value


def _unmatched_step(ident, row):
    """A well-formed "all ..." step that names no object: an unmatched step
    (it lowers precision), not a format error."""
    return {
        "id": ident + ":empty",
        "action": row.get("action"),
        "goal": row.get("goal"),
        "object": {"kind": "no_matching_object"},
        "parameters": {},
    }


def _expand_plan(answer, inventory, domain=None, *, version=VERSION, task=None):
    """Only candidate-declared macros expand. Reference action nodes are absent."""
    from .structured_protocol import RUNTIME_VERSION, ACTIONS_V2, GOALS_V2

    actions = ACTIONS_V2 if version == RUNTIME_VERSION else ACTIONS
    goals = GOALS_V2 if version == RUNTIME_VERSION else GOALS
    matches_selector = (
        _runtime_matches_selector if version == RUNTIME_VERSION else _matches_selector
    )

    def selects(selector, entry):
        return (
            matches_selector(selector, entry["selector"], entry["aliases"])
            and (not isinstance(selector, str) or eq.consistent(selector, entry["selector"]))
        ) or eq.selector_matches(selector, entry["selector"], entry["aliases"], task)

    def selection(selector):
        if (
            isinstance(selector, dict)
            and set(selector) <= {"kind", "group"}
            and selector.get("kind", "object") in {"object", "task_object"}
            and eq.group_role(selector.get("group")) == "execution_group"
        ):
            return [
                i
                for i in inventory
                if eq.group_role(i["selector"].get("group")) == "execution_group"
            ]
        chosen = [i for i in inventory if selects(selector, i)]
        # "all movable objects" / "remembered objects in order" select the
        # whole plan inventory.
        if not chosen and eq.generic_only(selector):
            chosen = list(inventory)
        return chosen

    steps = answer.get("steps")
    if not isinstance(steps, list) or len(steps) > 256:
        raise CandidateInvalid("invalid_steps")
    out = []
    edges = []
    first_last = {}
    ids = set()
    invalid = 0

    def expand(
        rows,
        prefix="",
        bound=None,
        sequential=True,
        bound_identity=None,
        counterpart=None,
    ):
        nonlocal invalid
        if len(out) > 4096 or prefix.count(":") > 32:
            raise CandidateInvalid("macro_expansion_limit")
        sequence = []
        selected_counterpart = None
        for index, raw in enumerate(rows):
            if len(out) > 4096:
                raise CandidateInvalid("macro_expansion_limit")
            if not isinstance(raw, dict):
                out.append({"id": f"{prefix}bad:{index}", "invalid": True})
                invalid += 1
                sequence.append([out[-1]["id"]])
                continue
            row = _substitute(raw, bound) if bound is not None else copy.deepcopy(raw)
            counterpart_instance_id = None
            if counterpart is not None:
                if eq.counterpart_binding_declared(raw):
                    selected_counterpart = counterpart
                    row["object"] = copy.deepcopy(counterpart["selector"])
                    counterpart_instance_id = counterpart["id"]
                elif selected_counterpart is not None and eq.counterpart_pointer(
                    row.get("object")
                ):
                    row["object"] = copy.deepcopy(selected_counterpart["selector"])
                    counterpart_instance_id = selected_counterpart["id"]
            source = row.get("id", f"invalid:{index}")
            ident = prefix + str(source)
            if not isinstance(source, str) or not source or ident in ids:
                raise CandidateInvalid("invalid_or_duplicate_step_id")
            ids.add(ident)
            action = row.get("action")
            if action in ("for_each", "repeat"):
                params = row.get("parameters", {})
                body = params.get("body") if isinstance(params, dict) else None
                if not isinstance(body, list) or not body or len(body) > 64:
                    raise CandidateInvalid("invalid_macro_body")
                if action == "for_each":
                    selector = row.get("object")
                    if not isinstance(selector, dict) or set(selector) != {"all"}:
                        raise CandidateInvalid("for_each_requires_all_selector")
                    _selector(selector["all"])
                    selected = selection(selector["all"])
                    bounds = [(i["selector"], i["id"], None) for i in selected]
                    if (
                        not bounds
                        and task == "imitate_sorting_sequence"
                        and isinstance(selector["all"], dict)
                        and set(selector["all"]) == {"group"}
                        and eq.group_role(selector["all"]["group"])
                        == "demonstration_group"
                        and any(eq.counterpart_binding_declared(step) for step in body)
                    ):
                        foreground = selection({"group": "foreground"})
                        categories = [i["selector"].get("category") for i in foreground]
                        if all(isinstance(c, str) for c in categories) and len(
                            set(categories)
                        ) == len(categories):
                            bounds = [
                                (
                                    {
                                        k: v
                                        for k, v in dict(
                                            i["selector"], group="demonstration"
                                        ).items()
                                        if k != "head_index"
                                    },
                                    None,
                                    i,
                                )
                                for i in foreground
                            ]
                    if not bounds:
                        out.append(_unmatched_step(ident, row))
                        sequence.append([out[-1]["id"]])
                        # A dependency on this well-formed step must still
                        # resolve (v1 raised dependency_unknown_step here).
                        first_last[ident] = [out[-1]["id"]]
                        continue
                else:
                    count = params.get("count")
                    if params.get("until") == "board_full" and count is None:
                        count = (domain or {}).get("remaining_game_rounds")
                    if (
                        isinstance(count, bool)
                        or not isinstance(count, int)
                        or not 1 <= count <= 64
                    ):
                        raise CandidateInvalid("invalid_repeat_count")
                    bounds = [(bound, bound_identity, counterpart)] * count
                expanded = []
                for j, (b, bid, cp) in enumerate(bounds):
                    iteration = expand(
                        body,
                        ident + f":{j}:",
                        b,
                        sequential=True,
                        bound_identity=bid,
                        counterpart=cp,
                    )
                    if expanded and (action == "repeat" or sequential):
                        edges.append([expanded[-1], iteration[0]])
                    expanded.extend(iteration)
                sequence.append(expanded)
                first_last[ident] = expanded
                continue
            allowed = {"id", "action", "object", "goal", "parameters", "condition"}
            if (
                set(row) - allowed
                or action not in actions
                or row.get("goal") not in goals
            ):
                out.append({"id": ident, "invalid": True})
                sequence.append([ident])
                first_last[ident] = [ident]
                continue
            try:
                _selector(row.get("object"))
            except CandidateInvalid:
                out.append({"id": ident, "invalid": True})
                sequence.append([ident])
                first_last[ident] = [ident]
                continue
            if not isinstance(row.get("parameters", {}), dict):
                out.append({"id": ident, "invalid": True})
                sequence.append([ident])
                first_last[ident] = [ident]
                continue
            condition = row.get("condition")
            if condition is not None and (
                not isinstance(condition, dict)
                or set(condition) - {"predicate", "object"}
                or condition.get("predicate") not in CONDITIONS
            ):
                out.append({"id": ident, "invalid": True})
                sequence.append([ident])
                first_last[ident] = [ident]
                continue
            selector = row["object"]
            if (
                isinstance(selector, dict)
                and set(selector) == {"all"}
                and action in _COLLECTIVE_ACTIONS
            ):
                row["id"] = ident
                row["object"] = selector["all"]
                out.append(row)
                expanded = [ident]
                sequence.append(expanded)
                first_last[ident] = expanded
                continue
            if isinstance(selector, dict) and "all" in selector:
                if set(selector) != {"all"}:
                    raise CandidateInvalid("invalid_all_selector")
                source = selector["all"]
                params = row.get("parameters", {})
                target = params.get("target")
                if (
                    task == "imitate_sorting_sequence"
                    and action == "match"
                    and row["goal"] == "matching_foreground_counterpart"
                    and isinstance(source, dict)
                    and set(source) == {"group"}
                    and eq.group_role(source["group"]) == "demonstration_group"
                    and isinstance(target, dict)
                    and set(target) == {"group"}
                    and eq.group_role(target["group"]) == "execution_group"
                ):
                    # Matching names the explicitly declared foreground
                    # counterpart; moving a demonstration group is untouched.
                    source = target
                selected = selection(source)
                expanded = []
                for j, b in enumerate(selected):
                    clone = copy.deepcopy(row)
                    clone["id"] = ident + f":{j}"
                    clone["object"] = b["selector"]
                    clone["bound_instance_id"] = b["id"]
                    out.append(clone)
                    expanded.append(clone["id"])
                if not expanded:
                    # v2: "reset all robot arms" names a class the plan
                    # inventory does not list; keep one class-level step.
                    clone = copy.deepcopy(row)
                    clone["id"] = ident
                    clone["object"] = copy.deepcopy(selector["all"])
                    out.append(clone)
                    expanded = [ident]
            else:
                row["id"] = ident
                if counterpart_instance_id is not None:
                    row["resolved_instance_id"] = counterpart_instance_id
                if (
                    isinstance(raw.get("object"), dict)
                    and raw["object"].get("var") == "item"
                    and "var" not in row["object"]
                    and bound_identity is not None
                ):
                    row["bound_instance_id"] = bound_identity
                elif bound is None and inventory:
                    # v2: a description naming exactly one inventory object
                    # ("yellow_car", {"digit": "8"}) is bound to it.
                    hits = [i for i in inventory if selects(row.get("object"), i)]
                    if len(hits) == 1:
                        row["resolved_instance_id"] = hits[0]["id"]
                out.append(row)
                expanded = [ident]
            if condition and condition["predicate"] == "reachable":
                guard = {
                    "id": ident + ":guard",
                    "action": "condition",
                    "object": copy.deepcopy(condition.get("object", row["object"])),
                    "goal": "reachable_candidate",
                    "parameters": {},
                }
                out.append(guard)
                edges.extend([guard["id"], e] for e in expanded)
                expanded = [guard["id"]] + expanded
            sequence.append(expanded)
            first_last[ident] = expanded
        if sequential:
            for before, after in zip(sequence, sequence[1:]):
                edges.extend([a, b] for a in before for b in after)
        return [x for seq in sequence for x in seq]

    expand(steps, sequential=answer.get("order", "sequential") == "sequential")
    if len(out) > 4096:
        raise CandidateInvalid("expanded_plan_too_large")
    if answer.get("order", "sequential") not in ("sequential", "parallel"):
        raise CandidateInvalid("invalid_order_mode")
    deps = answer.get("dependencies", [])
    if not isinstance(deps, list):
        raise CandidateInvalid("dependencies_must_be_list")
    for pair in deps:
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or any(not isinstance(p, str) or p not in first_last for p in pair)
        ):
            raise CandidateInvalid("dependency_unknown_step")
        edges.extend([a, b] for a in first_last[pair[0]] for b in first_last[pair[1]])
    return out, list({tuple(e) for e in edges})


_DIRECTIONS = {"left", "right", "up", "down", "front", "back", "forward", "backward"}


def _param_match(pred, expected, mandatory=(), goal=None):
    """Omitted incidental selectors do not become invented values. Explicit wrong
    fields invalidate content, matching the frozen grounding policy. Extra
    fields the reference does not use are ignored unless they name a direction
    that contradicts the goal; a string target names that kind of object."""
    if isinstance(pred.get("target"), str):
        words = [w for w in _words(pred["target"]) if w not in _FILLERS]
        pred = dict(pred, target={"kind": " ".join(words)})
    target = expected.get("target")
    if (
        "target" not in pred
        and isinstance(target, dict)
        and set(target) == {"kind"}
        and goal
        and set(_words(target["kind"])) <= set(_words(goal))
    ):
        # "inside_box" already names the box; "pads_in_..." names the pads.
        mandatory = [key for key in mandatory if key != "target"]
    if any(
        key not in pred
        and not (
            key == "target"
            and pred.get("target_rule") == "instruction_mapping"
            and isinstance(expected.get("target"), dict)
            and any(field in expected["target"] for field in ("color", "position"))
        )
        for key in mandatory
    ):
        return False
    if (
        "target" in expected
        and any(k in expected["target"] for k in ("color", "position"))
        and "target" not in pred
        and pred.get("target_rule") != "instruction_mapping"
    ):
        return False
    for key, value in pred.items():
        if (
            key == "target_rule"
            and value == "instruction_mapping"
            and "target" in expected
        ):
            continue
        if key in expected:
            if (
                key == "target"
                and isinstance(value, dict)
                and isinstance(expected[key], dict)
            ):
                if key in mandatory and not _equal(value, expected[key]):
                    return False
                if any(
                    k not in expected[key] or not _equal(v, expected[key][k])
                    for k, v in value.items()
                ):
                    return False
            elif not _same_value(value, expected[key]):
                return False
        elif isinstance(value, str) and goal:
            stated = set(_words(value)) & _DIRECTIONS
            implied = set(_words(goal)) & _DIRECTIONS
            if stated and implied and not stated <= implied:
                return False
    return True


def _param_match_v2(pred, expected, mandatory=(), goal=None, task=None):
    """v1 parameter rules after v2 spelling normalization: parameter key
    synonyms (destination -> target, held_part -> part, orientation ->
    direction; a value given under several spellings counts when one of them
    states the reference value), targets named by description, value
    synonyms, and parameters a goal already implies. Contradictions still
    fail."""
    if not isinstance(pred, dict):
        return False
    merged = eq.normalize_parameters(pred, task)
    target = expected.get("target")

    def candidates(key):
        values = [v for _, v in eq.parameter_alternatives(pred, key)]
        if key in merged and merged[key] not in values:
            values.insert(0, merged[key])
        return values

    for key in mandatory:
        if candidates(key):
            continue
        if (
            key == "target"
            and isinstance(target, dict)
            and set(target) == {"kind"}
            and goal
            and set(_words(target["kind"])) <= set(_words(goal))
        ):
            continue
        if (
            key == "target"
            and pred.get("target_rule") == "instruction_mapping"
            and isinstance(target, dict)
        ):
            continue
        if eq.implied_parameter(goal, key, expected.get(key)):
            continue
        return False
    if (
        isinstance(target, dict)
        and any(k in target for k in ("color", "position"))
        and not candidates("target")
        and pred.get("target_rule") != "instruction_mapping"
    ):
        return False

    def value_ok(key, value):
        want = expected[key]
        if key == "target" and isinstance(want, dict):
            if key in mandatory:
                # A mandatory target keeps every binding field (v1 rule); v2
                # only accepts other spellings of the same complete target.
                return _equal(value, want) or eq.selector_matches(
                    value, want, (), task, identify=True
                )
            if (
                isinstance(value, dict)
                and value
                and all(k in want and _equal(v, want[k]) for k, v in value.items())
            ):
                return True
            return eq.selector_matches(value, want, (), task)
        return _same_value(value, want) or eq.value_matches(value, want, task)

    for key in expected:
        values = candidates(key)
        if values and not any(value_ok(key, v) for v in values):
            return False
    for key, value in pred.items():
        if key == "target_rule" and value == "instruction_mapping" and "target" in expected:
            continue
        if eq.parameter_spelling(key) in expected or key in expected:
            continue
        if key.endswith("_color") or key.endswith("_position"):
            continue
        if isinstance(value, str) and goal:
            stated = set(_words(value)) & _DIRECTIONS
            implied = set(_words(goal)) & _DIRECTIONS
            if stated and implied and not stated <= implied:
                return False
    return True


def _plans(item, answer, kernel):
    reference = item["structured_reference"]
    matches_selector = (
        _runtime_matches_selector
        if reference["version"] != VERSION
        else _matches_selector
    )
    task = item.get("task_name")
    predicted, before = _expand_plan(
        answer,
        reference["inventory"],
        reference.get("domain", {}),
        version=reference["version"],
        task=task,
    )
    id24_policy = item.get("id24_plan_policy")
    if id24_policy is not None:
        from .id24.plan_equivalence import active_policy, invalid_parameter_types, normalize_for_reference
        active_policy(item)
        schema = load("hybrid_rollout.robodojo.vqa_formal.schema")
        try:
            schema.validate_edges([list(e) for e in before], {n["id"] for n in predicted},
                                  "ID24 candidate dependencies", acyclic=True)
        except ValueError as exc:
            raise CandidateInvalid("cyclic_or_invalid_dependencies") from exc
        for node in predicted:
            if not node.get("invalid") and invalid_parameter_types(task, node.get("parameters", {})):
                node["invalid"] = True

    def parameters_match(predicted_node, reference_node, relaxed):
        params = predicted_node.get("parameters", {})
        if id24_policy is not None:
            from .id24.plan_equivalence import contradictory_actor
            if contradictory_actor(task, predicted_node):
                return False
            params = normalize_for_reference(task, params, reference_node)
            if params is None:
                return False
        mandatory = reference_node.get("mandatory_parameters", ())
        return _param_match(params, reference_node["parameters"], mandatory, goal=reference_node["goal"]) or (
            relaxed and _param_match_v2(params, reference_node["parameters"], mandatory,
                                       goal=reference_node["goal"], task=task))
    results = []
    for variant in reference["variants"]:
        refs = variant["nodes"]

        def aliases_of(r):
            return next(
                (
                    i["aliases"]
                    for i in reference["inventory"]
                    if i["id"] == r.get("instance_id")
                ),
                [],
            )

        def object_matches(obj, r, relaxed):
            if matches_selector(obj, r["object"], aliases_of(r)) and (
                not isinstance(obj, str) or eq.consistent(obj, r["object"])
            ):
                # v2: a phrase naming the kind must not contradict its color.
                return True
            if not relaxed:
                return False
            if r.get("instance_id") is None and eq.class_selector_matches(
                obj, r["object"], task
            ):
                return True
            others = [
                q["object"]
                for q in refs
                if q["object"].get("kind") != r["object"].get("kind")
            ]
            return eq.selector_matches(obj, r["object"], aliases_of(r), task, others)

        def optional(p):
            if p.get("action") == "observe" and p.get("goal") == "scene_observation":
                # v2: looking at the scene is never an extra operation,
                # whatever the object is called ("tabletop", "workspace").
                return True
            if (
                p.get("action") in ("grasp", "pick")
                and p.get("goal") == "secure_grasp"
                # Choosing the hand or the grasp point does not change the plan.
                and eq.grasp_detail(p.get("parameters"))
            ):
                return any(object_matches(p.get("object"), r, True) for r in refs)
            return False

        def restatement(p):
            # "complete X <goal>" after a step on X with the same goal adds no
            # new operation.
            return p.get("action") == "complete" and any(
                q is not p
                and q.get("action") not in ("complete", None)
                and q.get("goal") == p.get("goal")
                and (
                    _equal(q.get("object"), p.get("object"))
                    or eq.assembled_goal_subject(p.get("object"), p.get("goal"))
                )
                for q in predicted
            )

        active = [p for p in predicted if not optional(p) and not restatement(p)]
        closure = load("hybrid_rollout.robodojo.vqa_formal.schema").transitive_closure(
            {p["id"] for p in predicted}, before
        )
        matches = []
        relaxed_matches = []
        used = set()
        seen_bread = set()
        seen_instance_operations = set()

        def try_match(p, r, relaxed, any_goal=False):
            if r["id"] in used:
                return False
            if any_goal:
                pass
            elif relaxed:
                matched_candidate_pick = (
                    p["action"] in {"pick", "grasp"}
                    and p["goal"] == "secure_grasp"
                    and r["goal"] == "matching_candidate"
                    and any(
                        eq.reference_match_declared(q)
                        and eq.same_candidate(p["object"], q.get("object"))
                        and (q["id"], p["id"]) in closure
                        for q in predicted
                    )
                )
                if not (
                    matched_candidate_pick
                    or eq.goals_equivalent(p["goal"], r["goal"], p)
                ) or not (eq.actions_equivalent(p["action"], r["action"], r["goal"])):
                    return False
            elif p["action"] != r["action"] or p["goal"] != r["goal"]:
                return False
            operation = (
                p["action"],
                p["goal"],
                fingerprint(p["object"]),
                fingerprint(p.get("parameters", {})),
            )
            bound = p.get("bound_instance_id") or p.get("resolved_instance_id")
            if (
                r.get("instance_id")
                and not bound
                and operation in seen_instance_operations
            ):
                return False
            condition = p.get("condition")
            if condition:
                predicate = condition["predicate"]
                if predicate in (
                    "board_full",
                    "board_not_full",
                    "opponent_moved",
                ) and r["goal"] not in (
                    "board_full",
                    "empty_cell",
                    "opponent_turn",
                ):
                    return False
                if predicate == "handover_needed" and (
                    p["action"] != "handover" or item["task_name"] == "insert_key"
                ):
                    return False
            if r["goal"] == "toaster_slot":
                if not isinstance(p["object"], dict) or canon(
                    p["object"].get("kind")
                ) != canon("bread_slice"):
                    return False
                if reference["version"] != VERSION:
                    entity = next(
                        (
                            i
                            for i in reference["inventory"]
                            if i["id"] == r.get("instance_id")
                        ),
                        None,
                    )
                    if entity is None or not matches_selector(
                        p["object"], entity["selector"], entity["aliases"]
                    ):
                        return False
                identity = (
                    (p.get("bound_instance_id") or fingerprint(p["object"]))
                    if reference["version"] != VERSION
                    else fingerprint(p["object"])
                )
                if identity in seen_bread:
                    return False
            elif (
                not object_matches(p["object"], r, relaxed)
                and not (
                    relaxed
                    and eq.instrument_target(p) is not None
                    and object_matches(eq.instrument_target(p), r, True)
                )
                and not (
                    relaxed
                    and r["goal"] == "candidate_arrival"
                    and p["goal"] == "candidate_arrival"
                    and p["action"] in {"wait", "observe"}
                    and isinstance(p["object"], dict)
                    and eq.group_role(p["object"].get("group")) == "conveyor"
                    and eq.selector_matches(
                        p["object"], {"kind": "arriving_candidate"}, task=task
                    )
                )
            ):
                return False
            if relaxed and p["action"] == "wait" and r["goal"] == "reachable_candidate":
                if not any(
                    q.get("action") in {"pick", "grasp"}
                    and eq.same_candidate(p["object"], q.get("object"))
                    and (p["id"], q["id"]) in closure
                    for q in predicted
                ):
                    return False
            if (
                r["goal"] == "matching_candidate"
                and p["goal"] == "secure_grasp"
                and any(q["goal"] == "reference_image_match" for q in refs)
            ):
                params = p.get("parameters", {})
                if "count" in params and (
                    type(params["count"]) is not int or params["count"] != 1
                ):
                    return False
                if not any(
                    eq.reference_match_declared(q)
                    and eq.same_candidate(p["object"], q.get("object"))
                    and (q["id"], p["id"]) in closure
                    for q in predicted
                ):
                    return False
            if (
                r["goal"] == "inside_basket"
                and r["object"].get("kind") == "selected_candidate"
                and any(q["action"] in {"pick", "grasp"} for q in refs)
                and not any(
                    q.get("action") in {"pick", "grasp"}
                    and q.get("goal") in {"secure_grasp", "matching_candidate"}
                    and (q["id"], p["id"]) in closure
                    and (
                        eq.same_candidate(p["object"], q.get("object"))
                        or p["object"] == {"kind": "selected_candidate"}
                    )
                    for q in predicted
                )
            ):
                return False
            if (
                p.get("bound_instance_id")
                and r.get("instance_id") is not None
                and r["instance_id"] != p["bound_instance_id"]
            ):
                return False
            resolved = p.get("resolved_instance_id")
            if resolved and r.get("instance_id") and r["instance_id"] != resolved:
                return False
            if not parameters_match(p, r, relaxed):
                return False
            if r["goal"] == "toaster_slot":
                seen_bread.add(fingerprint(p["object"]))
            if r.get("instance_id") and not bound:
                seen_instance_operations.add(operation)
            matches.append([r["id"], p["id"]])
            if relaxed:
                relaxed_matches.append([r["id"], p["id"]])
            used.add(r["id"])
            return True

        # Canonical reference order and candidate chronological order give stable
        # one-to-one assignments for indistinguishable equivalent units. The v1
        # pass runs first; the v2 pass only pairs what is still unmatched.
        for relaxed in (False, True):
            done = {pid for _, pid in matches}
            for p in active:
                if p.get("invalid") or p["id"] in done:
                    continue
                for r in refs:
                    if try_match(p, r, relaxed):
                        break
        # v2: a preparatory grasp of an object is the reference "pick" step of
        # that object when the plan has no other step for it ("pick the
        # matching candidate", "pick the key").
        for p in predicted:
            if p in active or not optional(p) or p.get("action") not in ("pick", "grasp"):
                continue
            for r in refs:
                if r["action"] in ("pick", "grasp") and try_match(p, r, True, any_goal=True):
                    active.append(p)
                    break
        # v2: an unmatched motion toward a matched operation on the same
        # object ("lift"/"orient"/"align X" before "hang X") is part of that
        # operation; repeated steps on members of a class-level
        # reference node ("place stable_supports" per block) are that node.
        by_id = {p["id"]: p for p in active}
        ref_by_id = {r["id"]: r for r in refs}
        paired = {pid for _, pid in matches}
        absorbed = []
        for p in active:
            if p["id"] in paired or p.get("invalid"):
                continue
            for rid, qid in matches:
                q, r = by_id[qid], ref_by_id[rid]
                p_id = p.get("bound_instance_id") or p.get("resolved_instance_id")
                q_id = q.get("bound_instance_id") or q.get("resolved_instance_id")
                same_object = (
                    (p_id and p_id == q_id)
                    or _equal(p.get("object"), q.get("object"))
                    or (r.get("instance_id") and object_matches(p.get("object"), r, True))
                )
                motions = eq.TABLES["preparatory_motions"]["actions"]
                if (
                    p["action"] == "select"
                    and r["goal"] == "hang_by_handle"
                    and p["goal"] in {"hang_by_handle", "compatible_peg"}
                    and isinstance(p.get("object"), dict)
                    and p["object"].get("free") is True
                    and eq.selector_matches(
                        p["object"], {"kind": "rack_hook"}, task=task
                    )
                    and set(p.get("parameters", {})) == {"count"}
                    and type(p["parameters"]["count"]) is int
                    and p["parameters"]["count"] == 1
                    and (p["id"], qid) in {tuple(e) for e in closure}
                ):
                    absorbed.append(p["id"])
                    break
                if p["action"] in motions and q["action"] not in motions and same_object:
                    absorbed.append(p["id"])
                    break
                if (
                    id24_policy is None
                    and r.get("instance_id") is None
                    and eq.goals_equivalent(p["goal"], r["goal"])
                    and object_matches(p["object"], r, True)
                ):
                    # The class-level node covers every step toward its goal
                    # on its class ("establish_base"/"place" stable_supports).
                    absorbed.append(p["id"])
                    break
        active = [p for p in active if p["id"] not in absorbed]
        active_ids = {p["id"] for p in active}
        # v2: an unmatched reference "align X" before a matched placement of
        # the same instance X is covered by that placement (seating a piece on
        # its peg includes aligning it); the reference step is not required.
        schema = load("hybrid_rollout.robodojo.vqa_formal.schema")
        ref_closure = schema.transitive_closure(
            {r["id"] for r in refs}, variant["edges"]
        )
        entailed = eq.TABLES["entailed_reference_steps"]
        matched_refs = {rid for rid, _ in matches}
        covered = [
            r["id"]
            for r in refs
            if r["id"] not in matched_refs
            and r.get("instance_id")
            and r["action"] in entailed
            and any(
                ref_by_id[rid].get("instance_id") == r["instance_id"]
                and ref_by_id[rid]["action"] in entailed[r["action"]]
                and (r["id"], rid) in {tuple(e) for e in ref_closure}
                for rid in matched_refs
            )
        ]
        # One candidate step may state two class-level aspects of the same
        # action on the same object ("push the T block to the target position"
        # also states "push it along the table").
        for r in refs:
            if r["id"] in matched_refs or r["id"] in covered or r.get("instance_id"):
                continue
            for rid, qid in matches:
                q = by_id.get(qid)
                if (
                    q is not None
                    and ref_by_id[rid].get("instance_id") is None
                    and r["goal"]
                    in eq.TABLES["class_goal_entailments"].get(q["goal"], ())
                    and _equal(ref_by_id[rid]["object"], r["object"])
                    and q["action"] == r["action"]
                    and object_matches(q["object"], r, True)
                    and parameters_match(q, r, True)
                ):
                    covered.append(r["id"])
                    break
        ref_ids = [r["id"] for r in refs if r["id"] not in covered]
        ref_edges = (
            [e for e in ref_closure if e[0] in ref_ids and e[1] in ref_ids]
            if covered
            else variant["edges"]
        )
        result = kernel.score_plan(
            ref_ids,
            [p["id"] for p in active],
            matches,
            ref_edges,
            [e for e in closure if e[0] in active_ids and e[1] in active_ids],
        )
        result["matched_pairs"] = [list(m) for m in matches]
        result["v2_matches"] = relaxed_matches
        result["v2_absorbed_steps"] = absorbed
        result["v2_covered_reference_steps"] = covered
        result["variant_id"] = variant["id"]
        results.append(result)
    result = copy.deepcopy(kernel.choose_plan_variant(results))
    result["variant_scores"] = results
    result["format_errors"] = sum(bool(p.get("invalid")) for p in predicted)
    result["matching_policy"] = "typed_action_object_goal_one_to_one_no_semantic_model"
    return result


def _grade_structured_item(
    item: dict, prediction: dict, *, semantic_policy="semantic-v1"
) -> dict:
    from .semantic_facts import POLICIES, REVISION, RULES_SHA256

    if semantic_policy not in POLICIES:
        raise ValueError("Unsupported semantic scoring policy")
    base = {
        k: item[k]
        for k in (
            "instance_id",
            "task_name",
            "layout_id",
            "question_id",
            "dimension",
            "aggregation_group",
            "scoring_type",
        )
    }
    from .structured_protocol import RUNTIME_VERSION

    base.update(
        scorer_revision=(
            RUNTIME_VERSION
            if item.get("truth_mode") == "runtime"
            or "canonical_plan" in item.get("reference", {})
            else VERSION
        ),
        contract_sha256=fingerprint(item),
        answer_sha256=fingerprint(prediction.get("answer_text", "")),
        eligibility_status=item["eligibility"]["status"],
        grader_revision=GRADER_REVISION,
        equivalences_sha256=eq.SHA256,
    )
    if item.get("id24_plan_policy") is not None:
        from .id24.plan_equivalence import active_policy
        try:
            base["additive_grading_policy"] = active_policy(item)
        except ValueError as error:
            return base | {"status": "structured_reference_error", "score": None, "reason": str(error)}
    if item.get("id24_word_policy") is not None:
        from .id24.word_equivalence import active_policy as active_word_policy
        try:
            base["id24_word_policy"] = active_word_policy(item)
        except ValueError as error:
            return base | {"status": "structured_reference_error", "score": None, "reason": str(error)}
    if item["dimension"] == "B" and item["scoring_type"] in SEMANTIC:
        base["semantic_policy"] = semantic_policy
        if semantic_policy == "semantic-v1":
            base.update(scorer_revision=REVISION, semantic_rules_sha256=RULES_SHA256)
    if item["eligibility"]["status"] != "eligible":
        return base | {
            "status": item["eligibility"]["status"],
            "score": None,
            "reason": item["eligibility"]["reason"],
        }
    if prediction.get("instance_id") != item["instance_id"]:
        raise EvaluationFault("prediction_scope_mismatch")
    if prediction.get("status") == "infrastructure_missing":
        return base | {
            "status": "infrastructure_missing",
            "score": None,
            "reason": prediction.get("reason", "completion_unavailable"),
        }
    if prediction.get("status") != "normal" or not isinstance(
        prediction.get("answer_text"), str
    ):
        raise EvaluationFault("invalid_prediction_record")
    try:
        expected = compile_item(item)
        if (
            "structured_reference" in item
            and item["structured_reference"] != expected["structured_reference"]
        ):
            raise EvaluationFault("stale_structured_reference")
        kernel = load("hybrid_rollout.robodojo.vqa_formal.kernel")
    except (KeyError, ValueError, TypeError, EvaluationFault) as e:
        return base | {
            "status": "structured_reference_error",
            "score": None,
            "reason": type(e).__name__,
        }
    try:
        answer = _json(prediction["answer_text"])
        if item.get("id24_word_policy") is not None:
            from .id24.word_equivalence import normalize_answer
            answer, changes = normalize_answer(item, answer)
            if changes:
                base["id24_word_normalizations"] = changes
        kind = item["scoring_type"]
        r = item["reference"]
        fields = {
            "scalar_exact": ("count",),
            "enum_exact": ("value",),
            "multiset_f1": ("values",),
            "sequence_pairs": ("order",),
            "equation_tokens": ("tokens",),
            "point3d_2cm": ("objects", "frame"),
            "C_plan_partial": ("steps", "dependencies", "order"),
        }.get(kind, ("facts",))
        if set(answer) - set(fields):
            raise CandidateInvalid("unknown_top_level_fields")
        if kind == "scalar_exact":
            value = answer.get("count")
            if isinstance(value, bool) or not isinstance(value, int):
                raise CandidateInvalid("count_must_be_integer")
            scored = kernel.score_scalar(r["value"], value)
        elif kind == "enum_exact":
            value = answer.get("value")
            if not isinstance(value, (str, int, bool)):
                raise CandidateInvalid("invalid_scalar_value")
            aliases = eq.extend_aliases(
                r.get("aliases", {}),
                r.get("accepted_values", [r.get("value")]),
                item.get("task_name"),
            )
            value = "yes" if value is True else "no" if value is False else value
            accepted = [
                _canonical(v, aliases)
                for v in r.get("accepted_values", [r.get("value")])
            ]
            predicted = _canonical(value, aliases)
            lenient = None
            if predicted not in accepted:
                terms = _term_map(r.get("accepted_values", [r.get("value")]), aliases)
                choices = [
                    term
                    for term in terms
                    if eq.asset_variant_consistent(
                        value, terms[term], item.get("task_name")
                    )
                ]
                choice = _lenient_choice(value, choices, terms)
                if choice is not None:
                    predicted, lenient = terms[choice], {str(value): choice}
                else:
                    described = [
                        v
                        for v in r.get("accepted_values", [r.get("value")])
                        if eq.descriptive_value_matches(value, v)
                    ]
                    meanings = {_canonical(v, aliases) for v in described}
                    if len(meanings) == 1:
                        predicted = meanings.pop()
                        lenient = {str(value): "registered_description"}
            scored = kernel.score_enum(accepted, predicted)
            if lenient:
                scored = dict(scored, lenient_matches=lenient)
        elif kind in ("multiset_f1", "sequence_pairs", "equation_tokens"):
            values = answer.get(fields[0])
            if not isinstance(values, list):
                raise CandidateInvalid("token_list_required")
            vocabulary = list(r.get("value", []))
            for group in r.get("sequences", []):
                vocabulary.extend(group)
            vocabulary.extend(r.get("exempt_tokens", []))
            for group in r.get("exempt_tokens_by_sequence", []):
                vocabulary.extend(group)
            aliases = eq.extend_aliases(
                r.get("token_aliases", {}), vocabulary, item.get("task_name")
            )
            terms = _term_map(vocabulary, aliases)
            known = set(terms.values())
            lenient = {}
            # Positions may be given as 1-based head-image indices (protocol:
            # head_index counts left to right): [1, 3, 2] = left, right, middle.
            places = [p for p in ("left", "middle", "right") if p in known]
            by_index = (
                places
                if places and known <= {"left", "middle", "right"}
                else None
            )

            def norm(seq, *, candidate=False):
                if any(
                    isinstance(v, (dict, list, bool))
                    or v is None
                    or not isinstance(v, (str, int, float))
                    or isinstance(v, float)
                    and not math.isfinite(v)
                    for v in seq
                ):
                    raise CandidateInvalid("invalid_token")
                out = []
                for v in seq:
                    c = _canonical(v, aliases)
                    if candidate and c not in known:
                        choices = [
                            term
                            for term in terms
                            if eq.asset_variant_consistent(
                                v, terms[term], item.get("task_name")
                            )
                        ]
                        choice = _lenient_choice(v, choices, terms)
                        if choice is not None:
                            c = lenient[str(v)] = terms[choice]
                        elif by_index and str(v).strip().isdigit():
                            k = int(str(v).strip())
                            if 1 <= k <= len(by_index):
                                c = lenient[str(v)] = by_index[k - 1]
                    out.append(c)
                return out

            if "sequences" in r:
                if len(values) != len(r["sequences"]) or any(
                    not isinstance(v, list) for v in values
                ):
                    raise CandidateInvalid("grouped_order_required")
                scores = []
                for i, (rv, pv) in enumerate(zip(r["sequences"], values)):
                    req = norm(rv)
                    p = kernel.filter_exempt_tokens(
                        req,
                        norm(pv, candidate=True),
                        norm(r.get("exempt_tokens_by_sequence", [[]] * len(values))[i]),
                    )
                    masks = r.get("required_pairs_by_sequence", [None] * len(values))[i]
                    scores.append(
                        kernel.score_sequence(
                            req,
                            p,
                            required_pairs=(
                                [norm(pair) for pair in masks]
                                if masks is not None
                                else None
                            ),
                        )
                    )
                scored = {
                    "status": "scored",
                    "score": sum(s["score"] for s in scores) / len(scores),
                    "sequence_scores": scores,
                }
            else:
                req = norm(r["value"])
                p = norm(values, candidate=True)
                if r.get("deduplicate_categories"):
                    req = list(dict.fromkeys(req))
                    p = list(dict.fromkeys(p))
                p = kernel.filter_exempt_tokens(
                    req, p, norm(r.get("exempt_tokens", []))
                )
                scored = (
                    kernel.score_multiset(req, p)
                    if kind == "multiset_f1"
                    else (
                        kernel.score_equation(req, p)
                        if kind == "equation_tokens"
                        else kernel.score_sequence(
                            req,
                            p,
                            required_pairs=(
                                [norm(pair) for pair in r["required_pairs"]]
                                if "required_pairs" in r
                                else None
                            ),
                        )
                    )
                )
            if lenient:
                scored = dict(scored, lenient_matches=lenient)
        elif kind == "point3d_2cm":
            scored = _points(expected, answer, kernel)
        elif kind in SEMANTIC:
            scored = _units(expected, answer, kernel, semantic_policy=semantic_policy)
        else:
            scored = _plans(expected, answer, kernel)
    except CandidateInvalid as e:
        return base | {
            "status": "scored",
            "score": 0.0,
            "candidate_invalid": True,
            "format_compliant": False,
            "reason": str(e),
        }
    except (KeyError, ValueError, TypeError) as e:
        return base | {
            "status": "structured_evaluation_error",
            "score": None,
            "reason": type(e).__name__,
        }
    graded = (
        base
        | scored
        | {
            "format_compliant": scored.get("format_errors", 0) == 0,
            "normalization": {
                "protocol": expected["structured_reference"]["version"],
                "structured_answer_sha256": fingerprint(answer),
            },
        }
    )
    if not graded["format_compliant"]:
        # v2: an answer that breaks the required format scores 0 as a whole,
        # even when some of its entries are well formed (user, 2026-10-21).
        graded["content_score_ignored"] = graded.get("score")
        graded["score"] = 0.0
        graded["reason"] = graded.get("reason") or "format_errors"
    return graded


def grade_structured_item(
    item: dict, prediction: dict, *, semantic_policy="semantic-v1"
) -> dict:
    with eq.scoring_context(item):
        return _grade_structured_item(item, prediction, semantic_policy=semantic_policy)
