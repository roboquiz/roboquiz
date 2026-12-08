"""Grade one frozen question; semantic evidence and formulas remain separate."""
from __future__ import annotations

import re

from . import REVISION
from .judge import JudgeFailure, validate_attribute_sources
from .kernel import (score_scalar, score_enum, score_units, score_multiset,
    score_sequence, score_equation, score_points, score_plan, choose_plan_variant,
    filter_exempt_tokens)
from .parsing import parse_answer, token, validate_normalized, validate_coordinate_sources
from .plan_controls import neutral_loop_closures
from .schema import (ContractError, EvidenceError, fingerprint, unique_ids,
    validate_edges, validate_item, validate_span)


def _base(item, prediction):
    return {key: item[key] for key in ("instance_id", "task_name", "layout_id",
        "question_id", "dimension", "aggregation_group", "scoring_type")} | {
        "scorer_revision": REVISION, "contract_sha256": fingerprint(item),
        "answer_sha256": fingerprint(prediction.get("answer_text", ""))}


def _units(item, evidence, answer):
    expected = {u["id"] for u in item["reference"]["required_units"]}
    units = evidence.get("units")
    if not isinstance(units, list) or len(units) != len(expected):
        raise EvidenceError("unit evidence must cover each required unit exactly once")
    seen, correct = set(), 0
    for unit in units:
        if not isinstance(unit, dict) or set(unit) - {"unit_id", "correct", "span", "reason"}:
            raise EvidenceError("invalid unit evidence fields")
        if unit.get("unit_id") not in expected or unit["unit_id"] in seen:
            raise EvidenceError("unknown or duplicate evidence unit")
        seen.add(unit["unit_id"])
        if not isinstance(unit.get("correct"), bool):
            raise EvidenceError("unit correctness must be boolean")
        validate_span(answer, unit.get("span"), allow_absent=not unit["correct"])
        correct += int(unit["correct"])
    extra = evidence.get("bad_extra")
    if not isinstance(extra, list):
        raise EvidenceError("bad_extra must be an explicit list")
    for assertion in extra:
        if not isinstance(assertion, dict) or set(assertion) - {"span", "reason"}:
            raise EvidenceError("extra must be unsupported assertion, never existing unit")
        validate_span(answer, assertion.get("span"))
    return score_units(correct, len(expected), len(extra))


def _equal_attribute(left, right):
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_equal_attribute(a, b) for a, b in zip(left, right))
    return token(left) == token(right)


def _plan(item, evidence, answer):
    reference = item["reference"]
    extraction = evidence.get("extracted_plan")
    if not isinstance(extraction, dict):
        raise EvidenceError("plan extraction is missing")
    source_ids = unique_ids(extraction.get("nodes"), "plan extraction nodes")
    sources = {node["id"]: node for node in extraction["nodes"]}
    inheritance_audit = validate_attribute_sources(answer, sources)
    source_before = validate_edges(extraction.get("before"), source_ids, "extracted before")
    from .schema import transitive_closure
    source_closure = transitive_closure(source_ids, source_before)
    variants = evidence.get("variants")
    if not isinstance(variants, list) or len(variants) != len(reference["variants"]):
        raise EvidenceError("matching must cover all complete reference variants")
    declared = {v["id"]: v for v in reference["variants"]}
    facts = {fact["id"]: fact for fact in reference.get("grounded_facts", [])}
    scores, seen = [], set()
    for normalized in variants:
        if not isinstance(normalized, dict) or set(normalized) - {"variant_id", "predicted_nodes",
                "matches", "predicted_before", "optional_predicted_ids", "diagnostics"}:
            raise EvidenceError("invalid matched plan fields")
        variant_id = normalized.get("variant_id")
        if variant_id not in declared or variant_id in seen:
            raise EvidenceError("unknown or duplicate reference variant")
        seen.add(variant_id)
        variant = declared[variant_id]
        required = {node["id"]: node for node in variant["nodes"]}
        predicted_ids = unique_ids(normalized.get("predicted_nodes"), "expanded predicted nodes")
        predicted = {node["id"]: node for node in normalized["predicted_nodes"]}
        source_extensions = []
        for node in predicted.values():
            if set(node) - {"id", "source_id", "text_en", "action", "object", "goal", "attributes", "span", "attribute_sources"}:
                raise EvidenceError("unknown expanded node field")
            if node.get("source_id") not in source_ids:
                raise EvidenceError("expanded node has no stage-one source")
            span = validate_span(answer, node.get("span"))
            source = sources[node["source_id"]]
            source_span = validate_span(answer, source.get("span"))
            if not source_span["start"] <= span["start"] < span["end"] <= source_span["end"]:
                # A stage-one text_en may itself quote the full operation while
                # its span quotes just the selector. Accept only that exact,
                # uniquely located operation; never use unrelated context.
                first = answer.find(span["quote"])
                exact = source.get("text_en") == span["quote"] and first >= 0 and answer.find(span["quote"], first + 1) < 0
                contains = span["start"] <= source_span["start"] < source_span["end"] <= span["end"]
                other_overlap = any(other_id != source["id"] and
                    span["start"] < other["span"]["end"] and other["span"]["start"] < span["end"]
                    for other_id, other in sources.items())
                if not exact or not contains or other_overlap:
                    raise EvidenceError("expanded node evidence is outside its source")
                source_extensions.append({"predicted_id": node["id"], "source_id": source["id"],
                    "source_span": source_span, "expanded_span": span,
                    "method": "unique_verbatim_stage_one_text_en_extension"})
            attributes = node.get("attributes", {})
            if not isinstance(attributes, dict):
                raise EvidenceError("expanded node attributes must be mapping")
            for key, value in source.get("attributes", {}).items():
                if key in attributes and not _equal_attribute(attributes[key], value):
                    raise EvidenceError("matching cannot repair explicitly extracted attributes")
            local_origins, source_origins = node.get("attribute_sources", {}), source.get("attribute_sources", {})
            if not isinstance(local_origins, dict) or any(key not in source_origins or origin != source_origins[key] for key, origin in local_origins.items()):
                raise EvidenceError("matching cannot invent or rewrite inherited selector provenance")
            if "color" in attributes and "color" not in source.get("attributes", {}):
                color = attributes["color"]
                if not isinstance(color, str) or not re.search(r"(?<!\w)" + re.escape(color) + r"(?!\w)", span["quote"], re.I):
                    raise EvidenceError("matching cannot add color absent from its source quote")
        optional = normalized.get("optional_predicted_ids")
        if not isinstance(optional, list) or len(set(optional)) != len(optional) or not set(optional).issubset(predicted_ids):
            raise EvidenceError("optional node IDs must be unique known predictions")
        active = predicted_ids - set(optional)
        before = validate_edges(normalized.get("predicted_before"), predicted_ids, "predicted_before")
        # Preserve transitive relations through optional steps before filtering.
        before_closure = transitive_closure(predicted_ids, before)
        # A reference-aware matcher may expand internal macro dependencies, but
        # must preserve the explicit chronology extracted without ground truth.
        # Rewriting a known source order is a grader fault, not model failure.
        for first in predicted.values():
            for second in predicted.values():
                if first["source_id"] == second["source_id"]:
                    continue
                source_pair = (first["source_id"], second["source_id"])
                pair = (first["id"], second["id"])
                if source_pair in source_closure and pair not in before_closure:
                    raise EvidenceError("matching cannot erase explicitly extracted chronology")
                if source_pair in source_closure and source_pair[::-1] not in source_closure and pair[::-1] in before_closure:
                    raise EvidenceError("matching cannot reverse explicitly extracted chronology")
        active_before = [list(pair) for pair in before_closure if pair[0] in active and pair[1] in active]
        matches, invalidated, used_ref, used_pred = [], [], set(), set()
        if not isinstance(normalized.get("matches"), list):
            raise EvidenceError("matches must be explicit list")
        for match in normalized["matches"]:
            if not isinstance(match, dict) or set(match) - {"reference_id", "predicted_id", "span", "rationale", "contradicted_fact_ids"}:
                raise EvidenceError("invalid action match fields")
            r, p = match.get("reference_id"), match.get("predicted_id")
            if r not in required or p not in active or r in used_ref or p in used_pred:
                raise EvidenceError("action matches must be one-to-one active known IDs")
            used_ref.add(r)
            used_pred.add(p)
            span = validate_span(answer, match.get("span"))
            pred_span = predicted[p]["span"]
            if not pred_span["start"] <= span["start"] < span["end"] <= pred_span["end"]:
                raise EvidenceError("action match quote outside candidate node")
            contradicted = match.get("contradicted_fact_ids")
            if not isinstance(contradicted, list) or not set(contradicted).issubset(facts):
                raise EvidenceError("contradicted facts must have frozen IDs")
            critical = set(required[r].get("critical_fact_ids", []))
            for fact_id in critical:
                fact = facts[fact_id]
                attribute = fact.get("attribute")
                # Macro projection can omit irrelevant local fields. The source
                # constraints stay authoritative for every critical binding;
                # omission cannot erase an explicit wrong selector/premise.
                source = sources[predicted[p]["source_id"]]
                attributes = {**source.get("attributes", {}), **predicted[p].get("attributes", {})}
                # Check machine-readable explicit selectors/premises directly.
                # An omitted selector is not required unless node text requires it.
                if attribute in attributes and "value" in fact:
                    actual = attributes[attribute]
                    accepted = fact.get("aliases", []) + [fact["value"]]
                    if not any(_equal_attribute(actual, value) for value in accepted):
                        contradicted = list(set(contradicted) | {fact_id})
            material = sorted(set(contradicted) & critical)
            if material:
                invalidated.append({"reference_id": r, "predicted_id": p,
                    "critical_fact_ids": material, "span": span})
            else:
                matches.append([r, p])
        structural, structural_audit = neutral_loop_closures(sources, predicted, matches, required, used_pred)
        structural &= active
        active -= structural
        active_before = [pair for pair in active_before if pair[0] in active and pair[1] in active]
        result = score_plan(list(required), sorted(active), matches, variant["edges"], active_before)
        result.update({"variant_id": variant_id, "invalidated_material_bindings": invalidated,
            "optional_nodes_filtered": len(optional), "diagnostics": normalized.get("diagnostics", []),
            "source_span_extension_audit": source_extensions, "attribute_inheritance_audit": inheritance_audit,
            "structural_loop_closures_filtered": len(structural), "structural_loop_closure_audit": structural_audit})
        scores.append(result)
    result = dict(choose_plan_variant(scores))
    result["variant_scores"] = scores
    result["grounding_policy"] = "material_contradictions_invalidate_corresponding_content_unit_once"
    return result


def apply_evidence(item, evidence, answer):
    validate_normalized(answer, evidence)
    kind, ref = item["scoring_type"], item["reference"]
    declared_aliases = dict(ref.get("token_aliases", {}))
    if kind == "enum_exact":
        declared_aliases.update(ref.get("aliases", {}))
    def canonical(value):
        normalized = token(value)
        for name, aliases in declared_aliases.items():
            if any(token(term) == normalized for term in [name] + aliases):
                return token(name)
        return normalized
    if evidence.get("kind") != kind:
        raise EvidenceError("normalization kind disagrees with contract")
    if kind == "scalar_exact":
        return score_scalar(ref["value"], evidence.get("value"))
    if kind == "enum_exact":
        return score_enum([canonical(v) for v in ref.get("accepted_values", [ref.get("value")])], canonical(evidence.get("value")))
    if kind in ("object_fact_units", "binding_units", "structured_semantic_units"):
        return _units(item, evidence, answer)
    if kind in ("multiset_f1", "sequence_pairs"):
        predicted = evidence.get("value")
        if kind == "sequence_pairs" and "sequences" in ref:
            if not isinstance(predicted, list) or len(predicted) != len(ref["sequences"]) or any(not isinstance(v, list) for v in predicted):
                raise EvidenceError("multiple sequences need one list per frozen sequence")
            results = []
            for i, (r, p) in enumerate(zip(ref["sequences"], predicted)):
                r, p = [canonical(t) for t in r], [canonical(t) for t in p]
                exempt = [canonical(t) for t in ref.get("exempt_tokens_by_sequence", [[]] * len(predicted))[i]]
                mask = ref.get("required_pairs_by_sequence", [None] * len(predicted))[i]
                results.append(score_sequence(r, filter_exempt_tokens(r, p, exempt),
                    required_pairs=[[canonical(t) for t in pair] for pair in mask] if mask is not None else None))
            return {"status": "scored", "score": sum(r["score"] for r in results) / len(results), "sequence_scores": results}
        if not isinstance(predicted, list):
            raise EvidenceError("normalized tokens must be a list")
        required = [canonical(v) for v in ref["value"]]
        predicted = [canonical(v) for v in predicted]
        if ref.get("deduplicate_categories"):
            required, predicted = list(dict.fromkeys(required)), list(dict.fromkeys(predicted))
        predicted = filter_exempt_tokens(required, predicted, [canonical(v) for v in ref.get("exempt_tokens", [])])
        if kind == "multiset_f1":
            return score_multiset(required, predicted)
        return score_sequence(required, predicted,
            required_pairs=[[canonical(t) for t in pair] for pair in ref["required_pairs"]] if "required_pairs" in ref else None)
    if kind == "equation_tokens":
        predicted = evidence.get("value")
        if not isinstance(predicted, list):
            raise EvidenceError("equation prediction must preserve slot list")
        return score_equation([token(v) for v in ref["value"]], [token(v) for v in predicted])
    if kind == "point3d_2cm":
        validate_coordinate_sources(item, evidence, answer)
        points = evidence.get("value")
        if not isinstance(points, list):
            raise EvidenceError("coordinate evidence must be list")
        for point in points:
            if not isinstance(point, dict) or set(point) != {"object_id", "center_m"} or not isinstance(point["object_id"], str):
                raise EvidenceError("coordinate evidence requires identity and center_m")
        return score_points(ref["objects"], points,
            exempt_objects=ref.get("exempt_objects", []),
            frame=evidence.get("frame", "environment_origin"))
    return _plan(item, evidence, answer)


def grade_item(item, prediction, *, judge=None):
    """Return score or explicit null fault, never silently downgrade infrastructure."""
    validate_item(item)
    result = _base(item, prediction)
    eligibility = item["eligibility"]
    result["eligibility_status"] = eligibility["status"]
    if eligibility["status"] != "eligible":
        return result | {"status": eligibility["status"], "score": None,
            "reason": eligibility["reason"]}
    if prediction.get("instance_id") != item["instance_id"]:
        raise ContractError("prediction instance_id does not match item")
    if prediction.get("status") == "infrastructure_missing":
        return result | {"status": "infrastructure_missing", "score": None,
            "reason": str(prediction.get("reason", "model_completion_unavailable"))}
    if prediction.get("status") != "normal" or not isinstance(prediction.get("answer_text"), str):
        raise ContractError("prediction requires normal status and answer_text, or infrastructure_missing")
    answer = prediction["answer_text"]
    evidence = parse_answer(item, answer)
    if evidence["status"] == "ambiguous" and judge is None:
        return result | {"status": "normalization_pending", "score": None,
            "reason": evidence["reason"], "normalization": evidence}
    try:
        if evidence["status"] == "ambiguous":
            evidence = judge.normalize(item, answer)
        if evidence.get("status") == "candidate_invalid":
            if judge is not None:
                judge.commit()
            return result | {"status": "scored", "score": 0., "candidate_invalid": True,
                "reason": evidence["reason"], "normalization": evidence,
                "normalization_sha256": fingerprint(evidence)}
        if evidence.get("status") != "parsed":
            if judge is not None:
                judge.discard()
            return result | {"status": "normalization_pending", "score": None,
                "reason": evidence.get("reason", "ambiguous_normalization"), "normalization": evidence}
        scored = apply_evidence(item, evidence, answer)
        if judge is not None:
            judge.commit()
    except JudgeFailure as failure:
        if judge is not None:
            judge.discard()
        return result | {"status": "judge_infrastructure_error", "score": None,
            "reason": str(failure)}
    except (EvidenceError, ContractError, TypeError, KeyError, ValueError) as failure:
        if judge is not None:
            judge.discard()
        # The validated reference remains intact; malformed normalizer output is
        # not evidence of a candidate error. Logs contain only error class/reason.
        return result | {"status": "normalization_error", "score": None,
            "reason": type(failure).__name__ + ":" + str(failure)}
    return result | scored | {"normalization": evidence,
        "normalization_sha256": fingerprint(evidence)}
