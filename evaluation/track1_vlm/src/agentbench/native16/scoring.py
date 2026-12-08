"""Strict joint syntax and same-reference, gated C2/C3 content scoring."""

from __future__ import annotations

from . import PROTOCOL, SCORE_SCHEMA, Native16Invalid
from .protocol import finite_json, same_json, strict_json_loads

METRICS = (
    "CompletedSetExactAccuracy",
    "SetF1",
    "SSCS",
    "FullActionAccuracy",
    "JointAccuracy",
)
_ANNOTATIONS = {"description", "title", "$comment", "examples", "default"}
_SCHEMA_KEYS = {
    "type",
    "enum",
    "const",
    "properties",
    "required",
    "additionalProperties",
    "items",
    "minItems",
    "maxItems",
    "minimum",
    "maximum",
    "anyOf",
    "oneOf",
    "allOf",
} | _ANNOTATIONS


def _schema_valid(schema):
    """Reject unresolved templates or unsupported contracts before scoring."""
    if type(schema) is not dict or set(schema) - _SCHEMA_KEYS:
        raise Native16Invalid("compilation_parameter_schema_unsupported")
    if "enum" in schema and (type(schema["enum"]) is not list or not schema["enum"]):
        raise Native16Invalid("compilation_parameter_enum_invalid")
    kind = schema.get("type")
    if kind is not None and (
        type(kind) is not str
        or kind
        not in {"object", "array", "string", "number", "integer", "boolean", "null"}
    ):
        raise Native16Invalid("compilation_parameter_type_invalid")
    if (
        kind in {"string", "number", "integer"}
        and "enum" not in schema
        and "const" not in schema
    ):
        raise Native16Invalid("compilation_parameter_domain_not_finite")
    if kind == "object":
        if schema.get("additionalProperties") is not False:
            raise Native16Invalid("compilation_parameter_schema_not_closed")
        properties = schema.get("properties", {})
        required = schema.get("required", [])
        if (
            type(properties) is not dict
            or type(required) is not list
            or any(type(item) is not str for item in required)
            or len(required) != len(set(required))
            or set(required) - set(properties)
        ):
            raise Native16Invalid("compilation_parameter_properties_invalid")
        for child in properties.values():
            _schema_valid(child)
    if kind == "array":
        _schema_valid(schema.get("items"))
    for key in ("anyOf", "oneOf", "allOf"):
        if key in schema:
            if type(schema[key]) is not list or not schema[key]:
                raise Native16Invalid("compilation_parameter_alternatives_invalid")
            for child in schema[key]:
                _schema_valid(child)


def _conforms(value, schema):
    kind = schema.get("type")
    types = {
        "object": lambda x: type(x) is dict,
        "array": lambda x: type(x) is list,
        "string": lambda x: type(x) is str,
        "number": lambda x: type(x) in {int, float},
        "integer": lambda x: type(x) is int,
        "boolean": lambda x: type(x) is bool,
        "null": lambda x: x is None,
    }
    if kind is not None and not types[kind](value):
        return False
    if "enum" in schema and not any(same_json(value, item) for item in schema["enum"]):
        return False
    if "const" in schema and not same_json(value, schema["const"]):
        return False
    if kind == "object":
        properties = schema.get("properties", {})
        if set(schema.get("required", [])) - set(value) or set(value) - set(properties):
            return False
        if not all(_conforms(item, properties[key]) for key, item in value.items()):
            return False
    if kind == "array":
        if (
            not schema.get("minItems", 0)
            <= len(value)
            <= schema.get("maxItems", float("inf"))
        ):
            return False
        if not all(_conforms(item, schema["items"]) for item in value):
            return False
    if type(value) in {int, float}:
        if "minimum" in schema and value < schema["minimum"]:
            return False
        if "maximum" in schema and value > schema["maximum"]:
            return False
    if "anyOf" in schema and not any(
        _conforms(value, item) for item in schema["anyOf"]
    ):
        return False
    if (
        "oneOf" in schema
        and sum(_conforms(value, item) for item in schema["oneOf"]) != 1
    ):
        return False
    if "allOf" in schema and not all(
        _conforms(value, item) for item in schema["allOf"]
    ):
        return False
    return True


def _domain(domain):
    values = domain.get("enum") if type(domain) is dict else domain
    if (
        type(values) is not list
        or not values
        or any(
            value is not None and (type(value) is not str or not value)
            for value in values
        )
    ):
        raise Native16Invalid("compilation_object_domain_unresolved")
    return values


def _contract(compilation):
    if compilation.get("protocol", PROTOCOL) != PROTOCOL:
        raise Native16Invalid("compilation_protocol_mismatch")
    public = compilation["public"]
    stages = [item["subtask_id"] for item in public["subtasks"]]
    objects = [item["object_id"] for item in public["objects"]]
    if any(type(item) is not str or not item for item in stages + objects):
        raise Native16Invalid("compilation_public_id_invalid")
    if len(stages) != len(set(stages)) or len(objects) != len(set(objects)):
        raise Native16Invalid("compilation_public_id_duplicate")
    operators = {}
    for operator in public["operators"]:
        skill = operator.get("skill")
        if type(skill) is not str or not skill or skill in operators:
            raise Native16Invalid("compilation_operator_invalid_or_duplicate")
        values = _domain(operator["object_domain"])
        objects.extend(item for item in values if item is not None)
        schema = operator["parameter_schema"]
        _schema_valid(schema)
        if schema.get("type") != "object":
            raise Native16Invalid("compilation_parameter_not_object_schema")
        operators[skill] = operator
    if not operators:
        raise Native16Invalid("compilation_operators_missing")
    return set(stages), set(objects), operators


def _action_error(action, objects, operators):
    if type(action) is not dict or set(action) != {"skill", "object", "parameter"}:
        return "next_action_shape_invalid"
    skill = action["skill"]
    if type(skill) is not str or skill not in operators:
        return "next_action_unknown_skill"
    obj = action["object"]
    if obj is None and None not in _domain(operators[skill]["object_domain"]):
        return "next_action_null_object_not_allowed"
    if obj is not None and (type(obj) is not str or obj not in objects):
        return "next_action_unknown_object"
    if type(action["parameter"]) is not dict or not _conforms(
        action["parameter"], operators[skill]["parameter_schema"]
    ):
        return "next_action_parameter_schema_invalid"
    return None


def _answer(answer_text, stages, objects, operators):
    answer = strict_json_loads(answer_text)
    if type(answer) is not dict or set(answer) != {"completed_subtasks", "next_action"}:
        raise Native16Invalid("joint_top_level_keys_invalid")
    predicted = answer["completed_subtasks"]
    if type(predicted) is not list or any(type(item) is not str for item in predicted):
        raise Native16Invalid("completed_subtasks_type_invalid")
    if len(predicted) != len(set(predicted)):
        raise Native16Invalid("completed_subtasks_duplicate_id")
    if set(predicted) - stages:
        raise Native16Invalid("completed_subtasks_unknown_id")
    error = _action_error(answer["next_action"], objects, operators)
    if error:
        raise Native16Invalid(error)
    return answer


def score_answer(answer_text, compilation, *, response_status="normal"):
    """Score one first answer; missing truth or delivery stays pending, never zero."""
    if not finite_json(compilation):
        raise Native16Invalid("compilation_not_finite_json")
    stages, objects, operators = _contract(compilation)
    reference = compilation["reference"]
    eligible = compilation["eligibility"]
    truth = reference.get("completed_subtasks")
    if truth is not None and (
        type(truth) is not list
        or any(type(item) is not str for item in truth)
        or len(truth) != len(set(truth))
        or set(truth) - stages
    ):
        raise Native16Invalid("compilation_completed_set_invalid")
    legal = reference.get("legal_next_actions")
    if legal is not None:
        if type(legal) is not list:
            raise Native16Invalid("compilation_legal_actions_invalid")
        for action in legal:
            if _action_error(action, objects, operators):
                raise Native16Invalid("compilation_legal_action_outside_public_schema")
            domain = _domain(operators[action["skill"]]["object_domain"])
            if not any(same_json(action["object"], item) for item in domain):
                raise Native16Invalid("compilation_legal_action_wrong_object_role")
    c2 = eligible["C2"]["eligible"] is True and truth is not None
    c3 = (
        eligible["C3"]["eligible"] is True
        and bool(legal)
        and compilation.get("evidence", {}).get("legal_actions_complete") is True
    )
    result = {
        "schema": SCORE_SCHEMA,
        "protocol": PROTOCOL,
        "status": "scored" if c2 and c3 else "reached_reference_blocked",
        "response_status": response_status,
        "C2_eligible": c2,
        "C3_eligible": c3,
        "C2_reasons": list(eligible["C2"].get("reasons", [])),
        "C3_reasons": list(eligible["C3"].get("reasons", [])),
        "format_valid": None,
        "parse_error": None,
        "C2_score": None,
        "C3_score": None,
        **dict.fromkeys(METRICS),
    }
    if eligible["C2"]["eligible"] is True and truth is None:
        result["C2_reasons"].append("completed_reference_missing")
    if eligible["C3"]["eligible"] is True and not c3:
        result["C3_reasons"].append("legal_reference_missing_or_incomplete")
    if response_status != "normal":
        result["status"] = "pending"
        return result
    if c2:
        result.update(C2_score=0, CompletedSetExactAccuracy=0, SetF1=0)
    if c3:
        result.update(C3_score=0, SSCS=0, FullActionAccuracy=0)
    if c2 and c3:
        result["JointAccuracy"] = 0
    try:
        answer = _answer(answer_text, stages, objects, operators)
    except Native16Invalid as error:
        result.update(format_valid=False, parse_error=str(error))
        return result
    result["format_valid"] = True
    if c2:
        predicted, expected = set(answer["completed_subtasks"]), set(truth)
        result["C2_score"] = result["CompletedSetExactAccuracy"] = int(
            predicted == expected
        )
        result["SetF1"] = (
            2 * len(predicted & expected) / (len(predicted) + len(expected))
            if predicted or expected
            else 1
        )
    if c3:
        action = answer["next_action"]
        best = 0
        for candidate in legal:
            skill = int(action["skill"] == candidate["skill"])
            obj = int(same_json(action["object"], candidate["object"]))
            parameter = int(same_json(action["parameter"], candidate["parameter"]))
            best = max(best, (skill + skill * obj + skill * obj * parameter) / 3)
        result["C3_score"] = result["SSCS"] = best
        result["FullActionAccuracy"] = int(best == 1)
    if c2 and c3:
        result["JointAccuracy"] = int(
            result["CompletedSetExactAccuracy"] == result["FullActionAccuracy"] == 1
        )
    return result
