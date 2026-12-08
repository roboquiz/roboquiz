"""Qualify the actual instruction before applying the native16 v2 action rules.

The caller must supply receipt/result bytes verified against the source seal.
No legacy wording or missing receipt is silently interpreted as the v2 order.
"""

from __future__ import annotations

import hashlib
import json

from ..instructions import InstructionError, TABLE_PATH, check_native, model_instruction
from .protocol import finite_json, same_json

TABLE_SHA256 = "6a2d113f06ea3ec2ceaf3f6c683c50d998ac7d2b699873f50a991a3a979ad271"
TABLE_VERSION = "task-instructions-v2.0.0"


def _receipt_render_objects(entry, parameters):
    """Render a receipt's declared parameters without claiming scene evidence.

    Actual initial object metadata, when supplied, replaces this path. The
    existing control-path renderer validates order/count/shape semantics and
    emits the expected parameters for an exact comparison below.
    """
    rule = entry["rule"]
    if rule == "fixed_order":
        return {
            f"contract_object_{index}": {"category": category, "category_idx": 0}
            for index, category in enumerate(entry["registered_order"])
        }
    if rule == "digit_count":
        count = parameters.get("digit_count")
        if type(count) is not int or str(count) not in entry["count_words"]:
            raise InstructionError("instruction_digit_count_unsupported")
        return {
            f"contract_digit_{index}": {
                "category": entry["digit_category"],
                "category_idx": index,
            }
            for index in range(count)
        }
    if rule == "category_baskets":
        categories = parameters.get("basket_categories")
        if type(categories) is not dict or set(categories) != set(
            entry["basket_label_prefixes"]
        ):
            raise InstructionError("instruction_basket_categories_missing")
        if any(type(value) is not str or not value for value in categories.values()):
            raise InstructionError("instruction_basket_category_invalid")
        return {
            prefix + "_contract": {"category": categories[side], "category_idx": 0}
            for side, prefix in entry["basket_label_prefixes"].items()
        }
    if rule == "group_order":
        groups = parameters.get("groups")
        if type(groups) is not list or len(groups) != len(entry["registered_order"]):
            raise InstructionError("instruction_groups_missing")
        objects = {}
        for group_index, group in enumerate(groups):
            if (
                type(group) is not dict
                or type(group.get("count")) is not int
                or group["count"] not in entry["registered_order"]
                or type(group.get("category_idx")) is not int
                or str(group["category_idx"]) not in entry["shape_by_category_idx"]
            ):
                raise InstructionError("instruction_group_invalid")
            for index in range(group["count"]):
                objects[f"contract_group_{group_index}_{index}"] = {
                    "category": entry["piece_category"],
                    "category_idx": group["category_idx"],
                }
        return objects
    if rule in {"native", "fixed"}:
        return {}
    raise InstructionError("instruction_rule_outside_native16_scope")


def verify_instruction(result, receipt, task_name, objects=None):
    """Return qualification reasons; an empty list means a bound v2 contract.

    This is a source-evidence qualification, not candidate scoring. Its caller
    must retain failed qualifications as unresolved fixed-denominator slots.
    """
    if type(receipt) is not dict:
        return ["instruction_normalization_receipt_missing"]
    if type(result) is not dict or not finite_json(receipt):
        return ["instruction_normalization_artifact_invalid"]
    record = result.get("instruction")
    if type(record) is not dict or record.get("registered") is not True:
        return ["instruction_not_registered_v2"]
    try:
        raw = TABLE_PATH.read_bytes()
        if hashlib.sha256(raw).hexdigest() != TABLE_SHA256:
            return ["instruction_current_table_not_supported"]
        table = json.loads(raw)
        if (
            table.get("schema") != "agentbench.task-instructions.v2"
            or table.get("version") != TABLE_VERSION
            or task_name == "pour_by_language"
            or task_name not in table["tasks"]
        ):
            return ["instruction_task_or_table_not_supported"]
        entry = table["tasks"][task_name]
    except (OSError, ValueError, KeyError, TypeError):
        return ["instruction_current_table_unavailable"]
    reasons = []
    episode_id = result.get("episode_id")
    if (
        type(episode_id) is not str
        or not episode_id
        or result.get("task_name") != task_name
        or receipt.get("schema") != "agentbench.instruction-normalization.v2"
        or receipt.get("episode_id") != episode_id
        or receipt.get("task_name") != task_name
        or type(receipt.get("first_native_step_id")) is not int
        or receipt.get("first_native_step_id") != 0
    ):
        reasons.append("instruction_receipt_identity_mismatch")
    if (
        receipt.get("table_sha256") != TABLE_SHA256
        or receipt.get("table_version") != TABLE_VERSION
        or record.get("table_sha256") != TABLE_SHA256
        or record.get("table_version") != TABLE_VERSION
        or receipt.get("native_source_sha256") != entry["source_sha256"]
        or receipt.get("rule") != entry["rule"]
    ):
        reasons.append("instruction_receipt_version_or_source_mismatch")
    original, public = receipt.get("original_instruction"), receipt.get(
        "model_instruction"
    )
    if (
        type(original) is not str
        or not original
        or type(public) is not str
        or not public
    ):
        reasons.append("instruction_receipt_text_missing")
    else:
        if (
            receipt.get("original_instruction_sha256")
            != hashlib.sha256(original.encode()).hexdigest()
            or receipt.get("model_instruction_sha256")
            != hashlib.sha256(public.encode()).hexdigest()
        ):
            reasons.append("instruction_receipt_text_checksum_mismatch")
        if type(receipt.get("changed")) is not bool or receipt["changed"] != (
            original != public
        ):
            reasons.append("instruction_receipt_changed_flag_mismatch")
    bindings = {
        "model_facing": "model_instruction",
        "native": "original_instruction",
        "changed": "changed",
        "rule": "rule",
        "parameters": "parameters",
        "table_version": "table_version",
        "table_sha256": "table_sha256",
    }
    if any(
        key not in record
        or source not in receipt
        or not same_json(record[key], receipt[source])
        for key, source in bindings.items()
    ):
        reasons.append("instruction_result_receipt_binding_mismatch")
    parameters = receipt.get("parameters")
    if type(parameters) is not dict:
        reasons.append("instruction_parameters_invalid")
    elif type(original) is str and type(public) is str:
        try:
            if objects is None:
                render_objects = _receipt_render_objects(entry, parameters)
            elif type(objects) is dict and all(
                type(value) is dict for value in objects.values()
            ):
                render_objects = objects
            else:
                raise InstructionError("instruction_layout_objects_invalid")
            expected = model_instruction(task_name, render_objects, table)
            check_native(task_name, original, render_objects, table)
            if public != expected["text"] or not same_json(
                parameters, expected["parameters"]
            ):
                reasons.append("instruction_registered_text_or_parameters_mismatch")
        except (InstructionError, ValueError, KeyError, TypeError, IndexError):
            reasons.append("instruction_registered_layout_or_native_text_mismatch")
    return sorted(set(reasons))
