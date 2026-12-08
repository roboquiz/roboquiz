"""Shared function-call envelope rules, without dispatch or model planning.

Stateful tools remain one call per response. A model may request up to three
``view_image`` calls together; the existing worker dispatches the complete pack
in its original order. Scoped filesystem authorization remains in that worker's
unchanged image handler. Validation here never resolves paths or executes tools.
"""

from __future__ import annotations

import json
import math
from collections.abc import Collection
from typing import Any


TOOL_CONTRACT_REVISION = "agentbench.serial-actions-readonly-views.v1"
MAX_READONLY_VIEW_CALLS = 3


class ToolContractError(ValueError):
    """Reject a complete provider response before any handler runs."""

    category = "serial_tool_contract_violation"

    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(f"{self.category}: {reason}")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON object key")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError("Nonfinite JSON constant")


def _finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Nonfinite JSON number")
    return number


def _text(value):
    return isinstance(value, str) and bool(value.strip()) and "\x00" not in value


def validate_tool_calls(
    calls: Any,
    *,
    declared_tool_names: Collection[str] | None = None,
    seen_call_ids: Collection[str] = (),
) -> list[dict[str, Any]]:
    """Validate an entire tool pack and return the exact original list.

    Only two or three pure ``view_image`` requests may share a response. Every
    call must have a unique provider ID and unambiguous JSON-object arguments.
    If supplied, ``declared_tool_names`` restricts calls to the request's tools
    and ``seen_call_ids`` rejects previously dispatched identities. Neither
    collection is mutated. Single-tool argument schemas and all file privileges
    remain authoritative in the existing handlers.

    Callers must run this function before entering any handler dispatch loop.
    It does not select a useful subset, split a pack, repair arguments, or infer
    the model's next action.
    """
    if not isinstance(calls, list) or not calls:
        raise ToolContractError("tool_calls_must_be_nonempty_list")
    if len(calls) > MAX_READONLY_VIEW_CALLS:
        raise ToolContractError("too_many_tool_calls")

    current_ids = set()
    multiple = len(calls) > 1
    for call in calls:
        if (
            not isinstance(call, dict)
            or call.get("type") != "function"
            or not _text(call.get("id"))
            or not isinstance(call.get("function"), dict)
        ):
            raise ToolContractError("malformed_tool_call")
        identifier = call["id"]
        function = call["function"]
        name, raw = function.get("name"), function.get("arguments")
        if not _text(name) or not isinstance(raw, str):
            raise ToolContractError("malformed_tool_call")
        if identifier in current_ids or identifier in seen_call_ids:
            raise ToolContractError("duplicate_tool_call_id")
        current_ids.add(identifier)
        if declared_tool_names is not None and name not in declared_tool_names:
            raise ToolContractError("undeclared_tool")
        if multiple and name != "view_image":
            raise ToolContractError("multiple_calls_require_view_image_only")
        try:
            arguments = json.loads(
                raw,
                object_pairs_hook=_unique_object,
                parse_constant=_reject_constant,
                parse_float=_finite_float,
            )
        except (ValueError, RecursionError):
            raise ToolContractError("arguments_must_be_json_object") from None
        if not isinstance(arguments, dict):
            raise ToolContractError("arguments_must_be_json_object")
        if name == "view_image" and (
            set(arguments) != {"path"} or not _text(arguments["path"])
        ):
            raise ToolContractError("view_image_requires_exact_path_argument")
    return calls
