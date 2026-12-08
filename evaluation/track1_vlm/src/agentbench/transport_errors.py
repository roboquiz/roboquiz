"""Bounded HTTP failure diagnostics without provider text or credentials.

This module performs no I/O and cannot retry, change a model request, or change
the transport's primary ``http_<status>`` failure. Its fixed secondary labels
help explain a rejection; an unrecognized response stays ``http_generic``.
"""

from __future__ import annotations

import hashlib
import json
import re


HTTP_ERROR_BODY_LIMIT = 64 * 1024
SCHEMA = "agentbench.http-error-summary.v1"
ERROR_TYPES = frozenset(
    {
        "BadRequestError",
        "AuthenticationError",
        "PermissionDeniedError",
        "NotFoundError",
        "RateLimitError",
        "InternalServerError",
        "invalid_request_error",
        "authentication_error",
        "permission_error",
        "rate_limit_error",
        "server_error",
        "validation_error",
    }
)
ERROR_CODES = frozenset(
    {
        "invalid_request_error",
        "invalid_api_key",
        "context_length_exceeded",
        "image_capacity_exceeded",
        "too_many_images",
        "unsupported_parameter",
        "invalid_tool_schema",
        "model_not_found",
        "rate_limit_exceeded",
        "insufficient_quota",
    }
)
ERROR_PARAMETERS = frozenset(
    {
        "model",
        "messages",
        "tools",
        "tool_choice",
        "parallel_tool_calls",
        "max_tokens",
        "max_completion_tokens",
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "presence_penalty",
        "frequency_penalty",
        "repetition_penalty",
        "seed",
        "reasoning_effort",
        "response_format",
        "chat_template_kwargs",
        "stream",
        "stop",
    }
)
_HTTP_PROVIDER_CODES = frozenset(
    {400, 401, 403, 404, 408, 413, 422, 429, 500, 502, 503, 504}
)
_TOOL_PARSER_REQUIRED = re.compile(
    r'^tool_choice="(?:required|[^"\r\n]{1,128})" requires '
    r"--tool-call-parser to be set$"
)
_CONTEXT_PREFIX = re.compile(
    r"^(?:This model's|The model's|The requested model's) "
    r"maximum context length is\b",
    re.IGNORECASE,
)
_IMAGE_LIMIT_PREFIX = re.compile(
    r"^(?:Too many images\b|At most \d+ images?\b|"
    r"The number of images .* exceeds\b)",
    re.IGNORECASE,
)


def _safe_enum(value, permitted):
    return value if isinstance(value, str) and value in permitted else None


def _error_fields(parsed):
    """Use provider text transiently; return only fixed shape and field sources."""
    if not isinstance(parsed, dict):
        return "json_other", {}
    error = parsed.get("error")
    if isinstance(error, dict):
        return "json_error_object", error
    if isinstance(error, str):
        return "json_error_string", {"message": error}
    if isinstance(parsed.get("detail"), list):
        # FastAPI details may echo the input; never retain or serialize them.
        return "json_validation_details", {"type": "validation_error"}
    if isinstance(parsed.get("detail"), str):
        return "json_detail", {"message": parsed["detail"]}
    if isinstance(parsed.get("message"), str) and any(
        key in parsed for key in ("type", "code", "param")
    ):
        return "json_error_flat", parsed
    return "json_other", {}


def _secondary_detail(status_code, error, body_format):
    message = error.get("message")
    message = message if isinstance(message, str) else ""
    code = _safe_enum(error.get("code"), ERROR_CODES)
    if _TOOL_PARSER_REQUIRED.fullmatch(message) or message == (
        '"auto" tool choice requires '
        "--enable-auto-tool-choice and --tool-call-parser to be set"
    ):
        return "tool_parser_required"
    if code == "context_length_exceeded" or _CONTEXT_PREFIX.match(message):
        return "context_length_exceeded"
    if code in (
        "image_capacity_exceeded",
        "too_many_images",
    ) or _IMAGE_LIMIT_PREFIX.match(message):
        return "image_capacity_exceeded"
    if code == "unsupported_parameter" or message.lower().startswith(
        "unsupported parameter:"
    ):
        return "unsupported_generation_parameter"
    if code == "invalid_tool_schema":
        return "invalid_tool_schema"
    if body_format == "json_validation_details":
        return "request_validation_failed"
    if status_code == 401 or code == "invalid_api_key":
        return "authentication_rejected"
    if status_code == 403:
        return "permission_rejected"
    if status_code == 429 or code in ("rate_limit_exceeded", "insufficient_quota"):
        return "rate_limit_rejected"
    if code == "model_not_found":
        return "model_not_found"
    if status_code >= 500:
        return "upstream_server_error"
    return "http_generic"


def summarize_http_error(
    status_code: int, body: bytes | None, *, body_truncated: bool = False
) -> dict:
    """Summarize one already-read response using safe enums, counts, and a hash.

    Callers should read an HTTPError once, at most ``HTTP_ERROR_BODY_LIMIT + 1``
    bytes, close it, and preserve their original failure category. ``None``
    means body reading failed. A truncated hash identifies only the captured
    prefix. No message, arbitrary provider string, header, or prompt is returned.
    """
    if type(status_code) is not int or not 100 <= status_code <= 599:
        raise ValueError("HTTP status must be an integer in the HTTP status range")
    if body is not None and not isinstance(body, bytes):
        raise TypeError("HTTP error body must be bytes or absent")
    if type(body_truncated) is not bool:
        raise TypeError("HTTP body truncation indicator must be boolean")
    prefix = body[:HTTP_ERROR_BODY_LIMIT] if body is not None else None
    truncated = body_truncated or (
        body is not None and len(body) > HTTP_ERROR_BODY_LIMIT
    )
    error = {}
    if prefix is None:
        body_format = "unavailable"
    elif not prefix:
        body_format = "empty"
    else:
        try:
            parsed = json.loads(prefix)
        except (ValueError, UnicodeError, RecursionError):
            body_format = "non_json"
        else:
            body_format, error = _error_fields(parsed)
    code = _safe_enum(error.get("code"), ERROR_CODES)
    if type(error.get("code")) is int and error["code"] in _HTTP_PROVIDER_CODES:
        code = "http_" + str(error["code"])
    return dict(
        schema=SCHEMA,
        http_status=status_code,
        detail_secondary=_secondary_detail(status_code, error, body_format),
        body_format=body_format,
        body_prefix_bytes=len(prefix) if prefix is not None else 0,
        body_prefix_sha256=(
            hashlib.sha256(prefix).hexdigest() if prefix is not None else None
        ),
        body_truncated=truncated,
        error_type=_safe_enum(error.get("type"), ERROR_TYPES),
        error_code=code,
        error_parameter=_safe_enum(error.get("param"), ERROR_PARAMETERS),
    )
