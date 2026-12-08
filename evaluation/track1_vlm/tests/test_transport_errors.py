import hashlib
import json

import pytest

from agentbench.transport_errors import HTTP_ERROR_BODY_LIMIT, summarize_http_error


def error_body(message, **fields):
    return json.dumps({"error": {"message": message, **fields}}).encode()


def test_installed_vllm_required_tool_parser_error_has_fixed_secondary_detail():
    body = error_body(
        'tool_choice="required" requires --tool-call-parser to be set',
        type="BadRequestError",
        code=400,
        param="tool_choice",
    )
    summary = summarize_http_error(400, body)
    assert summary == dict(
        schema="agentbench.http-error-summary.v1",
        http_status=400,
        detail_secondary="tool_parser_required",
        body_format="json_error_object",
        body_prefix_bytes=len(body),
        body_prefix_sha256=hashlib.sha256(body).hexdigest(),
        body_truncated=False,
        error_type="BadRequestError",
        error_code="http_400",
        error_parameter="tool_choice",
    )
    assert "category" not in summary


def test_auto_tools_missing_flags_and_flat_vllm_shape_are_supported():
    body = json.dumps(
        dict(
            message='"auto" tool choice requires --enable-auto-tool-choice and --tool-call-parser to be set',
            type="BadRequestError",
            code=400,
        )
    ).encode()
    summary = summarize_http_error(400, body)
    assert summary["detail_secondary"] == "tool_parser_required"
    assert summary["body_format"] == "json_error_flat"


@pytest.mark.parametrize(
    "message,code,expected",
    [
        (
            "This model's maximum context length is 32768 tokens.",
            None,
            "context_length_exceeded",
        ),
        ("opaque", "context_length_exceeded", "context_length_exceeded"),
        ("At most 3 images may be provided.", None, "image_capacity_exceeded"),
        ("opaque", "too_many_images", "image_capacity_exceeded"),
        ("Unsupported parameter: top_k", None, "unsupported_generation_parameter"),
        ("opaque", "unsupported_parameter", "unsupported_generation_parameter"),
        ("opaque", "invalid_tool_schema", "invalid_tool_schema"),
        ("opaque", "model_not_found", "model_not_found"),
        ("opaque", None, "http_generic"),
    ],
)
def test_recognized_diagnostics_are_fixed_enumerations(message, code, expected):
    summary = summarize_http_error(400, error_body(message, code=code))
    assert summary["detail_secondary"] == expected


@pytest.mark.parametrize(
    "status,expected",
    [
        (401, "authentication_rejected"),
        (403, "permission_rejected"),
        (429, "rate_limit_rejected"),
        (503, "upstream_server_error"),
        (400, "http_generic"),
        (413, "http_generic"),
    ],
)
def test_status_without_provider_evidence_does_not_guess_validation_cause(
    status, expected
):
    summary = summarize_http_error(status, b"<html>error</html>")
    assert summary["detail_secondary"] == expected
    assert summary["body_format"] == "non_json"
    assert "inference_started" not in summary
    assert "retry" not in summary


def test_provider_secrets_and_input_echoes_are_never_serialized():
    secret = "private-key-and-prompt-0123456789"
    body = error_body(
        secret,
        type=secret,
        code=secret,
        param=secret,
        headers={"Authorization": "Bearer " + secret},
        messages=[{"content": secret}],
        input={"reference": secret},
    )
    summary = summarize_http_error(400, body)
    serialized = json.dumps(summary)
    assert secret not in serialized
    assert summary["error_type"] is None
    assert summary["error_code"] is None
    assert summary["error_parameter"] is None
    assert set(summary) == {
        "schema",
        "http_status",
        "detail_secondary",
        "body_format",
        "body_prefix_bytes",
        "body_prefix_sha256",
        "body_truncated",
        "error_type",
        "error_code",
        "error_parameter",
    }


def test_diagnostic_can_classify_message_without_retaining_its_private_suffix():
    secret = "raw-prompt-must-not-appear"
    summary = summarize_http_error(
        400,
        error_body("This model's maximum context length is 32 tokens. " + secret),
    )
    assert summary["detail_secondary"] == "context_length_exceeded"
    assert secret not in json.dumps(summary)


def test_fastapi_validation_details_do_not_leak_arbitrary_input_or_location():
    secret = "private-prompt-and-field"
    body = json.dumps(
        {"detail": [{"loc": ["body", secret], "msg": secret, "input": secret}]}
    ).encode()
    summary = summarize_http_error(422, body)
    assert summary["body_format"] == "json_validation_details"
    assert summary["detail_secondary"] == "request_validation_failed"
    assert summary["error_type"] == "validation_error"
    assert secret not in json.dumps(summary)


@pytest.mark.parametrize("body", [b"", b"{broken", b"\xff", b"[]", b"null"])
def test_empty_invalid_and_non_error_json_responses_remain_safe(body):
    summary = summarize_http_error(400, body)
    assert summary["detail_secondary"] == "http_generic"
    assert summary["body_prefix_sha256"] == hashlib.sha256(body).hexdigest()


def test_body_read_failure_is_distinct_from_empty_response():
    unavailable = summarize_http_error(400, None)
    empty = summarize_http_error(400, b"")
    assert unavailable["body_format"] == "unavailable"
    assert unavailable["body_prefix_sha256"] is None
    assert empty["body_format"] == "empty"
    assert empty["body_prefix_sha256"] is not None


def test_body_limit_and_prefix_hash_cannot_claim_a_complete_response():
    body = b"x" * (HTTP_ERROR_BODY_LIMIT + 2000)
    summary = summarize_http_error(400, body)
    assert summary["body_truncated"] is True
    assert summary["body_prefix_bytes"] == HTTP_ERROR_BODY_LIMIT
    assert (
        summary["body_prefix_sha256"]
        == hashlib.sha256(body[:HTTP_ERROR_BODY_LIMIT]).hexdigest()
    )
    assert summary["detail_secondary"] == "http_generic"
    short_prefix = summarize_http_error(400, b"captured prefix", body_truncated=True)
    assert short_prefix["body_truncated"] is True


def test_deep_json_and_unhashable_error_fields_cannot_break_summary():
    deep = ("[" * 1200 + "0" + "]" * 1200).encode()
    assert summarize_http_error(400, deep)["body_format"] in {"non_json", "json_other"}
    body = error_body("opaque", type={}, code=[], param={"secret": "value"})
    summary = summarize_http_error(400, body)
    assert all(
        summary[k] is None for k in ("error_type", "error_code", "error_parameter")
    )


@pytest.mark.parametrize("status", [True, "400", 0, 600])
def test_invalid_status_metadata_is_rejected_without_echoing_values(status):
    with pytest.raises(ValueError, match="HTTP status"):
        summarize_http_error(status, b"")


def test_function_has_no_text_body_or_truthy_truncation_escape_hatch():
    with pytest.raises(TypeError, match="bytes"):
        summarize_http_error(400, "private text")
    with pytest.raises(TypeError, match="boolean"):
        summarize_http_error(400, b"", body_truncated="private truthy text")
