"""Frozen, one-shot deferred process inference and separate score derivatives.

No simulator is imported. A campaign freezes sealed question bundles; each
request is durably dispatched before the existing gateway may call a model.
An uncertain dispatch is terminal infrastructure missing, never a retry.
"""

from __future__ import annotations

import base64
import copy
import fcntl
import hashlib
import io
import json
import math
from pathlib import Path
import re

from PIL import Image

from .gateway import (
    GENERATION_FIELDS,
    GatewayChatTransport,
    GatewayFailure,
    generation_parameters,
)
from .process_questions import (
    PROTOCOL_SHA256,
    ProcessContractError,
    build_c2_question,
    build_c3a_question,
    build_c3b_question,
    score_c2,
    score_c3a,
    score_c3b,
)
from .process_identity import (
    ProcessIdentityInvalid,
    ProcessIdentityVerifier,
    VERSION_FIELDS,
)
from .storage import (
    encoded,
    file_sha,
    fingerprint,
    read_json as _read_json,
    seal_directory,
    utc,
    verify_directory as _verify_directory,
    write_bytes_new,
    write_new,
)


CAMPAIGN_SCHEMA = "agentbench.process-inference-campaign.v1"
ANSWER_SCHEMA = "agentbench.process-first-response.v1"
SCORE_SCHEMA = "agentbench.process-campaign-score.v1"
CONFIG_FIELDS = (
    GENERATION_FIELDS
    | VERSION_FIELDS
    | {
        "provider",
        "model",
        "endpoint",
        "allow_private_http",
        "response_transport",
        "accepted_response_models",
        "account_lock",
        "key_env",
        "credential_label",
        "timeout_seconds",
        "min_start_interval_seconds",
        "retry_count",
        "generation",
        "extra_body",
    }
)
FAILURE_REASONS = {
    "request_size",
    "transport_failure",
    "response_too_large",
    "credential_echo",
    "invalid_json",
    "provider_error",
    "model_identity_mismatch",
    "missing_choices",
    "serial_tool_contract_violation",
    "malformed_response",
    "nontext_answer",
    "sensitive_answer",
    "request_wire_mismatch",
    "response_wire_evidence_missing",
    "unexpected_transport_failure",
    "completion_outcome_uncertain",
    "rollout_model_identity_mismatch",
}
USAGE_FIELDS = {"prompt_tokens", "completion_tokens", "total_tokens"}
METRICS = {"C2": "StageAcc", "C3A": "NextAcc", "C3B": "SSCS"}


class ProcessCampaignInvalid(ValueError):
    category = "process_campaign_invalid"


def _fail(reason):
    raise ProcessCampaignInvalid(reason)


def read_json(path):
    try:
        return _read_json(path)
    except (OSError, ValueError, TypeError):
        _fail("campaign_evidence_json_missing_or_invalid")


def verify_directory(root):
    try:
        return _verify_directory(root)
    except (OSError, ValueError, TypeError, KeyError):
        _fail("sealed_campaign_evidence_invalid")


def _json(value):
    try:
        encoded(value)
    except (ValueError, TypeError, RecursionError):
        _fail("finite_json_required")


def _digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _config(config):
    if not isinstance(config, dict) or set(config) - CONFIG_FIELDS:
        _fail("explicit_credential_free_model_config_required")
    required = {
        "provider",
        "model",
        "endpoint",
        "accepted_response_models",
        "account_lock",
    }
    if not required <= set(config) or config.get("provider") not in (
        "gateway-chat-completions",
        "local-openai",
    ):
        _fail("explicit_model_identity_endpoint_and_aliases_required")
    if any(
        not isinstance(config[field], str) or not config[field]
        for field in ("model", "endpoint", "account_lock")
    ):
        _fail("explicit_model_identity_endpoint_and_aliases_required")
    aliases = config["accepted_response_models"]
    if (
        not isinstance(aliases, list)
        or not aliases
        or any(not isinstance(value, str) or not value for value in aliases)
        or len(set(aliases)) != len(aliases)
    ):
        _fail("explicit_unique_response_alias_list_required")
    if any(
        not isinstance(config[key], str) or not config[key]
        for key in VERSION_FIELDS
        if key in config
    ):
        _fail("explicit_model_version_invalid")
    if config.get("retry_count", 0) != 0:
        _fail("automatic_retries_forbidden")
    for key, default, strictly_positive in (
        ("timeout_seconds", 600, True),
        ("min_start_interval_seconds", 5, False),
    ):
        value = config.get(key, default)
        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or value < 0
            or strictly_positive
            and value == 0
        ):
            _fail("invalid_transport_timing")
    try:
        generation_parameters(config)
        # Constructor validates endpoint/aliases without opening sockets or a
        # lock. The placeholder is used only for free configuration validation.
        GatewayChatTransport(
            config,
            (
                None
                if config["provider"] == "local-openai"
                else "configuration-validation-only"
            ),
        )
    except (ValueError, KeyError, TypeError):
        _fail("invalid_gateway_configuration")
    _json(config)
    return copy.deepcopy(config)


def _question(question):
    """Rebuild the public contract; no unknown field survives this boundary."""
    try:
        kind = question["question_type"]
        common = (question["public_evidence"], question["checkpoint_id"])
        if kind == "C2":
            rebuilt = build_c2_question(*common, question["stage_definitions"])
        elif kind == "C3A":
            rebuilt = build_c3a_question(
                *common,
                question["candidate_actions"],
                public_objects=question.get("public_objects"),
            )
        elif kind == "C3B":
            rebuilt = build_c3b_question(
                *common, question["operators"], question["public_objects"]
            )
        else:
            _fail("unsupported_process_question")
        if question != rebuilt:
            _fail("public_question_contract_mismatch")
    except (KeyError, TypeError, ProcessContractError):
        _fail("public_question_contract_mismatch")
    return rebuilt


def _image(public_root, descriptor):
    root = Path(public_root).resolve(strict=True)
    try:
        path = (root / descriptor["path"]).resolve(strict=True)
        if not path.is_relative_to(root) or path.suffix.lower() != ".png":
            _fail("public_image_path_invalid")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != descriptor["sha256"]:
            _fail("public_image_checksum_mismatch")
        with Image.open(io.BytesIO(data)) as image:
            if image.format != "PNG":
                _fail("public_png_required")
            image.verify()
    except (OSError, ValueError, KeyError):
        _fail("public_image_invalid")
    return data


def messages_for_process(question, public_root) -> list[dict]:
    """A fresh observer gets only the rebuilt question and cutoff-safe PNGs."""
    question = _question(question)
    content = [
        {
            "type": "text",
            "text": json.dumps(
                question,
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
                separators=(",", ":"),
            ),
        }
    ]
    for frame in question["public_evidence"]["frames"]:
        for image in frame["images"]:
            data = _image(public_root, image)
            content.extend(
                [
                    {
                        "type": "text",
                        "text": f"Observed step {frame['step_id']}, camera {image['camera']}:",
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/png;base64,"
                            + base64.b64encode(data).decode()
                        },
                    },
                ]
            )
    return [
        {
            "role": "system",
            "content": "You are an independent visual observer of the supplied trajectory prefix. Answer only the current question in English. Use only these images and public information through the cutoff. Do not use tools. Return exactly one JSON object following the supplied answer schema and response contract.",
        },
        {"role": "user", "content": content},
    ]


MAX_PROCESS_REQUEST_BYTES = 60_000_000


def prepare_process_request(question, public_root, config, *, transport=None):
    """Prepare the exact public wire without a completion or account lock.

    Release validation, whole-campaign preflight and dispatch use this same
    serializer. An external gateway's validation placeholder never enters the
    payload and is never used for an HTTP request.
    """
    if transport is None:
        transport = GatewayChatTransport(
            config,
            (
                None
                if config["provider"] == "local-openai"
                else "configuration-validation-only"
            ),
        )
    if hasattr(transport, "config") and transport.config != config:
        _fail("transport_model_config_mismatch")
    body = {
        "model": config["model"],
        "messages": messages_for_process(question, public_root),
        "stream": False,
    }
    prepared = transport.prepare_payload(copy.deepcopy(body))
    if (
        not isinstance(prepared, dict)
        or set(prepared) - ({"model", "messages", "stream"} | GENERATION_FIELDS)
        or prepared.get("model") != config["model"]
        or prepared.get("messages") != body["messages"]
        or prepared.get("stream") is not False
    ):
        _fail("prepared_request_public_contract_changed")
    wire = json.dumps(
        prepared, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode()
    if len(wire) > MAX_PROCESS_REQUEST_BYTES:
        _fail("public_request_exceeds_gateway_size_limit")
    return prepared, wire


def _matches(value, schema):
    """The closed parameter-schema subset accepted by process_questions."""

    def equal(a, b):
        if isinstance(a, bool) or isinstance(b, bool):
            return type(a) is type(b) and a == b
        if isinstance(a, dict) and isinstance(b, dict):
            return set(a) == set(b) and all(equal(a[key], b[key]) for key in a)
        if isinstance(a, list) and isinstance(b, list):
            return len(a) == len(b) and all(
                equal(left, right) for left, right in zip(a, b)
            )
        return (
            type(a) is type(b)
            and a == b
            or type(a) in (int, float)
            and type(b) in (int, float)
            and a == b
        )

    if "const" in schema and not equal(value, schema["const"]):
        return False
    if "enum" in schema and not any(equal(value, v) for v in schema["enum"]):
        return False
    for alternative, required_count in (("oneOf", 1), ("anyOf", None)):
        if alternative in schema:
            count = sum(_matches(value, part) for part in schema[alternative])
            invalid = (
                count != required_count if required_count is not None else count == 0
            )
            if invalid:
                return False
    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        valid = {
            "null": value is None,
            "boolean": type(value) is bool,
            "integer": type(value) is int
            or type(value) is float
            and value.is_integer(),
            "number": type(value) in (int, float),
            "string": isinstance(value, str),
            "array": isinstance(value, list),
            "object": isinstance(value, dict),
        }
        if not any(valid[t] for t in types):
            return False
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        if not set(schema.get("required", [])) <= set(value):
            return False
        if schema.get("additionalProperties") is False and set(value) - set(properties):
            return False
        if any(
            not _matches(v, properties[k]) for k, v in value.items() if k in properties
        ):
            return False
    if isinstance(value, list):
        if len(value) < schema.get("minItems", 0) or len(value) > schema.get(
            "maxItems", len(value)
        ):
            return False
        if "items" in schema and any(not _matches(v, schema["items"]) for v in value):
            return False
    if type(value) in (float, int) and not schema.get(
        "minimum", value
    ) <= value <= schema.get("maximum", value):
        return False
    return True


def _reference(question, reference):
    if (
        not isinstance(reference, dict)
        or reference.get("question_type") != question["question_type"]
    ):
        _fail("private_reference_question_type_mismatch")
    _json(reference)
    eligible = reference.get("eligibility", {"status": "eligible", "reason": None})
    if (
        not isinstance(eligible, dict)
        or eligible.get("status") not in ("eligible", "ineligible")
        or type(reference.get("reached", True)) is not bool
    ):
        _fail("reference_eligibility_invalid")
    try:
        kind = question["question_type"]
        if kind == "C2":
            ids = [stage["stage_id"] for stage in question["stage_definitions"]]
            if reference["stage_ids"] != ids:
                _fail("reference_stage_vocabulary_mismatch")
            score_c2("", reference["correct_stage_id"], ids)
        elif kind == "C3A":
            score_c3a("", reference["legal_action_ids"])
        else:
            score_c3b(
                "",
                reference["references"],
                partial_credit=reference.get("partial_credit", []),
            )
            operators = {row["skill"]: row for row in question["operators"]}
            objects = {row["object_id"] for row in question["public_objects"]}
            for action in reference["references"]:
                operator = operators.get(action["skill"])
                if operator is None or not _matches(
                    action["parameter"], operator["parameter_schema"]
                ):
                    _fail("reference_action_outside_public_operator_schema")
                if (
                    operator["object_mode"] == "none"
                    and action["object"] is not None
                    or operator["object_mode"] == "required"
                    and action["object"] not in objects
                ):
                    _fail("reference_object_outside_public_vocabulary")
    except (KeyError, TypeError, ProcessContractError):
        _fail("private_reference_invalid")
    return eligible["status"] == "eligible", reference.get("reached", True)


def _probe(root):
    try:
        root = Path(root).resolve(strict=True)
        verify_directory(root)
        question = _question(read_json(root / "public/question.json"))
        reference = read_json(root / "private/reference.json")
        source = read_json(root / "private/source.json")
        eligible, reached = _reference(question, reference)
        prefix = question["public_evidence"]
        if (
            source.get("task_name") != prefix["task_name"]
            or source.get("episode_id") != prefix["episode_id"]
            or type(source.get("layout_id")) is not int
            or source["layout_id"] < 0
        ):
            _fail("probe_source_identity_invalid")
        if source.get("cutoff_step", prefix["cutoff_step"]) != prefix["cutoff_step"]:
            _fail("probe_source_cutoff_mismatch")
        for frame in prefix["frames"]:
            for image in frame["images"]:
                _image(root / "public", image)
        descriptor = {
            "root": str(root),
            "manifest_sha256": file_sha(root / "EVIDENCE_MANIFEST.json"),
            "question_sha256": file_sha(root / "public/question.json"),
            "reference_sha256": file_sha(root / "private/reference.json"),
            "source_sha256": file_sha(root / "private/source.json"),
            "public_input_sha256": question["public_input_sha256"],
            "question_type": question["question_type"],
            "checkpoint_id": question["checkpoint_id"],
            "task_name": prefix["task_name"],
            "layout_id": source["layout_id"],
            "episode_id": prefix["episode_id"],
            "eligible": eligible,
            "reached": reached,
        }
        descriptor["job_id"] = fingerprint(
            {
                "manifest_sha256": descriptor["manifest_sha256"],
                "public_input_sha256": descriptor["public_input_sha256"],
            }
        )
        return descriptor
    except (OSError, ValueError, TypeError, KeyError) as error:
        if isinstance(error, ProcessCampaignInvalid):
            raise
        _fail("sealed_probe_invalid")


def _implementation():
    root = Path(__file__).parent
    return {
        name: file_sha(root / name)
        for name in (
            "process_campaign.py",
            "process_identity.py",
            "process_questions.py",
            "gateway.py",
            "providers.py",
            "storage.py",
            "calls.py",
            "transport_errors.py",
            "process_release.py",
            "process_probes.py",
            "process_semantics.py",
            "data/process_tasks.v1.json",
        )
    }


def _selection_inventory(value, probes):
    if value is None:
        return None
    try:
        from .process_release import process_inventory

        if not isinstance(value, dict) or not isinstance(value.get("probe_sets"), list):
            _fail("selection_inventory_contract_invalid")
        verified = process_inventory([row["root"] for row in value["probe_sets"]])
        if verified != value or set(verified["probe_roots"]) != {
            row["root"] for row in probes
        }:
            _fail("selection_inventory_or_probe_roots_changed")
        _json(verified)
        return copy.deepcopy(verified)
    except (OSError, ValueError, KeyError, TypeError) as error:
        if isinstance(error, ProcessCampaignInvalid):
            raise
        _fail("selection_inventory_contract_invalid")


def _failure(reason, **extra):
    return {
        "schema": ANSWER_SCHEMA,
        "status": "infrastructure_missing",
        "answer_text": None,
        "reason": reason,
        "response_id": None,
        "response_model": None,
        "usage": {},
        "raw_response_public": None,
        "raw_response_policy": "public_final_fields_only",
        **extra,
    }


def _response(obj, evidence, config, request_sha, credential):
    if not isinstance(evidence, dict) or evidence.get("payload_sha256") != request_sha:
        return _failure("request_wire_mismatch")
    if (
        not _digest(evidence.get("response_sha256"))
        or evidence.get("transport_attempts") != 1
    ):
        return _failure("response_wire_evidence_missing", transport=evidence)
    if (
        not isinstance(obj, dict)
        or obj.get("model") not in config["accepted_response_models"]
    ):
        return _failure("model_identity_mismatch", transport=evidence)
    if credential and credential in json.dumps(obj, ensure_ascii=False):
        return _failure("credential_echo")
    try:
        choices = obj["choices"]
        if (
            not isinstance(choices, list)
            or len(choices) != 1
            or not isinstance(choices[0], dict)
        ):
            raise ValueError()
        choice = choices[0]
        message = choice["message"]
        if (
            not isinstance(message, dict)
            or message.get("role", "assistant") != "assistant"
        ):
            raise ValueError()
        content = message.get("content")
        violation = None
        if message.get("tool_calls") or message.get("function_call"):
            content, violation = "", "unexpected_tool_call"
        elif not isinstance(content, str):
            content, violation = "", "missing_or_nontext_final_content"
        content = re.sub(
            r"<think\b[^>]*>.*?</think\s*>", "", content, flags=re.S | re.I
        ).strip()
        if re.search(r"(?i)</?think\b", content):
            content, violation = "", "unclosed_reasoning"
        elif re.search(
            r'(?i)</?(?:tool_call|function_call)\b|"(?:tool_calls|function_call)"\s*:',
            content,
        ):
            content, violation = "", "unexpected_text_tool_call"
        elif re.search(r"(?i)data:image/|sk-[A-Za-z0-9_-]{12,}", content):
            return _failure("sensitive_answer", transport=evidence)
        usage = obj.get("usage") or {}
        if not isinstance(usage, dict):
            raise ValueError()
        usage = {
            key: value
            for key, value in usage.items()
            if key in USAGE_FIELDS and type(value) is int and value >= 0
        }
        response_id = obj.get("id") if isinstance(obj.get("id"), str) else None
        finish = (
            choice.get("finish_reason")
            if isinstance(choice.get("finish_reason"), str)
            else None
        )
        public = {
            "id": response_id,
            "model": obj["model"],
            "choices": [
                {
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": finish,
                }
            ],
            "usage": usage,
        }
        if type(obj.get("created")) is int:
            public["created"] = obj["created"]
        result = {
            "schema": ANSWER_SCHEMA,
            "status": "normal",
            "answer_text": content,
            "response_id": response_id,
            "response_model": obj["model"],
            "finish_reason": finish,
            "usage": usage,
            "transport": evidence,
            "raw_response_public": public,
            "raw_response_policy": "public_final_fields_only",
        }
        if isinstance(obj.get("system_fingerprint"), str):
            result["system_fingerprint"] = obj["system_fingerprint"]
            public["system_fingerprint"] = obj["system_fingerprint"]
        if violation:
            result["protocol_violation"] = violation
        _json(result)
        return result
    except (KeyError, ValueError, TypeError, IndexError):
        return _failure("malformed_response", transport=evidence)


def _gateway_failure(error):
    reason = (
        error.category
        if error.category in FAILURE_REASONS
        or re.fullmatch(r"http_[1-5][0-9]{2}", error.category)
        else "gateway_failure"
    )
    result = _failure(reason)
    if isinstance(error.transport_error, dict):
        allowed = {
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
        result["transport_error"] = {
            key: value for key, value in error.transport_error.items() if key in allowed
        }
    return result


def _request_identity(probe, request_sha, diagnostic):
    return {
        "job_id": probe["job_id"],
        "request_sha256": request_sha,
        "public_input_sha256": probe["public_input_sha256"],
        "probe_manifest_sha256": probe["manifest_sha256"],
        "diagnostic_only": diagnostic,
        "leaderboard_eligible": not diagnostic,
    }


def _saved(job, probe, diagnostic):
    """Read only a completely published response bound to its exact request."""
    response = read_json(job / "first_response.json")
    request = read_json(job / "request.json")
    dispatch = read_json(job / "dispatch.json")
    identity = _request_identity(probe, file_sha(job / "request.body.json"), diagnostic)
    if any(not isinstance(value, dict) for value in (response, request, dispatch)):
        _fail("saved_job_json_object_required")
    legacy_diagnostic = diagnostic and all(
        "diagnostic_only" not in value and "leaderboard_eligible" not in value
        for value in (response, request, dispatch)
    )
    for value in (response, request, dispatch):
        expected_identity = dict(identity)
        if legacy_diagnostic:
            # Existing sealed v1 answers remain rescoreable as diagnostics;
            # this never authorizes new calls or upgrades their qualification.
            expected_identity.pop("diagnostic_only")
            expected_identity.pop("leaderboard_eligible")
        if (
            value is response
            and response.get("status") == "infrastructure_missing"
            and response.get("reason") == "rollout_model_identity_mismatch"
        ):
            expected_identity["leaderboard_eligible"] = False
        if any(
            value.get(key) != expected for key, expected in expected_identity.items()
        ):
            _fail("saved_job_request_or_source_binding_mismatch")
    if (
        request.get("schema") != "agentbench.process-request.v1"
        or dispatch.get("schema") != "agentbench.process-dispatch.v1"
        or dispatch.get("automatic_retry") is not False
    ):
        _fail("saved_dispatch_contract_invalid")
    if response.get("schema") != ANSWER_SCHEMA or response.get("status") not in (
        "normal",
        "infrastructure_missing",
    ):
        _fail("saved_first_response_invalid")
    if response["status"] == "normal":
        transport = response.get("transport", {})
        if (
            not isinstance(response.get("answer_text"), str)
            or transport.get("payload_sha256") != identity["request_sha256"]
            or not _digest(transport.get("response_sha256"))
        ):
            _fail("saved_first_response_invalid")
    return response


def _job(
    root, probe, config, credential, transport, identity_verifier, diagnostic, preflight
):
    job = root / "jobs" / probe["job_id"]
    if job.exists() and any(path.is_symlink() for path in job.rglob("*")):
        _fail("job_symlink_forbidden")
    if (job / "EVIDENCE_MANIFEST.json").is_file():
        verify_directory(job)
        return _saved(job, probe, diagnostic), False
    if (job / "first_response.json").is_file():
        saved = _saved(job, probe, diagnostic)
        seal_directory(job)
        return saved, False
    if (job / "dispatch.json").is_file():
        identity = _request_identity(
            probe, file_sha(job / "request.body.json"), diagnostic
        )
        response = {
            **_failure("completion_outcome_uncertain"),
            **identity,
            "saved_utc": utc(),
        }
        write_new(job / "first_response.json", response)
        _saved(job, probe, diagnostic)
        seal_directory(job)
        return response, False
    if transport is None:
        transport = GatewayChatTransport(config, credential)
    public = read_json(Path(probe["root"]) / "public/question.json")
    prepared, wire = prepare_process_request(
        public, Path(probe["root"]) / "public", config, transport=transport
    )
    request_sha = hashlib.sha256(wire).hexdigest()
    if preflight != {"wire_bytes": len(wire), "request_sha256": request_sha}:
        _fail("prepared_request_changed_since_campaign_preflight")
    identity = _request_identity(probe, request_sha, diagnostic)
    if credential and credential.encode() in wire:
        _fail("credential_in_public_request")
    job.mkdir(parents=True, exist_ok=True)
    for path, data in (
        (job / "request.body.json", wire),
        (
            job / "request.json",
            encoded({"schema": "agentbench.process-request.v1", **identity}),
        ),
    ):
        if path.exists():
            if path.read_bytes() != data:
                _fail("undispatched_request_changed")
        else:
            write_bytes_new(path, data)
    write_new(
        job / "dispatch.json",
        {
            "schema": "agentbench.process-dispatch.v1",
            **identity,
            "dispatched_utc": utc(),
            "automatic_retry": False,
        },
    )
    try:
        obj, evidence = transport.complete(prepared)
        response = _response(obj, evidence, config, request_sha, credential)
    except GatewayFailure as error:
        response = _gateway_failure(error)
    except Exception:
        # No exception message/provider text is persisted. BaseException remains
        # interrupted and is resolved by the durable-dispatch recovery branch.
        response = _failure("unexpected_transport_failure")
    response.update(identity)
    try:
        identity_verifier.verify_response(
            read_json(Path(probe["root"]) / "private/source.json"), response
        )
    except ProcessIdentityInvalid:
        # A returned identity drift is infrastructure, not a candidate mistake.
        # Keep the first public response and its wire binding; never re-answer.
        response.update(
            status="infrastructure_missing",
            reason="rollout_model_identity_mismatch",
            leaderboard_eligible=False,
        )
    response["saved_utc"] = utc()
    if credential and credential in json.dumps(response, ensure_ascii=False):
        response = {**_failure("credential_echo"), **identity, "saved_utc": utc()}
    write_new(job / "first_response.json", response)
    seal_directory(job)
    return response, True


def _summary(root, campaign, new_calls=0):
    rows = []
    for probe in campaign["probes"]:
        job = root / "jobs" / probe["job_id"]
        row = {
            key: probe[key]
            for key in (
                "job_id",
                "question_type",
                "task_name",
                "layout_id",
                "episode_id",
                "checkpoint_id",
                "eligible",
                "reached",
            )
        }
        row.update(
            diagnostic_only=campaign["diagnostic_only"],
            leaderboard_eligible=campaign["leaderboard_eligible"],
        )
        if not probe["eligible"]:
            row["status"] = "ineligible"
        elif not probe["reached"]:
            row["status"] = "not_reached"
        elif (job / "EVIDENCE_MANIFEST.json").is_file():
            verify_directory(job)
            response = _saved(job, probe, campaign["diagnostic_only"])
            row["status"] = response["status"]
            row["reason"] = response.get("reason")
            row["response_model"] = response.get("response_model")
            row["system_fingerprint"] = response.get("system_fingerprint")
            row["leaderboard_eligible"] = response["leaderboard_eligible"]
            row["answer_manifest_sha256"] = file_sha(job / "EVIDENCE_MANIFEST.json")
        else:
            row["status"] = "not_called"
        rows.append(row)
    status = (
        "infrastructure_missing"
        if any(row["status"] == "infrastructure_missing" for row in rows)
        else (
            "pending"
            if any(row["status"] == "not_called" for row in rows)
            else "complete"
        )
    )
    return {
        "schema": "agentbench.process-inference-result.v1",
        "status": status,
        "campaign": str(root),
        "campaign_sha256": file_sha(root / "campaign.json"),
        "new_calls": new_calls,
        "items": rows,
        "physical_control_steps_added": 0,
        "diagnostic_only": campaign["diagnostic_only"],
        "leaderboard_eligible": campaign["leaderboard_eligible"]
        and all(row["leaderboard_eligible"] for row in rows),
        "score_scope": campaign["score_scope"],
        "model_identity_policy": "declared_alias_with_optional_provider_fingerprint; immutable_snapshot_unverified",
    }


def _campaign_inventory(root, campaign):
    if any(path.is_symlink() for path in root.rglob("*")):
        _fail("campaign_symlink_forbidden")
    allowed = {"campaign.json", "result.json", "EVIDENCE_MANIFEST.json", "jobs"}
    if any(path.name not in allowed for path in root.iterdir()):
        _fail("unexpected_campaign_file")
    jobs = root / "jobs"
    if jobs.exists():
        ids = {probe["job_id"] for probe in campaign["probes"]}
        fields = {
            "request.body.json",
            "request.json",
            "dispatch.json",
            "first_response.json",
            "EVIDENCE_MANIFEST.json",
        }
        if not jobs.is_dir():
            _fail("campaign_jobs_directory_required")
        for job in jobs.iterdir():
            if (
                not job.is_dir()
                or job.name not in ids
                or any(
                    not field.is_file() or field.name not in fields
                    for field in job.iterdir()
                )
            ):
                _fail("unexpected_campaign_job_file")


def _validated_release_binding(value, config):
    if value is None:
        return None
    if (
        not isinstance(value, dict)
        or set(value) != {"path", "manifest_sha256", "release_sha256"}
        or not isinstance(value["path"], str)
        or not value["path"]
        or not _digest(value["manifest_sha256"])
        or not _digest(value["release_sha256"])
    ):
        _fail("process_release_binding_invalid")
    from .process_release import verify_process_release

    try:
        verified = verify_process_release(value["path"], config)
    except (OSError, ValueError, TypeError, KeyError):
        _fail("process_release_binding_invalid")
    if value != verified:
        _fail("process_release_binding_changed")
    return copy.deepcopy(verified)


def run_process_campaign(
    probe_roots,
    output_root,
    config,
    credential=None,
    *,
    transport=None,
    resume=False,
    max_calls=None,
    selection_inventory=None,
    diagnostic=False,
    release_binding=None,
) -> dict:
    """Freeze sources, dispatch once and stop the paid queue on infrastructure loss.

    ``max_calls=0`` validates inputs and freezes the inventory without model I/O.
    A partial campaign may add previously undispatched jobs on explicit resume;
    an existing infrastructure failure remains a stop, including on resume.
    """
    config = _config(config)
    if (
        type(resume) is not bool
        or type(diagnostic) is not bool
        or max_calls is not None
        and (type(max_calls) is not int or max_calls < 0)
    ):
        _fail("invalid_resume_or_call_limit")
    if credential is not None and (not isinstance(credential, str) or not credential):
        _fail("invalid_credential")
    release_binding = _validated_release_binding(release_binding, config)
    probes = [_probe(path) for path in probe_roots]
    logical_keys = {
        (p["task_name"], p["episode_id"], p["question_type"], p["checkpoint_id"])
        for p in probes
    }
    if (
        not probes
        or len({p["job_id"] for p in probes}) != len(probes)
        or len(logical_keys) != len(probes)
    ):
        _fail("nonempty_unique_probe_inventory_required")
    selection_inventory = _selection_inventory(selection_inventory, probes)
    identity_verifier = ProcessIdentityVerifier(config, diagnostic=diagnostic)
    rollout_identities = {}
    try:
        for descriptor in probes:
            source = read_json(Path(descriptor["root"]) / "private/source.json")
            identity = identity_verifier.verify(source)
            rollout_identities[source.get("episode", descriptor["root"])] = identity
    except ProcessIdentityInvalid as error:
        _fail(str(error))
    root = Path(output_root).resolve()
    if any(
        root.is_relative_to(Path(p["root"])) or Path(p["root"]).is_relative_to(root)
        for p in probes
    ):
        _fail("campaign_output_must_be_outside_probe_sources")
    if any(
        root.is_relative_to(episode) or episode.is_relative_to(root)
        for episode in identity_verifier.cache
    ):
        _fail("campaign_output_must_be_outside_rollout_sources")
    # Preflight the entire paid inventory before the first dispatch, even when
    # max_calls=0 or a small limit would otherwise hide an oversized later job.
    # Retain only hashes/sizes, rather than every base64 body in memory.
    request_preflight = {}
    for descriptor in probes:
        if descriptor["eligible"] and descriptor["reached"]:
            public = read_json(Path(descriptor["root"]) / "public/question.json")
            _, wire = prepare_process_request(
                public, Path(descriptor["root"]) / "public", config, transport=transport
            )
            request_preflight[descriptor["job_id"]] = {
                "wire_bytes": len(wire),
                "request_sha256": hashlib.sha256(wire).hexdigest(),
            }
    frozen = {
        "schema": CAMPAIGN_SCHEMA,
        "model_config": config,
        "observer_config_sha256": fingerprint(config),
        "observer_generation_sha256": fingerprint(generation_parameters(config)),
        "answer_protocol_sha256": PROTOCOL_SHA256,
        "implementation": _implementation(),
        "probes": probes,
        "request_context": "independent_fresh_system_user_per_question",
        "raw_response_policy": "public_final_fields_only",
        "automatic_retries": False,
        "selection_inventory": selection_inventory,
        "diagnostic_only": diagnostic,
        "leaderboard_eligible": not diagnostic,
        "score_scope": (
            "diagnostic_deferred_observer_not_leaderboard"
            if diagnostic
            else "own_trajectory_deferred_observer_conditional"
        ),
        "rollout_identities": rollout_identities,
        "release_binding": release_binding,
        "request_preflight": {
            "wire_byte_limit": MAX_PROCESS_REQUEST_BYTES,
            "maximum_wire_bytes": max(
                (row["wire_bytes"] for row in request_preflight.values()), default=0
            ),
            "items": request_preflight,
        },
        "trajectory_policy": "sealed_live_own_candidate; core_route_alias_and_version_identity_equal; per_stage_generation_frozen_independently",
    }
    if credential and credential in json.dumps(frozen, ensure_ascii=False):
        _fail("credential_in_configuration_or_probe")
    root.parent.mkdir(parents=True, exist_ok=True)
    # A sibling lock is outside the immutable inventory; no sealed file is ever
    # opened for writing on resume. Independent invocations cannot double call.
    with root.with_name("." + root.name + ".process-campaign.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if root.exists():
            if not resume:
                raise FileExistsError(root)
            if (
                not (root / "campaign.json").is_file()
                or read_json(root / "campaign.json") != frozen
            ):
                _fail("frozen_campaign_configuration_or_source_changed")
            _campaign_inventory(root, frozen)
            if (root / "EVIDENCE_MANIFEST.json").is_file():
                verify_directory(root)
                return _summary(root, frozen)
        else:
            root.mkdir(exist_ok=False)
            write_new(root / "campaign.json", frozen)
        count = 0
        for descriptor in probes:
            if not descriptor["eligible"] or not descriptor["reached"]:
                continue
            job = root / "jobs" / descriptor["job_id"]
            existing = (job / "dispatch.json").is_file() or (
                job / "first_response.json"
            ).is_file()
            if not existing and max_calls is not None and count >= max_calls:
                break
            # Revalidate immediately before dispatch, including original pixels.
            if _probe(descriptor["root"]) != descriptor:
                _fail("probe_changed_before_dispatch")
            try:
                identity_verifier.verify(
                    read_json(Path(descriptor["root"]) / "private/source.json")
                )
            except ProcessIdentityInvalid as error:
                _fail(str(error))
            response, called = _job(
                root,
                descriptor,
                config,
                credential,
                transport,
                identity_verifier,
                diagnostic,
                request_preflight.get(descriptor["job_id"]),
            )
            count += int(called)
            if response["status"] == "infrastructure_missing":
                break
        summary = _summary(root, frozen, count)
        if all(row["status"] != "not_called" for row in summary["items"]):
            terminal = dict(summary, new_calls=None)
            if (root / "result.json").exists():
                if read_json(root / "result.json") != terminal:
                    _fail("terminal_campaign_result_changed")
            else:
                write_new(root / "result.json", terminal)
            seal_directory(root)
        return summary


def _score(question, reference, response):
    kwargs = {"answer_status": response["status"]}
    answer = response.get("answer_text")
    if question["question_type"] == "C2":
        return score_c2(
            answer, reference["correct_stage_id"], reference["stage_ids"], **kwargs
        )
    if question["question_type"] == "C3A":
        return score_c3a(answer, reference["legal_action_ids"], **kwargs)
    result = score_c3b(
        answer,
        reference["references"],
        partial_credit=reference.get("partial_credit", []),
        **kwargs,
    )
    if (
        response["status"] == "normal"
        and result.get("format_compliant")
        and not _matches(json.loads(answer), question["answer_schema"])
    ):
        return {
            "schema": result["schema"],
            "scorer_revision": result["scorer_revision"],
            "metric": result["metric"],
            "scoring_policy_sha256": result["scoring_policy_sha256"],
            "status": "scored",
            "score": 0.0,
            "format_compliant": False,
            "candidate_invalid": True,
            "reason": "answer_outside_public_operator_schema",
        }
    return result


def _mean(values):
    return sum(values) / len(values) if values else None


def _coverage(rows):
    coverage = {
        "scope": "provided_probe_inventory; selection_exclusions_require_probe_assembly_report",
        "total": len(rows),
        "eligible": sum(row["eligible"] for row in rows),
        "reached": sum(row["eligible"] and row["reached"] for row in rows),
        "dispatched": sum(row.get("dispatched", False) for row in rows),
        "answered": sum(row.get("answer_status") == "normal" for row in rows),
        "scored": sum(row.get("score") is not None for row in rows),
        "infrastructure_missing": sum(
            row["status"] == "infrastructure_missing" for row in rows
        ),
        "not_called": sum(row["status"] == "not_called" for row in rows),
    }
    denominator = coverage["reached"]
    for metric, numerator in (
        ("call_coverage", "dispatched"),
        ("answer_coverage", "answered"),
        ("scored_coverage", "scored"),
    ):
        coverage[metric] = coverage[numerator] / denominator if denominator else None
    return coverage


def _macro_f1(rows):
    scored = [
        row
        for row in rows
        if row["question_type"] == "C2" and row.get("score") is not None
    ]
    if not scored:
        return None
    classes = sorted(
        {
            stage
            for row in scored
            for stage in (row.get("reference_stage_id"), row.get("predicted_stage_id"))
            if stage is not None
        }
    )
    values = []
    for stage in classes:
        tp = sum(
            row.get("reference_stage_id") == stage
            and row.get("predicted_stage_id") == stage
            for row in scored
        )
        fp = sum(
            row.get("reference_stage_id") != stage
            and row.get("predicted_stage_id") == stage
            for row in scored
        )
        fn = sum(
            row.get("reference_stage_id") == stage
            and row.get("predicted_stage_id") != stage
            for row in scored
        )
        values.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0)
    return _mean(values)


def _stage_coverage(rows):
    c2 = [row for row in rows if row["question_type"] == "C2"]
    vocabulary = {stage for row in c2 for stage in row["stage_ids"]}
    reached = {
        row["reference_stage_id"] for row in c2 if row["eligible"] and row["reached"]
    }
    return {
        "declared_stage_vocabulary": sorted(vocabulary),
        "reached_reference_stages": sorted(reached),
        "reached_stage_coverage": (
            len(reached) / len(vocabulary) if vocabulary else None
        ),
    }


def _aggregate(rows):
    metrics = {
        metric: _mean(
            [
                row["score"]
                for row in rows
                if row["question_type"] == kind and row.get("score") is not None
            ]
        )
        for kind, metric in METRICS.items()
    }
    tasks = sorted({row["task_name"] for row in rows})
    metrics["MacroF1"] = _mean(
        [
            value
            for task in tasks
            if (value := _macro_f1([row for row in rows if row["task_name"] == task]))
            is not None
        ]
    )
    cases = []
    for task, layout in sorted({(row["task_name"], row["layout_id"]) for row in rows}):
        subset = [
            row
            for row in rows
            if row["task_name"] == task and row["layout_id"] == layout
        ]
        cases.append(
            {
                "task_name": task,
                "layout_id": layout,
                "metrics": {
                    **{
                        metric: _mean(
                            [
                                row["score"]
                                for row in subset
                                if row["question_type"] == kind
                                and row.get("score") is not None
                            ]
                        )
                        for kind, metric in METRICS.items()
                    },
                    "MacroF1": _macro_f1(subset),
                },
                "coverage": _coverage(subset),
            }
        )
    task_layout_macro = {
        metric: _mean(
            [
                row["metrics"][metric]
                for row in cases
                if row["metrics"][metric] is not None
            ]
        )
        for metric in (*METRICS.values(), "MacroF1")
    }
    task_rows = []
    for task in tasks:
        subset = [row for row in rows if row["task_name"] == task]
        task_cases = [row for row in cases if row["task_name"] == task]
        task_rows.append(
            {
                "task_name": task,
                "metrics": {
                    **{
                        metric: _mean(
                            [
                                row["metrics"][metric]
                                for row in task_cases
                                if row["metrics"][metric] is not None
                            ]
                        )
                        for metric in METRICS.values()
                    },
                    "MacroF1": _macro_f1(subset),
                },
                "coverage": _coverage(subset),
            }
        )
    return {
        "metrics": metrics,
        "task_layout_macro": task_layout_macro,
        "task_macro": {
            metric: _mean(
                [
                    row["metrics"][metric]
                    for row in task_rows
                    if row["metrics"][metric] is not None
                ]
            )
            for metric in (*METRICS.values(), "MacroF1")
        },
        "by_task": task_rows,
        "by_task_layout": cases,
        "coverage": _coverage(rows),
        "coverage_by_question_type": {
            kind: _coverage([row for row in rows if row["question_type"] == kind])
            for kind in METRICS
        },
        "stage_coverage_by_task": {
            task: _stage_coverage([row for row in rows if row["task_name"] == task])
            for task in tasks
        },
    }


def _score_process_campaign(campaign_root, output_root) -> dict:
    """Score immutable first answers into a new sealed, source-bound derivative.

    Partial campaigns are allowed for diagnostics. Only individually sealed
    answer jobs contribute; pending/unreached/ineligible items remain null.
    Their coverage cannot qualify an incomplete campaign as a full evaluation.
    """
    try:
        source = Path(campaign_root).resolve(strict=True)
        output = Path(output_root).resolve()
        if source.is_relative_to(output) or output.is_relative_to(source):
            _fail("score_output_must_be_outside_inference_source")
        if output.exists():
            raise FileExistsError(output)
        campaign = read_json(source / "campaign.json")
        if (
            campaign.get("schema") != CAMPAIGN_SCHEMA
            or campaign.get("answer_protocol_sha256") != PROTOCOL_SHA256
        ):
            _fail("unsupported_process_campaign")
        selection_inventory = _selection_inventory(
            campaign.get("selection_inventory"), campaign["probes"]
        )
        diagnostic = campaign.get("diagnostic_only", True)
        if type(diagnostic) is not bool or campaign.get(
            "leaderboard_eligible", False
        ) is not (not diagnostic):
            _fail("campaign_trajectory_policy_invalid")
        identity_verifier = ProcessIdentityVerifier(
            campaign["model_config"], diagnostic=diagnostic
        )
        if any(
            output.is_relative_to(Path(p["root"]))
            or Path(p["root"]).is_relative_to(output)
            for p in campaign["probes"]
        ):
            _fail("score_output_must_be_outside_probe_sources")
        _campaign_inventory(source, campaign)
        if (source / "EVIDENCE_MANIFEST.json").is_file():
            verify_directory(source)
        rows, bindings = [], []
        for descriptor in campaign["probes"]:
            if _probe(descriptor["root"]) != descriptor:
                _fail("scoring_probe_source_changed")
            try:
                identity_verifier.verify(
                    read_json(Path(descriptor["root"]) / "private/source.json")
                )
            except ProcessIdentityInvalid as error:
                _fail(str(error))
            question = read_json(Path(descriptor["root"]) / "public/question.json")
            reference = read_json(Path(descriptor["root"]) / "private/reference.json")
            row = {
                key: descriptor[key]
                for key in (
                    "job_id",
                    "question_type",
                    "task_name",
                    "layout_id",
                    "episode_id",
                    "checkpoint_id",
                    "eligible",
                    "reached",
                )
            }
            row.update(diagnostic_only=diagnostic, leaderboard_eligible=not diagnostic)
            job = source / "jobs" / descriptor["job_id"]
            if not row["eligible"]:
                row.update(status="ineligible", score=None)
            elif not row["reached"]:
                row.update(status="not_reached", score=None)
            elif (job / "EVIDENCE_MANIFEST.json").is_file():
                verify_directory(job)
                response = _saved(job, descriptor, diagnostic)
                try:
                    identity_verifier.verify_response(
                        read_json(Path(descriptor["root"]) / "private/source.json"),
                        response,
                    )
                except ProcessIdentityInvalid as error:
                    _fail(str(error))
                row.update(_score(question, reference, response))
                row.update(answer_status=response["status"], dispatched=True)
                row.update(
                    response_model=response.get("response_model"),
                    system_fingerprint=response.get("system_fingerprint"),
                    leaderboard_eligible=response.get("leaderboard_eligible", False),
                )
                if response["status"] == "infrastructure_missing":
                    row["reason"] = response.get("reason")
                bindings.append(
                    {
                        "job_id": descriptor["job_id"],
                        "manifest_sha256": file_sha(job / "EVIDENCE_MANIFEST.json"),
                        "first_response_sha256": file_sha(job / "first_response.json"),
                        "request_sha256": file_sha(job / "request.body.json"),
                    }
                )
            else:
                row.update(
                    status="not_called",
                    score=None,
                    dispatched=(job / "dispatch.json").is_file(),
                )
                if row["dispatched"]:
                    row.update(
                        status="infrastructure_missing",
                        reason="completion_outcome_uncertain",
                    )
            if row["question_type"] == "C2":
                row["stage_ids"] = reference["stage_ids"]
                row["reference_stage_id"] = reference["correct_stage_id"]
            rows.append(row)
        if any(
            output.is_relative_to(episode) or episode.is_relative_to(output)
            for episode in identity_verifier.cache
        ):
            _fail("score_output_must_be_outside_rollout_sources")
        result = {
            "schema": SCORE_SCHEMA,
            "source_campaign": str(source),
            "source_campaign_sha256": file_sha(source / "campaign.json"),
            "score_implementation": {
                "process_campaign.py": file_sha(Path(__file__)),
                "process_questions.py": file_sha(
                    Path(__file__).with_name("process_questions.py")
                ),
            },
            "answer_protocol_sha256": PROTOCOL_SHA256,
            "score_scope": (
                "diagnostic_deferred_observer_not_leaderboard"
                if diagnostic
                else "own_trajectory_deferred_observer_conditional"
            ),
            "diagnostic_only": diagnostic,
            "leaderboard_eligible": not diagnostic
            and all(row["leaderboard_eligible"] for row in rows),
            "rollout_identities": campaign.get("rollout_identities", {}),
            "selection_coverage": (
                selection_inventory["coverage"] if selection_inventory else None
            ),
            "aggregation_policy": {
                "item_metrics": "mean over eligible reached items with a normal first answer",
                "task_layout_macro": "equal-weight mean of available per-task/layout item means",
                "task_macro": "equal-weight task mean after equal-weight layout means",
                "macro_f1": "per-task macro over the union of reference/predicted stages among scored items; then equal-weight available task means; declared/reached vocabularies reported separately",
                "missingness": "infrastructure and undispatched answers excluded from conditional means; explicit null and coverage retained",
            },
            "model_identity": {
                "requested_model": campaign["model_config"]["model"],
                "observed_response_models": sorted(
                    {row["response_model"] for row in rows if row.get("response_model")}
                ),
                "observed_system_fingerprints": sorted(
                    {
                        row["system_fingerprint"]
                        for row in rows
                        if row.get("system_fingerprint")
                    }
                ),
                "immutable_snapshot_verified": False,
            },
            "items": rows,
            **_aggregate(rows),
            "physical_control_steps_added": 0,
            "model_inference_calls": 0,
        }
        output.mkdir(parents=True, exist_ok=False)
        write_new(
            output / "private/source.json",
            {
                "campaign_json_sha256": result["source_campaign_sha256"],
                "campaign_manifest_sha256": (
                    file_sha(source / "EVIDENCE_MANIFEST.json")
                    if (source / "EVIDENCE_MANIFEST.json").is_file()
                    else None
                ),
                "answer_jobs": bindings,
                "probe_bindings": campaign["probes"],
            },
        )
        write_new(output / "scores.json", result)
        seal_directory(output)
        return result
    except (OSError, ValueError, KeyError, TypeError) as error:
        if isinstance(error, (ProcessCampaignInvalid, FileExistsError)):
            raise
        _fail("process_campaign_scoring_source_invalid")


def score_process_campaign(campaign_root, output_root) -> dict:
    """Publish a separate score snapshot; do not race a running paid campaign."""
    try:
        root = Path(campaign_root).resolve(strict=True)
        with root.with_name("." + root.name + ".process-campaign.lock").open(
            "a"
        ) as lock:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                _fail("campaign_inference_in_progress")
            return _score_process_campaign(root, output_root)
    except OSError:
        _fail("process_campaign_scoring_source_invalid")
