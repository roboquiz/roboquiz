"""One-shot, read-only model questions over an already frozen native16 bundle.

The capture implementation is independently pinned. Existing question/reference
bundles and their implementation hash are never rewritten by this module.
"""

from __future__ import annotations

import copy
from dataclasses import fields
import fcntl
import hashlib
import importlib
import os
from pathlib import Path
import re
from urllib.parse import urlsplit

from ..config import ModelProfile, RESERVED_BODY_FIELDS, api_key_for
from ..storage import (
    encoded,
    file_sha,
    fingerprint,
    read_json,
    seal_directory,
    verify_directory,
    write_bytes_new,
    write_new,
)
from . import PROTOCOL, Native16Invalid
from .pipeline import _safe, validate_bundle
from .protocol import finite_json, same_json, strict_json_loads

SCHEMA = "agentbench.native16.qa-campaign.v1"
JOB_SCHEMA = "agentbench.native16.qa-response.v1"
_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")


def _private(path, value):
    write_new(path, value)
    path.chmod(0o600)


def _bytes(path, value):
    write_bytes_new(path, value)
    path.chmod(0o600)


def _sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _capture_implementation():
    names = (
        "agentbench.native16.qa",
        "agentbench.native16.qa_transport",
        "agentbench.native16.live_scoring",
        "agentbench.config",
        "agentbench.models.client",
        "agentbench.models.sse",
        "agentbench.models.codex_app_server",
        "agentbench.gateway_stream",
        "agentbench.image_transport",
        "agentbench.storage",
    )
    result = {}
    for name in names:
        module = importlib.import_module(name)
        getter = getattr(getattr(module, "__loader__", None), "get_source", None)
        source = getter(name) if getter else None
        if not isinstance(source, str):
            raise Native16Invalid("qa_implementation_source_unavailable:" + name)
        result[name] = hashlib.sha256(source.encode()).hexdigest()
    return result


def _generation(profile):
    expected = {
        "model": profile.model,
        profile.output_token_field: profile.max_output_tokens,
    }
    if profile.temperature is not None:
        expected["temperature"] = profile.temperature
    if profile.reasoning_effort is not None:
        expected["reasoning_effort"] = profile.reasoning_effort
    extra = profile.extra_body or {}
    if not isinstance(extra, dict) or RESERVED_BODY_FIELDS.intersection(extra):
        raise Native16Invalid("qa_reserved_generation_override")
    expected.update(copy.deepcopy(extra))
    if profile.transport == "sse":
        expected.update(stream=True, stream_options={"include_usage": True})
    elif profile.transport == "json":
        expected["stream"] = False
    else:
        raise Native16Invalid("qa_transport_format_unsupported")
    return expected


def _profile(bundle):
    source = Path(bundle["source_run"]).resolve(strict=True) / "run.json"
    if source.is_symlink() or not source.is_file():
        raise Native16Invalid("qa_source_run_config_unavailable")
    run = strict_json_loads(source.read_text())
    value = (run.get("config") or {}).get("model", run.get("model"))
    if not isinstance(value, dict):
        raise Native16Invalid("qa_source_public_model_unavailable")
    if set(value) - {field.name for field in fields(ModelProfile)}:
        raise Native16Invalid("qa_source_public_model_fields_invalid")
    try:
        profile = ModelProfile(**value)
    except (TypeError, ValueError):
        raise Native16Invalid("qa_source_public_model_invalid") from None
    # A stationary smoke run can seal unreached milestones without making a QA request.
    # Keep provider qualification mandatory for any bundle containing a question.
    empty_smoke = (profile.provider == "scripted" and profile.name == profile.model == "scripted-smoke"
                   and bundle.get("questions") == [])
    if not empty_smoke and profile.provider not in {"openai-compatible", "codex-app-server"}:
        raise Native16Invalid("qa_provider_not_qualified:" + profile.provider)
    endpoint = profile.base_url or (
        "codex-app-server" if profile.provider == "codex-app-server" else None
    )
    parsed = urlsplit(endpoint or "")
    if endpoint != "codex-app-server" and (
        parsed.scheme not in {"http", "https"}
        or not parsed.netloc
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise Native16Invalid("qa_endpoint_invalid")
    identity = bundle["model_identity"]
    if any(
        identity.get(key) != expected
        for key, expected in (
            ("provider", profile.provider),
            ("model", profile.model),
            ("endpoint", endpoint),
            ("reasoning_effort", profile.reasoning_effort),
        )
    ):
        raise Native16Invalid("qa_model_identity_mismatch")
    generation = {
        key: copy.deepcopy(value[key])
        for key in (
            "temperature",
            "max_output_tokens",
            "output_token_field",
            "replay_reasoning",
            "extra_body",
            "transport",
        )
        if key in value
    }
    if not same_json(generation, identity.get("generation")):
        raise Native16Invalid("qa_generation_identity_mismatch")
    aliases = identity.get("accepted_response_models")
    if (
        not isinstance(aliases, list)
        or not aliases
        or any(not isinstance(v, str) or not v for v in aliases)
    ):
        raise Native16Invalid("qa_accepted_model_binding_missing")
    _generation(profile)
    return profile, value, source, aliases


def _bundle(root):
    root = Path(root).resolve(strict=True)
    validation = validate_bundle(root)
    bundle = read_json(root / "bundle.json")
    if bundle.get("diagnostic_only"):
        raise Native16Invalid("qa_diagnostic_bundle_not_formal")
    profile, public, source, aliases = _profile(bundle)
    questions = []
    for item in bundle["questions"]:
        if not item["eligible"]:
            continue
        identifier = item["question_id"]
        if not isinstance(identifier, str) or not _ID.fullmatch(identifier):
            raise Native16Invalid("qa_question_id_invalid")
        path = _safe(root, item["request_path"])
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != item["request_sha256"]:
            raise Native16Invalid("qa_request_changed")
        body = strict_json_loads(raw.decode())
        if (
            body.get("tool_choice") != "none"
            or body.get("parallel_tool_calls") is not False
        ):
            raise Native16Invalid("qa_physical_tools_not_disabled")
        actual = {
            key: value
            for key, value in body.items()
            if key not in {"messages", "tools", "tool_choice", "parallel_tool_calls"}
        }
        if not same_json(actual, _generation(profile)):
            raise Native16Invalid("qa_request_generation_mismatch")
        questions.append(
            dict(
                question_id=identifier,
                request_path=item["request_path"],
                request_sha256=item["request_sha256"],
                request_bytes=len(raw),
            )
        )
    if len({q["question_id"] for q in questions}) != len(questions):
        raise Native16Invalid("qa_duplicate_question")
    return root, bundle, validation, profile, public, source, aliases, questions


def _select_questions(bundle, questions, question_ids):
    if question_ids is None:
        return questions, dict(
            mode="all_eligible", question_ids=[q["question_id"] for q in questions]
        )
    if (
        type(question_ids) is not list
        or not question_ids
        or any(type(identifier) is not str for identifier in question_ids)
    ):
        raise Native16Invalid("qa_question_selection_invalid")
    selected = set(question_ids)
    if len(selected) != len(question_ids):
        raise Native16Invalid("qa_question_selection_duplicate")
    known = {q["question_id"]: q for q in bundle["questions"]}
    if selected - set(known):
        raise Native16Invalid("qa_question_selection_unknown")
    if any(not known[identifier]["eligible"] for identifier in selected):
        raise Native16Invalid("qa_question_selection_blocked")
    ordered = [q for q in questions if q["question_id"] in selected]
    if len(ordered) != len(selected):
        raise Native16Invalid("qa_question_selection_unavailable")
    return ordered, dict(
        mode="explicit_subset", question_ids=[q["question_id"] for q in ordered]
    )


def _saved_selection(bundle, questions, selection):
    if type(selection) is not dict or set(selection) != {"mode", "question_ids"}:
        raise Native16Invalid("qa_campaign_question_selection_invalid")
    if selection["mode"] == "all_eligible":
        selected, expected = _select_questions(bundle, questions, None)
    elif selection["mode"] == "explicit_subset":
        selected, expected = _select_questions(
            bundle, questions, selection["question_ids"]
        )
    else:
        raise Native16Invalid("qa_campaign_question_selection_invalid")
    if not same_json(selection, expected):
        raise Native16Invalid("qa_campaign_question_selection_invalid")
    return selected, expected


def _plan(root, bundle, validation, public, source, aliases, questions, selection):
    implementation = _capture_implementation()
    return dict(
        schema=SCHEMA,
        protocol=PROTOCOL,
        bundle_path=str(root),
        bundle_sha256=validation["bundle_sha256"],
        bundle_implementation_sha256=bundle["implementation_sha256"],
        model_id=bundle["model_id"],
        model_identity=copy.deepcopy(bundle["model_identity"]),
        source_run=str(Path(bundle["source_run"]).resolve()),
        source_run_config_sha256=file_sha(source),
        public_model=copy.deepcopy(public),
        accepted_response_models=copy.deepcopy(aliases),
        questions=questions,
        question_selection=copy.deepcopy(selection),
        capture_implementation=implementation,
        capture_implementation_sha256=fingerprint(implementation),
        diagnostic_only=False,
        registry_path=str(
            Path(bundle["source_run"]).resolve().parent / ".native16-qa-registry"
        ),
        policy=dict(
            concurrency=1,
            automatic_retries=0,
            tools_executed=False,
            first_response_scope="source_run_registry",
            max_calls_scope="new_dispatches_this_invocation",
            normal_answer_reasked=False,
            uncertain_dispatch_reasked=False,
            images="frozen_request_bytes_unchanged",
        ),
    )


def _safe_campaign(campaign):
    path = Path(campaign)
    if path.is_symlink():
        raise Native16Invalid("qa_campaign_symlink")
    root = path.resolve(strict=True)
    for file in root.rglob("*"):
        if file.is_symlink():
            raise Native16Invalid("qa_campaign_symlink")
    return root


class _CredentialEcho(ValueError):
    pass


def _read_response(raw, record, aliases, credential=None):
    from .qa_transport import decode_response

    decoded = decode_response(
        raw,
        http_status=record["http_status"],
        response_format=record["response_format"],
        complete=record["complete"],
        error=record["error"],
        accepted_models=aliases,
    )
    if _contains_secret(decoded, credential):
        raise _CredentialEcho()
    if (
        not isinstance(decoded, dict)
        or not finite_json(decoded)
        or not isinstance(decoded.get("choices"), list)
        or len(decoded["choices"]) != 1
    ):
        raise ValueError("qa_response_choices_invalid")
    choice = decoded["choices"][0]
    if (
        not isinstance(choice, dict)
        or type(choice.get("index")) is not int
        or choice["index"] != 0
        or not isinstance(choice.get("finish_reason"), str)
    ):
        raise ValueError("qa_response_choice_invalid")
    message = choice["message"]
    if not isinstance(message, dict) or message.get("role") != "assistant":
        raise ValueError("qa_response_message_invalid")
    text = message.get("content")
    violation = (
        "tool_calls_forbidden"
        if message.get("tool_calls") or message.get("function_call")
        else None
    )
    if text is not None and not isinstance(text, str):
        violation = violation or "answer_content_type_invalid"
    return dict(
        answer_text=text if isinstance(text, str) else "",
        response_status="normal",
        response_violation=violation,
        response_model=decoded.get("model"),
        finish_reason=decoded["choices"][0].get("finish_reason"),
        system_fingerprint=decoded.get("system_fingerprint"),
    )


def _registry_key(plan, question):
    return fingerprint(
        dict(
            protocol=PROTOCOL,
            model_id=plan["model_id"],
            question_id=question["question_id"],
            request_sha256=question["request_sha256"],
        )
    )


def _claim_value(root, plan, question):
    return dict(
        schema="agentbench.native16.qa-first-dispatch.v1",
        protocol=PROTOCOL,
        model_id=plan["model_id"],
        question_id=question["question_id"],
        request_sha256=question["request_sha256"],
        campaign_path=str(root),
        campaign_plan_sha256=file_sha(root / "campaign.json"),
    )


def _claim(root, plan, question, *, create=False):
    registry = Path(plan["registry_path"])
    if registry.is_symlink():
        raise Native16Invalid("qa_registry_symlink")
    path = registry / (_registry_key(plan, question) + ".json")
    expected = _claim_value(root, plan, question)
    if create and not path.exists():
        registry.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            _private(path, expected)
        except FileExistsError:
            pass
        _sync_directory(registry)
    if not path.exists():
        if create:
            raise Native16Invalid("qa_registry_claim_missing")
        return None
    if path.is_symlink() or not same_json(read_json(path), expected):
        raise Native16Invalid("qa_question_already_claimed_by_another_campaign")
    return dict(path=str(path), sha256=file_sha(path))


def _job(root, question, aliases, profile=None):
    """Rebuild the first result solely from sealed request/dispatch/raw evidence."""
    directory = root / "questions" / question["question_id"]
    base = dict(
        question_id=question["question_id"], request_sha256=question["request_sha256"]
    )
    if not directory.exists():
        return None, dict(state="not_dispatched")
    request = directory / "request.json"
    if not request.is_file() or file_sha(request) != question["request_sha256"]:
        raise Native16Invalid("qa_saved_request_changed")
    dispatch = directory / "dispatch.json"
    if not dispatch.exists():
        # Crash before the durable intent means no dispatch was authorized.
        return None, dict(
            state="prepared_not_dispatched", request_sha256=file_sha(request)
        )
    intent = read_json(dispatch)
    if intent != dict(
        question_id=question["question_id"],
        request_sha256=question["request_sha256"],
        attempt=0,
        status="dispatch_intent",
    ):
        raise Native16Invalid("qa_dispatch_binding_invalid")
    manifest = directory / "EVIDENCE_MANIFEST.json"
    if not manifest.exists():
        if (
            (directory / "response.json").exists()
            or (directory / "response.raw").exists()
            or (directory / "first_response.json").exists()
        ):
            # An interrupted publication is never treated as an available answer.
            status = "uncertain_unsealed_response"
        else:
            status = "uncertain_dispatch"
        row = dict(
            base,
            answer_text="",
            response_status="infra_error",
            response_violation=None,
            response_evidence_sha256=fingerprint(
                dict(request=file_sha(request), dispatch=file_sha(dispatch))
            ),
            capture_error=status,
        )
        return row, dict(state=status, dispatch_sha256=file_sha(dispatch))
    verify_directory(directory)
    record = read_json(directory / "response.json")
    if record.get("schema") != JOB_SCHEMA or any(
        record.get(key) != value for key, value in base.items()
    ):
        raise Native16Invalid("qa_response_record_binding_invalid")
    if record.get("raw_path"):
        if record["raw_path"] != "response.raw":
            raise Native16Invalid("qa_raw_path_invalid")
        raw = (directory / "response.raw").read_bytes()
        if hashlib.sha256(raw).hexdigest() != record.get("raw_sha256") or len(
            raw
        ) != record.get("raw_bytes"):
            raise Native16Invalid("qa_raw_response_changed")
    else:
        raw = None
    if (
        profile is not None
        and profile.provider == "codex-app-server"
        and record.get("error") != "credential_echo"
    ):
        from .qa_transport import verify_projection

        verify_projection(
            profile,
            strict_json_loads(request.read_text()),
            record.get("projection"),
            wire=request.read_bytes(),
        )
    elif record.get("projection") is not None:
        raise Native16Invalid("qa_unexpected_provider_projection")
    normal = (
        record.get("error") is None
        and record.get("complete") is True
        and type(record.get("http_status")) is int
        and 200 <= record["http_status"] < 300
        and raw is not None
    )
    if normal:
        if (
            profile is not None
            and profile.provider == "codex-app-server"
            and (
                record["projection"].get("model_calls") != 1
                or record["projection"].get("app_server_started") is not True
            )
        ):
            raise Native16Invalid("qa_codex_normal_response_without_model_dispatch")
        answer = _read_response(raw, record, aliases)
    else:
        if record.get("error") == "response_protocol_invalid":
            try:
                _read_response(raw, dict(record, error=None), aliases)
            except (ValueError, KeyError, TypeError, IndexError):
                pass
            else:
                raise Native16Invalid("qa_protocol_failure_not_reproducible")
        answer = dict(
            answer_text="",
            response_status="infra_error",
            response_violation=None,
            capture_error=record.get("error") or "incomplete_transport_response",
        )
    first = read_json(directory / "first_response.json")
    if first != dict(base, **answer):
        raise Native16Invalid("qa_first_response_projection_changed")
    manifest_sha = file_sha(manifest)
    return dict(base, **answer, response_evidence_sha256=manifest_sha), dict(
        state="first_response_saved", manifest_sha256=manifest_sha
    )


def verify_campaign(bundle, campaign):
    root, frozen, validation, profile, public, source, aliases, questions = _bundle(
        bundle
    )
    campaign = _safe_campaign(campaign)
    saved = read_json(campaign / "campaign.json")
    if type(saved) is not dict:
        raise Native16Invalid("qa_campaign_plan_invalid")
    questions, selection = _saved_selection(
        frozen, questions, saved.get("question_selection")
    )
    expected = _plan(
        root, frozen, validation, public, source, aliases, questions, selection
    )
    if not same_json(saved, expected):
        raise Native16Invalid("qa_campaign_source_or_implementation_changed")
    directory = campaign / "questions"
    selected_ids = {q["question_id"] for q in questions}
    if directory.exists() and (
        not directory.is_dir()
        or any(
            not path.is_dir() or path.name not in selected_ids
            for path in directory.iterdir()
        )
    ):
        raise Native16Invalid("qa_campaign_unselected_question_evidence")
    if (campaign / "EVIDENCE_MANIFEST.json").exists():
        verify_directory(campaign)
    records, states, dispatches = [], {}, 0
    for question in questions:
        row, state = _job(campaign, question, aliases, profile)
        claim = _claim(campaign, saved, question)
        if row is not None and claim is None:
            raise Native16Invalid("qa_dispatch_registry_binding_missing")
        if claim is not None:
            state["registry_claim"] = claim
        states[question["question_id"]] = state
        if row is not None:
            records.append(row)
            dispatches += 1
    campaign_sha = fingerprint(
        dict(plan_sha256=file_sha(campaign / "campaign.json"), questions=states)
    )
    pending = sum(
        state["state"] in {"not_dispatched", "prepared_not_dispatched"}
        for state in states.values()
    )
    uncertain = any(state["state"].startswith("uncertain") for state in states.values())
    metadata = dict(
        schema=SCHEMA,
        protocol=PROTOCOL,
        bundle_sha256=validation["bundle_sha256"],
        model_id=frozen["model_id"],
        capture_implementation_sha256=saved["capture_implementation_sha256"],
        qa_dispatch_count=dispatches,
        campaign_sha256=campaign_sha,
        campaign_plan_sha256=file_sha(campaign / "campaign.json"),
        campaign_path=str(campaign),
        diagnostic_only=False,
        status="uncertain" if uncertain else "pending" if pending else "complete",
        normal_responses=sum(row["response_status"] == "normal" for row in records),
        pending_questions=pending,
        question_selection=copy.deepcopy(selection),
        source_run_config_sha256=saved["source_run_config_sha256"],
        source_model=frozen["model_identity"],
        first_response_scope="source_run_registry",
        registry_path=saved["registry_path"],
        registry_sha256=fingerprint(
            {key: value.get("registry_claim") for key, value in states.items()}
        ),
        max_calls_scope="new_dispatches_this_invocation",
        tool_calls_executed=0,
        physical_control_steps_added=0,
    )
    return dict(records=records, metadata=metadata)


def _contains_secret(value, credential):
    raw = value if isinstance(value, bytes) else encoded(value)
    return bool(credential and credential.encode() in raw)


def run_campaign(bundle, output, *, resume=False, max_calls=None, question_ids=None):
    """Ask each eligible frozen request at most once; resume never reasks it."""
    from .qa_transport import preflight_profile, request_projection, transmit

    if type(resume) is not bool or (
        max_calls is not None and (type(max_calls) is not int or max_calls < 0)
    ):
        raise Native16Invalid("qa_resume_or_max_calls_invalid")
    root, frozen, validation, profile, public, source, aliases, questions = _bundle(
        bundle
    )
    selected, selection = _select_questions(frozen, questions, question_ids)
    capability = preflight_profile(profile)
    if capability.get("supported") is not True:
        raise Native16Invalid(
            "qa_profile_preflight_failed:" + str(capability.get("error"))
        )
    if profile.provider == "codex-app-server":
        for question in questions:
            wire = _safe(root, question["request_path"]).read_bytes()
            request_projection(profile, strict_json_loads(wire.decode()), wire=wire)
    output = Path(output)
    if output.is_symlink():
        raise Native16Invalid("qa_campaign_symlink")
    resolved = output.resolve()
    for protected in (
        root,
        Path(frozen["source_run"]).resolve(),
        Path(__file__).parent.resolve(),
    ):
        if resolved.is_relative_to(protected) or protected.is_relative_to(resolved):
            raise Native16Invalid("qa_output_overlaps_source")
    if output.exists() and not resume:
        raise Native16Invalid("qa_output_already_exists_use_resume")
    if not output.exists():
        if resume:
            raise Native16Invalid("qa_resume_campaign_missing")
        output.mkdir(parents=True, mode=0o700)
    output = _safe_campaign(output)
    os.chmod(output, 0o700)
    lock_fd = os.open(output / ".lock", os.O_RDWR | os.O_CREAT, 0o600)
    try:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Native16Invalid("qa_campaign_already_running") from None
        plan_path = output / "campaign.json"
        if plan_path.exists():
            saved = read_json(plan_path)
            if type(saved) is not dict:
                raise Native16Invalid("qa_campaign_plan_invalid")
            if question_ids is None:
                selected, selection = _saved_selection(
                    frozen, questions, saved.get("question_selection")
                )
            elif not same_json(saved.get("question_selection"), selection):
                raise Native16Invalid("qa_campaign_question_selection_changed")
            existing = verify_campaign(root, output)
            plan = saved
            if existing["metadata"]["pending_questions"] == 0:
                return dict(
                    existing["metadata"],
                    model_calls_this_invocation=0,
                    max_calls=max_calls,
                )
        else:
            if resume:
                raise Native16Invalid("qa_resume_plan_missing")
            plan = _plan(
                root, frozen, validation, public, source, aliases, selected, selection
            )
            credential = api_key_for(profile)
            if _contains_secret(public, credential):
                raise Native16Invalid("qa_credential_in_public_model")
            for question in selected:
                wire = _safe(root, question["request_path"]).read_bytes()
                if _contains_secret(wire, credential) or _contains_secret(
                    strict_json_loads(wire.decode()), credential
                ):
                    raise Native16Invalid("qa_credential_in_frozen_request")
            _private(plan_path, plan)
        calls = 0
        credential = None
        for question in selected:
            row, state = _job(output, question, aliases, profile)
            if row is not None:
                continue
            if max_calls is not None and calls >= max_calls:
                break
            # Recheck both plan and exact frozen request immediately before a
            # dispatch; never infer identity from a mutable model-config path.
            verify_campaign(root, output)
            if credential is None:
                credential = api_key_for(profile)
            if _contains_secret(public, credential):
                raise Native16Invalid("qa_credential_in_public_model")
            wire = _safe(root, question["request_path"]).read_bytes()
            if _contains_secret(wire, credential) or _contains_secret(
                strict_json_loads(wire.decode()), credential
            ):
                raise Native16Invalid("qa_credential_in_frozen_request")
            body = strict_json_loads(wire.decode())
            if not same_json(preflight_profile(profile), capability):
                raise Native16Invalid("qa_profile_preflight_changed")
            directory = output / "questions" / question["question_id"]
            directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            (output / "questions").chmod(0o700)
            if not (directory / "request.json").exists():
                _bytes(directory / "request.json", wire)
            _claim(output, plan, question, create=True)
            _private(
                directory / "dispatch.json",
                dict(
                    question_id=question["question_id"],
                    request_sha256=question["request_sha256"],
                    attempt=0,
                    status="dispatch_intent",
                ),
            )
            _sync_directory(directory)
            calls += 1
            try:
                returned = transmit(
                    profile, body, wire, credential, accepted_models=aliases
                )
            except Exception as error:
                # Exception text can contain provider echoes. Categories only.
                returned = dict(
                    raw=None,
                    http_status=None,
                    response_format="json",
                    complete=False,
                    error="transport_exception:" + type(error).__name__,
                )
            raw = returned.get("raw")
            if not isinstance(returned.get("error"), (str, type(None))):
                returned = dict(
                    returned, complete=False, error="transport_error_type_invalid"
                )
            if raw is not None and not isinstance(raw, bytes):
                raw = None
                returned = dict(
                    returned, complete=False, error="transport_raw_type_invalid"
                )
            record = dict(
                schema=JOB_SCHEMA,
                question_id=question["question_id"],
                request_sha256=question["request_sha256"],
                http_status=returned.get("http_status"),
                response_format=returned.get("response_format"),
                complete=returned.get("complete") is True,
                error=returned.get("error"),
                projection=returned.get("projection"),
                raw_sha256=hashlib.sha256(raw).hexdigest() if raw is not None else None,
                raw_bytes=len(raw) if raw is not None else None,
                raw_path="response.raw" if raw is not None else None,
            )
            answer = None
            if _contains_secret(record, credential) or (
                raw is not None and _contains_secret(raw, credential)
            ):
                record.update(
                    error="credential_echo",
                    complete=False,
                    raw_path=None,
                    projection=None,
                )
                raw = None
            if (
                record["error"] is None
                and record["complete"]
                and type(record["http_status"]) is int
                and 200 <= record["http_status"] < 300
                and raw is not None
            ):
                try:
                    answer = _read_response(raw, record, aliases, credential)
                except _CredentialEcho:
                    record.update(
                        error="credential_echo",
                        complete=False,
                        raw_path=None,
                        projection=None,
                    )
                    raw, answer = None, None
                except (ValueError, KeyError, TypeError, IndexError):
                    record["error"] = "response_protocol_invalid"
            if raw is not None:
                _bytes(directory / "response.raw", raw)
            if answer is None:
                answer = dict(
                    answer_text="",
                    response_status="infra_error",
                    response_violation=None,
                    capture_error=record["error"] or "incomplete_transport_response",
                )
            _private(directory / "response.json", record)
            _private(
                directory / "first_response.json",
                dict(
                    question_id=question["question_id"],
                    request_sha256=question["request_sha256"],
                    **answer,
                ),
            )
            seal_directory(directory)
            (directory / "EVIDENCE_MANIFEST.json").chmod(0o600)
            result = verify_campaign(root, output)
            if answer["response_status"] != "normal":
                break
        result = verify_campaign(root, output)
        if (
            result["metadata"]["status"] == "complete"
            and not (output / "EVIDENCE_MANIFEST.json").exists()
        ):
            _private(output / "summary.json", result["metadata"])
            seal_directory(output)
            (output / "EVIDENCE_MANIFEST.json").chmod(0o600)
        return dict(
            result["metadata"], model_calls_this_invocation=calls, max_calls=max_calls
        )
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)
