"""One-shot ID24 process QA over verified inert requests; no control handlers.

Transport, raw response parsing, durable dispatch intent, registry claims and
first-answer reconstruction reuse native16. Only the case bundle and campaign
bindings are ID24-specific. Importing this module never invokes a model.
"""
from __future__ import annotations

import copy
import fcntl
import hashlib
import os
from pathlib import Path

from ..config import api_key_for
from ..storage import file_sha, fingerprint, read_json, seal_directory, verify_directory
from ..native16 import PROTOCOL, Native16Invalid
from ..native16.protocol import same_json, strict_json_loads
from ..native16.pipeline import _safe
from ..native16.qa import (
    JOB_SCHEMA, _ID, _profile, _generation, _select_questions, _saved_selection, _safe_campaign,
    _job, _claim, _sync_directory, _private, _bytes, _contains_secret,
    _read_response, _CredentialEcho,
    _capture_implementation as _native_capture_implementation,
)
from .process_archive import validate_id24_bundle

SCHEMA = "agentbench.id24.qa-campaign.v1"


def _capture_implementation():
    result = _native_capture_implementation()
    result["agentbench.id24.process_qa"] = file_sha(Path(__file__))
    result["agentbench.id24.process_archive"] = file_sha(Path(__file__).with_name("process_archive.py"))
    return result


def _bundle(root):
    root = Path(root).resolve(strict=True)
    validation = validate_id24_bundle(root)
    bundle = read_json(root / "bundle.json")
    if bundle.get("diagnostic_only"):
        raise Native16Invalid("qa_diagnostic_bundle_not_formal")
    if not bundle.get("source_run"):
        raise Native16Invalid("id24_qa_source_run_config_unbound")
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
            Path(bundle["source_run"]).resolve().parent / ".id24-qa-registry"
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


def verify_id24_campaign(bundle, campaign):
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


def run_id24_campaign(bundle, output, *, resume=False, max_calls=None, question_ids=None):
    """Ask each eligible frozen request at most once; resume never reasks it."""
    from ..native16.qa_transport import preflight_profile, request_projection, transmit

    if type(resume) is not bool or (
        max_calls is not None and (type(max_calls) is not int or max_calls < 0)
    ):
        raise Native16Invalid("qa_resume_or_max_calls_invalid")
    root, frozen, validation, profile, public, source, aliases, questions = _bundle(
        bundle
    )
    selected, selection = _select_questions(frozen, questions, question_ids)
    # A full non-arrival ledger and explicit zero-call preparation must work
    # offline without loading credentials or starting a provider preflight.
    will_dispatch = bool(selected) and max_calls != 0
    capability = preflight_profile(profile) if will_dispatch else {"supported": True}
    if capability.get("supported") is not True:
        raise Native16Invalid(
            "qa_profile_preflight_failed:" + str(capability.get("error"))
        )
    if will_dispatch and profile.provider == "codex-app-server":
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
            existing = verify_id24_campaign(root, output)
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
            credential = api_key_for(profile) if will_dispatch else None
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
            verify_id24_campaign(root, output)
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
            result = verify_id24_campaign(root, output)
            if answer["response_status"] != "normal":
                break
        result = verify_id24_campaign(root, output)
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
