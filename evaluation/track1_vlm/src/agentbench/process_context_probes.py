"""Sealed C2/C3 branches of historical controller requests, without simulation.

This protocol is intentionally separate from the fresh-observer campaign. The
original ordered conversation/media remain unchanged. Optional public referents
are question-provided assistance, never claimed to be historical knowledge.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

from .gateway import (
    GENERATION_FIELDS,
    GatewayChatTransport,
    generation_parameters,
)
from .process_grounding import ground_scene, remap_action, action_has_grounding
from .process_identity import PROVIDERS, VERSION_FIELDS
from .process_probes import (
    _action_valid,
    _materialize_prefix,
    _sampled_source,
    select_candidates,
)
from .process_questions import build_c2_question, build_c3a_question, build_c3b_question
from .process_semantics import SemanticSession
from .storage import (
    file_sha,
    fingerprint,
    read_json,
    seal_directory,
    write_new,
)

CONTEXT_MODE = "controller_context_replay.v1"
REFERENT_MODE = "controller_context_with_public_referents.v1"
QUESTION_SCHEMA = "agentbench.controller-context-question.v1"
PROBE_SCHEMA = "agentbench.controller-context-probes.v1"
CAMPAIGN_SCHEMA = "agentbench.controller-context-campaign.v1"
SCORE_SCHEMA = "agentbench.controller-context-score.v1"
SUPPLEMENT_POLICY = "current_frame_public_instance_anchors.v1"
QA_POLICY = dict(
    revision="controller_context_readonly_qa.v1",
    tool_choice="none",
    original_tools_retained=True,
    physical_dispatch=False,
    image_reencoding=False,
    independent_question_branches=True,
    additional_images=False,
)
TEMPLATES = {
    "C2": "Using your retained controller conversation through this checkpoint and the supplied stage vocabulary, identify the currently active task stage. Return exactly one stage ID.",
    "C3A": "Using your retained controller conversation through this checkpoint and any explicitly supplied current-frame identity assistance, choose one candidate high-level action that is valid next. Multiple candidates may be valid; return exactly one action ID.",
    "C3B": "Using your retained controller conversation through this checkpoint, the operator definitions and any explicitly supplied current-frame identity assistance, generate one valid next high-level action as JSON with skill, object and parameter.",
}
RESPONSE_CONTRACT = dict(
    format="Exactly one JSON object without a code fence or explanation.",
    cutoff="Use retained historical context and the declared checkpoint supplement only; no later response or state is supplied.",
    independence="Each question forks independently from the same original retained controller context. No answers from another QA branch are included.",
    scope="Identify one current stage or choose/generate one next action. Do not run tools, continue control or return a remaining plan.",
    identity_assistance="Any public referents supplement is question-provided assistance, not historical model knowledge.",
)
STIMULUS_PROTOCOL_SHA256 = fingerprint(
    dict(
        version="agentbench.controller-context-vqa.v1",
        templates=TEMPLATES,
        response_contract=RESPONSE_CONTRACT,
        qa_policy=QA_POLICY,
        modes=[CONTEXT_MODE, REFERENT_MODE],
        supplement_policy=SUPPLEMENT_POLICY,
    )
)
_CARRIER_MARKER = "source steps/tools/paths are exact: "
_QUESTION_FIELDS = {
    "answer_protocol_version",
    "answer_protocol_sha256",
    "question_type",
    "dimension",
    "checkpoint_id",
    "question_en",
    "response_contract",
    "answer_schema",
    "stage_definitions",
    "task_category",
    "candidate_actions",
    "operators",
    "public_objects",
}
MODEL_CONFIG_FIELDS = (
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
        "diagnostic_only",
        "pilot_only",
        "omit_undeclared_reasoning_effort",
        "omit_output_token_limit",
        "stop_on_output_truncation",
        "image_transport",
    }
)


class ContextCampaignInvalid(ValueError):
    category = "controller_context_campaign_invalid"


def _fail(reason):
    raise ContextCampaignInvalid(reason)


def _bundle(path):
    from .controller_context_export import load_controller_context_bundle

    return load_controller_context_bundle(path)


def _restore(path):
    from .controller_context_export import restore_controller_context_payload

    return restore_controller_context_payload(path)


def current_context_views(payload, native_tick, source=None):
    """Locate current original physical-camera carriers; do not add old images."""
    found = {}
    if source is not None:
        observation = source.get("current_observation") or {}
        if observation.get("native_tick", native_tick) != native_tick:
            _fail("context_current_observation_tick_mismatch")
        transport = source.get("image_transport") or {}
        converted = {
            row.get("source_data_url_sha256"): row.get("transmitted_data_url_sha256")
            for row in transport.get("images", [])
        }
        for item in observation.get("images", []):
            reference = item.get("source_reference") or {}
            digest = reference.get("data_url_sha256")
            digest = converted.get(digest, digest)
            camera = item.get("camera", reference.get("camera"))
            camera = "cam_head" if camera == "cam_high" else camera
            if (
                camera not in {"cam_head", "cam_left_wrist", "cam_right_wrist"}
                or not digest
            ):
                continue
            for descriptor in source.get("images", []):
                if descriptor.get("data_url_sha256") != digest:
                    continue
                path = descriptor["payload_path"]
                if (
                    len(path) < 5
                    or path[:1] != ["messages"]
                    or path[2:3] != ["content"]
                ):
                    _fail("context_current_image_payload_path_invalid")
                message_index, content_index = path[1], path[3]
                block = payload["messages"][message_index]["content"][content_index]
                value = block["image_url"]
                url = value["url"] if isinstance(value, dict) else value
                if hashlib.sha256(url.encode()).hexdigest() != digest:
                    _fail("context_current_image_mapping_mismatch")
                found[camera] = dict(
                    camera=camera,
                    source="historical_request",
                    message_index=message_index,
                    content_index=content_index,
                    data_url_sha256=digest,
                )
    for message_index, message in enumerate(payload.get("messages", [])):
        if message.get("role") != "user" or not isinstance(
            message.get("content"), list
        ):
            continue
        blocks = message["content"]
        images = [(i, b) for i, b in enumerate(blocks) if b.get("type") == "image_url"]
        for block in blocks:
            text = block.get("text", "")
            if block.get("type") != "text" or _CARRIER_MARKER not in text:
                continue
            try:
                references = json.loads(text.split(_CARRIER_MARKER, 1)[1])["references"]
            except (ValueError, TypeError, KeyError):
                continue
            if not isinstance(references, list) or len(references) != len(images):
                continue
            for reference, (content_index, image) in zip(references, images):
                if (
                    not isinstance(reference, dict)
                    or reference.get("step_id") != native_tick
                    or reference.get("tool") not in {"robodojo_start", "robodojo_act"}
                ):
                    continue
                camera = reference.get("camera")
                camera = "cam_head" if camera == "cam_high" else camera
                if camera not in {"cam_head", "cam_left_wrist", "cam_right_wrist"}:
                    continue
                value = image.get("image_url")
                url = value.get("url") if isinstance(value, dict) else value
                if not isinstance(url, str) or not url.startswith("data:image/"):
                    _fail("current_context_image_invalid")
                found[camera] = dict(
                    camera=camera,
                    source="historical_request",
                    message_index=message_index,
                    content_index=content_index,
                    data_url_sha256=hashlib.sha256(url.encode()).hexdigest(),
                )
    return found


def qa_configuration(metadata, config, *, diagnostic=False):
    """Freeze the original route/version/generation; disable only tool dispatch."""
    if not isinstance(config, dict) or set(config) - MODEL_CONFIG_FIELDS:
        _fail("context_unknown_or_credential_model_configuration_field")

    def credential_fields(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if str(key).lower() in {
                    "api_key",
                    "authorization",
                    "credential",
                    "credentials",
                    "token",
                    "access_token",
                }:
                    _fail("context_credential_model_configuration_field")
                credential_fields(item)
        elif isinstance(value, list):
            for item in value:
                credential_fields(item)

    credential_fields(config)
    source = metadata["source"]
    identity = source["candidate_identity"]
    if (
        source.get("source_diagnostic_only") or source.get("diagnostic_only")
    ) and not diagnostic:
        _fail("diagnostic_source_requires_diagnostic_context_campaign")
    expected = dict(
        model=config.get("model"),
        provider=PROVIDERS.get(config.get("provider")),
        endpoint=config.get("endpoint"),
        accepted_response_models=sorted(config.get("accepted_response_models", [])),
        version={key: config[key] for key in VERSION_FIELDS if key in config},
    )
    original = dict(
        identity,
        provider=PROVIDERS.get(identity.get("provider")),
        accepted_response_models=sorted(identity.get("accepted_response_models", [])),
    )
    if original != expected:
        _fail("context_candidate_route_or_version_mismatch")
    if config.get("retry_count", 0) != 0:
        _fail("context_automatic_retries_forbidden")
    actual = source["controller_generation"]
    if not isinstance(actual, dict):
        _fail("context_controller_generation_missing")
    declared = generation_parameters(config)
    for key, value in declared.items():
        if key != "tool_choice" and (key not in actual or actual[key] != value):
            _fail("context_controller_generation_mismatch")
    stage = copy.deepcopy(config)
    stage.pop("generation", None)
    stage.pop("extra_body", None)
    for key in GENERATION_FIELDS:
        stage.pop(key, None)
        if key in actual:
            stage[key] = copy.deepcopy(actual[key])
    stage["tool_choice"] = "none"
    # These images already are the final transmitted encodings of the source.
    stage["image_transport"] = None
    stage["retry_count"] = 0
    return stage


def _question(legacy, mode, snapshot_id, supplement):
    question = {
        key: copy.deepcopy(value)
        for key, value in legacy.items()
        if key in _QUESTION_FIELDS
    }
    question.update(
        schema=QUESTION_SCHEMA,
        context_mode=mode,
        snapshot_id=snapshot_id,
        qa_policy=copy.deepcopy(QA_POLICY),
        public_supplement=copy.deepcopy(supplement),
        question_en=TEMPLATES[legacy["question_type"]],
        response_contract=copy.deepcopy(RESPONSE_CONTRACT),
        typed_answer_schema_protocol_sha256=legacy["answer_protocol_sha256"],
        answer_protocol_version="agentbench.controller-context-vqa.v1",
        answer_protocol_sha256=STIMULUS_PROTOCOL_SHA256,
    )
    question["public_input_sha256"] = fingerprint(question)
    return question


def _legacy_question(kind, prefix, checkpoint, values):
    if kind == "C2":
        return build_c2_question(prefix, checkpoint, values["stage_definitions"])
    if kind == "C3A":
        return build_c3a_question(
            prefix,
            checkpoint,
            values["candidate_actions"],
            public_objects=values.get("public_objects"),
        )
    if kind == "C3B":
        return build_c3b_question(
            prefix, checkpoint, values["operators"], values["public_objects"]
        )
    _fail("unsupported_context_question")


def build_controller_context_probes(
    context_bundle, output, *, diagnostic=False, with_public_referents=True
):
    """Use same-tick 25-task GT; retain exclusions without paid inference."""
    metadata = _bundle(context_bundle)
    source = metadata["source"]
    if (
        source.get("source_diagnostic_only") or source.get("diagnostic_only")
    ) and not diagnostic:
        _fail("diagnostic_source_requires_diagnostic_context_probes")
    context_bundle = Path(context_bundle).resolve(strict=True)
    output = Path(output).resolve()
    episode = Path(source["episode"]).resolve(strict=True)
    if any(
        output.is_relative_to(p) or p.is_relative_to(output)
        for p in (context_bundle, episode)
    ):
        _fail("context_probe_output_must_be_outside_sources")
    if output.exists():
        raise FileExistsError(output)
    session = SemanticSession(episode)
    tick, snapshot = source["native_tick"], source["snapshot_id"]
    semantics = session.at(tick)
    if (
        semantics["source_bindings"]["source_manifest_sha256"]
        != source["source_manifest_sha256"]
    ):
        _fail("context_semantic_source_seal_mismatch")
    mode = REFERENT_MODE if with_public_referents else CONTEXT_MODE
    output.mkdir(parents=True)
    current = _sampled_source(session, tick, [tick])
    prefix = _materialize_prefix(episode, output / "current-evidence", current, [tick])
    existing_views = current_context_views(_restore(context_bundle), tick, source)
    grounding = ground_scene(episode, prefix, semantics["public"]["operators"])
    catalogue = grounding["public_objects"] if with_public_referents else []
    mapping = grounding["mapping"] if with_public_referents else {}
    operators = (
        grounding["operators"]
        if with_public_referents
        else semantics["public"]["operators"]
    )
    actions = [remap_action(a, mapping) for a in semantics["private"]["legal_actions"]]
    space = [remap_action(a, mapping) for a in semantics["private"]["action_space"]]
    ids = {row["object_id"] for row in catalogue}

    def grounded(action):
        return _action_valid(action, operators, ids) and (
            action_has_grounding(action, grounding)
            if with_public_referents
            else action.get("object") is None
            and not any(
                key in (action.get("parameter") or {})
                for key in ("target", "object", "reference_object")
            )
        )

    complete = bool(actions) and all(grounded(action) for action in actions)
    candidates, legal_ids = select_candidates(
        actions if complete else [],
        [a for a in space if grounded(a)],
        [session.receipt["episode_id"], snapshot, mode],
    )
    definitions = [
        row
        for row in semantics["public"]["stage_definitions"]
        if row["stage_id"] != "COMPLETE"
    ]
    frame = session._read_frame(tick)[0]
    terminal = semantics["private"]["current_stage"] == "COMPLETE" or frame.get(
        "reward_state", {}
    ).get("environment", {}).get("end_flag") == [True]
    if tick:
        ack = read_json(episode / session.receipt["actions"][tick - 1]["path"])
        terminal = (
            terminal or ack.get("terminated") is True or ack.get("success") is True
        )
    supplement = None
    if with_public_referents:
        images = []
        for descriptor in prefix["frames"][0]["images"]:
            camera = descriptor["camera"]
            if camera in existing_views:
                images.append(existing_views[camera])
        supplement = dict(
            schema="agentbench.controller-context-referents.v1",
            policy=SUPPLEMENT_POLICY,
            native_tick=tick,
            catalogue_sha256=fingerprint(catalogue),
            images=images,
            disclosure="Question-provided identity assistance; not historical model knowledge. Current-frame projections do not assert visibility, grasp, task roles or legal actions.",
        )
    rows = []
    for kind in ("C2", "C3A", "C3B"):
        reasons = list(
            semantics["eligibility"]["C2" if kind == "C2" else "C3"]["reasons"]
        )
        if terminal:
            reasons.append("terminal_checkpoint_execution_reported_separately")
        if kind != "C2" and not complete:
            reasons.append(
                "context_legal_action_has_no_public_object_or_affordance_reference"
            )
        if kind == "C3A" and candidates is None:
            reasons.append("four_distinct_typed_candidates_unavailable")
        if kind != "C2" and len(existing_views) != 3:
            reasons.append("current_context_physical_views_incomplete")
        eligible = (
            semantics["eligibility"]["C2" if kind == "C2" else "C3"]["eligible"]
            and not reasons
        )
        root = output / "probes" / f"{snapshot}-{kind}"
        (root / "private").mkdir(parents=True, mode=0o700)
        question = None
        reference = dict(
            question_type=kind,
            eligibility=dict(
                status="eligible" if eligible else "ineligible",
                reasons=sorted(set(reasons)),
            ),
            reached=True,
        )
        if kind == "C2":
            reference.update(
                correct_stage_id=semantics["private"]["current_stage"],
                stage_ids=[s["stage_id"] for s in definitions],
            )
        if eligible:
            values = dict(
                stage_definitions=definitions,
                candidate_actions=candidates,
                operators=operators,
                public_objects=catalogue,
            )
            question = _question(
                _legacy_question(kind, prefix, snapshot, values),
                mode,
                snapshot,
                supplement if kind != "C2" else None,
            )
            if kind == "C2":
                reference.update(
                    correct_stage_id=semantics["private"]["current_stage"],
                    stage_ids=[s["stage_id"] for s in definitions],
                )
            elif kind == "C3A":
                reference.update(legal_action_ids=legal_ids)
            else:
                reference.update(references=actions, partial_credit=[])
            write_new(root / "public/question.json", question)
        provenance = dict(
            schema=PROBE_SCHEMA,
            context_mode=mode,
            context_bundle=str(context_bundle),
            context_manifest_sha256=file_sha(context_bundle / "EVIDENCE_MANIFEST.json"),
            task_name=session.receipt["task_name"],
            episode_id=session.receipt["episode_id"],
            layout_id=source["rollout_identity"]["layout_id"],
            snapshot_id=snapshot,
            native_tick=tick,
            source=copy.deepcopy(source),
            semantic_bindings=semantics["source_bindings"],
            task_spec_sha256=semantics["task_spec_sha256"],
            diagnostic_only=bool(
                diagnostic
                or source.get("source_diagnostic_only")
                or source.get("diagnostic_only")
            ),
            supplement_sha256=(
                fingerprint(question["public_supplement"])
                if question and question["public_supplement"]
                else None
            ),
            retired_images_added=False,
            evaluator_event_history_added=False,
            future_action_used_as_reference=False,
        )
        write_new(root / "private/reference.json", reference)
        write_new(root / "private/source.json", provenance)
        write_new(root / "private/contract_prefix.json", prefix)
        write_new(root / "private/semantics.json", semantics)
        write_new(root / "private/grounding.json", grounding)
        seal_directory(root)
        rows.append(
            dict(
                question_type=kind,
                probe_root=str(root),
                eligible=eligible,
                reasons=sorted(set(reasons)),
                probe_manifest_sha256=file_sha(root / "EVIDENCE_MANIFEST.json"),
            )
        )
    report = dict(
        schema=PROBE_SCHEMA,
        context_mode=mode,
        context_bundle=str(context_bundle),
        snapshot_id=snapshot,
        native_tick=tick,
        rows=rows,
        eligible_items=sum(r["eligible"] for r in rows),
        excluded_items=sum(not r["eligible"] for r in rows),
        model_inference_calls=0,
        physical_control_steps_added=0,
    )
    write_new(output / "probes.json", report)
    seal_directory(output)
    return report


def _validate_question(question, prefix):
    if question.get("schema") != QUESTION_SCHEMA or question.get(
        "context_mode"
    ) not in {CONTEXT_MODE, REFERENT_MODE}:
        _fail("context_question_protocol_mismatch")
    legacy = _legacy_question(
        question["question_type"], prefix, question["checkpoint_id"], question
    )
    rebuilt = _question(
        legacy,
        question["context_mode"],
        question["snapshot_id"],
        question["public_supplement"],
    )
    if rebuilt != question:
        _fail("context_question_contract_mismatch")
    supplement = question["public_supplement"]
    if supplement is not None:
        if set(supplement) != {
            "schema",
            "policy",
            "native_tick",
            "catalogue_sha256",
            "images",
            "disclosure",
        }:
            _fail("context_supplement_unknown_or_missing_fields")
        if (
            supplement["schema"] != "agentbench.controller-context-referents.v1"
            or supplement["native_tick"] != prefix["cutoff_step"]
        ):
            _fail("context_supplement_schema_or_tick_invalid")
        if not isinstance(supplement["images"], list) or len(supplement["images"]) != 3:
            _fail("context_supplement_current_three_views_required")
        if {image.get("camera") for image in supplement["images"]} != {
            "cam_head",
            "cam_left_wrist",
            "cam_right_wrist",
        }:
            _fail("context_supplement_camera_mapping_invalid")
        for image in supplement["images"]:
            if image.get("source") != "historical_request":
                _fail("context_supplement_additional_images_forbidden")
            allowed = (
                {
                    "camera",
                    "source",
                    "message_index",
                    "content_index",
                    "data_url_sha256",
                }
                if image.get("source") == "historical_request"
                else {"camera", "path", "sha256", "source"}
            )
            if set(image) != allowed:
                _fail("context_supplement_image_fields_invalid")


def prepare_context_request(
    historical, question, public_root, config, *, transport=None
):
    """Append one question without changing any retained historical message."""
    body = copy.deepcopy(historical)
    body["tool_choice"] = "none"
    supplement = question.get("public_supplement")
    content = [
        dict(
            type="text",
            text="Read-only process question on this historical branch. Do not operate tools or continue robot control. Return only the answer JSON for the question. No response from this QA branch affects the original episode.\n"
            + json.dumps(
                question, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            ),
        )
    ]
    for image in (supplement or {}).get("images", []):
        if image["source"] == "historical_request":
            try:
                block = historical["messages"][image["message_index"]]["content"][
                    image["content_index"]
                ]
                value = block["image_url"]
                url = value["url"] if isinstance(value, dict) else value
                if hashlib.sha256(url.encode()).hexdigest() != image["data_url_sha256"]:
                    raise ValueError()
            except (KeyError, IndexError, TypeError, ValueError):
                _fail("context_supplement_historical_image_mismatch")
        else:
            _fail("context_supplement_image_source_invalid")
    body["messages"].append(dict(role="user", content=content))
    transport = transport or GatewayChatTransport(
        config,
        (
            None
            if config["provider"] == "local-openai"
            else "configuration-validation-only"
        ),
    )
    prepared = transport.prepare_payload(copy.deepcopy(body))
    if prepared != body or prepared.get("tool_choice") != "none":
        _fail("context_qa_transport_changed_frozen_payload")
    wire = json.dumps(
        prepared, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode()
    if len(wire) > 60_000_000:
        _fail("context_qa_request_size")
    return prepared, wire
