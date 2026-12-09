"""ID24 sealed episode selection and inert process requests.

Reuses native16's audited file, context, delivery and predicate readers. This
module changes only case/source/instruction binding; the old catalogue and
source verifier remain untouched. No provider, policy action or simulation call.
"""

from __future__ import annotations

import copy
import re
from pathlib import Path

from ..native16.archive import (
    ARCHIVE, _source, _json, _descriptor, _model_identity, _native_frames,
    _formal_outcome, _events, _press_segments, _context, _boundary,
    _delivery, _images_proven, _terminal_context, _manifest_path,
    load_checkpoint_state, restore_checkpoint,
)
from ..native16.pipeline import _output, _private, _public_question, _request, _safe, _implementation, _candidate_key
from ..process_semantics import AUDITED_NATIVE_SHA256
from ..snapshot_v3.evidence import SnapshotEvidenceInvalid
from ..storage import file_sha, fingerprint, read_json, seal_directory, verify_directory, write_new, case_digest
from .instructions import model_instruction
from .process import build_process_catalog, compile_process_checkpoint, select_process_slots, score_process_answer


# The public simulator and the paper simulator have distinct reward and layout implementations.
# Keep explicit pins so a modified checkout cannot certify its own process evidence.
ROBOQUIZ_NATIVE_SHA256 = {
    "env/reward_manager/func_parser.py": "0f35b81f6268ee43cc6b7b4b172907a0b3acf4308407db236e4902f87c1f07d4",
    "env/reward_manager/reward_manager.py": "2ca2c1ef55e3ca42189c512c114cdaf1eaf4d4b3dbee20ad593c4deecd38c0ff",
    "env/scene_manager/layout_manager.py": "62ca3840fe4ec5e4931f0586bc47cd7391731a84aaf63158b37b71e4690947d4",
    "utils/transformer.py": "73de4f5e1e0ff60d4f2e1aaf6104368e8f919269facb68b4fa0344d35bc08cbe",
}


def _selector_source_pins(case):
    from .roboquiz import is_roboquiz

    return ROBOQUIZ_NATIVE_SHA256 if is_roboquiz(case) else AUDITED_NATIVE_SHA256


def _verify_case_instruction(case, result, receipt):
    expected = model_instruction(case)
    text = result.get("instruction")
    text = text.get("model_facing") if isinstance(text, dict) else text
    if (not isinstance(receipt, dict) or receipt.get("episode_id") != result["episode_id"]
        or text != expected["text"]
        or any(receipt.get(k) != expected[k] for k in (
            "case_contract_sha256", "policy_sha256", "text", "original_text",
            "original_instruction_sha256", "model_instruction_sha256", "rule", "changed"))):
        raise SnapshotEvidenceInvalid("id24_episode_instruction_receipt_mismatch")


def _verify_registration(catalog, registration):
    triggers = [slot["trigger"] for slot in catalog["slots"]]
    mode = triggers[0]["mode"]
    if mode == "native_check_segment":
        if _press_segments(registration) != [t["consumed_check_count"] for t in triggers]:
            raise SnapshotEvidenceInvalid("id24_native_press_segments_mismatch")
    elif mode != "native_success":
        meta = registration.get("score_meta", [{}])[0]
        if meta.get("mode") != mode or meta.get("gradient") != [t["native_score_value"] for t in triggers]:
            raise SnapshotEvidenceInvalid("id24_native_score_gradient_mismatch")


def inspect_id24_episode(episode, case_record):
    """Bind native consumed milestones to their first real returned context."""
    catalog = build_process_catalog(case_record)
    if not catalog["applicable"]:
        raise SnapshotEvidenceInvalid("id24_process_not_applicable")
    task, layout = catalog["private_task_spec"], catalog["private_layout_spec"]
    root, entries = _source(episode)
    result = _json(root, "result.json", entries)
    name = task.get("task", task.get("task_name"))
    if (
        result.get("task_name") != name
        or result.get("layout_id") != layout["layout_id"]
    ):
        raise SnapshotEvidenceInvalid("episode_frozen_scene_identity_mismatch")
    worker = _json(root, "controller/minimax_workspace/worker.json", entries)
    identity = _model_identity(root, entries, result, worker)
    reasons = []
    if result.get("status") == "infra_error":
        reasons.append("source_episode_infra_error")
    elif (
        result.get("status") not in {"success", "failure"}
        and result.get("schema") != "agentbench.episode-result.v2"
    ):
        reasons.append("source_episode_not_finished")
    if (
        result.get("validation_fixture") is True
        or result.get("diagnostic_only") is True
        or worker.get("diagnostic_only") is True
        or worker.get("pilot_only") is True
        or worker.get("flow_smoke_single_action") is True
        or result.get("execution", {}).get("pilot_native_control_budget") is not None
        or any(
            key in entries
            for key in (
                "controller/pilot_budget_config.json",
                "controller/pilot_control_budget.json",
                "private/native_action_probe_config.json",
            )
        )
    ):
        reasons.append("source_is_diagnostic")
    provenance = _json(root, "private/initial_provenance.json", entries)
    if (provenance.get("id24_case_contract_sha256") != case_digest(case_record)
        or provenance.get("id24_case_id") != case_record["case_id"]
        or provenance.get("mode") != "live_simulator"
        or provenance.get("simulator_initialized") is not True):
        raise SnapshotEvidenceInvalid("id24_episode_case_or_live_reset_mismatch")
    native = _json(root, "private/native_sources.json", entries)
    source = task.get("native_source", {})
    expected = {**_selector_source_pins(case_record),
                f"task/RoboDojo/tasks/{name}.py": source.get("sha256")}
    for filename, digest in expected.items():
        descriptor = native.get("source_archive", {}).get(filename)
        if not digest or not descriptor or descriptor.get("sha256") != digest:
            raise SnapshotEvidenceInvalid("native_selector_source_pin_mismatch")
        _descriptor(root, descriptor, entries)
    contract = _json(root, "private/process_capture_contract.json", entries)
    if contract.get("episode_id") not in (None, result["episode_id"]) or contract.get(
        "task_name"
    ) not in (None, name):
        raise SnapshotEvidenceInvalid("process_capture_contract_identity_invalid")
    registration = contract.get("native_reward_registration")
    if not isinstance(registration, dict):
        raise SnapshotEvidenceInvalid("native_registration_missing")
    frames = _native_frames(root, entries, result)
    instruction_name = "private/instruction_normalization.json"
    instruction_receipt = (
        _json(root, instruction_name, entries) if instruction_name in entries else None
    )
    _verify_case_instruction(case_record, result, instruction_receipt)
    _verify_registration(catalog, registration)
    formal_outcome = _formal_outcome(root, entries, result, len(frames) - 1)
    events = _events(task, layout, registration, frames, formal_outcome)
    actual = []
    exclusions = []
    boundary_identity = dict(
        episode_id=result["episode_id"], candidate_identity=identity
    )
    request_names = sorted(
        name
        for name in entries
        if re.fullmatch(rf"{ARCHIVE}/requests/[0-9]{{6,}}\.json", name)
    )
    candidates = []
    previous_tick = -1
    for filename in request_names if events else []:
        header = _json(root, filename, entries)
        anchor = header.get("anchor", {})
        tick = anchor.get("native_tick")
        if type(tick) is not int or tick < previous_tick or tick >= len(frames):
            raise SnapshotEvidenceInvalid("context_native_clock_invalid")
        previous_tick = tick
        sid = Path(filename).stem
        if f"{ARCHIVE}/dispatches/{sid}.json" not in entries:
            exclusions.append(
                dict(snapshot_id=sid, reason="prepared_request_is_audit_only")
            )
            continue
        if anchor.get("phase") == "act" and anchor.get("tool_call", 0) >= 1:
            candidates.append((filename, header))
    selected = set()
    for event in events:
        candidate = next(
            (
                item
                for item in candidates
                if item[1]["anchor"]["native_tick"] >= event["native_event_step"]
            ),
            None,
        )
        if candidate is not None:
            selected.add(candidate[0])
    for filename in sorted(selected):
        sid = Path(filename).stem
        receipt, payload = _context(root, sid, entries)
        snapshot = receipt["snapshot"]
        reason = _boundary(snapshot, payload, boundary_identity)
        if receipt["dispatch_status"] == "prepared_not_dispatched":
            exclusions.append(
                dict(snapshot_id=sid, reason="prepared_request_is_audit_only")
            )
            continue
        if reason in {
            "not_a_current_observation_act_boundary",
            "completed_observation_transaction_missing",
        }:
            exclusions.append(dict(snapshot_id=sid, reason=reason))
            continue
        proof = _delivery(root, sid, receipt, identity, entries)
        if reason:
            proof["reasons"] = sorted(set([*proof["reasons"], reason]))
            proof["eligible"] = False
        current_images = _images_proven(payload, snapshot)
        actual.append((snapshot, proof, current_images))
    actual.sort(key=lambda item: int(item[0]["snapshot_id"]))
    grouped = {}
    terminal = None
    if "private/controller_terminal/record.json" in entries:
        terminal = _terminal_context(root, entries, identity)
    for event in events:
        match = next(
            (
                item
                for item in actual
                if item[0]["anchor"]["native_tick"] >= event["native_event_step"]
            ),
            None,
        )
        if match is None:
            if (
                terminal is not None
                and terminal["metadata"]["cutoff_native_step"]
                >= event["native_event_step"]
            ):
                meta = terminal["metadata"]
                sid = meta["snapshot_id"]
                row = grouped.setdefault(
                    sid,
                    dict(
                        snapshot_id=sid,
                        snapshot_kind="terminal_delivery",
                        cutoff_native_step=meta["cutoff_native_step"],
                        historical_wire_sha256=meta["historical_wire_sha256"],
                        native_event_ids=[],
                        native_event_steps=[],
                        event_stage_ids=[],
                        eligible=not reasons,
                        reasons=copy.deepcopy(reasons),
                        delivery=dict(
                            eligible=True,
                            reasons=[],
                            normal_response_proven=False,
                            delivery_status="real_passive_terminal_return",
                        ),
                    ),
                )
                row["native_event_ids"].append(event["native_event_id"])
                row["native_event_steps"].append(event["native_event_step"])
                row["event_stage_ids"].append(event["stage_id"])
                continue
            sid = f"blocked-{event['native_event_id']}"
            row = grouped.setdefault(
                sid,
                dict(
                    snapshot_id=None,
                    snapshot_kind="missing_return",
                    cutoff_native_step=event["native_event_step"],
                    historical_wire_sha256=None,
                    native_event_ids=[],
                    native_event_steps=[],
                    event_stage_ids=[],
                    eligible=False,
                    reasons=sorted(
                        set(
                            [
                                *reasons,
                                "no_subsequent_actual_complete_request",
                                "terminal_capture_required_if_episode_ended",
                            ]
                        )
                    ),
                ),
            )
        else:
            snapshot, proof, images = match
            sid = snapshot["snapshot_id"]
            cutoff = snapshot["anchor"]["native_tick"]
            if cutoff >= len(frames):
                raise SnapshotEvidenceInvalid("context_cutoff_outside_native_frames")
            rs = sorted(
                set(
                    [
                        *reasons,
                        *proof["reasons"],
                        *([] if images else ["current_observation_images_not_proven"]),
                    ]
                )
            )
            row = grouped.setdefault(
                sid,
                dict(
                    snapshot_id=sid,
                    snapshot_kind="decision_boundary",
                    cutoff_native_step=cutoff,
                    historical_wire_sha256=snapshot["wire_sha256"],
                    native_event_ids=[],
                    native_event_steps=[],
                    event_stage_ids=[],
                    eligible=not rs,
                    reasons=rs,
                    delivery=proof,
                ),
            )
        row["native_event_ids"].append(event["native_event_id"])
        row["native_event_steps"].append(event["native_event_step"])
        row["event_stage_ids"].append(event["stage_id"])
    common = dict(
        episode_id=result["episode_id"],
        task_name=name,
        layout_id=layout["layout_id"],
        source_manifest_sha256=file_sha(_manifest_path(root)),
    )
    for row in grouped.values():
        row.update(common)
        row["completed_stage_ids"] = [
            slot["stage_id"]
            for slot in layout["slots"]
            if any(
                e["stage_id"] == slot["stage_id"]
                and e["native_event_step"] <= row["cutoff_native_step"]
                for e in events
            )
        ]
        row["observation_delays"] = [
            row["cutoff_native_step"] - tick for tick in row["native_event_steps"]
        ]
    instruction = result.get("instruction")
    instruction = (
        instruction.get("model_facing")
        if isinstance(instruction, dict)
        else instruction
    )
    return dict(
        schema="agentbench.id24.archive-selection.v1",
        case_id=case_record["case_id"],
        case_contract_sha256=case_digest(case_record),
        **common,
        source_root=str(root),
        episode=str(root),
        result=result,
        source_identity=dict(
            model_identity=identity,
            episode_id=result["episode_id"],
            source_manifest_sha256=common["source_manifest_sha256"],
        ),
        model_identity=identity,
        instruction=instruction,
        registration=registration,
        native_source_pins=expected,
        formal_outcome=formal_outcome,
        events=events,
        checkpoints=list(grouped.values()),
        reasons=reasons,
        verified=not reasons,
        diagnostic_only="source_is_diagnostic" in reasons,
        exclusions=exclusions,
        native_frame_count=len(frames),
        model_inference_calls=0,
        physical_control_steps_added=0,
    )



def _trace_from_selection(case, selection):
    catalog = build_process_catalog(case)
    if (selection.get("verified") is not True
        or selection.get("case_contract_sha256") != case_digest(case)):
        raise SnapshotEvidenceInvalid("id24_selection_not_verified")
    events = []
    for original in selection["events"]:
        trigger = catalog["slots"][original["entry_index"]]["trigger"]
        event = {
            "episode_id": selection["episode_id"], "native_step_id": original["native_event_step"],
            "mode": trigger["mode"], "consumed": True,
            "sha256": fingerprint({"event": original, "sealed_episode": selection["source_manifest_sha256"]}),
        }
        if trigger["mode"] == "native_success":
            event.update(end_flag=True, success=True)
        elif trigger["mode"] == "native_check_segment":
            event["consumed_check_count"] = trigger["consumed_check_count"]
        else:
            event.update(native_score_entry_index=original["entry_index"], native_score_value=trigger["native_score_value"])
        events.append(event)
    returns = [
        {"episode_id": selection["episode_id"], "native_step_id": q["cutoff_native_step"],
         "delivered": True, "context_sha256": q["historical_wire_sha256"],
         "qualified": q["eligible"]}
        for q in selection["checkpoints"]
        if q["snapshot_kind"] in {"decision_boundary", "terminal_delivery"}
        and q.get("historical_wire_sha256")
    ]
    return {
        "id24_binding": {"case_contract_sha256": case_digest(case),
            "source_task_sha256": case["runtime"]["task_source"]["sha256"],
            "episode_id": selection["episode_id"], "archive_verified": True},
        "native_events": sorted(events, key=lambda e: e["native_step_id"]),
        "real_returns": sorted(returns, key=lambda r: r["native_step_id"]),
        "sealed": True, "event_archive_complete": True,
    }


def load_id24_checkpoint_state(episode, checkpoint, selection, case_record):
    """Use the existing causal loader then attach verified ID24 event bindings."""
    if checkpoint.get("eligible") is not True:
        raise SnapshotEvidenceInvalid("id24_checkpoint_context_unqualified")
    view = load_checkpoint_state(episode, checkpoint, selection)
    view.update(_trace_from_selection(case_record, selection))
    view["context_sha256"] = checkpoint["historical_wire_sha256"]
    return view


def _implementation_bindings():
    result = _implementation()
    root = Path(__file__).parents[1]
    for name in (
        "id24/process_archive.py", "id24/process.py", "id24/questions.py", "id24/instructions.py",
        "data/id24.questions.v1.json", "data/id24.instruction-normalization.v1.json",
    ):
        result["agentbench/" + name] = file_sha(root / name)
    return result


def build_id24_episode(episode, case_record, output, *, source_run=None):
    """Freeze one real episode's complete slot ledger and ready inert requests.

    This is a zero-call operation. A reached checkpoint without verified
    context/grounding stays blocked with null scores; only a sealed non-arrival
    is zero. Model identities and original contexts come from the source seal.
    """
    catalog = build_process_catalog(case_record)
    if not catalog["applicable"]:
        raise SnapshotEvidenceInvalid("id24_process_not_applicable")
    selection = inspect_id24_episode(episode, case_record)
    if not selection["verified"]:
        raise SnapshotEvidenceInvalid("id24_source_episode_unqualified:" + ";".join(selection["reasons"]))
    implementation = _implementation_bindings()
    episode = Path(episode).resolve(strict=True)
    if source_run is None:
        source_run = next((p for p in episode.parents if (p / "run.json").is_file()), None)
    if source_run is not None:
        source_run = Path(source_run).resolve(strict=True)
        if not episode.is_relative_to(source_run) or (source_run / "run.json").is_symlink() or not (source_run / "run.json").is_file():
            raise SnapshotEvidenceInvalid("id24_process_source_run_not_bound")
    selected = select_process_slots(case_record, _trace_from_selection(case_record, selection))
    output = _output(output, [episode, Path(__file__).parent])
    _private(output / "private/case.json", case_record)
    _private(output / "private/selection.json", selection)
    _private(output / "private/catalogue.json", catalog)
    slots = copy.deepcopy(selected["slots"])
    by_stage = {slot["stage_id"]: slot for slot in slots}
    for slot in slots:
        slot["C2_score"] = slot["C3_score"] = slot["score"]
    questions = []
    for checkpoint in selection["checkpoints"]:
        bound = [by_stage[s] for s in checkpoint["event_stage_ids"]]
        qid = "id24q_" + fingerprint({"case": case_digest(case_record), "episode": selection["episode_id"], "checkpoint": checkpoint})[:24]
        record = {"question_id": qid, "slot_ids": [s["slot_id"] for s in bound], "eligible": False,
                  "reasons": list(checkpoint["reasons"]), "checkpoint": checkpoint}
        for slot in bound:
            slot.update(question_id=qid, status="reached_reference_blocked", C2_score=None, C3_score=None)
        if checkpoint["eligible"]:
            qroot = output / "questions" / qid
            try:
                view = load_id24_checkpoint_state(episode, checkpoint, selection, case_record)
                compilation = compile_process_checkpoint(case_record, view)
                # The external question key is stable for the frozen archive;
                # keep the compiler's internal selection key as audit evidence.
                compilation["archive_question_id"] = qid
                _private(qroot / "private/compilation.json", compilation)
                record["compilation_path"] = str((qroot / "private/compilation.json").relative_to(output))
                record["reasons"] = sorted({r for dimension in ("C2", "C3") for r in compilation["eligibility"][dimension]["reasons"]})
                if compilation["dispatch_ready"]:
                    admissibility = score_process_answer("{}", compilation)
                    if not (admissibility["C2_eligible"] and admissibility["C3_eligible"]):
                        raise SnapshotEvidenceInvalid("id24_reference_schema_unqualified")
                    context = restore_checkpoint(episode, checkpoint, qroot / "private/context")
                    historical = read_json(_safe(qroot / "private/context", context["payload_path"]))
                    question = _public_question(catalog, compilation, view["instruction"])
                    request = _request(historical, question)
                    write_new(qroot / "public/question.json", question)
                    _private(qroot / "private/request.json", request)
                    record.update(eligible=True, request_path=str((qroot / "private/request.json").relative_to(output)),
                                  request_sha256=file_sha(qroot / "private/request.json"),
                                  public_question_path=str((qroot / "public/question.json").relative_to(output)),
                                  context_metadata=context)
                    for slot in bound:
                        slot.update(status="ready", reasons=[])
            except (ValueError, OSError, KeyError, TypeError, RuntimeError) as error:
                record["reasons"].append("id24_checkpoint_qualification_failed:" + str(error))
        for slot in bound:
            if slot["status"] != "ready":
                slot["reasons"] = record["reasons"] or ["reference_not_qualified"]
        questions.append(record)
    bundle = {
        "schema": "agentbench.id24.process-bundle.v1", "protocol": catalog["protocol"],
        "case_id": case_record["case_id"], "case_contract_sha256": case_digest(case_record),
        "episode_id": selection["episode_id"], "source_episode": str(Path(episode).resolve()),
        "source_manifest_sha256": selection["source_manifest_sha256"],
        "model_identity": selection["model_identity"], "slots": slots, "questions": questions,
        "model_id": _candidate_key(selection["model_identity"]),
        "source_run": str(source_run) if source_run else None,
        "source_run_config_sha256": file_sha(source_run / "run.json") if source_run else None,
        "diagnostic_only": False,
        "implementation_sources": implementation, "implementation_sha256": fingerprint(implementation),
        "model_calls": 0, "physical_control_steps_added": 0,
    }
    if _implementation_bindings() != implementation:
        raise SnapshotEvidenceInvalid("id24_process_implementation_changed_during_build")
    _private(output / "bundle.json", bundle)
    _private(output / "answers-template.json", {"schema": "agentbench.id24.process-answers.v1", "bundle_sha256": file_sha(output / "bundle.json"), "records": []})
    seal_directory(output)
    return validate_id24_bundle(output)


def validate_id24_bundle(path):
    root = Path(path).resolve(strict=True)
    verify_directory(root)
    bundle = read_json(root / "bundle.json")
    if (bundle.get("schema") != "agentbench.id24.process-bundle.v1"
        or bundle.get("model_calls") != 0 or bundle.get("physical_control_steps_added") != 0
        or bundle.get("implementation_sources") != _implementation_bindings()
        or bundle.get("implementation_sha256") != fingerprint(bundle["implementation_sources"])):
        raise SnapshotEvidenceInvalid("id24_process_bundle_contract_changed")
    case = read_json(root / "private/case.json")
    if case_digest(case) != bundle["case_contract_sha256"]:
        raise SnapshotEvidenceInvalid("id24_process_bundle_case_changed")
    catalog = build_process_catalog(case)
    if read_json(root / "private/catalogue.json") != catalog:
        raise SnapshotEvidenceInvalid("id24_process_bundle_catalogue_changed")
    selection = inspect_id24_episode(bundle["source_episode"], case)
    if (selection != read_json(root / "private/selection.json") or not selection["verified"]
        or bundle["source_manifest_sha256"] != selection["source_manifest_sha256"]
        or bundle["episode_id"] != selection["episode_id"] or bundle["model_identity"] != selection["model_identity"]):
        raise SnapshotEvidenceInvalid("id24_process_bundle_source_selection_changed")
    selected = select_process_slots(case, _trace_from_selection(case, selection))
    original_slots = {s["slot_id"]: s for s in selected["slots"]}
    if bundle.get("source_run") is not None:
        source = Path(bundle["source_run"]) / "run.json"
        if source.is_symlink() or not source.is_file() or file_sha(source) != bundle["source_run_config_sha256"]:
            raise SnapshotEvidenceInvalid("id24_process_source_run_changed")
    slots = {slot["slot_id"]: slot for slot in bundle["slots"]}
    if len(slots) != len(bundle["slots"]) or set(slots) != {s["slot_id"] for s in catalog["slots"]}:
        raise SnapshotEvidenceInvalid("id24_process_bundle_slot_scope_changed")
    for sid, slot in slots.items():
        original = original_slots[sid]
        if original["status"] == "unreached":
            if slot["status"] != "unreached" or slot["C2_score"] != 0 or slot["C3_score"] != 0:
                raise SnapshotEvidenceInvalid("id24_process_bundle_nonarrival_changed")
        elif slot["status"] not in {"ready", "reached_reference_blocked"} or slot["C2_score"] is not None or slot["C3_score"] is not None:
            raise SnapshotEvidenceInvalid("id24_process_bundle_arrival_erased")
    expected_points = {fingerprint(p): p for p in selection["checkpoints"]}
    if len(bundle["questions"]) != len(expected_points):
        raise SnapshotEvidenceInvalid("id24_process_bundle_checkpoint_scope_changed")
    seen, bound = set(), set()
    for question in bundle["questions"]:
        qid = question["question_id"]
        checkpoint = question["checkpoint"]
        expected_id = "id24q_" + fingerprint({"case": case_digest(case), "episode": selection["episode_id"], "checkpoint": checkpoint})[:24]
        if fingerprint(checkpoint) not in expected_points or qid != expected_id:
            raise SnapshotEvidenceInvalid("id24_process_bundle_checkpoint_changed")
        expected_slots = {s["slot_id"] for s in catalog["slots"] if s["stage_id"] in checkpoint["event_stage_ids"]}
        if len(question["slot_ids"]) != len(expected_slots) or set(question["slot_ids"]) != expected_slots:
            raise SnapshotEvidenceInvalid("id24_process_bundle_checkpoint_slot_changed")
        if qid in seen or bound.intersection(question["slot_ids"]) or not question["slot_ids"]:
            raise SnapshotEvidenceInvalid("id24_process_bundle_duplicate_question_binding")
        seen.add(qid)
        bound.update(question["slot_ids"])
        if any(s not in slots or slots[s].get("question_id") != qid for s in question["slot_ids"]):
            raise SnapshotEvidenceInvalid("id24_process_bundle_slot_question_mismatch")
        if question["eligible"]:
            request = _safe(root, question["request_path"])
            if file_sha(request) != question["request_sha256"]:
                raise SnapshotEvidenceInvalid("id24_process_bundle_request_changed")
            compilation = read_json(_safe(root, question["compilation_path"]))
            view = load_id24_checkpoint_state(bundle["source_episode"], checkpoint, selection, case)
            calculated = compile_process_checkpoint(case, view)
            calculated["archive_question_id"] = qid
            if compilation != calculated:
                raise SnapshotEvidenceInvalid("id24_process_bundle_reference_not_reproducible")
            valid = score_process_answer("{}", compilation)
            if not (compilation.get("dispatch_ready") is True and valid["C2_eligible"] and valid["C3_eligible"]):
                raise SnapshotEvidenceInvalid("id24_process_bundle_reference_unqualified")
            public = read_json(_safe(root, question["public_question_path"]))
            if public != _public_question(catalog, compilation, view["instruction"]):
                raise SnapshotEvidenceInvalid("id24_process_bundle_public_question_changed")
            source_root, entries = _source(bundle["source_episode"])
            if checkpoint["snapshot_kind"] == "terminal_delivery":
                historical = _terminal_context(source_root, entries, selection["model_identity"])["payload"]
            else:
                _, historical = _context(source_root, checkpoint["snapshot_id"], entries)
            if read_json(request) != _request(historical, public):
                raise SnapshotEvidenceInvalid("id24_process_bundle_historical_context_changed")
            import json
            # Preserve the exact public serialization used by the old transport.
            if read_json(request)["messages"][-1] != {"role": "user", "content": json.dumps(public, ensure_ascii=False, allow_nan=False, sort_keys=True)}:
                raise SnapshotEvidenceInvalid("id24_process_bundle_public_request_mismatch")
    if {s["slot_id"] for s in slots.values() if s["status"] in {"ready", "reached_reference_blocked"}} != bound:
        raise SnapshotEvidenceInvalid("id24_process_bundle_reached_slot_unbound")
    return {"schema": "agentbench.id24.process-bundle-validation.v1", "path": str(root), "valid": True,
            "bundle_sha256": file_sha(root / "bundle.json"),
            "case_id": bundle["case_id"], "slots": len(slots), "questions": len(bundle["questions"]),
            "ready": sum(q["eligible"] for q in bundle["questions"]), "model_calls": 0}
