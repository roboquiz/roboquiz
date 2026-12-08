"""Resume a frozen first response in a persistent simulator; route HTTP on the host."""

import ast
import copy
import hashlib
import json
from pathlib import Path

from . import backend
from .binding import wire
from .common import ReplayError, file_ref, read, require, verify, write


def execution_stage(stage):
    stage = Path(stage)
    submitted = [p for p in sorted(stage.glob("continuation_[0-9][0-9][0-9]")) if (p / "submission.json").exists()]
    require(all(int(p.name[-3:]) <= 3 for p in submitted), "Engineering recovery limit exceeded")
    return submitted[-1] if submitted else stage


def start_reference_recovery(stage):
    """Repair the proven input-reference schema failure before simulator launch."""
    stage = Path(stage)
    require(not (stage / "result.json").exists(), "Already scored")
    previous = execution_stage(stage)
    proof_path = previous / "prelaunch_failure_proof.json"
    proof = read(proof_path)
    require(proof["passed"] and proof["kind"] == "followup_reference_missing_byte_size", "Unreviewed failure")
    for item in proof["evidence"]:
        verify(item)
    require(not (previous / "execution").exists(), "Simulator had already started")
    status = backend.collect_status(previous)
    require(status["status"] == "Failed", "Previous identity must be terminal Failed")
    index = int(previous.name[-3:]) + 1 if previous.name.startswith("continuation_") else 1
    require(index <= 3, "Engineering recovery limit exceeded")
    target = stage / f"continuation_{index:03d}"
    inputs = read(stage / "execution_inputs.json")
    config = read(stage / "fresh_config.json")
    followup = read(previous / "job_config.json")["followup_service"]
    verify(followup)
    record = dict(
        kind="followup_reference_schema_recovery",
        previous_stage=str(previous),
        failure_proof=file_ref(proof_path),
        first_response=inputs["item"]["response"],
        first_response_resent=False,
        prior_attempt_simulator_started=False,
        physical_or_scientific_inputs_changed=False,
        followup_service=followup,
    )
    if (target / "recovery.json").exists():
        require(read(target / "recovery.json") == record, "Recovery inputs changed")
        require(
            not any((target / name).exists() for name in ("runtime", "submission_attempt.json", "submission.json")),
            "Recovery already submitted",
        )
    else:
        write(target / "recovery.json", record)
    return backend.submit(
        config["run"],
        target,
        stage / "source_case.json",
        "agent",
        response=inputs["item"]["response"]["path"],
        frames=inputs["condition_frames"]["path"],
        outcome=inputs["outcome_protocol"]["path"],
        continuation=True,
        followup_service=followup["path"],
    )


def start_context_recovery(stage, cpu_proof_path):
    """Retry only the diagnosed pre-policy stale value from a skipped source loop."""
    stage = Path(stage)
    require(not (stage / "result.json").exists(), "Already scored")
    previous = execution_stage(stage)
    failure_path = previous / "execution/driver_outcome.json"
    state_path = previous / "execution/agent_state.json"
    failure, state = read(failure_path), read(state_path)
    require(
        failure["exception"]
        in {
            "TypeError('cannot unpack non-iterable NoneType object')",
            "NameError(\"name 'ov' is not defined\")",
            "NameError(\"name 'vis' is not defined\")",
        }
        and "<source_pure_assignment>" in failure["traceback"]
        and failure["actual_policy_calls"] == 0
        and state["actions_executed"] == 0,
        "Not the reviewed pre-policy source context failure",
    )
    require(not (previous / "execution/branch_result.json").exists(), "Measured branch cannot be replaced")
    proof = read(cpu_proof_path)
    verify(proof["runtime"])
    require(
        proof["runtime"]["sha256"] == file_ref(backend.legacy_dir() / "replay_policy_v1.py")["sha256"],
        "Repair runtime changed",
    )
    rows = [r for r in proof["rows"] if r["stage"] == str(stage)]
    require(len(rows) == 1 and rows[0]["passed"], "No exact input CPU qualification")
    row = rows[0]
    require(not any(row["first_response_missing_globals"]), "First response needs unavailable historical values")
    for key in ("source_case", "first_response", "condition_frames"):
        verify(row[key])
    inputs, config = read(stage / "execution_inputs.json"), read(stage / "fresh_config.json")
    require(row["first_response"] == inputs["item"]["response"], "First response changed")
    require(row["condition_frames"] == inputs["condition_frames"], "Intervention changed")
    require(backend.collect_status(previous)["status"] == "Failed", "Previous identity must be terminal")
    index = int(previous.name[-3:]) + 1 if previous.name.startswith("continuation_") else 1
    require(index <= 3, "Engineering recovery limit exceeded")
    target = stage / f"continuation_{index:03d}"
    followup = read(previous / "job_config.json").get("followup_service")
    if followup:
        verify(followup)
    record = dict(
        kind="skipped_loop_stale_source_value_recovery",
        previous_stage=str(previous),
        failure=file_ref(failure_path),
        state=file_ref(state_path),
        cpu_proof=file_ref(cpu_proof_path),
        first_response=inputs["item"]["response"],
        first_response_resent=False,
        prior_actions_executed=0,
        scientific_inputs_changed=False,
        followup_service=followup,
    )
    if (target / "recovery.json").exists():
        require(read(target / "recovery.json") == record, "Recovery inputs changed")
        require(
            not any((target / name).exists() for name in ("runtime", "submission_attempt.json", "submission.json")),
            "Recovery already submitted",
        )
    else:
        write(target / "recovery.json", record)
    return backend.submit(
        config["run"],
        target,
        stage / "source_case.json",
        "agent",
        response=inputs["item"]["response"]["path"],
        frames=inputs["condition_frames"]["path"],
        outcome=inputs["outcome_protocol"]["path"],
        continuation=True,
        followup_service=followup["path"] if followup else None,
    )


def start_source_import_recovery(stage, cpu_proof_path):
    """Repair a proven first-round context error, preserving the invalid old branch."""
    stage = Path(stage)
    require(not (stage / "result.json").exists(), "Already scored; adjudicate before replacing")
    previous = execution_stage(stage)
    require(backend.collect_status(previous)["terminal"], "Previous execution still active")
    branch_path = previous / "execution/branch_result.json"
    branch = read(branch_path)
    decision = branch["decision"]
    errors = [t for t in decision["tools"] if t["result"].get("exception")]
    require(errors and errors[0]["round"] == 1, "Repair only a proven first-response import failure")
    require(
        len([t for t in decision["tools"] if t["round"] == 1]) == 1, "CPU proof must cover the entire first response"
    )
    proof = read(cpu_proof_path)
    require(
        proof["passed"] and proof["new_VLM_requests"] == 0 and proof["robot_calls"] == 0,
        "Exact old response needs a pure-observation CPU proof",
    )
    for key in ("runtime", "case", "response", "condition_frames"):
        verify(proof[key])
    require(
        proof["runtime"]["sha256"] == file_ref(backend.legacy_dir() / "replay_policy_v1.py")["sha256"],
        "Import repair runtime changed",
    )
    restored = {name for row in proof["context"]["restored_source_imports"] for name in row["bindings"]}
    missing = [
        name for name in restored if f"NameError: name '{name}' is not defined" in errors[0]["result"]["exception"]
    ]
    require(len(missing) == 1, "First exception is not a proven missing source import")
    inputs, config = read(stage / "execution_inputs.json"), read(stage / "fresh_config.json")
    require(
        proof["case"] == file_ref(stage / "source_case.json")
        and proof["response"] == inputs["item"]["response"]
        and proof["condition_frames"] == inputs["condition_frames"],
        "Repair input differs",
    )
    code = errors[0]["arguments"]["code"]
    require(hashlib.sha256(code.encode()).hexdigest() == proof["target_code_sha256"], "Failure code differs")
    index = int(previous.name[-3:]) + 1 if previous.name.startswith("continuation_") else 1
    require(index <= 3, "Engineering recovery limit exceeded")
    target = stage / f"continuation_{index:03d}"
    followup = read(previous / "job_config.json").get("followup_service")
    if followup:
        verify(followup)
    record = dict(
        kind="proven_first_response_source_import_recovery",
        previous_stage=str(previous),
        previous_branch=file_ref(branch_path),
        cpu_proof=file_ref(cpu_proof_path),
        repaired_binding=missing[0],
        prior_actions_executed=decision["simulator_state"]["actions_executed"],
        previous_branch_retained=True,
        previous_branch_excluded_reason="source_context_engineering_error",
        first_response=inputs["item"]["response"],
        first_response_resent=False,
        first_response_reexecuted_from_same_anchor=True,
        scientific_inputs_changed=False,
        later_responses_retained_in_previous_execution=True,
        later_responses_reused=False,
        later_requests_reason="Corrected native observation changes the downstream request body",
        model_and_sampling_budget_unchanged=True,
        followup_service=followup,
    )
    if (target / "recovery.json").exists():
        require(read(target / "recovery.json") == record, "Recovery evidence changed")
        require(
            not any((target / name).exists() for name in ("runtime", "submission_attempt.json", "submission.json")),
            "Recovery already attempted; inspect its actual state",
        )
    else:
        require(not target.exists(), "Unexpected recovery identity")
        write(target / "recovery.json", record)
    return backend.submit(
        config["run"],
        target,
        stage / "source_case.json",
        "agent",
        response=inputs["item"]["response"]["path"],
        frames=inputs["condition_frames"]["path"],
        outcome=inputs["outcome_protocol"]["path"],
        continuation=True,
        followup_service=followup["path"] if followup else None,
    )


def start_expired_service_recovery(stage):
    """Reuse the frozen response after a proven pre-policy service health failure."""
    from .followup_route import resolve

    stage = Path(stage)
    require(not (stage / "result.json").exists(), "Already scored")
    previous = execution_stage(stage)
    require(backend.collect_status(previous)["status"] == "Failed", "Prior job is not terminal Failed")
    failure_path, state_path = (previous / "execution" / name for name in ("driver_outcome.json", "agent_state.json"))
    failure, state = read(failure_path), read(state_path)
    require(
        failure.get("exception") == "URLError(TimeoutError('timed out'))"
        and "cap=toolkit.client_factory(service_config).health()" in failure.get("traceback", "")
        and failure.get("actual_policy_calls") == 0
        and state["actions_executed"] == 0,
        "Not a proven pre-policy original-service health timeout",
    )
    require(not (previous / "execution/branch_result.json").exists(), "Do not replace a measured branch")
    config, inputs = read(stage / "fresh_config.json"), read(stage / "execution_inputs.json")
    old_client = read(previous / "job_config.json")["followup_service"]
    verify(old_client)
    renewed, route = resolve(config["run"], old_client["path"])
    require(route is not None, "Timeout lacks a proven expired-service renewal")
    for ref in (inputs["item"]["response"], inputs["condition_frames"], inputs["outcome_protocol"]):
        verify(ref)
    index = int(previous.name[-3:]) + 1 if previous.name.startswith("continuation_") else 1
    require(index <= 3, "Engineering recovery limit exceeded")
    target = stage / f"continuation_{index:03d}"
    record = dict(
        kind="expired_original_service_pre_policy_recovery",
        previous_stage=str(previous),
        failure=file_ref(failure_path),
        zero_control_state=file_ref(state_path),
        first_response=inputs["item"]["response"],
        first_response_resent=False,
        first_response_previously_executed=False,
        scientific_inputs_changed=False,
        renewal=route,
    )
    if (target / "recovery.json").exists():
        require(read(target / "recovery.json") == record, "Recovery evidence changed")
        require(
            not any((target / name).exists() for name in ("runtime", "submission_attempt.json", "submission.json")),
            "Ambiguous recovery attempt",
        )
    else:
        require(not target.exists(), "Unexpected recovery identity")
        write(target / "recovery.json", record)
    return backend.submit(
        config["run"],
        target,
        stage / "source_case.json",
        "agent",
        response=inputs["item"]["response"]["path"],
        frames=inputs["condition_frames"]["path"],
        outcome=inputs["outcome_protocol"]["path"],
        continuation=True,
        followup_service=renewed,
    )


def start_legacy_guard_recovery(stage):
    """Repair only the absent optional adapter attribute before any policy execution."""
    stage = Path(stage)
    require(not (stage / "result.json").exists(), "Already scored")
    previous = execution_stage(stage)
    require(backend.collect_status(previous)["status"] == "Failed", "Original process must be terminal")
    branch_path = previous / "execution/branch_result.json"
    failure = read(branch_path)
    require(
        failure.get("status") == "engineering_error"
        and failure.get("actual_policy_calls") == 0
        and failure.get("exception")
        == repr(AttributeError("'RewardManager' object has no attribute 'prompt_adapters'"))
        and "assert not rm.prompt_adapters" in failure.get("traceback", ""),
        "Unreviewed initialization failure",
    )
    require(not (previous / "execution/agent_state.json").exists(), "Policy environment was already exposed")
    old_runtime = previous / "runtime/replay_legacy_state_v1.py"
    runtime = backend.legacy_dir() / "replay_legacy_state_v1.py"
    old_tree, new_tree = ast.parse(old_runtime.read_text()), ast.parse(runtime.read_text())

    class OptionalAdapter(ast.NodeTransformer):
        changed = 0

        def visit_Attribute(self, node):
            if isinstance(node.value, ast.Name) and node.value.id == "rm" and node.attr == "prompt_adapters":
                self.changed += 1
                return ast.parse('getattr(rm, "prompt_adapters", [])', mode="eval").body
            return self.generic_visit(node)

    patch = OptionalAdapter()
    repaired = patch.visit(old_tree)
    require(patch.changed == 1 and ast.dump(repaired) == ast.dump(new_tree), "Runtime differs beyond reviewed repair")
    inputs, config = read(stage / "execution_inputs.json"), read(stage / "fresh_config.json")
    protocol = read(inputs["outcome_protocol"]["path"])
    require(protocol["family"] == "legacy_native_progress_v1", "Wrong native family")
    for name, ref in protocol["native_modules"].items():
        verify(ref)
        if name.startswith("task."):
            require("PromptTaskMixin" not in Path(ref["path"]).read_text(), "Prompt adapter state remains unqualified")
    for ref in (inputs["item"]["response"], inputs["condition_frames"], inputs["outcome_protocol"]):
        verify(ref)
    index = int(previous.name[-3:]) + 1 if previous.name.startswith("continuation_") else 1
    require(index <= 3, "Engineering recovery limit exceeded")
    target = stage / f"continuation_{index:03d}"
    record = dict(
        kind="legacy_optional_adapter_guard_recovery",
        previous_stage=str(previous),
        failure=file_ref(branch_path),
        original_runtime=file_ref(old_runtime),
        repaired_runtime=file_ref(runtime),
        AST_only_change='rm.prompt_adapters -> getattr(rm, "prompt_adapters", [])',
        first_response=inputs["item"]["response"],
        first_response_resent=False,
        prior_policy_calls=0,
        prior_controls=0,
        scientific_inputs_changed=False,
    )
    if (target / "recovery.json").exists():
        require(read(target / "recovery.json") == record, "Recovery evidence changed")
        require(
            not any((target / n).exists() for n in ["runtime", "submission_attempt.json", "submission.json"]),
            "Ambiguous recovery attempt",
        )
    else:
        require(not target.exists(), "Unexpected recovery identity")
        write(target / "recovery.json", record)
    followup = read(previous / "job_config.json").get("followup_service")
    if followup:
        verify(followup)
    return backend.submit(
        config["run"],
        target,
        stage / "source_case.json",
        "agent",
        response=inputs["item"]["response"]["path"],
        frames=inputs["condition_frames"]["path"],
        outcome=inputs["outcome_protocol"]["path"],
        continuation=True,
        followup_service=followup["path"] if followup else None,
    )


def start_forecast_recovery(stage, service_config):
    """Replay the same first response after a documented missing-service error."""
    stage = Path(stage)
    require(not (stage / "result.json").exists(), "Already scored")
    previous = backend.collect_status(stage)
    require(previous["terminal"], "Prior attempt still active")
    prior = read(stage / "execution/branch_result.json")
    decision = prior["decision"]
    errors = [t["result"]["exception"] for t in decision["tools"] if t["result"].get("exception")]
    require(
        errors and all("subsequent forecast service is not yet bound for this pilot" in e for e in errors),
        "Only the known original-service gap may use this recovery",
    )
    require(0 < decision["simulator_state"]["actions_executed"] <= 250, "Unexpected prior action span")
    inputs = read(stage / "execution_inputs.json")
    config = read(stage / "fresh_config.json")
    target = stage / "continuation_001"
    record = {
        "prior_job": previous,
        "prior_evidence": file_ref(stage / "execution/branch_result.json"),
        "reason": "Restore original LingBot service for subsequent native forecasts",
        "first_response": inputs["item"]["response"],
        "first_response_resent": False,
        "first_response_reexecuted_from_same_anchor": True,
        "prior_actions_executed": decision["simulator_state"]["actions_executed"],
        "followup_service": file_ref(service_config),
        "maximum_recovery_attempts": 1,
        "target_intervention_or_native_actions_changed": False,
    }
    if (target / "recovery.json").exists():
        old_record = read(target / "recovery.json")
        require(
            not any((target / name).exists() for name in ("runtime", "submission_attempt.json", "submission.json")),
            "Recovery already reached execution or submission",
        )
        require(
            all(old_record[key] == record[key] for key in record if key != "prior_job"),
            "Recovery inputs changed while waiting for capacity",
        )
    else:
        write(target / "recovery.json", record)
    return backend.submit(
        config["run"],
        target,
        stage / "source_case.json",
        "agent",
        response=inputs["item"]["response"]["path"],
        frames=inputs["condition_frames"]["path"],
        outcome=inputs["outcome_protocol"]["path"],
        continuation=True,
        followup_service=service_config,
    )


def start(stage):
    stage = Path(stage)
    require(not (stage / "result.json").exists(), "Already scored")
    config = read(stage / "fresh_config.json")
    previous = backend.collect_status(stage)
    require(previous["terminal"], "Prior attempt still active")
    old = stage / "execution"
    if (old / "branch_result.json").exists():
        result = read(old / "branch_result.json")
        require(
            result["decision"]["simulator_state"]["actions_executed"] == 0,
            "Prior motion cannot be replayed as observation recovery",
        )
        evidence = file_ref(old / "branch_result.json")
        reason = "Observation-only first response; archive actual observations and continue in one native session"
    else:
        failure = read(old / "driver_outcome.json")
        evidence = file_ref(old / "driver_outcome.json")
        boot_exit = "the evaluation client exited before its first observation" in failure["exception"]
        if boot_exit:
            require(failure["actual_policy_calls"] == 0, "Prior policy tool execution")
            require(not (old / "agent_state.json").exists(), "Simulator had initialized a policy state")
            require(not (old / "python_context_reconstruction.json").exists(), "Policy initialization already occurred")
            require("Segmentation fault" in (old / "robodojo_eval_client.log").read_text(), "Unreviewed boot failure")
            reason = "Native renderer segfault before first observation; one bounded same-configuration cold retry"
        else:
            require(read(old / "agent_state.json")["actions_executed"] == 0, "Prior motion")
        if boot_exit:
            pass
        elif failure["exception"] == "KeyError('left_arm_joint_state')":
            require(failure["actual_policy_calls"] == 0, "Prior policy tool execution")
            require(not (old / "python_context_reconstruction.json").exists(), "Failure was after initialization")
            reason = (
                "REC prefix metadata is not policy command memory; restore verified native fresh memory "
                "and archived pure function definitions"
            )
        else:
            require("unresolved original Python bindings: ['img', 's']" in failure["exception"], "Unreviewed failure")
            reason = "Scope guard falsely treated function parameters as historical globals; scope-aware repair"
    inputs = read(stage / "execution_inputs.json")
    target = stage / "continuation_001"
    write(
        target / "recovery.json",
        {
            "prior_job": previous,
            "prior_evidence": evidence,
            "reason": reason,
            "first_response": inputs["item"]["response"],
            "first_response_resent": False,
            "first_response_reexecuted_from_same_anchor": True,
            "maximum_response_rounds": 4,
            "maximum_recovery_attempts": 1,
            "new_observations_reach_model_only_after_native_execution": True,
        },
    )
    return backend.submit(
        config["run"],
        target,
        stage / "source_case.json",
        "agent",
        response=inputs["item"]["response"]["path"],
        frames=inputs["condition_frames"]["path"],
        outcome=inputs["outcome_protocol"]["path"],
        continuation=True,
    )


def prepare_followup(stage, mailbox, request_stage=None, *, execution_root=None):
    stage, mailbox = Path(stage), Path(mailbox)
    request_stage = Path(request_stage) if request_stage else mailbox
    outbox = read(mailbox / "outbox.json")
    closed_path = stage / "local_closed_loop_protocol.json"
    forecast_images = None
    if closed_path.exists():
        protocol = read(closed_path)
        require(outbox.get("execution_protocol") == protocol["execution_protocol"], "Wrong continuation protocol")
        require(outbox["protocol"]["sha256"] == file_ref(closed_path)["sha256"], "Closed-loop protocol drift")
        verify(outbox["state_after_round"])
        actual = read(outbox["state_after_round"]["path"])
        require(actual["actions_executed"] == outbox["actions_executed"], "Post-action state mismatch")
        require(
            outbox["persistent_native_toolkit"] and 0 <= outbox["actions_executed"] < protocol["real_control_budget"],
            "Control allowance exceeded",
        )
        require(2 <= outbox["next_round"] <= protocol["response_round_budget"], "Round allowance exceeded")
        if protocol.get("action_goal") and outbox["next_round"] == 3:
            gate = outbox["action_third_reply_gate"]
            require(
                gate["granted"]
                and gate["action_attempted"] is False
                and gate["round"] == 2
                and gate["controls"] == outbox["actions_executed"],
                "Unqualified third reply",
            )
            forecast = gate["forecast"]
            verify(forecast)
            value = read(forecast["path"])
            require(
                value["available"]
                and value["error"] is None
                and value["no_actions_issued"]
                and value["covered_s"] > 0
                and value["anchor_step"] == forecast["anchor_step"] == actual["clock"]["native_client_actions"][0],
                "Third reply needs a valid forecast from the current anchor",
            )
            require(
                len(value["images"]) == len(value["panel_sha256"]) > 0
                and dict(zip(value["images"], value["panel_sha256"])) == forecast["images"],
                "Third-reply forecast images changed",
            )
            forecast_images = set(forecast["images"].values())
    else:
        require(
            outbox["persistent_native_toolkit"] and outbox["actions_executed"] == 0, "Not an observation continuation"
        )
        require(2 <= outbox["next_round"] <= 4, "Round allowance exceeded")
    for ref in outbox["responses"]:
        verify(ref)
    original = read(stage / "request/prepared_request.json")
    body = copy.deepcopy(original)
    appended = copy.deepcopy(outbox["messages"])
    assistants = [m for m in appended if m.get("role") == "assistant"]
    require(len(assistants) == len(outbox["responses"]), "Response/transcript count mismatch")
    for message, ref in zip(assistants, outbox["responses"]):
        actual = read(ref["path"])["response"]["choices"][0]["message"]
        require(
            message.get("tool_calls", []) == actual.get("tool_calls", [])
            and (message.get("content") or "") == (actual.get("content") or ""),
            "Assistant message drift",
        )
        message["reasoning_content"] = actual.get("reasoning_content") or actual.get("reasoning") or ""
    body["messages"] += appended
    require(body["messages"][: len(original["messages"])] == original["messages"], "Original condition history changed")
    images = []
    latest_reply_images = set()
    for message in appended:
        if message["role"] == "assistant":
            latest_reply_images.clear()
        content = message.get("content")
        if isinstance(content, list):
            for part in content:
                if part.get("type") == "image_ref":
                    path = Path(part["image_ref"])
                    root = Path(execution_root) if execution_root is not None else execution_stage(stage) / "execution"
                    path.resolve().relative_to(root.resolve())
                    ref = file_ref(path)
                    images.append(ref)
                    latest_reply_images.add(ref["sha256"])
                    part.clear()
                    part.update(type="image_ref", **ref)
    if forecast_images is not None:
        require(forecast_images <= latest_reply_images, "New forecast images missing from the third-reply request")
    if not (request_stage / "request/prepared_request.json").exists():
        write(request_stage / "request/prepared_request.json", body)
        write(
            request_stage / "request/preparation.json",
            {
                "prepared_body_sha256": hashlib.sha256(json.dumps(wire(body), ensure_ascii=False).encode()).hexdigest(),
                "original_condition_request": file_ref(stage / "request/prepared_request.json"),
                "native_outbox": file_ref(mailbox / "outbox.json"),
                "actual_observation_images": images,
                "frozen_prefix_exact": True,
                "new_messages_only": True,
            },
        )
    else:
        require(read(request_stage / "request/prepared_request.json") == body, "Mailbox request drift")
    return mailbox


def service(stage):
    """Serialize mailbox consumers across the GPU controller and reply worker."""
    import fcntl

    stage = Path(stage)
    with (stage / "continuation_service.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {"status": "continuation_service_busy"}
        return _service_unlocked(stage)


def _same_prefix_state(before, after):
    """Allow the older zero-control records to omit the empty pose array."""
    if before == after:
        return True
    if before.get("actions_executed") == after.get("actions_executed") == 0:
        before, after = copy.deepcopy(before), copy.deepcopy(after)
        for state in (before, after):
            action=state.get("action_step")
            if action is not None and action.get("held_by_control")==[]:
                action.setdefault("target_pose_by_control",[])
        return before == after
    return False


def _same_recorded_prefix(job, prior_job, prior_box, current_box):
    keys = ("actions_executed", "python_cell_index", "responses")
    if any(current_box[k] != prior_box[k] for k in keys):
        return False
    before = read(verify(prior_box["state_after_round"])["path"])
    after = read(verify(current_box["state_after_round"])["path"])
    if _same_prefix_state(before, after):
        return True
    original_step, current_step = before.get("action_step"), after.get("action_step")
    controls = current_box["actions_executed"]
    if not (controls and original_step is not None and current_step is not None
            and "target_pose_by_control" not in original_step
            and len(current_step.get("target_pose_by_control", [])) == controls):
        return False
    protocol = read(job / "local_closed_loop_protocol.json")
    goal = read(verify(protocol["action_goal"])["path"])
    if goal["kind"] != "grasp_and_lift" or goal.get("legacy_contact"):
        return False
    result_path = prior_job / "result.json"
    if not result_path.is_file():
        return False
    old_result = read(result_path)
    if old_result.get("model_controls", 0) < controls or not old_result.get("comparison_eligible"):
        return False
    from gzip import open as gzip_open
    from itertools import islice

    with gzip_open(verify(old_result["physics"])["path"], "rt") as trace:
        poses = [json.loads(frame)["poses"][goal["target"]] for frame in islice(trace, 9, 10 * controls, 10)]
    if len(poses) != controls:
        return False
    original_step["target_pose_by_control"] = poses
    return before == after


def _continuation_timing_changes(stage, original_wire, new_wire):
    """Verify continuation messages, allowing only measured wall-clock metadata to differ."""
    from math import isfinite

    original, current = wire(original_wire), wire(new_wire)
    old_messages, new_messages = original.pop("messages"), current.pop("messages")
    require(original == current and len(old_messages) == len(new_messages), "Continuation request structure changed")
    prefix_length = len(read(stage / "request/prepared_request.json")["messages"])
    changes = []
    for index, (old, new) in enumerate(zip(old_messages, new_messages)):
        if old == new:
            continue
        require(
            index >= prefix_length and old.get("role") == "tool"
            and {k: v for k, v in old.items() if k != "content"}
            == {k: v for k, v in new.items() if k != "content"},
            "Unexpected change to a continuation message",
        )
        old_result, new_result = json.loads(old["content"]), json.loads(new["content"])
        require(
            old_result.keys() == new_result.keys()
            and set(old_result) in ({"cell", "stdout", "stderr", "elapsed_s"},
                                    {"cell", "stdout", "stderr", "elapsed_s", "images"})
            and old_result["stderr"] == new_result["stderr"] == "",
            "Tool result is not a successful recorded cell",
        )
        old_elapsed, new_elapsed = old_result.pop("elapsed_s"), new_result.pop("elapsed_s")
        require(
            all(type(value) in (float, int) and isfinite(value) and value >= 0 for value in (old_elapsed, new_elapsed))
            and old_elapsed != new_elapsed and old_result == new_result,
            "Tool result changed beyond wall-clock timing",
        )
        changes.append(dict(message_index=index, original_elapsed_s=old_elapsed, replay_elapsed_s=new_elapsed))
    return changes


def _restore_balance_wire(stage, mailbox, previous, original_wire, new_wire):
    changes = _continuation_timing_changes(stage, original_wire, new_wire)
    require(changes, "No wall-clock differences established")
    rejected = read(verify(previous["response"])["path"])
    require(rejected["status"] == 402 and "Insufficient Balance" in str(rejected["error"]), "Expected original 402")
    retry = mailbox / "balance_original_wire_001"
    for name in ("prepared_request.json", "preparation.json"):
        source = Path(verify(previous["frozen_request"])["path"]).with_name(name)
        target = retry / "request" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            target.write_bytes(source.read_bytes())
        require(file_ref(target)["sha256"] == file_ref(source)["sha256"], "Original request or proof drifted")
    return retry, changes


def verify_branch_forecast_prefix(job, mailbox, routing_recovery):
    """Check an affected branch's recorded state and original control plan."""
    affected_from = routing_recovery["affected_from_round"]
    prior = read(verify(routing_recovery["outbox"])["path"])
    current = read(mailbox / "outbox.json")
    require(_same_recorded_prefix(job, Path(routing_recovery["prior"]), prior, current),
            "Reconstructed controls or physical state changed before the branch forecast")
    checked = set()
    for item in routing_recovery["lineage"]["consumed"] + routing_recovery["lineage"]["pending"] + routing_recovery["lineage"]["gates"]:
        if item["round"] != affected_from or item["condition_matches"]:
            continue
        if item["forecast_id"] in checked:
            continue
        checked.add(item["forecast_id"])
        old_forecast = Path(verify(item["result"])["path"]).parent
        new_forecast = job / "execution/new_forecasts" / old_forecast.name
        old_spec, new_spec = read(old_forecast / "plan.json"), read(new_forecast / "plan.json")
        require(read(old_forecast / "request.json") == read(new_forecast / "request.json")
                and {k:v for k,v in old_spec.items() if k not in {"plan_id","snapshot_hash"}}
                == {k:v for k,v in new_spec.items() if k not in {"plan_id","snapshot_hash"}},
                "Branch forecast recovery changed the requested plan")
        new_route = read(new_forecast / "service/branch_route.json")
        require(new_route["snapshot_hash"] == new_spec["snapshot_hash"]
                and new_route["plan_id"] == new_spec["plan_id"], "Live forecast route is not bound")
        import numpy as np

        with np.load(old_forecast / "plan.npz", allow_pickle=False) as old_plan, \
                np.load(new_forecast / "plan.npz", allow_pickle=False) as new_plan:
            require(set(old_plan.files) == set(new_plan.files) and all(
                np.array_equal(old_plan[k], new_plan[k]) for k in old_plan.files
            ), "Branch forecast recovery changed native control targets")
        from hashlib import sha256

        with np.load(old_forecast / "service/input_0.npz", allow_pickle=False) as old_input:
            require(sha256(old_input["history_state"][-1].tobytes()).hexdigest()
                    == new_route.get("current_ee20_sha256", new_route["history"][-1]["ee20_sha256"]),
                    "Live branch EE20 differs from the prior forecast input")
    proof = mailbox / "branch_forecast_prefix_verified.json"
    if not proof.exists():
        write(proof, dict(previous=routing_recovery["outbox"], current=file_ref(mailbox / "outbox.json"),
                          unchanged_first_response=routing_recovery["frozen_first_response"],
                          state=verify(current["state_after_round"]), original_plan_and_controls_exact=True))
    return proof


def _diagnostic_prefix(stage, job, mailbox, validation):
    from .legacy.replay_action_validations_v1 import DIAGNOSTIC_PROMPT
    from .transport import send, validate_response

    original = validation["original"]
    continuation = read(verify(original["continuation"])["path"])
    outbox = read(mailbox / "outbox.json")
    index = outbox["next_round"] - 2
    require(index in (0, 1), "Unexpected diagnostic round")
    measured_controls = continuation["round_states"][index]["real_controls_after"]
    if validation.get("joint200_extension"):
        require(outbox["actions_executed"] == measured_controls
                and measured_controls <= original["prefix_controls"], "Diagnostic control prefix changed")
        for ref in (original["native_control_events"], original["source_case"]):
            verify(ref)
        anchor = read(original["source_case"]["path"])["anchor_step"]
        from .common import rows

        def native_prefix(path):
            data = [r for r in rows(path) if r["kind"] == "native_control_boundary"
                    and r["after"]["native_client_actions"][0] <= anchor + measured_controls]
            require([(x["before"]["native_client_actions"],x["after"]["native_client_actions"]) for x in data]
                    == [([i],[i+1]) for i in range(anchor,anchor+measured_controls)], "Native prefix clock differs")
            return [(x["commanded_target"], x["before"]["raw_sim_tick"],x["after"]["raw_sim_tick"],
                     x["before"]["backend_control_tick"],x["after"]["backend_control_tick"]) for x in data]
        current_native = job/"execution/offline_diagnostics/events.jsonl"
        require(native_prefix(current_native) == native_prefix(original["native_control_events"]["path"]),
                "Diagnostic native controls or clock changed")
    else:
        require(outbox["actions_executed"] == 0, "Unexpected diagnostic control prefix")
    for i, replay in enumerate(outbox["round_states"]):
        previous = continuation["round_states"][i]
        keys = ("round", "real_controls_before", "real_controls_after", "python_cell_index",
                "forecast_calls_used", "forecast_windows_used")
        require(all(replay[k] == previous[k] for k in keys)
                and _same_prefix_state(read(verify(replay["state"])["path"]),
                                       read(verify(original["round_states"][i])["path"])),
                "Diagnostic historical state differs")
    for i, response in enumerate(outbox["responses"]):
        require(verify(response)["sha256"] == verify(continuation["responses"][i])["sha256"],
                "Diagnostic historical response differs")
    def exact_messages(old, new):
        def normalized(messages):
            messages = copy.deepcopy(messages)
            for message in messages:
                if message["role"] == "tool":
                    payload = json.loads(message["content"])
                    payload.pop("elapsed_s", None)
                    if (validation.get("joint200_extension")
                            and original["case_id"] == "native_ds_v14_6repair_find_category_outlier_V1_C_01_fbe8125__f001"
                            and original["condition"] == "pelican_sim"
                            and message["tool_call_id"] == "call_00_KGvK3r9TKWHCPoBvaPJ64098"
                            and payload.get("cell") == 11 and set(payload) == {"cell", "value", "stdout", "stderr"}):
                        import re

                        value = payload["value"]
                        if isinstance(value, str) and re.fullmatch(
                                r"<PIL\.Image\.Image image mode=RGB size=640x480 at 0x[0-9a-fA-F]+>", value):
                            payload["value"] = value.rsplit(" at ", 1)[0] + ">"
                    message["content"] = payload
                if isinstance(message.get("content"), list):
                    for part in message["content"]:
                        if part.get("type") == "image_ref":
                            ref = file_ref(part["image_ref"])
                            part.clear()
                            part.update(type="image_ref", sha256=ref["sha256"])
            return messages
        return normalized(old) == normalized(new)
    if index == 0:
        previous_root = Path(verify(original["branch"])["path"]).parent
        old_outbox = read(previous_root / "continuation/round_02/outbox.json")
        require(exact_messages(old_outbox["messages"], outbox["messages"]),
                "First-round images, context, or tool results differ")
        inbox = read(verify(original["second_inbox"])["path"])
        require(verify(inbox["response"]) == verify(original["second_response"]), "Historical second reply differs")
        write(mailbox / "diagnostic_first_round_verified.json", dict(original=original["second_inbox"],
              round_one_state=verify(outbox["state_after_round"])))
        write(mailbox / "inbox.json", inbox)
        return {"status": "continued", "round": mailbox.name, "response": inbox["response"]["path"]}
    require(exact_messages(continuation["messages"], outbox["messages"]),
            "Second-round images, context, or tool results differ")
    require(not outbox["action_third_reply_gate"]["granted"]
            and outbox["action_third_reply_gate"]["diagnostic_execution_opportunity"],
            "Unqualified diagnostic round")
    request = mailbox / "request/prepared_request.json"
    if not request.is_file():
        body = read(verify(original["second_request"])["path"])
        first = read(verify(original["first_request"])["path"])
        require(body["messages"][:len(first["messages"])] == first["messages"], "Historical request prefix differs")
        old_execution = Path(original["branch"]["path"]).parent
        second_assistant = read(verify(original["second_response"])["path"])["response"]["choices"][0]["message"]
        second_messages = copy.deepcopy(continuation["messages"])
        assistant_indices = [i for i,m in enumerate(second_messages) if m["role"] == "assistant"]
        require(len(assistant_indices) == 2, "Historical assistant count differs")
        second_messages = second_messages[assistant_indices[1]:]
        second_messages[0]["reasoning_content"] = second_assistant.get("reasoning_content") or second_assistant.get("reasoning") or ""
        for message in second_messages:
            if isinstance(message.get("content"), list):
                for part in message["content"]:
                    if part.get("type") == "image_ref":
                        path = Path(part["image_ref"])
                        path.resolve().relative_to(old_execution.resolve())
                        part.clear()
                        part.update(type="image_ref", **file_ref(path))
        body["messages"].extend(second_messages)
        body["messages"].append(dict(role="user", content=DIAGNOSTIC_PROMPT))
        write(request, body)
        from .binding import wire_sha
        write(request.with_name("preparation.json"), dict(prepared_body_sha256=wire_sha(body),
              original_second_request=original["second_request"], diagnostic_prompt=DIAGNOSTIC_PROMPT))
    retained = validation.get("retained_third_reply")
    if retained:
        previous = read(verify(retained["inbox"])["path"])
        require(read(verify(previous["request"])["path"]) == read(request)
                and verify(previous["response"]) == verify(retained["response"]),
                "Third-round recovery request changed")
        response = verify(previous["response"])
    else:
        sent = mailbox / "request/send_summary.json"
        if not sent.is_file():
            send(read(stage / "fresh_config.json")["run"], mailbox)
        response = file_ref(read(sent)["response_path"])
    validate_response(read(response["path"]))
    proof = mailbox / "diagnostic_prefix_verified.json"
    if not proof.is_file():
        write(proof, dict(original=original["continuation"], round_two_state=verify(outbox["state_after_round"]),
              original_second_response=original["second_response"], new_response=response,
              exact_images_and_zero_controls=not measured_controls,
              exact_images_and_controls=True, prefix_controls=measured_controls,
              reused_third_reply=bool(retained)))
    write(mailbox / "inbox.json", dict(request=file_ref(request), response=response))
    return {"status": "continued", "round": mailbox.name, "response": response["path"]}


def _restore_push_t_motus_round_two(stage, job, mailbox, retained):
    """Reuse the saved Motus reply only after reproducing the full first-round action."""
    from .transport import validate_response

    old_box = read(verify(retained["outbox"])["path"])
    new_box = read(mailbox / "outbox.json")
    old_physics = Path(verify(retained["physics"])["path"])
    new_physics = job / "execution/action_step_release_physics.jsonl"
    require(mailbox.name == "round_02" and old_box["next_round"] == new_box["next_round"] == 2
            and old_box["actions_executed"] == new_box["actions_executed"] == retained["controls"] == 41
            and _same_recorded_prefix(job, old_physics.parent.parent, old_box, new_box),
            "Motus first-round state changed")
    with old_physics.open() as old_stream, new_physics.open() as new_stream:
        old_samples = [json.loads(line) for line in old_stream]
        new_samples = [json.loads(line) for line in new_stream]
    require(len(old_samples) == len(new_samples) == 41 and old_samples == new_samples,
            "Motus first-round physical trace changed")
    inbox = read(verify(retained["inbox"])["path"])
    current_request = mailbox / "request/prepared_request.json"
    timing = _continuation_timing_changes(stage, read(verify(inbox["request"])["path"]), read(current_request))
    validate_response(read(verify(inbox["response"])["path"]))
    evidence = mailbox / "push_t_motus_reused_round_two.json"
    if not evidence.exists():
        write(evidence, dict(original=retained, physical_trace=file_ref(new_physics),
                             state=verify(new_box["state_after_round"]), request=file_ref(current_request),
                             response=inbox["response"], timing_changes=timing, new_http_requests=0))
    write(mailbox / "inbox.json", inbox)
    return {"status": "continued", "round": mailbox.name, "response": inbox["response"]["path"]}


def _service_unlocked(stage):
    from .transport import send, validate_response

    stage = Path(stage)
    job = execution_stage(stage)
    frozen_protocol = stage / "local_closed_loop_protocol.json"
    if frozen_protocol.exists():
        require(
            read(job / "job_config.json").get("local_closed_loop_protocol") == file_ref(frozen_protocol),
            "Job is not bound to the stage's frozen continuation protocol",
        )
    for mailbox in sorted((job / "execution/continuation").glob("round_*")):
        if not (mailbox / "outbox.json").exists() or (mailbox / "inbox.json").exists():
            continue
        if frozen_protocol.is_file():
            validation = read(frozen_protocol).get("isolated_validation")
            if validation and validation["kind"] == "execution_opportunity_v1":
                try:
                    return _diagnostic_prefix(stage, job, mailbox, validation)
                except Exception as error:
                    gap = mailbox / "parity_gap.json"
                    if not gap.is_file():
                        write(gap, dict(error=repr(error), validation=validation["kind"]))
                    raise
        request_stage = mailbox
        if (mailbox / "request/requests").exists() and not (mailbox / "request/send_summary.json").exists():
            failed = list((mailbox / "request/requests").glob("response_*.json"))
            require(len(failed) == 1, "Ambiguous failed transport")
            record = read(failed[0])
            wire_failure = record["error"] == "ReplayError: Wire/endpoint mismatch"
            read_timeout = record["error"] == "TimeoutError: The read operation timed out"
            require(record["status"] is None and (wire_failure or read_timeout), "Unreviewed transport failure")
            request_stage = mailbox / "transport_recovery_001"
            if not (request_stage / "recovery.json").exists():
                write(
                    request_stage / "recovery.json",
                    {
                        "failure": file_ref(failed[0]),
                        "network_request_sent": not wire_failure,
                        "server_completion_unknown": read_timeout,
                        "cause": (
                            "Native gateway adds missing assistant reasoning field before serialization"
                            if wire_failure
                            else "No HTTP response returned within the fixed 600-second read timeout"
                        ),
                        "repair": (
                            "Bind actual response reasoning before freezing continuation wire body"
                            if wire_failure
                            else "One same-body retry; preserve the unanswered request and unknown charge"
                        ),
                        "model_and_sampling_configuration_changed": False,
                    },
                )
        if frozen_protocol.exists():
            run = Path(read(stage / "fresh_config.json")["run"])
            if (run / "branch_forecast_protocol_v1.json").is_file():
                from .forecast_lineage import require_mailbox_route

                condition = read(stage / "fresh_config.json")["condition"]
                require_mailbox_route(condition, job / "execution", read(mailbox / "outbox.json"))
        prepare_followup(stage, mailbox, request_stage)
        config = read(job / "job_config.json")
        if frozen_protocol.is_file():
            validation = read(frozen_protocol).get("isolated_validation") or {}
            retained = validation.get("retained_pilot_round_two")
            if retained and mailbox.name == "round_02":
                old_box = read(verify(retained["outbox"])["path"])
                new_box = read(mailbox / "outbox.json")
                old_inbox = read(verify(retained["inbox"])["path"])
                require(all(new_box[k] == old_box[k] for k in
                            ("actions_executed", "python_cell_index", "next_round", "responses"))
                        and _same_prefix_state(read(verify(old_box["state_after_round"])["path"]),
                                               read(verify(new_box["state_after_round"])["path"])),
                        "Pilot GT recovery changed first-round physical state")
                old_request = read(verify(old_inbox["request"])["path"])
                timing = _continuation_timing_changes(stage, old_request,
                        read(request_stage / "request/prepared_request.json"))
                validate_response(read(verify(old_inbox["response"])["path"]))
                write(mailbox / "retained_pilot_round_two.json", dict(original=retained,
                      state=verify(new_box["state_after_round"]), timing_changes=timing, new_http_requests=0))
                write(mailbox / "inbox.json", old_inbox)
                return {"status": "continued", "round": mailbox.name, "response": old_inbox["response"]["path"]}
        retained_push_t = config.get("resident_dispatch_recovery", {}).get("push_t_motus_prefix")
        if retained_push_t:
            try:
                return _restore_push_t_motus_round_two(stage, job, mailbox, retained_push_t)
            except ReplayError as error:
                gap = mailbox / "parity_gap.json"
                if not gap.exists():
                    write(gap, dict(error=repr(error), original=retained_push_t))
                raise
        probe_recovery = config.get("resident_probe_region_recovery")
        if probe_recovery and probe_recovery.get("first_invalid_round") == 2 and mailbox.name == "round_02":
            from .common import ReplayError

            prior = read(verify(probe_recovery["outbox"])["path"])
            old_inbox = read(verify(probe_recovery["inbox"])["path"])
            current = read(mailbox / "outbox.json")
            require(all(current[k] == prior[k] for k in ("next_round", "actions_executed",
                                                        "python_cell_index", "responses"))
                    and _same_prefix_state(read(verify(prior["state_after_round"])["path"]),
                                           read(verify(current["state_after_round"])["path"])),
                    "SDK probe repair changed the original first-round simulator state")
            prior_request = read(verify(old_inbox["request"])["path"])
            current_request = request_stage / "request/prepared_request.json"
            try:
                timing = _continuation_timing_changes(stage, prior_request, read(current_request))
            except ReplayError as error:
                marker = mailbox / "probe_repair_observation_changed.json"
                if not marker.exists():
                    write(marker, dict(previous_request=old_inbox["request"], current_request=file_ref(current_request),
                          original_response=old_inbox["response"], prefix_state_unchanged=True, reason=str(error)))
            else:
                validate_response(read(verify(old_inbox["response"])["path"]))
                marker = mailbox / "probe_repair_reply_reused.json"
                if not marker.exists():
                    write(marker, dict(previous=probe_recovery["outbox"], current=file_ref(mailbox / "outbox.json"),
                          reused_response=old_inbox["response"], timing_changes=timing))
                write(mailbox / "inbox.json", old_inbox)
                return {"status": "continued", "round": mailbox.name, "response": old_inbox["response"]["path"]}
        routing_recovery = config.get("resident_branch_forecast_recovery")
        if routing_recovery and mailbox.name == "round_02" and routing_recovery["affected_from_round"] == 3:
            old_inbox = read(verify(routing_recovery["frozen_second_inbox"])["path"])
            old_request = read(verify(old_inbox["request"])["path"])
            rebuilt = read(request_stage / "request/prepared_request.json")
            original_box = Path(routing_recovery["prior"]) / "execution/continuation/round_02/outbox.json"
            prior = read(original_box)
            current = read(mailbox / "outbox.json")
            require(_same_recorded_prefix(job, Path(routing_recovery["prior"]), prior, current),
                    "Unchanged round 2 state differs")
            from .common import ReplayError

            try:
                timing = _continuation_timing_changes(stage, old_request, rebuilt)
            except ReplayError as error:
                # The same controls and state can re-render a different valid observation.
                # Ask from this first changed causal request and rebuild all later rounds.
                changed = mailbox / "branch_forecast_observation_changed.json"
                if not changed.exists():
                    write(changed, dict(previous_request=old_inbox["request"],
                        current_request=file_ref(request_stage / "request/prepared_request.json"),
                        original_second_response=old_inbox["response"], prefix_state_unchanged=True,
                        new_policy_prefix_from_round=2, reason=str(error)))
            else:
                validate_response(read(verify(old_inbox["response"])["path"]))
                proof = mailbox / "branch_forecast_prefix_verified.json"
                if not proof.exists():
                    write(proof, dict(previous=file_ref(original_box), current=file_ref(mailbox / "outbox.json"),
                        reused_response=old_inbox["response"], timing_changes=timing))
                write(mailbox / "inbox.json", old_inbox)
                return {"status": "continued", "round": mailbox.name, "response": old_inbox["response"]["path"]}
        if routing_recovery and mailbox.name == f"round_{routing_recovery['affected_from_round']:02d}":
            restarted = (mailbox.parent / "round_02/branch_forecast_observation_changed.json").exists()
            if not restarted:
                verify_branch_forecast_prefix(job, mailbox, routing_recovery)
        import_recovery = config.get("resident_source_import_recovery")
        if import_recovery and mailbox.name == "round_02":
            for ref in (import_recovery["prior_branch"], import_recovery["outbox"], import_recovery["inbox"],
                        import_recovery["balance"]):
                verify(ref)
            old_box, new_box = read(import_recovery["outbox"]["path"]), read(mailbox / "outbox.json")
            old_inbox = read(import_recovery["inbox"]["path"])
            original = read(verify(old_inbox["request"])["path"])
            rebuilt = read(request_stage / "request/prepared_request.json")
            require(all(new_box[k] == old_box[k] for k in
                        ("actions_executed", "python_cell_index", "next_round", "responses"))
                    and new_box["actions_executed"] == 0
                    and read(verify(old_box["state_after_round"])["path"])
                    == read(verify(new_box["state_after_round"])["path"]),
                    "Restoring the import changed the first-round simulator state")
            timing = _continuation_timing_changes(stage, original, rebuilt)
            validate_response(read(verify(old_inbox["response"])["path"]))
            qualification = mailbox / "source_import_reuse.json"
            if not qualification.exists():
                write(qualification, dict(original=import_recovery, reused_request=old_inbox["request"],
                    reused_response=old_inbox["response"], timing_changes=timing,
                    original_state=old_box["state_after_round"], reconstructed_state=new_box["state_after_round"],
                    reconstructed_request=file_ref(request_stage / "request/prepared_request.json")))
            write(mailbox / "inbox.json", old_inbox)
            return {"status": "continued", "round": mailbox.name, "response": old_inbox["response"]["path"]}
        restart = config.get("resident_balance_restart")
        if restart:
            previous = read(verify(restart)["path"])
            if mailbox.name == previous["round"]:
                original_box = read(verify(previous["outbox"])["path"])
                new_box = read(mailbox / "outbox.json")
                original_state = read(verify(original_box["state_after_round"])["path"])
                new_state = read(verify(new_box["state_after_round"])["path"])
                original_wire = read(verify(previous["frozen_request"])["path"])
                new_wire = read(request_stage / "request/prepared_request.json")
                require(all(new_box[k] == original_box[k] for k in
                            ("actions_executed", "python_cell_index", "next_round", "responses"))
                        and new_state == original_state, "Replayed first round differs from original simulator state")
                exact_wire = wire(original_wire) == wire(new_wire)
                replay_request = file_ref(request_stage / "request/prepared_request.json")
                timing_changes = []
                if not exact_wire:
                    request_stage, timing_changes = _restore_balance_wire(stage, mailbox, previous, original_wire, new_wire)
                qualification = mailbox / "official_balance_prefix_verified.json"
                if not qualification.exists():
                    write(qualification, dict(prior=restart, original_state=original_box["state_after_round"],
                        current_state=new_box["state_after_round"], same_transcript_wire=exact_wire,
                        replay_request=replay_request, timing_changes=timing_changes,
                        sent_request=file_ref(request_stage / "request/prepared_request.json"),
                        controls=new_box["actions_executed"], first_response=new_box["responses"][0]))
        if not (request_stage / "request/send_summary.json").exists():
            send(read(stage / "fresh_config.json")["run"], request_stage)
        sent = read(request_stage / "request/send_summary.json")
        validate_response(read(sent["response_path"]))
        temporary = mailbox / "inbox.writing"
        write(
            temporary,
            {
                "response": file_ref(sent["response_path"]),
                "request": file_ref(request_stage / "request/prepared_request.json"),
            },
        )
        temporary.rename(mailbox / "inbox.json")
        return {"status": "continued", "round": mailbox.name, "response": sent["response_path"]}
    return {"status": "no_pending_observation"}


def collect(stage):
    from .pipeline import finish_execution

    stage = Path(stage)
    job = execution_stage(stage)
    status = backend.collect_status(job)
    if not status["terminal"]:
        return status
    require(status["status"] == "Succeeded", "Continuation job failed; preserve evidence")
    config, inputs = read(stage / "fresh_config.json"), read(stage / "execution_inputs.json")
    prep = dict(read(config["preparation"]["path"]), path=config["preparation"]["path"])
    return finish_execution(stage, job / "execution", inputs["item"], prep)
