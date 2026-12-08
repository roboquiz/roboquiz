"""A policy-neutral bridge to the scene owner's measured New7 state machine.

It does not create/reset an environment, execute expert controls, or read saved
trajectories. Qualified simulator integration owns construction, contact sensor
initialization and its task-specific visual/particle/rule-window bindings.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import importlib
import inspect
import json
import math
from pathlib import Path

from ..id24.runtime import ID24RuntimeError, NEW7


OWNER_PROVIDERS = {
    "set_button_colors": ("measured_articulation", "ArticulatedContacts"),
    "clear_keyboard_then_close_laptop": ("measured_laptop", "LaptopContacts"),
    "hold_water_mug": ("measured_water", "WaterContacts"),
    "hold_button_until_cue": ("measured_mallet", "MalletContacts"),
}


def read_bound_new7_initial_state(binding: dict) -> dict:
    """Read only the explicitly frozen construction state, not trial evidence."""
    refs = [row for row in binding.get("input_files", [])
            if Path(row["path"]).name == "task_initial_state.json"]
    if len(refs) != 1:
        raise ID24RuntimeError("new7_initial_state_binding_ambiguous")
    payload = Path(refs[0]["path"]).read_bytes()
    if hashlib.sha256(payload).hexdigest() != refs[0]["sha256"]:
        raise ID24RuntimeError("new7_initial_state_file_changed")
    state = json.loads(payload)
    if state.get("task_id") != binding.get("task_name"):
        raise ID24RuntimeError("new7_initial_state_task_mismatch")
    instruction = binding.get("instruction")
    expected = None if instruction is None else (instruction.get("raw_episode_instruction") or instruction.get("text"))
    if instruction is not None and _semantic_ood(binding):
        _verify_semantic_native_state(binding, state, expected)
    elif instruction is not None and state.get("instruction") != expected:
        raise ID24RuntimeError("new7_frozen_instruction_state_mismatch")
    return state


def _semantic_ood(binding: dict) -> bool:
    case_id = str(binding.get("case_id", ""))
    return case_id.startswith("unibench-ood24-v1/") and case_id.rsplit("/", 1)[-1][:1] == "S"


def _bound_json(binding: dict, name: str) -> dict:
    refs = [row for row in binding.get("input_files", []) if Path(row["path"]).name == name]
    if len(refs) != 1:
        raise ID24RuntimeError(f"new7_semantic_{name}_binding_ambiguous")
    payload = Path(refs[0]["path"]).read_bytes()
    if hashlib.sha256(payload).hexdigest() != refs[0]["sha256"]:
        raise ID24RuntimeError(f"new7_semantic_{name}_changed")
    return json.loads(payload)


def _verify_semantic_native_state(binding: dict, state: dict, expected: str) -> None:
    """Semantic OOD keeps the owner's native construction wording.

    The owner's own S recording froze its state machine with the native task
    text (task/bound initial state) and carried the paraphrase only as the
    episode's logical instruction. Accept exactly that relationship.
    """
    bound = _bound_json(binding, "bound_initial_state.json")
    logical = _bound_json(binding, "logical_instruction.json")
    native = state.get("instruction")
    if (not isinstance(native, str) or not native.strip() or bound.get("instruction") != native
            or any(key not in state or bound.get(key) != state[key]
                   for key in ("task_id", "seed", "rule_version", "split"))):
        raise ID24RuntimeError("new7_semantic_native_state_unbound")
    if logical.get("text") != expected:
        raise ID24RuntimeError("new7_frozen_instruction_state_mismatch")


def load_owner_new7_components(binding: dict, source_receipt: dict) -> dict:
    """Load exact scene-owner sensor/validator implementations, never capture.

    The simulator launcher must set its pipeline import path from the execution
    lock before this function is called. An existing import from another tree
    is rejected; this function does not change shared sys.path or reload it.
    """
    if (
        binding.get("task_name") not in NEW7
        or source_receipt.get("status") not in {"sources_verified", "admitted"}
        or source_receipt.get("binding_sha256") != binding.get("binding_sha256")
        or source_receipt.get("case_id") != binding.get("case_id")
    ):
        raise ID24RuntimeError("new7_source_verification_required")
    lock = binding.get("execution_lock") or {}
    sources = {str(Path(row["path"]).resolve()): row["sha256"]
               for row in lock.get("source_files", [])}

    def owned(module_name):
        module = importlib.import_module("robodojo_data_generation.new_scenes." + module_name)
        path = Path(inspect.getsourcefile(module)).resolve(strict=True)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if sources.get(str(path)) != digest:
            raise ID24RuntimeError("new7_imported_owner_source_not_locked")
        return module

    name, class_name = OWNER_PROVIDERS.get(binding["task_name"], (
        "measured_contacts", "MeasuredContacts"))
    provider_type = getattr(owned(name), class_name)
    validator = owned("initialization").validate_initialized
    if provider_type.source_id != lock.get("measured_provider"):
        raise ID24RuntimeError("new7_owner_provider_identity_mismatch")
    return dict(provider_type=provider_type, validate_initialized=validator)


def prepare_new7_trial(
    env, initial_state: dict, *, binding: dict, admission: dict,
    preparation: dict, evidence_provider, validate_initialized,
    purpose="policy",
) -> dict:
    """Bind the already-reset scene and start its native online rule machine.

    The caller supplies the scene-owner's *live* evidence provider and its
    initial-state validator. Neither recorded physics frames nor expert action
    generators can be used here. This is a lifecycle hook, not a full backend.
    """
    task = binding.get("task_name")
    if task not in NEW7 or getattr(env, "task_id", None) != task:
        raise ID24RuntimeError("new7_native_task_mismatch")
    if purpose not in {"policy", "zero_model_qualification"}:
        raise ID24RuntimeError("new7_preparation_purpose_invalid")
    allowed_status = {"admitted"} if purpose == "policy" else {"sources_verified", "admitted"}
    if (
        admission.get("status") not in allowed_status
        or admission.get("binding_sha256") != binding.get("binding_sha256")
        or admission.get("case_id") != binding.get("case_id")
    ):
        raise ID24RuntimeError("new7_runtime_not_admitted")
    if getattr(env, "_agentbench_id24_prepared", False) or getattr(env, "_trial_active", False):
        raise ID24RuntimeError("new7_trial_cannot_be_prepared_twice")
    if (
        preparation.get("case_id") != binding.get("case_id")
        or preparation.get("physical_reset_count") != 1
        or preparation.get("expert_action_count") != 0
        or preparation.get("policy_action_count") != 0
        or preparation.get("future_trajectory_read") is not False
        or preparation.get("initialization_complete") is not True
    ):
        raise ID24RuntimeError("new7_single_reset_preparation_required")
    provider_id = getattr(evidence_provider, "source_id", None)
    expected_provider = (binding.get("execution_lock") or {}).get("measured_provider")
    if (
        not callable(evidence_provider) or not expected_provider
        or provider_id != expected_provider
        or not callable(validate_initialized)
    ):
        raise ID24RuntimeError("new7_measured_provider_or_validator_unbound")
    if initial_state.get("task_id") != task:
        raise ID24RuntimeError("new7_initial_state_task_mismatch")
    if initial_state != read_bound_new7_initial_state(binding):
        raise ID24RuntimeError("new7_initial_state_differs_from_frozen_case")
    # Set before calling native code: a partial failure must not silently retry
    # preparation or reset the same attempt.
    env._agentbench_id24_prepared = True
    actual = env.prepare_new7(deepcopy(initial_state))
    verification = validate_initialized(
        {"initial_state": deepcopy(initial_state)}, deepcopy(actual),
        deepcopy(preparation.get("joint_readbacks", {})))
    if not isinstance(verification, dict) or verification.get("passed") is not True:
        raise ID24RuntimeError("new7_live_initial_state_verification_failed")
    env.begin_new7_trial(evidence_provider)
    return dict(
        schema="agentbench.id24.new7-prepared.v1", case_id=binding["case_id"],
        purpose=purpose, model_execution_allowed=purpose == "policy",
        task_name=task, binding_sha256=binding["binding_sha256"],
        actual_initial_state=actual, verification=verification,
        measured_provider=provider_id, physical_resets_added=0,
        expert_actions_added=0, policy_actions_added=0,
    )


def native_failure_reason(report: dict) -> str | None:
    """Read the source rule machine's null-or-reason failure field unchanged."""
    if not isinstance(report, dict) or "irreversible_failure" not in report:
        raise ID24RuntimeError("new7_native_failure_reason_missing")
    reason = report["irreversible_failure"]
    # Every frozen New7 rules version initializes failed=None and stores the
    # reason supplied to _fail. It does not return a boolean failure field.
    if reason is not None and (not isinstance(reason, str) or not reason.strip()):
        raise ID24RuntimeError("new7_native_failure_reason_invalid")
    return reason


def read_new7_outcome(env) -> dict:
    """Read native online state, preserving binary score identity.

    New7's get_score belongs to the task environment, not reward_manager. A
    binary 100 is not evidence of intermediate subtask completion.
    """
    if not getattr(env, "_agentbench_id24_prepared", False):
        raise ID24RuntimeError("new7_trial_not_prepared")
    report = env.run_reward()
    scores = env.get_score()
    if not isinstance(report, dict) or len(scores) != 1:
        raise ID24RuntimeError("new7_native_outcome_invalid")
    score = float(scores[0])
    success = report.get("success")
    failure = native_failure_reason(report)
    if not isinstance(success, bool) or not math.isfinite(score) or score not in (0.0, 100.0):
        raise ID24RuntimeError("new7_native_binary_score_invalid")
    if (score == 100.0) != success:
        raise ID24RuntimeError("new7_native_score_success_inconsistent")
    if success and failure is not None:
        raise ID24RuntimeError("new7_native_success_failure_inconsistent")
    return dict(
        success=success, native_score=score, process_score=None,
        score_kind="binary_native_success", subtask_events=[],
        native_report=deepcopy(report),
    )
