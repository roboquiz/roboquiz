"""Safety boundaries for the new scene contracts; no simulator/model imports."""

import hashlib
import json
from copy import deepcopy

import pytest

from agentbench.id24.runtime import (
    ID24RuntimeError, NEW7, REUSED17, resolve_runtime, verify_runtime, verify_runtime_sources,
    runtime_implementation_sha256, admit_verified_sources,
)
from agentbench.runtime.id24_new7 import prepare_new7_trial, read_new7_outcome


def ref(path, content="{}", role="initialization"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return dict(path=str(path), sha256=hashlib.sha256(content.encode()).hexdigest(), role=role)


def record(tmp_path, task="build_tower"):
    names = ["episode_manifest.json", "runtime_resolved_config.json", "layout.json"]
    if task in NEW7:
        names += ["task_initial_state.json", "bound_initial_state.json"]
    return dict(
        task_name=task, case_id=f"unibench-id24-v1/{task}/ID1",
        payload_directory=str(tmp_path / "case"), runtime={},
        files=[ref(tmp_path / "case" / name, (
            json.dumps({"task_id": task}) if name == "task_initial_state.json" else "{}"
        )) for name in names],
    )


def locked(tmp_path, task="build_tower"):
    rec = record(tmp_path, task)
    native = tmp_path / "native"
    source = ref(native / "task/RoboDojo/tasks" / f"{task}.py", "# native source\n")
    rec["runtime"]["execution_lock"] = dict(
        schema="agentbench.id24.execution-lock.v1", task_name=task,
        native_root=str(native), pipeline_root=str(tmp_path / "pipeline"),
        source_files=[source], simulator_python=ref(tmp_path / "python", "interpreter"),
        measured_provider="native.contacts.v1",
    )
    binding = resolve_runtime(rec)
    qualification = dict(
        schema="agentbench.id24.runtime-qualification.v1", case_id=binding["case_id"],
        binding_sha256=binding["binding_sha256"], status="passed",
        physical_reset_count=1, expert_action_count=0, model_call_count=0,
        implementation_sha256=runtime_implementation_sha256(),
        checks={key: True for key in binding["required_qualification_checks"]},
    )
    return rec, binding, qualification


def test_resolves_all_tasks_without_admitting_raw_inventory(tmp_path):
    assert len(NEW7 | REUSED17) == 24
    for task in NEW7 | REUSED17:
        binding = resolve_runtime(record(tmp_path / task, task))
        assert binding["admission"] == "requires_source_verification"
        assert binding["reset_count"] == 1
        assert binding["expert_actions_allowed"] is False
    pour = resolve_runtime(record(tmp_path / "pour", "pour_liquid_into_cup"))
    assert pour["score_identity"] == "source_bound_usd_affine"


def test_layout_alone_cannot_admit_special_state(tmp_path):
    binding = resolve_runtime(record(tmp_path, "fold_clothes"))
    with pytest.raises(ID24RuntimeError, match="runtime_initial_state_inputs_missing"):
        verify_runtime(binding)


def test_source_version_is_required_before_qualification(tmp_path):
    binding = resolve_runtime(record(tmp_path))
    with pytest.raises(ID24RuntimeError, match="runtime_source_lock_missing"):
        verify_runtime(binding)


def test_live_source_change_rejected_even_with_old_qualification(tmp_path):
    rec, binding, qualification = locked(tmp_path)
    source = rec["runtime"]["execution_lock"]["source_files"][0]["path"]
    from pathlib import Path
    Path(source).write_text("different native success rule")
    with pytest.raises(ID24RuntimeError, match="runtime_bound_file_changed"):
        verify_runtime(binding, qualification)


def test_qualification_cannot_cross_cases_or_omit_rule_window(tmp_path):
    _, binding, qualification = locked(tmp_path, "hold_button_until_cue")
    qualification["case_id"] = "some-other-case"
    with pytest.raises(ID24RuntimeError, match="runtime_physical_qualification_mismatch"):
        verify_runtime(binding, qualification)
    qualification["case_id"] = binding["case_id"]
    qualification["checks"].pop("cue_clock_bound")
    with pytest.raises(ID24RuntimeError, match="checks_incomplete"):
        verify_runtime(binding, qualification)


def test_qualification_checks_files_and_single_reset(tmp_path):
    _, binding, qualification = locked(tmp_path)
    with pytest.raises(ID24RuntimeError, match="qualification_missing"):
        verify_runtime(binding)
    qualification["physical_reset_count"] = 2
    with pytest.raises(ID24RuntimeError, match="qualification_mismatch"):
        verify_runtime(binding, qualification)
    qualification["physical_reset_count"] = 1
    assert verify_runtime(binding, qualification)["status"] == "admitted"


def test_source_admission_is_explicit_and_does_not_invent_physical_checks(tmp_path):
    _, binding, qualification = locked(tmp_path)
    sources = verify_runtime_sources(binding)
    admission = admit_verified_sources(binding)
    source_digest = hashlib.sha256(json.dumps(
        sources, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False).encode()).hexdigest()
    assert admission == dict(
        sources, schema="agentbench.id24.runtime-admission.v1", status="admitted",
        admission_basis="verified_sources", physical_qualification_required=False,
        sources_receipt_sha256=source_digest,
    )
    assert not {"qualification_sha256", "checks", "qualification_passed"} & admission.keys()
    strict = verify_runtime(binding, qualification)
    assert strict["admission_basis"] == "physical_qualification"
    assert strict["physical_qualification_required"] is True
    assert strict["sources_receipt_sha256"] == admission["sources_receipt_sha256"]


def test_source_admission_preserves_fluid_contract_and_source_details(tmp_path):
    rec, _, _ = locked(tmp_path, "pour_liquid_into_cup")
    rec["files"] += [ref(tmp_path / name) for name in (
        "canonical_fluid_start.json", "particle_affine_frame_binding.json")]
    binding = resolve_runtime(rec)
    admission = admit_verified_sources(binding)
    assert admission["initialization_contract"] == "owner_canonical_seed_zero_velocity_one_commit"
    assert admission["case_id"] == binding["case_id"]
    assert admission["binding_sha256"] == binding["binding_sha256"]


def test_old_qualification_cannot_authorize_changed_adapter_implementation(tmp_path):
    _, binding, qualification = locked(tmp_path)
    qualification["implementation_sha256"] = "0" * 64
    with pytest.raises(ID24RuntimeError, match="implementation_changed"):
        verify_runtime(binding, qualification)


class NativeNew7:
    task_id = "hold_button_until_cue"
    _trial_active = False

    def __init__(self):
        self.calls = []

    def reset(self):
        raise AssertionError("bridge must never reset")

    def sim_step(self):
        raise AssertionError("bridge must never run an action or hidden wait")

    def prepare_new7(self, initial):
        self.calls.append("prepare")
        return deepcopy(initial)

    def begin_new7_trial(self, provider):
        self.calls.append("begin")
        self._trial_active = True

    def run_reward(self):
        return dict(success=True, status="success", irreversible_failure=None)

    def get_score(self):
        return [100.0]


class LiveProvider:
    source_id = "native.contacts.v1"

    def __call__(self, env, frame):
        return {}


def prepare_args(tmp_path):
    _, binding, qualification = locked(tmp_path, "hold_button_until_cue")
    admission = verify_runtime(binding, qualification)
    preparation = dict(
        case_id=binding["case_id"], physical_reset_count=1,
        expert_action_count=0, policy_action_count=0,
        future_trajectory_read=False, initialization_complete=True,
    )
    return dict(
        binding=binding, admission=admission, preparation=preparation,
        evidence_provider=LiveProvider(),
        validate_initialized=lambda packet, actual, joints: {"passed": packet["initial_state"] == actual},
    )


def test_new7_bridge_binds_existing_reset_once_and_preserves_binary_identity(tmp_path):
    env, args = NativeNew7(), prepare_args(tmp_path)
    receipt = prepare_new7_trial(env, {"task_id": env.task_id}, **args)
    assert env.calls == ["prepare", "begin"]
    assert receipt["physical_resets_added"] == receipt["expert_actions_added"] == 0
    result = read_new7_outcome(env)
    assert result["native_score"] == 100
    assert result["process_score"] is None and result["subtask_events"] == []
    with pytest.raises(ID24RuntimeError, match="prepared_twice"):
        prepare_new7_trial(env, {"task_id": env.task_id}, **args)


def test_new7_source_admission_keeps_the_same_live_single_reset_contract(tmp_path):
    env, args = NativeNew7(), prepare_args(tmp_path)
    args["admission"] = admit_verified_sources(args["binding"])
    result = prepare_new7_trial(env, {"task_id": env.task_id}, **args)
    assert env.calls == ["prepare", "begin"]
    assert result["physical_resets_added"] == result["expert_actions_added"] == 0
    with pytest.raises(ID24RuntimeError, match="prepared_twice"):
        prepare_new7_trial(env, {"task_id": env.task_id}, **args)


@pytest.mark.parametrize("task", [
    "fold_clothes", "pour_liquid_into_cup", "imitate_sorting_sequence",
    "pack_mixed_objects_into_box_v1",
])
def test_special_policy_receipt_accepts_sources_without_fabricated_qualification(tmp_path, task):
    from agentbench.runtime.id24_special import _receipt

    rec, binding, _ = locked(tmp_path, task)
    rec["files"] += [ref(tmp_path / name) for name in binding["missing_input_names"]]
    binding = resolve_runtime(rec)
    admission = admit_verified_sources(binding)
    _receipt(rec, binding, admission, "policy")
    assert "qualification_sha256" not in admission
    changed = deepcopy(admission)
    changed["case_id"] = "another-case"
    with pytest.raises(ID24RuntimeError, match="receipt_required"):
        _receipt(rec, binding, changed, "policy")


def test_new7_refuses_saved_evidence_provider_or_replayed_actions(tmp_path):
    args = prepare_args(tmp_path)
    args["evidence_provider"].source_id = "recorded.physics.jsonl"
    with pytest.raises(ID24RuntimeError, match="provider_or_validator_unbound"):
        prepare_new7_trial(NativeNew7(), {"task_id": NativeNew7.task_id}, **args)
    args["evidence_provider"].source_id = "native.contacts.v1"
    args["preparation"]["expert_action_count"] = 1
    with pytest.raises(ID24RuntimeError, match="single_reset_preparation_required"):
        prepare_new7_trial(NativeNew7(), {"task_id": NativeNew7.task_id}, **args)


def test_failed_native_preparation_is_not_retried_in_same_attempt(tmp_path):
    env, args = NativeNew7(), prepare_args(tmp_path)
    args["validate_initialized"] = lambda packet, actual, joints: {"passed": False}
    with pytest.raises(ID24RuntimeError, match="live_initial_state_verification_failed"):
        prepare_new7_trial(env, {"task_id": env.task_id}, **args)
    assert env.calls == ["prepare"]
    with pytest.raises(ID24RuntimeError, match="prepared_twice"):
        prepare_new7_trial(env, {"task_id": env.task_id}, **args)


def test_zero_model_qualification_does_not_authorize_policy(tmp_path):
    args = prepare_args(tmp_path)
    args["admission"] = verify_runtime_sources(args["binding"])
    with pytest.raises(ID24RuntimeError, match="runtime_not_admitted"):
        prepare_new7_trial(NativeNew7(), {"task_id": NativeNew7.task_id}, **args)
    receipt = prepare_new7_trial(
        NativeNew7(), {"task_id": NativeNew7.task_id},
        purpose="zero_model_qualification", **args,
    )
    assert receipt["model_execution_allowed"] is False


def test_frozen_record_cannot_sneak_in_future_trajectory_slice(tmp_path):
    rec, _, _ = locked(tmp_path)
    rec["initial_state_slices"] = [dict(
        path=str(tmp_path / "future.hdf5"), method="hdf5_initial_slice_v1",
        datasets=[dict(dataset="control/applied/left_arm_joint_state",
                       selection="all", source_shape=[1000, 6])],
    )]
    binding = resolve_runtime(rec)
    with pytest.raises(ID24RuntimeError, match="future_trajectory_slice_forbidden"):
        verify_runtime_sources(binding)


def test_new7_cannot_retarget_same_task_to_different_frozen_state(tmp_path):
    args = prepare_args(tmp_path)
    env = NativeNew7()
    with pytest.raises(ID24RuntimeError, match="differs_from_frozen_case"):
        prepare_new7_trial(env, {"task_id": env.task_id, "changed": True}, **args)
    assert env.calls == []


def test_runtime_implementation_lock_covers_pack_new7_and_vendor_session(tmp_path, monkeypatch):
    from pathlib import Path
    from agentbench.compat import project_root

    real = project_root()
    runtime = tmp_path / 'src/agentbench/runtime'
    runtime.mkdir(parents=True)
    paths = [Path('src/agentbench/runtime/id24_pack_backend.py'),
             Path('src/agentbench/runtime/id24_new7_backend.py'),
             Path('src/agentbench/runtime/id24_source_overlay.py'),
             Path('src/agentbench/runtime/id24_assets.py')]
    paths += [Path(name) for name in (
        'src/agentbench/id24/runtime.py', 'src/agentbench/id24/instructions.py',
        'src/agentbench/id24/roboquiz.py',
        'src/agentbench/id24/execution_locks.py', 'src/agentbench/sim/session.py',
        'src/agentbench/id24/asset_geometry.py',
        'src/agentbench/id24/qualification.py', 'src/agentbench/id24/runtime_qualification.py',
        'src/agentbench/data/id24.instruction-normalization.v1.json',
        'vendor/gpt_as_policy/hybrid_rollout/robodojo/robodojo_server/session.py',
        'scripts/sim_runtime.sh')]
    for path in paths:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_bytes((real / path).read_bytes())
    monkeypatch.setattr('agentbench.compat.project_root', lambda: tmp_path)
    previous = runtime_implementation_sha256()
    for path in paths:
        with (tmp_path / path).open('ab') as stream:
            stream.write(b'\n# implementation change\n')
        changed = runtime_implementation_sha256()
        assert changed != previous
        previous = changed
