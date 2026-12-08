"""ID24 launch admission, exact-instruction capture and zero-model boundaries."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from agentbench.id24.runtime import ID24RuntimeError
from agentbench.runtime import id24_backend as backend
from agentbench.runtime.capture import ScopedID24Instruction
from agentbench.sim.session import SimSession, SimUnavailable
from agentbench.storage import read_json, write_new
from test_id24_runtime import locked


def test_zero_model_checks_source_without_prior_physical_qualification(tmp_path):
    record, binding, qualification = locked(tmp_path)
    runtime = backend.runtime_admission(record, purpose="zero_model_qualification")
    assert runtime["receipt"]["status"] == "sources_verified"
    assert runtime["qualification"] is None
    assert runtime["binding"] == binding
    with pytest.raises(ID24RuntimeError, match="registry_member_missing"):
        backend.runtime_admission(record, qualifications={"cases": {}})
    admitted = backend.runtime_admission(record, qualifications={"cases": {record["case_id"]: qualification}})
    assert admitted["receipt"]["status"] == "admitted"
    Path(record["runtime"]["execution_lock"]["source_files"][0]["path"]).write_text("changed")
    with pytest.raises(ID24RuntimeError, match="runtime_bound_file_changed"):
        backend.runtime_admission(record, purpose="zero_model_qualification")


def test_normal_policy_does_not_read_any_qualification_registry(tmp_path, monkeypatch):
    record, _, _ = locked(tmp_path)
    monkeypatch.setattr(backend, "_registry", lambda *args: pytest.fail("default read a manual registry"))
    runtime = backend.runtime_admission(record)
    assert runtime["purpose"] == "policy" and runtime["qualification"] is None
    assert runtime["receipt"]["status"] == "admitted"
    assert runtime["receipt"]["admission_basis"] == "verified_sources"
    assert runtime["receipt"]["physical_qualification_required"] is False
    Path(record["runtime"]["execution_lock"]["source_files"][0]["path"]).write_text("changed")
    with pytest.raises(ID24RuntimeError, match="runtime_bound_file_changed"):
        backend.runtime_admission(record)


def test_explicit_strict_registry_never_falls_back_to_source_only(tmp_path):
    record, _, qualification = locked(tmp_path)
    with pytest.raises(ID24RuntimeError, match="registry_missing"):
        backend.runtime_admission(record, qualifications=tmp_path / "absent.json")
    qualification["checks"]["policy_action_interface"] = False
    with pytest.raises(ID24RuntimeError, match="checks_incomplete"):
        backend.runtime_admission(record, qualifications={"cases": {record["case_id"]: qualification}})


def server_fixture(tmp_path, monkeypatch, mode="sources"):
    from agentbench.id24.execution_locks import case_contract_sha256
    from agentbench.id24.runtime import resolve_runtime
    from agentbench.id24 import asset_geometry
    from agentbench.runtime import id24_source_overlay

    record, _, qualification = locked(tmp_path)
    record.update(layout_id=0, scene_seed=10)
    record["runtime"]["execution_lock"]["case_contract_sha256"] = case_contract_sha256(record)
    binding = resolve_runtime(record)
    qualification["binding_sha256"] = binding["binding_sha256"]
    root = tmp_path / "attempt"
    case = SimpleNamespace(source="unibench_id24", id24_record=record, task_name=record["task_name"],
                           layout_id=0, source_episode_id="fixture", scene_seed=10, directory=tmp_path,
                           manifest_sha256="fixture", layout_sha256="fixture", native_seed=10, eval_seed=10)
    assets = {"verified": "synthetic-assets", "case_id": record["case_id"]}
    monkeypatch.setattr(asset_geometry, "verify_case_assets", lambda value: deepcopy(assets))
    monkeypatch.setattr(backend, "model_instruction", lambda value: {"text": "Fixture instruction"})
    spec = dict(native_root=binding["execution_lock"]["native_root"], physical_layout={"Rigid": {}}, source_runtime={})
    monkeypatch.setattr(backend, "launch_description", lambda *args: deepcopy(spec))
    monkeypatch.setattr(id24_source_overlay, "install_pipeline_overlays", lambda *args: None)
    monkeypatch.setattr(backend, "sys", SimpleNamespace(
        executable=binding["execution_lock"]["simulator_python"]["path"], path=[]))
    kwargs = {"purpose": "zero_model_qualification"} if mode == "zero" else {}
    if mode == "strict":
        kwargs["qualifications"] = {"cases": {record["case_id"]: qualification}}
    prepared = backend.prepare_launch(case, root, **kwargs)
    return prepared["native_case"], spec, assets


@pytest.mark.parametrize("mode", ["sources", "strict", "zero"])
def test_simulator_reverifies_the_same_admission_mode(tmp_path, monkeypatch, mode):
    case, spec, _ = server_fixture(tmp_path, monkeypatch, mode)
    assert backend.verify_server_case(case, spec["native_root"]) == spec
    if mode != "zero":
        assert case["id24_runtime"]["receipt"]["physical_qualification_required"] is (mode == "strict")


@pytest.mark.parametrize("change", ["source", "basis", "physical_claim", "qualification"])
def test_simulator_rejects_changed_source_or_admission_claim(tmp_path, monkeypatch, change):
    case, spec, _ = server_fixture(tmp_path, monkeypatch)
    runtime = case["id24_runtime"]
    if change == "source":
        Path(runtime["binding"]["execution_lock"]["source_files"][0]["path"]).write_text("changed")
    elif change == "basis":
        runtime["receipt"]["admission_basis"] = "guessed_physical_success"
    elif change == "physical_claim":
        runtime["receipt"]["physical_qualification_required"] = True
    else:
        runtime["qualification"] = {"status": "passed"}
    with pytest.raises(ID24RuntimeError):
        backend.verify_server_case(case, spec["native_root"])


def test_simulator_does_not_downgrade_invalid_explicit_strict_mode(tmp_path, monkeypatch):
    case, spec, _ = server_fixture(tmp_path, monkeypatch, "strict")
    case["id24_runtime"]["qualification"] = None
    with pytest.raises(ID24RuntimeError, match="physical_qualification_missing"):
        backend.verify_server_case(case, spec["native_root"])


def test_source_only_mode_still_rechecks_actual_assets(tmp_path, monkeypatch):
    from agentbench.id24 import asset_geometry

    case, spec, _ = server_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(asset_geometry, "verify_case_assets", lambda value: {"changed": True})
    with pytest.raises(ID24RuntimeError, match="asset_verification_changed"):
        backend.verify_server_case(case, spec["native_root"])


def test_runtime_registry_binding_preserves_original_scene_contract(tmp_path):
    from agentbench.id24.execution_locks import case_contract_sha256

    record, _, _ = locked(tmp_path)
    lock = record["runtime"].pop("execution_lock")
    before = deepcopy(record)
    compact = deepcopy(lock)
    source = compact.pop("source_files")[0]
    python = compact.pop("simulator_python")
    compact.update(source_file_ids=["source"], simulator_python_id="python", status="source_lock_ready")
    registry = dict(cases={record["case_id"]: dict(case_contract_sha256=case_contract_sha256(record), lock_id="lock")},
                    locks={"lock": compact}, files={"source": source, "python": python})
    binding = backend.bind_execution(record, registry)
    assert binding["execution_lock"]["source_files"] == lock["source_files"]
    assert record == before
    with pytest.raises(ValueError, match="registry_case_contract_mismatch"):
        backend.bind_execution(record, {"cases": {}})


def test_qualification_session_cannot_invoke_controller_or_model():
    session = object.__new__(SimSession)
    session.runtime_purpose = "zero_model_qualification"
    with pytest.raises(SimUnavailable, match="cannot_run_model_control"):
        session.run_control(None, None, lambda *args: pytest.fail("model constructed"))


def test_case_instruction_capture_does_not_use_legacy_task_table(tmp_path):
    class Env:
        calls = 0
        def get_obs(self):
            self.calls += 1
            return {"instruction": "native generic text", "pixels": "same"}

    env = Env()
    record = dict(case_id="unibench-id24-v1/build_tower/ID1", task_name="build_tower",
                  instruction={"text": "Build this case's selected tower."})
    with ScopedID24Instruction(env, tmp_path, {"id24_record": record}, "episode", 0):
        assert env.get_obs() == {"instruction": record["instruction"]["text"], "pixels": "same"}
    assert env.calls == 1
    receipt = read_json(tmp_path / "private/instruction_normalization.json")
    assert receipt["episode_id"] == "episode" and receipt["text"] == record["instruction"]["text"]
    assert env.get_obs()["instruction"] == "native generic text"
    with ScopedID24Instruction(env, tmp_path, {"id24_record": record}, "episode", 1):
        assert env.get_obs()["instruction"] == receipt["text"]
    changed = deepcopy(record)
    changed["instruction"]["text"] = "another target"
    with pytest.raises(ValueError, match="receipt_changed"):
        with ScopedID24Instruction(env, tmp_path, {"id24_record": changed}, "episode", 2):
            pass


def test_backend_does_not_treat_special_helper_as_connected_lifecycle(tmp_path):
    record, binding, _ = locked(tmp_path, "pack_mixed_objects_into_box_v1")
    binding["family"] = "unknown_backend"
    with pytest.raises(ID24RuntimeError, match="lifecycle_not_connected: unknown_backend"):
        backend.launch_description(record, {"binding": binding})


def test_initial_check_does_not_auto_approve_online_rule_or_controller_checks(tmp_path):
    record, binding, _ = locked(tmp_path)
    record["instruction"] = {"text": "Build tower."}
    session = SimpleNamespace(
        agentbench_root=tmp_path, agentbench_case=dict(
            source="unibench_id24", id24_record=record,
            id24_runtime=dict(binding=binding, receipt={"implementation_sha256": "fixture"},
                              purpose="zero_model_qualification")),
        env=SimpleNamespace(_agentbench_id24_rigid={"ready": True}),
        obs={"instruction": "Build tower."}, step_id=0,
    )
    backend.record_initial_check(session)
    report = read_json(tmp_path / "private/id24_initialization_check.json")
    assert report["qualification_passed"] is False
    assert report["status"] == "initialization_captured"
    assert "native_score_updates_online" in report["remaining_checks"]
    assert "policy_action_interface" in report["remaining_checks"]


def test_binary_native_success_does_not_become_fabricated_process_score(tmp_path):
    from agentbench.sim.session import read_native_outcome

    write_new(tmp_path / "private/native_case.json", dict(source="unibench_id24", id24_record={
        "scoring": {"kind": "native_binary"}}))
    write_new(tmp_path / "sim/evaluation_outcome.json", dict(native_success=True, native_score=1.0,
                                                          native_control_steps=3))
    write_new(tmp_path / "private/sim_trace/step-000003.json", dict(native_progress_score=None))
    outcome = read_native_outcome(tmp_path)
    assert outcome["execution_score_0_100"] == 100.0
    assert outcome["native_progress_score"] is None and outcome["native_score"] is None
    assert outcome["native_process_score_available"] is False
