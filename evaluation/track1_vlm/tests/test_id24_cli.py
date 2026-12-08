from dataclasses import replace
from pathlib import Path

import pytest

from agentbench.config import ConfigError, load_run_config
from agentbench.id24.cli import main, task_policies
from agentbench.id24.manifest import load_manifest
from agentbench.runner import run_batch
from agentbench.storage import read_json
from agentbench import datapaths
from datapkg import case_inputs_present

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.needs_data
def test_frozen_applicability_is_explicit_not_inferred_from_missing_answers():
    m = load_manifest(datapaths.contract("scenes/unibench-id24-v1.json"))
    policies = task_policies(m)
    assert sum(p["process_applicable"] for p in policies.values()) == 14
    assert policies["hold_water_mug"] == dict(process_applicable=False, partial_score_available=False)
    assert policies["pack_mixed_objects_into_box_v1"] == dict(process_applicable=False, partial_score_available=True)
    assert policies["press_by_number"] == dict(process_applicable=True, partial_score_available=False)




@pytest.mark.skipif(case_inputs_present(), reason="the case inputs are installed; readiness legitimately passes")
def test_cli_readiness_differs_from_source_inventory(capsys):
    assert main(["validate", "--require-ready"]) == 2
    assert '"model_calls": 0' in capsys.readouterr().out


def test_readiness_can_only_follow_actual_backend_admission(monkeypatch):
    from agentbench.id24.cli import verify_release_readiness
    calls = []

    def admission(case, **kwargs):
        calls.append(case["case_id"])
        if case["case_id"] == "blocked":
            raise ValueError("online check missing")
        return {"receipt": {"status": "admitted", "admission_basis": "verified_sources"}}

    monkeypatch.setattr("agentbench.id24.execution_locks.load_execution_registry", lambda: {})
    monkeypatch.setattr("agentbench.runtime.id24_backend.runtime_admission", admission)
    monkeypatch.setattr("agentbench.runtime.id24_backend.launch_description", lambda *a: {})
    manifest = {"cases": [{"case_id": "verified"}, {"case_id": "blocked"}]}
    inspection = {"cases": [{"case_id": case["case_id"]} for case in manifest["cases"]]}
    result = verify_release_readiness(manifest, inspection)
    assert calls == ["verified", "blocked"]
    assert result["formal_runtime_ready"] is False
    assert result["cases"][0]["physical_qualification"] == "not_required"
    assert result["cases"][1]["admission_blocker"] == "online check missing"
    manifest["cases"] = manifest["cases"][:1]
    assert verify_release_readiness(manifest, {"cases": [{"case_id": "verified"}]})["formal_runtime_ready"]


@pytest.mark.needs_data
def test_flattened_runtime_identity_cannot_disagree_with_private_record():
    from agentbench.id24.manifest import resolve_cases
    from agentbench.scenes import check_cases, SceneSetError
    m = load_manifest(datapaths.contract("scenes/unibench-id24-v1.json"))
    case = resolve_cases(m)[0]
    check_cases(m, [case])
    with pytest.raises(SceneSetError, match="identity"):
        check_cases(m, [replace(case, native_seed=999)])




@pytest.mark.needs_data
def test_verified_new_candidate_does_not_need_historical_files(tmp_path, monkeypatch):
    def no_history(*args, **kwargs):
        pytest.fail("A new candidate must not load DeepSeek/GPT historical files")
    monkeypatch.setattr("agentbench.id24.cli.read_json", no_history)
    output = tmp_path / "verified"
    assert main(["verified-report", "--candidate", "new-model", "--legacy", "/missing/history.json",
                 "--output", str(output)]) == 0
    result = read_json(output / "report.json")
    assert result["status"] == "incomplete"
    assert result["counts"] == {"total": 120, "retained": 0, "to_evaluate": 120}
    assert result["metrics"]["Overall"] is None
