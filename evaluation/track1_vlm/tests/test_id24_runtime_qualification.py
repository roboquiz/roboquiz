"""Qualification probes never run a simulator/model in these CPU fixtures."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from agentbench.id24 import runtime_qualification as subject
from agentbench.id24.runtime import QUALIFICATION_CHECKS
from agentbench.storage import read_json, seal_directory, verify_directory, write_new


class RPC:
    def __init__(self, root, *, failure=None, terminal=False):
        self.root, self.failure, self.terminal = root, failure, terminal
        self.calls, self.step = [], 0
        self.states = np.arange(14, dtype=np.float32) / 10
        # Sensor gripper readings intentionally differ from actuator commands.
        self.states[[6, 13]] = [.009, .017]

    def request(self, op, **args):
        self.calls.append((op, deepcopy(args)))
        if self.failure == op:
            raise TimeoutError("one uncertain request")
        if op == "metadata":
            return {"max_episode_steps": 100, "control_dt": .04}
        assert args["episode_id"] == "episode" and args["step_id"] == self.step
        if op == "goal_capabilities":
            return {"last_gripper_opening_commands": {"left": .75, "right": .25},
                    "last_gripper_command_sources": {side: {"step_id": self.step,
                        "source": "ack_executed_action" if self.step else "native_reset_control"}
                        for side in ("left", "right")}}
        if op == "goal_public_observation":
            return {"episode_id": "episode", "step_id": self.step, "public_measurements": {}}
        if op == "teacher_observation":
            return {"states": self.states.copy(), "cam_high": np.zeros((2, 2, 3), np.uint8)}
        assert op == "chunk_step"
        action = args["actions"][0]
        assert np.array_equal(action[[6, 13]], [.75, .25])
        self.step += 1
        write_new(self.root / f"private/process_trace/step-{self.step:06d}.json", {
            "episode_id": "episode", "native_step_id": self.step,
            "clock": {"native_control_dt": .04, "actual_physics_step_index": self.step * 10},
            "reward_state": {"score": [0]}, "task_state": {}})
        return {"episode_id": "episode", "step_id": self.step, "steps": [{
            "step_id": self.step, "valid": True, "executed_action": action.copy(),
            "terminated": self.terminal, "truncated": False, "success": False}]}


def session(root, **kwargs):
    return SimpleNamespace(runtime_purpose="zero_model_qualification",
                           reset={"episode_id": "episode", "step_id": 0}, client=RPC(root, **kwargs))


def run_probe(root, **kwargs):
    sim = session(root, **kwargs)
    result = subject.hold_probe(steps=2, operator="capture-operator")(
        sim, SimpleNamespace(episode_id="episode"), root)
    return sim, result


def test_exact_hold_matches_actual_goal_rpc_and_archives_full_arrays(tmp_path):
    sim, result = run_probe(tmp_path)
    assert result["acknowledged_steps"] == 2
    assert [op for op, _ in sim.client.calls] == ["metadata"] + [
        "goal_capabilities", "goal_public_observation", "teacher_observation", "chunk_step"] * 2
    report = subject.verify_probe(tmp_path)
    assert report["observed_hold_rpc"] is True
    assert report["full_policy_interface_verified"] is False
    assert report["native_success_semantics_verified"] is False
    assert list((tmp_path / "private/runtime_probe").glob("*.npy"))


@pytest.mark.parametrize("steps", [0, 6, True, 1.5])
def test_probe_budget_is_not_caller_programmable(steps):
    with pytest.raises(ValueError, match="probe_steps"):
        subject.hold_probe(steps=steps, operator="operator")


def test_terminal_stops_immediately(tmp_path):
    sim, _ = run_probe(tmp_path, terminal=True)
    assert sim.client.step == subject.verify_probe(tmp_path)["acknowledged_steps"] == 1


def test_uncertain_physical_request_is_saved_and_never_retried(tmp_path):
    sim = session(tmp_path, failure="chunk_step")
    with pytest.raises(TimeoutError):
        subject.hold_probe(steps=2, operator="operator")(sim, SimpleNamespace(episode_id="episode"), tmp_path)
    assert len([c for c in sim.client.calls if c[0] == "chunk_step"]) == 1
    assert (tmp_path / "private/runtime_probe/rpc-004-request.json").exists()
    assert (tmp_path / "private/runtime_probe/rpc-004-error.json").exists()
    assert not (tmp_path / "private/runtime_probe/result.json").exists()


def test_no_reset_adoption_or_policy_session(tmp_path):
    sim = session(tmp_path); sim.runtime_purpose = "policy"
    with pytest.raises(ValueError, match="qualification_session"):
        subject.hold_probe(operator="operator")(sim, SimpleNamespace(episode_id="episode"), tmp_path)
    assert sim.client.calls == []


def test_ledger_cannot_substitute_sensor_gripper_or_stale_commands():
    observation = {"states": np.zeros(14)}
    with pytest.raises(ValueError, match="ledger_missing"):
        subject.held_action(observation, {}, 0)
    capabilities = {"last_gripper_opening_commands": {"left": .5, "right": .5},
                    "last_gripper_command_sources": {s: {"step_id": 0, "source": "native"} for s in ("left", "right")}}
    with pytest.raises(ValueError, match="ledger_step"):
        subject.held_action(observation, capabilities, 1)


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    root = tmp_path / "capture"
    root.mkdir()
    record = {"case_id": "unibench-id24-v1/fixture/ID1", "task_name": "fixture"}
    binding = {"case_id": record["case_id"], "binding_sha256": "b" * 64,
               "required_qualification_checks": list(QUALIFICATION_CHECKS)}
    receipt = {"status": "sources_verified", "implementation_sha256": "a" * 64}
    runtime = {"binding": binding, "receipt": receipt}
    monkeypatch.setattr("agentbench.runtime.id24_backend.runtime_admission", lambda *a, **k: deepcopy(runtime))
    monkeypatch.setattr("agentbench.id24.asset_geometry.verify_case_assets", lambda *a: {"verified": True})
    write_new(root / "private/id24_assets_verified.json", {"verified": True})
    write_new(root / "private/native_case.json", {"id24_record": record})
    write_new(root / "private/id24_runtime_binding.json", binding)
    write_new(root / "private/id24_runtime_admission.json", receipt)
    write_new(root / "private/runtime_initial_capture.json", {"episode_id": "episode"})
    write_new(root / "private/id24_initialization_check.json", {
        "binding_sha256": binding["binding_sha256"], "implementation_sha256": receipt["implementation_sha256"],
        "physical_reset_count": 1, "expert_action_count": 0, "model_call_count": 0,
        "checks": {k: True for k in subject.AUTO_CHECKS}})
    run_probe(root)
    write_new(root / "check_result.json", {"status": "initialization_captured"})
    seal_directory(root)
    return root, {"cases": [record]}, runtime


def reviewed(evidence, *, status="observed"):
    root, manifest, _ = evidence
    answers = iter([value for _ in set(QUALIFICATION_CHECKS) - subject.AUTO_CHECKS
                    for value in [status, "I observed the specified native behavior in this test fixture.",
                                  "private/runtime_probe/result.json"]])
    return subject.collect_review(root, manifest=manifest, reviewer="independent-reviewer", ask=lambda _: next(answers))


def test_template_requires_semantic_review_after_successful_hold(evidence):
    root, manifest, _ = evidence
    template = subject.review_template(root, manifest=manifest)
    for key in ("native_score_updates_online", "native_terminal_updates_online", "policy_action_interface",
                "dependency_closure_verified", "time_limit_bound"):
        assert template["checks"][key]["status"] == "pending"
    assert template["checks"]["single_reset"]["status"] == "verified"


def test_same_operator_cannot_issue_independent_attestation(evidence):
    root, manifest, _ = evidence
    with pytest.raises(ValueError, match="independent_reviewer"):
        subject.collect_review(root, manifest=manifest, reviewer="capture-operator")


def test_guided_review_binds_each_observation_to_sealed_bytes(evidence):
    value = reviewed(evidence)
    assert value["independent_observer"] is True
    assert value["checks"]["policy_action_interface"]["status"] == "observed"
    assert value["checks"]["policy_action_interface"]["evidence"][0]["sha256"]


def test_external_or_unsealed_evidence_is_rejected(evidence):
    root, manifest, _ = evidence
    answers = iter(["observed", "I actually observed a specific native result.", "../other/result.json"])
    with pytest.raises(ValueError, match="not_in_sealed_capture"):
        subject.collect_review(root, manifest=manifest, reviewer="reviewer", checks=["policy_action_interface"], ask=lambda _: next(answers))


def test_pending_review_cannot_be_promoted_or_write_registry(evidence, tmp_path):
    root, manifest, _ = evidence
    value = subject.collect_review(root, manifest=manifest, reviewer="reviewer", ask=lambda _: "pending")
    review = tmp_path / "review.json"; write_new(review, value)
    output = tmp_path / "qualifications.json"
    with pytest.raises(ValueError, match="still_pending"):
        subject.issue(root, review, output, manifest=manifest)
    assert not output.exists()


@pytest.mark.parametrize("mutation", ["source", "implementation", "seal", "review_binding", "review_reference"])
def test_stale_or_tampered_evidence_fails(evidence, tmp_path, mutation):
    root, manifest, runtime = evidence
    value = reviewed(evidence)
    if mutation in {"source", "implementation"}:
        runtime["binding" if mutation == "source" else "receipt"]["binding_sha256" if mutation == "source" else "implementation_sha256"] = "c" * 64
    elif mutation == "seal":
        (root / "private/runtime_probe/contract.json").write_text("{}")
    elif mutation == "review_binding":
        value["binding_sha256"] = "c" * 64
    else:
        value["checks"]["policy_action_interface"]["evidence"][0]["sha256"] = "c" * 64
    review = tmp_path / "review.json"; write_new(review, value)
    with pytest.raises(ValueError):
        subject.issue(root, review, tmp_path / "qualified.json", manifest=manifest)


def test_issue_creates_new_compatible_registry_and_never_overwrites(evidence, tmp_path, monkeypatch):
    root, manifest, runtime = evidence
    review = tmp_path / "review.json"; write_new(review, reviewed(evidence))
    admissions = []
    monkeypatch.setattr("agentbench.id24.runtime.verify_runtime", lambda binding, value: admissions.append(value))
    output = tmp_path / "qualified.json"
    registry = subject.issue(root, review, output, manifest=manifest)
    item = registry["cases"][runtime["binding"]["case_id"]]
    assert item["status"] == "passed" and all(item["checks"].values())
    assert item["evidence"]["manifest_sha256"] and item["evidence"]["review_sha256"]
    assert admissions == [item]
    with pytest.raises(FileExistsError):
        subject.issue(root, review, output, manifest=manifest)
    with pytest.raises(ValueError, match="already_exists"):
        subject.issue(root, review, tmp_path / "new.json", manifest=manifest, existing=output)
    verify_directory(root)


def test_capture_callback_stays_in_same_reset_and_closes_on_failure(tmp_path, monkeypatch):
    from agentbench.id24.qualification import capture_reset
    monkeypatch.setattr("agentbench.runtime.id24_backend.runtime_admission", lambda *a, **k: {"binding": {"binding_sha256": "b"}})
    monkeypatch.setattr("agentbench.runtime.id24_backend.launch_description", lambda *a: {})
    calls = []
    class Sim:
        def initialize(self, case, root):
            calls.append("reset")
            write_new(root / "private/id24_initialization_check.json", {})
            return SimpleNamespace(public={}, private={}, provenance={}, episode_id="episode")
        def validate_process_capture(self, snapshot, root):
            return {"verified": True}
        def close(self): calls.append("close")
    def callback(sim, snapshot, root):
        calls.append("probe")
        raise TimeoutError("uncertain; no retry")
    result = capture_reset(SimpleNamespace(id24_record={"case_id": "case"}), None, tmp_path / "capture",
                           sim_factory=Sim, probe_callback=callback)
    assert calls == ["reset", "probe", "close"] and result["status"] == "failed"
    verify_directory(tmp_path / "capture")


def test_actual_asset_drift_invalidates_qualification(evidence, monkeypatch):
    root, manifest, _ = evidence
    monkeypatch.setattr("agentbench.id24.asset_geometry.verify_case_assets", lambda *a: {"verified": False})
    with pytest.raises(ValueError, match="physical_assets_changed"):
        subject.review_template(root, manifest=manifest)


def test_multiple_or_changed_action_ack_is_rejected():
    action = np.zeros(14, np.float32)
    ack = {"episode_id": "episode", "step_id": 1, "steps": [
        {"step_id": 1, "valid": True, "executed_action": action, "terminated": False, "truncated": False, "success": False}]}
    bad = deepcopy(ack); bad["steps"] *= 2
    with pytest.raises(ValueError, match="single_ack"):
        subject._ack(bad, "episode", 0, action)
    bad = deepcopy(ack); bad["steps"][0]["executed_action"][0] = 1
    with pytest.raises(ValueError, match="executed_action"):
        subject._ack(bad, "episode", 0, action)


def test_existing_registry_evidence_cannot_change(evidence, tmp_path, monkeypatch):
    root, manifest, _ = evidence
    review = tmp_path / "review.json"; write_new(review, reviewed(evidence))
    monkeypatch.setattr("agentbench.id24.runtime.verify_runtime", lambda *a: {})
    registry = tmp_path / "qualified.json"
    subject.issue(root, review, registry, manifest=manifest)
    prior = read_json(registry)
    prior["cases"][manifest["cases"][0]["case_id"]]["evidence"]["review_sha256"] = "0" * 64
    modified = tmp_path / "modified.json"; write_new(modified, prior)
    with pytest.raises(ValueError, match="existing_qualification_evidence_changed"):
        subject.issue(root, review, tmp_path / "next.json", manifest=manifest, existing=modified)


def test_cli_exports_pending_template_without_model_or_gpu(evidence, tmp_path, monkeypatch):
    root, manifest, _ = evidence
    monkeypatch.setattr("agentbench.id24.manifest.load_manifest", lambda *a: manifest)
    output = tmp_path / "template.json"
    assert subject.main(["template", "--capture", str(root), "--output", str(output)]) == 0
    assert read_json(output)["checks"]["native_terminal_updates_online"]["status"] == "pending"
