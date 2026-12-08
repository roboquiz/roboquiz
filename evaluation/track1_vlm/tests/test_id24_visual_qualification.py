import copy
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from agentbench.config import ConfigError, load_machine, load_run_config
from agentbench.id24 import oracle as oracle_module
from agentbench.id24.cli import main
from agentbench.id24.manifest import load_manifest, resolve_cases
from agentbench.id24.qualification import capture_reset
from agentbench.storage import read_json, verify_directory, write_new
from test_config import MACHINE, project, write
from test_episode import CASE, FakeOracle, FakeSim, profile
from test_id24_oracle import SceneFixture, snapshot
from agentbench import datapaths

ROOT = Path(__file__).parents[1]


def test_optional_store_and_wait_keep_legacy_public_snapshot_identical(tmp_path):
    path = project(tmp_path)
    old = load_run_config(path, tmp_path)
    machine = asdict(old.machine)
    machine.pop("id24_visual_qualification_root")
    machine.pop("id24_visual_qualification_wait_seconds")
    expected = {k: str(v) if isinstance(v, Path) else v for k, v in machine.items()}
    assert old.public()["machine"] == expected
    write(tmp_path / "configs/machine/m.json", {
        **MACHINE, "id24_visual_qualification_root": "reviews/id24",
        "id24_visual_qualification_wait_seconds": 42})
    configured = load_run_config(path, tmp_path)
    assert configured.machine.id24_visual_qualification_root == tmp_path / "reviews/id24"
    assert configured.public()["machine"] == {
        **expected, "id24_visual_qualification_root": str(tmp_path / "reviews/id24"),
        "id24_visual_qualification_wait_seconds": 42}


@pytest.mark.parametrize("change", [
    {"id24_visual_qualification_root": 123},
    {"id24_visual_qualification_root": ""},
    {"id24_visual_qualification_wait_seconds": -1},
    {"id24_visual_qualification_wait_seconds": True},
    {"id24_visual_qualification_wait_seconds": 2},
])
def test_invalid_review_configuration_is_rejected(tmp_path, change):
    path = write(tmp_path / "machine.json", {**MACHINE, **change})
    with pytest.raises(ConfigError):
        load_machine(path, tmp_path)


@pytest.mark.needs_data
@pytest.mark.parametrize("wait", [None, 0, 42])
def test_formal_runner_automates_vqa_without_human_store_or_wait(tmp_path, monkeypatch, wait):
    from agentbench.runner import run_batch

    config = load_run_config(project(tmp_path), tmp_path)
    manifest = load_manifest(datapaths.contract("scenes/unibench-id24-v1.json"))
    manifest["path"] = str(datapaths.contract("scenes/unibench-id24-v1.json"))
    case = resolve_cases(manifest)[0]
    store = tmp_path / "reviews"
    config = replace(config, cases=((case.task_name, case.layout_id),), scene_set=manifest,
                     machine=replace(config.machine, id24_visual_qualification_root=store,
                                     id24_visual_qualification_wait_seconds=wait))
    monkeypatch.setattr("agentbench.runtime.id24_backend.runtime_admission", lambda *a, **k: {})
    monkeypatch.setattr("agentbench.runtime.id24_backend.launch_description", lambda *a: {})
    monkeypatch.setattr("agentbench.id24.asset_geometry.verify_case_assets", lambda *a: {})
    monkeypatch.setattr("agentbench.runner.resolve_cases", lambda *a: [case])
    monkeypatch.setattr("agentbench.runner.api_key_for", lambda *a: None)
    monkeypatch.setattr("agentbench.report.write_summary", lambda *a: {})
    captured = []
    monkeypatch.setattr(oracle_module, "ID24SnapshotOracle",
                        lambda *a, **k: captured.append(k) or object())
    def episode(*args, **kwargs):
        kwargs["oracle_factory"]()
        return {"status": "infra_error", "end_reason": "fixture"}
    monkeypatch.setattr("agentbench.runner.run_episode", episode)
    run_batch(config, sim_factory=object, client=object(), env={}, log=lambda *a: None)
    assert captured == [{"automatic": True}]


@pytest.mark.needs_data
@pytest.mark.parametrize("override", [False, True])
def test_reset_cli_uses_store_override_without_waiting(tmp_path, monkeypatch, override):
    manifest = load_manifest(datapaths.contract("scenes/unibench-id24-v1.json"))
    record = manifest["cases"][0]
    configured = tmp_path / "machine-reviews"
    monkeypatch.setattr("agentbench.config.load_machine", lambda *a: SimpleNamespace(
        asset_geometry=[], id24_visual_qualification_root=configured,
        id24_visual_qualification_wait_seconds=900))
    calls = []
    def capture(*args, **kwargs):
        adapter = kwargs["oracle_factory"]()
        calls.append((adapter.qualification_root, adapter.wait_seconds))
        return {"status": "initialization_captured"}
    monkeypatch.setattr("agentbench.id24.qualification.capture_reset", capture)
    argv = ["check-reset", "--case", record["case_id"], "--output", str(tmp_path / "check")]
    if override:
        argv += ["--visual-qualifications", str(tmp_path / "override")]
    assert main(argv) == 0
    assert calls == [(tmp_path / "override" if override else configured, 0)]


def _pending_oracle(tmp_path, monkeypatch, *, wait_seconds=2, supply=False):
    case = next(c for c in read_json(datapaths.contract("scenes/unibench-id24-v1.json"))["cases"]
                if c["task_name"] == "set_button_colors" and c["layout_id"] == 0)
    snap = snapshot(tmp_path, case)
    snap.private["layout"] = {}
    class PendingScene(SceneFixture):
        capability = None
        def apply_review(self, *args, **kwargs):
            pass  # Real qualifier still validates exact-image exclusion evidence.
    monkeypatch.setattr(oracle_module, "ID24SceneFacts", PendingScene)
    now, sleeps, heartbeats = [0.], [], []
    def sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds
        if supply and len(sleeps) == 1:
            request = read_json(tmp_path / "private/qualification_request.json")
            review = copy.deepcopy(request["qualification"])
            review["reviewer"] = dict(method="human_review", identity="independent fixture reviewer",
                                      independent_of_candidate=True, reviewed_utc="2026-10-23T00:00:00+00:00",
                                      evidence=[{k: row[k] for k in ("view", "sha256")} for row in snap.public["images"]])
            review["questions"] = {qid: {"eligibility": {"status": "ineligible", "reason": "actual initial views cannot resolve this item"}}
                                   for qid in review["review_requests"]}
            write_new(Path(request["output_path"]), review)
    adapter = oracle_module.ID24SnapshotOracle(
        {"cases": [case]}, [], tmp_path / "reviews", wait_seconds=wait_seconds,
        clock=lambda: now[0], sleep=sleep)
    adapter.heartbeat = lambda: heartbeats.append(now[0])
    return adapter, snap, sleeps, heartbeats


@pytest.mark.needs_data
def test_late_valid_review_recompiles_same_snapshot_without_reset(tmp_path, monkeypatch):
    adapter, snap, sleeps, beats = _pending_oracle(tmp_path, monkeypatch, supply=True)
    before = copy.deepcopy(snap)
    questions, items = adapter.build(snap)
    assert adapter.last_report["dispatch_ready"] is True
    assert sleeps == [.25] and 0. in beats and .25 in beats
    assert snap == before and adapter.last_visual_review is not None
    request = read_json(tmp_path / "private/qualification_request.json")
    assert request["model_calls"] == 0 and request["review_before_candidate_answers"] is True
    assert all(i["eligibility"]["status"] in {"eligible", "ineligible"} for i in items)
    assert all("reviewer" not in question for question in questions)
    same_reset = oracle_module.ID24SnapshotOracle(list(adapter.cases.values()), [], tmp_path / "reviews")
    same_reset.build(snap)
    assert same_reset.last_report["dispatch_ready"] is True
    assert same_reset.last_visual_review == adapter.last_visual_review
    other_reset = replace(snap, episode_id="different-reset")
    with pytest.raises(ValueError, match="another snapshot"):
        same_reset.build(other_reset, qualification=adapter.last_visual_review)


@pytest.mark.needs_data
def test_timeout_retains_pending_and_never_dispatches_a_question(tmp_path, monkeypatch):
    adapter, snap, sleeps, beats = _pending_oracle(tmp_path, monkeypatch)
    adapter.build(snap)
    assert sum(sleeps) == 2 and beats and set(beats) == {0.}
    assert adapter.last_report["dispatch_ready"] is False and adapter.last_visual_review is None

    from agentbench.config import Budgets
    from agentbench.episode import run_episode
    case = replace(CASE, source="unibench_id24", id24_record={})
    class PendingOracle(FakeOracle):
        def build(self, snapshot):
            value = super().build(snapshot)
            self.last_report["dispatch_ready"] = False
            return value
    monkeypatch.setattr("agentbench.episode.ask_initial_vqa", lambda *a, **k: pytest.fail("Pending review reached model"))
    sim = FakeSim()
    result = run_episode(case, tmp_path / "attempt", sim=sim, client=object(), profile=profile([]),
                         budgets=Budgets(), reference_root=tmp_path, oracle_factory=PendingOracle)
    assert result["status"] == "infra_error" and result["infra_category"] == "initial_qualification_required"
    assert sim.closed == 1 and result["vqa"] is None


def test_check_reset_archives_bound_review_template_and_loaded_review(tmp_path, monkeypatch):
    monkeypatch.setattr("agentbench.runtime.id24_backend.runtime_admission",
                        lambda *a, **k: {"binding": {"binding_sha256": "bound"}})
    monkeypatch.setattr("agentbench.runtime.id24_backend.launch_description", lambda *a: {})
    class Simulator:
        def initialize(self, case, root):
            write_new(root / "private/id24_initialization_check.json", {"qualification_passed": False})
            return SimpleNamespace(public={}, private={}, provenance={}, episode_id="episode")
        def validate_process_capture(self, *args): return {"verified": True}
        def heartbeat(self): pass
        def close(self): pass
    class Oracle:
        last_report = {"dispatch_ready": False}
        last_visual_review = {"content_sha256": "current-reset-review"}
        def build(self, snapshot): return [], []
        def qualification_template(self, snapshot, items): return {"episode_id": snapshot.episode_id, "items": items}
    output = tmp_path / "check"
    result = capture_reset(SimpleNamespace(id24_record={"case_id": "case"}), None, output,
                           sim_factory=Simulator, oracle_factory=Oracle)
    assert result["vqa_dispatch_ready"] is False
    assert read_json(output / "private/initial_visual_review_template.json") == {"episode_id": "episode", "items": []}
    assert read_json(output / "private/initial_visual_review.json") == Oracle.last_visual_review
    assert verify_directory(output)["files"]
