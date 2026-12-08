import json
from dataclasses import replace

import pytest

from agentbench.config import ConfigError, load_run_config
from agentbench.contracts import Case
from agentbench.runner import RunLocked, layout_state, run_batch
from test_episode import VQA, FakeOracle, FakeSim
from test_harness_agent import ACT, START


def project(tmp_path, layouts=(121, 122)):
    (tmp_path / "configs/machine").mkdir(parents=True)
    (tmp_path / "configs/models").mkdir()
    (tmp_path / "configs/machine/m.json").write_text(
        json.dumps(
            dict(
                native_root="/n",
                sim_python="/p",
                dataset_root="/d",
                reference_root="/r",
                selection="/r/selection.json",
                asset_geometry="/r/a.json",
                output_root="runs",
            )
        )
    )
    script = [VQA] + [START, ACT, ACT] * 10
    (tmp_path / "configs/models/s.json").write_text(
        json.dumps(
            dict(name="s", model="scripted-model", provider="scripted", script=script)
        )
    )
    path = tmp_path / "run.json"
    path.write_text(
        json.dumps(
            dict(
                name="pilot",
                model="configs/models/s.json",
                machine="configs/machine/m.json",
                tasks={"stack_bowls": list(layouts)},
                gpu=0,
            )
        )
    )
    return load_run_config(path, root=tmp_path)


def loader(dataset_root, selection):
    return [
        Case("stack_bowls", n, f"src-{n}", n, dataset_root / str(n), "m" * 64, "l" * 64)
        for n in range(121, 141)
    ]


def batch(config, sims, **kwargs):
    queue = list(sims)
    return run_batch(
        config,
        sim_factory=lambda: queue.pop(0),
        case_loader=loader,
        oracle_factory=FakeOracle,
        log=lambda *a: None,
        env={},
        **kwargs,
    )


def test_batch_runs_all_and_resume_skips_done(tmp_path):
    config = project(tmp_path)
    first = batch(config, [FakeSim(), FakeSim()])
    assert first["ran"] == 2 and first["statuses"] == {"success": 2}
    run_dir = tmp_path / "runs/pilot"
    assert json.loads((run_dir / "run.json").read_text())["config"] == config.public()
    assert (run_dir / "summary.csv").read_text().startswith("task,layouts")
    again = batch(config, [])
    assert again["ran"] == 0 and again["skipped_done"] == 2


def test_infra_error_kept_until_rerun_requested(tmp_path):
    config = project(tmp_path, layouts=(121,))
    from agentbench.sim import SimUnavailable

    first = batch(
        config, [FakeSim(init_error=SimUnavailable("simulator_startup_timeout"))]
    )
    assert first["statuses"] == {"infra_error": 1}
    kept = batch(config, [])
    assert kept["ran"] == 0 and kept["skipped_infra"] == 1
    rerun = batch(config, [FakeSim()], rerun_infra=True)
    assert rerun["statuses"] == {"success": 1}
    layout = tmp_path / "runs/pilot/episodes/stack_bowls/121"
    assert sorted(p.name for p in layout.iterdir()) == ["attempt_01", "attempt_02"]
    assert layout_state(layout)[1]["status"] == "success"


def test_interrupted_attempt_is_rerun_automatically(tmp_path):
    config = project(tmp_path, layouts=(121,))
    (tmp_path / "runs/pilot/episodes/stack_bowls/121/attempt_01").mkdir(parents=True)
    result = batch(config, [FakeSim()])
    assert result["ran"] == 1
    assert (
        tmp_path / "runs/pilot/episodes/stack_bowls/121/attempt_02/result.json"
    ).is_file()


def test_config_change_requires_new_run_name(tmp_path):
    config = project(tmp_path, layouts=(121,))
    batch(config, [FakeSim()])
    changed = replace(config, budgets=replace(config.budgets, max_model_turns=10))
    with pytest.raises(ConfigError, match="new run name"):
        batch(changed, [])


def test_run_resumes_on_another_gpu_and_skips_finished_layouts(tmp_path):
    """The GPU is scheduling only: a run moved to another card keeps its results."""
    config = project(tmp_path, layouts=(121, 122))
    batch(config, [FakeSim(), FakeSim()])
    moved = replace(config, gpu=3)
    result = batch(moved, [])
    assert result["ran"] == 0 and result["skipped_done"] == 2
    changed = replace(moved, budgets=replace(config.budgets, max_model_turns=10))
    with pytest.raises(ConfigError, match="new run name"):
        batch(changed, [])


@pytest.mark.parametrize("share_gpu", [False, True])
def test_runtime_sharing_preserves_snapshot_results_and_experiment_rules(
    tmp_path, monkeypatch, share_gpu
):
    config = project(tmp_path, layouts=(121, 122))
    batch(config, [FakeSim()], only=["stack_bowls/121"])
    root = tmp_path / "runs/pilot"
    snapshot = (root / "run.json").read_bytes()
    completed = root / "episodes/stack_bowls/121/attempt_01/result.json"
    completed_bytes = completed.read_bytes()
    constructors, waited = [], []

    def make_sim(machine, **kwargs):
        constructors.append(kwargs)
        return FakeSim()

    monkeypatch.setattr("agentbench.sim.SimSession", make_sim)
    monkeypatch.setattr("agentbench.sim.session.wait_for_free_gpu", lambda gpu, **_: waited.append(gpu))
    result = run_batch(config, share_gpu=share_gpu, case_loader=loader,
                       oracle_factory=FakeOracle, env={}, log=lambda *a: None)
    assert result["ran"] == 1 and result["skipped_done"] == 1
    assert constructors == [dict(gpu=0, allow_shared_gpu=share_gpu)]
    assert waited == ([] if share_gpu else [0])
    assert (root / "run.json").read_bytes() == snapshot
    assert completed.read_bytes() == completed_bytes
    assert not config.allow_shared_gpu
    changed = replace(config, budgets=replace(config.budgets, max_model_turns=10))
    with pytest.raises(ConfigError, match="new run name"):
        batch(changed, [], share_gpu=share_gpu)


def test_only_and_unknown_layout(tmp_path):
    config = project(tmp_path)
    result = batch(config, [FakeSim()], only=["stack_bowls/122"])
    assert result["ran"] == 1
    bad = replace(config, name="other", cases=(("stack_bowls", 999),))
    with pytest.raises(ConfigError, match="selection"):
        batch(bad, [])


def test_lock_prevents_concurrent_runs(tmp_path):
    import fcntl

    config = project(tmp_path, layouts=(121,))
    run_dir = tmp_path / "runs/pilot"
    run_dir.mkdir(parents=True)
    with (run_dir / ".lock").open("a") as held:
        fcntl.flock(held.fileno(), fcntl.LOCK_EX)
        with pytest.raises(RunLocked):
            batch(config, [FakeSim()])


def test_each_episode_gets_a_fresh_scripted_client(tmp_path):
    config = project(tmp_path)
    one_episode = (VQA, START, ACT, ACT)
    config = replace(config, model=replace(config.model, script=one_episode))
    result = batch(config, [FakeSim(), FakeSim()])
    assert result["statuses"] == {"success": 2}


@pytest.mark.parametrize("state", ["armed", "boundary_locked", "needs_attention"])
def test_scheduling_handoff_blocks_before_lock_or_episode(tmp_path, monkeypatch, state):
    config = project(tmp_path, layouts=(121,))
    run_dir = tmp_path / "runs/pilot"
    run_dir.mkdir(parents=True)
    (run_dir / "SCHEDULING_HANDOFF.json").write_text(json.dumps({"state": state}))

    def unexpected_resolution(*args, **kwargs):
        pytest.fail("A scheduling handoff must stop before resolving episodes")

    monkeypatch.setattr("agentbench.runner.resolve_cases", unexpected_resolution)
    with pytest.raises(
        RunLocked, match="^scheduling handoff pending; use its controller$"
    ):
        batch(config, [])
    assert not (run_dir / ".lock").exists()
    assert not (run_dir / "run.json").exists()
    assert not (run_dir / "episodes").exists()


@pytest.mark.parametrize("state", [None, "complete"])
def test_scheduling_handoff_absent_or_complete_allows_run(tmp_path, state):
    from agentbench.runner import _check_scheduling_handoff

    config = project(tmp_path, layouts=(121,))
    run_dir = tmp_path / "runs/pilot"
    run_dir.mkdir(parents=True)
    if state is not None:
        (run_dir / "SCHEDULING_HANDOFF.json").write_text(
            json.dumps({"state": state, "control_path": "control/handoff"})
        )
    _check_scheduling_handoff(run_dir)
    assert batch(config, [FakeSim()])["ran"] == 1


@pytest.mark.parametrize(
    "raw",
    [
        "private-handoff-value: invalid JSON",
        "null",
        "[]",
        '\"complete\"',
        "{}",
        '{"state": "private-handoff-value"}',
        '{"state": []}',
        '{"state": 1}',
    ],
)
def test_scheduling_handoff_invalid_marker_fails_closed_without_echo(tmp_path, raw):
    from agentbench.runner import _check_scheduling_handoff

    (tmp_path / "SCHEDULING_HANDOFF.json").write_text(raw)
    with pytest.raises(ConfigError, match="^Invalid scheduling handoff marker$"):
        _check_scheduling_handoff(tmp_path)


@pytest.mark.parametrize("kind", ["directory", "symlink"])
def test_scheduling_handoff_nonregular_marker_fails_closed(tmp_path, kind):
    from agentbench.runner import _check_scheduling_handoff

    marker = tmp_path / "SCHEDULING_HANDOFF.json"
    if kind == "directory":
        marker.mkdir()
    else:
        target = tmp_path / "unrelated.json"
        target.write_text('{"state": "complete"}')
        marker.symlink_to(target)
    with pytest.raises(ConfigError, match="^Invalid scheduling handoff marker$"):
        _check_scheduling_handoff(tmp_path)
