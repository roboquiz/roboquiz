"""2026-11-09 (user decision, option B): contact forces / native action logs come from the infra harness layer; the episode
stamps the simulator identity into result.json and the receipt and summarizes the Metrics logs (never fatal)."""
import ast
import json
from pathlib import Path

from pyrualean_forecast import episode

ROOT = Path(__file__).resolve().parents[2]


def _infra(tmp_path, contact=True):
    root = tmp_path / 'RoboDojo-pyrualean-full-metrics-x'; (root / 'pyrualean_full').mkdir(parents=True)
    if contact:
        (root / 'pyrualean_full' / 'contact_metrics.py').write_text('# fixture\n')
    (root / 'PYRUALEAN_INFRA_PROVENANCE.json').write_text(json.dumps(dict(sim_commit='358a617+pour6mm+metrics', sim_version='metrics-x')))
    return root


def test_simulator_identity_reads_the_infra_provenance(tmp_path, monkeypatch):
    from pyrualean_forecast import accounting
    root = _infra(tmp_path)
    monkeypatch.setattr(accounting, 'infra_root', lambda: root)
    sim = episode.simulator_identity()
    assert sim == dict(sim_root=str(root), sim_commit='358a617+pour6mm+metrics', sim_version='metrics-x', contact_metrics=True)
    (root / 'pyrualean_full' / 'contact_metrics.py').unlink()
    assert episode.simulator_identity()['contact_metrics'] is False


def test_finish_contact_metrics_stamps_result_and_summarizes_forces(tmp_path, monkeypatch):
    out = tmp_path / 'ep'; (out / 'Metrics').mkdir(parents=True)
    (out / 'result.json').write_text(json.dumps(dict(status='completed', environment_success=True)))
    rows = [dict(kind='metadata'),
            dict(sim_time_s=0.0, contacts=dict(left=dict(cube_1=dict(status='available', finger_force_norms_n=[0.0, 0.0])))),
            dict(sim_time_s=0.04, contacts=dict(left=dict(cube_1=dict(status='available', finger_force_norms_n=[3.5, 2.0])))),
            dict(sim_time_s=0.08, contacts=dict(left=dict(cube_1=dict(status='unavailable', finger_force_norms_n=None))))]
    (out / 'Metrics' / 'env0_seed7.states.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n')
    (out / 'Metrics' / 'env0_seed7.actions.jsonl').write_text(json.dumps(dict(kind='metadata')) + '\n')
    (out / 'contact_metrics_events.jsonl').write_text(json.dumps(dict(kind='installed')) + '\n')
    calls = []

    class Done:
        returncode = 0
    monkeypatch.setattr(episode.subprocess, 'run', lambda cmd, **kw: (calls.append(cmd), Done())[1])
    sim = dict(sim_root='/x', sim_commit='c', sim_version='v', contact_metrics=True)
    episode.finish_contact_metrics(out, sim)
    result = json.loads((out / 'result.json').read_text())
    assert result['environment_success'] is True and result['sim_root'] == '/x' and result['sim_commit'] == 'c'
    summary = json.loads((out / 'contact_metrics_summary.json').read_text())
    assert summary['state_rows'] == 3 and summary['rows_with_available_finger_force'] == 2 and summary['peak_finger_force_n'] == 3.5
    assert summary['harness_disabled'] is None and summary['compute_metrics_returncode'] == 0
    assert calls and calls[0][1:3] == ['-m', 'pyrualean_full.roboexam_metrics.compute_metrics']


def test_without_the_contact_layer_only_the_identity_is_stamped(tmp_path):
    out = tmp_path / 'ep'; out.mkdir()
    (out / 'result.json').write_text(json.dumps(dict(status='completed')))
    episode.finish_contact_metrics(out, dict(sim_root='/old', sim_commit='358a617', sim_version=None, contact_metrics=False))
    assert json.loads((out / 'result.json').read_text())['sim_root'] == '/old'
    assert not (out / 'contact_metrics_summary.json').exists()


def test_infra_contact_layer_never_touches_predicates_or_the_policy_observation():
    src = (ROOT / 'integrations/robodojo_infra/metrics/contact_metrics.py').read_text()
    tree = ast.parse(src)
    imported = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert not any(m.startswith(('task.', 'env.reward_manager')) for m in imported)
    assert 'set_subtask_event_sink' not in src.split('# --- end of verbatim block')[1].replace("reward_manager_sink=False", "")
    assert "observations[idx].pop('metric', None)" in src
    inputs = (ROOT / 'integrations/robodojo_infra/metrics/dataset_inputs.py').read_text()
    assert inputs.count("os.environ.get('PYRUALEAN_CONTACT_METRICS')=='1'") == 1 and inputs.count('attach(env,out)') == 1
