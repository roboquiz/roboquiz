"""The new scheduling override is opt-in and leaves configuration loading alone."""
import pytest

from agentbench import cli


@pytest.mark.parametrize("share", [False, True])
def test_cli_forwards_explicit_runtime_gpu_share(monkeypatch, capsys, share):
    config = object()
    captured = []
    monkeypatch.setattr("agentbench.config.load_run_config", lambda _: config)

    def run_batch(received, **kwargs):
        assert received is config
        captured.append(kwargs)
        return dict(summary={}, ran=0)

    monkeypatch.setattr("agentbench.runner.run_batch", run_batch)
    monkeypatch.setattr("agentbench.report.summary_lines", lambda _: [])
    args = ["run", "--config", "unchanged.json", "--only", "press_by_number/100000"]
    if share:
        args.append("--share-gpu")
    assert cli.main(args) == 0
    assert captured == [dict(rerun_infra=False, only=["press_by_number/100000"], share_gpu=share)]
