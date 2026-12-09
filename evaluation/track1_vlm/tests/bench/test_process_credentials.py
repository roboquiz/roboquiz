"""Exercise the process14 subprocess boundary without a provider or a simulator."""

import json
import os

import pytest

from agentbench import config
from e2rua.bench import catalog, probes


@pytest.mark.parametrize("use_model_file", [True, False])
def test_process14_selects_provider_file_in_child_only(tmp_path, monkeypatch, use_model_file):
    models = tmp_path / "configs/models"
    models.mkdir(parents=True)
    monkeypatch.setattr(catalog, "MODELS_DIR", models)
    monkeypatch.setattr(probes, "STORE", tmp_path / "results")
    run = tmp_path / "run"
    monkeypatch.setattr(probes, "process14_runs", lambda slug: [run])
    profile = {"slug": "test-model", "display": "Test", "profile": {"key_env": "TEST_PROCESS_KEY"}}
    default_file = tmp_path / "default.env"
    model_file = tmp_path / "model provider.env"
    for path, marker in [(default_file, "default-marker"), (model_file, "model-marker")]:
        path.write_text(f"TEST_PROCESS_KEY={marker}\n")
        path.chmod(0o600)
    if use_model_file:
        profile["secrets_env"] = model_file.name
    (models / "test-model.json").write_text(json.dumps(profile))
    monkeypatch.setenv("E2RUA_PROVIDERS_ENV", str(default_file))
    monkeypatch.delenv("TEST_PROCESS_KEY", raising=False)
    logs, calls = [], []

    def call(argv, *, cwd, env):
        calls.append(argv)
        assert cwd == probes.REPO
        assert env["PYTHONPATH"] == str(probes.REPO / "src")
        assert "TEST_PROCESS_KEY" not in env
        with monkeypatch.context() as child:
            child.setenv("E2RUA_PROVIDERS_ENV", env["E2RUA_PROVIDERS_ENV"])
            assert config.providers_env_path() == (model_file if use_model_file else default_file)
            expected = "model-marker" if use_model_file else "default-marker"
            assert config.credential_env()["TEST_PROCESS_KEY"] == expected
        return 0

    monkeypatch.setattr(probes.subprocess, "call", call)
    result = probes.process14("test-model", log=logs.append)
    assert len(calls) == 1
    assert result["runs"] == [{"run": str(run), "returncode": 0}]
    assert os.environ["E2RUA_PROVIDERS_ENV"] == str(default_file)
    for value in ("model-marker", "default-marker", str(model_file), str(default_file)):
        assert value not in repr((calls, logs, result))


def test_process14_offline_reuse_does_not_open_model_credentials(tmp_path, monkeypatch):
    """The engine can reuse sealed answers without requesting credentials."""
    monkeypatch.setattr(probes, "STORE", tmp_path)
    monkeypatch.setattr(probes, "process14_runs", lambda slug: [tmp_path / "run"])
    missing = str(tmp_path / "unavailable.env")
    monkeypatch.setattr(catalog, "load", lambda slug: {"slug": slug, "secrets_env": missing})

    def offline(argv, *, cwd, env):
        assert env["E2RUA_PROVIDERS_ENV"] == missing
        return 0

    monkeypatch.setattr(probes.subprocess, "call", offline)
    assert probes.process14("test-model")["runs"][0]["returncode"] == 0
