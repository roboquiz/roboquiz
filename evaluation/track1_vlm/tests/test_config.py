import json
import os

import pytest

from agentbench.compat import project_root
from agentbench.config import (
    Budgets,
    ConfigError,
    api_key_for,
    load_model_profile,
    load_provider_env,
    load_run_config,
    parse_layouts,
    redact,
)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return path


MACHINE = dict(
    native_root="/native",
    sim_python="/env/bin/python",
    dataset_root="/data",
    reference_root="/ref",
    selection="/ref/selection.json",
    asset_geometry="/ref/asset_geometry.json",
    output_root="runs",
)
MODEL = dict(
    name="m",
    model="vendor/m",
    base_url="http://192.168.0.10:4407/v1",
    key_env="M_KEY",
    max_output_tokens=4096,
)


def project(tmp_path, run=None, model=None):
    write(tmp_path / "configs/machine/m.json", MACHINE)
    write(tmp_path / "configs/models/m.json", dict(MODEL, **(model or {})))
    return write(
        tmp_path / "configs/runs/r.json",
        dict(
            name="pilot",
            model="configs/models/m.json",
            machine="configs/machine/m.json",
            tasks={"stack_bowls": [121, "123-124"]},
            gpu=0,
            **(run or {}),
        ),
    )


def test_run_config_resolves_relative_paths_and_ranges(tmp_path):
    config = load_run_config(project(tmp_path), root=tmp_path)
    assert config.cases == (
        ("stack_bowls", 121),
        ("stack_bowls", 123),
        ("stack_bowls", 124),
    )
    assert config.machine.output_root == tmp_path / "runs"
    assert config.machine.native_root.as_posix() == "/native"
    assert config.budgets == Budgets()
    assert config.model.temperature is None and config.model.transport == "sse"
    public = config.public()
    assert public["model"]["key_env"] == "M_KEY" and public["gpu"] == 0


def test_budget_override_and_unknown_fields_rejected(tmp_path):
    config = load_run_config(
        project(tmp_path, run=dict(budgets=dict(max_model_turns=50))), root=tmp_path
    )
    assert config.budgets.max_model_turns == 50
    assert config.budgets.max_wall_seconds == 14400
    with pytest.raises(ConfigError, match="Unknown fields in budgets"):
        load_run_config(
            project(tmp_path, run=dict(budgets=dict(turns=5))), root=tmp_path
        )
    with pytest.raises(ConfigError, match="Unknown fields in run config"):
        load_run_config(project(tmp_path, run=dict(extra=1)), root=tmp_path)
    with pytest.raises(ConfigError, match="Unknown fields in model profile"):
        load_run_config(project(tmp_path, model=dict(stream=True)), root=tmp_path)


@pytest.mark.parametrize(
    "change, message",
    [
        (dict(base_url="ftp://x"), "base_url"),
        (dict(key_env="1BAD"), "key_env"),
        (dict(max_output_tokens=0), "max_output_tokens"),
        (dict(transport="ws"), "transport"),
        (dict(temperature=3), "temperature"),
        (dict(reasoning_effort="ultra"), "reasoning_effort"),
        (dict(output_token_field="tokens"), "output_token_field"),
        (dict(retries=11), "retries"),
    ],
)
def test_model_profile_validation(tmp_path, change, message):
    path = write(tmp_path / "m.json", dict(MODEL, **change))
    with pytest.raises(ConfigError, match=message):
        load_model_profile(path, root=tmp_path)


def test_scripted_profile_needs_script_and_no_key(tmp_path):
    path = write(
        tmp_path / "s.json", dict(name="s", model="scripted", provider="scripted")
    )
    with pytest.raises(ConfigError, match="script"):
        load_model_profile(path, root=tmp_path)
    write(
        path,
        dict(name="s", model="scripted", provider="scripted", script=[{"content": ""}]),
    )
    profile = load_model_profile(path, root=tmp_path)
    assert api_key_for(profile, env={}) is None
    assert profile.public()["script"] == [{"content": ""}]


def test_parse_layouts_rejects_repeats_and_bad_items():
    assert parse_layouts(["1-3", 5], "t") == [1, 2, 3, 5]
    for bad in ([], ["3-1"], [1, "1-2"], ["x"], [-1]):
        with pytest.raises(ConfigError):
            parse_layouts(bad, "t")


def test_provider_env_requires_private_file(tmp_path):
    path = tmp_path / "providers.env"
    path.write_text("# comment\nexport A_KEY='abc123'\n\nB_KEY=\"x y\"\nC_KEY=plain\n")
    os.chmod(path, 0o644)
    with pytest.raises(ConfigError, match="chmod 600"):
        load_provider_env(path)
    os.chmod(path, 0o600)
    assert load_provider_env(path) == dict(A_KEY="abc123", B_KEY="x y", C_KEY="plain")
    path.write_text("not a pair\n")
    with pytest.raises(ConfigError, match="line 1"):
        load_provider_env(path)
    with pytest.raises(ConfigError, match="missing"):
        load_provider_env(tmp_path / "absent.env")


def test_api_key_lookup_and_redaction(tmp_path):
    profile = load_model_profile(write(tmp_path / "m.json", MODEL), root=tmp_path)
    assert api_key_for(profile, env=dict(M_KEY="secret-value")) == "secret-value"
    with pytest.raises(ConfigError, match="M_KEY"):
        api_key_for(profile, env={})
    text = "Bearer secret-value failed; secret-value again; ab"
    assert (
        redact(text, ["secret-value", "ab", None]) == "Bearer *** failed; *** again; ab"
    )




def test_extra_body_is_validated(tmp_path):
    ok = write(
        tmp_path / "m.json", dict(MODEL, extra_body={"thinking": {"type": "disabled"}})
    )
    assert load_model_profile(ok, root=tmp_path).extra_body == {
        "thinking": {"type": "disabled"}
    }
    for bad in ({"stream": True}, {"max_tokens": 5}, ["thinking"]):
        path = write(tmp_path / "bad.json", dict(MODEL, extra_body=bad))
        with pytest.raises(ConfigError, match="extra_body"):
            load_model_profile(path, root=tmp_path)










def test_initial_vqa_switch_for_rsi_runs(tmp_path):
    default = load_run_config(project(tmp_path), root=tmp_path)
    assert default.initial_vqa is True and "initial_vqa" not in default.public()
    skipped = load_run_config(project(tmp_path / "b", run=dict(initial_vqa=False)), root=tmp_path / "b")
    assert skipped.initial_vqa is False and skipped.public()["initial_vqa"] is False
    with pytest.raises(ConfigError, match="initial_vqa"):
        load_run_config(project(tmp_path / "c", run=dict(initial_vqa="no")), root=tmp_path / "c")
