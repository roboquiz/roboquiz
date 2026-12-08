from agentbench.cli import main


def test_help_lists_only_unified_commands(capsys):
    try:
        main(["--help"])
    except SystemExit as exit:
        assert exit.code == 0
    out = capsys.readouterr().out
    assert "run" in out and "report" in out and "doctor" in out
    assert "freeze" not in out and "verify-process" not in out


def test_report_command(tmp_path, capsys):
    (tmp_path / "episodes").mkdir()
    assert main(["report", "--run", str(tmp_path)]) == 0
    assert (tmp_path / "summary.csv").is_file()
    assert "ALL" in capsys.readouterr().out


def test_run_with_bad_config_returns_2(tmp_path, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    assert main(["run", "--config", str(bad)]) == 2
    assert "error" in capsys.readouterr().err


def test_doctor_options_are_passed_through(monkeypatch):
    import agentbench.doctor as doctor

    seen = []
    monkeypatch.setattr(doctor, "main", lambda argv: seen.append(argv) or 0)
    assert main(["doctor", "--machine", "m.json", "--models", "a", "b", "--write"]) == 0
    assert seen == [["--machine", "m.json", "--models", "a", "b", "--write"]]
