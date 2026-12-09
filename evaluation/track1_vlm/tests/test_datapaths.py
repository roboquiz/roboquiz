"""Environment names of the shared RoboQuiz data: ``ROBOQUIZ_*`` first, the pre-release ``ROBOEXAM_*`` as fallback."""

from pathlib import Path

from agentbench import datapaths


def _clear(monkeypatch, tmp_path):
    for name in ("DATA_ROOT", "ASSETS_DIR", "SIMULATOR_ROOT"):
        monkeypatch.delenv("ROBOQUIZ_" + name, raising=False)
        monkeypatch.delenv("ROBOEXAM_" + name, raising=False)
    monkeypatch.setenv("E2RUA_MACHINE", str(tmp_path / "no-machine.json"))


def test_roboquiz_names_win_and_roboexam_names_are_a_silent_fallback(monkeypatch, tmp_path):
    _clear(monkeypatch, tmp_path)
    assert datapaths.roboquiz_data_root() is None
    monkeypatch.setenv("ROBOEXAM_DATA_ROOT", str(tmp_path / "old"))
    assert datapaths.roboquiz_data_root() == tmp_path / "old"
    monkeypatch.setenv("ROBOQUIZ_DATA_ROOT", str(tmp_path / "new"))
    assert datapaths.roboquiz_data_root() == tmp_path / "new"
    monkeypatch.setenv("ROBOEXAM_SIMULATOR_ROOT", str(tmp_path / "sim"))
    assert datapaths.simulator_root() == tmp_path / "sim"


def test_assets_default_to_the_shared_root(monkeypatch, tmp_path):
    _clear(monkeypatch, tmp_path)
    monkeypatch.setenv("ROBOQUIZ_DATA_ROOT", str(tmp_path))
    assert datapaths.assets_root() is None
    (tmp_path / "Assets").mkdir()
    assert datapaths.assets_root() == tmp_path / "Assets"
    monkeypatch.setenv("ROBOQUIZ_ASSETS_DIR", str(tmp_path / "elsewhere"))
    assert datapaths.assets_root() == Path(tmp_path / "elsewhere")
