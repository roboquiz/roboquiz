from types import SimpleNamespace

import pytest

from agentbench.id24.qualification import capture_reset
from agentbench.storage import read_json, verify_directory, write_new


def test_source_rejection_precedes_output_and_simulator(tmp_path, monkeypatch):
    def reject(*args, **kwargs):
        raise ValueError("changed source")
    monkeypatch.setattr("agentbench.runtime.id24_backend.runtime_admission", reject)
    with pytest.raises(ValueError, match="changed source"):
        capture_reset(SimpleNamespace(id24_record={}), None, tmp_path / "check",
                      sim_factory=lambda: pytest.fail("Simulator must not start"))
    assert not (tmp_path / "check").exists()


@pytest.mark.parametrize("failure", [None, "initialize", "capture", "close"])
def test_reset_check_closes_and_seals_without_claiming_qualification(tmp_path, monkeypatch, failure):
    monkeypatch.setattr("agentbench.runtime.id24_backend.runtime_admission",
                        lambda *a, **k: {"binding": {"binding_sha256": "bound"}})
    monkeypatch.setattr("agentbench.runtime.id24_backend.launch_description", lambda *a: {})
    calls = []

    class Simulator:
        def initialize(self, case, root):
            calls.append("initialize")
            if failure == "initialize":
                raise ValueError("native initialization failed")
            write_new(root / "private/id24_initialization_check.json", {
                "status": "initialization_captured", "qualification_passed": False})
            return SimpleNamespace(public={}, private={}, provenance={}, episode_id="episode")

        def validate_process_capture(self, snapshot, root):
            calls.append("capture")
            return {"verified": failure != "capture"}

        def close(self):
            calls.append("close")
            if failure == "close":
                raise ValueError("owned simulator did not close")

    output = tmp_path / "check"
    result = capture_reset(SimpleNamespace(id24_record={"case_id": "case"}), None,
                           output, sim_factory=Simulator)
    assert calls.count("initialize") == 1
    assert calls[-1] == "close"
    assert result["qualification_passed"] is False
    assert result["model_calls"] == 0
    assert result["status"] == ("failed" if failure else "initialization_captured")
    assert read_json(output / "check_result.json") == result
    assert verify_directory(output)["files"]
